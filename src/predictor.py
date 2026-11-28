"""Nhận diện ảnh/video bằng best.pt và xuất dữ liệu chuẩn thời gian bàn giao cho Mạnh."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_NMS_IOU,
    DEFAULT_SAMPLE_HZ,
    IMAGE_EXTS,
    INFER_RUNS_DIR,
    VIDEO_EXTS,
    detect_runtime_device,
    ensure_project_dirs,
)
from dataset_manager import draw_yolo_boxes, read_image_bgr, write_image_bgr


def _sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()[:length]


def inspect_best_pt(pt_path: str | Path) -> dict:
    """Đọc thông tin mô hình và danh sách lớp từ tệp best.pt độc lập với thư mục data/."""
    p = Path(pt_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp mô hình: {p}")
    model = YOLO(str(p))
    raw_names = model.names
    if isinstance(raw_names, dict):
        keys = sorted(int(k) for k in raw_names.keys())
        names = [str(raw_names[k] if k in raw_names else raw_names[str(k)]) for k in keys]
    elif isinstance(raw_names, list):
        names = [str(x) for x in raw_names]
    else:
        raise ValueError("Không đọc được danh sách lớp từ best.pt.")

    run_parent = p.parent.parent.name if p.parent.name == "weights" else p.parent.name
    return {
        "pt_path": str(p),
        "pt_name": p.name,
        "run_tag": run_parent,
        "sha256_short": _sha256_prefix(p),
        "names": names,
        "nc": len(names),
    }


def list_videos_in_folder(folder_path: str | Path) -> list[Path]:
    """Liệt kê toàn bộ tệp video hợp lệ trong thư mục (đệ quy có sắp xếp)."""
    root = Path(folder_path)
    if not root.is_dir():
        return []
    videos = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    videos.sort(key=lambda p: (p.name.lower(), str(p).lower()))
    return videos


def _sanitize_video_id(raw_stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_stem.strip()).strip("._-")
    return cleaned or "video"


def assign_unique_video_ids(video_paths: list[Path]) -> list[tuple[Path, str]]:
    """Sinh video_id ổn định theo tên video nguồn và tránh trùng tên khi ghép nhiều thư mục."""
    seen: dict[str, int] = {}
    pairs: list[tuple[Path, str]] = []
    for vp in video_paths:
        base_id = _sanitize_video_id(vp.stem)
        cnt = seen.get(base_id, 0) + 1
        seen[base_id] = cnt
        vid = base_id if cnt == 1 else f"{base_id}_{cnt}"
        pairs.append((vp, vid))
    return pairs


def _slug_class_col(name: str, used: set[str], cid: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_").lower()
    if not slug:
        slug = f"class_{cid}"
    cand = slug
    if cand in used:
        cand = f"{slug}_{cid}"
    used.add(cand)
    return cand


def _build_feature_columns(names: list[str]) -> tuple[list[str], list[tuple[int, str, str]]]:
    used_slugs: set[str] = set()
    class_cols: list[tuple[int, str, str]] = []
    header = ["video_id", "tick_idx", "time_sec", "source_frame_idx", "total_detections"]
    for cid, name in enumerate(names):
        slug = _slug_class_col(name, used_slugs, cid)
        class_cols.append((cid, name, slug))
        header.extend([f"{slug}_count", f"{slug}_max_conf", f"{slug}_present"])
    return header, class_cols


def _open_video_writer(out_path: Path, fps: float, width: int, height: int) -> tuple[cv2.VideoWriter, Path]:
    fourcc_mp4 = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc_mp4, fps, (width, height))
    if writer.isOpened():
        return writer, out_path
    alt_path = out_path.with_suffix(".avi")
    fourcc_avi = cv2.VideoWriter_fourcc(*"MJPG")
    writer2 = cv2.VideoWriter(str(alt_path), fourcc_avi, fps, (width, height))
    return writer2, alt_path


def _extract_boxes_from_result(result, names: list[str], width: int, height: int) -> list[dict]:
    boxes: list[dict] = []
    if result.boxes is None or len(result.boxes) == 0:
        return boxes
    for cid_raw, xyxy, conf_raw in zip(
        result.boxes.cls.tolist(),
        result.boxes.xyxy.tolist(),
        result.boxes.conf.tolist(),
    ):
        cid = int(cid_raw)
        x1, y1, x2, y2 = map(float, xyxy)
        bw_px = max(0.0, x2 - x1)
        bh_px = max(0.0, y2 - y1)
        xc_px = x1 + bw_px / 2.0
        yc_px = y1 + bh_px / 2.0
        boxes.append(
            {
                "class_id": cid,
                "class_name": names[cid] if 0 <= cid < len(names) else f"class_{cid}",
                "confidence": float(conf_raw),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "x_center_norm": xc_px / width if width > 0 else 0.0,
                "y_center_norm": yc_px / height if height > 0 else 0.0,
                "width_norm": bw_px / width if width > 0 else 0.0,
                "height_norm": bh_px / height if height > 0 else 0.0,
            }
        )
    return boxes


def _process_single_video(
    model: YOLO,
    model_info: dict,
    video_path: Path,
    video_id: str,
    ban_giao_dir: Path,
    video_out_dir: Path,
    conf_thres: float,
    nms_iou: float,
    sample_hz: float,
    render_video: bool,
    device_arg: str,
    stop_event: threading.Event | None = None,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được tệp video (codec lỗi hoặc tệp hỏng): {video_path.name}")

    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        source_fps = raw_fps if 1.0 <= raw_fps <= 240.0 else 25.0
        width = 0
        height = 0

        vid_data_dir = ban_giao_dir / video_id
        vid_data_dir.mkdir(parents=True, exist_ok=True)

        preview_path: Path | None = None
        writer: cv2.VideoWriter | None = None

        names: list[str] = model_info["names"]
        feature_header, class_cols = _build_feature_columns(names)

        detection_rows: list[dict] = []
        feature_rows: list[list] = []

        frame_idx = 0
        prev_real_pts = -1.0
        prev_t = -1e-6
        pts_used_count = 0
        fallback_used_count = 0
        next_tick_idx = 0
        last_boxes: list[dict] = []
        last_tick_boxes: list[dict] = []
        last_sampled_frame_idx = 0
        last_written_frame: np.ndarray | None = None

        while True:
            if stop_event and stop_event.is_set():
                raise InterruptedError("Người dùng đã bấm Dừng.")

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx == 0:
                height, width = frame.shape[:2]
                if width <= 0 or height <= 0:
                    raise RuntimeError("Kích thước khung hình video không hợp lệ (0x0).")
                if render_video:
                    req_out = video_out_dir / f"{video_id}.mp4"
                    writer, preview_path = _open_video_writer(req_out, source_fps, width, height)
                    if not writer.isOpened():
                        raise RuntimeError("Không khởi tạo được bộ ghi video đầu ra (.mp4/.avi).")

            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            pos_sec = pos_msec / 1000.0
            fps_sec = frame_idx / source_fps

            # Dùng mốc thời gian thực của khung hình khi tăng đơn điệu hợp lệ (hỗ trợ VFR)
            if (frame_idx == 0 and 0.0 <= pos_sec <= 1.0) or (pos_sec > prev_real_pts + 1e-4):
                t_sec = pos_sec
                prev_real_pts = pos_sec
                pts_used_count += 1
            else:
                t_sec = max(fps_sec, prev_t + (1.0 / source_fps if frame_idx > 0 else 0.0))
                fallback_used_count += 1
            if t_sec < prev_t:
                t_sec = prev_t
            prev_t = t_sec

            due_tick = int(math.floor(t_sec * sample_hz + 1e-9))
            if frame_idx == 0 or due_tick >= next_tick_idx:
                res = model.predict(
                    frame,
                    conf=conf_thres,
                    iou=nms_iou,
                    device=device_arg,
                    verbose=False,
                )[0]
                last_boxes = _extract_boxes_from_result(res, names, width, height)
                last_sampled_frame_idx = frame_idx

                target_end_tick = max(next_tick_idx, due_tick)
                for tick in range(next_tick_idx, target_end_tick + 1):
                    tick_time = round(tick / sample_hz, 4)
                    tick_boxes = last_boxes
                    last_tick_boxes = tick_boxes

                    counts_by_cid: dict[int, int] = {}
                    max_conf_by_cid: dict[int, float] = {}
                    for b in tick_boxes:
                        cid = int(b["class_id"])
                        counts_by_cid[cid] = counts_by_cid.get(cid, 0) + 1
                        prev_mc = max_conf_by_cid.get(cid, 0.0)
                        if float(b["confidence"]) > prev_mc:
                            max_conf_by_cid[cid] = float(b["confidence"])

                        if tick == target_end_tick:
                            detection_rows.append(
                                {
                                    "video_id": video_id,
                                    "source_video": video_path.name,
                                    "tick_idx": tick,
                                    "time_sec": f"{tick_time:.3f}",
                                    "frame_idx": frame_idx,
                                    "class_id": cid,
                                    "class_name": b["class_name"],
                                    "confidence": f"{b['confidence']:.4f}",
                                    "x1_px": f"{b['x1']:.2f}",
                                    "y1_px": f"{b['y1']:.2f}",
                                    "x2_px": f"{b['x2']:.2f}",
                                    "y2_px": f"{b['y2']:.2f}",
                                    "x_center_norm": f"{b['x_center_norm']:.6f}",
                                    "y_center_norm": f"{b['y_center_norm']:.6f}",
                                    "width_norm": f"{b['width_norm']:.6f}",
                                    "height_norm": f"{b['height_norm']:.6f}",
                                }
                            )

                    row_feat: list = [
                        video_id,
                        tick,
                        f"{tick_time:.3f}",
                        last_sampled_frame_idx,
                        len(tick_boxes),
                    ]
                    for cid, _cname, _slug in class_cols:
                        cnt = counts_by_cid.get(cid, 0)
                        mc = max_conf_by_cid.get(cid, 0.0)
                        row_feat.extend([cnt, f"{mc:.4f}", 1 if cnt > 0 else 0])
                    feature_rows.append(row_feat)

                next_tick_idx = target_end_tick + 1

            if writer is not None:
                drawn = draw_yolo_boxes(
                    frame,
                    last_tick_boxes,
                    names,
                    header_title=f"{video_id} | t={t_sec:.2f}s | conf>={conf_thres:.2f} | lay mau {sample_hz:.1f}Hz (giu khung giua 2 moc)",
                )
                writer.write(drawn)
                if frame_idx == 0 or frame_idx % max(1, int(source_fps * 2)) == 0:
                    last_written_frame = drawn

            frame_idx += 1

        if writer is not None:
            writer.release()

        if frame_idx == 0:
            raise RuntimeError("Video không đọc được khung hình nào (0 frame).")

        # Lưu preview thumbnail cho giao diện
        thumb_path: Path | None = None
        if last_written_frame is not None:
            thumb_path = video_out_dir / f"{video_id}_thumb.jpg"
            write_image_bgr(thumb_path, last_written_frame)

        det_fields = [
            "video_id",
            "source_video",
            "tick_idx",
            "time_sec",
            "frame_idx",
            "class_id",
            "class_name",
            "confidence",
            "x1_px",
            "y1_px",
            "x2_px",
            "y2_px",
            "x_center_norm",
            "y_center_norm",
            "width_norm",
            "height_norm",
        ]
        det_csv = vid_data_dir / "detections.csv"
        with det_csv.open("w", newline="", encoding="utf-8-sig") as s:
            w_det = csv.DictWriter(s, fieldnames=det_fields)
            w_det.writeheader()
            w_det.writerows(detection_rows)

        feat_csv = vid_data_dir / "features.csv"
        with feat_csv.open("w", newline="", encoding="utf-8-sig") as s:
            w_feat = csv.writer(s)
            w_feat.writerow(feature_header)
            w_feat.writerows(feature_rows)

        schema_json = vid_data_dir / "feature_schema.json"
        schema_payload = {
            "video_id": video_id,
            "source_video": video_path.name,
            "source_path": str(video_path),
            "duration_sec_approx": round(prev_t, 3),
            "source_frame_count": frame_idx,
            "source_fps": round(source_fps, 4),
            "source_resolution_px": [width, height],
            "sample_hz": sample_hz,
            "confidence_threshold": conf_thres,
            "nms_iou_threshold": nms_iou,
            "class_order": [{"class_id": cid, "class_name": cname, "column_prefix": slug} for cid, cname, slug in class_cols],
            "coordinate_units": {
                "x1_px, y1_px, x2_px, y2_px": "Pixel trên khung hình video gốc (góc trên-trái là 0,0).",
                "x_center_norm, y_center_norm, width_norm, height_norm": "Chuẩn hóa về đoạn [0, 1] theo kích thước khung hình gốc.",
            },
            "time_calculation": (
                f"Ưu tiên mốc thời gian thực CAP_PROP_POS_MSEC khi đơn điệu ({pts_used_count} khung), "
                f"dự phòng frame_idx / source_fps ({fallback_used_count} khung). "
                "Lưới features.csv lấy đều tại t = tick_idx / sample_hz."
            ),
            "absent_value_policy": "Khi không phát hiện vật thể thuộc lớp ở mốc thời gian đó: <lop>_count = 0, <lop>_max_conf = 0.0000, <lop>_present = 0.",
            "video_overlay_policy": (
                "Tốc độ phát và thời lượng video_xem_lai giữ đúng theo source_fps gốc; "
                "giữa hai mốc lấy mẫu dữ liệu, khung dự đoán gần nhất được giữ nguyên để hiển thị."
            )
            if render_video
            else "Không xuất video vẽ khung trong lượt chạy này.",
            "model_info": {
                "pt_path": model_info["pt_path"],
                "pt_name": model_info["pt_name"],
                "run_tag": model_info["run_tag"],
                "sha256_short": model_info["sha256_short"],
            },
            "features_columns": feature_header,
            "detections_columns": det_fields,
        }
        schema_json.write_text(json.dumps(schema_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "source_video": video_path.name,
            "source_path": str(video_path),
            "video_id": video_id,
            "status": "HOAN_TAT",
            "error_reason": "",
            "ticks": len(feature_rows),
            "detections": len(detection_rows),
            "ban_giao_dir": str(vid_data_dir),
            "preview_video": str(preview_path) if preview_path else "",
            "thumb_path": str(thumb_path) if thumb_path else "",
        }
    finally:
        cap.release()


def run_inference_batch(
    pt_path: str | Path,
    image_paths: list[Path],
    video_paths: list[Path],
    conf_thres: float = DEFAULT_CONFIDENCE,
    sample_hz: float = DEFAULT_SAMPLE_HZ,
    render_video: bool = True,
    nms_iou: float = DEFAULT_NMS_IOU,
    progress_cb: Callable[[dict], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict:
    """Chạy nhận diện trên danh sách ảnh và/hoặc video; mỗi lượt có thư mục riêng."""
    ensure_project_dirs()
    model_info = inspect_best_pt(pt_path)
    model = YOLO(model_info["pt_path"])
    dev = detect_runtime_device()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = INFER_RUNS_DIR / f"chay_{stamp}"
    while run_dir.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        run_dir = INFER_RUNS_DIR / f"chay_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    ban_giao_dir = run_dir / "ban_giao_cho_Manh"
    video_out_dir = run_dir / "video_xem_lai"
    ban_giao_dir.mkdir(parents=True, exist_ok=True)
    video_out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict] = []
    image_results: list[dict] = []

    # 1. Xử lý ảnh lẻ nếu có
    if image_paths:
        img_out_dir = run_dir / "anh_xem_lai"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        img_det_rows: list[dict] = []
        for idx, img_p in enumerate(image_paths, 1):
            if stop_event and stop_event.is_set():
                break
            if progress_cb:
                progress_cb(
                    {
                        "phase": "image",
                        "current": idx,
                        "total": len(image_paths),
                        "label": f"Ảnh {idx}/{len(image_paths)}: {img_p.name}",
                    }
                )
            bgr = read_image_bgr(img_p)
            if bgr is None:
                image_results.append({"image": img_p.name, "status": "LOI", "reason": "Không đọc được tệp ảnh"})
                continue
            h, w = bgr.shape[:2]
            res = model.predict(bgr, conf=conf_thres, iou=nms_iou, device=dev["device_arg"], verbose=False)[0]
            boxes = _extract_boxes_from_result(res, model_info["names"], w, h)
            drawn = draw_yolo_boxes(
                bgr,
                boxes,
                model_info["names"],
                header_title=f"{img_p.name} | {len(boxes)} vat | conf>={conf_thres:.2f}",
            )
            out_img = img_out_dir / f"{img_p.stem}_pred.jpg"
            write_image_bgr(out_img, drawn)
            image_results.append(
                {
                    "image": img_p.name,
                    "status": "HOAN_TAT",
                    "detections": len(boxes),
                    "preview_path": str(out_img),
                }
            )
            for b in boxes:
                img_det_rows.append(
                    {
                        "image_name": img_p.name,
                        "class_id": b["class_id"],
                        "class_name": b["class_name"],
                        "confidence": f"{b['confidence']:.4f}",
                        "x1_px": f"{b['x1']:.2f}",
                        "y1_px": f"{b['y1']:.2f}",
                        "x2_px": f"{b['x2']:.2f}",
                        "y2_px": f"{b['y2']:.2f}",
                    }
                )
        with (run_dir / "anh_detections.csv").open("w", newline="", encoding="utf-8-sig") as s:
            w_csv = csv.DictWriter(
                s,
                fieldnames=["image_name", "class_id", "class_name", "confidence", "x1_px", "y1_px", "x2_px", "y2_px"],
            )
            w_csv.writeheader()
            w_csv.writerows(img_det_rows)

    # 2. Xử lý danh sách video
    vid_pairs = assign_unique_video_ids(video_paths)
    total_vids = len(vid_pairs)
    for idx, (vp, vid_id) in enumerate(vid_pairs, 1):
        if stop_event and stop_event.is_set():
            summary_rows.append(
                {
                    "source_video": vp.name,
                    "source_path": str(vp),
                    "video_id": vid_id,
                    "status": "DA_DUNG",
                    "error_reason": "Người dùng đã bấm Dừng.",
                    "ticks": 0,
                    "detections": 0,
                    "ban_giao_dir": "",
                    "preview_video": "",
                }
            )
            continue

        if progress_cb:
            progress_cb(
                {
                    "phase": "video",
                    "current": idx,
                    "total": total_vids,
                    "label": f"{idx}/{total_vids} — Đang xử lý: {vp.name} ({vid_id})",
                }
            )
        try:
            res_row = _process_single_video(
                model=model,
                model_info=model_info,
                video_path=vp,
                video_id=vid_id,
                ban_giao_dir=ban_giao_dir,
                video_out_dir=video_out_dir,
                conf_thres=conf_thres,
                nms_iou=nms_iou,
                sample_hz=sample_hz,
                render_video=render_video,
                device_arg=dev["device_arg"],
                stop_event=stop_event,
            )
            thumb = res_row.pop("thumb_path", "")
            summary_rows.append(res_row)
            if progress_cb:
                progress_cb(
                    {
                        "phase": "video_item_done",
                        "current": idx,
                        "total": total_vids,
                        "row": res_row,
                        "thumb_path": thumb,
                    }
                )
        except Exception as exc:
            err_row = {
                "source_video": vp.name,
                "source_path": str(vp),
                "video_id": vid_id,
                "status": "LOI",
                "error_reason": str(exc),
                "ticks": 0,
                "detections": 0,
                "ban_giao_dir": "",
                "preview_video": "",
            }
            summary_rows.append(err_row)
            if progress_cb:
                progress_cb(
                    {
                        "phase": "video_item_done",
                        "current": idx,
                        "total": total_vids,
                        "row": err_row,
                        "thumb_path": "",
                    }
                )

    tong_hop_csv = run_dir / "tong_hop.csv"
    th_fields = [
        "source_video",
        "source_path",
        "video_id",
        "status",
        "error_reason",
        "ticks",
        "detections",
        "ban_giao_dir",
        "preview_video",
    ]
    with tong_hop_csv.open("w", newline="", encoding="utf-8-sig") as s:
        w_th = csv.DictWriter(s, fieldnames=th_fields)
        w_th.writeheader()
        w_th.writerows(summary_rows)

    return {
        "run_dir": str(run_dir),
        "ban_giao_dir": str(ban_giao_dir),
        "video_xem_lai_dir": str(video_out_dir),
        "tong_hop_csv": str(tong_hop_csv),
        "model_info": model_info,
        "summary_rows": summary_rows,
        "image_results": image_results,
    }
