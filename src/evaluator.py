"""Đánh giá mô hình YOLO, sinh bảng điểm từng lớp, biểu đồ và so sánh GT vs Dự đoán."""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

from config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_EVAL_IOU,
    DEFAULT_NMS_IOU,
    IMAGE_EXTS,
    TRAIN_RUNS_DIR,
    detect_runtime_device,
)
from dataset_manager import (
    draw_yolo_boxes,
    load_gt_boxes_px,
    read_image_bgr,
    write_image_bgr,
)


def _compute_iou_xyxy(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _resolve_split_img_and_lbl_dirs(data_yaml_path: Path, split: str) -> tuple[Path | None, Path | None]:
    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8-sig")) or {}
    root = Path(cfg.get("path", data_yaml_path.parent))
    if not root.is_absolute():
        root = (data_yaml_path.parent / root).resolve()
    raw_val = cfg.get(split)
    if not raw_val and split == "val":
        raw_val = cfg.get("valid")
    if not raw_val:
        return None, None
    img_dir = Path(str(raw_val))
    if not img_dir.is_absolute():
        img_dir = (root / img_dir).resolve()
    if not img_dir.is_dir():
        return None, None
    # Suy luận thư mục labels
    parts = list(img_dir.parts)
    lbl_dir = None
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            cand = Path(*parts[:idx], "labels", *parts[idx + 1 :])
            if cand.is_dir():
                lbl_dir = cand
                break
    if lbl_dir is None:
        cand = img_dir.parent / "labels"
        if cand.is_dir():
            lbl_dir = cand
    return img_dir, lbl_dir


def _count_split_gt(img_dir: Path, lbl_dir: Path | None, num_classes: int) -> tuple[int, dict[int, int], dict[int, int]]:
    imgs = sorted([p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    img_counts = {cid: 0 for cid in range(num_classes)}
    box_counts = {cid: 0 for cid in range(num_classes)}
    for img_p in imgs:
        if lbl_dir is None:
            continue
        rel = img_p.relative_to(img_dir).with_suffix(".txt")
        lbl_p = lbl_dir / rel
        if not lbl_p.is_file():
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.is_file():
            continue
        seen: set[int] = set()
        for line in lbl_p.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cid = int(parts[0])
            except ValueError:
                continue
            if 0 <= cid < num_classes:
                box_counts[cid] += 1
                seen.add(cid)
        for cid in seen:
            img_counts[cid] += 1
    return len(imgs), img_counts, box_counts


def _plot_class_comparison(rows: list[dict], out_png: Path, title: str) -> None:
    cls_rows = [r for r in rows if r["class_id"] != "all" and str(r.get("has_samples")).lower() == "true"]
    fig, ax = plt.subplots(figsize=(10.5, max(4.2, 0.55 * max(len(cls_rows), 1) + 1.8)))
    if not cls_rows:
        ax.text(0.5, 0.5, "Chưa có lớp nào có mẫu đánh giá", ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        labels = [r["class_name"] for r in cls_rows]
        y = np.arange(len(labels))
        h = 0.2
        p_vals = [float(r["precision"]) * 100.0 for r in cls_rows]
        r_vals = [float(r["recall"]) * 100.0 for r in cls_rows]
        ap50_vals = [float(r["ap50"]) * 100.0 for r in cls_rows]
        ap_vals = [float(r["ap50_95"]) * 100.0 for r in cls_rows]

        ax.barh(y + 1.5 * h, p_vals, height=h, label="Precision (%)")
        ax.barh(y + 0.5 * h, r_vals, height=h, label="Recall (%)")
        ax.barh(y - 0.5 * h, ap50_vals, height=h, label="AP50 (%)")
        ax.barh(y - 1.5 * h, ap_vals, height=h, label="AP50-95 (%)")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 108)
        ax.set_xlabel("Tỷ lệ (%)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _evaluate_split_metrics_and_samples(
    model: YOLO,
    data_yaml_path: Path,
    split: str,
    names: list[str],
    danh_gia_dir: Path,
    imgsz: int,
    device_arg: str,
    conf_thres: float,
    eval_iou: float,
    nms_iou: float,
) -> tuple[list[dict], dict]:
    img_dir, lbl_dir = _resolve_split_img_and_lbl_dirs(data_yaml_path, split)
    if img_dir is None:
        return [], {}

    total_imgs, img_counts, box_counts = _count_split_gt(img_dir, lbl_dir, len(names))
    if total_imgs == 0:
        return [], {}

    plot_dir = danh_gia_dir / f"ultralytics_{split}"
    if plot_dir.exists():
        shutil.rmtree(plot_dir, ignore_errors=True)

    val_res = model.val(
        data=str(data_yaml_path),
        split=split,
        imgsz=imgsz,
        device=device_arg,
        plots=True,
        verbose=False,
        project=str(danh_gia_dir),
        name=f"ultralytics_{split}",
        exist_ok=True,
    )

    # Trích chỉ số từng lớp từ Ultralytics
    raw_cls_idx = getattr(val_res.box, "ap_class_index", None)
    ap_class_index = list(raw_cls_idx) if raw_cls_idx is not None else []
    p_arr = getattr(val_res.box, "p", [])
    r_arr = getattr(val_res.box, "r", [])
    ap50_arr = getattr(val_res.box, "ap50", [])
    ap_arr = getattr(val_res.box, "ap", [])
    per_cid_stats: dict[int, tuple[float, float, float, float]] = {}
    for pos, cid in enumerate(ap_class_index):
        per_cid_stats[int(cid)] = (
            float(p_arr[pos]),
            float(r_arr[pos]),
            float(ap50_arr[pos]),
            float(ap_arr[pos]),
        )

    rows: list[dict] = []
    for cid, cname in enumerate(names):
        n_img = img_counts.get(cid, 0)
        n_box = box_counts.get(cid, 0)
        if n_box > 0 and cid in per_cid_stats:
            pr, rc, ap50, ap95 = per_cid_stats[cid]
            rows.append(
                {
                    "split": split,
                    "class_id": cid,
                    "class_name": cname,
                    "images": n_img,
                    "boxes": n_box,
                    "precision": f"{pr:.4f}",
                    "recall": f"{rc:.4f}",
                    "ap50": f"{ap50:.4f}",
                    "ap50_95": f"{ap95:.4f}",
                    "has_samples": True,
                    "note": "Có mẫu đánh giá",
                }
            )
        else:
            rows.append(
                {
                    "split": split,
                    "class_id": cid,
                    "class_name": cname,
                    "images": n_img,
                    "boxes": n_box,
                    "precision": "",
                    "recall": "",
                    "ap50": "",
                    "ap50_95": "",
                    "has_samples": False,
                    "note": "Chưa có mẫu đánh giá",
                }
            )

    mean_p = float(getattr(val_res.box, "mp", 0.0))
    mean_r = float(getattr(val_res.box, "mr", 0.0))
    mean_map50 = float(getattr(val_res.box, "map50", 0.0))
    mean_map = float(getattr(val_res.box, "map", 0.0))
    total_boxes = sum(box_counts.values())
    evaluated_classes = sum(1 for r in rows if r["has_samples"])

    rows.append(
        {
            "split": split,
            "class_id": "all",
            "class_name": "TRUNG BÌNH TOÀN MÔ HÌNH",
            "images": total_imgs,
            "boxes": total_boxes,
            "precision": f"{mean_p:.4f}",
            "recall": f"{mean_r:.4f}",
            "ap50": f"{mean_map50:.4f}",
            "ap50_95": f"{mean_map:.4f}",
            "has_samples": total_boxes > 0,
            "note": f"mAP50={mean_map50 * 100:.1f}%, mAP50-95={mean_map * 100:.1f}% ({evaluated_classes}/{len(names)} lớp có mẫu)",
        }
    )

    csv_path = danh_gia_dir / f"{split}_metrics.csv"
    fieldnames = [
        "split",
        "class_id",
        "class_name",
        "images",
        "boxes",
        "precision",
        "recall",
        "ap50",
        "ap50_95",
        "has_samples",
        "note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    for src_name, dst_name in (
        ("confusion_matrix.png", f"confusion_matrix_{split}.png"),
        ("confusion_matrix_normalized.png", f"confusion_matrix_{split}_normalized.png"),
    ):
        src_cm = plot_dir / src_name
        if src_cm.is_file():
            shutil.copy2(src_cm, danh_gia_dir / dst_name)

    _plot_class_comparison(
        rows,
        danh_gia_dir / f"class_comparison_{split}.png",
        f"So sánh các lớp trên tập {split} (mAP50={mean_map50 * 100:.1f}%)",
    )

    # Phân tích từng ảnh tại ngưỡng (conf_thres, nms_iou, eval_iou) để soi GT vs YOLO
    imgs = sorted([p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    per_class_totals = {cid: {"tp": 0, "fn": 0, "fp": 0, "gt_boxes": 0} for cid in range(len(names))}
    per_class_images: dict[int, list[dict]] = {cid: [] for cid in range(len(names))}

    for img_p in imgs:
        img_bgr = read_image_bgr(img_p)
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        lbl_p = None
        if lbl_dir is not None:
            rel = img_p.relative_to(img_dir).with_suffix(".txt")
            cand = lbl_dir / rel
            if not cand.is_file():
                cand = lbl_dir / f"{img_p.stem}.txt"
            if cand.is_file():
                lbl_p = cand

        gt_boxes = load_gt_boxes_px(lbl_p, w, h) if lbl_p else []
        pred_res = model.predict(
            img_bgr,
            imgsz=imgsz,
            conf=conf_thres,
            iou=nms_iou,
            device=device_arg,
            verbose=False,
        )[0]

        pred_boxes: list[dict] = []
        if pred_res.boxes is not None and len(pred_res.boxes) > 0:
            for cid, xyxy, cf in zip(
                pred_res.boxes.cls.tolist(),
                pred_res.boxes.xyxy.tolist(),
                pred_res.boxes.conf.tolist(),
            ):
                pred_boxes.append(
                    {
                        "class_id": int(cid),
                        "x1": float(xyxy[0]),
                        "y1": float(xyxy[1]),
                        "x2": float(xyxy[2]),
                        "y2": float(xyxy[3]),
                        "confidence": float(cf),
                    }
                )

        # Khớp 1-1 theo từng lớp bằng IoU >= eval_iou
        gt_by_cls: dict[int, list[dict]] = defaultdict(list)
        pred_by_cls: dict[int, list[dict]] = defaultdict(list)
        for gb in gt_boxes:
            gt_by_cls[int(gb["class_id"])].append(gb)
        for pb in pred_boxes:
            pred_by_cls[int(pb["class_id"])].append(pb)

        relevant_cids = set(gt_by_cls.keys()) | set(pred_by_cls.keys())
        for cid in relevant_cids:
            if not (0 <= cid < len(names)):
                continue
            gts = gt_by_cls.get(cid, [])
            preds = sorted(pred_by_cls.get(cid, []), key=lambda x: -float(x["confidence"]))
            used_gt: set[int] = set()
            tp = 0
            for pb in preds:
                best_iou = 0.0
                best_gi = -1
                for gi, gb in enumerate(gts):
                    if gi in used_gt:
                        continue
                    iou_val = _compute_iou_xyxy(
                        [pb["x1"], pb["y1"], pb["x2"], pb["y2"]],
                        [gb["x1"], gb["y1"], gb["x2"], gb["y2"]],
                    )
                    if iou_val >= eval_iou and iou_val > best_iou:
                        best_iou = iou_val
                        best_gi = gi
                if best_gi >= 0:
                    used_gt.add(best_gi)
                    tp += 1
            fn = len(gts) - tp
            fp = len(preds) - tp

            per_class_totals[cid]["tp"] += tp
            per_class_totals[cid]["fn"] += fn
            per_class_totals[cid]["fp"] += fp
            per_class_totals[cid]["gt_boxes"] += len(gts)

            per_class_images[cid].append(
                {
                    "image_name": img_p.name,
                    "image_path": str(img_p),
                    "label_path": str(lbl_p) if lbl_p else "",
                    "gt_count": len(gts),
                    "pred_count": len(preds),
                    "tp": tp,
                    "fn": fn,
                    "fp": fp,
                    "error_score": fn * 2 + fp,
                    "preds": pred_boxes,
                }
            )

    for cid in per_class_images:
        per_class_images[cid].sort(key=lambda item: (-item["error_score"], -item["fn"], -item["fp"], item["image_name"]))

    sample_eval = {
        "split": split,
        "total_images": total_imgs,
        "total_boxes": total_boxes,
        "conf_thres": conf_thres,
        "nms_iou": nms_iou,
        "match_iou": eval_iou,
        "per_class_totals": {str(k): v for k, v in per_class_totals.items()},
        "per_class_images": {str(k): v[:40] for k, v in per_class_images.items()},
    }
    return rows, sample_eval


def evaluate_training_run(
    run_dir: str | Path,
    data_yaml_path: str | Path | None = None,
    best_pt_path: str | Path | None = None,
    conf_thres: float = DEFAULT_CONFIDENCE,
    eval_iou: float = DEFAULT_EVAL_IOU,
    nms_iou: float = DEFAULT_NMS_IOU,
) -> dict:
    """Chạy đánh giá đầy đủ cho một lượt train và lưu toàn bộ kết quả vào danh_gia/."""
    rdir = Path(run_dir).resolve()
    run_info_path = rdir / "run_info.json"
    run_info = json.loads(run_info_path.read_text(encoding="utf-8")) if run_info_path.is_file() else {}

    yaml_p = Path(data_yaml_path or run_info.get("data_yaml", "")).resolve()
    pt_p = Path(best_pt_path or (rdir / "weights" / "best.pt")).resolve()
    if not pt_p.is_file():
        raise FileNotFoundError(f"Không tìm thấy best.pt tại: {pt_p}")
    if not yaml_p.is_file():
        raise FileNotFoundError(f"Không tìm thấy data.yaml tại: {yaml_p}")

    danh_gia_dir = rdir / "danh_gia"
    danh_gia_dir.mkdir(parents=True, exist_ok=True)

    # Sao chép results.png từ gốc lượt train vào danh_gia/
    for cand in (rdir / "results.png", rdir / "train" / "results.png"):
        if cand.is_file():
            shutil.copy2(cand, danh_gia_dir / "results.png")
            break

    model = YOLO(str(pt_p))
    if isinstance(model.names, dict):
        names = [str(model.names[k]) for k in sorted(model.names.keys())]
    else:
        names = [str(x) for x in model.names]

    dev = detect_runtime_device()
    imgsz = int(run_info.get("imgsz", 640))

    val_rows, val_sample_eval = _evaluate_split_metrics_and_samples(
        model=model,
        data_yaml_path=yaml_p,
        split="val",
        names=names,
        danh_gia_dir=danh_gia_dir,
        imgsz=imgsz,
        device_arg=dev["device_arg"],
        conf_thres=conf_thres,
        eval_iou=eval_iou,
        nms_iou=nms_iou,
    )

    test_rows, test_sample_eval = _evaluate_split_metrics_and_samples(
        model=model,
        data_yaml_path=yaml_p,
        split="test",
        names=names,
        danh_gia_dir=danh_gia_dir,
        imgsz=imgsz,
        device_arg=dev["device_arg"],
        conf_thres=conf_thres,
        eval_iou=eval_iou,
        nms_iou=nms_iou,
    )

    per_image_payload = {
        "conf_thres": conf_thres,
        "nms_iou": nms_iou,
        "match_iou": eval_iou,
        "splits": {},
    }
    if val_sample_eval:
        per_image_payload["splits"]["val"] = val_sample_eval
    if test_sample_eval:
        per_image_payload["splits"]["test"] = test_sample_eval

    (danh_gia_dir / "per_image_eval.json").write_text(
        json.dumps(per_image_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    eval_summary = {
        "run_dir": str(rdir),
        "best_pt": str(pt_p),
        "names": names,
        "has_val": bool(val_rows),
        "has_test": bool(test_rows),
        "status_note": (
            "Đủ kết quả trên cả validation và test."
            if test_rows
            else "Chưa có tập test — chỉ có kết quả validation."
        ),
        "conf_thres": conf_thres,
        "nms_iou": nms_iou,
        "match_iou": eval_iou,
    }
    (danh_gia_dir / "eval_summary.json").write_text(
        json.dumps(eval_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return eval_summary


def discover_train_runs(train_root: str | Path = TRAIN_RUNS_DIR) -> list[Path]:
    """Liệt kê các lượt train đã lưu, mới nhất lên đầu."""
    root = Path(train_root)
    if not root.exists():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir() and ((p / "weights" / "best.pt").is_file() or (p / "run_info.json").is_file())]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return dirs


def _read_metrics_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_saved_train_evaluation(run_dir: str | Path) -> dict:
    """Đọc lại toàn bộ thông tin đánh giá từ một thư mục train đã lưu."""
    rdir = Path(run_dir).resolve()
    danh_gia_dir = rdir / "danh_gia"
    run_info_p = rdir / "run_info.json"
    eval_sum_p = danh_gia_dir / "eval_summary.json"
    per_img_p = danh_gia_dir / "per_image_eval.json"

    run_info = json.loads(run_info_p.read_text(encoding="utf-8")) if run_info_p.is_file() else {}
    eval_summary = json.loads(eval_sum_p.read_text(encoding="utf-8")) if eval_sum_p.is_file() else {}
    per_image_eval = json.loads(per_img_p.read_text(encoding="utf-8")) if per_img_p.is_file() else {}

    val_rows = _read_metrics_csv(danh_gia_dir / "val_metrics.csv")
    test_rows = _read_metrics_csv(danh_gia_dir / "test_metrics.csv")

    results_png = danh_gia_dir / "results.png"
    if not results_png.is_file() and (rdir / "results.png").is_file():
        results_png = rdir / "results.png"

    best_pt = rdir / "weights" / "best.pt"
    return {
        "run_dir": str(rdir),
        "run_name": rdir.name,
        "best_pt": str(best_pt) if best_pt.is_file() else None,
        "danh_gia_dir": str(danh_gia_dir),
        "run_info": run_info,
        "eval_summary": eval_summary,
        "names": eval_summary.get("names") or run_info.get("names") or [],
        "val_rows": val_rows,
        "test_rows": test_rows,
        "has_test": bool(test_rows),
        "per_image_eval": per_image_eval,
        "charts": {
            "results_png": str(results_png) if results_png.is_file() else None,
            "class_comparison_val": str(danh_gia_dir / "class_comparison_val.png")
            if (danh_gia_dir / "class_comparison_val.png").is_file()
            else None,
            "class_comparison_test": str(danh_gia_dir / "class_comparison_test.png")
            if (danh_gia_dir / "class_comparison_test.png").is_file()
            else None,
            "confusion_matrix_val": str(danh_gia_dir / "confusion_matrix_val.png")
            if (danh_gia_dir / "confusion_matrix_val.png").is_file()
            else None,
            "confusion_matrix_val_norm": str(danh_gia_dir / "confusion_matrix_val_normalized.png")
            if (danh_gia_dir / "confusion_matrix_val_normalized.png").is_file()
            else None,
            "confusion_matrix_test": str(danh_gia_dir / "confusion_matrix_test.png")
            if (danh_gia_dir / "confusion_matrix_test.png").is_file()
            else None,
            "confusion_matrix_test_norm": str(danh_gia_dir / "confusion_matrix_test_normalized.png")
            if (danh_gia_dir / "confusion_matrix_test_normalized.png").is_file()
            else None,
        },
    }


def render_gt_vs_pred_panel(
    image_entry: dict,
    names: list[str],
    out_path: str | Path,
    conf_thres: float,
    match_iou: float,
    focus_class_name: str = "",
) -> Path:
    """Vẽ ảnh so sánh: bên trái là nhãn đúng của Khang, bên phải là YOLO dự đoán."""
    img_bgr = read_image_bgr(image_entry["image_path"])
    if img_bgr is None:
        raise FileNotFoundError(f"Không đọc được ảnh mẫu: {image_entry['image_path']}")
    h, w = img_bgr.shape[:2]
    lbl_p = Path(image_entry["label_path"]) if image_entry.get("label_path") else None
    gt_boxes = load_gt_boxes_px(lbl_p, w, h) if lbl_p else []
    pred_boxes = list(image_entry.get("preds") or [])

    left = draw_yolo_boxes(
        img_bgr,
        gt_boxes,
        names,
        header_title=f"Nhan dung cua Khang (GT) | {image_entry['image_name']}",
    )
    right = draw_yolo_boxes(
        img_bgr,
        pred_boxes,
        names,
        header_title=f"YOLO du doan (conf>={conf_thres:.2f}, IoU>={match_iou:.2f}) | {focus_class_name}",
    )
    panel = cv2.hconcat([left, right])
    out_p = Path(out_path)
    write_image_bgr(out_p, panel)
    return out_p
