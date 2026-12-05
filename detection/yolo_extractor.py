"""Đóng gói suy luận YOLO11 và trích xuất chuỗi đặc trưng (T, 25) từ video.

Giữ nguyên 100% logic tiền xử lý của Huy (src/predictor.py) đã dùng khi bàn giao
dữ liệu cho MS-TCN của Mạnh:
- Lấy mẫu đều ở tần suất 5.0 Hz (t = tick_idx / 5.0, mỗi bước 0.2 giây).
- Ưu tiên mốc thời gian thực CAP_PROP_POS_MSEC (hỗ trợ video VFR), dự phòng
  bằng frame_idx / source_fps.
- Ngưỡng suy luận cố định: confidence >= 0.35, NMS IoU = 0.45.
- Vector đặc trưng 25 chiều theo đúng thứ tự:
  [total_detections, <lớp>_count, <lớp>_max_conf, <lớp>_present] cho 8 lớp YOLO.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Callable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YOLO_WEIGHTS = PROJECT_ROOT / "models" / "yolo11" / "best.pt"
DEFAULT_FEATURE_SCHEMA = PROJECT_ROOT / "models" / "yolo11" / "feature_schema.json"

DEFAULT_SAMPLE_HZ = 5.0
DEFAULT_CONFIDENCE = 0.35
DEFAULT_NMS_IOU = 0.45

SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")

# Đúng thứ tự 8 lớp vật thể trong models/yolo11/best.pt và feature_schema.json.
YOLO_CLASSES: tuple[str, ...] = (
    "bare_hand",
    "cotton_ball",
    "gauze",
    "gloved_hand",
    "medical_forceps",
    "medical_tape",
    "sanitizer_bottle",
    "waste_bin",
)

# Đúng thứ tự 25 cột đặc trưng cơ bản đầu vào từ features.csv của Huy.
FEATURE_COLUMNS: tuple[str, ...] = (
    "total_detections",
    *(
        column
        for class_name in YOLO_CLASSES
        for column in (
            f"{class_name}_count",
            f"{class_name}_max_conf",
            f"{class_name}_present",
        )
    ),
)

# Đúng thứ tự 16 cột trong detections.csv của Huy (dùng cho 21 đặc trưng tương tác MS-TCN).
DETECTION_COLUMNS: tuple[str, ...] = (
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
)

# Bảng màu BGR cố định theo mã lớp (giữ đồng bộ với src/config.py của Huy).
_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (255, 115, 29),
    (0, 200, 83),
    (40, 40, 235),
    (0, 215, 255),
    (210, 60, 210),
    (255, 200, 0),
    (0, 140, 255),
    (180, 105, 255),
)


@dataclass
class FeatureBundle:
    """Gói đặc trưng YOLO11 theo trục thời gian để truyền sang MS-TCN."""

    video_id: str
    features: np.ndarray
    feature_columns: tuple[str, ...]
    timestamps: np.ndarray
    missing_mask: np.ndarray
    fps: float
    source_fps: float
    duration_s: float
    class_names: tuple[str, ...]
    total_frames: int
    total_detections: int
    features_df: pd.DataFrame
    detections_df: pd.DataFrame | None = None
    overlay_video_path: Path | None = None


def select_torch_device() -> str:
    """Tự động chọn GPU NVIDIA (cuda) nếu có, ngược lại dùng CPU."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _ultralytics_device_arg(device: str | None) -> str:
    """Chuyển tên thiết bị sang tham số mà Ultralytics YOLO chấp nhận."""
    resolved = (device or select_torch_device()).strip().lower()
    if resolved.startswith("cuda"):
        return "0"
    return "cpu"


def _sanitize_video_id(raw_stem: str) -> str:
    """Chuẩn hóa video_id từ tên tệp video (bỏ đuôi .mp4 lặp và ký tự đặc biệt)."""
    cleaned = raw_stem.strip()
    if cleaned.lower().endswith(".mp4"):
        cleaned = cleaned[:-4]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned).strip("._-")
    return cleaned or "uploaded_video"


def _slug_class_name(name: str, used: set[str], class_id: int) -> str:
    """Tạo tiền tố tên cột từ tên lớp YOLO, giống hệt hàm _slug_class_col của Huy."""
    slug = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_").lower()
    if not slug:
        slug = f"class_{class_id}"
    candidate = f"{slug}_{class_id}" if slug in used else slug
    used.add(candidate)
    return candidate


def build_feature_columns(class_names: tuple[str, ...]) -> tuple[str, ...]:
    """Sinh đúng danh sách 25 tên cột đặc trưng từ danh sách lớp YOLO."""
    used: set[str] = set()
    columns = ["total_detections"]
    for class_id, name in enumerate(class_names):
        slug = _slug_class_name(name, used, class_id)
        columns.extend([f"{slug}_count", f"{slug}_max_conf", f"{slug}_present"])
    return tuple(columns)


def load_feature_schema(schema_path: str | Path = DEFAULT_FEATURE_SCHEMA) -> dict[str, Any]:
    """Đọc tệp feature_schema.json của Huy (nếu tồn tại) để đối chiếu tham số trích xuất."""
    path = Path(schema_path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_model_class_names(model: Any) -> tuple[str, ...]:
    """Trích danh sách tên lớp đúng thứ tự class_id từ đối tượng Ultralytics YOLO."""
    raw_names = getattr(model, "names", None)
    if isinstance(raw_names, dict):
        ordered_ids = sorted(int(key) for key in raw_names)
        return tuple(
            str(raw_names[idx] if idx in raw_names else raw_names[str(idx)])
            for idx in ordered_ids
        )
    if isinstance(raw_names, (list, tuple)):
        return tuple(str(item) for item in raw_names)
    raise ValueError("Không đọc được danh sách tên lớp (names) từ tệp trọng số YOLO11.")


def load_yolo_model(
    weights_path: str | Path = DEFAULT_YOLO_WEIGHTS,
    device: str | None = None,
) -> tuple[Any, tuple[str, ...]]:
    """Nạp mô hình YOLO11 một lần từ tệp .pt và kiểm tra danh sách lớp.

    Args:
        weights_path: Đường dẫn tới tệp trọng số YOLO11 (mặc định models/yolo11/best.pt).
        device: Thiết bị chạy ('cuda' hoặc 'cpu'). Bỏ trống để tự phát hiện.

    Returns:
        Bộ (model, class_names) sẵn sàng cho hàm extract_features().
    """
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp trọng số YOLO11 tại '{path}'. "
            "Hãy đặt tệp best.pt của Huy vào thư mục models/yolo11/ hoặc cập nhật app_config.json."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện 'ultralytics' để chạy YOLO11. "
            "Hãy cài đặt bằng lệnh: pip install -r requirements.txt"
        ) from exc

    model = YOLO(str(path))
    _ = _ultralytics_device_arg(device)
    class_names = _read_model_class_names(model)
    return model, class_names


def _extract_boxes_from_result(
    result: Any,
    class_names: tuple[str, ...],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Đọc danh sách bounding box và chuẩn hóa tọa độ [0, 1] theo kích thước khung gốc."""
    boxes: list[dict[str, Any]] = []
    if result.boxes is None or len(result.boxes) == 0:
        return boxes

    for raw_cid, xyxy, raw_conf in zip(
        result.boxes.cls.tolist(),
        result.boxes.xyxy.tolist(),
        result.boxes.conf.tolist(),
    ):
        class_id = int(raw_cid)
        x1, y1, x2, y2 = map(float, xyxy)
        box_w = max(0.0, x2 - x1)
        box_h = max(0.0, y2 - y1)
        boxes.append(
            {
                "class_id": class_id,
                "class_name": (
                    class_names[class_id]
                    if 0 <= class_id < len(class_names)
                    else f"class_{class_id}"
                ),
                "confidence": float(raw_conf),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                # Chuẩn hóa tọa độ về [0, 1] theo đúng quy ước YOLO của Huy.
                "x_center_norm": (x1 + box_w / 2.0) / width if width > 0 else 0.0,
                "y_center_norm": (y1 + box_h / 2.0) / height if height > 0 else 0.0,
                "width_norm": box_w / width if width > 0 else 0.0,
                "height_norm": box_h / height if height > 0 else 0.0,
            }
        )
    return boxes


def _build_tick_feature_vector(
    boxes: list[dict[str, Any]],
    num_classes: int,
) -> list[float]:
    """Tạo vector 25 đặc trưng cho một mốc thời gian 0.2s (100% khớp features.csv của Huy).

    Quy ước vắng mặt: nếu lớp không xuất hiện ở mốc đó thì
    count = 0, max_conf = 0.0, present = 0.
    """
    counts: dict[int, int] = {}
    max_confs: dict[int, float] = {}
    for box in boxes:
        class_id = int(box["class_id"])
        conf = float(box["confidence"])
        counts[class_id] = counts.get(class_id, 0) + 1
        if conf > max_confs.get(class_id, 0.0):
            max_confs[class_id] = conf

    vector: list[float] = [float(len(boxes))]
    for class_id in range(num_classes):
        count = counts.get(class_id, 0)
        max_conf = max_confs.get(class_id, 0.0)
        present = 1.0 if count > 0 else 0.0
        vector.extend([float(count), round(max_conf, 4), present])
    return vector


def _draw_overlay_frame(
    frame: np.ndarray,
    boxes: list[dict[str, Any]],
    header_text: str,
) -> np.ndarray:
    """Vẽ bounding box và thanh tiêu đề lên khung hình để xuất video xem lại."""
    import cv2

    canvas = frame.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, int(round(min(height, width) / 400.0)))
    font_scale = max(0.55, min(height, width) / 1100.0)

    cv2.rectangle(canvas, (0, 0), (width, 36), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        header_text,
        (12, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    for box in boxes:
        color = _PALETTE_BGR[int(box["class_id"]) % len(_PALETTE_BGR)]
        pt1 = (int(round(box["x1"])), int(round(box["y1"])))
        pt2 = (int(round(box["x2"])), int(round(box["y2"])))
        cv2.rectangle(canvas, pt1, pt2, color, thickness)

        label = f"{box['class_name']} {box['confidence']:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_top = max(38, pt1[1] - text_h - 8)
        cv2.rectangle(
            canvas,
            (pt1[0], label_top),
            (pt1[0] + text_w + 8, label_top + text_h + 6),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (pt1[0] + 4, label_top + text_h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


def _open_overlay_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> tuple[Any, Path]:
    """Mở VideoWriter ưu tiên codec H.264 (trình duyệt đọc tốt), dự phòng mp4v/MJPG."""
    import cv2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    for codec, suffix in (("avc1", ".mp4"), ("mp4v", ".mp4"), ("MJPG", ".avi")):
        target = output_path.with_suffix(suffix)
        writer = cv2.VideoWriter(
            str(target), cv2.VideoWriter_fourcc(*codec), fps, (width, height)
        )
        if writer.isOpened():
            return writer, target
        writer.release()
    raise RuntimeError("Không khởi tạo được bộ ghi video overlay (.mp4/.avi).")


def extract_features(
    video_path: str | Path,
    weights_path: str | Path = DEFAULT_YOLO_WEIGHTS,
    *,
    video_id: str | None = None,
    model: Any | None = None,
    class_names: tuple[str, ...] | None = None,
    conf_thres: float = DEFAULT_CONFIDENCE,
    nms_iou: float = DEFAULT_NMS_IOU,
    sample_hz: float = DEFAULT_SAMPLE_HZ,
    device: str | None = None,
    render_overlay_path: str | Path | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
) -> FeatureBundle:
    """Chạy YOLO11 trên 1 tệp video và trả về chuỗi đặc trưng (T, 25) ở 5 Hz.

    Args:
        video_path: Đường dẫn tệp video đầu vào (.mp4, .mov, .avi, .mkv, .webm).
        weights_path: Đường dẫn best.pt (chỉ dùng khi chưa truyền sẵn `model`).
        video_id: Mã video dùng cho đầu ra; mặc định chuẩn hóa từ tên tệp video.
        model: Đối tượng YOLO đã cache sẵn (giúp tránh nạp lại trọng số nhiều lần).
        class_names: Danh sách tên lớp tương ứng với `model`.
        conf_thres: Ngưỡng confidence YOLO11 (mặc định 0.35 đúng theo Huy).
        nms_iou: Ngưỡng IoU cho NMS (mặc định 0.45 đúng theo Huy).
        sample_hz: Tần suất lấy mẫu theo giây (mặc định 5.0 Hz = 0.2s/mốc).
        device: 'cuda' hoặc 'cpu' (mặc định tự chọn CUDA nếu có).
        render_overlay_path: Nếu truyền đường dẫn, xuất thêm video đã vẽ bounding box.
        progress_callback: Hàm nhận (tỷ_lệ_0_1, thông_điệp) để cập nhật thanh tiến trình UI.

    Returns:
        FeatureBundle chứa features (T, 25), timestamps, missing_mask, fps và duration_s.
    """
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp video: '{path}'.")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise ValueError(
            f"Định dạng video '{path.suffix}' chưa được hỗ trợ. "
            f"Hãy dùng một trong các định dạng: {supported}."
        )
    if sample_hz <= 0:
        raise ValueError("sample_hz phải là số dương.")

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện OpenCV ('opencv-python') để đọc video. "
            "Hãy cài đặt bằng lệnh: pip install -r requirements.txt"
        ) from exc

    if model is None:
        model, resolved_classes = load_yolo_model(weights_path, device=device)
    else:
        resolved_classes = tuple(class_names) if class_names is not None else _read_model_class_names(model)

    device_arg = _ultralytics_device_arg(device)
    feature_columns = build_feature_columns(resolved_classes)
    resolved_video_id = video_id or _sanitize_video_id(path.stem)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(
            f"Không mở được tệp video '{path.name}' (tệp hỏng hoặc codec không được OpenCV hỗ trợ)."
        )

    writer = None
    actual_overlay_path: Path | None = None
    try:
        # Bật tự xoay khung hình theo metadata của điện thoại giống hệt code Huy.
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        source_fps = raw_fps if 1.0 <= raw_fps <= 240.0 else 25.0
        estimated_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        feature_vectors: list[list[float]] = []
        detection_rows: list[dict[str, Any]] = []
        tick_indices: list[int] = []
        timestamps: list[float] = []
        sampled_frame_indices: list[int] = []

        frame_idx = 0
        width = 0
        height = 0
        prev_real_pts = -1.0
        prev_t = -1e-6
        next_tick_idx = 0
        last_boxes: list[dict[str, Any]] = []
        total_detections = 0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_idx == 0:
                height, width = frame.shape[:2]
                if width <= 0 or height <= 0:
                    raise ValueError("Kích thước khung hình video không hợp lệ (0x0).")
                if render_overlay_path is not None:
                    writer, actual_overlay_path = _open_overlay_writer(
                        Path(render_overlay_path), source_fps, width, height
                    )

            # Tính mốc thời gian thực của khung hình (ưu tiên PTS cho video VFR).
            pos_sec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0) / 1000.0
            fps_sec = frame_idx / source_fps
            if (frame_idx == 0 and 0.0 <= pos_sec <= 1.0) or (pos_sec > prev_real_pts + 1e-4):
                t_sec = pos_sec
                prev_real_pts = pos_sec
            else:
                t_sec = max(fps_sec, prev_t + (1.0 / source_fps if frame_idx > 0 else 0.0))
            if t_sec < prev_t:
                t_sec = prev_t
            prev_t = t_sec

            # Chỉ chạy YOLO11 khi đến mốc lấy mẫu 5 Hz (0.0s, 0.2s, 0.4s, ...).
            due_tick = int(math.floor(t_sec * sample_hz + 1e-9))
            if frame_idx == 0 or due_tick >= next_tick_idx:
                result = model.predict(
                    frame,
                    conf=conf_thres,
                    iou=nms_iou,
                    device=device_arg,
                    verbose=False,
                )[0]
                last_boxes = _extract_boxes_from_result(result, resolved_classes, width, height)
                vector = _build_tick_feature_vector(last_boxes, len(resolved_classes))
                total_detections += len(last_boxes)

                target_end_tick = max(next_tick_idx, due_tick)
                for tick in range(next_tick_idx, target_end_tick + 1):
                    tick_time = round(tick / sample_hz, 4)
                    tick_indices.append(tick)
                    timestamps.append(round(tick_time, 3))
                    sampled_frame_indices.append(frame_idx)
                    feature_vectors.append(list(vector))

                    # Khớp đúng hành vi src/predictor.py của Huy: chỉ ghi detections.csv ở tick == target_end_tick.
                    if tick == target_end_tick:
                        for box in last_boxes:
                            detection_rows.append(
                                {
                                    "video_id": resolved_video_id,
                                    "source_video": path.name,
                                    "tick_idx": tick,
                                    "time_sec": round(tick_time, 3),
                                    "frame_idx": frame_idx,
                                    "class_id": int(box["class_id"]),
                                    "class_name": str(box["class_name"]),
                                    "confidence": round(float(box["confidence"]), 4),
                                    "x1_px": round(float(box["x1"]), 2),
                                    "y1_px": round(float(box["y1"]), 2),
                                    "x2_px": round(float(box["x2"]), 2),
                                    "y2_px": round(float(box["y2"]), 2),
                                    "x_center_norm": round(float(box["x_center_norm"]), 6),
                                    "y_center_norm": round(float(box["y_center_norm"]), 6),
                                    "width_norm": round(float(box["width_norm"]), 6),
                                    "height_norm": round(float(box["height_norm"]), 6),
                                }
                            )

                next_tick_idx = target_end_tick + 1

                if progress_callback is not None and estimated_frames > 0:
                    ratio = min(0.99, frame_idx / estimated_frames)
                    progress_callback(
                        ratio,
                        f"YOLO11: khung {frame_idx}/{estimated_frames} (t = {t_sec:.1f}s)",
                    )

            if writer is not None:
                drawn = _draw_overlay_frame(
                    frame,
                    last_boxes,
                    f"{resolved_video_id} | t={t_sec:.2f}s | YOLO11 conf>={conf_thres:.2f}",
                )
                writer.write(drawn)

            frame_idx += 1

        if frame_idx == 0 or not feature_vectors:
            raise ValueError(
                f"Video '{path.name}' không đọc được khung hình hợp lệ nào (0 frame)."
            )
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    features_array = np.asarray(feature_vectors, dtype=np.float32)
    timestamps_array = np.asarray(timestamps, dtype=np.float64)
    # Các mốc không phát hiện bất kỳ vật thể nào (total_detections == 0) được đánh dấu thiếu dữ liệu.
    missing_mask = features_array[:, 0] == 0.0
    duration_s = round(max(float(prev_t), float(timestamps_array[-1]) + 1.0 / sample_hz), 3)

    features_df = pd.DataFrame(features_array, columns=list(feature_columns))
    features_df.insert(0, "source_frame_index", sampled_frame_indices)
    features_df.insert(0, "time_s", timestamps_array)
    features_df.insert(0, "tick_idx", tick_indices)
    features_df.insert(0, "video_id", resolved_video_id)

    detections_df = pd.DataFrame(detection_rows, columns=list(DETECTION_COLUMNS))

    if progress_callback is not None:
        progress_callback(1.0, f"YOLO11 hoàn tất: {len(timestamps_array)} mốc ({duration_s:.1f}s)")

    return FeatureBundle(
        video_id=resolved_video_id,
        features=features_array,
        feature_columns=feature_columns,
        timestamps=timestamps_array,
        missing_mask=missing_mask,
        fps=float(sample_hz),
        source_fps=round(source_fps, 4),
        duration_s=duration_s,
        class_names=resolved_classes,
        total_frames=frame_idx,
        total_detections=total_detections,
        features_df=features_df,
        detections_df=detections_df,
        overlay_video_path=actual_overlay_path,
    )
