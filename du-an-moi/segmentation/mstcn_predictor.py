"""Suy luận MS-TCN từ đặc trưng YOLO11 (25 cơ bản + 21 tương tác) và hậu xử lý gộp đoạn.

Luồng xử lý khớp 100% logic của Mạnh (`phancuamanh/mstcn/infer_mstcn.py`,
`b1_du_lieu.py`, `b4_mo_hinh.py`, `b6_danh_gia.py`):
1. Tính 21 đặc trưng tương tác không gian–thời gian từ `features` và `detections`
   (nếu bảng đầu vào chưa có sẵn đủ 46 cột).
2. Chuẩn hóa 46 cột đặc trưng bằng đúng `StandardScaler` đã fit trên tập train.
3. Chuyển vị ma trận (T, 46) -> tensor (1, 46, T) và đưa qua mạng MS-TCN 3 giai đoạn
   (64 kênh, 7 tầng giãn nở, GroupNorm).
4. Lấy softmax của giai đoạn cuối [-1], làm mượt chuỗi xác suất bằng cửa sổ tam giác
   (`smoothing_window = 5`) và lọc các đoạn nhiễu ngắn theo ngưỡng tối thiểu từng lớp
   (`min_duration_by_action`).
5. Gộp các mốc liên tiếp cùng nhãn thành đoạn `[start_s, end_s]` và gắn `quality`:
   `"uncertain"` nếu `confidence < nguong` (mặc định 0.85) hoặc `>= 80%` mốc trong đoạn
   không thấy vật thể (`total_detections == 0`), ngược lại `"ok"`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from detection.yolo_extractor import FeatureBundle, select_torch_device


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MSTCN_DIR = PROJECT_ROOT / "models" / "mstcn"

# Đúng danh sách 8 nhãn hành động theo đúng thứ tự chỉ số lớp trong mstcn_best.pt.
ACTION_CLASSES: tuple[str, ...] = (
    "background",
    "rubbing_hands",
    "donning_gloves",
    "wiping_wound",
    "placing_gauze",
    "taping",
    "doffing_gloves",
    "disposing_materials",
)

# 21 đặc trưng tương tác không gian–thời gian (khớp COT_TUONG_TAC trong b1_du_lieu.py).
INTERACTION_FEATURE_COLUMNS: tuple[str, ...] = (
    "bare_hand_pair_dist",
    "bare_hand_overlap_iou",
    "hand_to_sanitizer_dist",
    "bare_to_gloved_dist",
    "bare_gloved_ratio",
    "delta_gloved_ratio_1s",
    "delta_gloved_ratio_2s",
    "forceps_to_cotton_dist",
    "hand_to_cotton_dist",
    "cotton_speed",
    "forceps_to_gauze_dist",
    "hand_to_gauze_dist",
    "gauze_speed",
    "gauze_area",
    "hand_to_tape_dist",
    "tape_to_gauze_dist",
    "tape_speed",
    "hand_to_bin_dist",
    "item_to_bin_dist",
    "hand_speed",
    "rel_time",
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "video_id",
    "start_s",
    "end_s",
    "action",
    "confidence",
    "quality",
)

DEFAULT_DIST = 1.5
# Ngưỡng mặc định từ phancuamanh/mstcn/outputs/config.json.
DEFAULT_CONFIDENCE_THRESHOLD = 0.85
DEFAULT_SMOOTHING_WINDOW = 5
DEFAULT_MIN_DURATION_BY_ACTION: dict[str, float] = {
    "background": 0.6,
    "disposing_materials": 0.6,
    "default": 0.8,
}
# Nếu >= 80% mốc trong đoạn không phát hiện vật thể nào thì coi là thiếu dữ liệu quan sát.
DEFAULT_MISSING_RATIO_THRESHOLD = 0.80


@dataclass
class MSTCNBundle:
    """Trọng số MS-TCN, bộ chuẩn hóa StandardScaler và siêu dữ liệu đã nạp sẵn."""

    model: Any
    scaler: Any
    action_classes: tuple[str, ...]
    feature_columns: tuple[str, ...]
    confidence_threshold: float
    device: str
    config: dict[str, Any]
    smoothing_window: int = DEFAULT_SMOOTHING_WINDOW
    min_duration_by_action: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_MIN_DURATION_BY_ACTION)
    )


def _min_pair_dist(
    boxes_a: list[tuple[float, float, float, float]],
    boxes_b: list[tuple[float, float, float, float]],
) -> float:
    if not boxes_a or not boxes_b:
        return DEFAULT_DIST
    best = DEFAULT_DIST
    for xa, ya, _, _ in boxes_a:
        for xb, yb, _, _ in boxes_b:
            d = float(np.hypot(xa - xb, ya - yb))
            if d < best:
                best = d
    return best


def _box_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0
    ax2, ay2 = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0
    bx2, by2 = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] * a[3])
    area_b = max(0.0, b[2] * b[3])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _primary_center(
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float] | None:
    if not boxes:
        return None
    xs = [b[0] for b in boxes]
    ys = [b[1] for b in boxes]
    return (float(np.mean(xs)), float(np.mean(ys)))


def compute_interaction_features(
    features_df: pd.DataFrame,
    detections_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tính 21 đặc trưng tương tác không gian–thời gian (khớp tinh_dac_trung_tuong_tac của Mạnh)."""
    df = features_df.sort_values("time_s").reset_index(drop=True).copy()
    n = len(df)

    bare_c = df["bare_hand_count"].fillna(0).to_numpy(dtype=np.float32)
    gloved_c = df["gloved_hand_count"].fillna(0).to_numpy(dtype=np.float32)
    ratio = (gloved_c - bare_c) / (gloved_c + bare_c + 1.0)

    ratio_s = pd.Series(ratio)
    delta_1s = (ratio_s.shift(-5).bfill() - ratio_s.shift(5).ffill()).fillna(0.0).to_numpy(dtype=np.float32)
    delta_2s = (ratio_s.shift(-10).bfill() - ratio_s.shift(10).ffill()).fillna(0.0).to_numpy(dtype=np.float32)
    rel_time = np.linspace(0.0, 1.0, n, dtype=np.float32) if n > 1 else np.zeros(n, dtype=np.float32)

    cols_data: dict[str, np.ndarray] = {
        "bare_hand_pair_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "bare_hand_overlap_iou": np.zeros(n, dtype=np.float32),
        "hand_to_sanitizer_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "bare_to_gloved_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "bare_gloved_ratio": ratio,
        "delta_gloved_ratio_1s": delta_1s,
        "delta_gloved_ratio_2s": delta_2s,
        "forceps_to_cotton_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "hand_to_cotton_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "cotton_speed": np.zeros(n, dtype=np.float32),
        "forceps_to_gauze_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "hand_to_gauze_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "gauze_speed": np.zeros(n, dtype=np.float32),
        "gauze_area": np.zeros(n, dtype=np.float32),
        "hand_to_tape_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "tape_to_gauze_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "tape_speed": np.zeros(n, dtype=np.float32),
        "hand_to_bin_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "item_to_bin_dist": np.full(n, DEFAULT_DIST, dtype=np.float32),
        "hand_speed": np.zeros(n, dtype=np.float32),
        "rel_time": rel_time,
    }

    if detections_df is not None and not detections_df.empty:
        det = detections_df.copy()
        time_col = "time_sec" if "time_sec" in det.columns else "time_s"
        det["_t_key"] = np.round(det[time_col].astype(float), 2)
        grouped: dict[float, dict[str, list[tuple[float, float, float, float]]]] = {}
        for t_key, group in det.groupby("_t_key"):
            by_cls: dict[str, list[tuple[float, float, float, float]]] = {}
            for row in group.itertuples(index=False):
                by_cls.setdefault(row.class_name, []).append(
                    (
                        float(row.x_center_norm),
                        float(row.y_center_norm),
                        float(row.width_norm),
                        float(row.height_norm),
                    )
                )
            grouped[float(t_key)] = by_cls

        prev_centers: dict[str, tuple[float, float] | None] = {
            "hand": None,
            "cotton": None,
            "gauze": None,
            "tape": None,
        }

        time_keys = np.round(df["time_s"].astype(float).to_numpy(), 2)
        for idx, t_key in enumerate(time_keys):
            by_cls = grouped.get(float(t_key), {})
            bare = by_cls.get("bare_hand", [])
            gloved = by_cls.get("gloved_hand", [])
            hands = bare + gloved
            sanitizer = by_cls.get("sanitizer_bottle", [])
            forceps = by_cls.get("medical_forceps", [])
            cotton = by_cls.get("cotton_ball", [])
            gauze = by_cls.get("gauze", [])
            tape = by_cls.get("medical_tape", [])
            waste_bin = by_cls.get("waste_bin", [])

            if len(bare) >= 2:
                best_d = DEFAULT_DIST
                best_iou = 0.0
                for i in range(len(bare)):
                    for j in range(i + 1, len(bare)):
                        d = float(np.hypot(bare[i][0] - bare[j][0], bare[i][1] - bare[j][1]))
                        if d < best_d:
                            best_d = d
                        iou = _box_iou(bare[i], bare[j])
                        if iou > best_iou:
                            best_iou = iou
                cols_data["bare_hand_pair_dist"][idx] = best_d
                cols_data["bare_hand_overlap_iou"][idx] = best_iou

            cols_data["hand_to_sanitizer_dist"][idx] = _min_pair_dist(hands, sanitizer)
            cols_data["bare_to_gloved_dist"][idx] = _min_pair_dist(bare, gloved)
            cols_data["forceps_to_cotton_dist"][idx] = _min_pair_dist(forceps, cotton)
            cols_data["hand_to_cotton_dist"][idx] = _min_pair_dist(hands, cotton)
            cols_data["forceps_to_gauze_dist"][idx] = _min_pair_dist(forceps, gauze)
            cols_data["hand_to_gauze_dist"][idx] = _min_pair_dist(hands, gauze)
            if gauze:
                cols_data["gauze_area"][idx] = max(b[2] * b[3] for b in gauze)
            cols_data["hand_to_tape_dist"][idx] = _min_pair_dist(hands, tape)
            cols_data["tape_to_gauze_dist"][idx] = _min_pair_dist(tape, gauze)
            cols_data["hand_to_bin_dist"][idx] = _min_pair_dist(hands, waste_bin)
            cols_data["item_to_bin_dist"][idx] = _min_pair_dist(cotton + gauze + gloved, waste_bin)

            cur_centers = {
                "hand": _primary_center(hands),
                "cotton": _primary_center(cotton),
                "gauze": _primary_center(gauze),
                "tape": _primary_center(tape),
            }
            for key, col_name in (
                ("hand", "hand_speed"),
                ("cotton", "cotton_speed"),
                ("gauze", "gauze_speed"),
                ("tape", "tape_speed"),
            ):
                c_now = cur_centers[key]
                c_prev = prev_centers[key]
                if c_now is not None and c_prev is not None:
                    cols_data[col_name][idx] = float(
                        np.hypot(c_now[0] - c_prev[0], c_now[1] - c_prev[1])
                    )
                prev_centers[key] = c_now

    for col_name, values in cols_data.items():
        df[col_name] = values

    return df


def smooth_probabilities(
    probs: np.ndarray,
    window: int = DEFAULT_SMOOTHING_WINDOW,
) -> np.ndarray:
    """Làm mượt ma trận xác suất (C, T) bằng cửa sổ tam giác có tâm (khớp lam_muot_xac_suat)."""
    if window <= 1 or probs.shape[1] < 3:
        return probs
    half = window // 2
    kernel = np.array([half + 1 - abs(i - half) for i in range(window)], dtype=np.float32)
    kernel /= kernel.sum()
    smoothed = np.empty_like(probs, dtype=np.float32)
    for c in range(probs.shape[0]):
        padded = np.pad(probs[c], (half, half), mode="edge")
        smoothed[c] = np.convolve(padded, kernel, mode="valid")
    return smoothed


def filter_short_segments(
    labels: list[str],
    confs: list[float],
    tick_s: float = 0.2,
    min_dur_map: Mapping[str, float] | None = None,
) -> list[str]:
    """Gộp các đoạn nhiễu lẻ ngắn hơn ngưỡng tối thiểu từng lớp (khớp loc_doan_nhieu_ngan)."""
    if not labels:
        return labels
    dur_map = dict(min_dur_map) if min_dur_map is not None else dict(DEFAULT_MIN_DURATION_BY_ACTION)
    out = list(labels)

    for _ in range(3):
        segs: list[list[Any]] = []
        start = 0
        for i in range(1, len(out) + 1):
            if i == len(out) or out[i] != out[start]:
                segs.append([start, i, out[start], float(np.mean(confs[start:i]))])
                start = i
        if len(segs) <= 1:
            break

        changed = False
        for idx, (st, ed, act, _) in enumerate(segs):
            dur = (ed - st) * tick_s
            min_dur = float(dur_map.get(act, dur_map.get("default", 0.8)))
            if dur + 1e-6 < min_dur:
                left = segs[idx - 1] if idx > 0 else None
                right = segs[idx + 1] if idx + 1 < len(segs) else None
                if left and right and left[2] == right[2]:
                    target_act = left[2]
                elif left and right:
                    target_act = left[2] if left[3] >= right[3] else right[2]
                elif left:
                    target_act = left[2]
                elif right:
                    target_act = right[2]
                else:
                    continue
                for k in range(st, ed):
                    out[k] = target_act
                changed = True
        if not changed:
            break

    return out


def _resolve_model_files(weights_path: str | Path) -> tuple[Path, Path, Path]:
    """Xác định vị trí mstcn_best.pt, scaler.joblib và config.json từ thư mục hoặc tệp .pt."""
    path = Path(weights_path)
    if path.is_dir():
        checkpoint_path = path / "mstcn_best.pt"
        model_dir = path
    else:
        checkpoint_path = path
        model_dir = path.parent
    return checkpoint_path, model_dir / "scaler.joblib", model_dir / "config.json"


def load_mstcn_bundle(
    weights_path: str | Path = DEFAULT_MSTCN_DIR,
    device: str | None = None,
) -> MSTCNBundle:
    """Nạp mô hình MS-TCN, StandardScaler và config.json một lần để tái sử dụng."""
    checkpoint_path, scaler_path, config_path = _resolve_model_files(weights_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy trọng số MS-TCN tại '{checkpoint_path}'. "
            "Hãy đặt mstcn_best.pt của Mạnh vào thư mục models/mstcn/."
        )
    if not scaler_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy bộ chuẩn hóa StandardScaler tại '{scaler_path}'. "
            "Hãy đặt scaler.joblib cùng thư mục với mstcn_best.pt."
        )

    try:
        import joblib
        import torch
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện 'torch' hoặc 'joblib'/'scikit-learn' để chạy MS-TCN. "
            "Hãy cài đặt bằng lệnh: pip install -r requirements-b4.txt"
        ) from exc

    from segmentation.mstcn_model import MSTCN

    resolved_device = (device or select_torch_device()).strip().lower()
    torch_device = torch.device(resolved_device)

    checkpoint = torch.load(checkpoint_path, map_location=torch_device, weights_only=True)
    scaler = joblib.load(scaler_path)
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )

    action_classes = tuple(checkpoint["hanh_dong"])
    feature_columns = tuple(checkpoint["cot_dac_trung"])
    if set(action_classes) != set(ACTION_CLASSES) or len(action_classes) != len(ACTION_CLASSES):
        raise ValueError(
            "Danh sách nhãn hành động trong checkpoint MS-TCN không khớp đúng 8 nhãn chuẩn."
        )

    so_kenh = int(checkpoint.get("so_kenh", config.get("so_kenh", 64)))
    so_tang = int(checkpoint.get("so_tang", config.get("so_tang", 7)))
    dropout = float(checkpoint.get("dropout", 0.3))
    confidence_threshold = float(
        config.get("uncertainty_threshold", {}).get("nguong", DEFAULT_CONFIDENCE_THRESHOLD)
    )
    smoothing_window = int(config.get("smoothing_window", DEFAULT_SMOOTHING_WINDOW))
    raw_min_dur = config.get("min_duration_by_action", DEFAULT_MIN_DURATION_BY_ACTION)
    min_duration_by_action = {str(k): float(v) for k, v in raw_min_dur.items()}

    model = MSTCN(
        len(feature_columns),
        len(action_classes),
        so_kenh=so_kenh,
        so_tang=so_tang,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(torch_device)
    model.eval()

    return MSTCNBundle(
        model=model,
        scaler=scaler,
        action_classes=action_classes,
        feature_columns=feature_columns,
        confidence_threshold=confidence_threshold,
        device=resolved_device,
        config=config,
        smoothing_window=smoothing_window,
        min_duration_by_action=min_duration_by_action,
    )


def merge_tick_predictions(
    video_id: str,
    timestamps: np.ndarray,
    actions: list[str],
    confidences: np.ndarray,
    missing_mask: np.ndarray,
    *,
    step_s: float = 0.2,
    duration_s: float | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    confidence_threshold_by_action: Mapping[str, float] | None = None,
    missing_ratio_threshold: float = DEFAULT_MISSING_RATIO_THRESHOLD,
) -> pd.DataFrame:
    """Gộp các mốc thời gian liên tiếp cùng nhãn thành bảng đoạn đúng 6 cột.

    Quy tắc gán quality (khớp infer_mstcn.py):
    - `"uncertain"` nếu `seg_conf < action_threshold` hoặc `seg_missing_ratio >= 0.80`.
    - Ngược lại `"ok"`.
    """
    if len(timestamps) == 0 or len(actions) == 0:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS))

    if len(timestamps) > 1:
        median_step = float(np.median(np.diff(timestamps)))
        effective_step = median_step if np.isfinite(median_step) and median_step > 0 else step_s
    else:
        effective_step = step_s if step_s > 0 else 0.2

    rows: list[dict[str, Any]] = []
    start_idx = 0
    total = len(actions)

    for idx in range(1, total + 1):
        if idx == total or actions[idx] != actions[start_idx]:
            action = actions[start_idx]
            seg_conf = float(np.mean(confidences[start_idx:idx]))
            seg_missing_ratio = float(np.mean(missing_mask[start_idx:idx]))

            action_threshold = (
                float(confidence_threshold_by_action[action])
                if confidence_threshold_by_action and action in confidence_threshold_by_action
                else float(confidence_threshold)
            )

            quality = (
                "uncertain"
                if (seg_conf < action_threshold or seg_missing_ratio >= missing_ratio_threshold)
                else "ok"
            )

            start_s = round(float(timestamps[start_idx]), 3)
            end_s = round(float(timestamps[idx - 1]) + effective_step, 3)
            if duration_s is not None:
                end_s = min(end_s, round(float(duration_s), 3))

            if end_s > start_s:
                rows.append(
                    {
                        "video_id": str(video_id),
                        "start_s": start_s,
                        "end_s": end_s,
                        "action": action,
                        "confidence": round(seg_conf, 4),
                        "quality": quality,
                    }
                )
            start_idx = idx

    return pd.DataFrame(rows, columns=list(OUTPUT_COLUMNS))


def _filter_detections_for_video(
    detections_df: pd.DataFrame | None,
    video_id: str,
) -> pd.DataFrame | None:
    if detections_df is None or detections_df.empty:
        return None
    det = detections_df.copy()
    if "video_id" in det.columns:
        det["video_id"] = det["video_id"].astype(str).str.removesuffix(".mp4")
        return det[det["video_id"] == video_id]
    return det


def _prepare_feature_inputs(
    feature_bundle: FeatureBundle | pd.DataFrame,
    feature_columns: tuple[str, ...],
    video_id: str | None,
    detections_df: pd.DataFrame | None = None,
) -> tuple[str, pd.DataFrame, np.ndarray, np.ndarray, float, float | None]:
    """Chuẩn hóa đầu vào từ FeatureBundle (YOLO11 trực tiếp) hoặc DataFrame (features.csv)."""
    if isinstance(feature_bundle, FeatureBundle):
        df = feature_bundle.features_df.copy()
        resolved_id = video_id or feature_bundle.video_id
        det_source = detections_df if detections_df is not None else feature_bundle.detections_df
        if any(col not in df.columns for col in feature_columns):
            det_vid = _filter_detections_for_video(det_source, resolved_id)
            df = compute_interaction_features(df, det_vid)

        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"FeatureBundle thiếu cột đặc trưng cho MS-TCN: {missing}")

        timestamps = df["time_s"].to_numpy(dtype=np.float64)
        missing_mask = df["total_detections"].fillna(0).to_numpy(dtype=np.float64) == 0.0
        step_s = 1.0 / feature_bundle.fps if feature_bundle.fps > 0 else 0.2
        return (
            resolved_id,
            df[list(feature_columns)],
            timestamps,
            missing_mask,
            step_s,
            feature_bundle.duration_s,
        )

    if isinstance(feature_bundle, pd.DataFrame):
        df = feature_bundle.copy()
        if "time_sec" in df.columns and "time_s" not in df.columns:
            df = df.rename(columns={"time_sec": "time_s"})
        if "source_frame_idx" in df.columns and "source_frame_index" not in df.columns:
            df = df.rename(columns={"source_frame_idx": "source_frame_index"})
        if "time_s" not in df.columns:
            raise ValueError("DataFrame đặc trưng cần có cột 'time_s' hoặc 'time_sec'.")

        df = df.sort_values("time_s").reset_index(drop=True)
        resolved_id = video_id or (
            str(df["video_id"].iloc[0]).removesuffix(".mp4")
            if "video_id" in df.columns and not df.empty
            else "uploaded_video"
        )
        if any(col not in df.columns for col in feature_columns):
            det_vid = _filter_detections_for_video(detections_df, resolved_id)
            df = compute_interaction_features(df, det_vid)

        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"DataFrame đặc trưng thiếu các cột cho MS-TCN: {missing}")

        timestamps = df["time_s"].to_numpy(dtype=np.float64)
        missing_mask = df["total_detections"].fillna(0).to_numpy(dtype=np.float64) == 0.0
        return resolved_id, df[list(feature_columns)], timestamps, missing_mask, 0.2, None

    raise TypeError("feature_bundle phải là FeatureBundle hoặc pandas.DataFrame.")


def predict_segments_with_ticks(
    feature_bundle: FeatureBundle | pd.DataFrame,
    weights_path: str | Path = DEFAULT_MSTCN_DIR,
    video_id: str | None = None,
    *,
    detections_df: pd.DataFrame | None = None,
    model_bundle: MSTCNBundle | None = None,
    confidence_threshold: float | None = None,
    confidence_threshold_by_action: Mapping[str, float] | None = None,
    smoothing_window: int | None = None,
    min_duration_by_action: Mapping[str, float] | None = None,
    missing_ratio_threshold: float = DEFAULT_MISSING_RATIO_THRESHOLD,
    duration_s: float | None = None,
    device: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy MS-TCN và trả về đồng thời (bảng_đoạn_6_cột, bảng_theo_mốc_0.2s)."""
    bundle = model_bundle or load_mstcn_bundle(weights_path, device=device)

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện 'torch' để suy luận MS-TCN. "
            "Hãy cài đặt bằng lệnh: pip install -r requirements-b4.txt"
        ) from exc

    resolved_id, feature_df, timestamps, missing_mask, step_s, bundle_duration = (
        _prepare_feature_inputs(
            feature_bundle,
            bundle.feature_columns,
            video_id,
            detections_df=detections_df,
        )
    )
    if feature_df.empty:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS)), pd.DataFrame(
            columns=["video_id", "time_s", "action", "confidence", "is_missing"]
        )

    # Chuẩn hóa StandardScaler fit trên tập train rồi chuyển vị về (1, 46, T).
    scaled = bundle.scaler.transform(feature_df)
    x_tensor = torch.tensor(scaled.T, dtype=torch.float32).unsqueeze(0).to(bundle.device)

    with torch.no_grad():
        logits = bundle.model(x_tensor)[-1][0]
        probs_raw = torch.softmax(logits, dim=0).cpu().numpy()

    effective_smooth_window = (
        bundle.smoothing_window if smoothing_window is None else int(smoothing_window)
    )
    probs_smooth = smooth_probabilities(probs_raw, window=effective_smooth_window)
    tick_cls = probs_smooth.argmax(axis=0)
    confidences = probs_smooth.max(axis=0).astype(np.float64)
    raw_actions = [bundle.action_classes[int(idx)] for idx in tick_cls.tolist()]

    if len(timestamps) > 1:
        median_step = float(np.median(np.diff(timestamps)))
        effective_step = median_step if np.isfinite(median_step) and median_step > 0 else step_s
    else:
        effective_step = step_s if step_s > 0 else 0.2

    effective_min_dur = (
        bundle.min_duration_by_action
        if min_duration_by_action is None
        else min_duration_by_action
    )
    actions = filter_short_segments(
        raw_actions,
        confidences.tolist(),
        tick_s=effective_step,
        min_dur_map=effective_min_dur,
    )

    ticks_df = pd.DataFrame(
        {
            "video_id": resolved_id,
            "time_s": timestamps,
            "action": actions,
            "confidence": np.round(confidences, 4),
            "is_missing": missing_mask,
        }
    )

    effective_threshold = (
        bundle.confidence_threshold
        if confidence_threshold is None
        else float(confidence_threshold)
    )
    effective_duration = duration_s if duration_s is not None else bundle_duration

    segments_df = merge_tick_predictions(
        video_id=resolved_id,
        timestamps=timestamps,
        actions=actions,
        confidences=confidences,
        missing_mask=missing_mask,
        step_s=effective_step,
        duration_s=effective_duration,
        confidence_threshold=effective_threshold,
        confidence_threshold_by_action=confidence_threshold_by_action,
        missing_ratio_threshold=missing_ratio_threshold,
    )
    return segments_df, ticks_df


def predict_segments(
    feature_bundle: FeatureBundle | pd.DataFrame,
    weights_path: str | Path = DEFAULT_MSTCN_DIR,
    video_id: str | None = None,
    *,
    detections_df: pd.DataFrame | None = None,
    model_bundle: MSTCNBundle | None = None,
    confidence_threshold: float | None = None,
    confidence_threshold_by_action: Mapping[str, float] | None = None,
    smoothing_window: int | None = None,
    min_duration_by_action: Mapping[str, float] | None = None,
    missing_ratio_threshold: float = DEFAULT_MISSING_RATIO_THRESHOLD,
    duration_s: float | None = None,
    device: str | None = None,
) -> pd.DataFrame:
    """Chạy MS-TCN và trả về DataFrame đúng 6 cột: video_id, start_s, end_s, action, confidence, quality."""
    segments_df, _ = predict_segments_with_ticks(
        feature_bundle=feature_bundle,
        weights_path=weights_path,
        video_id=video_id,
        detections_df=detections_df,
        model_bundle=model_bundle,
        confidence_threshold=confidence_threshold,
        confidence_threshold_by_action=confidence_threshold_by_action,
        smoothing_window=smoothing_window,
        min_duration_by_action=min_duration_by_action,
        missing_ratio_threshold=missing_ratio_threshold,
        duration_s=duration_s,
        device=device,
    )
    return segments_df
