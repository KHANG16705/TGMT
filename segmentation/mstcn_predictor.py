"""Suy luận MS-TCN từ đặc trưng YOLO11 và hậu xử lý gộp đoạn cho FSM.

Luồng xử lý giữ nguyên 100% logic của Mạnh (mstcn/infer_mstcn.py):
1. Chuẩn hóa 25 cột đặc trưng bằng đúng `StandardScaler` đã fit trên tập train.
2. Chuyển vị ma trận (T, 25) -> tensor (1, 25, T) và đưa qua mạng MS-TCN 3 giai đoạn.
3. Lấy softmax của giai đoạn cuối cùng [-1] để thu nhãn và độ tin cậy tại từng mốc 0.2s.
4. Gộp các mốc liên tiếp có cùng nhãn hành động thành đoạn [start_s, end_s].
5. Chuẩn hóa chất lượng quan sát (`quality`): gắn `"partial"` khi >= 80% mốc trong đoạn
   không thấy vật thể (missing_mask) hoặc `"uncertain"` khi confidence dưới ngưỡng chốt,
   để FSM phát cảnh báo "Không đủ quan sát" thay vì suy diễn bỏ bước.
"""

from __future__ import annotations

from dataclasses import dataclass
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

OUTPUT_COLUMNS: tuple[str, ...] = (
    "video_id",
    "start_s",
    "end_s",
    "action",
    "confidence",
    "quality",
)

# Ngưỡng confidence mặc định Mạnh đã chọn trên tập validation (mstcn/outputs/config.json).
DEFAULT_CONFIDENCE_THRESHOLD = 0.80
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
    """Nạp mô hình MS-TCN, StandardScaler và config.json một lần để tái sử dụng.

    Args:
        weights_path: Thư mục models/mstcn/ hoặc đường dẫn trực tiếp tới mstcn_best.pt.
        device: Thiết bị chạy ('cuda' hoặc 'cpu'). Bỏ trống để tự chọn CUDA nếu có.

    Returns:
        MSTCNBundle sẵn sàng truyền vào predict_segments().
    """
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
            "Hãy cài đặt bằng lệnh: pip install -r requirements.txt"
        ) from exc

    from segmentation.mstcn_model import MSTCN

    resolved_device = (device or select_torch_device()).strip().lower()
    torch_device = torch.device(resolved_device)

    # weights_only=True an toàn hơn khi nạp checkpoint PyTorch hiện đại.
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

    confidence_threshold = float(
        config.get("uncertainty_threshold", {}).get("nguong", DEFAULT_CONFIDENCE_THRESHOLD)
    )

    model = MSTCN(len(feature_columns), len(action_classes))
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
    """Gộp các mốc thời gian liên tiếp cùng nhãn thành bảng đoạn đúng 6 cột cho FSM.

    Lý do gán quality:
    - Nếu confidence < ngưỡng chốt -> `"uncertain"` (khớp đúng công thức của Mạnh).
    - Nếu tỷ lệ khung hình thiếu vật thể (missing_mask) >= 80% -> `"partial"` (khi confidence
      đạt ngưỡng) hoặc `"uncertain"` (khi confidence cũng thấp). Cả hai giá trị đều nằm trong
      `insufficient_quality_values` của `fsm_config.json` để FSM cảnh báo "Không đủ quan sát".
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

            # Chuẩn hóa quality: phân biệt thiếu vật thể (partial) với độ tin cậy thấp (uncertain).
            if seg_conf < action_threshold:
                quality = "uncertain"
            elif seg_missing_ratio >= missing_ratio_threshold:
                quality = "partial"
            else:
                quality = "ok"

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


def _prepare_feature_inputs(
    feature_bundle: FeatureBundle | pd.DataFrame,
    feature_columns: tuple[str, ...],
    video_id: str | None,
) -> tuple[str, pd.DataFrame, np.ndarray, np.ndarray, float, float | None]:
    """Chuẩn hóa đầu vào từ FeatureBundle (YOLO11 trực tiếp) hoặc DataFrame (features.csv)."""
    if isinstance(feature_bundle, FeatureBundle):
        df = feature_bundle.features_df.copy()
        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"FeatureBundle thiếu cột đặc trưng cho MS-TCN: {missing}")
        resolved_id = video_id or feature_bundle.video_id
        step_s = 1.0 / feature_bundle.fps if feature_bundle.fps > 0 else 0.2
        return (
            resolved_id,
            df[list(feature_columns)],
            np.asarray(feature_bundle.timestamps, dtype=np.float64),
            np.asarray(feature_bundle.missing_mask, dtype=bool),
            step_s,
            feature_bundle.duration_s,
        )

    if isinstance(feature_bundle, pd.DataFrame):
        df = feature_bundle.copy()
        if "time_sec" in df.columns and "time_s" not in df.columns:
            df = df.rename(columns={"time_sec": "time_s"})
        if "time_s" not in df.columns:
            raise ValueError("DataFrame đặc trưng cần có cột 'time_s' hoặc 'time_sec'.")

        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"DataFrame đặc trưng thiếu các cột cho MS-TCN: {missing}")

        df = df.sort_values("time_s").reset_index(drop=True)
        resolved_id = video_id or (
            str(df["video_id"].iloc[0]).removesuffix(".mp4")
            if "video_id" in df.columns and not df.empty
            else "uploaded_video"
        )
        timestamps = df["time_s"].to_numpy(dtype=np.float64)
        missing_mask = df["total_detections"].fillna(0).to_numpy(dtype=np.float64) == 0.0
        return resolved_id, df[list(feature_columns)], timestamps, missing_mask, 0.2, None

    raise TypeError("feature_bundle phải là FeatureBundle hoặc pandas.DataFrame.")


def predict_segments_with_ticks(
    feature_bundle: FeatureBundle | pd.DataFrame,
    weights_path: str | Path = DEFAULT_MSTCN_DIR,
    video_id: str | None = None,
    *,
    model_bundle: MSTCNBundle | None = None,
    confidence_threshold: float | None = None,
    confidence_threshold_by_action: Mapping[str, float] | None = None,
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
            "Hãy cài đặt bằng lệnh: pip install -r requirements.txt"
        ) from exc

    resolved_id, feature_df, timestamps, missing_mask, step_s, bundle_duration = (
        _prepare_feature_inputs(feature_bundle, bundle.feature_columns, video_id)
    )
    if feature_df.empty:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS)), pd.DataFrame(
            columns=["video_id", "time_s", "action", "confidence", "is_missing"]
        )

    # Giữ nguyên bước chuẩn hóa StandardScaler fit trên tập train rồi chuyển vị về (1, 25, T).
    scaled = bundle.scaler.transform(feature_df)
    x_tensor = torch.tensor(scaled.T, dtype=torch.float32).unsqueeze(0).to(bundle.device)

    with torch.no_grad():
        logits = bundle.model(x_tensor)[-1][0]
        probs = torch.softmax(logits, dim=0)
        tick_conf, tick_cls = probs.max(dim=0)

    actions = [bundle.action_classes[idx] for idx in tick_cls.cpu().tolist()]
    confidences = tick_conf.cpu().numpy().astype(np.float64)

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
        step_s=step_s,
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
    model_bundle: MSTCNBundle | None = None,
    confidence_threshold: float | None = None,
    confidence_threshold_by_action: Mapping[str, float] | None = None,
    missing_ratio_threshold: float = DEFAULT_MISSING_RATIO_THRESHOLD,
    duration_s: float | None = None,
    device: str | None = None,
) -> pd.DataFrame:
    """Chạy MS-TCN và trả về DataFrame đúng 6 cột: video_id, start_s, end_s, action, confidence, quality."""
    segments_df, _ = predict_segments_with_ticks(
        feature_bundle=feature_bundle,
        weights_path=weights_path,
        video_id=video_id,
        model_bundle=model_bundle,
        confidence_threshold=confidence_threshold,
        confidence_threshold_by_action=confidence_threshold_by_action,
        missing_ratio_threshold=missing_ratio_threshold,
        duration_s=duration_s,
        device=device,
    )
    return segments_df
