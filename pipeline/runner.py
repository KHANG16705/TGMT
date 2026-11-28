"""Cầu nối End-to-End gọi tuần tự: Video -> YOLO11 -> MS-TCN -> FSM.

Nhiệm vụ chính:
1. Cache trọng số YOLO11 và MS-TCN bằng `@st.cache_resource` để chỉ nạp 1 lần duy nhất.
2. Lưu tạm tệp video upload để OpenCV/YOLO11 đọc, sau đó dọn sạch an toàn trong `finally`.
3. Gọi tuần tự `extract_features()` -> `predict_segments()` -> `run_fsm_with_trace()`.
4. Đo thời gian chạy từng chặng (YOLO11, MS-TCN, FSM) để hiển thị trên giao diện.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Mapping

import pandas as pd

from detection.yolo_extractor import (
    DEFAULT_CONFIDENCE,
    DEFAULT_NMS_IOU,
    DEFAULT_SAMPLE_HZ,
    DEFAULT_YOLO_WEIGHTS,
    SUPPORTED_VIDEO_EXTENSIONS,
    FeatureBundle,
    extract_features,
    load_yolo_model,
    select_torch_device,
)
from fsm import Alert, FSMConfig, FSMTrace, Segment, load_config, run_fsm_with_trace
from segmentation.mstcn_predictor import (
    DEFAULT_MISSING_RATIO_THRESHOLD,
    DEFAULT_MSTCN_DIR,
    MSTCNBundle,
    load_mstcn_bundle,
    predict_segments,
)


try:
    import streamlit as st
except ImportError:
    st = None


@dataclass(frozen=True)
class StageTimings:
    """Thời gian xử lý (giây) của từng chặng trong pipeline End-to-End."""

    yolo_s: float
    mstcn_s: float
    fsm_s: float
    total_s: float


@dataclass
class PipelineResult:
    """Kết quả trọn vẹn của một lượt chạy End-to-End trên 1 video."""

    video_id: str
    video_name: str
    duration_s: float
    source_fps: float
    sample_hz: float
    total_frames: int
    total_detections: int
    device: str
    timings: StageTimings
    predictions_df: pd.DataFrame
    alerts: list[Alert]
    traces: list[FSMTrace]
    feature_bundle: FeatureBundle
    overlay_video_bytes: bytes | None = None
    overlay_video_ext: str = ".mp4"


def _load_yolo_uncached(weights_path_str: str, device: str) -> tuple[Any, tuple[str, ...]]:
    return load_yolo_model(weights_path_str, device=device)


def _load_mstcn_uncached(weights_path_str: str, device: str) -> MSTCNBundle:
    return load_mstcn_bundle(weights_path_str, device=device)


if st is not None:
    @st.cache_resource(show_spinner=False)
    def get_cached_yolo_model(
        weights_path_str: str, device: str
    ) -> tuple[Any, tuple[str, ...]]:
        """Nạp và giữ lại trọng số YOLO11 trong bộ nhớ ứng dụng Streamlit."""
        return _load_yolo_uncached(weights_path_str, device)

    @st.cache_resource(show_spinner=False)
    def get_cached_mstcn_bundle(weights_path_str: str, device: str) -> MSTCNBundle:
        """Nạp và giữ lại trọng số MS-TCN + StandardScaler trong bộ nhớ Streamlit."""
        return _load_mstcn_uncached(weights_path_str, device)
else:
    _YOLO_CACHE: dict[tuple[str, str], tuple[Any, tuple[str, ...]]] = {}
    _MSTCN_CACHE: dict[tuple[str, str], MSTCNBundle] = {}

    def get_cached_yolo_model(
        weights_path_str: str, device: str
    ) -> tuple[Any, tuple[str, ...]]:
        """Nạp và cache YOLO11 trong tiến trình khi chạy ngoài Streamlit (CLI/test)."""
        key = (weights_path_str, device)
        if key not in _YOLO_CACHE:
            _YOLO_CACHE[key] = _load_yolo_uncached(weights_path_str, device)
        return _YOLO_CACHE[key]

    def get_cached_mstcn_bundle(weights_path_str: str, device: str) -> MSTCNBundle:
        """Nạp và cache MS-TCN trong tiến trình khi chạy ngoài Streamlit (CLI/test)."""
        key = (weights_path_str, device)
        if key not in _MSTCN_CACHE:
            _MSTCN_CACHE[key] = _load_mstcn_uncached(weights_path_str, device)
        return _MSTCN_CACHE[key]


def predictions_df_to_segments(predictions_df: pd.DataFrame) -> list[Segment]:
    """Chuyển bảng dự đoán 6 cột của MS-TCN sang danh sách tuple Segment cho FSM."""
    if predictions_df.empty:
        return []

    segments: list[Segment] = []
    for row in predictions_df.itertuples(index=False):
        conf = None if pd.isna(row.confidence) else float(row.confidence)
        qual = None if pd.isna(row.quality) else str(row.quality).strip()
        segments.append(
            (
                str(row.video_id).strip(),
                float(row.start_s),
                float(row.end_s),
                str(row.action).strip(),
                conf,
                qual,
            )
        )
    return segments


def _emit_status(
    callback: Callable[[int, float, str], None] | None,
    stage: int,
    progress: float,
    message: str,
) -> None:
    if callback is not None:
        callback(stage, max(0.0, min(1.0, progress)), message)


def run_end_to_end_pipeline(
    video_path: str | Path,
    *,
    video_id: str | None = None,
    video_name: str | None = None,
    yolo_weights_path: str | Path = DEFAULT_YOLO_WEIGHTS,
    mstcn_weights_path: str | Path = DEFAULT_MSTCN_DIR,
    fsm_config: FSMConfig | None = None,
    fsm_config_path: str | Path | None = None,
    conf_thres: float = DEFAULT_CONFIDENCE,
    nms_iou: float = DEFAULT_NMS_IOU,
    sample_hz: float = DEFAULT_SAMPLE_HZ,
    confidence_threshold: float | None = None,
    confidence_threshold_by_action: Mapping[str, float] | None = None,
    missing_ratio_threshold: float = DEFAULT_MISSING_RATIO_THRESHOLD,
    render_overlay: bool = False,
    device: str | None = None,
    use_cache: bool = True,
    status_callback: Callable[[int, float, str], None] | None = None,
    yolo_model_override: tuple[Any, tuple[str, ...]] | None = None,
    mstcn_bundle_override: MSTCNBundle | None = None,
) -> PipelineResult:
    """Chạy trọn pipeline End-to-End cho 1 tệp video trên đĩa.

    Thứ tự dữ liệu:
        Video -> (1) YOLO11 extract_features -> (2) MS-TCN predict_segments -> (3) FSM run_fsm_with_trace.
    """
    source_path = Path(video_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp video: '{source_path}'.")
    if source_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise ValueError(
            f"Định dạng video '{source_path.suffix}' không hợp lệ. Hỗ trợ: {supported}."
        )

    resolved_device = (device or select_torch_device()).strip().lower()
    active_fsm_config = fsm_config or load_config(fsm_config_path)
    total_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Chặng 1/3: Phát hiện tay & dụng cụ bằng YOLO11 (Huy)
    # ------------------------------------------------------------------
    _emit_status(status_callback, 1, 0.05, "1/3 Đang nạp và chạy YOLO11 phát hiện vật thể...")
    yolo_start = time.perf_counter()

    if yolo_model_override is not None:
        yolo_model, class_names = yolo_model_override
    elif use_cache:
        yolo_model, class_names = get_cached_yolo_model(
            str(Path(yolo_weights_path).resolve()), resolved_device
        )
    else:
        yolo_model, class_names = load_yolo_model(yolo_weights_path, device=resolved_device)

    overlay_bytes: bytes | None = None
    overlay_ext = ".mp4"
    overlay_temp_dir: tempfile.TemporaryDirectory[str] | None = None
    overlay_target_path: Path | None = None

    try:
        if render_overlay:
            overlay_temp_dir = tempfile.TemporaryDirectory(prefix="tgmt_overlay_")
            overlay_target_path = Path(overlay_temp_dir.name) / "overlay.mp4"

        def _yolo_progress(ratio: float, text: str) -> None:
            _emit_status(status_callback, 1, 0.05 + 0.65 * ratio, f"1/3 {text}")

        feature_bundle = extract_features(
            video_path=source_path,
            weights_path=yolo_weights_path,
            video_id=video_id,
            model=yolo_model,
            class_names=class_names,
            conf_thres=conf_thres,
            nms_iou=nms_iou,
            sample_hz=sample_hz,
            device=resolved_device,
            render_overlay_path=overlay_target_path,
            progress_callback=_yolo_progress,
        )

        if feature_bundle.overlay_video_path and feature_bundle.overlay_video_path.is_file():
            overlay_bytes = feature_bundle.overlay_video_path.read_bytes()
            overlay_ext = feature_bundle.overlay_video_path.suffix.lower()
            feature_bundle.overlay_video_path = None
    finally:
        if overlay_temp_dir is not None:
            overlay_temp_dir.cleanup()

    yolo_s = time.perf_counter() - yolo_start

    # ------------------------------------------------------------------
    # Chặng 2/3: Phân đoạn hành động theo thời gian bằng MS-TCN (Mạnh)
    # ------------------------------------------------------------------
    _emit_status(status_callback, 2, 0.75, "2/3 Đang phân đoạn hành động bằng MS-TCN...")
    mstcn_start = time.perf_counter()

    if mstcn_bundle_override is not None:
        mstcn_bundle = mstcn_bundle_override
    elif use_cache:
        mstcn_bundle = get_cached_mstcn_bundle(
            str(Path(mstcn_weights_path).resolve()), resolved_device
        )
    else:
        mstcn_bundle = load_mstcn_bundle(mstcn_weights_path, device=resolved_device)

    per_action_thresholds = (
        confidence_threshold_by_action
        if confidence_threshold_by_action is not None
        else active_fsm_config.confidence_threshold_by_action
    )
    predictions_df = predict_segments(
        feature_bundle=feature_bundle,
        weights_path=mstcn_weights_path,
        video_id=feature_bundle.video_id,
        model_bundle=mstcn_bundle,
        confidence_threshold=confidence_threshold,
        confidence_threshold_by_action=per_action_thresholds or None,
        missing_ratio_threshold=missing_ratio_threshold,
        duration_s=feature_bundle.duration_s,
        device=resolved_device,
    )
    mstcn_s = time.perf_counter() - mstcn_start

    # ------------------------------------------------------------------
    # Chặng 3/3: Giám sát trình tự quy trình bằng FSM (Đạt)
    # ------------------------------------------------------------------
    _emit_status(status_callback, 3, 0.90, "3/3 Đang kiểm tra trình tự quy trình bằng FSM...")
    fsm_start = time.perf_counter()
    segments = predictions_df_to_segments(predictions_df)
    alerts, traces = run_fsm_with_trace(segments, active_fsm_config)
    fsm_s = time.perf_counter() - fsm_start

    total_s = time.perf_counter() - total_start
    _emit_status(status_callback, 3, 1.0, f"Hoàn tất toàn bộ pipeline trong {total_s:.2f}s.")

    return PipelineResult(
        video_id=feature_bundle.video_id,
        video_name=video_name or source_path.name,
        duration_s=feature_bundle.duration_s,
        source_fps=feature_bundle.source_fps,
        sample_hz=feature_bundle.fps,
        total_frames=feature_bundle.total_frames,
        total_detections=feature_bundle.total_detections,
        device=resolved_device,
        timings=StageTimings(
            yolo_s=round(yolo_s, 3),
            mstcn_s=round(mstcn_s, 3),
            fsm_s=round(fsm_s, 4),
            total_s=round(total_s, 3),
        ),
        predictions_df=predictions_df,
        alerts=alerts,
        traces=traces,
        feature_bundle=feature_bundle,
        overlay_video_bytes=overlay_bytes,
        overlay_video_ext=overlay_ext,
    )


def run_end_to_end_from_bytes(
    video_bytes: bytes,
    filename: str,
    **kwargs: Any,
) -> PipelineResult:
    """Lưu tạm video upload ra đĩa để OpenCV/YOLO đọc rồi dọn sạch sau khi chạy xong."""
    if not video_bytes:
        raise ValueError("Tệp video tải lên rỗng (0 byte).")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise ValueError(
            f"Định dạng video '{suffix or '(không có đuôi)'}' không được hỗ trợ. "
            f"Hãy chọn tệp thuộc: {supported}."
        )

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="tgmt_upload_", suffix=suffix, delete=False
        ) as temp_file:
            temp_file.write(video_bytes)
            temp_path = Path(temp_file.name)

        video_id = kwargs.pop("video_id", None) or Path(filename).stem
        return run_end_to_end_pipeline(
            temp_path,
            video_id=video_id,
            video_name=filename,
            **kwargs,
        )
    finally:
        # Luôn xóa tệp tạm dù chạy thành công hay gặp lỗi để không đầy bộ nhớ máy.
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
