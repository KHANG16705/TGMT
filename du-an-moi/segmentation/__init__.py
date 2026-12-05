"""Mô-đun phân đoạn hành động MS-TCN và hậu xử lý gộp đoạn (phần của Mạnh)."""

from segmentation.mstcn_model import KhoiThoiGian, MSTCN, MotGiaiDoan
from segmentation.mstcn_predictor import (
    ACTION_CLASSES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_MIN_DURATION_BY_ACTION,
    DEFAULT_MISSING_RATIO_THRESHOLD,
    DEFAULT_MSTCN_DIR,
    DEFAULT_SMOOTHING_WINDOW,
    INTERACTION_FEATURE_COLUMNS,
    OUTPUT_COLUMNS,
    MSTCNBundle,
    compute_interaction_features,
    filter_short_segments,
    load_mstcn_bundle,
    merge_tick_predictions,
    predict_segments,
    predict_segments_with_ticks,
    smooth_probabilities,
)

__all__ = [
    "ACTION_CLASSES",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_MIN_DURATION_BY_ACTION",
    "DEFAULT_MISSING_RATIO_THRESHOLD",
    "DEFAULT_MSTCN_DIR",
    "DEFAULT_SMOOTHING_WINDOW",
    "INTERACTION_FEATURE_COLUMNS",
    "OUTPUT_COLUMNS",
    "KhoiThoiGian",
    "MSTCN",
    "MSTCNBundle",
    "MotGiaiDoan",
    "compute_interaction_features",
    "filter_short_segments",
    "load_mstcn_bundle",
    "merge_tick_predictions",
    "predict_segments",
    "predict_segments_with_ticks",
    "smooth_probabilities",
]
