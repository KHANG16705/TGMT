"""Máy chủ web hợp nhất 1 cổng cho toàn bộ quy trình nạp video và phân tích 6 bước.

Chạy mặc định tại http://127.0.0.1:8765:
- Phục vụ giao diện hợp nhất (index.html) và dữ liệu mẫu (du-lieu/).
- Nhận video tải lên (tối đa 2 GB), chạy nền YOLO11 + MS-TCN + cham_video.score().
- Cung cấp tiến độ theo thời gian thực, phát lại video hỗ trợ HTTP Range (tua mượt),
  chấm lại tức thì khi bật/tắt cờ trọn bài và tải predictions.csv.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import uuid
import zipfile

import numpy as np
import pandas as pd

import cham_video
from detection.yolo_extractor import (
    DEFAULT_YOLO_WEIGHTS,
    DETECTION_COLUMNS,
    FEATURE_COLUMNS,
    FeatureBundle,
    SUPPORTED_VIDEO_EXTENSIONS,
    YOLO_CLASSES,
    _sanitize_video_id,
    extract_features,
    load_yolo_model,
)
import phan_tich
from segmentation.mstcn_predictor import (
    DEFAULT_MSTCN_DIR,
    MSTCNBundle,
    load_mstcn_bundle,
    predict_segments,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
MAX_STORED_JOBS = 6
MAX_FEATURE_CACHE = 16
DEFAULT_PRECOMPUTED_YOLO_ZIP = PROJECT_ROOT / "models" / "yolo11" / "Huy_ban_giao_Manh_72videos.zip"

_MODEL_LOCK = threading.Lock()
_CACHED_MODELS: tuple[Any, tuple[str, ...], MSTCNBundle] | None = None

_ZIP_INDEX_LOCK = threading.Lock()
_ZIP_INDEX_CACHE: dict[tuple[str, float], dict[str, tuple[str, str | None]]] = {}

_FEATURE_CACHE_LOCK = threading.Lock()
_FEATURE_BUNDLE_CACHE: dict[str, FeatureBundle] = {}
_FEATURE_CACHE_ORDER: list[str] = []

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_JOB_ORDER: list[str] = []


def _normalize_video_key(raw_name: str) -> str:
    """Chuẩn hóa khóa video_id (bỏ đuôi video lặp như .mp4/.mov, không phân biệt hoa thường)."""
    cleaned = str(raw_name or "").strip()
    lower = cleaned.lower()
    changed = True
    while changed:
        changed = False
        for ext in SUPPORTED_VIDEO_EXTENSIONS:
            if lower.endswith(ext):
                cleaned = cleaned[: -len(ext)]
                lower = cleaned.lower()
                changed = True
    return lower.strip("._- ")


def _resolve_precomputed_yolo_zip() -> Path | None:
    """Tìm tệp ZIP đặc trưng YOLO11 dựng sẵn (ưu tiên biến môi trường, sau đó các vị trí mặc định)."""
    env_candidates = [
        os.environ.get("PRECOMPUTED_YOLO_ZIP"),
        os.environ.get("YOLO_FEATURES_ZIP"),
    ]
    candidates: list[Path] = []
    for raw in env_candidates:
        if raw and raw.strip():
            candidates.append(Path(raw.strip()).expanduser())
    candidates.extend(
        [
            DEFAULT_PRECOMPUTED_YOLO_ZIP,
            PROJECT_ROOT / "du-lieu" / "Huy_ban_giao_Manh_72videos.zip",
            PROJECT_ROOT / "Huy_ban_giao_Manh_72videos.zip",
        ]
    )
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def _get_zip_entry_index(zip_path: Path) -> dict[str, tuple[str, str | None]]:
    """Lập chỉ mục tên thư mục video trong ZIP -> (đường dẫn features.csv, detections.csv)."""
    stat = zip_path.stat()
    cache_key = (str(zip_path.resolve()), float(stat.st_mtime))
    with _ZIP_INDEX_LOCK:
        cached = _ZIP_INDEX_CACHE.get(cache_key)
        if cached is not None:
            return cached

    index: dict[str, tuple[str, str | None]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        name_set = set(names)
        feat_members = sorted(
            [
                n
                for n in names
                if n.endswith("/features.csv") and not n.startswith("__MACOSX/")
            ],
            key=lambda n: (n.count("/"), n),
        )
        for feat_member in feat_members:
            parent_dir = feat_member[: -len("/features.csv")]
            folder_name = parent_dir.rsplit("/", 1)[-1]
            key = _normalize_video_key(folder_name)
            if not key or key in index:
                continue
            det_member = f"{parent_dir}/detections.csv"
            index[key] = (feat_member, det_member if det_member in name_set else None)

    with _ZIP_INDEX_LOCK:
        _ZIP_INDEX_CACHE.clear()
        _ZIP_INDEX_CACHE[cache_key] = index
    return index


def _load_precomputed_yolo_bundle(
    video_id: str,
    video_meta: dict[str, Any],
    class_names: tuple[str, ...] | None = None,
    *,
    zip_path: Path | None = None,
) -> FeatureBundle | None:
    """Đọc đặc trưng YOLO11 dựng sẵn từ ZIP 72 video nếu khớp video_id (bỏ đuôi .mp4, không phân biệt hoa thường)."""
    resolved_zip = zip_path if zip_path is not None else _resolve_precomputed_yolo_zip()
    if resolved_zip is None or not resolved_zip.is_file():
        return None

    target_key = _normalize_video_key(video_id)
    if not target_key:
        return None

    try:
        index = _get_zip_entry_index(resolved_zip)
        entry = index.get(target_key)
        if entry is None:
            return None

        feat_member, det_member = entry
        with zipfile.ZipFile(resolved_zip, "r") as zf:
            with zf.open(feat_member) as f_feat:
                raw_feat_df = pd.read_csv(f_feat, encoding="utf-8-sig")
            raw_det_df: pd.DataFrame | None = None
            if det_member is not None:
                with zf.open(det_member) as f_det:
                    raw_det_df = pd.read_csv(f_det, encoding="utf-8-sig")
    except Exception:
        return None

    if raw_feat_df is None or raw_feat_df.empty:
        return None

    df = raw_feat_df.rename(
        columns={
            "time_sec": "time_s",
            "source_frame_idx": "source_frame_index",
            "frame_idx": "source_frame_index",
        }
    ).copy()

    if "time_s" not in df.columns:
        return None

    df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce")
    df = df.dropna(subset=["time_s"]).sort_values("time_s").reset_index(drop=True)
    if df.empty:
        return None

    if "tick_idx" not in df.columns:
        df["tick_idx"] = np.arange(len(df), dtype=int)
    if "source_frame_index" not in df.columns:
        df["source_frame_index"] = df["tick_idx"].astype(int)

    resolved_video_id = _sanitize_video_id(video_id)
    df["video_id"] = resolved_video_id

    feature_columns = tuple(FEATURE_COLUMNS)
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    ordered_cols = ["video_id", "tick_idx", "time_s", "source_frame_index", *feature_columns]
    features_df = df.loc[:, ordered_cols].copy()

    features_array = features_df.loc[:, list(feature_columns)].to_numpy(dtype=np.float32)
    timestamps_array = features_df["time_s"].to_numpy(dtype=np.float64)
    missing_mask = features_array[:, 0] == 0.0

    if len(timestamps_array) > 1:
        diffs = np.diff(timestamps_array)
        pos_diffs = diffs[diffs > 0]
        step_s = float(np.median(pos_diffs)) if len(pos_diffs) > 0 else 0.2
    else:
        step_s = 0.2
    sample_hz = round(1.0 / step_s, 4) if step_s > 0 else 5.0
    duration_s = round(float(timestamps_array[-1]) + step_s, 3)

    if raw_det_df is not None and not raw_det_df.empty:
        det_df = raw_det_df.copy()
        det_df["video_id"] = resolved_video_id
        for col in DETECTION_COLUMNS:
            if col not in det_df.columns:
                det_df[col] = np.nan
        detections_df = det_df.loc[:, list(DETECTION_COLUMNS)].copy()
        total_detections = int(len(detections_df))
    else:
        detections_df = pd.DataFrame(columns=list(DETECTION_COLUMNS))
        total_detections = int(round(float(features_array[:, 0].sum())))

    meta_frames = int(video_meta.get("frame_count") or 0)
    if meta_frames > 0:
        total_frames = meta_frames
    else:
        max_frame_idx = int(pd.to_numeric(features_df["source_frame_index"], errors="coerce").fillna(0).max())
        total_frames = max(len(timestamps_array), max_frame_idx + 1)

    source_fps = float(video_meta.get("fps") or 0.0)
    if source_fps <= 0:
        source_fps = 30.0

    resolved_classes = tuple(class_names) if class_names else tuple(YOLO_CLASSES)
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
        total_frames=total_frames,
        total_detections=total_detections,
        features_df=features_df,
        detections_df=detections_df,
        overlay_video_path=None,
    )


def _compute_file_sha256(file_path: Path) -> str:
    """Tính SHA-256 theo từng khối 1 MB để cache kết quả trích xuất YOLO11 cho video trùng lặp."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _get_cached_feature_bundle(file_hash: str) -> FeatureBundle | None:
    with _FEATURE_CACHE_LOCK:
        bundle = _FEATURE_BUNDLE_CACHE.get(file_hash)
        if bundle is not None and file_hash in _FEATURE_CACHE_ORDER:
            _FEATURE_CACHE_ORDER.remove(file_hash)
            _FEATURE_CACHE_ORDER.append(file_hash)
        return bundle


def _put_cached_feature_bundle(file_hash: str, bundle: FeatureBundle) -> None:
    with _FEATURE_CACHE_LOCK:
        if file_hash in _FEATURE_BUNDLE_CACHE:
            if file_hash in _FEATURE_CACHE_ORDER:
                _FEATURE_CACHE_ORDER.remove(file_hash)
        _FEATURE_BUNDLE_CACHE[file_hash] = bundle
        _FEATURE_CACHE_ORDER.append(file_hash)
        while len(_FEATURE_CACHE_ORDER) > MAX_FEATURE_CACHE:
            evict = _FEATURE_CACHE_ORDER.pop(0)
            _FEATURE_BUNDLE_CACHE.pop(evict, None)


def get_models() -> tuple[Any, tuple[str, ...], MSTCNBundle]:
    """Nạp và cache mô hình YOLO11 + MS-TCN dùng chung cho toàn máy chủ."""
    global _CACHED_MODELS
    with _MODEL_LOCK:
        if _CACHED_MODELS is None:
            yolo_model, class_names = load_yolo_model(DEFAULT_YOLO_WEIGHTS)
            mstcn_bundle = load_mstcn_bundle(DEFAULT_MSTCN_DIR)
            _CACHED_MODELS = (yolo_model, class_names, mstcn_bundle)
        return _CACHED_MODELS


def _cleanup_job_dir(job: dict[str, Any]) -> None:
    tmp_dir = job.get("tmp_dir")
    if tmp_dir:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        job["tmp_dir"] = None


def _cleanup_all_jobs() -> None:
    with _JOBS_LOCK:
        for job in _JOBS.values():
            _cleanup_job_dir(job)
        _JOBS.clear()
        _JOB_ORDER.clear()


atexit.register(_cleanup_all_jobs)


def _prune_old_jobs() -> None:
    while len(_JOB_ORDER) > MAX_STORED_JOBS:
        oldest_id = _JOB_ORDER.pop(0)
        old_job = _JOBS.pop(oldest_id, None)
        if old_job:
            _cleanup_job_dir(old_job)


def _serialize_segments(segments_df: pd.DataFrame) -> list[dict[str, Any]]:
    if segments_df is None or segments_df.empty:
        return []
    rows: list[dict[str, Any]] = []
    for row in segments_df.itertuples(index=False):
        action = str(row.action)
        rows.append(
            {
                "video_id": str(row.video_id),
                "start_s": round(float(row.start_s), 3),
                "end_s": round(float(row.end_s), 3),
                "action": action,
                "action_vi": phan_tich.ACTION_LABELS_VI.get(action, action),
                "confidence": round(float(row.confidence), 4),
                "quality": str(row.quality),
            }
        )
    return rows


def _parse_threshold(raw: Any, default: float = DEFAULT_CONFIDENCE_THRESHOLD) -> float:
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return max(0.30, min(0.99, round(val, 2)))


def _apply_confidence_threshold(base_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Áp dụng ngưỡng độ tin cậy lên bảng đoạn gốc (vẫn giữ uncertain nếu thiếu vật thể >= 80%)."""
    df = base_df.copy()
    if df.empty:
        return df
    df["quality"] = [
        "ok" if (str(q) == "ok" and float(c) >= threshold) else "uncertain"
        for q, c in zip(df["quality"], df["confidence"])
    ]
    return df


WOUND_CARE_ACTIONS = {"wiping_wound", "placing_gauze", "taping"}
TOOL_PRESENT_COLS = (
    "cotton_ball_present",
    "gauze_present",
    "medical_forceps_present",
    "medical_tape_present",
)


def detect_bare_hand_tool_evidence(
    feature_bundle: Any,
    segments_df: pd.DataFrame,
    *,
    bare_conf_min: float = 0.50,
    glove_conf_max: float = 0.50,
    min_ticks: int = 3,
    min_bare_ratio: float = 0.50,
) -> list[cham_video.Span]:
    """Tổng hợp bằng chứng tay trần dùng dụng cụ (bare_hand_tool) từ phát hiện YOLO11.

    Do YOLO11 đôi khi nhận nhầm hộp găng/gạc trắng trên bàn là `gloved_hand`, hàm xét
    tỷ lệ mốc tay trần áp đảo (`bare_hand >= 0.50` và `gloved_hand < 0.50`, hoặc số tay trần
    nhiều hơn số tay đeo găng) kèm sự xuất hiện dụng cụ trong đoạn xử lý vết thương.
    """
    features_df = getattr(feature_bundle, "features_df", None)
    timestamps = getattr(feature_bundle, "timestamps", None)
    if (
        features_df is None
        or timestamps is None
        or segments_df is None
        or segments_df.empty
        or len(features_df) == 0
        or len(timestamps) != len(features_df)
    ):
        return []

    required_cols = {"bare_hand_max_conf", "gloved_hand_max_conf", *TOOL_PRESENT_COLS}
    if not required_cols.issubset(features_df.columns):
        return []

    ts = [float(t) for t in timestamps]
    bare_confs = features_df["bare_hand_max_conf"].to_numpy(dtype=float)
    glove_confs = features_df["gloved_hand_max_conf"].to_numpy(dtype=float)
    bare_counts = (
        features_df["bare_hand_count"].to_numpy(dtype=float)
        if "bare_hand_count" in features_df.columns
        else (bare_confs >= bare_conf_min).astype(float)
    )
    glove_counts = (
        features_df["gloved_hand_count"].to_numpy(dtype=float)
        if "gloved_hand_count" in features_df.columns
        else (glove_confs >= glove_conf_max).astype(float)
    )
    has_tool = (
        (features_df["cotton_ball_present"].to_numpy(dtype=float) > 0)
        | (features_df["gauze_present"].to_numpy(dtype=float) > 0)
        | (features_df["medical_forceps_present"].to_numpy(dtype=float) > 0)
        | (features_df["medical_tape_present"].to_numpy(dtype=float) > 0)
    )

    step_s = float(ts[1] - ts[0]) if len(ts) > 1 and ts[1] > ts[0] else 0.2
    evidence_spans: list[cham_video.Span] = []

    for row in segments_df.itertuples(index=False):
        if str(row.action) not in WOUND_CARE_ACTIONS:
            continue
        seg_start = float(row.start_s)
        seg_end = float(row.end_s)
        idxs = [i for i, t in enumerate(ts) if seg_start <= t <= seg_end]
        if len(idxs) < min_ticks:
            continue

        # Phải có ít nhất một dấu hiệu dụng cụ y tế trong đoạn xử lý vết thương.
        if not any(bool(has_tool[i]) for i in idxs):
            continue

        bare_only_idxs = [
            i for i in idxs if bare_confs[i] >= bare_conf_min and glove_confs[i] < glove_conf_max
        ]
        bare_dominant_idxs = [
            i
            for i in idxs
            if bare_confs[i] >= bare_conf_min
            and (glove_confs[i] < glove_conf_max or bare_counts[i] > glove_counts[i])
        ]
        bare_cnt_sum = float(sum(bare_counts[i] for i in idxs))
        glove_cnt_sum = float(sum(glove_counts[i] for i in idxs))

        if (
            len(bare_only_idxs) >= min_ticks
            and (len(bare_dominant_idxs) / len(idxs)) >= min_bare_ratio
            and bare_cnt_sum > glove_cnt_sum * 1.2
        ):
            span_start = round(ts[bare_dominant_idxs[0]], 3)
            span_end = round(min(seg_end, ts[bare_dominant_idxs[-1]] + step_s), 3)
            if span_end > span_start:
                evidence_spans.append(
                    cham_video.Span(
                        start=span_start,
                        end=span_end,
                        label="bare_hand_tool",
                        reliable=True,
                    )
                )

    return evidence_spans


def _compute_clear_ratio(feature_bundle: Any, start_s: float, end_s: float) -> float:
    """Tính tỷ lệ mốc quan sát rõ (không mất khung hình / có phát hiện) trong [start_s, end_s]."""
    timestamps = getattr(feature_bundle, "timestamps", None)
    missing_mask = getattr(feature_bundle, "missing_mask", None)
    if timestamps is None or len(timestamps) == 0 or end_s <= start_s:
        return 0.0
    ts = [float(t) for t in timestamps]
    idxs = [i for i, t in enumerate(ts) if start_s <= t <= end_s]
    if not idxs:
        return 0.0
    if missing_mask is None or len(missing_mask) != len(ts):
        return 1.0
    clear_count = sum(1 for i in idxs if not bool(missing_mask[i]))
    return clear_count / len(idxs)


def _extract_clear_spans(feature_bundle: Any, max_end: float) -> list[cham_video.Span]:
    """Gom các đoạn camera quan sát rõ (missing_mask == False) thành danh sách Span('clear')."""
    timestamps = getattr(feature_bundle, "timestamps", None)
    missing_mask = getattr(feature_bundle, "missing_mask", None)
    if timestamps is None or len(timestamps) == 0 or max_end <= 0:
        return []
    ts = [float(t) for t in timestamps]
    step_s = float(ts[1] - ts[0]) if len(ts) > 1 and ts[1] > ts[0] else 0.2
    spans: list[cham_video.Span] = []
    run_start: float | None = None
    last_t = 0.0
    for i, t in enumerate(ts):
        is_missing = bool(missing_mask[i]) if (missing_mask is not None and len(missing_mask) == len(ts)) else False
        if not is_missing:
            if run_start is None:
                run_start = max(0.0, t)
            last_t = t
        elif run_start is not None:
            stop = min(max_end, last_t + step_s)
            if stop > run_start:
                spans.append(cham_video.Span(round(run_start, 3), round(stop, 3), "clear", True))
            run_start = None
    if run_start is not None:
        stop = min(max_end, last_t + step_s)
        if stop > run_start:
            spans.append(cham_video.Span(round(run_start, 3), round(stop, 3), "clear", True))
    return spans


def _compute_pause_evidence(
    feature_bundle: Any,
    segments_df: pd.DataFrame,
    *,
    pause_threshold_s: float = 20.0,
    min_clear_ratio: float = 0.70,
    stationary_speed_max: float = 0.05,
    min_inactive_ratio: float = 0.65,
) -> list[cham_video.Span]:
    """Phát hiện khoảng dừng liên tục > 20s giữa S3→S4 hoặc S5→S6 từ YOLO11 (vắng tay hoặc tay đứng yên)."""
    if segments_df is None or segments_df.empty:
        return []
    timestamps = getattr(feature_bundle, "timestamps", None)
    features_df = getattr(feature_bundle, "features_df", None)
    detections_df = getattr(feature_bundle, "detections_df", None)
    if timestamps is None or features_df is None or len(timestamps) == 0 or len(timestamps) != len(features_df):
        return []

    ts = [float(t) for t in timestamps]
    step_s = float(ts[1] - ts[0]) if len(ts) > 1 and ts[1] > ts[0] else 0.2

    # Tính vị trí trung tâm bàn tay theo từng mốc để ước lượng tốc độ di chuyển tay.
    hand_center_by_tick: dict[int, tuple[float, float]] = {}
    if detections_df is not None and not detections_df.empty and {
        "tick_idx", "class_name", "x_center_norm", "y_center_norm"
    }.issubset(detections_df.columns):
        hand_dets = detections_df[detections_df["class_name"].isin(["bare_hand", "gloved_hand"])]
        if not hand_dets.empty:
            grouped = hand_dets.groupby("tick_idx")[["x_center_norm", "y_center_norm"]].mean()
            for tick_idx, row in grouped.iterrows():
                hand_center_by_tick[int(tick_idx)] = (float(row["x_center_norm"]), float(row["y_center_norm"]))

    has_bare = (
        features_df["bare_hand_present"].to_numpy(dtype=float) > 0
        if "bare_hand_present" in features_df.columns
        else [False] * len(ts)
    )
    has_glove = (
        features_df["gloved_hand_present"].to_numpy(dtype=float) > 0
        if "gloved_hand_present" in features_df.columns
        else [False] * len(ts)
    )

    def _first_seg(action: str, after: float = 0.0, before: float = float("inf")) -> tuple[float, float] | None:
        for row in segments_df.itertuples(index=False):
            if str(row.action) == action and float(row.start_s) >= after and float(row.end_s) <= before:
                return (float(row.start_s), float(row.end_s))
        return None

    rub_open = _first_seg(cham_video.RUB)
    glove = _first_seg(cham_video.GLOVE)
    wipe = _first_seg(cham_video.WIPE)
    gauze = _first_seg(cham_video.GAUZE)
    discard = _first_seg(cham_video.DISCARD, wipe[1], gauze[0] if gauze else float("inf")) if wipe else None
    tape = _first_seg(cham_video.TAPE)
    doff = _first_seg(cham_video.DOFF, tape[1]) if tape else None
    s6_next = doff or (
        _first_seg(cham_video.DISCARD, tape[1]) if tape else None
    ) or (
        _first_seg(cham_video.RUB, tape[1]) if tape else None
    )

    s3_end = (discard or wipe)[1] if (discard or wipe) else None
    raw_pairs: list[tuple[float | None, float | None]] = [
        (rub_open[1] if rub_open else None, glove[0] if glove else None),
        (glove[1] if glove else None, wipe[0] if wipe else None),
        (s3_end, gauze[0] if gauze else None),
        (gauze[1] if gauze else None, tape[0] if tape else None),
        (tape[1] if tape else None, s6_next[0] if s6_next else None),
    ]
    candidate_gaps: list[tuple[float, float]] = [
        (g_start, g_end)
        for g_start, g_end in raw_pairs
        if g_start is not None and g_end is not None and (g_end - g_start) > pause_threshold_s
    ]

    pauses: list[cham_video.Span] = []
    for gap_start, gap_end in candidate_gaps:
        # Không được có hành động thực sự (khác background) chen giữa khoảng dừng.
        has_intervening = any(
            str(row.action) != "background"
            and float(row.end_s) > gap_start
            and float(row.start_s) < gap_end
            for row in segments_df.itertuples(index=False)
        )
        if has_intervening:
            continue

        # Kiểm tra độ phủ trạng thái background liên tục trong khoảng dừng (> 20s).
        bg_cov = 0.0
        for row in segments_df.itertuples(index=False):
            if str(row.action) != "background":
                continue
            ov_start = max(gap_start, float(row.start_s))
            ov_end = min(gap_end, float(row.end_s))
            if ov_end > ov_start:
                bg_cov += ov_end - ov_start

        gap_dur = gap_end - gap_start
        bg_ratio = bg_cov / gap_dur if gap_dur > 0 else 0.0
        clear_ratio = _compute_clear_ratio(feature_bundle, gap_start, gap_end)
        if clear_ratio < 0.50:
            continue

        if bg_ratio >= 0.90:
            pauses.append(
                cham_video.Span(
                    start=round(gap_start, 3),
                    end=round(gap_end, 3),
                    label="pause",
                    reliable=True,
                )
            )

    return pauses


def extract_yolo_visual_evidence(
    feature_bundle: Any,
    base_segments_df: pd.DataFrame,
) -> dict[str, Any]:
    """Tổng hợp toàn bộ bằng chứng trực quan từ YOLO11 phục vụ chấm các lỗi E01, E02, E03, E04, E08."""
    max_end = (
        float(base_segments_df["end_s"].max())
        if base_segments_df is not None and not base_segments_df.empty
        else float(getattr(feature_bundle, "duration_s", 0.0) or 0.0)
    )
    clear_spans = _extract_clear_spans(feature_bundle, max_end)
    bare_hand_spans = detect_bare_hand_tool_evidence(feature_bundle, base_segments_df)
    pause_spans = _compute_pause_evidence(feature_bundle, base_segments_df)
    timestamps = getattr(feature_bundle, "timestamps", None)
    missing_mask = getattr(feature_bundle, "missing_mask", None)
    return {
        "clear_spans": clear_spans,
        "bare_hand_spans": bare_hand_spans,
        "pause_spans": pause_spans,
        "timestamps": [float(t) for t in timestamps] if timestamps is not None else [],
        "missing_mask": [bool(m) for m in missing_mask] if missing_mask is not None else [],
    }


def _clear_ratio_from_evidence(yolo_evidence: dict[str, Any] | None, start_s: float, end_s: float) -> float:
    if not yolo_evidence or end_s <= start_s:
        return 0.0
    ts = yolo_evidence.get("timestamps") or []
    mm = yolo_evidence.get("missing_mask") or []
    if not ts:
        # Dự phòng nếu chỉ có clear_spans (ví dụ trong kiểm thử).
        clear_spans = yolo_evidence.get("clear_spans") or []
        covered = sum(max(0.0, min(end_s, s.end) - max(start_s, s.start)) for s in clear_spans)
        return min(1.0, covered / (end_s - start_s))
    idxs = [i for i, t in enumerate(ts) if start_s <= t <= end_s]
    if not idxs:
        return 0.0
    if len(mm) != len(ts):
        return 1.0
    return sum(1 for i in idxs if not mm[i]) / len(idxs)


def _score_job_segments(
    video_id: str,
    segments_df: pd.DataFrame,
    *,
    full_clip: bool,
    threshold: float,
    bare_hand_spans: list[cham_video.Span] | None = None,
    yolo_evidence: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Chấm 6 bước và hỗ trợ tự phát hiện đầy đủ 5 mã lỗi (E01, E02, E03, E04, E08) từ YOLO11 + MS-TCN."""
    spans = phan_tich.segments_df_to_spans(segments_df, threshold=threshold)
    if not spans:
        return None

    max_end = max(s.end for s in spans)

    def _clamp(raw_spans: list[cham_video.Span]) -> list[cham_video.Span]:
        clamped: list[cham_video.Span] = []
        for s in raw_spans:
            a = max(0.0, float(s.start))
            b = min(max_end, float(s.end))
            if b > a:
                clamped.append(cham_video.Span(a, b, s.label, s.reliable))
        return clamped

    ev_dict = yolo_evidence or {}
    bare_spans = _clamp(list(bare_hand_spans if bare_hand_spans is not None else ev_dict.get("bare_hand_spans", [])))
    clear_spans = _clamp(list(ev_dict.get("clear_spans", [])))
    pause_spans = _clamp(list(ev_dict.get("pause_spans", [])))

    all_evidence = bare_spans + clear_spans + pause_spans
    result = cham_video.score(video_id, spans, all_evidence, bool(full_clip))

    steps_by_id = {s["step_id"]: s for s in result.get("steps", [])}
    existing_codes = {e.get("code") for e in result.get("errors", [])}

    def _add_error(code: str, step_id: str, reason: str, confirmed_at_s: float, replay_spans: list[cham_video.Span]) -> None:
        if code in existing_codes:
            return
        replays = [s.replay() for s in replay_spans]
        result["errors"].append(
            {
                "code": code,
                "step_id": step_id,
                "reason": reason,
                "confirmed_at_s": round(float(confirmed_at_s), 3),
                "replay": replays,
            }
        )
        existing_codes.add(code)
        step = steps_by_id.get(step_id)
        if step is not None:
            step["status"] = cham_video.ERROR
            step["reason"] = reason
            step["replay"] = replays

    good = [s for s in spans if s.reliable]

    def _first_good(label: str, after: float = 0.0, before: float = float("inf")) -> cham_video.Span | None:
        return next((s for s in good if s.label == label and s.start >= after and s.end <= before), None)

    glove = _first_good(cham_video.GLOVE)
    wipe = _first_good(cham_video.WIPE)
    gauze = _first_good(cham_video.GAUZE)
    tape = _first_good(cham_video.TAPE)
    doff = _first_good(cham_video.DOFF)
    discard = _first_good(cham_video.DISCARD, wipe.end, gauze.start if gauze else max_end) if wipe else None

    # --- E01: Bỏ bước vệ sinh tay đầu bài (S1) ---
    # Bắt đầu mang găng (hoặc xử lý vết thương) khi không có đoạn xoa tay đáng tin cậy nào trước đó
    # (các đoạn dự đoán yếu < 4 giây như nhiễu chuyển tiếp trước khi mang găng không chặn E01).
    s1_step = steps_by_id.get("S1")
    first_work_after_s1 = glove or next(
        (s for s in good if s.label in {cham_video.WIPE, cham_video.GAUZE, cham_video.TAPE}),
        None,
    )
    if (
        "E01" not in existing_codes
        and s1_step is not None
        and s1_step.get("status") == cham_video.UNKNOWN
        and first_work_after_s1 is not None
    ):
        credible_rub_before = any(
            s.label == cham_video.RUB
            and s.start < first_work_after_s1.start
            and (s.reliable or (s.end - s.start) >= 4.0)
            for s in spans
        )
        clear_start = _clear_ratio_from_evidence(ev_dict, 0.0, first_work_after_s1.end)
        if not credible_rub_before and (clear_start >= 0.70 or full_clip):
            reason = (
                "Bắt đầu mang găng khi chưa thực hiện bước vệ sinh tay đầu bài."
                if glove is not None
                else "Bắt đầu thao tác xử lý vết thương khi chưa thực hiện bước vệ sinh tay đầu bài."
            )
            _add_error(
                "E01",
                "S1",
                reason,
                first_work_after_s1.start,
                [cham_video.Span(0.0, first_work_after_s1.end, "review", True)],
            )

    # --- E02: Bỏ bước mang găng (S2) ---
    has_any_glove = any(s.label == cham_video.GLOVE for s in spans)
    has_any_doff = any(s.label == cham_video.DOFF for s in good)
    wound_care_dur = sum(
        max(0.0, s.end - s.start) for s in spans if s.label in WOUND_CARE_ACTIONS
    )
    bare_tool_dur = sum(max(0.0, s.end - s.start) for s in bare_spans)
    bare_wound_coverage = (bare_tool_dur / wound_care_dur) if wound_care_dur > 0 else 0.0

    # Ghi nhận E02 nếu:
    # (1) Không có đoạn mang găng và YOLO11 thấy tay trần cầm dụng cụ; HOẶC
    # (2) MS-TCN dự đoán nhầm có mang găng nhưng YOLO11 chứng minh tay vẫn trần áp đảo (>= 60%
    #     thời lượng xử lý vết thương) và không có bước tháo găng cuối bài.
    e02_confirmed_by_yolo = bool(bare_spans) and (
        not has_any_glove or (bare_wound_coverage >= 0.60 and not has_any_doff)
    )
    s2_step = steps_by_id.get("S2")
    if "E02" not in existing_codes and e02_confirmed_by_yolo and s2_step is not None:
        reason = (
            "Thấy tay trần sử dụng dụng cụ xuyên suốt các bước xử lý vết thương (phát hiện từ YOLO11, "
            "phủ nhận dự đoán mang găng nhầm)."
            if has_any_glove
            else "Thấy tay trần sử dụng dụng cụ sau khi bỏ qua bước mang găng (phát hiện từ YOLO11)."
        )
        _add_error("E02", "S2", reason, bare_spans[0].start, bare_spans)

    if "E02" in existing_codes:
        s6_step = steps_by_id.get("S6")
        if s6_step is not None and s6_step.get("status") == cham_video.UNKNOWN:
            s6_step["reason"] = (
                "Đã ghi nhận bỏ bước mang găng (E02); kiểm tra các thao tác thu dọn và vệ sinh tay cuối bài còn quan sát được."
            )

    # --- E04: Đảo thứ tự đặt gạc trước khi lau (S4) ---
    s4_step = steps_by_id.get("S4")
    if (
        "E04" not in existing_codes
        and s4_step is not None
        and s4_step.get("status") == cham_video.UNKNOWN
        and gauze is not None
        and wipe is not None
        and gauze.end <= wipe.start
    ):
        any_wipe_before_gauze = any(
            s.label == cham_video.WIPE and s.start < gauze.start for s in spans
        )
        clear_before_gauze = _clear_ratio_from_evidence(ev_dict, 0.0, gauze.end)
        if not any_wipe_before_gauze and (clear_before_gauze >= 0.70 or full_clip):
            _add_error(
                "E04",
                "S4",
                "Đặt gạc trước, sau đó mới lau vết thương.",
                wipe.start,
                [gauze, wipe],
            )

    # --- E03: Bỏ hoàn toàn bước lau vết thương (S3) ---
    # Nếu placing_gauze hơi yếu (< ngưỡng) nhưng ngay sau đó có dán băng (taping) đáng tin cậy,
    # vẫn xem đó là bằng chứng đã chuyển sang đặt gạc & cố định gạc để bắt đúng E03 và chấm S5.
    gauze_corroborated = gauze
    if gauze_corroborated is None and tape is not None:
        gauze_corroborated = next(
            (
                s
                for s in spans
                if s.label == cham_video.GAUZE
                and s.end <= tape.start + 0.5
                and (tape.start - s.end) <= 3.0
            ),
            None,
        )
        if gauze_corroborated is not None:
            s5_step = steps_by_id.get("S5")
            if s5_step is not None and s5_step.get("status") == cham_video.UNKNOWN:
                s5_step["status"] = cham_video.PASS
                s5_step["reason"] = "Thấy dán băng sau khi đặt gạc."
                s5_step["replay"] = [gauze_corroborated.replay(), tape.replay()]

    s3_step = steps_by_id.get("S3")
    if (
        "E03" not in existing_codes
        and "E04" not in existing_codes
        and s3_step is not None
        and s3_step.get("status") == cham_video.UNKNOWN
        and gauze_corroborated is not None
        and wipe is None
    ):
        any_wipe_anywhere = any(s.label == cham_video.WIPE for s in spans)
        clear_whole = _clear_ratio_from_evidence(ev_dict, 0.0, max_end)
        if not any_wipe_anywhere and (clear_whole >= 0.70 or full_clip):
            _add_error(
                "E03",
                "S3",
                "Đã đặt gạc và không thực hiện thao tác lau trong toàn bài quan sát được.",
                max_end,
                [gauze_corroborated],
            )

    # --- S6: Nếu tháo găng và xoa tay cuối bài đều đáng tin cậy, có đoạn bỏ vật tư ngắn kẹp đúng giữa ---
    s6_step = steps_by_id.get("S6")
    if (
        s6_step is not None
        and s6_step.get("status") == cham_video.UNKNOWN
        and tape is not None
        and doff is not None
        and tape.end <= doff.start + 0.5
    ):
        any_cleanup_after_doff = next(
            (s for s in spans if s.label == cham_video.DISCARD and s.start >= doff.end - 0.5),
            None,
        )
        if any_cleanup_after_doff is not None:
            final_rub_after = _first_good(cham_video.RUB, any_cleanup_after_doff.end - 0.5)
            if final_rub_after is not None:
                s6_step["status"] = cham_video.PASS
                s6_step["reason"] = "Thấy tháo găng, bỏ vật liệu và xoa tay sau bước cố định gạc."
                s6_step["replay"] = [
                    doff.replay(),
                    any_cleanup_after_doff.replay(),
                    final_rub_after.replay(),
                ]

    # --- E08: Ở trạng thái background giữa 2 bước liên tiếp quá 20 giây (S1→S2, S2→S3, S3→S4, S4→S5, S5→S6) ---
    if "E08" not in existing_codes:
        rub_open = _first_good(
            cham_video.RUB,
            0.0,
            min(
                (s.start for s in (glove, wipe, gauze, tape, doff) if s is not None),
                default=max_end,
            ),
        )
        s6_follow = doff or (
            _first_good(cham_video.DISCARD, tape.end) if tape else None
        ) or (
            _first_good(cham_video.RUB, tape.end) if tape else None
        )
        gauze_anchor = gauze or gauze_corroborated
        step_pairs = [
            (rub_open, glove, "S2", "S1 và S2"),
            (glove, wipe, "S3", "S2 và S3"),
            (discard or wipe, gauze_anchor, "S4", "S3 và S4"),
            (gauze_anchor, tape, "S5", "S4 và S5"),
            (tape, s6_follow, "S6", "S5 và S6"),
        ]
        for prev_span, next_span, step_id, pair_label in step_pairs:
            if prev_span is None or next_span is None:
                continue
            gap = next_span.start - prev_span.end
            if gap <= 20.0:
                continue
            has_intervening = any(
                s.label != "background" and s.end > prev_span.end and s.start < next_span.start
                for s in spans
            )
            if has_intervening:
                continue
            bg_cov = sum(
                max(0.0, min(next_span.start, s.end) - max(prev_span.end, s.start))
                for s in spans
                if s.label == "background"
            )
            matched_pause = next(
                (p for p in pause_spans if p.start <= prev_span.end + 0.5 and p.end >= next_span.start - 0.5),
                None,
            )
            clear_gap = _clear_ratio_from_evidence(ev_dict, prev_span.end, next_span.start)
            if matched_pause is not None or (
                (bg_cov / gap) >= 0.90 and (clear_gap >= 0.50 or not ev_dict.get("timestamps"))
            ):
                pause_span = matched_pause or cham_video.Span(
                    round(prev_span.end, 3), round(next_span.start, 3), "pause", True
                )
                reason = f"Khoảng dừng ở trạng thái background giữa {pair_label} kéo dài {gap:.1f} giây, vượt ngưỡng 20 giây."
                _add_error("E08", step_id, reason, next_span.start, [pause_span])
                break

    # Nếu đã có bước phía trên báo "Có lỗi", các bước phía sau đang "Chưa đủ bằng chứng"
    # cũng được chuyển thành "Có lỗi" (giữ nguyên các mốc phát lại để người chấm kiểm tra).
    err_codes_by_step: dict[str, list[str]] = {}
    for err in result.get("errors", []):
        sid = str(err.get("step_id", "")).strip()
        code = str(err.get("code", "")).strip()
        if sid and code:
            err_codes_by_step.setdefault(sid, []).append(code)

    first_error_label: str | None = None
    for step in result.get("steps", []):
        sid = str(step.get("step_id", ""))
        status = step.get("status")
        if first_error_label is None:
            if status == cham_video.ERROR:
                codes = err_codes_by_step.get(sid, [])
                first_error_label = f"{sid} ({', '.join(codes)})" if codes else sid
        elif status == cham_video.UNKNOWN:
            old_reason = str(step.get("reason") or "").strip()
            step["status"] = cham_video.ERROR
            if old_reason:
                step["reason"] = f"Bị ảnh hưởng từ lỗi ở bước {first_error_label}: {old_reason}"
            else:
                step["reason"] = f"Không đạt do bước trước đó ({first_error_label}) đã phát sinh lỗi."

    return result


def _serialize_job_public(job: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "job_id": job["job_id"],
        "status": job["status"],
        "progress": round(float(job.get("progress", 0.0)), 4),
        "message": job.get("message", ""),
        "filename": job.get("filename", ""),
        "video_id": job.get("video_id", ""),
        "full_clip": bool(job.get("full_clip", False)),
        "confidence_threshold": float(job.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD)),
        "error": job.get("error"),
    }
    if job["status"] == "done":
        payload["result"] = {
            "video_id": job["video_id"],
            "filename": job["filename"],
            "video_url": f"/api/jobs/{job['job_id']}/video",
            "csv_url": f"/api/jobs/{job['job_id']}/csv",
            "duration_s": job["duration_s"],
            "total_frames": job["total_frames"],
            "total_detections": job["total_detections"],
            "source_fps": job["source_fps"],
            "resolution": job["resolution"],
            "codec": job["codec"],
            "device": job["device"],
            "feature_source": job.get("feature_source", "yolo11_live"),
            "preview_transcoded": job["preview_transcoded"],
            "preview_warning": job["preview_warning"],
            "score": job["score"],
            "segments": _serialize_segments(job["segments_df"]),
        }
    return payload


def _run_analysis_job(job_id: str) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return
        input_path = Path(job["input_path"])
        suffix = input_path.suffix.lower()
        video_id = job["video_id"]
        full_clip = bool(job["full_clip"])
        confidence_threshold = float(job.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        tmp_dir = Path(job["tmp_dir"])

    def _update(progress: float, message: str) -> None:
        with _JOBS_LOCK:
            j = _JOBS.get(job_id)
            if j:
                j["progress"] = max(0.0, min(1.0, float(progress)))
                j["message"] = message

    def _on_yolo_progress(ratio: float, message: str) -> None:
        clamped = max(0.0, min(1.0, float(ratio)))
        _update(0.08 + clamped * 0.77, message)

    try:
        _update(0.03, "Đang kiểm tra tệp video...")
        video_meta = phan_tich.validate_video_file(input_path)

        _update(0.06, "Đang nạp mô hình YOLO11 và MS-TCN...")
        yolo_model, class_names, mstcn_bundle = get_models()

        file_hash = _compute_file_sha256(input_path)
        feature_source = "yolo11_live"
        feature_bundle = _get_cached_feature_bundle(file_hash)
        if feature_bundle is not None:
            feature_source = "ram_cache"
            _update(0.85, "Đã dùng đặc trưng YOLO11 từ bộ nhớ đệm (video trùng tệp)...")
        else:
            feature_bundle = _load_precomputed_yolo_bundle(video_id, video_meta, class_names)
            if feature_bundle is not None:
                feature_source = "precomputed_zip"
                _put_cached_feature_bundle(file_hash, feature_bundle)
                _update(0.85, "Đã nạp đặc trưng YOLO11 trích xuất sẵn (bỏ qua chạy từng khung hình)...")
            else:
                feature_bundle = extract_features(
                    input_path,
                    video_id=video_id,
                    model=yolo_model,
                    class_names=class_names,
                    progress_callback=_on_yolo_progress,
                )
                _put_cached_feature_bundle(file_hash, feature_bundle)

        _update(0.88, "Đang phân đoạn hành động bằng MS-TCN...")
        raw_segments_df = predict_segments(
            feature_bundle,
            video_id=video_id,
            model_bundle=mstcn_bundle,
            confidence_threshold=0.0,
        )
        base_segments_df = phan_tich.normalize_segments_for_export(raw_segments_df)
        segments_df = _apply_confidence_threshold(base_segments_df, confidence_threshold)
        yolo_evidence = extract_yolo_visual_evidence(feature_bundle, base_segments_df)

        _update(0.94, "Đang chuẩn bị trình phát xem lại và chấm 6 bước...")
        preview_path = input_path
        preview_format = phan_tich.VIDEO_MIME_BY_SUFFIX.get(suffix, "video/mp4")
        preview_transcoded = False
        preview_warning: str | None = None

        if not phan_tich.is_browser_compatible_video(suffix, video_meta["codec"]):
            file_bytes = input_path.read_bytes()
            preview = phan_tich.prepare_browser_preview(
                input_path,
                file_bytes,
                suffix=suffix,
                codec=video_meta["codec"],
            )
            preview_transcoded = bool(preview["preview_transcoded"])
            preview_warning = preview["preview_warning"]
            preview_format = str(preview["preview_format"])
            if preview_transcoded:
                preview_path = tmp_dir / "preview.mp4"
                preview_path.write_bytes(preview["preview_bytes"])

        score_result = _score_job_segments(
            video_id,
            segments_df,
            full_clip=full_clip,
            threshold=confidence_threshold,
            yolo_evidence=yolo_evidence,
        )
        csv_bytes = segments_df.to_csv(index=False).encode("utf-8")

        with _JOBS_LOCK:
            j = _JOBS.get(job_id)
            if j:
                j.update(
                    {
                        "status": "done",
                        "progress": 1.0,
                        "message": "Hoàn tất phân tích video.",
                        "duration_s": round(float(feature_bundle.duration_s), 3),
                        "total_frames": int(feature_bundle.total_frames),
                        "total_detections": int(feature_bundle.total_detections),
                        "source_fps": round(float(feature_bundle.source_fps), 2),
                        "resolution": f"{video_meta['width']}x{video_meta['height']}",
                        "codec": video_meta["codec"] or "không rõ",
                        "device": str(mstcn_bundle.device),
                        "feature_source": feature_source,
                        "base_segments_df": base_segments_df,
                        "yolo_evidence": yolo_evidence,
                        "segments_df": segments_df,
                        "csv_bytes": csv_bytes,
                        "score": score_result,
                        "preview_path": str(preview_path),
                        "preview_format": preview_format,
                        "preview_transcoded": preview_transcoded,
                        "preview_warning": preview_warning,
                    }
                )
    except Exception as exc:
        with _JOBS_LOCK:
            j = _JOBS.get(job_id)
            if j:
                j["status"] = "error"
                j["error"] = str(exc) or exc.__class__.__name__
                j["message"] = f"Lỗi phân tích: {j['error']}"


def _parse_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


class UnifiedAppHandler(SimpleHTTPRequestHandler):
    """HTTP handler phục vụ đồng thời giao diện tĩnh và API phân tích trên 1 cổng."""

    protocol_version = "HTTP/1.1"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(PROJECT_ROOT), **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        # Giữ log gọn gàng, tránh spam console khi poll tiến độ.
        if args and isinstance(args[0], str) and "GET /api/jobs/" in args[0] and " 200 " in " ".join(map(str, args)):
            return
        super().log_message(format, *args)

    def _send_json(self, data: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _stream_file_with_range(self, file_path: Path, content_type: str | None = None) -> None:
        if not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Không tìm thấy tệp")
            return

        file_size = file_path.stat().st_size
        mime = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
        range_header = self.headers.get("Range")

        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header and range_header.startswith("bytes="):
            spec = range_header.split("=", 1)[1].split(",", 1)[0].strip()
            parts = spec.split("-", 1)
            try:
                if parts[0]:
                    start = int(parts[0])
                    end = int(parts[1]) if len(parts) > 1 and parts[1] else file_size - 1
                elif len(parts) > 1 and parts[1]:
                    suffix_len = int(parts[1])
                    start = max(0, file_size - suffix_len)
                    end = file_size - 1
                if start < 0 or end >= file_size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            except ValueError:
                start = 0
                end = file_size - 1
                status = HTTPStatus.OK

        chunk_len = (end - start) + 1
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(chunk_len))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        if self.command == "HEAD":
            return

        with file_path.open("rb") as f:
            f.seek(start)
            remaining = chunk_len
            buf_size = 64 * 1024
            while remaining > 0:
                chunk = f.read(min(buf_size, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(chunk)

    def do_HEAD(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/jobs/") and parsed.path.endswith("/video"):
            self._handle_job_video(parsed.path)
            return
        if parsed.path.startswith("/du-lieu/") and parsed.path.lower().endswith(
            (".mp4", ".webm", ".mov", ".avi", ".mkv")
        ):
            rel = unquote(parsed.path.lstrip("/"))
            target = (PROJECT_ROOT / rel).resolve()
            if PROJECT_ROOT in target.parents:
                self._stream_file_with_range(target)
                return
        super().do_HEAD()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            self._send_json(
                {
                    "ok": True,
                    "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
                    "supported_extensions": list(SUPPORTED_VIDEO_EXTENSIONS),
                }
            )
            return

        if path.startswith("/api/jobs/"):
            parts = [p for p in path.split("/") if p]
            # ['api', 'jobs', job_id] hoặc ['api', 'jobs', job_id, 'video'|'csv']
            if len(parts) == 3:
                job_id = parts[2]
                with _JOBS_LOCK:
                    job = _JOBS.get(job_id)
                    data = _serialize_job_public(job) if job else None
                if data is None:
                    self._send_json({"error": "Không tìm thấy phiên phân tích."}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
                return
            if len(parts) == 4 and parts[3] == "video":
                self._handle_job_video(path)
                return
            if len(parts) == 4 and parts[3] == "csv":
                self._handle_job_csv(parts[2])
                return
            self._send_json({"error": "Đường dẫn API không hợp lệ."}, HTTPStatus.NOT_FOUND)
            return

        # Hỗ trợ Range cho video tĩnh trong du-lieu/ để tua mượt trên mọi trình duyệt.
        if path.startswith("/du-lieu/") and path.lower().endswith(
            (".mp4", ".webm", ".mov", ".avi", ".mkv")
        ):
            rel = unquote(path.lstrip("/"))
            target = (PROJECT_ROOT / rel).resolve()
            if PROJECT_ROOT in target.parents:
                self._stream_file_with_range(target)
                return

        super().do_GET()

    def _handle_job_video(self, path: str) -> None:
        parts = [p for p in path.split("/") if p]
        job_id = parts[2] if len(parts) >= 3 else ""
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            preview_path = Path(job["preview_path"]) if job and job.get("preview_path") else None
            preview_format = job.get("preview_format") if job else None
        if preview_path is None or not preview_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Video chưa sẵn sàng")
            return
        self._stream_file_with_range(preview_path, content_type=preview_format)

    def _handle_job_csv(self, job_id: str) -> None:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            csv_bytes = job.get("csv_bytes") if job else None
            video_id = job.get("video_id", "predictions") if job else "predictions"
        if csv_bytes is None:
            self._send_json({"error": "Chưa có dữ liệu CSV."}, HTTPStatus.NOT_FOUND)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{video_id}_predictions.csv"')
        self.send_header("Content-Length", str(len(csv_bytes)))
        self.end_headers()
        self.wfile.write(csv_bytes)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/analyze":
            self._handle_analyze_upload()
            return

        if path.startswith("/api/jobs/") and path.endswith("/rescore"):
            parts = [p for p in path.split("/") if p]
            if len(parts) == 4:
                self._handle_job_rescore(parts[2])
                return

        self._send_json({"error": "Đường dẫn API không tồn tại."}, HTTPStatus.NOT_FOUND)

    def _handle_analyze_upload(self) -> None:
        content_length_raw = self.headers.get("Content-Length")
        if content_length_raw is None:
            self._send_json({"error": "Thiếu Content-Length."}, HTTPStatus.LENGTH_REQUIRED)
            return
        try:
            content_length = int(content_length_raw)
        except ValueError:
            self._send_json({"error": "Content-Length không hợp lệ."}, HTTPStatus.BAD_REQUEST)
            return

        if content_length <= 0:
            self._send_json({"error": "Tệp tải lên rỗng (0 byte)."}, HTTPStatus.BAD_REQUEST)
            return
        if content_length > MAX_UPLOAD_BYTES:
            max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
            self._send_json(
                {"error": f"Tệp vượt quá giới hạn tối đa {max_mb} MB."},
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return

        query = parse_qs(urlparse(self.path).query)
        raw_name = unquote(
            self.headers.get("X-Filename")
            or (query.get("filename", ["uploaded_video.mp4"])[0])
        )
        original_name = Path(raw_name or "uploaded_video.mp4").name
        full_clip = _parse_bool(
            self.headers.get("X-Full-Clip")
            or (query.get("full_clip", ["false"])[0])
        )
        confidence_threshold = _parse_threshold(
            self.headers.get("X-Confidence-Threshold")
            or (query.get("confidence_threshold", [None])[0])
        )
        suffix = Path(original_name).suffix.lower()
        if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
            supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
            self._send_json(
                {"error": f"Định dạng '{suffix or '(không có đuôi)'}' không được hỗ trợ. Hỗ trợ: {supported}."},
                HTTPStatus.BAD_REQUEST,
            )
            return

        tmp_dir = Path(tempfile.mkdtemp(prefix="hop_nhat_video_"))

        try:
            input_path = tmp_dir / f"input{suffix}"
            remaining = content_length
            with input_path.open("wb") as out_f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    out_f.write(chunk)
                    remaining -= len(chunk)

            if not input_path.is_file() or input_path.stat().st_size == 0:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                self._send_json({"error": "Tệp tải lên rỗng (0 byte)."}, HTTPStatus.BAD_REQUEST)
                return

            job_id = uuid.uuid4().hex[:12]
            video_id = _sanitize_video_id(Path(original_name).stem)

            with _JOBS_LOCK:
                _JOBS[job_id] = {
                    "job_id": job_id,
                    "status": "running",
                    "progress": 0.01,
                    "message": "Đã nhận video, bắt đầu phân tích...",
                    "filename": original_name,
                    "video_id": video_id,
                    "full_clip": full_clip,
                    "confidence_threshold": confidence_threshold,
                    "error": None,
                    "tmp_dir": str(tmp_dir),
                    "input_path": str(input_path),
                    "created_at": time.time(),
                }
                _JOB_ORDER.append(job_id)
                _prune_old_jobs()

            worker = threading.Thread(target=_run_analysis_job, args=(job_id,), daemon=True)
            worker.start()

            self._send_json(
                {
                    "job_id": job_id,
                    "status": "running",
                    "video_id": video_id,
                    "filename": original_name,
                    "full_clip": full_clip,
                },
                HTTPStatus.ACCEPTED,
            )
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self._send_json({"error": f"Không thể nhận tệp tải lên: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_job_rescore(self, job_id: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self._send_json({"error": "Dữ liệu JSON không hợp lệ."}, HTTPStatus.BAD_REQUEST)
            return

        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if not job or job.get("status") != "done":
                self._send_json({"error": "Phiên phân tích chưa sẵn sàng để chấm lại."}, HTTPStatus.NOT_FOUND)
                return
            base_segments_df = job.get("base_segments_df", job["segments_df"])
            yolo_evidence = job.get("yolo_evidence", {})
            video_id = job["video_id"]
            current_full_clip = bool(job.get("full_clip", False))
            current_threshold = float(job.get("confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD))

        full_clip = _parse_bool(body["full_clip"]) if "full_clip" in body else current_full_clip
        confidence_threshold = (
            _parse_threshold(body["confidence_threshold"], current_threshold)
            if "confidence_threshold" in body
            else current_threshold
        )

        segments_df = _apply_confidence_threshold(base_segments_df, confidence_threshold)
        score_result = _score_job_segments(
            video_id,
            segments_df,
            full_clip=full_clip,
            threshold=confidence_threshold,
            yolo_evidence=yolo_evidence,
        )
        csv_bytes = segments_df.to_csv(index=False).encode("utf-8")

        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if not job:
                self._send_json({"error": "Không tìm thấy phiên phân tích."}, HTTPStatus.NOT_FOUND)
                return
            job["full_clip"] = full_clip
            job["confidence_threshold"] = confidence_threshold
            job["segments_df"] = segments_df
            job["csv_bytes"] = csv_bytes
            job["score"] = score_result
            payload = _serialize_job_public(job)

        self._send_json(payload)


def create_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), UnifiedAppHandler)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Máy chủ web hợp nhất 1 cổng: nạp video và xem kết quả phân tích 6 bước."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Địa chỉ lắng nghe (mặc định: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Cổng lắng nghe (mặc định: {DEFAULT_PORT})")
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    print(f"Đang chạy ứng dụng hợp nhất tại: http://{args.host}:{args.port}")
    print("Nhấn Ctrl+C để dừng.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐang dừng máy chủ...")
    finally:
        server.server_close()
        _cleanup_all_jobs()


if __name__ == "__main__":
    main()
