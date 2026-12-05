"""Trang Streamlit độc lập để tải, phân tích và chấm nhận xét 6 bước cho video mới."""

from __future__ import annotations

from collections.abc import MutableMapping
import hashlib
import inspect
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import cv2
import pandas as pd
import streamlit as st

import cham_video
from detection.yolo_extractor import (
    DEFAULT_YOLO_WEIGHTS,
    SUPPORTED_VIDEO_EXTENSIONS,
    _sanitize_video_id,
    extract_features,
    load_yolo_model,
)
from segmentation.mstcn_predictor import (
    DEFAULT_MSTCN_DIR,
    MSTCNBundle,
    OUTPUT_COLUMNS,
    load_mstcn_bundle,
    predict_segments,
)

ACTION_LABELS_VI: dict[str, str] = {
    "background": "Nền / chuyển tiếp",
    "rubbing_hands": "Vệ sinh tay",
    "donning_gloves": "Mang găng",
    "wiping_wound": "Lau vết thương",
    "placing_gauze": "Đặt gạc",
    "taping": "Dán băng keo",
    "doffing_gloves": "Tháo găng",
    "disposing_materials": "Bỏ vật tư",
}

STATUS_BADGE_COLORS: dict[str, str] = {
    cham_video.PASS: "green",
    cham_video.ERROR: "red",
    cham_video.REVIEW: "orange",
    cham_video.UNKNOWN: "gray",
}

DEFAULT_SCORE_THRESHOLD = 0.8
UPLOAD_TYPES: list[str] = [ext.lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS]

BROWSER_NATIVE_CODECS: dict[str, set[str]] = {
    ".mp4": {"h264", "avc1", "x264"},
    ".webm": {"vp80", "vp08", "vp90", "vp09", "av01"},
}

VIDEO_MIME_BY_SUFFIX: dict[str, str] = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
}

FULL_CLIP_KEY_PREFIX = "full_clip_decl_"


def _stretch_width_kwargs(widget_fn: Any) -> dict[str, Any]:
    """Dùng width='stretch' trên Streamlit mới để tránh cảnh báo deprecation, giữ tương thích bản cũ."""
    params = inspect.signature(widget_fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    return {"use_container_width": True}


@st.cache_resource(show_spinner="Đang nạp mô hình YOLO11 và MS-TCN...")
def load_models() -> tuple[Any, tuple[str, ...], MSTCNBundle]:
    """Chỉ cache tài nguyên mô hình (YOLO11 + MS-TCN + StandardScaler)."""
    yolo_model, class_names = load_yolo_model(DEFAULT_YOLO_WEIGHTS)
    mstcn_bundle = load_mstcn_bundle(DEFAULT_MSTCN_DIR)
    return yolo_model, class_names, mstcn_bundle


def decode_fourcc(fourcc_value: int | float) -> str:
    """Chuyển mã FOURCC từ OpenCV thành chuỗi codec thường, loại ký tự rỗng."""
    code = int(fourcc_value or 0)
    if code <= 0:
        return ""
    chars = [chr((code >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(ch for ch in chars if ch.isprintable()).strip().lower()


def is_browser_compatible_video(suffix: str, codec: str) -> bool:
    """Kiểm tra tệp video có phát trực tiếp ổn định trên trình duyệt hay không."""
    ext = (suffix or "").strip().lower()
    norm_codec = (codec or "").strip("\x00 ").lower()
    return ext in BROWSER_NATIVE_CODECS and norm_codec in BROWSER_NATIVE_CODECS[ext]


def find_ffmpeg_executable() -> str | None:
    """Tìm ffmpeg từ imageio-ffmpeg (ưu tiên) hoặc PATH hệ thống."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def prepare_browser_preview(
    video_path: Path,
    original_bytes: bytes,
    *,
    suffix: str,
    codec: str,
    ffmpeg_exe: str | None = None,
) -> dict[str, Any]:
    """Chuẩn bị bản xem trước tương thích trình duyệt, giữ nguyên mốc thời gian."""
    ext = (suffix or video_path.suffix).strip().lower()
    native_mime = VIDEO_MIME_BY_SUFFIX.get(ext, "video/mp4")

    if is_browser_compatible_video(ext, codec):
        return {
            "preview_bytes": original_bytes,
            "preview_format": native_mime,
            "preview_transcoded": False,
            "preview_warning": None,
        }

    exe = ffmpeg_exe if ffmpeg_exe is not None else find_ffmpeg_executable()
    if not exe:
        return {
            "preview_bytes": original_bytes,
            "preview_format": native_mime,
            "preview_transcoded": False,
            "preview_warning": (
                f"Video dùng định dạng/codec `{ext or 'không rõ'}` (`{codec or 'không rõ'}`) "
                "có thể không phát trực tiếp được trên một số trình duyệt. "
                "Cài thêm `imageio-ffmpeg` để tự động tạo bản xem trước MP4 (H.264) giữ nguyên mốc thời gian."
            ),
        }

    preview_path = video_path.parent / "preview_h264.mp4"
    attempts = [
        [
            exe,
            "-y",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(preview_path),
        ],
        [
            exe,
            "-y",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(preview_path),
        ],
    ]

    for cmd in attempts:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and preview_path.is_file() and preview_path.stat().st_size > 0:
            return {
                "preview_bytes": preview_path.read_bytes(),
                "preview_format": "video/mp4",
                "preview_transcoded": True,
                "preview_warning": None,
            }

    return {
        "preview_bytes": original_bytes,
        "preview_format": native_mime,
        "preview_transcoded": False,
        "preview_warning": (
            "Không thể chuyển đổi bản xem trước sang MP4 (H.264); đang phát trực tiếp dữ liệu gốc "
            "(trình duyệt có thể không hỗ trợ codec này)."
        ),
    }


def validate_video_file(video_path: Path) -> dict[str, Any]:
    """Kiểm tra video có mở được và đọc được ít nhất 1 khung hình hợp lệ hay không."""
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise ValueError("Tệp video rỗng hoặc không tồn tại.")

    suffix = video_path.suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise ValueError(
            f"Định dạng '{suffix or '(không có đuôi)'}' không được hỗ trợ. "
            f"Vui lòng chọn tệp: {supported}."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(
            "Không mở được tệp video. Tệp có thể bị hỏng hoặc dùng codec không được OpenCV hỗ trợ."
        )

    try:
        # Giữ đúng hướng khung hình theo metadata xoay của điện thoại.
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise ValueError("Không đọc được khung hình hợp lệ từ video (tệp hỏng hoặc không có hình).")
        height, width = frame.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError("Kích thước khung hình video không hợp lệ.")
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        codec = decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        return {
            "width": int(width),
            "height": int(height),
            "fps": round(raw_fps, 2) if raw_fps > 0 else 0.0,
            "frame_count": frame_count,
            "codec": codec,
        }
    finally:
        cap.release()


def normalize_segments_for_export(segments_df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa bảng đoạn đúng 6 cột và tương thích bộ chấm cham_video.py."""
    if segments_df is None or segments_df.empty:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS))

    df = segments_df.loc[:, list(OUTPUT_COLUMNS)].copy()
    df["video_id"] = df["video_id"].astype(str).str.strip()
    df["start_s"] = df["start_s"].astype(float).round(3)
    df["end_s"] = df["end_s"].astype(float).round(3)
    df["action"] = df["action"].astype(str).str.strip()
    df["confidence"] = df["confidence"].astype(float).clip(0.0, 1.0).round(4)
    # cham_video.py chỉ chấp nhận 'ok' hoặc 'uncertain'; mọi trạng thái thiếu quan sát đưa về 'uncertain'.
    df["quality"] = df["quality"].astype(str).str.strip().apply(
        lambda val: "ok" if val == "ok" else "uncertain"
    )
    df = df[df["end_s"] > df["start_s"]].sort_values(["start_s", "end_s"]).reset_index(drop=True)
    return df


def segments_df_to_spans(
    segments_df: pd.DataFrame,
    *,
    threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> list[cham_video.Span]:
    """Chuyển bảng đoạn thực tế sang danh sách Span với cờ reliable đúng quy tắc cham_video.py."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Ngưỡng tin cậy phải nằm trong [0, 1].")

    df = normalize_segments_for_export(segments_df)
    if df.empty:
        return []

    spans: list[cham_video.Span] = []
    for row in df.itertuples(index=False):
        start = float(row.start_s)
        end = float(row.end_s)
        label = str(row.action).strip()
        confidence = float(row.confidence)
        quality = str(row.quality).strip()

        if not (0.0 <= start < end and math.isfinite(end)):
            raise ValueError(f"Khoảng thời gian đoạn không hợp lệ: [{start}, {end}]")
        if label not in cham_video.ACTIONS:
            raise ValueError(f"Nhãn hành động không hợp lệ: {label}")
        if not (0.0 <= confidence <= 1.0) or quality not in {"ok", "uncertain"}:
            raise ValueError("Độ tin cậy hoặc quality không hợp lệ.")

        reliable = quality == "ok" and confidence >= threshold
        spans.append(cham_video.Span(start=start, end=end, label=label, reliable=reliable))

    spans.sort(key=lambda s: (s.start, s.end))
    if any(a.end > b.start for a, b in zip(spans, spans[1:])):
        raise ValueError("Các đoạn dự đoán bị chồng lấn thời gian.")
    return spans


def score_segments(
    video_id: str,
    segments_df: pd.DataFrame,
    *,
    full_clip: bool = False,
    threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> dict[str, Any] | None:
    """Chấm 6 bước bằng cham_video.score() mà không bao giờ suy diễn bằng chứng phụ."""
    spans = segments_df_to_spans(segments_df, threshold=threshold)
    if not spans:
        return None
    # Không bao giờ tự tổng hợp bằng chứng clear / bare_hand_tool / pause từ confidence của mô hình.
    return cham_video.score(video_id, spans, [], bool(full_clip))


def group_errors_by_step(score_result: dict[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    """Gom danh sách lỗi từ cham_video.score() theo từng step_id (S1..S6)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    if not score_result:
        return grouped
    for err in score_result.get("errors", []):
        step_id = str(err.get("step_id", "")).strip()
        if step_id:
            grouped.setdefault(step_id, []).append(err)
    return grouped


def replay_window_seconds(
    start_s: float,
    end_s: float,
    duration_s: float | None = None,
) -> tuple[int, int]:
    """Quy đổi khoảng phát lại (giây thập phân) sang (start_time, end_time) nguyên bao trọn đoạn cho st.video."""
    start_val = max(0.0, float(start_s))
    end_val = max(start_val, float(end_s))

    start_sec = int(math.floor(start_val))
    end_sec = int(math.ceil(end_val))
    if duration_s is not None and math.isfinite(duration_s) and duration_s > 0:
        max_sec = max(1, int(math.ceil(float(duration_s))))
        start_sec = min(start_sec, max_sec - 1)
        end_sec = min(end_sec, max_sec)
    if end_sec <= start_sec:
        end_sec = start_sec + 1
    return start_sec, end_sec


def format_seconds_vi(seconds: float) -> str:
    """Định dạng mốc thời gian ngắn gọn bằng giây cho giao diện tiếng Việt."""
    return f"{float(seconds):.1f}s"


def build_player_key(upload_sig: str | None, active_replay: dict[str, Any] | None) -> str:
    """Tạo khóa container ổn định cho mỗi lần phát lại (chỉ đổi khi bấm phát lại mới hoặc đổi video)."""
    token = hashlib.sha256((upload_sig or "none").encode("utf-8")).hexdigest()[:12]
    if not active_replay:
        return f"video_player_{token}_full"
    seq = int(active_replay.get("seq", 0))
    return f"video_player_{token}_replay_{seq}"


def analyze_video_bytes(
    file_bytes: bytes,
    filename: str,
    *,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Ghi video ra tệp tạm, xác thực đọc được, chạy YOLO11 + MS-TCN và chuẩn bị bản xem trước."""
    if not file_bytes:
        raise ValueError("Tệp tải lên rỗng (0 byte).")

    original_name = Path(filename or "uploaded_video.mp4").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(SUPPORTED_VIDEO_EXTENSIONS)
        raise ValueError(
            f"Định dạng '{suffix or '(không có đuôi)'}' không được hỗ trợ. "
            f"Vui lòng chọn tệp: {supported}."
        )

    video_id = _sanitize_video_id(Path(original_name).stem)

    def _emit_progress(ratio: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(max(0.0, min(1.0, float(ratio))), message)

    def _on_yolo_progress(ratio: float, message: str) -> None:
        clamped = max(0.0, min(1.0, float(ratio)))
        scaled = 0.08 + clamped * 0.77
        _emit_progress(scaled, message)

    with tempfile.TemporaryDirectory(prefix="phan_tich_video_") as tmp_dir:
        tmp_path = Path(tmp_dir) / f"input{suffix}"
        tmp_path.write_bytes(file_bytes)

        _emit_progress(0.03, "Đang kiểm tra tệp video...")
        video_meta = validate_video_file(tmp_path)

        _emit_progress(0.06, "Đang nạp mô hình YOLO11 và MS-TCN...")
        yolo_model, class_names, mstcn_bundle = load_models()

        feature_bundle = extract_features(
            tmp_path,
            video_id=video_id,
            model=yolo_model,
            class_names=class_names,
            progress_callback=_on_yolo_progress,
        )
        _emit_progress(0.88, "Đang phân đoạn hành động bằng MS-TCN...")
        raw_segments_df = predict_segments(
            feature_bundle,
            video_id=video_id,
            model_bundle=mstcn_bundle,
        )
        segments_df = normalize_segments_for_export(raw_segments_df)

        _emit_progress(0.95, "Đang chuẩn bị trình phát xem lại và chấm 6 bước...")
        preview = prepare_browser_preview(
            tmp_path,
            file_bytes,
            suffix=suffix,
            codec=video_meta["codec"],
        )

    csv_bytes = segments_df.to_csv(index=False).encode("utf-8")
    return {
        "video_id": video_id,
        "filename": original_name,
        "duration_s": feature_bundle.duration_s,
        "total_frames": feature_bundle.total_frames,
        "total_detections": feature_bundle.total_detections,
        "source_fps": feature_bundle.source_fps,
        "resolution": f"{video_meta['width']}x{video_meta['height']}",
        "codec": video_meta["codec"] or "không rõ",
        "device": mstcn_bundle.device,
        "segments_df": segments_df,
        "csv_bytes": csv_bytes,
        "preview_bytes": preview["preview_bytes"],
        "preview_format": preview["preview_format"],
        "preview_transcoded": preview["preview_transcoded"],
        "preview_warning": preview["preview_warning"],
    }


def _upload_signature(filename: str, file_bytes: bytes) -> str:
    """Tạo khóa định danh duy nhất cho mỗi lần tải tệp để cô lập kết quả và trạng thái phát lại."""
    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    return f"{filename}:{len(file_bytes)}:{digest}"


def sync_upload_state(state: MutableMapping[str, Any], current_sig: str | None) -> bool:
    """Xóa sạch kết quả, lỗi, trạng thái phát lại và xác nhận trọn bài khi đổi hoặc xóa tệp."""
    if state.get("active_upload_sig") == current_sig:
        return False

    state["active_upload_sig"] = current_sig
    state["analysis_result"] = None
    state["analysis_error"] = None
    state["active_replay"] = None
    state["replay_seq"] = 0

    for key in [k for k in list(state.keys()) if str(k).startswith(FULL_CLIP_KEY_PREFIX)]:
        del state[key]
    return True


def _render_step_card(
    step: dict[str, Any],
    step_errors: list[dict[str, Any]],
    *,
    upload_token: str,
    active_replay: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Hiển thị thẻ nhận xét cho một bước S1–S6 và trả về đoạn phát lại nếu người dùng bấm nút."""
    clicked_replay: dict[str, Any] | None = None
    step_id = step["step_id"]
    status = step["status"]
    badge_color = STATUS_BADGE_COLORS.get(status, "gray")

    with st.container(border=True):
        header_col, status_col = st.columns([3, 2])
        with header_col:
            st.markdown(f"**{step_id} · {step['name']}**")
        with status_col:
            st.badge(status, color=badge_color)

        st.write(step["reason"])

        if step_errors:
            error_parts = [
                f"`{err['code']}` (xác nhận lúc {format_seconds_vi(err['confirmed_at_s'])})"
                for err in step_errors
            ]
            st.error("Mã lỗi ghi nhận: " + ", ".join(error_parts))

        replays = step.get("replay") or []
        if not replays:
            st.caption("Chưa có mốc đoạn cụ thể để phát lại cho bước này.")
        else:
            btn_cols = st.columns(min(len(replays), 3))
            for idx, span in enumerate(replays):
                start_s = float(span["start_s"])
                end_s = float(span["end_s"])
                is_selected = (
                    active_replay is not None
                    and active_replay.get("step_id") == step_id
                    and math.isclose(float(active_replay.get("start_s", -1.0)), start_s, abs_tol=1e-3)
                    and math.isclose(float(active_replay.get("end_s", -1.0)), end_s, abs_tol=1e-3)
                )
                label = f"▶ Phát lại {format_seconds_vi(start_s)} – {format_seconds_vi(end_s)}"
                col = btn_cols[idx % len(btn_cols)]
                if col.button(
                    label,
                    key=f"replay_{upload_token}_{step_id}_{idx}",
                    type="primary" if is_selected else "secondary",
                    **_stretch_width_kwargs(col.button),
                ):
                    clicked_replay = {
                        "step_id": step_id,
                        "step_name": step["name"],
                        "start_s": start_s,
                        "end_s": end_s,
                    }

    return clicked_replay


def main() -> None:
    st.set_page_config(
        page_title="Phân tích & chấm 6 bước video mới — YOLO11 + MS-TCN",
        layout="wide",
    )

    st.title("Phân tích và nhận xét 6 bước quy trình")
    st.caption(
        "Tải video thực hành để chạy trực tiếp bộ mô hình YOLO11 + MS-TCN cục bộ, "
        "chấm nhận xét 6 bước (S1–S6) qua bộ chấm quy tắc và phát lại từng mốc ngay trên video vừa tải."
    )

    uploaded_file = st.file_uploader(
        "Chọn tệp video thực hành",
        type=UPLOAD_TYPES,
        accept_multiple_files=False,
        help="Hỗ trợ: " + ", ".join(SUPPORTED_VIDEO_EXTENSIONS),
    )

    if uploaded_file is None:
        sync_upload_state(st.session_state, None)
        st.info("Tải một tệp video rồi bấm nút **Phân tích video** để nhận xét 6 bước và phát lại từng đoạn.")
        return

    file_bytes = uploaded_file.getvalue()
    current_sig = _upload_signature(uploaded_file.name, file_bytes)
    sync_upload_state(st.session_state, current_sig)
    upload_token = hashlib.sha256(current_sig.encode("utf-8")).hexdigest()[:12]

    size_mb = len(file_bytes) / (1024 * 1024)
    video_id_preview = _sanitize_video_id(Path(uploaded_file.name).stem)
    st.write(
        f"Tệp đã chọn: **{uploaded_file.name}** ({size_mb:.2f} MB) · "
        f"Mã `video_id`: `{video_id_preview}`"
    )

    full_clip = st.checkbox(
        "Tôi xác nhận video này ghi trọn bài thực hành từ đầu đến hết (không bị cắt đầu/đuôi)",
        value=False,
        key=f"{FULL_CLIP_KEY_PREFIX}{upload_token}",
        help=(
            "Mặc định tắt. Chỉ bật khi bạn chắc chắn video ghi đầy đủ từ 0 giây đến cuối bài. "
            "Hệ thống không tự suy diễn bằng chứng clear, bare_hand_tool hay pause từ độ tin cậy mô hình."
        ),
    )

    analyze_clicked = st.button("Phân tích video", type="primary")

    if analyze_clicked:
        st.session_state["analysis_result"] = None
        st.session_state["analysis_error"] = None
        st.session_state["active_replay"] = None
        st.session_state["replay_seq"] = 0

        progress_bar = st.progress(0.0, text="Đang kiểm tra video và nạp mô hình...")

        def _on_progress(ratio: float, message: str) -> None:
            clamped = max(0.0, min(1.0, float(ratio)))
            progress_bar.progress(clamped, text=message)

        try:
            result = analyze_video_bytes(
                file_bytes,
                uploaded_file.name,
                progress_callback=_on_progress,
            )
            progress_bar.progress(1.0, text="Hoàn tất phân tích video.")
            st.session_state["analysis_result"] = result
        except Exception as exc:
            progress_bar.empty()
            st.session_state["analysis_error"] = str(exc) or exc.__class__.__name__

    error_msg = st.session_state.get("analysis_error")
    if error_msg:
        st.error(f"Không thể phân tích video: {error_msg}")

    result = st.session_state.get("analysis_result")
    if result is None:
        return

    segments_df: pd.DataFrame = result["segments_df"]
    try:
        score_result = score_segments(
            result["video_id"],
            segments_df,
            full_clip=full_clip,
            threshold=DEFAULT_SCORE_THRESHOLD,
        )
    except ValueError as exc:
        st.error(f"Không thể chấm các đoạn dự đoán: {exc}")
        score_result = None

    active_replay: dict[str, Any] | None = st.session_state.get("active_replay")

    if score_result is not None:
        steps = score_result["steps"]
        errors = score_result["errors"]
        pass_count = sum(1 for s in steps if s["status"] == cham_video.PASS)
        error_count = sum(1 for s in steps if s["status"] == cham_video.ERROR)
        review_count = sum(1 for s in steps if s["status"] == cham_video.REVIEW)
        unknown_count = sum(1 for s in steps if s["status"] == cham_video.UNKNOWN)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Đạt", f"{pass_count}/6")
        m2.metric("Có lỗi", f"{error_count}/6")
        m3.metric("Cần xem lại", f"{review_count}/6")
        m4.metric("Chưa đủ bằng chứng", f"{unknown_count}/6")

        if errors:
            summary_items = [
                f"**{err['code']}** ({err['step_id']} · {format_seconds_vi(err['confirmed_at_s'])}): {err['reason']}"
                for err in errors
            ]
            st.error("Phát hiện lỗi quy trình:\n\n- " + "\n- ".join(summary_items))

    st.subheader("Trình phát video")
    if result.get("preview_warning"):
        st.warning(result["preview_warning"])
    elif result.get("preview_transcoded"):
        st.caption(
            "Đã tạo bản xem trước MP4 (H.264) tương thích trình duyệt và giữ nguyên mốc thời gian; "
            "mô hình vẫn suy luận trực tiếp trên video gốc bạn tải lên."
        )

    if active_replay is not None:
        start_sec, end_sec = replay_window_seconds(
            active_replay["start_s"],
            active_replay["end_s"],
            result.get("duration_s"),
        )
        info_col, reset_col = st.columns([4, 1])
        with info_col:
            st.info(
                f"Đang phát lại **{active_replay['step_id']} · {active_replay['step_name']}** "
                f"({format_seconds_vi(active_replay['start_s'])} – {format_seconds_vi(active_replay['end_s'])}, "
                f"khung phát trình duyệt {start_sec}s – {end_sec}s)."
            )
        with reset_col:
            if st.button(
                "Xem toàn bộ video",
                key=f"reset_replay_{upload_token}",
                **_stretch_width_kwargs(st.button),
            ):
                st.session_state["active_replay"] = None
                st.rerun()
        player_kwargs: dict[str, Any] = {
            "start_time": start_sec,
            "end_time": end_sec,
            "autoplay": True,
        }
    else:
        st.caption("Bấm nút **Phát lại** ở từng bước bên dưới để tua và tự động phát đúng đoạn cần xem.")
        player_kwargs = {
            "start_time": 0,
            "end_time": None,
            "autoplay": False,
        }

    player_key = build_player_key(current_sig, active_replay)
    with st.container(key=player_key):
        st.video(
            result["preview_bytes"],
            format=result["preview_format"],
            **player_kwargs,
        )

    st.subheader("Nhận xét 6 bước (S1–S6)")
    if score_result is None:
        st.warning("Không tạo được đoạn hành động hợp lệ từ video này để chấm 6 bước.")
    else:
        st.caption(
            "Kết quả chấm chỉ dùng các đoạn đáng tin cậy từ mô hình (`quality = ok`, `confidence >= 0.80`) "
            "và không suy diễn bằng chứng `clear`, `bare_hand_tool` hay `pause`. "
            "Các bước thiếu bằng chứng vẫn giữ nút phát lại đoạn gợi ý để người chấm tự kiểm tra."
        )
        errors_by_step = group_errors_by_step(score_result)
        selected_replay: dict[str, Any] | None = None

        steps_list = score_result["steps"]
        for row_idx in range(0, len(steps_list), 2):
            cols = st.columns(2)
            for col_offset, step in enumerate(steps_list[row_idx : row_idx + 2]):
                with cols[col_offset]:
                    clicked = _render_step_card(
                        step,
                        errors_by_step.get(step["step_id"], []),
                        upload_token=upload_token,
                        active_replay=active_replay,
                    )
                    if clicked is not None:
                        selected_replay = clicked

        if selected_replay is not None:
            next_seq = int(st.session_state.get("replay_seq", 0)) + 1
            st.session_state["replay_seq"] = next_seq
            st.session_state["active_replay"] = {**selected_replay, "seq": next_seq}
            st.rerun()

    with st.expander("Dữ liệu kỹ thuật, bảng đoạn hành động và CSV", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mã video", result["video_id"])
        c2.metric("Thời lượng", f"{result['duration_s']:.1f} s")
        c3.metric("Số đoạn hành động", len(segments_df))
        c4.metric("Khung hình / Phát hiện", f"{result['total_frames']} / {result['total_detections']}")

        st.caption(
            f"Độ phân giải: {result['resolution']} · Codec nguồn: `{result['codec']}` · "
            f"FPS nguồn: {result['source_fps']} · Thiết bị suy luận: {result['device']}"
        )

        if segments_df.empty:
            st.warning("Không có đoạn hành động nào được tạo từ video này.")
        else:
            display_df = segments_df.copy()
            display_df.insert(
                4,
                "mo_ta",
                display_df["action"].map(lambda a: ACTION_LABELS_VI.get(a, a)),
            )
            st.dataframe(display_df, hide_index=True, **_stretch_width_kwargs(st.dataframe))

        st.download_button(
            label="Tải predictions.csv",
            data=result["csv_bytes"],
            file_name="predictions.csv",
            mime="text/csv",
            key=f"download_csv_{upload_token}",
        )

        if score_result is not None:
            st.json(score_result, expanded=False)


if __name__ == "__main__":
    main()
