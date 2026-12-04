"""Giao diện Streamlit End-to-End giám sát quy trình thay băng y tế (YOLO11 -> MS-TCN -> FSM).

Gồm 2 tab độc lập:
- Tab 1: Phân tích Video trực tiếp (End-to-End) — upload video hoặc chọn video mẫu,
  chạy trọn chuỗi YOLO11 (Huy) -> MS-TCN (Mạnh) -> FSM (Đạt), hiển thị checklist 6 bước SOP,
  timeline Plotly, bảng cảnh báo/phân đoạn và tải CSV.
- Tab 2: Đánh giá & Đối chiếu CSV — giữ nguyên toàn bộ chế độ nạp nhãn thủ công / predictions.csv,
  đối chiếu với errors.csv (tuyệt đối không đưa errors.csv vào FSM) và bổ sung tổng hợp chỉ số Mốc 4.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from detection.yolo_extractor import (
    DEFAULT_CONFIDENCE,
    DEFAULT_NMS_IOU,
    DEFAULT_SAMPLE_HZ,
    select_torch_device,
)
from fsm import FSMConfig, load_config, run_fsm_with_trace
from pipeline.evaluation import SOPStepStatus, build_sop_checklist, evaluate_dataset
from pipeline.playback import build_playback_html, build_playback_snapshots
from pipeline.runner import PipelineResult, run_end_to_end_from_bytes, run_end_to_end_pipeline
from pipeline.ui_helpers import (
    PROJECT_DIR,
    build_action_timeline,
    download_csv_url,
    find_video_file,
    ground_truth_comparison,
    list_sample_videos,
    load_segments_from_csv_bytes,
    mapping_from_config,
    metadata_lookup,
    original_video_name,
    read_json,
    read_sidecar_csv,
    resolve_project_path,
    state_at_time,
)


FSM_CONFIG_PATH = PROJECT_DIR / "fsm_config.json"
APP_CONFIG_PATH = PROJECT_DIR / "app_config.json"

SOP_STATUS_BADGES: dict[str, str] = {
    "Đã hoàn thành": "✅",
    "Đang thực hiện": "🔵",
    "Bỏ qua": "🔴",
    "Sai thứ tự": "🟠",
    "Không đủ quan sát": "🟡",
    "Chưa thực hiện": "⚪",
}

st.set_page_config(
    page_title="Giám sát quy trình thay băng (End-to-End)",
    page_icon="🩺",
    layout="wide",
)


# =============================================================================
# 1. CẤU HÌNH NGƯỠNG FSM TRONG SIDEBAR (TIMEOUT & CONFIDENCE)
# =============================================================================
def _step_display_title(action: str, step_index: int, raw_config: dict[str, Any]) -> str:
    for item in raw_config.get("workflow", {}).get("steps", []):
        if item.get("action") == action:
            step_id = item.get("id", f"S{step_index}")
            name = item.get("name", "")
            return f"{step_id} · {name} ({action})" if name else f"{step_id} · {action}"
    return f"Bước {step_index} · {action}"


def _sidebar_timeout_settings(
    base_config: FSMConfig, raw_config: dict[str, Any]
) -> dict[str, float]:
    """Cho phép xem/chỉnh ngưỡng quá thời gian (E08) theo từng bước."""
    active_values = dict(
        st.session_state.get("timeout_overrides", base_config.timeout_seconds_by_action)
    )
    saved_message = st.session_state.pop("timeout_settings_message", None)
    if saved_message:
        st.sidebar.success(saved_message)

    with st.sidebar.expander("⏱️ Ngưỡng thời gian theo bước (E08)", expanded=False):
        st.caption("Mặc định 20.0 giây giữa 2 bước liên tiếp. Để trống để tắt kiểm tra bước đó.")
        with st.form("timeout_settings_form"):
            for step_index, action in enumerate(base_config.steps, start=1):
                current = active_values.get(action)
                st.text_input(
                    f"{_step_display_title(action, step_index, raw_config)} (giây)",
                    value="" if current is None else str(current),
                    key=f"timeout_input_{action}",
                    placeholder="Chưa thiết lập",
                )
            apply_clicked = st.form_submit_button("Áp dụng cho phiên này")
            save_clicked = st.form_submit_button("Lưu vào fsm_config.json")

        if apply_clicked or save_clicked:
            validated: dict[str, float] = {}
            errors: list[str] = []
            for action in base_config.steps:
                raw_val = st.session_state.get(f"timeout_input_{action}", "").strip()
                if not raw_val:
                    continue
                try:
                    number = float(raw_val)
                    if not math.isfinite(number) or number <= 0:
                        raise ValueError
                except ValueError:
                    errors.append(action)
                else:
                    validated[action] = number

            if errors:
                st.sidebar.error("Giá trị timeout phải > 0. Kiểm tra: " + ", ".join(errors))
            else:
                if save_clicked:
                    updated = dict(raw_config)
                    timeouts = dict(updated.get("timeouts", {}))
                    timeouts["seconds_by_action"] = validated
                    updated["timeouts"] = timeouts
                    FSM_CONFIG_PATH.write_text(
                        json.dumps(updated, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    st.session_state["timeout_settings_message"] = (
                        "Đã lưu ngưỡng thời gian vào fsm_config.json."
                    )
                else:
                    st.session_state["timeout_settings_message"] = (
                        "Đã áp dụng ngưỡng thời gian cho phiên hiện tại."
                    )
                st.session_state["timeout_overrides"] = validated
                st.rerun()

    return active_values


def _sidebar_confidence_settings(
    base_config: FSMConfig, raw_config: dict[str, Any]
) -> dict[str, float]:
    """Cho phép xem/chỉnh ngưỡng confidence theo từng bước (mặc định 0.80 từ MS-TCN)."""
    active_values = dict(
        st.session_state.get(
            "confidence_overrides", base_config.confidence_threshold_by_action
        )
    )
    saved_message = st.session_state.pop("confidence_settings_message", None)
    if saved_message:
        st.sidebar.success(saved_message)

    with st.sidebar.expander("🎯 Ngưỡng confidence theo bước (MS-TCN)", expanded=False):
        st.caption(
            "Đoạn có confidence dưới ngưỡng sẽ gắn Không đủ quan sát. "
            "Giá trị chốt từ MS-TCN của Mạnh là 0.80."
        )
        with st.form("confidence_settings_form"):
            for step_index, action in enumerate(base_config.steps, start=1):
                current = active_values.get(action)
                st.text_input(
                    f"{_step_display_title(action, step_index, raw_config)} [0..1]",
                    value="" if current is None else str(current),
                    key=f"confidence_input_{action}",
                    placeholder="Không lọc",
                )
            apply_clicked = st.form_submit_button("Áp dụng cho phiên này")
            save_clicked = st.form_submit_button("Lưu vào fsm_config.json")

        if apply_clicked or save_clicked:
            validated: dict[str, float] = {}
            errors: list[str] = []
            for action in base_config.steps:
                raw_val = st.session_state.get(f"confidence_input_{action}", "").strip()
                if not raw_val:
                    continue
                try:
                    number = float(raw_val)
                    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                        raise ValueError
                except ValueError:
                    errors.append(action)
                else:
                    validated[action] = round(number, 4)

            if errors:
                st.sidebar.error("Ngưỡng confidence phải nằm trong [0, 1]. Kiểm tra: " + ", ".join(errors))
            else:
                if save_clicked:
                    updated = dict(raw_config)
                    obs = dict(updated.get("observation", {}))
                    obs["confidence_threshold_by_action"] = validated
                    updated["observation"] = obs
                    FSM_CONFIG_PATH.write_text(
                        json.dumps(updated, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    st.session_state["confidence_settings_message"] = (
                        "Đã lưu ngưỡng confidence vào fsm_config.json."
                    )
                else:
                    st.session_state["confidence_settings_message"] = (
                        "Đã áp dụng ngưỡng confidence cho phiên hiện tại."
                    )
                st.session_state["confidence_overrides"] = validated
                st.rerun()

    return active_values


def _render_sidebar_model_status(app_config: dict[str, Any]) -> tuple[Path, Path]:
    """Hiển thị trạng thái sẵn sàng của trọng số YOLO11, MS-TCN và phần cứng GPU/CPU."""
    models_cfg = app_config.get("models", {})
    yolo_path = resolve_project_path(models_cfg.get("yolo_weights", "models/yolo11/best.pt"))
    mstcn_dir = resolve_project_path(models_cfg.get("mstcn_dir", "models/mstcn"))
    mstcn_pt = mstcn_dir / "mstcn_best.pt" if mstcn_dir.is_dir() else mstcn_dir

    with st.sidebar.expander("⚙️ Trạng thái mô hình End-to-End", expanded=True):
        device = select_torch_device()
        st.caption(f"Thiết bị suy luận: **{'CUDA GPU' if device == 'cuda' else 'CPU'}**")
        st.caption(
            f"YOLO11 (`{yolo_path.name}`): "
            + ("✅ Sẵn sàng" if yolo_path.is_file() else "❌ Chưa tìm thấy")
        )
        st.caption(
            f"MS-TCN (`{mstcn_pt.name}`): "
            + ("✅ Sẵn sàng" if mstcn_pt.is_file() else "❌ Chưa tìm thấy")
        )
    return yolo_path, mstcn_dir


# =============================================================================
# 2. TAB 1 — PHÂN TÍCH VIDEO TRỰC TIẾP (END-TO-END)
# =============================================================================
def _render_sop_checklist(items: list[SOPStepStatus]) -> None:
    """Hiển thị checklist 6 bước SOP với biểu tượng màu cập nhật theo thời gian."""
    st.markdown("**Checklist tiến độ 6 bước SOP**")
    for item in items:
        badge = SOP_STATUS_BADGES.get(item.status, "⚪")
        st.markdown(
            f"{badge} **{item.step_id} · {item.step_name}** — `{item.status}`  \n"
            f"<span style='color:#6b7280;font-size:0.86rem;'>{item.detail}</span>",
            unsafe_allow_html=True,
        )


def _render_live_video_tab(
    runtime_config: FSMConfig,
    raw_config: dict[str, Any],
    app_config: dict[str, Any],
    yolo_path: Path,
    mstcn_dir: Path,
) -> None:
    st.subheader("Phân tích Video trực tiếp (YOLO11 → MS-TCN → FSM)")
    st.caption(
        "Tải trực tiếp 1 video quy trình thay băng hoặc chọn video mẫu có sẵn để hệ thống "
        "tự động phát hiện dụng cụ, phân đoạn 8 hành động và kiểm tra lỗi trình tự."
    )

    models_cfg = app_config.get("models", {})
    extensions = [ext.lstrip(".") for ext in app_config.get("video_extensions", [".mp4", ".mov", ".avi", ".mkv", ".webm"])]
    sample_videos = list_sample_videos(app_config)

    source_col, option_col = st.columns([2, 1])
    with source_col:
        input_mode = st.radio(
            "Nguồn video đầu vào",
            ["Tải video từ máy", "Chọn video mẫu có sẵn"],
            horizontal=True,
            key="e2e_input_mode",
        )
        uploaded_video = None
        selected_sample: Path | None = None
        if input_mode == "Tải video từ máy":
            uploaded_video = st.file_uploader(
                "Chọn tệp video (.mp4, .mov, .avi, .mkv, .webm)",
                type=extensions,
                key="e2e_video_uploader",
            )
        else:
            if sample_videos:
                selected_sample = st.selectbox(
                    "Chọn video mẫu trong thư mục cấu hình",
                    sample_videos,
                    format_func=lambda p: p.name,
                    key="e2e_sample_selector",
                )
            else:
                configured_dir = resolve_project_path(
                    app_config.get("video_directory", "sample_videos")
                )
                st.info(
                    f"Chưa có video mẫu trong `{configured_dir}`. "
                    "Bạn có thể chép video vào thư mục đó hoặc chọn chế độ **Tải video từ máy**."
                )

    with option_col:
        render_overlay = st.checkbox(
            "Xuất kèm video vẽ khung YOLO11",
            value=False,
            help="Tùy chọn vẽ bounding box lên video để đối chiếu trực quan (tốn thêm thời gian ghi video).",
        )
        run_clicked = st.button(
            "🚀 Chạy nhận diện quy trình",
            type="primary",
            width="stretch",
            disabled=(
                (input_mode == "Tải video từ máy" and uploaded_video is None)
                or (input_mode == "Chọn video mẫu có sẵn" and selected_sample is None)
            ),
        )

    if run_clicked:
        progress_bar = st.progress(0.0, text="Khởi động pipeline End-to-End...")
        try:
            with st.status("Đang chạy pipeline End-to-End (3 bước)...", expanded=True) as status_box:
                step_placeholder = st.empty()

                def _on_status(stage: int, progress: float, message: str) -> None:
                    progress_bar.progress(progress, text=message)
                    stage_labels = [
                        ("1/3 Phát hiện tay & dụng cụ (YOLO11)", stage > 1, stage == 1),
                        ("2/3 Phân đoạn hành động (MS-TCN)", stage > 2, stage == 2),
                        ("3/3 Giám sát trình tự (FSM)", progress >= 1.0, stage == 3 and progress < 1.0),
                    ]
                    lines = []
                    for text, is_done, is_active in stage_labels:
                        icon = "✅" if is_done else ("⏳" if is_active else "⚪")
                        lines.append(f"{icon} **{text}**")
                    lines.append(f"\n_{message}_")
                    step_placeholder.markdown("\n\n".join(lines))

                common_kwargs = {
                    "yolo_weights_path": yolo_path,
                    "mstcn_weights_path": mstcn_dir,
                    "fsm_config": runtime_config,
                    "conf_thres": float(models_cfg.get("yolo_confidence", DEFAULT_CONFIDENCE)),
                    "nms_iou": float(models_cfg.get("yolo_nms_iou", DEFAULT_NMS_IOU)),
                    "sample_hz": float(models_cfg.get("sample_hz", DEFAULT_SAMPLE_HZ)),
                    "render_overlay": render_overlay,
                    "status_callback": _on_status,
                }

                if input_mode == "Tải video từ máy":
                    assert uploaded_video is not None
                    video_bytes = uploaded_video.getvalue()
                    result = run_end_to_end_from_bytes(
                        video_bytes, uploaded_video.name, **common_kwargs
                    )
                    source_video_bytes = video_bytes
                else:
                    assert selected_sample is not None
                    result = run_end_to_end_pipeline(selected_sample, **common_kwargs)
                    source_video_bytes = selected_sample.read_bytes()

                status_box.update(
                    label=f"Hoàn tất phân tích video '{result.video_name}' trong {result.timings.total_s:.2f}s!",
                    state="complete",
                    expanded=False,
                )

            st.session_state["e2e_result"] = result
            st.session_state["e2e_source_video_bytes"] = source_video_bytes
        except (FileNotFoundError, ImportError, ValueError, RuntimeError) as exc:
            progress_bar.empty()
            st.error(f"Không thể chạy pipeline End-to-End: {exc}")
            return
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Đã xảy ra lỗi không mong đợi khi phân tích video: {exc}")
            return

    result: PipelineResult | None = st.session_state.get("e2e_result")
    source_video_bytes: bytes | None = st.session_state.get("e2e_source_video_bytes")
    if result is None:
        st.info("Tải lên một tệp video hoặc chọn video mẫu rồi bấm **Chạy nhận diện quy trình**.")
        return

    # Cập nhật lại FSM ngay lập tức nếu người dùng vừa đổi ngưỡng timeout/confidence ở sidebar
    # mà không cần chạy lại YOLO11 hay MS-TCN.
    from pipeline.runner import predictions_df_to_segments

    live_alerts, live_traces = run_fsm_with_trace(
        predictions_df_to_segments(result.predictions_df), runtime_config
    )

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("YOLO11 (chặng 1)", f"{result.timings.yolo_s:.2f}s")
    m2.metric("MS-TCN (chặng 2)", f"{result.timings.mstcn_s:.2f}s")
    m3.metric("FSM (chặng 3)", f"{result.timings.fsm_s * 1000:.1f}ms")
    m4.metric("Tổng thời gian", f"{result.timings.total_s:.2f}s")
    m5.metric("Số cảnh báo FSM", len(live_alerts))
    st.caption(
        f"Video: `{result.video_name}` · Thời lượng: `{result.duration_s:.1f}s` · "
        f"Lấy mẫu: `{result.sample_hz:.1f} Hz` ({len(result.feature_bundle.timestamps)} mốc) · "
        f"Tổng vật thể YOLO11: `{result.total_detections}` · Thiết bị: `{result.device.upper()}`"
    )

    st.markdown("**Phát video và xác nhận các bước theo thời gian**")
    playback_bytes = source_video_bytes
    playback_name = result.video_name
    if result.overlay_video_bytes:
        view_choice = st.radio(
            "Chế độ xem video", ["Video gốc", "Video vẽ khung YOLO11"],
            horizontal=True, key="e2e_video_view_mode",
        )
        if view_choice == "Video vẽ khung YOLO11":
            playback_bytes = result.overlay_video_bytes
            playback_name = "overlay" + result.overlay_video_ext
    if playback_bytes:
        snapshots = build_playback_snapshots(
            result.video_id, predictions_df_to_segments(result.predictions_df),
            result.duration_s, runtime_config, raw_config,
        )
        components.html(
            build_playback_html(playback_bytes, playback_name, snapshots),
            height=680, scrolling=True,
        )
    st.caption(
        "Bấm phát để checklist tự cập nhật; tạm dừng hoặc tua video để kiểm tra từng bước. "
        "Video được phân tích trước khi phát lại kết quả."
    )

    max_time = max(0.0, float(result.duration_s))
    selected_time = (
        st.slider(
            "Mốc xem chi tiết trên timeline (độc lập với trình phát, giây)",
            min_value=0.0,
            max_value=max_time,
            value=max_time,
            step=0.2,
            key=f"e2e_slider_{result.video_id}",
        )
        if max_time > 0
        else 0.0
    )

    with st.expander("Kiểm tra chi tiết tại mốc thời gian đã chọn", expanded=False):
        checklist = build_sop_checklist(
            result.video_id, selected_time, live_alerts, live_traces, runtime_config, raw_config,
        )
        _render_sop_checklist(checklist)
        pred_fields = {
            "video_id": "video_id",
            "start_time": "start_s",
            "end_time": "end_s",
            "action": "action",
            "confidence": "confidence",
            "quality": "quality",
        }
        st.plotly_chart(
            build_action_timeline(
                frame=result.predictions_df,
                video_id=result.video_id,
                selected_time=selected_time,
                alert_rows=live_alerts,
                fields=pred_fields,
                ground_truth=None,
            ),
            width="stretch",
        )

    alert_col, seg_col = st.columns(2)
    alerts_df = pd.DataFrame(
        live_alerts,
        columns=["Loại cảnh báo", "Thời điểm (giây)", "Trạng thái quan sát", "video_id"],
    )
    if not alerts_df.empty:
        alerts_df["Thời điểm (giây)"] = alerts_df["Thời điểm (giây)"].map(lambda v: round(v, 2))

    with alert_col:
        st.markdown("**Bảng cảnh báo chi tiết (FSM)**")
        if alerts_df.empty:
            st.success("Không phát hiện cảnh báo lỗi quy trình cho video này.")
        else:
            st.dataframe(alerts_df, width="stretch", hide_index=True)

        st.download_button(
            "⬇️ Tải fsm_alerts.csv",
            data=alerts_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{result.video_id}_fsm_alerts.csv",
            mime="text/csv",
        )

    with seg_col:
        st.markdown("**Bảng phân đoạn hành động dự đoán (MS-TCN)**")
        st.dataframe(result.predictions_df, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Tải predictions.csv",
            data=result.predictions_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{result.video_id}_predictions.csv",
            mime="text/csv",
        )


# =============================================================================
# 3. TAB 2 — ĐÁNH GIÁ & ĐỐI CHIẾU CSV (+ TỔNG HỢP CHỈ SỐ MỐC 4)
# =============================================================================
def _render_csv_evaluation_tab(
    runtime_config: FSMConfig,
    base_config: FSMConfig,
    raw_config: dict[str, Any],
    app_config: dict[str, Any],
) -> None:
    st.subheader("Đánh giá & Đối chiếu CSV (Mốc 4)")
    st.caption(
        "Chạy FSM từ nhãn thủ công hoặc predictions.csv rồi đối chiếu song song với errors.csv "
        "(errors.csv chỉ dùng làm đáp án chuẩn để đánh giá, tuyệt đối không đưa vào FSM)."
    )

    datasets = app_config.get("datasets", {})
    if not isinstance(datasets, dict) or not datasets:
        st.error("app_config.json cần khai báo mục datasets.")
        return

    ctl1, ctl2, ctl3 = st.columns(3)
    with ctl1:
        dataset_name = st.selectbox(
            "Bộ đáp án chuẩn & metadata", list(datasets), key="csv_dataset_name"
        )
        dataset_config = datasets[dataset_name]

    with ctl2:
        action_sources = ["Nhãn thủ công", "predictions.csv"]
        if app_config.get("predictions_54_csv"):
            action_sources.append("predictions_54.csv (54 clip)")
        action_source = st.selectbox(
            "Nguồn action đưa vào FSM", action_sources, key="csv_action_source"
        )

    with ctl3:
        csv_input_mode = st.selectbox(
            "Cách nạp CSV",
            ["Theo đường dẫn cấu hình", "Tải tệp .csv lên", "Dán link CSV"],
            key="csv_input_mode",
        )

    is_prediction_source = action_source != "Nhãn thủ công"
    field_overrides = app_config.get("prediction_input_fields", {}) if is_prediction_source else None
    if field_overrides is not None and not isinstance(field_overrides, dict):
        st.error("prediction_input_fields trong app_config.json phải là JSON object.")
        return

    if action_source == "Nhãn thủ công":
        configured_csv = resolve_project_path(dataset_config.get("actions_csv", ""))
    elif action_source == "predictions.csv":
        configured_csv = resolve_project_path(
            app_config.get("predictions_csv", "outputs/predictions.csv")
        )
    else:
        configured_csv = resolve_project_path(
            app_config.get("predictions_54_csv", "mstcn/outputs/predictions_54.csv")
        )

    uploaded_csv = None
    csv_url = ""
    load_url_clicked = False
    if csv_input_mode == "Tải tệp .csv lên":
        uploaded_csv = st.file_uploader(
            "Chọn tệp CSV", type=["csv"], key=f"csv_upload_{action_source}_{dataset_name}"
        )
    elif csv_input_mode == "Dán link CSV":
        with st.form(f"csv_url_form_{action_source}_{dataset_name}"):
            csv_url = st.text_input("Link tải CSV trực tiếp (HTTP/HTTPS)", placeholder="https://.../actions.csv")
            load_url_clicked = st.form_submit_button("Tải CSV từ link")

    if csv_input_mode == "Theo đường dẫn cấu hình":
        if not configured_csv.is_file():
            st.warning(f"Chưa tìm thấy tệp cấu hình: `{configured_csv}`. Hãy tải tệp CSV lên hoặc dán link.")
            return
        csv_bytes = configured_csv.read_bytes()
        csv_description = str(configured_csv)
    elif csv_input_mode == "Tải tệp .csv lên":
        if uploaded_csv is None:
            st.info("Chọn một tệp `.csv` ở trên để tiếp tục.")
            return
        csv_bytes = uploaded_csv.getvalue()
        csv_description = uploaded_csv.name
    else:
        url_payload_key = f"remote_csv_{action_source}_{dataset_name}"
        if load_url_clicked:
            try:
                downloaded = download_csv_url(csv_url)
            except ValueError as exc:
                st.error(str(exc))
                return
            st.session_state[url_payload_key] = {"url": csv_url.strip(), "content": downloaded}
        payload = st.session_state.get(url_payload_key)
        if not csv_url.strip() or not payload or payload.get("url") != csv_url.strip():
            st.info("Dán link CSV tải trực tiếp rồi bấm **Tải CSV từ link**.")
            return
        csv_bytes = payload["content"]
        csv_description = csv_url.strip()

    st.caption(f"Đang đọc dữ liệu từ: `{csv_description}`")
    try:
        fields = mapping_from_config(raw_config, field_overrides)
        frame, segments = load_segments_from_csv_bytes(csv_bytes, raw_config, field_overrides)
        alerts, trace = run_fsm_with_trace(segments, runtime_config)
        metadata_frame, _ = read_sidecar_csv(dataset_config.get("metadata_csv"))
        errors_frame, errors_path = read_sidecar_csv(dataset_config.get("errors_csv"))
    except (ValueError, KeyError, TypeError) as exc:
        st.error(f"Không thể đọc dữ liệu của bộ {dataset_name}: {exc}")
        return

    video_column = fields["video_id"]
    assert video_column is not None
    metadata_by_video = metadata_lookup(metadata_frame)
    all_csv_videos = sorted(frame[video_column].dropna().astype(str).str.strip().unique())
    if is_prediction_source and metadata_by_video:
        matched_ids = [vid for vid in all_csv_videos if vid in metadata_by_video]
        video_ids = matched_ids if matched_ids else all_csv_videos
    else:
        video_ids = all_csv_videos

    if not video_ids:
        st.warning("Không tìm thấy video_id hợp lệ trong CSV.")
        return

    # ------------------------------------------------------------------
    # MỐC 4: TỔNG HỢP CHỈ SỐ ĐÁNH GIÁ TOÀN TẬP
    # ------------------------------------------------------------------
    st.markdown("### 📊 Tổng hợp chỉ số đánh giá toàn tập")
    tol_col, _ = st.columns([1, 3])
    with tol_col:
        tolerance_s = st.number_input(
            "Sai số biên đối chiếu (giây)",
            min_value=0.0,
            max_value=10.0,
            value=0.0,
            step=0.5,
            help="0.0s yêu cầu mốc cảnh báo nằm chặt trong [event_start, event_end].",
        )

    evaluation = evaluate_dataset(
        video_ids=video_ids,
        alerts=alerts,
        errors_frame=errors_frame,
        metadata_by_video=metadata_by_video,
        config=runtime_config,
        raw_config=raw_config,
        tolerance_s=float(tolerance_s),
    )

    if evaluation is None:
        st.info(
            "Chưa đủ `errors.csv` / `metadata.csv` khớp với các `video_id` trong CSV để tính chỉ số toàn tập."
        )
    else:
        micro_row = evaluation.category_metrics_df[
            evaluation.category_metrics_df["Loại cảnh báo"] == "Tổng hợp (Micro)"
        ].iloc[0]
        far_text = (
            f"{evaluation.false_alarm_rate * 100:.1f}% "
            f"({evaluation.normal_videos_with_false_alarm}/{evaluation.normal_video_count})"
            if evaluation.false_alarm_rate is not None
            else "—"
        )
        latency_text = (
            f"{evaluation.mean_latency_s:+.2f}s (|Δ|={evaluation.mean_abs_latency_s:.2f}s)"
            if evaluation.mean_latency_s is not None
            else "—"
        )
        f1_text = f"{micro_row['F1']:.3f}" if pd.notna(micro_row["F1"]) else "—"

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Video có đáp án chuẩn", evaluation.evaluated_videos)
        k2.metric("F1 tổng hợp (Micro)", f1_text)
        k3.metric("Tỷ lệ báo động giả (FAR)", far_text)
        k4.metric("Độ trễ cảnh báo TB", latency_text)

        st.caption(
            f"Cảnh báo 'Không đủ quan sát' (đo chất lượng dữ liệu, không tính vào FP lỗi quy trình): "
            f"**{evaluation.insufficient_obs_alerts_count}**"
            + (
                f" · Lỗi chuẩn chưa có luật FSM (vd E05): **{evaluation.unsupported_gt_count}**"
                if evaluation.unsupported_gt_count > 0
                else ""
            )
        )

        m_left, m_right = st.columns(2)
        with m_left:
            st.markdown("**Precision / Recall / F1 theo loại cảnh báo FSM**")
            st.dataframe(
                evaluation.category_metrics_df, width="stretch", hide_index=True
            )
        with m_right:
            st.markdown("**Độ phủ & Độ trễ chi tiết theo mã lỗi chuẩn**")
            st.dataframe(
                evaluation.error_code_metrics_df, width="stretch", hide_index=True
            )

        with st.expander("Xem bảng chi tiết từng video trong tập", expanded=False):
            st.dataframe(
                evaluation.per_video_summary_df, width="stretch", hide_index=True
            )

    # ------------------------------------------------------------------
    # CHI TIẾT TỪNG VIDEO (GIỮ NGUYÊN CHẾ ĐỘ CŨ)
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### 🔎 Phân tích chi tiết từng video")

    metadata_video_names = {
        vid: original_video_name(row) for vid, row in metadata_by_video.items()
    }
    metadata_name_counts = Counter(name for name in metadata_video_names.values() if name)

    def _video_option(vid: str) -> str:
        name = metadata_video_names.get(vid)
        return f"{vid} · {name}" if name else vid

    selected_video_id = st.selectbox(
        "Chọn Video ID để soi chi tiết",
        video_ids,
        format_func=_video_option,
        key="csv_selected_video_id",
    )

    video_frame = frame[frame[video_column].astype(str).str.strip() == selected_video_id]
    metadata_row = metadata_by_video.get(selected_video_id)
    orig_name = metadata_video_names.get(selected_video_id)

    if errors_frame is not None and "video_id" in errors_frame.columns:
        matching_errors = errors_frame[
            errors_frame["video_id"].astype(str).str.strip() == selected_video_id
        ].copy()
        if not matching_errors.empty or metadata_row is not None:
            ground_truth: pd.DataFrame | None = matching_errors
        else:
            ground_truth = None
    else:
        ground_truth = None

    maximum_time = max(
        0.0, float(pd.to_numeric(video_frame[fields["end_time"]], errors="coerce").max())
    )
    selected_time = (
        st.slider(
            "Thời điểm trên timeline (giây)",
            min_value=0.0,
            max_value=maximum_time,
            value=0.0,
            step=0.1,
            key=f"csv_slider_{selected_video_id}",
        )
        if maximum_time > 0
        else 0.0
    )

    trace_status, next_step, obs_detail = state_at_time(
        selected_video_id, selected_time, trace, runtime_config, raw_config
    )
    video_alerts = [row for row in alerts if row[3] == selected_video_id]
    gt_count = len(ground_truth) if ground_truth is not None else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trạng thái FSM", trace_status)
    c2.metric("Bước hiện tại / kế tiếp", next_step)
    c3.metric("Số cảnh báo video này", len(video_alerts))
    c4.metric("Số lỗi trong đáp án chuẩn", gt_count if ground_truth is not None else "—")
    st.caption(f"Quan sát tại thời điểm chọn: {obs_detail}")

    with st.expander("Thông tin video trong metadata.csv", expanded=False):
        if metadata_row is None:
            st.info("Không có metadata cho video đang chọn.")
        else:
            st.dataframe(pd.DataFrame([metadata_row]), width="stretch", hide_index=True)

    unique_video_name = (
        orig_name if orig_name and metadata_name_counts[orig_name] == 1 else None
    )
    video_path = find_video_file(selected_video_id, app_config, unique_video_name)

    left, right = st.columns([1, 1.5])
    with left:
        st.markdown("**Video đối chiếu**")
        video_title = orig_name or selected_video_id
        uploaded_view_video = st.file_uploader(
            f"Tải video để xem ({video_title})",
            type=[ext.lstrip(".") for ext in app_config.get("video_extensions", [])],
            key=f"csv_video_upload_{selected_video_id}",
        )
        if uploaded_view_video is not None:
            st.video(uploaded_view_video.getvalue())
        elif video_path is not None:
            st.video(str(video_path))
        else:
            st.info(
                f"Chưa có tệp video `{video_title}` trong thư mục mẫu. "
                "Bạn có thể tải video lên ngay tại đây để xem song song."
            )

    with right:
        st.plotly_chart(
            build_action_timeline(
                frame, selected_video_id, selected_time, alerts, fields, ground_truth
            ),
            width="stretch",
        )

    st.markdown("**Đối chiếu cảnh báo FSM với đáp án chuẩn (`errors.csv`)**")
    fsm_col, ans_col = st.columns(2)
    with fsm_col:
        st.caption("Cảnh báo FSM")
        alert_frame = pd.DataFrame(
            video_alerts,
            columns=["Loại cảnh báo", "Thời điểm (giây)", "Trạng thái quan sát", "video_id"],
        )
        if alert_frame.empty:
            st.success("FSM không phát cảnh báo cho video này.")
        else:
            alert_frame["Thời điểm (giây)"] = alert_frame["Thời điểm (giây)"].map(
                lambda value: round(value, 2)
            )
            st.dataframe(alert_frame, width="stretch", hide_index=True)

    with ans_col:
        st.caption("Đáp án chuẩn trong errors.csv")
        if errors_frame is None:
            st.warning(
                f"Không tìm thấy errors.csv tại `{errors_path}`."
                if errors_path
                else "Bộ dữ liệu chưa khai báo errors.csv."
            )
        elif ground_truth is None:
            st.warning("video_id này không có trong errors.csv hoặc metadata.csv của bộ đang chọn.")
        elif ground_truth.empty:
            st.success("errors.csv không ghi nhận lỗi cho video này (video chuẩn NORMAL).")
        else:
            gt_display = ground_truth_comparison(
                ground_truth, video_alerts, base_config, raw_config, tolerance_s=float(tolerance_s)
            ).rename(
                columns={
                    "error_type": "Mã lỗi",
                    "event_start": "Bắt đầu (giây)",
                    "event_end": "Kết thúc (giây)",
                    "earliest_detectable_time": "Có thể phát hiện từ (giây)",
                    "related_objects": "Đối tượng liên quan",
                    "visibility": "Quan sát",
                }
            )
            st.dataframe(gt_display, width="stretch", hide_index=True)

    st.markdown("**Nhật ký cảnh báo toàn bộ CSV đang nạp**")
    log_frame = pd.DataFrame(
        alerts,
        columns=["Loại cảnh báo", "Thời điểm (giây)", "Trạng thái quan sát", "video_id"],
    )
    f_vid_col, f_type_col = st.columns(2)
    with f_vid_col:
        selected_log_video = st.selectbox("Lọc video", ["Tất cả", *video_ids], key="log_video_filter")
    with f_type_col:
        alert_type_options = list(dict.fromkeys(base_config.alert_types.values()))
        selected_alert_type = st.selectbox(
            "Lọc loại cảnh báo", ["Tất cả", *alert_type_options], key="log_type_filter"
        )

    filtered_log = log_frame
    if selected_log_video != "Tất cả":
        filtered_log = filtered_log[filtered_log["video_id"] == selected_log_video]
    if selected_alert_type != "Tất cả":
        filtered_log = filtered_log[filtered_log["Loại cảnh báo"] == selected_alert_type]

    if filtered_log.empty:
        st.info("Không có cảnh báo khớp bộ lọc.")
    else:
        filtered_log = filtered_log.copy()
        filtered_log["Thời điểm (giây)"] = filtered_log["Thời điểm (giây)"].map(
            lambda value: round(value, 2)
        )
        st.dataframe(filtered_log, width="stretch", hide_index=True)

    st.download_button(
        "⬇️ Tải nhật ký cảnh báo đang lọc (fsm_alerts.csv)",
        data=filtered_log.to_csv(index=False).encode("utf-8-sig"),
        file_name="fsm_alerts.csv",
        mime="text/csv",
    )


# =============================================================================
# 4. ĐIỂM VÀO CHÍNH CỦA ỨNG DỤNG
# =============================================================================
def main() -> None:
    st.title("🩺 Giám sát quy trình thay băng y tế (End-to-End)")
    st.caption("Pipeline tích hợp: YOLO11 (Huy) → MS-TCN (Mạnh) → FSM (Đạt)")

    try:
        raw_config = read_json(FSM_CONFIG_PATH)
        base_config = load_config(FSM_CONFIG_PATH)
        app_config = read_json(APP_CONFIG_PATH)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"Không đọc được cấu hình dự án: {exc}")
        st.stop()

    st.sidebar.header("Cấu hình hệ thống")
    yolo_path, mstcn_dir = _render_sidebar_model_status(app_config)
    active_timeouts = _sidebar_timeout_settings(base_config, raw_config)
    active_confidences = _sidebar_confidence_settings(base_config, raw_config)
    runtime_config = replace(
        base_config,
        timeout_seconds_by_action=active_timeouts,
        confidence_threshold_by_action=active_confidences,
    )

    tab_live, tab_csv = st.tabs(
        [
            "🎥 Phân tích Video trực tiếp (End-to-End)",
            "📊 Đánh giá & Đối chiếu CSV",
        ]
    )
    with tab_live:
        _render_live_video_tab(runtime_config, raw_config, app_config, yolo_path, mstcn_dir)
    with tab_csv:
        _render_csv_evaluation_tab(runtime_config, base_config, raw_config, app_config)


if __name__ == "__main__":
    main()
