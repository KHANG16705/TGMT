"""Streamlit interface for exploring project action segments and FSM alerts."""

from __future__ import annotations

import io
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fsm import FSMConfig, FSMTrace, run_fsm_with_trace, load_config


PROJECT_DIR = Path(__file__).resolve().parent
FSM_CONFIG_PATH = PROJECT_DIR / "fsm_config.json"
APP_CONFIG_PATH = PROJECT_DIR / "app_config.json"

st.set_page_config(page_title="FSM quy trình", page_icon="🔎", layout="wide")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Tệp cấu hình phải chứa một JSON object: {path.name}")
    return value


def _resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def _mapping_from_config(raw_config: dict[str, Any]) -> dict[str, str | None]:
    fields = raw_config.get("input_fields")
    if not isinstance(fields, dict):
        raise ValueError("fsm_config.json cần có input_fields dạng object.")

    required = ("video_id", "start_time", "end_time", "action", "quality")
    missing = [key for key in required if not isinstance(fields.get(key), str) or not fields[key]]
    if missing:
        raise ValueError("Thiếu ánh xạ cột trong input_fields: " + ", ".join(missing))

    confidence = fields.get("confidence")
    if confidence is not None and (not isinstance(confidence, str) or not confidence):
        raise ValueError("input_fields.confidence phải là tên cột hoặc null.")

    return {key: fields.get(key) for key in (*required, "confidence")}


def _parse_number(value: Any, column: str, row_number: int, optional: bool = False) -> float | None:
    if pd.isna(value) or str(value).strip() == "":
        if optional:
            return None
        raise ValueError(f"Dòng {row_number}: thiếu giá trị ở cột {column!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Dòng {row_number}: cột {column!r} phải là số, nhận được {value!r}."
        ) from exc
    if not math.isfinite(number):
        raise ValueError(f"Dòng {row_number}: cột {column!r} phải là số hữu hạn.")
    return number


def _load_segments(
    csv_bytes: bytes, raw_config: dict[str, Any]
) -> tuple[pd.DataFrame, list[tuple[str, float, float, str, float | None, str | float | None]]]:
    try:
        frame = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig")
    except Exception as exc:
        raise ValueError(f"Không đọc được CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("CSV không có dòng dữ liệu.")

    fields = _mapping_from_config(raw_config)
    mapped_columns = [name for name in fields.values() if name is not None]
    missing_columns = sorted(set(mapped_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError("CSV thiếu cột theo fsm_config.json: " + ", ".join(missing_columns))

    segments = []
    for index, row in frame.iterrows():
        row_number = int(index) + 2
        video_id = "" if pd.isna(row[fields["video_id"]]) else str(row[fields["video_id"]]).strip()
        action = "" if pd.isna(row[fields["action"]]) else str(row[fields["action"]]).strip()
        start_s = _parse_number(row[fields["start_time"]], fields["start_time"], row_number)
        end_s = _parse_number(row[fields["end_time"]], fields["end_time"], row_number)

        quality_value = row[fields["quality"]]
        if pd.isna(quality_value) or str(quality_value).strip() == "":
            quality: str | float | None = None
        else:
            quality_text = str(quality_value).strip()
            try:
                quality = float(quality_text)
            except ValueError:
                quality = quality_text

        confidence_column = fields["confidence"]
        confidence = (
            _parse_number(row[confidence_column], confidence_column, row_number, optional=True)
            if confidence_column
            else None
        )
        segments.append((video_id, start_s, end_s, action, confidence, quality))

    return frame, segments


def _apply_timeout_settings(
    base_config: FSMConfig, raw_config: dict[str, Any]
) -> dict[str, float]:
    active_values = dict(
        st.session_state.get(
            "timeout_overrides", base_config.timeout_seconds_by_action
        )
    )
    saved_message = st.session_state.pop("timeout_settings_message", None)
    if saved_message:
        st.sidebar.success(saved_message)

    with st.sidebar.expander("Ngưỡng thời gian theo bước", expanded=False):
        st.caption("Để trống nếu chưa có ngưỡng được nhóm xác nhận.")
        with st.form("timeout_settings"):
            for step_index, action in enumerate(base_config.steps, start=1):
                step_id = next(
                    (
                        item.get("id")
                        for item in raw_config.get("workflow", {}).get("steps", [])
                        if item.get("action") == action
                    ),
                    f"Bước {step_index}",
                )
                current = active_values.get(action)
                st.text_input(
                    f"{step_id} · {action} (giây)",
                    value="" if current is None else str(current),
                    key=f"timeout_input_{action}",
                    placeholder="Chưa thiết lập",
                )
            apply_clicked = st.form_submit_button("Áp dụng cho lần chạy này")
            save_clicked = st.form_submit_button("Lưu ngưỡng vào fsm_config.json")

        if apply_clicked or save_clicked:
            # Re-parse every field on submit so invalid values block the update.
            form_values = {
                action: st.session_state.get(f"timeout_input_{action}", "").strip()
                for action in base_config.steps
            }
            validated: dict[str, float] = {}
            errors = []
            for action, value in form_values.items():
                if not value:
                    continue
                try:
                    number = float(value)
                    if not math.isfinite(number) or number <= 0:
                        raise ValueError
                except ValueError:
                    errors.append(action)
                else:
                    validated[action] = number

            if errors:
                st.sidebar.error("Không áp dụng được. Kiểm tra ngưỡng của: " + ", ".join(errors))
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
                    st.session_state["timeout_overrides"] = validated
                    st.session_state["timeout_settings_message"] = (
                        "Đã lưu ngưỡng thời gian vào fsm_config.json."
                    )
                    st.rerun()
                else:
                    st.session_state["timeout_overrides"] = validated
                    st.session_state["timeout_settings_message"] = (
                        "Đã áp dụng ngưỡng cho lần chạy hiện tại."
                    )
                    st.rerun()

    return active_values


def _step_label(action: str | None, raw_config: dict[str, Any]) -> str:
    if action is None:
        return "Quy trình đã hoàn thành"
    for step in raw_config.get("workflow", {}).get("steps", []):
        if step.get("action") == action:
            step_id = step.get("id")
            return f"{step_id} · {action}" if step_id else action
    return action


def _state_at_time(
    video_id: str,
    time_s: float,
    trace: list[FSMTrace],
    config: FSMConfig,
    raw_config: dict[str, Any],
) -> tuple[str, str, str]:
    video_trace = [row for row in trace if row.video_id == video_id and row.start_s <= time_s]
    if not video_trace:
        return "Chưa bắt đầu", _step_label(config.steps[0], raw_config), "Chưa có đoạn quan sát tại thời điểm này."

    current = video_trace[-1]
    if current.sequence_uncertain:
        return (
            "Không đủ quan sát",
            _step_label(current.expected_action_before, raw_config),
            current.observation_status,
        )
    if current.expected_action_after is None:
        return "Hoàn thành", _step_label(None, raw_config), current.observation_status
    return (
        "Đang theo dõi",
        _step_label(current.expected_action_after, raw_config),
        current.observation_status,
    )


def _find_video(
    video_id: str, app_config: dict[str, Any]
) -> Path | None:
    mapped_path = app_config.get("video_files_by_id", {}).get(video_id)
    if mapped_path:
        candidate = _resolve_path(mapped_path)
        if candidate.is_file():
            return candidate

    directory_value = app_config.get("video_directory", "")
    if not directory_value:
        return None
    directory = _resolve_path(directory_value)
    for extension in app_config.get("video_extensions", []):
        candidate = directory / f"{video_id}{extension}"
        if candidate.is_file():
            return candidate
    return None


def _timeline(
    frame: pd.DataFrame,
    video_id: str,
    selected_time: float,
    alert_rows: list[tuple[str, float, str, str]],
    fields: dict[str, str | None],
) -> go.Figure:
    video_frame = frame[frame[fields["video_id"]].astype(str).str.strip() == video_id]
    figure = go.Figure()
    for _, row in video_frame.iterrows():
        action = str(row[fields["action"]])
        start_s = float(row[fields["start_time"]])
        end_s = float(row[fields["end_time"]])
        details = [f"Hành động: {action}", f"Bắt đầu: {start_s:.1f}s", f"Kết thúc: {end_s:.1f}s"]
        if fields["quality"] in video_frame.columns:
            details.append(f"Chất lượng: {row[fields['quality']]}")
        if "step_id" in video_frame.columns:
            details.append(f"Mã bước trong CSV: {row['step_id']}")
        figure.add_trace(
            go.Bar(
                x=[max(0.0, end_s - start_s)],
                y=[action],
                base=[start_s],
                orientation="h",
                name=action,
                showlegend=False,
                hovertext=["<br>".join(details)],
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )

    video_alerts = [row for row in alert_rows if row[3] == video_id]
    if video_alerts:
        figure.add_trace(
            go.Scatter(
                x=[row[1] for row in video_alerts],
                y=["Cảnh báo"] * len(video_alerts),
                mode="markers",
                marker={"symbol": "x", "size": 11},
                name="Cảnh báo",
                text=[row[0] for row in video_alerts],
                customdata=[[row[2]] for row in video_alerts],
                hovertemplate="%{text}<br>%{x:.1f}s<br>%{customdata[0]}<extra></extra>",
            )
        )

    figure.add_vline(x=selected_time, line_dash="dash", line_color="#d9485f")
    figure.update_layout(
        title=f"Timeline hành động · {video_id}",
        xaxis_title="Thời gian (giây)",
        yaxis_title="Action",
        barmode="overlay",
        height=430,
        margin={"l": 20, "r": 20, "t": 55, "b": 35},
    )
    figure.update_xaxes(rangemode="tozero")
    return figure


st.title("Giám sát quy trình bằng FSM")
st.caption("Chọn dữ liệu hành động để xem timeline, trạng thái và nhật ký cảnh báo.")

try:
    raw_config = _read_json(FSM_CONFIG_PATH)
    base_config = load_config(FSM_CONFIG_PATH)
    app_config = _read_json(APP_CONFIG_PATH)
except (OSError, ValueError, json.JSONDecodeError) as exc:
    st.error(f"Không đọc được cấu hình dự án: {exc}")
    st.stop()

active_timeouts = _apply_timeout_settings(base_config, raw_config)
runtime_config = replace(base_config, timeout_seconds_by_action=active_timeouts)

sources = app_config.get("data_sources", {})
if not isinstance(sources, dict) or not sources:
    st.error("app_config.json cần khai báo data_sources.")
    st.stop()

with st.sidebar:
    st.header("Dữ liệu")
    source_name = st.selectbox("Nguồn dự đoán", list(sources))
    source_config = sources[source_name]
    configured_csv = _resolve_path(source_config.get("path", ""))
    st.caption(f"Đường dẫn cấu hình: `{configured_csv}`")
    uploaded_csv = st.file_uploader(
        "Tải CSV khác nếu cần", type=["csv"], key=f"csv_upload_{source_name}"
    )

if uploaded_csv is not None:
    csv_bytes = uploaded_csv.getvalue()
    csv_description = uploaded_csv.name
elif configured_csv.is_file():
    csv_bytes = configured_csv.read_bytes()
    csv_description = str(configured_csv)
else:
    st.sidebar.warning(f"Chưa tìm thấy tệp: {configured_csv}")
    st.info(
        "Tải CSV lên ở thanh bên để tiếp tục hoặc sửa đường dẫn trong app_config.json."
    )
    st.stop()

st.caption(f"Đang đọc: {csv_description}")
try:
    frame, segments = _load_segments(csv_bytes, raw_config)
    alerts, trace = run_fsm_with_trace(segments, runtime_config)
except (ValueError, KeyError, TypeError) as exc:
    st.error(f"Không thể xử lý CSV: {exc}")
    st.stop()

video_column = raw_config["input_fields"]["video_id"]
video_ids = sorted(frame[video_column].dropna().astype(str).str.strip().unique())
if not video_ids:
    st.warning("CSV không có video_id hợp lệ.")
    st.stop()

with st.sidebar:
    selected_video_id = st.selectbox("Video ID", video_ids)

video_frame = frame[frame[video_column].astype(str).str.strip() == selected_video_id]
fields = _mapping_from_config(raw_config)
maximum_time = float(pd.to_numeric(video_frame[fields["end_time"]], errors="coerce").max())
maximum_time = max(0.0, maximum_time)
if maximum_time > 0:
    selected_time = st.slider(
        "Thời điểm trên timeline (giây)",
        min_value=0.0,
        max_value=maximum_time,
        value=0.0,
        step=0.1,
    )
else:
    selected_time = 0.0
    st.info("Không có khoảng thời gian hợp lệ trong CSV để điều khiển timeline.")

trace_status, next_step, observation_detail = _state_at_time(
    selected_video_id, selected_time, trace, runtime_config, raw_config
)
video_alerts = [row for row in alerts if row[3] == selected_video_id]

status_col, step_col, alert_col = st.columns(3)
status_col.metric("Trạng thái FSM", trace_status)
step_col.metric("Bước hiện tại / kế tiếp", next_step)
alert_col.metric("Số cảnh báo video này", len(video_alerts))
st.caption(f"Quan sát tại thời điểm chọn: {observation_detail}")

video_path = _find_video(selected_video_id, app_config)
left, right = st.columns([1, 1.5])
with left:
    st.subheader("Video")
    uploaded_video = st.file_uploader(
        "Tải video để xem (nếu chưa có trong thư mục cấu hình)",
        type=[extension.lstrip(".") for extension in app_config.get("video_extensions", [])],
        key=f"video_upload_{selected_video_id}",
    )
    if uploaded_video is not None:
        st.video(uploaded_video.getvalue())
    elif video_path is not None:
        st.video(str(video_path))
    else:
        configured_video_dir = app_config.get("video_directory", "")
        st.info(
            f"Chưa tìm thấy video có tên `{selected_video_id}` trong "
            f"`{_resolve_path(configured_video_dir) if configured_video_dir else 'thư mục chưa cấu hình'}`. "
            "Có thể tải video lên tại đây."
        )

with right:
    st.subheader("Timeline hành động")
    st.plotly_chart(
        _timeline(frame, selected_video_id, selected_time, alerts, fields),
        use_container_width=True,
    )

st.subheader("Cảnh báo của video đang chọn")
alert_frame = pd.DataFrame(
    video_alerts,
    columns=["Loại cảnh báo", "Thời điểm (giây)", "Trạng thái quan sát", "video_id"],
)
if alert_frame.empty:
    st.success("Không có cảnh báo cho video này.")
else:
    alert_frame["Thời điểm (giây)"] = alert_frame["Thời điểm (giây)"].map(lambda value: round(value, 1))
    st.dataframe(alert_frame, use_container_width=True, hide_index=True)

st.subheader("Nhật ký cảnh báo")
log_frame = pd.DataFrame(
    alerts,
    columns=["Loại cảnh báo", "Thời điểm (giây)", "Trạng thái quan sát", "video_id"],
)
filter_video_col, filter_type_col = st.columns(2)
with filter_video_col:
    selected_log_video = st.selectbox("Lọc video", ["Tất cả", *video_ids], key="log_video_filter")
with filter_type_col:
    alert_type_options = list(dict.fromkeys(base_config.alert_types.values()))
    selected_alert_type = st.selectbox("Lọc loại cảnh báo", ["Tất cả", *alert_type_options])

filtered_log = log_frame
if selected_log_video != "Tất cả":
    filtered_log = filtered_log[filtered_log["video_id"] == selected_log_video]
if selected_alert_type != "Tất cả":
    filtered_log = filtered_log[filtered_log["Loại cảnh báo"] == selected_alert_type]

if filtered_log.empty:
    st.info("Không có cảnh báo khớp bộ lọc.")
else:
    filtered_log = filtered_log.copy()
    filtered_log["Thời điểm (giây)"] = filtered_log["Thời điểm (giây)"].map(lambda value: round(value, 1))
    st.dataframe(filtered_log, use_container_width=True, hide_index=True)

download_bytes = filtered_log.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "Tải nhật ký đang lọc xuống CSV",
    data=download_bytes,
    file_name="fsm_alerts.csv",
    mime="text/csv",
)
