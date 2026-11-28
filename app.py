"""Streamlit interface for exploring project action segments and FSM alerts."""

from __future__ import annotations

import io
import json
import math
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fsm import FSMConfig, FSMTrace, run_fsm_with_trace, load_config


PROJECT_DIR = Path(__file__).resolve().parent
FSM_CONFIG_PATH = PROJECT_DIR / "fsm_config.json"
APP_CONFIG_PATH = PROJECT_DIR / "app_config.json"
MAX_REMOTE_CSV_BYTES = 50 * 1024 * 1024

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


def _download_csv_url(url: str) -> bytes:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Dán URL tải trực tiếp bắt đầu bằng http:// hoặc https://.")

    request = Request(url.strip(), headers={"User-Agent": "TGMT-FSM/1.0"})
    try:
        with urlopen(request, timeout=25) as response:
            content = response.read(MAX_REMOTE_CSV_BYTES + 1)
    except Exception as exc:
        raise ValueError(f"Không tải được CSV từ link: {exc}") from exc

    if len(content) > MAX_REMOTE_CSV_BYTES:
        raise ValueError("CSV từ link vượt giới hạn 50 MB.")
    if not content:
        raise ValueError("Link tải về tệp rỗng.")
    return content


def _mapping_from_config(
    raw_config: dict[str, Any], field_overrides: dict[str, str | None] | None = None
) -> dict[str, str | None]:
    configured_fields = raw_config.get("input_fields")
    if not isinstance(configured_fields, dict):
        raise ValueError("fsm_config.json cần có input_fields dạng object.")
    fields = {**configured_fields, **(field_overrides or {})}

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
    csv_bytes: bytes,
    raw_config: dict[str, Any],
    field_overrides: dict[str, str | None] | None = None,
) -> tuple[pd.DataFrame, list[tuple[str, float, float, str, float | None, str | float | None]]]:
    try:
        frame = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig")
    except Exception as exc:
        raise ValueError(f"Không đọc được CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("CSV không có dòng dữ liệu.")

    fields = _mapping_from_config(raw_config, field_overrides)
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


def _read_sidecar_csv(path_value: str | None) -> tuple[pd.DataFrame | None, Path | None]:
    if not path_value:
        return None, None
    path = _resolve_path(path_value)
    if not path.is_file():
        return None, path
    try:
        return pd.read_csv(path, encoding="utf-8-sig"), path
    except Exception as exc:
        raise ValueError(f"Không đọc được tệp phụ {path.name}: {exc}") from exc


def _original_video_name(metadata_row: pd.Series | None) -> str | None:
    if metadata_row is None:
        return None
    for column in ("video_filename", "video_file", "video_name", "filename", "source_video"):
        if column in metadata_row.index and pd.notna(metadata_row[column]):
            value = str(metadata_row[column]).strip()
            if value:
                return value

    notes = metadata_row.get("notes")
    if pd.isna(notes) or not str(notes).strip():
        return None
    match = re.search(
        r"(?i)\b(video_[\w-]+(?:\.[\w-]+)*\.(?:mp4|mov|avi|mkv|webm)(?:\.(?:mp4|mov|avi|mkv|webm))?)\b",
        str(notes),
    )
    return match.group(1) if match else None


def _metadata_lookup(frame: pd.DataFrame | None) -> dict[str, pd.Series]:
    if frame is None or "video_id" not in frame.columns:
        return {}
    return {
        str(row["video_id"]).strip(): row
        for _, row in frame.iterrows()
        if pd.notna(row["video_id"])
    }


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _ground_truth_comparison(
    ground_truth: pd.DataFrame,
    video_alerts: list[tuple[str, float, str, str]],
    config: FSMConfig,
    raw_config: dict[str, Any],
) -> pd.DataFrame:
    result = ground_truth.copy()
    configured_codes = raw_config.get("error_codes", {})
    expected_labels: list[str] = []
    statuses: list[str] = []
    matched_times: list[float | None] = []

    for _, error in result.iterrows():
        code = str(error.get("error_type", "")).strip()
        rule = configured_codes.get(code)
        category = rule.get("category") if isinstance(rule, dict) else None
        expected_label = config.alert_types.get(category) if category else None
        expected_labels.append(expected_label or "Chưa cấu hình")

        if expected_label is None:
            statuses.append("Chưa có luật FSM cho mã này")
            matched_times.append(None)
            continue

        start_s = _optional_float(error.get("event_start"))
        end_s = _optional_float(error.get("event_end"))
        if start_s is None or end_s is None:
            statuses.append("Thiếu mốc sự kiện để đối chiếu")
            matched_times.append(None)
            continue

        matches = [
            alert
            for alert in video_alerts
            if alert[0] == expected_label and start_s <= alert[1] <= end_s
        ]
        if matches:
            statuses.append("Có cảnh báo cùng loại trong khoảng lỗi")
            matched_times.append(matches[0][1])
        else:
            statuses.append("Chưa thấy cảnh báo cùng loại trong khoảng lỗi")
            matched_times.append(None)

    result["Cảnh báo FSM cần có"] = expected_labels
    result["Đối chiếu"] = statuses
    result["Thời điểm cảnh báo khớp (giây)"] = matched_times
    return result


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
    video_id: str, app_config: dict[str, Any], original_video_name: str | None = None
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
    if original_video_name:
        candidate = directory / Path(original_video_name).name
        if candidate.is_file():
            return candidate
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
    ground_truth: pd.DataFrame | None,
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
                marker={"symbol": "x", "size": 11, "color": "#d9485f"},
                name="Cảnh báo",
                text=[row[0] for row in video_alerts],
                customdata=[[row[2]] for row in video_alerts],
                hovertemplate="%{text}<br>%{x:.1f}s<br>%{customdata[0]}<extra></extra>",
            )
        )

    if ground_truth is not None:
        for _, error in ground_truth.iterrows():
            event_start = _optional_float(error.get("event_start"))
            event_end = _optional_float(error.get("event_end"))
            error_code = str(error.get("error_type", "Lỗi chuẩn"))
            related_objects = str(error.get("related_objects", ""))
            visibility = str(error.get("visibility", ""))
            if event_start is not None and event_end is not None and event_end >= event_start:
                figure.add_trace(
                    go.Bar(
                        x=[event_end - event_start],
                        y=["Khoảng lỗi chuẩn"],
                        base=[event_start],
                        orientation="h",
                        marker_color="#e6a23c",
                        name="Khoảng lỗi chuẩn",
                        showlegend=not any(
                            trace.name == "Khoảng lỗi chuẩn" for trace in figure.data
                        ),
                        hovertext=[
                            f"Mã lỗi chuẩn: {error_code}<br>"
                            f"Từ {event_start:.1f}s đến {event_end:.1f}s<br>"
                            f"Đối tượng: {related_objects}<br>Quan sát: {visibility}"
                        ],
                        hovertemplate="%{hovertext}<extra></extra>",
                    )
                )

            earliest = _optional_float(error.get("earliest_detectable_time"))
            if earliest is not None:
                figure.add_trace(
                    go.Scatter(
                        x=[earliest],
                        y=["Mốc phát hiện chuẩn"],
                        mode="markers",
                        marker={"symbol": "diamond", "size": 10, "color": "#e6a23c"},
                        name="Mốc phát hiện chuẩn",
                        showlegend=not any(
                            trace.name == "Mốc phát hiện chuẩn" for trace in figure.data
                        ),
                        text=[error_code],
                        hovertemplate="Đáp án %{text}<br>Có thể phát hiện từ %{x:.1f}s<extra></extra>",
                    )
                )

    figure.add_vline(x=selected_time, line_dash="dash", line_color="#d9485f")
    figure.update_layout(
        title=f"Timeline hành động · {video_id}",
        xaxis_title="Thời gian (giây)",
        yaxis_title="Action",
        barmode="overlay",
        height=500,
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

datasets = app_config.get("datasets", {})
if not isinstance(datasets, dict) or not datasets:
    st.error("app_config.json cần khai báo datasets.")
    st.stop()

with st.sidebar:
    st.header("Dữ liệu")
    dataset_name = st.selectbox("Bộ đáp án chuẩn và metadata", list(datasets))
    dataset_config = datasets[dataset_name]
    st.caption("Khi dùng predictions.csv, chọn bộ tham chiếu có cùng video_id.")
    action_source = st.selectbox(
        "Nguồn action đưa vào FSM", ["Nhãn thủ công", "predictions.csv"]
    )
    if action_source == "predictions.csv" and not runtime_config.confidence_threshold_by_action:
        st.caption("Cột confidence được đọc, nhưng chưa có ngưỡng cấu hình nên chưa lọc cảnh báo.")
    field_overrides = (
        app_config.get("prediction_input_fields", {})
        if action_source == "predictions.csv"
        else None
    )
    if field_overrides is not None and not isinstance(field_overrides, dict):
        st.error("prediction_input_fields trong app_config.json phải là object.")
        st.stop()
    if action_source == "Nhãn thủ công":
        configured_csv = _resolve_path(dataset_config.get("actions_csv", ""))
    else:
        configured_csv = _resolve_path(app_config.get("predictions_csv", "predictions.csv"))
    csv_input_mode = st.selectbox(
        "Cách nạp CSV",
        ["Theo đường dẫn cấu hình", "Tải tệp .csv lên", "Dán link CSV"],
    )
    st.caption(f"Đường dẫn cấu hình: `{configured_csv}`")
    uploaded_csv = None
    csv_url = ""
    load_url_clicked = False
    if csv_input_mode == "Tải tệp .csv lên":
        uploaded_csv = st.file_uploader(
            "Chọn tệp CSV", type=["csv"], key=f"csv_upload_{action_source}_{dataset_name}"
        )
    elif csv_input_mode == "Dán link CSV":
        st.caption("Dùng link tải trực tiếp HTTP/HTTPS có quyền truy cập.")
        with st.form(f"csv_url_form_{action_source}_{dataset_name}"):
            csv_url = st.text_input("Link CSV", placeholder="https://.../actions.csv")
            load_url_clicked = st.form_submit_button("Tải CSV từ link")

if csv_input_mode == "Theo đường dẫn cấu hình":
    if configured_csv.is_file():
        csv_bytes = configured_csv.read_bytes()
        csv_description = str(configured_csv)
    else:
        st.sidebar.warning(f"Chưa tìm thấy tệp: {configured_csv}")
        st.info("Tải tệp CSV lên hoặc dán link CSV ở thanh bên để tiếp tục.")
        st.stop()
elif csv_input_mode == "Tải tệp .csv lên":
    if uploaded_csv is None:
        st.info("Chọn tệp `.csv` ở thanh bên để tiếp tục.")
        st.stop()
    csv_bytes = uploaded_csv.getvalue()
    csv_description = uploaded_csv.name
else:
    url_payload_key = f"remote_csv_{action_source}_{dataset_name}"
    if load_url_clicked:
        try:
            downloaded_bytes = _download_csv_url(csv_url)
        except ValueError as exc:
            st.sidebar.error(str(exc))
            st.stop()
        st.session_state[url_payload_key] = {
            "url": csv_url.strip(),
            "content": downloaded_bytes,
        }

    url_payload = st.session_state.get(url_payload_key)
    if not csv_url.strip() or not url_payload or url_payload.get("url") != csv_url.strip():
        st.info("Dán link CSV tải trực tiếp rồi bấm **Tải CSV từ link**.")
        st.stop()
    csv_bytes = url_payload["content"]
    csv_description = csv_url.strip()

st.caption(f"Đang đọc: {csv_description}")
try:
    fields = _mapping_from_config(raw_config, field_overrides)
    frame, segments = _load_segments(csv_bytes, raw_config, field_overrides)
    alerts, trace = run_fsm_with_trace(segments, runtime_config)
    metadata_frame, metadata_path = _read_sidecar_csv(
        dataset_config.get("metadata_csv")
    )
    errors_frame, errors_path = _read_sidecar_csv(dataset_config.get("errors_csv"))
except (ValueError, KeyError, TypeError) as exc:
    st.error(f"Không thể đọc dữ liệu của bộ {dataset_name}: {exc}")
    st.stop()

video_column = fields["video_id"]
metadata_by_video = _metadata_lookup(metadata_frame)
video_ids = sorted(frame[video_column].dropna().astype(str).str.strip().unique())
if action_source == "predictions.csv" and metadata_by_video:
    video_ids = [video_id for video_id in video_ids if video_id in metadata_by_video]
if not video_ids:
    st.warning(
        "Không có video_id trong CSV khớp với bộ đáp án chuẩn/metadata đang chọn. "
        "Hãy chọn đúng bộ P01/P02/P03."
    )
    st.stop()

metadata_video_names = {
    video_id: _original_video_name(row)
    for video_id, row in metadata_by_video.items()
}
metadata_name_counts = Counter(
    name for name in metadata_video_names.values() if name
)

def _video_option(video_id: str) -> str:
    name = metadata_video_names.get(video_id)
    return f"{video_id} · {name}" if name else video_id


with st.sidebar:
    selected_video_id = st.selectbox(
        "Video ID", video_ids, format_func=_video_option
    )

video_frame = frame[frame[video_column].astype(str).str.strip() == selected_video_id]
metadata_row = metadata_by_video.get(selected_video_id)
original_video_name = metadata_video_names.get(selected_video_id)
if metadata_frame is None:
    st.info(f"Không tìm thấy metadata.csv cho bộ {dataset_name}.")
elif metadata_row is None:
    st.info(f"metadata.csv không có thông tin cho video {selected_video_id}.")

if errors_frame is not None and "video_id" in errors_frame.columns:
    matching_errors = errors_frame[
        errors_frame["video_id"].astype(str).str.strip() == selected_video_id
    ].copy()
    if not matching_errors.empty:
        # errors.csv is the authoritative answer key. Show its rows even if
        # the metadata file is incomplete or does not contain this video_id.
        ground_truth = matching_errors
    elif metadata_row is not None:
        # These files list only clips with errors. A metadata match plus no
        # errors.csv row means the selected clip is labeled as error-free.
        ground_truth = matching_errors
    else:
        # Without either an error row or a metadata match, this reference set
        # cannot establish a ground-truth answer for the selected prediction.
        ground_truth = None
else:
    ground_truth = None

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

ground_truth_count = len(ground_truth) if ground_truth is not None else 0
status_col, step_col, alert_col, truth_col = st.columns(4)
status_col.metric("Trạng thái FSM", trace_status)
step_col.metric("Bước hiện tại / kế tiếp", next_step)
alert_col.metric("Số cảnh báo video này", len(video_alerts))
truth_col.metric("Số lỗi trong đáp án chuẩn", ground_truth_count if ground_truth is not None else "—")
st.caption(f"Quan sát tại thời điểm chọn: {observation_detail}")

if original_video_name:
    st.caption(f"Tên video trong metadata: `{original_video_name}`")

with st.expander("Thông tin video trong metadata.csv", expanded=False):
    if metadata_row is None:
        st.info("Không có metadata cho video đang chọn.")
    else:
        st.dataframe(
            pd.DataFrame([metadata_row]), use_container_width=True, hide_index=True
        )

unique_video_name = (
    original_video_name
    if original_video_name and metadata_name_counts[original_video_name] == 1
    else None
)
video_path = _find_video(selected_video_id, app_config, unique_video_name)
if original_video_name and unique_video_name is None:
    st.caption(
        "Tên file gốc bị lặp trong metadata; để tránh mở nhầm video, hãy tải video lên "
        "hoặc khai báo đường dẫn riêng trong video_files_by_id."
    )
left, right = st.columns([1, 1.5])
with left:
    st.subheader("Video")
    video_title = original_video_name or selected_video_id
    uploaded_video = st.file_uploader(
        f"Tải video để xem ({video_title}) nếu chưa có trong thư mục cấu hình",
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
            f"Chưa tìm thấy video `{video_title}` trong "
            f"`{_resolve_path(configured_video_dir) if configured_video_dir else 'thư mục chưa cấu hình'}`. "
            "Có thể tải video lên tại đây."
        )

with right:
    st.subheader("Timeline hành động")
    st.plotly_chart(
        _timeline(frame, selected_video_id, selected_time, alerts, fields, ground_truth),
        use_container_width=True,
    )

st.subheader("Đối chiếu cảnh báo FSM với đáp án chuẩn")
st.caption("errors.csv là nhãn chuẩn để đối chiếu; FSM chỉ xử lý action CSV.")
fsm_column, answer_column = st.columns(2)

with fsm_column:
    st.markdown("**Cảnh báo FSM**")
    alert_frame = pd.DataFrame(
        video_alerts,
        columns=["Loại cảnh báo", "Thời điểm (giây)", "Trạng thái quan sát", "video_id"],
    )
    if alert_frame.empty:
        st.success("FSM không phát cảnh báo cho video này.")
    else:
        alert_frame["Thời điểm (giây)"] = alert_frame["Thời điểm (giây)"].map(
            lambda value: round(value, 1)
        )
        st.dataframe(alert_frame, use_container_width=True, hide_index=True)

with answer_column:
    st.markdown("**Đáp án chuẩn trong errors.csv**")
    st.caption(
        "Đánh dấu khớp khi loại cảnh báo đúng với luật cấu hình và thời điểm nằm trong event_start–event_end."
    )
    if errors_frame is None:
        st.warning(
            f"Không tìm thấy errors.csv tại `{errors_path}`."
            if errors_path
            else "Bộ dữ liệu chưa khai báo errors.csv."
        )
    elif "video_id" not in errors_frame.columns or "error_type" not in errors_frame.columns:
        st.warning("errors.csv cần có cột video_id và error_type để hiển thị đáp án.")
    elif ground_truth is None:
        st.warning(
            "video_id này không có trong errors.csv hoặc metadata.csv của bộ tham chiếu. "
            "Hãy chọn đúng bộ P01/P02/P03 tương ứng với CSV action đang dùng."
        )
    elif ground_truth.empty:
        st.success("errors.csv không ghi nhận lỗi cho video này.")
    else:
        unsupported_codes = []
        error_code_config = raw_config.get("error_codes", {})
        for error_code in ground_truth["error_type"].dropna().astype(str).unique():
            rule = error_code_config.get(error_code)
            if not isinstance(rule, dict) or not rule.get("category"):
                unsupported_codes.append(error_code)
        if unsupported_codes:
            st.warning(
                "Chưa có luật FSM riêng cho mã: "
                + ", ".join(sorted(unsupported_codes))
                + ". Các mã vẫn được giữ làm đáp án chuẩn để đối chiếu."
            )

        ground_truth_display = _ground_truth_comparison(
            ground_truth, video_alerts, base_config, raw_config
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
        st.dataframe(ground_truth_display, use_container_width=True, hide_index=True)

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
