"""Các hàm tiện ích đọc CSV, cấu hình, tìm video và vẽ biểu đồ Timeline cho app.py.

Tách riêng khỏi app.py để giữ tệp giao diện gọn gàng, dễ đọc và dễ kiểm thử.
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd
import plotly.graph_objects as go

from fsm import Alert, FSMConfig, FSMTrace, Segment


PROJECT_DIR = Path(__file__).resolve().parent.parent
MAX_REMOTE_CSV_BYTES = 50 * 1024 * 1024

ACTION_COLORS: dict[str, str] = {
    "rubbing_hands": "#2b8cbe",
    "donning_gloves": "#41ab5d",
    "wiping_wound": "#807dba",
    "placing_gauze": "#fe9929",
    "taping": "#ec7014",
    "doffing_gloves": "#1d91c0",
    "disposing_materials": "#737373",
    "background": "#bdbdbd",
}


def read_json(path: Path) -> dict[str, Any]:
    """Đọc tệp JSON và bảo đảm nội dung là một JSON object."""
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Tệp cấu hình phải chứa một JSON object: {path.name}")
    return value


def resolve_project_path(value: str, base_dir: Path = PROJECT_DIR) -> Path:
    """Chuyển đường dẫn tương đối trong cấu hình sang đường dẫn tuyệt đối theo thư mục dự án."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def download_csv_url(url: str) -> bytes:
    """Tải nội dung CSV trực tiếp từ liên kết HTTP/HTTPS với giới hạn 50 MB."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Dán URL tải trực tiếp bắt đầu bằng http:// hoặc https://.")

    request = Request(url.strip(), headers={"User-Agent": "TGMT-FSM/2.0"})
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


def mapping_from_config(
    raw_config: dict[str, Any], field_overrides: dict[str, str | None] | None = None
) -> dict[str, str | None]:
    """Đọc ánh xạ tên cột CSV từ fsm_config.json (có hỗ trợ ghi đè cho predictions.csv)."""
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


def load_segments_from_csv_bytes(
    csv_bytes: bytes,
    raw_config: dict[str, Any],
    field_overrides: dict[str, str | None] | None = None,
) -> tuple[pd.DataFrame, list[Segment]]:
    """Đọc dữ liệu CSV (nhãn thủ công hoặc predictions.csv) sang DataFrame và list Segment."""
    try:
        frame = pd.read_csv(io.BytesIO(csv_bytes), encoding="utf-8-sig")
    except Exception as exc:
        raise ValueError(f"Không đọc được CSV: {exc}") from exc
    if frame.empty:
        raise ValueError("CSV không có dòng dữ liệu.")

    fields = mapping_from_config(raw_config, field_overrides)
    mapped_columns = [name for name in fields.values() if name is not None]
    missing_columns = sorted(set(mapped_columns) - set(frame.columns))
    if missing_columns:
        raise ValueError("CSV thiếu cột theo cấu hình: " + ", ".join(missing_columns))

    segments: list[Segment] = []
    for index, row in frame.iterrows():
        row_number = int(index) + 2
        video_id = "" if pd.isna(row[fields["video_id"]]) else str(row[fields["video_id"]]).strip()
        action = "" if pd.isna(row[fields["action"]]) else str(row[fields["action"]]).strip()
        start_s = _parse_number(row[fields["start_time"]], fields["start_time"], row_number)
        end_s = _parse_number(row[fields["end_time"]], fields["end_time"], row_number)
        assert start_s is not None and end_s is not None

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


def read_sidecar_csv(path_value: str | None) -> tuple[pd.DataFrame | None, Path | None]:
    """Đọc tệp phụ như metadata.csv hoặc errors.csv (trả về None nếu chưa có tệp)."""
    if not path_value:
        return None, None
    path = resolve_project_path(path_value)
    if not path.is_file():
        return None, path
    try:
        return pd.read_csv(path, encoding="utf-8-sig"), path
    except Exception as exc:
        raise ValueError(f"Không đọc được tệp phụ {path.name}: {exc}") from exc


def original_video_name(metadata_row: pd.Series | None) -> str | None:
    """Trích tên tệp video gốc từ cột tên tệp hoặc chuỗi ghi chú trong metadata.csv."""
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


def metadata_lookup(frame: pd.DataFrame | None) -> dict[str, pd.Series]:
    """Tạo bảng tra cứu nhanh video_id -> dòng metadata."""
    if frame is None or "video_id" not in frame.columns:
        return {}
    return {
        str(row["video_id"]).strip(): row
        for _, row in frame.iterrows()
        if pd.notna(row["video_id"])
    }


def optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def list_sample_videos(app_config: dict[str, Any]) -> list[Path]:
    """Liệt kê các tệp video mẫu có sẵn trong thư mục video_directory (nếu có)."""
    directory_value = app_config.get("video_directory", "")
    if not directory_value:
        return []
    directory = resolve_project_path(directory_value)
    if not directory.is_dir():
        return []
    extensions = {ext.lower() for ext in app_config.get("video_extensions", [])}
    videos = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    ]
    return sorted(videos, key=lambda path: path.name.lower())


def find_video_file(
    video_id: str, app_config: dict[str, Any], orig_video_name: str | None = None
) -> Path | None:
    """Tìm tệp video tương ứng với video_id trong cấu hình video_files_by_id hoặc video_directory."""
    mapped_path = app_config.get("video_files_by_id", {}).get(video_id)
    if mapped_path:
        candidate = resolve_project_path(mapped_path)
        if candidate.is_file():
            return candidate

    directory_value = app_config.get("video_directory", "")
    if not directory_value:
        return None
    directory = resolve_project_path(directory_value)
    if orig_video_name:
        candidate = directory / Path(orig_video_name).name
        if candidate.is_file():
            return candidate
    for extension in app_config.get("video_extensions", []):
        candidate = directory / f"{video_id}{extension}"
        if candidate.is_file():
            return candidate
    return None


def step_label(action: str | None, raw_config: dict[str, Any]) -> str:
    """Hiển thị tên bước thân thiện dạng 'S1 · Vệ sinh tay (rubbing_hands)'."""
    if action is None:
        return "Quy trình đã hoàn thành"
    for step in raw_config.get("workflow", {}).get("steps", []):
        if step.get("action") == action:
            step_id = step.get("id", "")
            step_name = step.get("name", "")
            if step_id and step_name:
                return f"{step_id} · {step_name}"
            return f"{step_id} · {action}" if step_id else action
    return action


def state_at_time(
    video_id: str,
    time_s: float,
    trace: list[FSMTrace],
    config: FSMConfig,
    raw_config: dict[str, Any],
) -> tuple[str, str, str]:
    """Lấy trạng thái FSM tại thời điểm time_s dựa trên danh sách FSMTrace."""
    video_trace = [row for row in trace if row.video_id == video_id and row.start_s <= time_s]
    if not video_trace:
        return (
            "Chưa bắt đầu",
            step_label(config.steps[0], raw_config),
            "Chưa có đoạn quan sát tại thời điểm này.",
        )

    current = video_trace[-1]
    if current.sequence_uncertain:
        return (
            "Không đủ quan sát",
            step_label(current.expected_action_before, raw_config),
            current.observation_status,
        )
    if current.expected_action_after is None:
        return "Hoàn thành", step_label(None, raw_config), current.observation_status
    return (
        "Đang theo dõi",
        step_label(current.expected_action_after, raw_config),
        current.observation_status,
    )


def ground_truth_comparison(
    ground_truth: pd.DataFrame,
    video_alerts: list[Alert],
    config: FSMConfig,
    raw_config: dict[str, Any],
    tolerance_s: float = 0.0,
) -> pd.DataFrame:
    """Đối chiếu từng dòng đáp án trong errors.csv với danh sách cảnh báo FSM của video đó."""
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

        start_s = optional_float(error.get("event_start"))
        end_s = optional_float(error.get("event_end"))
        if start_s is None or end_s is None:
            statuses.append("Thiếu mốc sự kiện để đối chiếu")
            matched_times.append(None)
            continue

        matches = [
            alert
            for alert in video_alerts
            if alert[0] == expected_label
            and (start_s - tolerance_s <= alert[1] <= end_s + tolerance_s)
        ]
        if matches:
            statuses.append("Có cảnh báo cùng loại trong khoảng lỗi")
            matched_times.append(round(matches[0][1], 2))
        else:
            statuses.append("Chưa thấy cảnh báo cùng loại trong khoảng lỗi")
            matched_times.append(None)

    result["Cảnh báo FSM cần có"] = expected_labels
    result["Đối chiếu"] = statuses
    result["Thời điểm cảnh báo khớp (giây)"] = matched_times
    return result


def build_action_timeline(
    frame: pd.DataFrame,
    video_id: str,
    selected_time: float,
    alert_rows: list[Alert],
    fields: dict[str, str | None],
    ground_truth: pd.DataFrame | None = None,
) -> go.Figure:
    """Vẽ biểu đồ Plotly timeline gồm đoạn hành động, mốc cảnh báo FSM và đáp án chuẩn (nếu có)."""
    video_frame = frame[frame[fields["video_id"]].astype(str).str.strip() == video_id]
    figure = go.Figure()

    for _, row in video_frame.iterrows():
        action = str(row[fields["action"]])
        start_s = float(row[fields["start_time"]])
        end_s = float(row[fields["end_time"]])
        details = [
            f"Hành động: {action}",
            f"Bắt đầu: {start_s:.1f}s",
            f"Kết thúc: {end_s:.1f}s",
            f"Thời lượng: {max(0.0, end_s - start_s):.1f}s",
        ]
        if fields.get("confidence") and fields["confidence"] in video_frame.columns:
            conf_val = optional_float(row[fields["confidence"]])
            if conf_val is not None:
                details.append(f"Confidence: {conf_val:.3f}")
        if fields.get("quality") and fields["quality"] in video_frame.columns:
            details.append(f"Chất lượng: {row[fields['quality']]}")
        if "step_id" in video_frame.columns:
            details.append(f"Mã bước: {row['step_id']}")

        bar_color = ACTION_COLORS.get(action, "#4c78a8")
        opacity = 0.45 if str(row.get(fields["quality"], "")).strip().lower() in {"partial", "uncertain"} else 0.9
        figure.add_trace(
            go.Bar(
                x=[max(0.0, end_s - start_s)],
                y=[action],
                base=[start_s],
                orientation="h",
                name=action,
                marker={"color": bar_color, "opacity": opacity},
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
                y=["Cảnh báo FSM"] * len(video_alerts),
                mode="markers",
                marker={"symbol": "x", "size": 12, "color": "#d9485f", "line": {"width": 2}},
                name="Cảnh báo FSM",
                text=[row[0] for row in video_alerts],
                customdata=[[row[2]] for row in video_alerts],
                hovertemplate="%{text}<br>Thời điểm: %{x:.1f}s<br>Quan sát: %{customdata[0]}<extra></extra>",
            )
        )

    if ground_truth is not None and not ground_truth.empty:
        for _, error in ground_truth.iterrows():
            event_start = optional_float(error.get("event_start"))
            event_end = optional_float(error.get("event_end"))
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

            earliest = optional_float(error.get("earliest_detectable_time"))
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
                        hovertemplate="Đáp án %{text}<br>Phát hiện sớm nhất: %{x:.1f}s<extra></extra>",
                    )
                )

    figure.add_vline(x=selected_time, line_dash="dash", line_color="#d9485f")
    figure.update_layout(
        title=f"Timeline hành động · {video_id}",
        xaxis_title="Thời gian (giây)",
        yaxis_title="Nhãn",
        barmode="overlay",
        height=480,
        margin={"l": 20, "r": 20, "t": 50, "b": 35},
    )
    figure.update_xaxes(rangemode="tozero")
    return figure
