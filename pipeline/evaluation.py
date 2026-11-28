"""Tính tiến độ 6 bước SOP theo thời gian (Tab 1) và tổng hợp chỉ số đánh giá toàn tập (Tab 2).

Lưu ý tách biệt dữ liệu:
- ``errors.csv`` CHỈ được dùng tại đây để đối chiếu và tính Precision/Recall/F1/FAR/Latency,
  tuyệt đối KHÔNG bao giờ đưa vào máy trạng thái FSM.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import pandas as pd

from fsm import Alert, FSMConfig, FSMTrace


DEFAULT_STEP_DISPLAY_NAMES: dict[str, tuple[str, str]] = {
    "rubbing_hands": ("S1", "Vệ sinh tay"),
    "donning_gloves": ("S2", "Đeo găng"),
    "wiping_wound": ("S3", "Lau vết thương"),
    "placing_gauze": ("S4", "Đặt gạc"),
    "taping": ("S5", "Cố định băng"),
    "doffing_gloves": ("S6", "Tháo găng & thu dọn"),
}


@dataclass(frozen=True)
class SOPStepStatus:
    """Trạng thái hiển thị của một bước trong checklist 6 bước SOP tại thời điểm t."""

    step_id: str
    step_name: str
    action: str
    status: str
    detail: str


@dataclass
class DatasetEvaluation:
    """Tổng hợp chỉ số đánh giá toàn tập (Mốc 4) khi đối chiếu FSM với errors.csv."""

    evaluated_videos: int
    category_metrics_df: pd.DataFrame
    error_code_metrics_df: pd.DataFrame
    per_video_summary_df: pd.DataFrame
    normal_video_count: int
    normal_videos_with_false_alarm: int
    false_alarm_rate: float | None
    false_alarms_on_normal_count: int
    insufficient_obs_alerts_count: int
    mean_latency_s: float | None
    mean_abs_latency_s: float | None
    matched_latency_count: int
    unsupported_gt_count: int


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _step_metadata(raw_config: Mapping[str, Any] | None) -> dict[str, tuple[str, str]]:
    """Đọc mã bước (S1..S6) và tên tiếng Việt từ fsm_config.json (có mặc định sẵn)."""
    meta = dict(DEFAULT_STEP_DISPLAY_NAMES)
    if not raw_config:
        return meta
    for idx, item in enumerate(raw_config.get("workflow", {}).get("steps", []), start=1):
        action = item.get("action")
        if not isinstance(action, str) or not action:
            continue
        default_id, default_name = meta.get(action, (f"S{idx}", action))
        step_id = str(item.get("id") or default_id)
        step_name = str(item.get("name") or default_name)
        meta[action] = (step_id, step_name)
    return meta


def build_sop_checklist(
    video_id: str,
    time_s: float,
    alerts: list[Alert],
    traces: list[FSMTrace],
    config: FSMConfig,
    raw_config: Mapping[str, Any] | None = None,
) -> list[SOPStepStatus]:
    """Tính trạng thái từng bước SOP (S1..S6) tại thời điểm ``time_s`` trên thanh trượt.

    Các trạng thái trả về:
    - ``Đã hoàn thành``
    - ``Đang thực hiện``
    - ``Bỏ qua``
    - ``Sai thứ tự``
    - ``Không đủ quan sát``
    - ``Chưa thực hiện``
    """
    step_meta = _step_metadata(raw_config)
    action_to_idx = {action: idx for idx, action in enumerate(config.steps)}

    video_traces = [row for row in traces if row.video_id == video_id and row.start_s <= time_s]
    video_alerts = [row for row in alerts if row[3] == video_id and row[1] <= time_s]

    skipped_label = config.alert_types["skipped_step"]
    wrong_order_label = config.alert_types["wrong_order"]
    insufficient_label = config.alert_types["insufficient_observation"]
    skipped_alert_times = [a[1] for a in video_alerts if a[0] == skipped_label]

    def _has_skipped_alert_at(ts: float) -> bool:
        return any(abs(alert_ts - ts) <= 1e-3 for alert_ts in skipped_alert_times)

    # Khởi tạo trạng thái mặc định là Chưa thực hiện cho cả 6 bước.
    statuses: dict[str, str] = {action: "Chưa thực hiện" for action in config.steps}
    details: dict[str, str] = {action: "Chưa tới bước này." for action in config.steps}

    active_action_now: str | None = None
    for row in video_traces:
        if row.action in action_to_idx and row.start_s <= time_s < row.end_s:
            active_action_now = row.action

        if not row.sufficient_observation:
            target = row.action if row.action in action_to_idx else row.expected_action_before
            if target in statuses and statuses[target] not in ("Đã hoàn thành", "Bỏ qua", "Sai thứ tự"):
                statuses[target] = "Không đủ quan sát"
                details[target] = f"Thiếu dữ liệu lúc {row.start_s:.1f}s ({row.observation_status})."
            continue

        if row.action not in action_to_idx:
            continue

        before_idx = action_to_idx.get(row.expected_action_before or "", len(config.steps))
        after_idx = action_to_idx.get(row.expected_action_after or "", len(config.steps))
        obs_idx = action_to_idx[row.action]

        if after_idx > before_idx:
            # Chỉ đánh dấu 'Bỏ qua' nếu FSM thực sự phát cảnh báo 'Bỏ bước' tại mốc này.
            # Nếu FSM chỉ đồng bộ lại sau đoạn mờ (không phát 'Bỏ bước'), giữ 'Không đủ quan sát'.
            is_confirmed_skip = _has_skipped_alert_at(row.start_s)
            for mid_idx in range(before_idx, min(obs_idx, len(config.steps))):
                mid_action = config.steps[mid_idx]
                if is_confirmed_skip:
                    statuses[mid_action] = "Bỏ qua"
                    details[mid_action] = f"Bị bỏ qua (phát hiện lúc {row.start_s:.1f}s)."
                else:
                    statuses[mid_action] = "Không đủ quan sát"
                    details[mid_action] = f"Đồng bộ lại sau đoạn mờ lúc {row.start_s:.1f}s."

            if row.end_s <= time_s:
                statuses[row.action] = "Đã hoàn thành"
                details[row.action] = f"Hoàn thành ({row.start_s:.1f}s – {row.end_s:.1f}s)."
            else:
                statuses[row.action] = "Đang thực hiện"
                details[row.action] = f"Đang thực hiện ({row.start_s:.1f}s – {row.end_s:.1f}s)."
        elif obs_idx < before_idx and row.action in config.repeatable_steps and obs_idx == before_idx - 1:
            # Lặp hợp lệ ở S4 hoặc S5 (chỉnh gạc / dán thêm băng).
            if row.end_s <= time_s:
                statuses[row.action] = "Đã hoàn thành"
                details[row.action] = f"Hoàn thành (lặp đến {row.end_s:.1f}s)."
            else:
                statuses[row.action] = "Đang thực hiện"
                details[row.action] = f"Đang thao tác tiếp ({row.start_s:.1f}s – {row.end_s:.1f}s)."

    # Đồng bộ thêm các cảnh báo Bỏ bước / Sai thứ tự đã phát ra tính đến thời điểm time_s.
    for alert_type, alert_time, _obs, _vid in video_alerts:
        matching_traces = [
            row for row in video_traces if abs(row.start_s - alert_time) <= 1e-3
        ]
        if alert_type == wrong_order_label:
            for row in matching_traces:
                if row.action in statuses and statuses[row.action] != "Đã hoàn thành":
                    statuses[row.action] = "Sai thứ tự"
                    details[row.action] = f"Thực hiện sai thứ tự lúc {alert_time:.1f}s."
        elif alert_type == skipped_label:
            for row in matching_traces:
                expected_action = row.expected_action_before
                if expected_action in statuses:
                    statuses[expected_action] = "Bỏ qua"
                    details[expected_action] = f"Bỏ bước phát hiện lúc {alert_time:.1f}s."
        elif alert_type == insufficient_label:
            for row in matching_traces:
                target = row.action if row.action in statuses else row.expected_action_before
                if target in statuses and statuses[target] == "Chưa thực hiện":
                    statuses[target] = "Không đủ quan sát"
                    details[target] = f"Không đủ quan sát lúc {alert_time:.1f}s."

    # Nếu đang nằm trong một đoạn bước hợp lệ tại đúng time_s và chưa bị gắn lỗi -> Đang thực hiện.
    if active_action_now in statuses and statuses[active_action_now] == "Chưa thực hiện":
        statuses[active_action_now] = "Đang thực hiện"

    checklist: list[SOPStepStatus] = []
    for idx, action in enumerate(config.steps, start=1):
        step_id, step_name = step_meta.get(action, (f"S{idx}", action))
        checklist.append(
            SOPStepStatus(
                step_id=step_id,
                step_name=step_name,
                action=action,
                status=statuses[action],
                detail=details[action],
            )
        )
    return checklist


def _safe_div(numerator: float, denominator: float) -> float | None:
    return (numerator / denominator) if denominator > 0 else None


def evaluate_dataset(
    video_ids: list[str],
    alerts: list[Alert],
    errors_frame: pd.DataFrame | None,
    metadata_by_video: Mapping[str, Any],
    config: FSMConfig,
    raw_config: Mapping[str, Any],
    tolerance_s: float = 0.0,
) -> DatasetEvaluation | None:
    """Tính toàn bộ chỉ số Mốc 4 trên tập video đang chọn.

    Chỉ tính trên các video có đủ thông tin đáp án chuẩn (có mặt trong `errors.csv`
    hoặc có mặt trong `metadata.csv` để xác nhận là video NORMAL không có lỗi).
    """
    if errors_frame is None or "video_id" not in errors_frame.columns:
        return None

    configured_codes = raw_config.get("error_codes", {})
    insufficient_label = config.alert_types["insufficient_observation"]
    workflow_categories = [
        config.alert_types["skipped_step"],
        config.alert_types["wrong_order"],
        config.alert_types["step_timeout"],
    ]

    alerts_by_video: dict[str, list[Alert]] = {}
    for alert in alerts:
        alerts_by_video.setdefault(alert[3], []).append(alert)

    errors_clean = errors_frame.copy()
    errors_clean["video_id"] = errors_clean["video_id"].astype(str).str.strip()
    errors_by_video = {
        vid: group.reset_index(drop=True)
        for vid, group in errors_clean.groupby("video_id")
    }

    cat_counts: dict[str, dict[str, int]] = {
        label: {"tp": 0, "fp": 0, "fn": 0} for label in workflow_categories
    }
    code_stats: dict[str, dict[str, Any]] = {}

    evaluated_videos = 0
    normal_video_count = 0
    normal_videos_with_false_alarm = 0
    false_alarms_on_normal_count = 0
    insufficient_obs_alerts_count = 0
    unsupported_gt_count = 0
    all_latencies: list[float] = []
    per_video_rows: list[dict[str, Any]] = []

    for vid in sorted(set(video_ids)):
        vid_errors = errors_by_video.get(vid)
        has_metadata = vid in metadata_by_video
        if vid_errors is None and not has_metadata:
            continue

        evaluated_videos += 1
        vid_alerts = alerts_by_video.get(vid, [])
        workflow_alerts = [a for a in vid_alerts if a[0] != insufficient_label]
        insuff_alerts = [a for a in vid_alerts if a[0] == insufficient_label]
        insufficient_obs_alerts_count += len(insuff_alerts)

        if vid_errors is None or vid_errors.empty:
            normal_video_count += 1
            fp_here = len(workflow_alerts)
            if fp_here > 0:
                normal_videos_with_false_alarm += 1
                false_alarms_on_normal_count += fp_here
                for alert in workflow_alerts:
                    if alert[0] in cat_counts:
                        cat_counts[alert[0]]["fp"] += 1
            per_video_rows.append(
                {
                    "video_id": vid,
                    "Nhóm": "NORMAL",
                    "Lỗi chuẩn (có luật)": 0,
                    "TP": 0,
                    "FN": 0,
                    "FP": fp_here,
                    "Không đủ quan sát": len(insuff_alerts),
                }
            )
            continue

        # Khớp 1-1 giữa từng lỗi chuẩn có luật FSM và cảnh báo quy trình cùng loại trong khoảng lỗi.
        used_alert_indices: set[int] = set()
        vid_tp = 0
        vid_fn = 0
        vid_supported_gt = 0

        for _, err_row in vid_errors.iterrows():
            code = str(err_row.get("error_type", "")).strip() or "UNKNOWN"
            rule = configured_codes.get(code)
            category_key = rule.get("category") if isinstance(rule, dict) else None
            expected_label = config.alert_types.get(category_key) if category_key else None

            stat = code_stats.setdefault(
                code,
                {
                    "expected_label": expected_label or "Chưa có luật FSM",
                    "gt": 0,
                    "tp": 0,
                    "fn": 0,
                    "latencies": [],
                },
            )
            stat["gt"] += 1

            if expected_label is None:
                unsupported_gt_count += 1
                continue

            vid_supported_gt += 1
            ev_start = _optional_float(err_row.get("event_start"))
            ev_end = _optional_float(err_row.get("event_end"))
            earliest = _optional_float(err_row.get("earliest_detectable_time"))

            matched_idx: int | None = None
            if ev_start is not None and ev_end is not None:
                for idx, alert in enumerate(workflow_alerts):
                    if idx in used_alert_indices:
                        continue
                    if alert[0] == expected_label and (
                        ev_start - tolerance_s <= alert[1] <= ev_end + tolerance_s
                    ):
                        matched_idx = idx
                        break

            if matched_idx is not None:
                used_alert_indices.add(matched_idx)
                matched_time = workflow_alerts[matched_idx][1]
                cat_counts[expected_label]["tp"] += 1
                stat["tp"] += 1
                vid_tp += 1
                if earliest is not None:
                    latency = matched_time - earliest
                    stat["latencies"].append(latency)
                    all_latencies.append(latency)
            else:
                cat_counts[expected_label]["fn"] += 1
                stat["fn"] += 1
                vid_fn += 1

        vid_fp = 0
        for idx, alert in enumerate(workflow_alerts):
            if idx not in used_alert_indices:
                vid_fp += 1
                if alert[0] in cat_counts:
                    cat_counts[alert[0]]["fp"] += 1

        per_video_rows.append(
            {
                "video_id": vid,
                "Nhóm": "ERROR",
                "Lỗi chuẩn (có luật)": vid_supported_gt,
                "TP": vid_tp,
                "FN": vid_fn,
                "FP": vid_fp,
                "Không đủ quan sát": len(insuff_alerts),
            }
        )

    if evaluated_videos == 0:
        return None

    # Bảng 1: Precision / Recall / F1 theo từng loại cảnh báo quy trình + Micro/Macro.
    cat_rows: list[dict[str, Any]] = []
    macro_p: list[float] = []
    macro_r: list[float] = []
    macro_f1: list[float] = []
    total_tp = total_fp = total_fn = 0

    for label in workflow_categories:
        tp = cat_counts[label]["tp"]
        fp = cat_counts[label]["fp"]
        fn = cat_counts[label]["fn"]
        total_tp += tp
        total_fp += fp
        total_fn += fn
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = (
            (2.0 * prec * rec / (prec + rec))
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else (0.0 if (tp + fp + fn) > 0 else None)
        )
        if tp + fp + fn > 0:
            macro_p.append(prec or 0.0)
            macro_r.append(rec or 0.0)
            macro_f1.append(f1 or 0.0)
        cat_rows.append(
            {
                "Loại cảnh báo": label,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "Precision": round(prec, 3) if prec is not None else None,
                "Recall": round(rec, 3) if rec is not None else None,
                "F1": round(f1, 3) if f1 is not None else None,
            }
        )

    micro_p = _safe_div(total_tp, total_tp + total_fp)
    micro_r = _safe_div(total_tp, total_tp + total_fn)
    micro_f1 = (
        (2.0 * micro_p * micro_r / (micro_p + micro_r))
        if (micro_p is not None and micro_r is not None and (micro_p + micro_r) > 0)
        else (0.0 if (total_tp + total_fp + total_fn) > 0 else None)
    )
    cat_rows.append(
        {
            "Loại cảnh báo": "Tổng hợp (Micro)",
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "Precision": round(micro_p, 3) if micro_p is not None else None,
            "Recall": round(micro_r, 3) if micro_r is not None else None,
            "F1": round(micro_f1, 3) if micro_f1 is not None else None,
        }
    )
    cat_rows.append(
        {
            "Loại cảnh báo": "Trung bình (Macro)",
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "Precision": round(sum(macro_p) / len(macro_p), 3) if macro_p else None,
            "Recall": round(sum(macro_r) / len(macro_r), 3) if macro_r else None,
            "F1": round(sum(macro_f1) / len(macro_f1), 3) if macro_f1 else None,
        }
    )

    # Bảng 2: Độ phủ & độ trễ trung bình theo từng mã lỗi chuẩn (E01, E02, E03, E04, E08...).
    code_rows: list[dict[str, Any]] = []
    for code in sorted(code_stats):
        st_item = code_stats[code]
        has_rule = st_item["expected_label"] != "Chưa có luật FSM"
        recall = _safe_div(st_item["tp"], st_item["tp"] + st_item["fn"]) if has_rule else None
        lats = st_item["latencies"]
        code_rows.append(
            {
                "Mã lỗi": code,
                "Loại cảnh báo FSM": st_item["expected_label"],
                "Số lỗi chuẩn": st_item["gt"],
                "Bắt đúng (TP)": st_item["tp"] if has_rule else None,
                "Bỏ sót (FN)": st_item["fn"] if has_rule else None,
                "Recall": round(recall, 3) if recall is not None else None,
                "Độ trễ TB (giây)": round(sum(lats) / len(lats), 2) if lats else None,
            }
        )

    far = _safe_div(normal_videos_with_false_alarm, normal_video_count)
    mean_lat = (sum(all_latencies) / len(all_latencies)) if all_latencies else None
    mean_abs_lat = (
        (sum(abs(val) for val in all_latencies) / len(all_latencies))
        if all_latencies
        else None
    )

    return DatasetEvaluation(
        evaluated_videos=evaluated_videos,
        category_metrics_df=pd.DataFrame(cat_rows),
        error_code_metrics_df=pd.DataFrame(code_rows),
        per_video_summary_df=pd.DataFrame(per_video_rows),
        normal_video_count=normal_video_count,
        normal_videos_with_false_alarm=normal_videos_with_false_alarm,
        false_alarm_rate=far,
        false_alarms_on_normal_count=false_alarms_on_normal_count,
        insufficient_obs_alerts_count=insufficient_obs_alerts_count,
        mean_latency_s=round(mean_lat, 2) if mean_lat is not None else None,
        mean_abs_latency_s=round(mean_abs_lat, 2) if mean_abs_lat is not None else None,
        matched_latency_count=len(all_latencies),
        unsupported_gt_count=unsupported_gt_count,
    )
