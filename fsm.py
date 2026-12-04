"""Máy trạng thái hữu hạn (FSM) thuần Python để giám sát trình tự quy trình thay băng.

Mô-đun không phụ thuộc giao diện hay thư viện bên thứ ba. Mọi nhãn bước, ngưỡng
confidence, ngưỡng thời gian và luật sai thứ tự đều đọc từ ``FSMConfig`` /
``fsm_config.json``.

API tương thích ngược:
- ``run_fsm(segments, config)`` trả về danh sách cảnh báo dạng:
  ``(alert_type, time_seconds, observation_status, video_id)``
- ``run_fsm_with_trace(segments, config)`` trả về thêm lịch sử trạng thái theo từng đoạn.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
from typing import Iterable, Mapping, TypeAlias


Segment: TypeAlias = tuple[str, float, float, str, float | None, str | float | None]
Alert: TypeAlias = tuple[str, float, str, str]

ALERT_TYPE_KEYS = (
    "skipped_step",
    "wrong_order",
    "step_timeout",
    "insufficient_observation",
)


@dataclass(frozen=True)
class FSMTrace:
    """Trạng thái FSM ghi nhận trước và sau khi xử lý một đoạn hành động."""

    video_id: str
    start_s: float
    end_s: float
    action: str
    expected_action_before: str | None
    expected_action_after: str | None
    observation_status: str
    sufficient_observation: bool
    sequence_uncertain: bool


@dataclass
class _PendingWrongOrder:
    """Lưu tạm thao tác làm sớm (ví dụ đặt gạc trước khi lau) để phân biệt E03 và E04.

    - Nếu sau đó người thực hiện quay lại làm bước đang chờ (wiping_wound) -> E04 (Sai thứ tự).
    - Nếu người thực hiện đi thẳng sang bước kế tiếp (taping/doffing_gloves) hoặc hết video
      mà không quay lại lau -> E03 (Bỏ bước).
    """

    observed_action: str
    observed_index: int
    expected_action: str
    start_s: float
    end_s: float
    observation_status: str
    paused_since_pending: float = 0.0
    had_uncertain_since_pending: bool = False


@dataclass(frozen=True)
class FSMConfig:
    """Tập luật quy trình do ``run_fsm`` và ``run_fsm_with_trace`` sử dụng."""

    steps: tuple[str, ...]
    alert_types: Mapping[str, str]
    ignored_actions: frozenset[str] = frozenset()
    auxiliary_actions: frozenset[str] = frozenset()
    wrong_order_pairs: frozenset[tuple[str, str]] = frozenset()
    confidence_threshold_by_action: Mapping[str, float] = field(default_factory=dict)
    insufficient_quality_values: frozenset[str] = frozenset()
    numeric_quality_minimum: float | None = None
    timeout_seconds_by_action: Mapping[str, float] = field(default_factory=dict)
    pause_timeout_during_insufficient_observation: bool = True
    tolerated_actions_by_expected_action: Mapping[str, frozenset[str]] = field(
        default_factory=dict
    )
    repeatable_steps: frozenset[str] = frozenset()
    require_confidence: bool = False
    ignore_uncertain_on_non_step_actions: bool = True

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("FSMConfig.steps must contain at least one action.")
        if any(not isinstance(step, str) or not step for step in self.steps):
            raise ValueError("Every step action must be a non-empty string.")
        if len(set(self.steps)) != len(self.steps):
            raise ValueError("FSMConfig.steps must not contain duplicate actions.")

        missing_alert_types = set(ALERT_TYPE_KEYS) - set(self.alert_types)
        if missing_alert_types:
            raise ValueError(
                "Missing alert type labels: " + ", ".join(sorted(missing_alert_types))
            )
        if any(not isinstance(value, str) or not value for value in self.alert_types.values()):
            raise ValueError("Alert type labels must be non-empty strings.")

        for action, threshold in self.confidence_threshold_by_action.items():
            if not isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(
                    f"Confidence threshold for {action!r} must be between 0 and 1."
                )
        for action, timeout in self.timeout_seconds_by_action.items():
            if not isfinite(timeout) or timeout <= 0:
                raise ValueError(
                    f"Timeout for {action!r} must be a positive number of seconds."
                )
        if self.numeric_quality_minimum is not None and not isfinite(
            self.numeric_quality_minimum
        ):
            raise ValueError("numeric_quality_minimum must be finite or None.")

        unknown_pairs = {
            action
            for pair in self.wrong_order_pairs
            for action in pair
            if action not in self.steps
        }
        if unknown_pairs:
            raise ValueError(
                "wrong_order_pairs must refer to actions in steps; unknown: "
                + ", ".join(sorted(unknown_pairs))
            )

        unknown_repeatables = set(self.repeatable_steps) - set(self.steps)
        if unknown_repeatables:
            raise ValueError(
                "repeatable_steps must refer to actions in steps; unknown: "
                + ", ".join(sorted(unknown_repeatables))
            )

        unknown_expected_actions = (
            set(self.tolerated_actions_by_expected_action) - set(self.steps)
        )
        if unknown_expected_actions:
            raise ValueError(
                "tolerated_actions_by_expected_action keys must refer to steps; "
                "unknown: " + ", ".join(sorted(unknown_expected_actions))
            )
        known_actions = (
            set(self.steps) | set(self.ignored_actions) | set(self.auxiliary_actions)
        )
        for expected_action, tolerated_actions in (
            self.tolerated_actions_by_expected_action.items()
        ):
            if any(not isinstance(action, str) or not action for action in tolerated_actions):
                raise ValueError(
                    f"Tolerated actions for {expected_action!r} must be non-empty strings."
                )
            unknown_actions = set(tolerated_actions) - known_actions
            if unknown_actions:
                raise ValueError(
                    f"Tolerated actions for {expected_action!r} are not declared: "
                    + ", ".join(sorted(unknown_actions))
                )


def load_config(path: str | Path | None = None) -> FSMConfig:
    """Đọc cấu hình luật FSM từ tệp JSON (mặc định là fsm_config.json cùng thư mục)."""
    config_path = Path(path) if path is not None else Path(__file__).with_name("fsm_config.json")
    with config_path.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)

    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("Unsupported or missing FSM config schema_version.")

    workflow = raw.get("workflow", {})
    actions = raw.get("actions", {})
    observation = raw.get("observation", {})
    timeouts = raw.get("timeouts", {})

    steps_raw = workflow.get("steps")
    if not isinstance(steps_raw, list):
        raise ValueError("fsm_config.json must define workflow.steps as a list.")
    try:
        steps = tuple(step["action"] for step in steps_raw)
    except (TypeError, KeyError) as exc:
        raise ValueError("Each workflow step must contain an action label.") from exc

    pairs_raw = raw.get("wrong_order_pairs", [])
    if not isinstance(pairs_raw, list):
        raise ValueError("wrong_order_pairs must be a list.")
    try:
        wrong_order_pairs = frozenset(
            (pair["observed_action"], pair["expected_action"]) for pair in pairs_raw
        )
    except (TypeError, KeyError) as exc:
        raise ValueError(
            "Each wrong_order_pairs item must define observed_action and expected_action."
        ) from exc

    tolerated_raw = workflow.get("tolerated_actions_by_expected_action", {})
    if not isinstance(tolerated_raw, dict):
        raise ValueError(
            "workflow.tolerated_actions_by_expected_action must be an object."
        )
    tolerated_actions: dict[str, frozenset[str]] = {}
    for expected_action, labels in tolerated_raw.items():
        if (
            not isinstance(expected_action, str)
            or not expected_action
            or not isinstance(labels, list)
            or any(not isinstance(label, str) or not label for label in labels)
        ):
            raise ValueError(
                "Each tolerated action rule must map a workflow action to an "
                "array of non-empty action labels."
            )
        tolerated_actions[expected_action] = frozenset(labels)

    repeatable_raw = workflow.get("repeatable_steps", [])
    if not isinstance(repeatable_raw, list) or any(
        not isinstance(item, str) or not item for item in repeatable_raw
    ):
        raise ValueError("workflow.repeatable_steps must be a list of non-empty strings.")

    try:
        return FSMConfig(
            steps=steps,
            alert_types=raw["alert_types"],
            ignored_actions=frozenset(actions.get("ignored", [])),
            auxiliary_actions=frozenset(actions.get("auxiliary", [])),
            wrong_order_pairs=wrong_order_pairs,
            tolerated_actions_by_expected_action=tolerated_actions,
            repeatable_steps=frozenset(repeatable_raw),
            confidence_threshold_by_action=observation.get(
                "confidence_threshold_by_action", {}
            ),
            insufficient_quality_values=frozenset(
                observation.get("insufficient_quality_values", [])
            ),
            numeric_quality_minimum=observation.get("numeric_quality_minimum"),
            timeout_seconds_by_action=timeouts.get("seconds_by_action", {}),
            pause_timeout_during_insufficient_observation=observation.get(
                "pause_timeout_during_insufficient_observation", True
            ),
            require_confidence=bool(observation.get("require_confidence", False)),
            ignore_uncertain_on_non_step_actions=bool(
                observation.get("ignore_uncertain_on_non_step_actions", True)
            ),
        )
    except KeyError as exc:
        raise ValueError(f"Missing required FSM config key: {exc.args[0]}") from exc


def _normalise_quality(value: str | float | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip().casefold()
    return None


def _observation_check(
    action: str,
    confidence: float | None,
    quality: str | float | None,
    config: FSMConfig,
) -> tuple[bool, str]:
    """Kiểm tra một đoạn hành động có đủ chất lượng quan sát để suy luận hay không."""
    reasons: list[str] = []
    quality_key = _normalise_quality(quality)
    insufficient_values = {
        value.strip().casefold() for value in config.insufficient_quality_values
    }
    is_non_step = action in config.ignored_actions or action in config.auxiliary_actions

    # Với nền (background) và thao tác phụ (disposing_materials), MS-TCN thường có
    # confidence thấp ("uncertain") dù video hoàn toàn rõ. Chỉ coi là thiếu quan sát
    # khi bị khuất thực sự (quality="partial") hoặc thiếu chất lượng số.
    if quality_key is not None and quality_key in insufficient_values:
        if not (
            config.ignore_uncertain_on_non_step_actions
            and is_non_step
            and quality_key == "uncertain"
        ):
            reasons.append(f"quality={quality}")
    elif (
        isinstance(quality, (int, float))
        and not isinstance(quality, bool)
        and config.numeric_quality_minimum is not None
        and quality < config.numeric_quality_minimum
    ):
        reasons.append("quality_below_threshold")

    threshold = config.confidence_threshold_by_action.get(action)
    if threshold is not None and not (config.ignore_uncertain_on_non_step_actions and is_non_step):
        # Chỉ kiểm tra ngưỡng confidence khi nguồn dữ liệu có cột confidence (ví dụ predictions.csv),
        # để nhãn thủ công (actions.csv không có cột confidence) vẫn chạy đúng với cùng fsm_config.json.
        if confidence is None:
            if config.require_confidence:
                reasons.append("confidence_below_threshold")
        elif confidence < threshold:
            reasons.append("confidence_below_threshold")

    if reasons:
        return False, ";".join(reasons)
    return True, str(quality) if quality is not None else "unknown"


def _validate_segment(raw: Segment) -> Segment:
    if len(raw) != 6:
        raise ValueError("Each segment must have 6 fields.")
    video_id, start_s, end_s, action, confidence, quality = raw
    if not isinstance(video_id, str) or not video_id:
        raise ValueError("video_id must be a non-empty string.")
    if not isinstance(action, str) or not action:
        raise ValueError("action must be a non-empty string.")
    if not isfinite(start_s) or not isfinite(end_s) or start_s < 0 or end_s < start_s:
        raise ValueError(f"Invalid segment interval for {video_id!r}: {start_s}, {end_s}.")
    if confidence is not None and (not isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError("confidence must be None or a number between 0 and 1.")
    if quality is not None and not isinstance(quality, (str, int, float)):
        raise ValueError("quality must be None, a string, or a number.")
    if isinstance(quality, float) and not isfinite(quality):
        raise ValueError("Numeric quality must be finite.")
    return video_id, float(start_s), float(end_s), action, confidence, quality


def _process_video(
    video_id: str,
    rows: list[Segment],
    config: FSMConfig,
    action_index: dict[str, int],
    wrong_order_pairs: set[tuple[str, str]],
    finalize: bool = True,
) -> tuple[list[Alert], list[FSMTrace]]:
    """Chạy máy trạng thái cho một video duy nhất và trả về (cảnh báo, vết trạng thái)."""
    alerts: list[Alert] = []
    traces: list[FSMTrace] = []

    next_step_index = 0
    step_entered_at = rows[0][1]
    paused_seconds = 0.0
    timed_out_for_activation = False
    in_uncertain_run = False
    sequence_uncertain = False
    last_observation_status = "unknown"
    pending_wrong_order: _PendingWrongOrder | None = None

    def reset_step_timer(entered_at: float) -> None:
        nonlocal step_entered_at, paused_seconds, timed_out_for_activation
        step_entered_at = entered_at
        paused_seconds = 0.0
        timed_out_for_activation = False

    def check_timeout(at_s: float) -> None:
        nonlocal timed_out_for_activation
        if next_step_index >= len(config.steps) or timed_out_for_activation:
            return
        expected_action = config.steps[next_step_index]
        timeout = config.timeout_seconds_by_action.get(expected_action)
        if timeout is None:
            return
        # Trừ tổng thời gian tạm dừng (khi bị khuất/uncertain hoặc thao tác phụ) trước khi so ngưỡng.
        elapsed = at_s - step_entered_at - paused_seconds
        if elapsed > timeout:
            alerts.append(
                (
                    config.alert_types["step_timeout"],
                    step_entered_at + timeout + paused_seconds,
                    last_observation_status,
                    video_id,
                )
            )
            timed_out_for_activation = True

    def record_trace(
        start_s: float,
        end_s: float,
        action: str,
        expected_before: str | None,
        observation_status: str,
        sufficient: bool,
    ) -> None:
        expected_after = (
            config.steps[next_step_index]
            if next_step_index < len(config.steps)
            else None
        )
        traces.append(
            FSMTrace(
                video_id=video_id,
                start_s=start_s,
                end_s=end_s,
                action=action,
                expected_action_before=expected_before,
                expected_action_after=expected_after,
                observation_status=observation_status,
                sufficient_observation=sufficient,
                sequence_uncertain=sequence_uncertain,
            )
        )

    for _, start_s, end_s, action, confidence, quality in rows:
        # Khi bước cuối cùng (S6: doffing_gloves) đã hoàn tất, không phát thêm cảnh báo cho đoạn sau.
        if next_step_index >= len(config.steps):
            break

        expected_before = config.steps[next_step_index]
        sufficient, observation_status = _observation_check(
            action, confidence, quality, config
        )

        # Kiểm tra quá thời gian ở mốc bắt đầu đoạn mới trước khi xử lý đoạn này.
        check_timeout(start_s)
        last_observation_status = observation_status

        if not sufficient:
            sequence_uncertain = True
            if not in_uncertain_run:
                alerts.append(
                    (
                        config.alert_types["insufficient_observation"],
                        start_s,
                        observation_status,
                        video_id,
                    )
                )
            in_uncertain_run = True
            # Tạm dừng đồng hồ timeout trong lúc khung hình bị khuất hoặc độ tin cậy thấp
            # để tránh đổ lỗi "Quá thời gian" khi hệ thống không quan sát rõ.
            if config.pause_timeout_during_insufficient_observation:
                paused_seconds += end_s - start_s
                if pending_wrong_order is not None:
                    pending_wrong_order.paused_since_pending += end_s - start_s
            if pending_wrong_order is not None:
                pending_wrong_order.had_uncertain_since_pending = True
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        in_uncertain_run = False

        if action in config.ignored_actions:
            # Nếu đoạn nền (background) có quality='uncertain', không chặn suy luận bỏ bước
            # nhưng vẫn tạm dừng đồng hồ timeout vì mô hình không chắc người thao tác đang đứng yên.
            quality_key = _normalise_quality(quality)
            insufficient_values = {
                value.strip().casefold() for value in config.insufficient_quality_values
            }
            if (
                config.pause_timeout_during_insufficient_observation
                and quality_key is not None
                and quality_key in insufficient_values
            ):
                paused_seconds += end_s - start_s
                if pending_wrong_order is not None:
                    pending_wrong_order.paused_since_pending += end_s - start_s
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        if action in config.auxiliary_actions:
            # Hành động phụ hợp lệ (như vứt bông sau khi lau) là thao tác đang tiến hành,
            # không tính vào thời gian chờ rỗi giữa hai bước liên tiếp.
            paused_seconds += end_s - start_s
            if pending_wrong_order is not None:
                pending_wrong_order.paused_since_pending += end_s - start_s
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        expected_action = config.steps[next_step_index]
        if action in config.tolerated_actions_by_expected_action.get(
            expected_action, frozenset()
        ):
            paused_seconds += end_s - start_s
            if pending_wrong_order is not None:
                pending_wrong_order.paused_since_pending += end_s - start_s
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        if action not in action_index:
            raise ValueError(
                f"Action {action!r} in video {video_id!r} is not configured "
                "as a workflow step, ignored action, auxiliary action, or "
                "state-tolerated action."
            )

        observed_index = action_index[action]

        # Nếu trước đó đã thấy hành động làm sớm (vd placing_gauze khi đang chờ wiping_wound),
        # hành động rõ tiếp theo sẽ phân định rõ đó là E04 (Sai thứ tự) hay E03 (Bỏ bước).
        if pending_wrong_order is not None:
            if action == pending_wrong_order.observed_action:
                pending_wrong_order.end_s = end_s
                pending_wrong_order.paused_since_pending = 0.0
                paused_seconds += end_s - start_s
                record_trace(
                    start_s, end_s, action, expected_before, observation_status, sufficient
                )
                continue
            if action == pending_wrong_order.expected_action:
                # Người thực hiện đã quay lại làm bước đang chờ -> xác nhận E04 (Sai thứ tự).
                alerts.append(
                    (
                        config.alert_types["wrong_order"],
                        pending_wrong_order.start_s,
                        pending_wrong_order.observation_status,
                        video_id,
                    )
                )
                pending_wrong_order = None
                sequence_uncertain = False
            elif observed_index > pending_wrong_order.observed_index:
                # Đi tiếp sang bước sau mà không quay lại làm bước bị nhảy -> xác nhận E03 (Bỏ bước).
                alerts.append(
                    (
                        config.alert_types["skipped_step"],
                        pending_wrong_order.start_s,
                        pending_wrong_order.observation_status,
                        video_id,
                    )
                )
                next_step_index = pending_wrong_order.observed_index + 1
                reset_step_timer(pending_wrong_order.end_s)
                paused_seconds = pending_wrong_order.paused_since_pending
                sequence_uncertain = pending_wrong_order.had_uncertain_since_pending
                pending_wrong_order = None
                check_timeout(start_s)
            else:
                alerts.append(
                    (
                        config.alert_types["wrong_order"],
                        pending_wrong_order.start_s,
                        pending_wrong_order.observation_status,
                        video_id,
                    )
                )
                pending_wrong_order = None

        if next_step_index >= len(config.steps):
            break

        expected_action = config.steps[next_step_index]

        # 1) Khớp đúng bước đang mong đợi -> tiến sang bước kế tiếp.
        if observed_index == next_step_index:
            next_step_index += 1
            reset_step_timer(end_s)
            sequence_uncertain = False
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        # 2) Thao tác lặp hợp lệ ngay sau khi vừa làm bước đó (chỉnh gạc S4 hoặc dán nhiều miếng băng S5).
        if (
            next_step_index > 0
            and observed_index == next_step_index - 1
            and action in config.repeatable_steps
        ):
            reset_step_timer(end_s)
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        # 3) Sau đoạn không đủ quan sát, đồng bộ lại ở bước rõ tiếp theo thay vì suy diễn bỏ bước.
        if sequence_uncertain:
            if observed_index > next_step_index:
                next_step_index = observed_index + 1
                reset_step_timer(end_s)
                sequence_uncertain = False
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        # 4) Cặp sai thứ tự đã cấu hình (vd đặt gạc khi đang chờ lau): tạm ghi nhận để phân biệt E03/E04.
        if (action, expected_action) in wrong_order_pairs:
            pending_wrong_order = _PendingWrongOrder(
                observed_action=action,
                observed_index=observed_index,
                expected_action=expected_action,
                start_s=start_s,
                end_s=end_s,
                observation_status=observation_status,
            )
            paused_seconds += end_s - start_s
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        # 5) Nhảy cóc qua bước đang chờ -> phát cảnh báo Bỏ bước và cập nhật tiến độ.
        if observed_index > next_step_index:
            alerts.append(
                (
                    config.alert_types["skipped_step"],
                    start_s,
                    observation_status,
                    video_id,
                )
            )
            next_step_index = observed_index + 1
            reset_step_timer(end_s)
            record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)
            continue

        # 6) Quay ngược về một bước trước đó không nằm trong danh sách lặp hợp lệ -> Sai thứ tự.
        alerts.append(
            (
                config.alert_types["wrong_order"],
                start_s,
                observation_status,
                video_id,
            )
        )
        record_trace(start_s, end_s, action, expected_before, observation_status, sufficient)

    # Nếu hết video mà hành động làm sớm vẫn chưa có bước đang chờ quay lại -> xác nhận E03 (Bỏ bước).
    if finalize and pending_wrong_order is not None:
        alerts.append(
            (
                config.alert_types["skipped_step"],
                pending_wrong_order.start_s,
                pending_wrong_order.observation_status,
                video_id,
            )
        )
        next_step_index = pending_wrong_order.observed_index + 1
        reset_step_timer(pending_wrong_order.end_s)

    check_timeout(max(row[2] for row in rows))
    return alerts, traces


def _process_fsm(
    segments: Iterable[Segment], config: FSMConfig | None = None, *, finalize: bool = True
) -> tuple[list[Alert], list[FSMTrace]]:
    """Xử lý độc lập từng video và trả về toàn bộ cảnh báo kèm trace trạng thái."""
    if config is None:
        config = load_config()

    grouped: dict[str, list[Segment]] = {}
    for raw in segments:
        segment = _validate_segment(raw)
        grouped.setdefault(segment[0], []).append(segment)

    alerts: list[Alert] = []
    traces: list[FSMTrace] = []
    action_index = {action: index for index, action in enumerate(config.steps)}
    wrong_order_pairs = set(config.wrong_order_pairs)

    for video_id in sorted(grouped):
        rows = sorted(grouped[video_id], key=lambda row: (row[1], row[2]))
        if not rows:
            continue
        video_alerts, video_traces = _process_video(
            video_id, rows, config, action_index, wrong_order_pairs, finalize
        )
        alerts.extend(video_alerts)
        traces.extend(video_traces)

    return sorted(alerts, key=lambda alert: (alert[3], alert[1], alert[0])), traces


def run_fsm(segments: Iterable[Segment], config: FSMConfig | None = None) -> list[Alert]:
    """Chạy FSM và trả về danh sách cảnh báo (giữ nguyên API cho CLI hiện có)."""
    alerts, _ = _process_fsm(segments, config)
    return alerts


def run_fsm_with_trace(
    segments: Iterable[Segment], config: FSMConfig | None = None, *, finalize: bool = True
) -> tuple[list[Alert], list[FSMTrace]]:
    """Trả cảnh báo và trace; finalize=False khi video chưa kết thúc."""
    return _process_fsm(segments, config, finalize=finalize)
