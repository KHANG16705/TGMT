"""Pure Python finite-state workflow monitor.

The module has no UI or third-party dependencies. Workflow labels and all
thresholds are supplied through ``FSMConfig`` so the transition engine does
not hard-code project-specific actions.

``run_fsm`` returns alerts as:
    (alert_type, time_seconds, observation_status, video_id)

``run_fsm_with_trace`` also returns the state before and after each segment.

``wrong_order_pairs`` contains pairs of ``(observed_action, expected_action)``.
For example, placing gauze before wound wiping is represented as
``("placing_gauze", "wiping_wound")``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
from typing import Iterable, Mapping, TypeAlias

Segment: TypeAlias = tuple[str, float, float, str, float | None, str | float | None]
Alert: TypeAlias = tuple[str, float, str, str]


@dataclass(frozen=True)
class FSMTrace:
    """Observed FSM state around one input segment."""

    video_id: str
    start_s: float
    end_s: float
    action: str
    expected_action_before: str | None
    expected_action_after: str | None
    observation_status: str
    sufficient_observation: bool
    sequence_uncertain: bool


ALERT_TYPE_KEYS = (
    "skipped_step",
    "wrong_order",
    "step_timeout",
    "insufficient_observation",
)


@dataclass(frozen=True)
class FSMConfig:
    """Project-specific rules consumed by :func:`run_fsm`.

    ``steps`` is the ordered tuple of required action labels.
    ``ignored_actions`` and ``auxiliary_actions`` never advance the FSM.
    ``confidence_threshold_by_action`` stores thresholds supplied by the model
    owner. A missing threshold means confidence is not used for that action.
    ``insufficient_quality_values`` lists quality values explicitly defined by
    the project as insufficient; values such as ``partial`` are not assumed to
    be insufficient unless included here.
    ``timeout_seconds_by_action`` maps the currently expected action to its
    allowed time in that state.
    """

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

        unknown_expected_actions = (
            set(self.tolerated_actions_by_expected_action) - set(self.steps)
        )
        if unknown_expected_actions:
            raise ValueError(
                "tolerated_actions_by_expected_action keys must refer to steps; "
                "unknown: " + ", ".join(sorted(unknown_expected_actions))
            )
        known_actions = set(self.steps) | set(self.ignored_actions) | set(
            self.auxiliary_actions
        )
        for expected_action, tolerated_actions in (
            self.tolerated_actions_by_expected_action.items()
        ):
            if any(
                not isinstance(action, str) or not action
                for action in tolerated_actions
            ):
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
    """Load the FSM rules from a JSON file. Defaults to sibling fsm_config.json."""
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

    try:
        return FSMConfig(
            steps=steps,
            alert_types=raw["alert_types"],
            ignored_actions=frozenset(actions.get("ignored", [])),
            auxiliary_actions=frozenset(actions.get("auxiliary", [])),
            wrong_order_pairs=wrong_order_pairs,
            tolerated_actions_by_expected_action=tolerated_actions,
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
    """Return (is_sufficient, observation_status) for one segment."""
    reasons: list[str] = []
    quality_key = _normalise_quality(quality)
    insufficient_values = {value.strip().casefold() for value in config.insufficient_quality_values}

    if quality_key is not None and quality_key in insufficient_values:
        reasons.append(f"quality={quality}")
    elif (
        isinstance(quality, (int, float))
        and not isinstance(quality, bool)
        and config.numeric_quality_minimum is not None
        and quality < config.numeric_quality_minimum
    ):
        reasons.append("quality_below_threshold")

    threshold = config.confidence_threshold_by_action.get(action)
    if threshold is not None and (confidence is None or confidence < threshold):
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
    if confidence is not None and (
        not isfinite(confidence) or not 0 <= confidence <= 1
    ):
        raise ValueError("confidence must be None or a number between 0 and 1.")
    if quality is not None and not isinstance(quality, (str, int, float)):
        raise ValueError("quality must be None, a string, or a number.")
    if isinstance(quality, float) and not isfinite(quality):
        raise ValueError("Numeric quality must be finite.")
    return video_id, float(start_s), float(end_s), action, confidence, quality


def _process_fsm(
    segments: Iterable[Segment], config: FSMConfig | None = None
) -> tuple[list[Alert], list[FSMTrace]]:
    """Process action segments independently and record their state trace.

    Behavior:
    - A sufficiently observed expected action advances the ordered workflow.
    - A jump over an expected action emits ``Bỏ bước`` and resumes after the
      observed action, preventing repeated alerts for the same jump.
    - A configured wrong-order pair emits ``Sai thứ tự`` and leaves the
      expected step unchanged, allowing a later correct attempt to advance.
    - An action from an earlier step after progression emits ``Sai thứ tự``,
      unless the current sequence is uncertain or the action is tolerated in
      the expected state.
    - Insufficient quality/confidence emits one alert per contiguous uncertain
      run and does not advance the workflow. A later clear action re-syncs the
      sequence without asserting a skip across that uncertain interval.
    - A timeout emits once per activation of the expected step. Time spent in
      insufficient-observation segments is paused by default.

    The alert timestamp for action-based alerts is the segment's ``start_s``.
    Timeout alerts are timestamped at the configured deadline.
    """
    if config is None:
        config = load_config()

    grouped: dict[str, list[Segment]] = {}
    for raw in segments:
        segment = _validate_segment(raw)
        video_id = segment[0]
        grouped.setdefault(video_id, []).append(segment)

    alerts: list[Alert] = []
    traces: list[FSMTrace] = []
    action_index = {action: index for index, action in enumerate(config.steps)}
    wrong_order_pairs = set(config.wrong_order_pairs)

    for video_id in sorted(grouped):
        rows = sorted(grouped[video_id], key=lambda row: (row[1], row[2]))
        if not rows:
            continue

        next_step_index = 0
        step_entered_at = rows[0][1]
        paused_seconds = 0.0
        timed_out_for_activation = False
        in_uncertain_run = False
        sequence_uncertain = False
        last_observation_status = "unknown"

        def check_timeout(at_s: float) -> None:
            nonlocal timed_out_for_activation
            if next_step_index >= len(config.steps) or timed_out_for_activation:
                return
            expected_action = config.steps[next_step_index]
            timeout = config.timeout_seconds_by_action.get(expected_action)
            if timeout is None:
                return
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
            # Once all required steps have been seen, later labels cannot create
            # workflow or observation alerts for this video.
            if next_step_index >= len(config.steps):
                break

            expected_before = config.steps[next_step_index]

            sufficient, observation_status = _observation_check(
                action, confidence, quality, config
            )

            # A deadline already exceeded before this segment remains a timeout,
            # even if this new segment is not observable.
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
                if config.pause_timeout_during_insufficient_observation:
                    paused_seconds += end_s - start_s
                record_trace(
                    start_s,
                    end_s,
                    action,
                    expected_before,
                    observation_status,
                    sufficient,
                )
                continue

            in_uncertain_run = False

            if action in config.ignored_actions or action in config.auxiliary_actions:
                record_trace(
                    start_s,
                    end_s,
                    action,
                    expected_before,
                    observation_status,
                    sufficient,
                )
                continue

            # Some labels can be valid side actions only in a particular state.
            # For this workflow, hand rubbing may occur while awaiting glove
            # removal; it must not be mistaken for the first workflow step.
            expected_action = config.steps[next_step_index]
            if action in config.tolerated_actions_by_expected_action.get(
                expected_action, frozenset()
            ):
                record_trace(
                    start_s,
                    end_s,
                    action,
                    expected_before,
                    observation_status,
                    sufficient,
                )
                continue

            if action not in action_index:
                raise ValueError(
                    f"Action {action!r} in video {video_id!r} is not configured "
                    "as a workflow step, ignored action, auxiliary action, or "
                    "state-tolerated action."
                )

            observed_index = action_index[action]
            if observed_index == next_step_index:
                next_step_index += 1
                step_entered_at = end_s
                paused_seconds = 0.0
                timed_out_for_activation = False
                sequence_uncertain = False
                record_trace(
                    start_s,
                    end_s,
                    action,
                    expected_before,
                    observation_status,
                    sufficient,
                )
                continue

            # An uncertain interval may have hidden the expected step. Re-sync
            # to a later clearly observed action without declaring a skip or an
            # order violation based on incomplete evidence.
            if sequence_uncertain:
                if observed_index > next_step_index:
                    next_step_index = observed_index + 1
                    step_entered_at = end_s
                    paused_seconds = 0.0
                    timed_out_for_activation = False
                    sequence_uncertain = False
                record_trace(
                    start_s,
                    end_s,
                    action,
                    expected_before,
                    observation_status,
                    sufficient,
                )
                continue

            if (action, expected_action) in wrong_order_pairs:
                alerts.append(
                    (
                        config.alert_types["wrong_order"],
                        start_s,
                        observation_status,
                        video_id,
                    )
                )
                record_trace(
                    start_s,
                    end_s,
                    action,
                    expected_before,
                    observation_status,
                    sufficient,
                )
                continue

            if observed_index > next_step_index:
                alerts.append((config.alert_types["skipped_step"], start_s, observation_status, video_id))
                # The observed action is accepted as the new progress point;
                # the skipped step remains recorded by the alert.
                next_step_index = observed_index + 1
                step_entered_at = end_s
                paused_seconds = 0.0
                timed_out_for_activation = False
                record_trace(
                    start_s,
                    end_s,
                    action,
                    expected_before,
                    observation_status,
                    sufficient,
                )
                continue

            alerts.append((config.alert_types["wrong_order"], start_s, observation_status, video_id))
            record_trace(
                start_s,
                end_s,
                action,
                expected_before,
                observation_status,
                sufficient,
            )

        if rows:
            check_timeout(max(row[2] for row in rows))

    return sorted(alerts, key=lambda alert: (alert[3], alert[1], alert[0])), traces


def run_fsm(segments: Iterable[Segment], config: FSMConfig | None = None) -> list[Alert]:
    """Process action segments and return alerts (existing API)."""
    alerts, _ = _process_fsm(segments, config)
    return alerts


def run_fsm_with_trace(
    segments: Iterable[Segment], config: FSMConfig | None = None
) -> tuple[list[Alert], list[FSMTrace]]:
    """Return FSM alerts and a per-segment state trace for interactive views."""
    return _process_fsm(segments, config)
