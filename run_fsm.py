"""Command-line adapter for running the pure FSM module on a labeled CSV.

Run with: python3 run_fsm.py
Override paths with --input and --config when needed.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from fsm import load_config, run_fsm

PROJECT_DIR = Path(__file__).resolve().parent


def _parse_number(value: str | None, field_name: str, row_number: int, optional: bool = False) -> float | None:
    if value is None or not value.strip():
        if optional:
            return None
        raise ValueError(f"CSV row {row_number}: missing value for {field_name!r}.")
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(
            f"CSV row {row_number}: {field_name!r} must be numeric, got {value!r}."
        ) from exc


def _read_segments(csv_path: Path, config_path: Path) -> list[tuple[str, float, float, str, float | None, str | float | None]]:
    raw_config: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    fields = raw_config.get("input_fields")
    if not isinstance(fields, dict):
        raise ValueError("fsm_config.json must define input_fields as an object.")

    required_keys = ("video_id", "start_time", "end_time", "action", "quality")
    missing_mappings = [
        key for key in required_keys
        if not isinstance(fields.get(key), str) or not fields[key]
    ]
    if missing_mappings:
        raise ValueError("Missing CSV field mappings: " + ", ".join(missing_mappings))

    confidence_column = fields.get("confidence")
    if confidence_column is not None and (
        not isinstance(confidence_column, str) or not confidence_column
    ):
        raise ValueError("input_fields.confidence must be a column name or null.")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {csv_path}")
        mapped_columns = [fields[key] for key in required_keys]
        if confidence_column:
            mapped_columns.append(confidence_column)
        missing_columns = sorted(set(mapped_columns) - set(reader.fieldnames))
        if missing_columns:
            raise ValueError(
                f"CSV is missing configured columns: {', '.join(missing_columns)}"
            )

        segments = []
        for row_number, row in enumerate(reader, start=2):
            quality_text = (row.get(fields["quality"]) or "").strip()
            quality: str | float | None = quality_text or None
            if quality is not None:
                try:
                    quality = float(quality)
                except ValueError:
                    pass

            confidence = (
                _parse_number(row[confidence_column], confidence_column, row_number, optional=True)
                if confidence_column
                else None
            )
            segments.append(
                (
                    (row[fields["video_id"]] or "").strip(),
                    _parse_number(row[fields["start_time"]], fields["start_time"], row_number),
                    _parse_number(row[fields["end_time"]], fields["end_time"], row_number),
                    (row[fields["action"]] or "").strip(),
                    confidence,
                    quality,
                )
            )
    return segments


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the project FSM on action segments.")
    parser.add_argument("--input", type=Path, help="Input action CSV; defaults to the JSON setting.")
    parser.add_argument("--config", type=Path, default=PROJECT_DIR / "fsm_config.json")
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    configured_input = raw_config.get("input_file", "actions.csv")
    input_path = args.input.expanduser() if args.input else Path(configured_input)
    if not input_path.is_absolute():
        input_path = config_path.parent / input_path
    input_path = input_path.resolve()

    segments = _read_segments(input_path, config_path)
    alerts = run_fsm(segments, load_config(config_path))

    print(f"Input: {input_path}")
    print(f"Segments: {len(segments)} | Alerts: {len(alerts)}")
    if not alerts:
        print("No alerts.")
        return 0

    print("Alert type	Time (s)	Observation status	Video ID")
    for alert_type, time_s, observation_status, video_id in alerts:
        print(f"{alert_type}	{time_s:.1f}	{observation_status}	{video_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
