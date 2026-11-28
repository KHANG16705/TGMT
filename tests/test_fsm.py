"""Unit test cho máy trạng thái FSM (fsm.py, fsm_config.json) và CLI run_fsm.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from fsm import load_config, run_fsm, run_fsm_with_trace
from pipeline.evaluation import evaluate_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FSM_CONFIG_PATH = PROJECT_ROOT / "fsm_config.json"


@pytest.fixture()
def fsm_config():
    return load_config(FSM_CONFIG_PATH)


def test_normal_sequence_no_alerts(fsm_config) -> None:
    """Chuỗi chuẩn S1 -> S6 (kèm background, disposing_materials, rubbing_hands cuối) không báo lỗi."""
    segments = [
        ("VID_NORM", 0.0, 2.0, "background", None, "clear"),
        ("VID_NORM", 2.0, 9.0, "rubbing_hands", None, "clear"),
        ("VID_NORM", 9.0, 11.0, "background", None, "clear"),
        ("VID_NORM", 11.0, 26.0, "donning_gloves", None, "clear"),
        ("VID_NORM", 26.0, 30.0, "background", None, "clear"),
        ("VID_NORM", 30.0, 34.0, "wiping_wound", None, "clear"),
        ("VID_NORM", 34.0, 36.0, "disposing_materials", None, "clear"),
        ("VID_NORM", 36.0, 41.0, "placing_gauze", None, "clear"),
        ("VID_NORM", 41.0, 52.0, "taping", None, "clear"),
        ("VID_NORM", 52.0, 56.0, "doffing_gloves", None, "clear"),
        ("VID_NORM", 56.0, 58.0, "disposing_materials", None, "clear"),
        ("VID_NORM", 58.0, 65.0, "rubbing_hands", None, "clear"),
    ]
    alerts, traces = run_fsm_with_trace(segments, fsm_config)
    assert alerts == []
    assert traces[-1].expected_action_after is None


def test_normal_sequence_with_s4_and_s5_repeats(fsm_config) -> None:
    """Chỉnh gạc nhiều lần ở S4 và dán 3–4 miếng băng ở S5 KHÔNG bị báo nhầm Sai thứ tự hay timeout."""
    segments = [
        ("VID_REP", 0.0, 6.0, "rubbing_hands", 0.91, "ok"),
        ("VID_REP", 6.0, 20.0, "donning_gloves", 0.90, "ok"),
        ("VID_REP", 20.0, 25.0, "wiping_wound", 0.85, "ok"),
        ("VID_REP", 25.0, 27.0, "disposing_materials", 0.60, "uncertain"),
        # S4 lặp 2 lần (chỉnh gạc)
        ("VID_REP", 27.0, 31.0, "placing_gauze", 0.86, "ok"),
        ("VID_REP", 31.0, 33.0, "background", 0.70, "ok"),
        ("VID_REP", 33.0, 37.0, "placing_gauze", 0.88, "ok"),
        # S5 lặp 4 lần (dán 4 miếng băng dính, tổng thời gian > 20s nhưng mỗi lần nối tiếp < 20s)
        ("VID_REP", 38.0, 44.0, "taping", 0.92, "ok"),
        ("VID_REP", 44.0, 46.0, "background", 0.85, "ok"),
        ("VID_REP", 46.0, 53.0, "taping", 0.90, "ok"),
        ("VID_REP", 53.0, 55.0, "background", 0.85, "ok"),
        ("VID_REP", 55.0, 62.0, "taping", 0.91, "ok"),
        ("VID_REP", 62.0, 64.0, "background", 0.85, "ok"),
        ("VID_REP", 64.0, 70.0, "taping", 0.89, "ok"),
        ("VID_REP", 72.0, 76.0, "doffing_gloves", 0.87, "ok"),
    ]
    alerts = run_fsm(segments, fsm_config)
    assert alerts == []


def test_backward_step_after_progression_still_emits_wrong_order(fsm_config) -> None:
    """Quay lại đặt gạc sau khi đã sang bước dán băng vẫn phải báo Sai thứ tự."""
    segments = [
        ("VID_BACK", 0.0, 6.0, "rubbing_hands", None, "clear"),
        ("VID_BACK", 6.0, 18.0, "donning_gloves", None, "clear"),
        ("VID_BACK", 18.0, 23.0, "wiping_wound", None, "clear"),
        ("VID_BACK", 23.0, 28.0, "placing_gauze", None, "clear"),
        ("VID_BACK", 28.0, 35.0, "taping", None, "clear"),
        ("VID_BACK", 36.0, 40.0, "placing_gauze", None, "clear"),
        ("VID_BACK", 41.0, 45.0, "doffing_gloves", None, "clear"),
    ]
    alerts = run_fsm(segments, fsm_config)
    assert [(a[0], a[1]) for a in alerts] == [("Sai thứ tự", 36.0)]


def test_e01_skip_s1_rubbing_hands(fsm_config) -> None:
    """E01: Bỏ sát khuẩn tay đầu giờ (S1) -> báo 1 cảnh báo Bỏ bước tại mốc đeo găng."""
    segments = [
        ("VID_E01", 0.0, 3.0, "background", 0.55, "uncertain"),
        ("VID_E01", 3.0, 20.0, "donning_gloves", 0.92, "ok"),
        ("VID_E01", 21.0, 26.0, "wiping_wound", 0.84, "ok"),
        ("VID_E01", 27.0, 32.0, "placing_gauze", 0.83, "ok"),
        ("VID_E01", 33.0, 42.0, "taping", 0.90, "ok"),
        ("VID_E01", 43.0, 47.0, "doffing_gloves", 0.86, "ok"),
    ]
    alerts = run_fsm(segments, fsm_config)
    assert [(a[0], a[1]) for a in alerts] == [("Bỏ bước", 3.0)]


def test_e02_skip_s2_donning_gloves_tolerates_end_rubbing(fsm_config) -> None:
    """E02: Bỏ đeo găng (S2), cuối lượt không tháo găng mà chỉ sát khuẩn tay -> chỉ báo 1 Bỏ bước."""
    segments = [
        ("VID_E02", 0.0, 8.0, "rubbing_hands", None, "clear"),
        ("VID_E02", 8.0, 12.0, "background", None, "clear"),
        ("VID_E02", 12.0, 18.0, "wiping_wound", None, "clear"),
        ("VID_E02", 19.0, 24.0, "placing_gauze", None, "clear"),
        ("VID_E02", 25.0, 35.0, "taping", None, "clear"),
        ("VID_E02", 37.0, 44.0, "rubbing_hands", None, "clear"),
    ]
    alerts = run_fsm(segments, fsm_config)
    assert [(a[0], a[1]) for a in alerts] == [("Bỏ bước", 12.0)]


def test_e03_skip_s3_wiping_wound_permanently(fsm_config) -> None:
    """E03: Bỏ hẳn S3 (đặt gạc rồi dán băng luôn, không quay lại lau) -> báo đúng 1 Bỏ bước."""
    segments = [
        ("VID_E03", 0.0, 7.0, "rubbing_hands", None, "clear"),
        ("VID_E03", 8.0, 22.0, "donning_gloves", None, "clear"),
        ("VID_E03", 22.0, 26.5, "background", None, "clear"),
        ("VID_E03", 26.5, 30.5, "placing_gauze", None, "clear"),
        ("VID_E03", 30.5, 38.0, "taping", None, "clear"),
        ("VID_E03", 38.0, 42.5, "doffing_gloves", None, "clear"),
    ]
    alerts = run_fsm(segments, fsm_config)
    assert [(a[0], a[1]) for a in alerts] == [("Bỏ bước", 26.5)]


def test_e04_wrong_order_gauze_before_wiping_then_recover(fsm_config) -> None:
    """E04: Đặt gạc trước rồi nhấc ra quay lại lau vết thương và đặt gạc lại -> báo đúng 1 Sai thứ tự."""
    segments = [
        ("VID_E04", 0.0, 9.0, "rubbing_hands", None, "clear"),
        ("VID_E04", 9.5, 22.0, "donning_gloves", None, "clear"),
        ("VID_E04", 24.0, 28.5, "placing_gauze", None, "clear"),
        ("VID_E04", 28.5, 30.5, "background", None, "clear"),
        ("VID_E04", 30.5, 33.5, "wiping_wound", None, "clear"),
        ("VID_E04", 33.5, 34.8, "disposing_materials", None, "clear"),
        ("VID_E04", 34.8, 38.0, "placing_gauze", None, "clear"),
        ("VID_E04", 38.0, 46.0, "taping", None, "clear"),
        ("VID_E04", 46.0, 49.5, "doffing_gloves", None, "clear"),
    ]
    alerts = run_fsm(segments, fsm_config)
    assert [(a[0], a[1]) for a in alerts] == [("Sai thứ tự", 24.0)]


def test_e08_timeout_between_steps_and_auxiliary_pause(fsm_config) -> None:
    """E08: Dừng quá 20s sau khi vứt bông (auxiliary) báo Quá thời gian tại đúng mốc +20.0s."""
    segments = [
        ("VID_E08", 2.5, 9.0, "rubbing_hands", None, "clear"),
        ("VID_E08", 9.0, 28.5, "donning_gloves", None, "clear"),
        ("VID_E08", 31.0, 35.0, "wiping_wound", None, "clear"),
        ("VID_E08", 35.0, 37.5, "disposing_materials", None, "clear"),
        ("VID_E08", 37.5, 67.0, "background", None, "clear"),
        ("VID_E08", 67.0, 70.5, "placing_gauze", None, "clear"),
        ("VID_E08", 71.5, 78.5, "taping", None, "clear"),
        ("VID_E08", 78.5, 83.0, "doffing_gloves", None, "clear"),
    ]
    alerts = run_fsm(segments, fsm_config)
    assert len(alerts) == 1
    assert alerts[0][0] == "Quá thời gian"
    assert alerts[0][1] == pytest.approx(57.5, abs=1e-6)


def test_insufficient_observation_pauses_timeout_and_resyncs(fsm_config) -> None:
    """Đoạn partial/uncertain phát 'Không đủ quan sát', tạm dừng timeout và đồng bộ lại ở bước sau."""
    segments = [
        ("VID_OBS", 0.0, 8.0, "rubbing_hands", 0.90, "ok"),
        # Bị khuất 18s (tạm dừng timeout) + độ tin cậy thấp ở S2
        ("VID_OBS", 8.0, 26.0, "background", 0.90, "partial"),
        ("VID_OBS", 26.0, 34.0, "donning_gloves", 0.55, "uncertain"),
        # Bước rõ tiếp theo là S3 -> đồng bộ lại, không báo nhầm Bỏ bước hay Quá thời gian
        ("VID_OBS", 36.0, 42.0, "wiping_wound", 0.85, "ok"),
        ("VID_OBS", 43.0, 48.0, "placing_gauze", 0.86, "ok"),
        ("VID_OBS", 49.0, 56.0, "taping", 0.91, "ok"),
        ("VID_OBS", 57.0, 61.0, "doffing_gloves", 0.88, "ok"),
    ]
    alerts = run_fsm(segments, fsm_config)
    assert len(alerts) == 1
    assert alerts[0][0] == "Không đủ quan sát"
    assert alerts[0][1] == pytest.approx(8.0)


def test_manual_dataset_p01_p02_achieves_perfect_detection(fsm_config) -> None:
    """Trên 36 video nhãn thủ công P01+P02, FSM đạt 100% Precision/Recall/F1 và 0% FAR."""
    actions_path = PROJECT_ROOT / "mstcn" / "labels" / "actions.csv"
    errors_path = PROJECT_ROOT / "mstcn" / "labels" / "errors.csv"
    meta_path = PROJECT_ROOT / "mstcn" / "labels" / "metadata.csv"

    actions_df = pd.read_csv(actions_path)
    errors_df = pd.read_csv(errors_path)
    meta_df = pd.read_csv(meta_path)
    meta_map = {str(r["video_id"]).strip(): r for _, r in meta_df.iterrows()}
    raw_cfg = json.loads(FSM_CONFIG_PATH.read_text(encoding="utf-8"))

    segments = [
        (r.video_id, float(r.start_s), float(r.end_s), r.action, None, r.visibility)
        for r in actions_df.itertuples(index=False)
    ]
    alerts = run_fsm(segments, fsm_config)
    ev = evaluate_dataset(
        sorted(actions_df["video_id"].unique()),
        alerts,
        errors_df,
        meta_map,
        fsm_config,
        raw_cfg,
    )
    assert ev is not None
    micro = ev.category_metrics_df[
        ev.category_metrics_df["Loại cảnh báo"] == "Tổng hợp (Micro)"
    ].iloc[0]
    assert micro["Precision"] == 1.0
    assert micro["Recall"] == 1.0
    assert micro["F1"] == 1.0
    assert ev.false_alarm_rate == 0.0
    assert ev.normal_video_count == 20


def test_cli_run_fsm_backward_compatibility() -> None:
    """Công cụ CLI run_fsm.py vẫn hoạt động tương thích ngược với actions.csv."""
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "run_fsm.py"), "--input", str(PROJECT_ROOT / "actions.csv")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Segments: 87" in proc.stdout
    assert "Bỏ bước" in proc.stdout
    assert "Sai thứ tự" in proc.stdout
