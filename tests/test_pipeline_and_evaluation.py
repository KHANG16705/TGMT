"""Kiểm thử mô-đun MS-TCN, checklist SOP 6 bước và smoke test pipeline End-to-End."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile

import cv2
import numpy as np
import pandas as pd
import pytest

from detection.yolo_extractor import (
    DEFAULT_YOLO_WEIGHTS,
    FEATURE_COLUMNS,
    YOLO_CLASSES,
)
from fsm import load_config, run_fsm_with_trace
from pipeline.evaluation import build_sop_checklist
from pipeline.runner import run_end_to_end_from_bytes
from segmentation.mstcn_predictor import (
    ACTION_CLASSES,
    DEFAULT_MSTCN_DIR,
    OUTPUT_COLUMNS,
    load_mstcn_bundle,
    merge_tick_predictions,
    predict_segments,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_merge_tick_predictions_six_columns_and_quality_rules() -> None:
    """Hàm gộp đoạn MS-TCN trả về đúng 6 cột và gắn quality 'ok' / 'uncertain' / 'partial'."""
    timestamps = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
    actions = [
        "rubbing_hands",
        "rubbing_hands",
        "donning_gloves",
        "donning_gloves",
        "wiping_wound",
        "wiping_wound",
    ]
    confidences = np.array([0.90, 0.92, 0.50, 0.55, 0.88, 0.90], dtype=np.float64)
    # Đoạn wiping_wound có 100% mốc thiếu vật thể YOLO -> quality='partial' dù confidence cao.
    missing_mask = np.array([False, False, False, False, True, True], dtype=bool)

    df = merge_tick_predictions(
        video_id="TEST_VID",
        timestamps=timestamps,
        actions=actions,
        confidences=confidences,
        missing_mask=missing_mask,
        duration_s=1.2,
        confidence_threshold=0.80,
    )
    assert tuple(df.columns) == OUTPUT_COLUMNS
    assert len(df) == 3
    assert df["action"].tolist() == ["rubbing_hands", "donning_gloves", "wiping_wound"]
    assert df["quality"].tolist() == ["ok", "uncertain", "partial"]
    assert df["end_s"].iloc[-1] == pytest.approx(1.2)


def test_sop_checklist_reflects_completed_skipped_and_wrong_order() -> None:
    """Checklist 6 bước SOP phản ánh đúng Đã hoàn thành / Bỏ qua / Sai thứ tự theo thời gian."""
    cfg = load_config(PROJECT_ROOT / "fsm_config.json")
    raw_cfg = json.loads((PROJECT_ROOT / "fsm_config.json").read_text(encoding="utf-8"))

    # Kịch bản bỏ S2 (donning_gloves) và hoàn thành S1, S3, S4, S5
    segments = [
        ("VID_CHK", 0.0, 6.0, "rubbing_hands", 0.90, "ok"),
        ("VID_CHK", 8.0, 14.0, "wiping_wound", 0.88, "ok"),
        ("VID_CHK", 15.0, 20.0, "placing_gauze", 0.85, "ok"),
        ("VID_CHK", 21.0, 30.0, "taping", 0.92, "ok"),
    ]
    alerts, traces = run_fsm_with_trace(segments, cfg)

    checklist = build_sop_checklist("VID_CHK", 25.0, alerts, traces, cfg, raw_cfg)
    status_by_id = {item.step_id: item.status for item in checklist}
    assert status_by_id["S1"] == "Đã hoàn thành"
    assert status_by_id["S2"] == "Bỏ qua"
    assert status_by_id["S3"] == "Đã hoàn thành"
    assert status_by_id["S4"] == "Đã hoàn thành"
    assert status_by_id["S5"] == "Đang thực hiện"
    assert status_by_id["S6"] == "Chưa thực hiện"


def test_sop_checklist_resync_after_uncertain_never_marks_skipped() -> None:
    """Khi FSM đồng bộ lại sau đoạn uncertain (không phát Bỏ bước), checklist không được báo Bỏ qua."""
    cfg = load_config(PROJECT_ROOT / "fsm_config.json")
    raw_cfg = json.loads((PROJECT_ROOT / "fsm_config.json").read_text(encoding="utf-8"))

    segments = [
        ("VID_RESYNC", 0.0, 0.4, "placing_gauze", 0.50, "uncertain"),
        ("VID_RESYNC", 0.4, 5.0, "taping", 0.88, "ok"),
        ("VID_RESYNC", 5.0, 8.0, "doffing_gloves", 0.60, "uncertain"),
    ]
    alerts, traces = run_fsm_with_trace(segments, cfg)
    assert all(a[0] != "Bỏ bước" for a in alerts)

    checklist = build_sop_checklist("VID_RESYNC", 8.0, alerts, traces, cfg, raw_cfg)
    status_by_id = {item.step_id: item.status for item in checklist}
    assert status_by_id["S1"] == "Không đủ quan sát"
    assert status_by_id["S2"] == "Không đủ quan sát"
    assert status_by_id["S3"] == "Không đủ quan sát"
    assert status_by_id["S4"] == "Không đủ quan sát"
    assert status_by_id["S5"] == "Đã hoàn thành"
    assert status_by_id["S6"] == "Không đủ quan sát"


def test_mstcn_bundle_loads_and_predicts_real_checkpoint() -> None:
    """Nạp thật models/mstcn/mstcn_best.pt + scaler.joblib và suy luận ra đủ 6 cột hợp lệ."""
    bundle = load_mstcn_bundle(DEFAULT_MSTCN_DIR, device="cpu")
    assert len(bundle.action_classes) == 8
    assert set(bundle.action_classes) == set(ACTION_CLASSES)
    assert bundle.feature_columns == FEATURE_COLUMNS

    # Tạo 15 mốc (3 giây ở 5 Hz) đủ 25 cột đặc trưng
    rng = np.random.default_rng(42)
    rows = pd.DataFrame(rng.uniform(0.0, 1.0, size=(15, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS))
    rows["total_detections"] = 2.0
    rows.insert(0, "time_s", np.arange(15) * 0.2)
    rows.insert(0, "video_id", "SYNTH_MSTCN")

    pred_df = predict_segments(rows, model_bundle=bundle, duration_s=3.0)
    assert tuple(pred_df.columns) == OUTPUT_COLUMNS
    assert not pred_df.empty
    assert set(pred_df["action"]).issubset(set(ACTION_CLASSES))
    assert set(pred_df["quality"]).issubset({"ok", "uncertain", "partial"})


def _build_smoke_video_bytes(tmp_path: Path) -> bytes:
    """Tạo video .mp4 ngắn (~1.5s, 15fps) từ ảnh thật của bộ dữ liệu hoặc khung giả lập."""
    out_path = tmp_path / "smoke_sample.mp4"
    width, height = 320, 240
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (width, height)
    )
    assert writer.isOpened()

    # Ưu tiên lấy ảnh thật từ thư mục tập valid YOLO để YOLO11 có vật thể thật.
    real_img_dir = PROJECT_ROOT / "Final full 6 video gán nhãn " / "Fibal.v1i.yolov11" / "valid" / "images"
    real_images = sorted(real_img_dir.glob("*.jpg"))[:6] if real_img_dir.is_dir() else []

    if real_images:
        frames = [cv2.resize(cv2.imread(str(p)), (width, height)) for p in real_images]
        frames = [f for f in frames if f is not None]
    else:
        frames = [np.full((height, width, 3), 180, dtype=np.uint8)]

    for idx in range(24):
        writer.write(frames[idx % len(frames)])
    writer.release()
    return out_path.read_bytes()


def test_end_to_end_pipeline_smoke_with_real_weights(tmp_path: Path) -> None:
    """Smoke test End-to-End thật: bytes .mp4 -> YOLO11 (best.pt) -> MS-TCN -> FSM."""
    assert DEFAULT_YOLO_WEIGHTS.is_file(), "Thiếu models/yolo11/best.pt"
    assert (DEFAULT_MSTCN_DIR / "mstcn_best.pt").is_file(), "Thiếu models/mstcn/mstcn_best.pt"

    video_bytes = _build_smoke_video_bytes(tmp_path)
    result = run_end_to_end_from_bytes(
        video_bytes,
        filename="smoke_test_video.mp4",
        render_overlay=True,
        device="cpu",
        use_cache=False,
    )

    assert result.video_id == "smoke_test_video"
    assert result.feature_bundle.class_names == YOLO_CLASSES
    assert result.feature_bundle.features.ndim == 2
    assert result.feature_bundle.features.shape[1] == 25
    assert result.feature_bundle.fps == pytest.approx(5.0)
    assert tuple(result.predictions_df.columns) == OUTPUT_COLUMNS
    assert result.timings.yolo_s > 0
    assert result.timings.mstcn_s >= 0
    assert result.timings.total_s > 0
    assert result.overlay_video_bytes is not None and len(result.overlay_video_bytes) > 0


def test_end_to_end_error_handling_messages(tmp_path: Path) -> None:
    """Pipeline báo lỗi rõ ràng khi video rỗng, sai định dạng hoặc thiếu tệp trọng số."""
    with pytest.raises(ValueError, match="rỗng"):
        run_end_to_end_from_bytes(b"", filename="empty.mp4")

    with pytest.raises(ValueError, match="Định dạng video"):
        run_end_to_end_from_bytes(b"not a video", filename="notes.txt")

    dummy_mp4 = _build_smoke_video_bytes(tmp_path)
    with pytest.raises(FileNotFoundError, match="trọng số YOLO11"):
        run_end_to_end_from_bytes(
            dummy_mp4,
            filename="valid.mp4",
            yolo_weights_path=tmp_path / "missing_best.pt",
            use_cache=False,
        )


def test_project_python_files_compile_cleanly() -> None:
    """Bảo đảm các tệp Python chính không có lỗi cú pháp."""
    for rel_path in (
        "app.py",
        "fsm.py",
        "run_fsm.py",
        "detection/yolo_extractor.py",
        "segmentation/mstcn_model.py",
        "segmentation/mstcn_predictor.py",
        "pipeline/runner.py",
        "pipeline/evaluation.py",
        "pipeline/ui_helpers.py",
    ):
        py_compile.compile(str(PROJECT_ROOT / rel_path), doraise=True)


def test_streamlit_app_renders_two_tabs_without_errors() -> None:
    """Kiểm tra app.py khởi chạy thành công với đủ 2 tab và không phát sinh ngoại lệ."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 2
    assert "End-to-End" in at.tabs[0].label
    assert "CSV" in at.tabs[1].label
