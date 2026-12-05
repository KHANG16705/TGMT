"""Kiểm thử hồi quy cho luồng B5-01 trong phan_tich.py (chấm điểm, phát lại, cô lập trạng thái)."""

from __future__ import annotations

import inspect
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd
import streamlit as st

import cham_video
import phan_tich


FULL_SEQUENCE = [
    "rubbing_hands",
    "donning_gloves",
    "wiping_wound",
    "disposing_materials",
    "placing_gauze",
    "taping",
    "doffing_gloves",
    "disposing_materials",
    "rubbing_hands",
]


def make_segments_df(
    actions: list[str],
    *,
    durations: dict[int, float] | None = None,
    confidences: dict[int, float] | None = None,
    qualities: dict[int, str] | None = None,
    video_id: str = "thu_nghiem",
) -> pd.DataFrame:
    rows = []
    start = 0.0
    for idx, action in enumerate(actions):
        dur = float((durations or {}).get(idx, 2.0))
        end = round(start + dur, 3)
        rows.append(
            {
                "video_id": video_id,
                "start_s": start,
                "end_s": end,
                "action": action,
                "confidence": float((confidences or {}).get(idx, 0.99)),
                "quality": str((qualities or {}).get(idx, "ok")),
            }
        )
        start = end
    return pd.DataFrame(rows)


class Buoc5ScoringHelperTests(unittest.TestCase):
    def test_segments_df_to_spans_respects_quality_and_threshold(self):
        df = make_segments_df(
            ["rubbing_hands", "donning_gloves", "wiping_wound"],
            confidences={0: 0.80, 1: 0.79, 2: 0.99},
            qualities={0: "ok", 1: "ok", 2: "uncertain"},
        )
        spans = phan_tich.segments_df_to_spans(df, threshold=0.8)
        self.assertEqual([s.reliable for s in spans], [True, False, False])
        self.assertEqual([s.label for s in spans], ["rubbing_hands", "donning_gloves", "wiping_wound"])

    def test_segments_df_to_spans_rejects_overlap(self):
        df = pd.DataFrame(
            [
                {"video_id": "v1", "start_s": 0.0, "end_s": 3.0, "action": "rubbing_hands", "confidence": 0.95, "quality": "ok"},
                {"video_id": "v1", "start_s": 2.5, "end_s": 5.0, "action": "donning_gloves", "confidence": 0.95, "quality": "ok"},
            ]
        )
        with self.assertRaises(ValueError):
            phan_tich.segments_df_to_spans(df)

    def test_score_segments_empty_returns_none(self):
        empty_df = pd.DataFrame(columns=["video_id", "start_s", "end_s", "action", "confidence", "quality"])
        self.assertIsNone(phan_tich.score_segments("empty_vid", empty_df, full_clip=False))

    def test_score_segments_normal_sequence_passes_all_six_steps(self):
        df = make_segments_df(FULL_SEQUENCE)
        result = phan_tich.score_segments("ok_vid", df, full_clip=False)
        self.assertIsNotNone(result)
        self.assertEqual(result["errors"], [])
        self.assertEqual([s["step_id"] for s in result["steps"]], ["S1", "S2", "S3", "S4", "S5", "S6"])
        for step in result["steps"]:
            self.assertEqual(step["status"], cham_video.PASS)
            self.assertTrue(step["reason"])
            self.assertTrue(step["replay"])

    def test_never_synthesizes_clear_bare_hand_or_pause_evidence(self):
        # Thiếu vệ sinh tay đầu bài (E01 cần bằng chứng clear) -> không được tự suy diễn.
        no_rub = make_segments_df(FULL_SEQUENCE[1:])
        res_no_rub = phan_tich.score_segments("no_rub", no_rub, full_clip=True)
        self.assertNotIn("E01", {e["code"] for e in res_no_rub["errors"]})

        # Thiếu mang găng (E02 cần bare_hand_tool) -> không được tự suy diễn.
        no_glove = make_segments_df(FULL_SEQUENCE[:1] + FULL_SEQUENCE[2:])
        res_no_glove = phan_tich.score_segments("no_glove", no_glove, full_clip=True)
        self.assertNotIn("E02", {e["code"] for e in res_no_glove["errors"]})

        # Thiếu lau vết thương (E03 cần clear) -> không được tự suy diễn.
        no_wipe = make_segments_df(FULL_SEQUENCE[:2] + FULL_SEQUENCE[4:])
        res_no_wipe = phan_tich.score_segments("no_wipe", no_wipe, full_clip=True)
        self.assertNotIn("E03", {e["code"] for e in res_no_wipe["errors"]})

        # Khoảng background > 20s giữa S5 và S6 (E08 cần pause) -> không được tự suy diễn.
        long_gap = make_segments_df(
            FULL_SEQUENCE[:6] + ["background"] + FULL_SEQUENCE[6:],
            durations={6: 25.0},
        )
        res_gap = phan_tich.score_segments("long_gap", long_gap, full_clip=True)
        self.assertNotIn("E08", {e["code"] for e in res_gap["errors"]})

    def test_full_clip_declaration_controls_e04_and_preserves_replay(self):
        reversed_df = make_segments_df(FULL_SEQUENCE[:2] + ["placing_gauze"] + FULL_SEQUENCE[2:])

        partial = phan_tich.score_segments("rev", reversed_df, full_clip=False)
        self.assertNotIn("E04", {e["code"] for e in partial["errors"]})
        s4_partial = next(s for s in partial["steps"] if s["step_id"] == "S4")
        self.assertEqual(s4_partial["status"], cham_video.UNKNOWN)
        self.assertGreaterEqual(len(s4_partial["replay"]), 2)

        complete = phan_tich.score_segments("rev", reversed_df, full_clip=True)
        self.assertIn("E04", {e["code"] for e in complete["errors"]})
        s4_complete = next(s for s in complete["steps"] if s["step_id"] == "S4")
        self.assertEqual(s4_complete["status"], cham_video.ERROR)
        self.assertEqual(
            [e["code"] for e in phan_tich.group_errors_by_step(complete)["S4"]],
            ["E04"],
        )

    def test_uncertain_segment_keeps_unknown_status_with_replay_candidate(self):
        df = make_segments_df(["placing_gauze"], qualities={0: "uncertain"}, confidences={0: 0.6})
        result = phan_tich.score_segments("weak", df, full_clip=False)
        s4 = next(s for s in result["steps"] if s["step_id"] == "S4")
        self.assertEqual(s4["status"], cham_video.UNKNOWN)
        self.assertEqual(s4["replay"], [{"start_s": 0.0, "end_s": 2.0}])
        self.assertIn("dự đoán yếu", s4["reason"])


class Buoc5ReplayAndStateTests(unittest.TestCase):
    def test_replay_window_seconds_covers_fractional_span(self):
        self.assertEqual(phan_tich.replay_window_seconds(12.2, 12.8, duration_s=60.0), (12, 13))
        self.assertEqual(phan_tich.replay_window_seconds(24.0, 28.5, duration_s=60.0), (24, 29))
        self.assertEqual(phan_tich.replay_window_seconds(59.4, 60.0, duration_s=60.0), (59, 60))

    def test_player_key_stable_per_replay_and_isolated_by_upload(self):
        replay_1 = {"step_id": "S4", "start_s": 24.0, "end_s": 28.5, "seq": 1}
        replay_2 = {"step_id": "S4", "start_s": 24.0, "end_s": 28.5, "seq": 2}

        k1_a = phan_tich.build_player_key("sig_A", replay_1)
        k1_b = phan_tich.build_player_key("sig_A", replay_1)
        k2 = phan_tich.build_player_key("sig_A", replay_2)
        k_other = phan_tich.build_player_key("sig_B", replay_1)
        k_full = phan_tich.build_player_key("sig_A", None)

        self.assertEqual(k1_a, k1_b)
        self.assertNotEqual(k1_a, k2)
        self.assertNotEqual(k1_a, k_other)
        self.assertNotEqual(k1_a, k_full)

    def test_sync_upload_state_isolates_uploads_and_clears_full_clip(self):
        state = {
            "active_upload_sig": "sig_A",
            "analysis_result": {"video_id": "A"},
            "analysis_error": "old error",
            "active_replay": {"step_id": "S1", "seq": 3},
            "replay_seq": 3,
            f"{phan_tich.FULL_CLIP_KEY_PREFIX}abc123": True,
        }

        # Cùng chữ ký -> giữ nguyên trạng thái.
        self.assertFalse(phan_tich.sync_upload_state(state, "sig_A"))
        self.assertEqual(state["analysis_result"], {"video_id": "A"})

        # Đổi tệp -> xóa sạch kết quả, lỗi, phát lại và ô xác nhận trọn bài.
        self.assertTrue(phan_tich.sync_upload_state(state, "sig_B"))
        self.assertEqual(state["active_upload_sig"], "sig_B")
        self.assertIsNone(state["analysis_result"])
        self.assertIsNone(state["analysis_error"])
        self.assertIsNone(state["active_replay"])
        self.assertEqual(state["replay_seq"], 0)
        self.assertFalse(any(k.startswith(phan_tich.FULL_CLIP_KEY_PREFIX) for k in state))

        # Xóa tệp khỏi uploader -> reset về None.
        state["analysis_result"] = {"video_id": "B"}
        self.assertTrue(phan_tich.sync_upload_state(state, None))
        self.assertIsNone(state["active_upload_sig"])
        self.assertIsNone(state["analysis_result"])

    def test_streamlit_video_and_container_signatures_supported(self):
        video_params = inspect.signature(st.video).parameters
        for name in ("format", "start_time", "end_time", "autoplay"):
            self.assertIn(name, video_params)
        container_params = inspect.signature(st.container).parameters
        self.assertIn("key", container_params)


class Buoc5BrowserPreviewTests(unittest.TestCase):
    def test_browser_native_mp4_h264_uses_original_bytes_directly(self):
        self.assertTrue(phan_tich.is_browser_compatible_video(".mp4", "h264"))
        self.assertTrue(phan_tich.is_browser_compatible_video(".mp4", "avc1"))
        self.assertTrue(phan_tich.is_browser_compatible_video(".webm", "vp90"))
        self.assertFalse(phan_tich.is_browser_compatible_video(".mp4", "mp4v"))
        self.assertFalse(phan_tich.is_browser_compatible_video(".avi", "h264"))

        raw = b"fake-h264-mp4-bytes"
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample.mp4"
            path.write_bytes(raw)
            preview = phan_tich.prepare_browser_preview(
                path,
                raw,
                suffix=".mp4",
                codec="h264",
                ffmpeg_exe="",
            )
        self.assertEqual(preview["preview_bytes"], raw)
        self.assertEqual(preview["preview_format"], "video/mp4")
        self.assertFalse(preview["preview_transcoded"])
        self.assertIsNone(preview["preview_warning"])

    def test_non_native_codec_without_ffmpeg_falls_back_with_warning(self):
        raw = b"fake-mp4v-bytes"
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample.mp4"
            path.write_bytes(raw)
            preview = phan_tich.prepare_browser_preview(
                path,
                raw,
                suffix=".mp4",
                codec="mp4v",
                ffmpeg_exe="",
            )
        self.assertEqual(preview["preview_bytes"], raw)
        self.assertFalse(preview["preview_transcoded"])
        self.assertIn("imageio-ffmpeg", preview["preview_warning"])

    def test_non_native_codec_transcodes_via_ffmpeg_when_available(self):
        raw = b"fake-avi-bytes"
        transcoded = b"transcoded-h264-mp4"

        def fake_run(cmd, **_kwargs):
            Path(cmd[-1]).write_bytes(transcoded)
            return mock.Mock(returncode=0, stderr="")

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "sample.avi"
            path.write_bytes(raw)
            with mock.patch("phan_tich.subprocess.run", side_effect=fake_run) as mocked_run:
                preview = phan_tich.prepare_browser_preview(
                    path,
                    raw,
                    suffix=".avi",
                    codec="xvid",
                    ffmpeg_exe="/usr/bin/fake-ffmpeg",
                )
        self.assertTrue(mocked_run.called)
        invoked_cmd = mocked_run.call_args.args[0]
        self.assertIn("libx264", invoked_cmd)
        self.assertIn("yuv420p", invoked_cmd)
        self.assertIn("+faststart", invoked_cmd)
        self.assertEqual(preview["preview_bytes"], transcoded)
        self.assertEqual(preview["preview_format"], "video/mp4")
        self.assertTrue(preview["preview_transcoded"])
        self.assertIsNone(preview["preview_warning"])


class Buoc5ProgressStagesTests(unittest.TestCase):
    def test_analyze_video_bytes_reports_monotonic_multi_stage_progress(self):
        events: list[tuple[float, str]] = []
        fake_bundle = mock.Mock(duration_s=12.0, total_frames=360, total_detections=42, source_fps=30.0)
        fake_mstcn = mock.Mock(device="cpu")
        fake_segments = make_segments_df(["rubbing_hands", "donning_gloves"])

        def fake_extract(_path, *, progress_callback=None, **_kwargs):
            if progress_callback:
                progress_callback(0.5, "YOLO11: 50%")
                progress_callback(1.0, "YOLO11: 100%")
            return fake_bundle

        with (
            mock.patch("phan_tich.validate_video_file", return_value={"width": 640, "height": 480, "fps": 30.0, "frame_count": 360, "codec": "h264"}),
            mock.patch("phan_tich.load_models", return_value=(mock.Mock(), ("bare_hand",), fake_mstcn)),
            mock.patch("phan_tich.extract_features", side_effect=fake_extract),
            mock.patch("phan_tich.predict_segments", return_value=fake_segments),
            mock.patch(
                "phan_tich.prepare_browser_preview",
                return_value={
                    "preview_bytes": b"mp4",
                    "preview_format": "video/mp4",
                    "preview_transcoded": False,
                    "preview_warning": None,
                },
            ),
        ):
            phan_tich.analyze_video_bytes(
                b"fake-video-bytes",
                "clip_moi.mp4",
                progress_callback=lambda ratio, msg: events.append((ratio, msg)),
            )

        ratios = [r for r, _ in events]
        messages = [m for _, m in events]
        self.assertEqual(ratios, sorted(ratios))
        self.assertTrue(any("YOLO11" in m for m in messages))
        self.assertTrue(any("MS-TCN" in m for m in messages))
        self.assertLess(max(ratios), 1.0)


class Buoc5StreamlitAppFlowTests(unittest.TestCase):
    def test_full_ui_flow_replay_full_clip_switch_corrupt_and_clear(self):
        from streamlit.testing.v1 import AppTest

        e04_df = make_segments_df(
            FULL_SEQUENCE[:2] + ["placing_gauze"] + FULL_SEQUENCE[2:],
            video_id="e04_ui_check",
        )
        fake_result = {
            "video_id": "e04_ui_check",
            "filename": "e04_ui_check.mp4",
            "duration_s": 20.0,
            "total_frames": 600,
            "total_detections": 200,
            "source_fps": 30.0,
            "resolution": "406x720",
            "codec": "h264",
            "device": "cpu",
            "segments_df": e04_df,
            "csv_bytes": e04_df.to_csv(index=False).encode("utf-8"),
            "preview_bytes": b"fake-mp4-bytes",
            "preview_format": "video/mp4",
            "preview_transcoded": False,
            "preview_warning": None,
        }

        class FakeUpload:
            def __init__(self, name: str, data: bytes):
                self.name = name
                self._data = data

            def getvalue(self) -> bytes:
                return self._data

        at = AppTest.from_string("import phan_tich\nphan_tich.main()\n", default_timeout=15)

        with mock.patch.object(st, "file_uploader", return_value=None):
            at.run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.metric), 0)

        with (
            mock.patch.object(st, "file_uploader", return_value=FakeUpload("e04_ui_check.mp4", b"video-a")),
            mock.patch.object(phan_tich, "analyze_video_bytes", return_value=fake_result),
        ):
            at.run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.checkbox), 1)
            self.assertFalse(at.checkbox[0].value)

            # Phân tích video (full_clip=False -> không kết luận E04).
            at.button[0].click().run()
            self.assertFalse(at.exception)
            metrics = {m.label: m.value for m in at.metric[:4]}
            self.assertEqual(metrics["Có lỗi"], "0/6")

            # Bấm nút phát lại trên một bước -> hiện banner đang phát lại.
            replay_btns = [b for b in at.button if b.label.startswith("▶ Phát lại")]
            self.assertGreaterEqual(len(replay_btns), 6)
            replay_btns[0].click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Đang phát lại" in i.value for i in at.info))

            # Bật xác nhận trọn bài -> chấm lại ngay không cần chạy mô hình, phát hiện E04.
            at.checkbox[0].set_value(True).run()
            self.assertFalse(at.exception)
            metrics_full = {m.label: m.value for m in at.metric[:4]}
            self.assertEqual(metrics_full["Có lỗi"], "1/6")
            self.assertTrue(any("E04" in e.value for e in at.error))

            # Bấm Xem toàn bộ video -> tắt banner phát lại.
            reset_btn = next(b for b in at.button if b.label == "Xem toàn bộ video")
            reset_btn.click().run()
            self.assertFalse(at.exception)
            self.assertFalse(any("Đang phát lại" in i.value for i in at.info))

        # Đổi sang tệp hỏng -> xóa sạch kết quả cũ & full_clip, bấm phân tích báo lỗi tiếng Việt.
        with mock.patch.object(st, "file_uploader", return_value=FakeUpload("video-hong.mp4", b"bad-bytes")):
            at.run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.metric), 0)
            self.assertFalse(at.checkbox[0].value)

            at.button[0].click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Không thể phân tích video" in e.value for e in at.error))
            self.assertEqual(len(at.metric), 0)

        # Xóa tệp khỏi uploader -> trở về trạng thái ban đầu sạch sẽ.
        with mock.patch.object(st, "file_uploader", return_value=None):
            at.run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 0)
            self.assertEqual(len(at.metric), 0)


if __name__ == "__main__":
    unittest.main()
