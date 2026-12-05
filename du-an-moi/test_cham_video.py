"""Kiểm tra quy tắc bằng chuỗi dự đoán giả lập, không dùng tập test P04."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCORER = Path(__file__).with_name("cham_video.py")
ACTIONS = [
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


def timeline(actions, durations=None):
    """Một dòng cho mỗi đoạn, không có khoảng trống hoặc đoạn chồng nhau."""
    rows = []
    start = 0
    for index, action in enumerate(actions):
        end = start + (durations or {}).get(index, 2)
        rows.append(["practice", start, end, action, 0.99, "ok"])
        start = end
    return rows


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


class ScoringTests(unittest.TestCase):
    def score(self, rows, *, full=True, evidence=(), clear=True):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            pred = folder / "predictions.csv"
            write_csv(pred, ["video_id", "start_s", "end_s", "action", "confidence", "quality"], rows)
            args = [sys.executable, str(SCORER), str(pred)]
            if full:
                args.append("--full-clip")
            intervals = ([("clear", 0, rows[-1][2])] if clear else []) + list(evidence)
            if intervals:
                obs = folder / "evidence.csv"
                write_csv(obs, ["video_id", "start_s", "end_s", "kind"],
                          [("practice", start, end, kind) for kind, start, end in intervals])
                args.extend(["--evidence", str(obs)])
            run = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            return json.loads(run.stdout)["videos"][0]

    @staticmethod
    def codes(video):
        return {error["code"] for error in video["errors"]}

    def test_normal_long_taping(self):
        video = self.score(timeline(ACTIONS, {5: 26}))
        self.assertEqual(self.codes(video), set())
        self.assertEqual([step["step_id"] for step in video["steps"]],
                         ["S1", "S2", "S3", "S4", "S5", "S6"])
        for step in video["steps"]:
            self.assertTrue(step["reason"])
            self.assertTrue(step["replay"])
            self.assertIn(step["status"].casefold(), {"đạt", "pass", "dat"})

    def test_order_differs_from_missing(self):
        missing = self.score(timeline(ACTIONS[:2] + ACTIONS[4:]))
        self.assertEqual(self.codes(missing), {"E03"})
        self.assertGreaterEqual(missing["errors"][0]["confirmed_at_s"], 14)
        reversed_order = self.score(timeline(ACTIONS[:2] + ["placing_gauze"] + ACTIONS[2:]))
        self.assertEqual(self.codes(reversed_order), {"E04"})
        event = reversed_order["errors"][0]
        self.assertGreaterEqual(event["confirmed_at_s"], 6)
        shown = event["replay"]
        for moment in (5, 7):
            self.assertTrue(any(s["start_s"] <= moment <= s["end_s"] for s in shown))

    def test_opening_hygiene_and_incomplete_video(self):
        rows = timeline(ACTIONS[1:])
        self.assertEqual(self.codes(self.score(rows)), {"E01"})
        self.assertNotIn("E01", self.codes(self.score(rows, full=False)))

    def test_bare_hand_requires_observation(self):
        rows = timeline(ACTIONS[:1] + ACTIONS[2:])
        self.assertNotIn("E02", self.codes(self.score(rows)))
        self.assertIn("E02", self.codes(self.score(rows, evidence=[("bare_hand_tool", 2, 4)])))

    def test_unobservable_wipe(self):
        rows = timeline(ACTIONS)
        rows[2][3] = "background"
        video = self.score(rows, clear=False, evidence=[("occluded", 4, 6)])
        self.assertNotIn("E03", self.codes(video))
        s3 = next(step for step in video["steps"] if step["step_id"] == "S3")
        self.assertNotIn(s3["status"].casefold(), {"đạt", "pass", "dat"})

    def test_cut_clip_can_hide_earlier_wipe(self):
        rows = timeline(["donning_gloves", "placing_gauze", "wiping_wound"])
        self.assertNotIn("E04", self.codes(self.score(rows, full=False)))

    def test_low_confidence_cannot_establish_order_error(self):
        rows = timeline(ACTIONS[:2] + ["placing_gauze"] + ACTIONS[2:])
        rows[2][4] = 0.2
        self.assertNotIn("E04", self.codes(self.score(rows)))

    def test_out_of_order_cleanup_is_not_pass(self):
        rows = timeline(ACTIONS[:6] + ["rubbing_hands", "disposing_materials", "doffing_gloves"])
        s6 = self.score(rows)["steps"][-1]
        self.assertEqual(s6["status"], "Cần người chấm xem lại")

    def test_missing_input_coverage_is_not_missing_hygiene(self):
        rows = timeline(ACTIONS)
        # Khoảng đầu video chưa có dự đoán.
        video = self.score(rows[1:])
        self.assertNotIn("E01", self.codes(video))

    def test_scenario_name_does_not_control_score(self):
        rows = timeline(ACTIONS)
        for row in rows:
            row[0] = "P99_E04_T01"
        self.assertNotIn("E04", self.codes(self.score(rows, clear=False)))

    def test_pause_needs_evidence_and_strict_threshold(self):
        sequence = ACTIONS[:6] + ["background"] + ACTIONS[6:]
        for duration, witnessed, expected in [(20, True, False), (21, False, False), (21, True, True)]:
            with self.subTest(duration=duration, witnessed=witnessed):
                rows = timeline(sequence, {6: duration})
                hints = [("pause", 12, 12 + duration)] if witnessed else []
                video = self.score(rows, evidence=hints)
                self.assertEqual("E08" in self.codes(video), expected)
                if expected:
                    event = next(e for e in video["errors"] if e["code"] == "E08")
                    self.assertGreater(event["confirmed_at_s"], 32)
                    self.assertLessEqual(event["confirmed_at_s"], 33)

    def test_gauze_then_rub_then_gloves_is_not_e01(self):
        rows = timeline(["placing_gauze", "rubbing_hands", "donning_gloves"])
        video = self.score(rows)
        self.assertNotIn("E01", self.codes(video))

    def test_unknown_step_replays_reliable_and_uncertain_candidates(self):
        reliable_only = self.score(timeline(["placing_gauze"]), full=False)
        s4 = next(step for step in reliable_only["steps"] if step["step_id"] == "S4")
        self.assertEqual(s4["status"], "Chưa đủ bằng chứng")
        self.assertEqual(s4["replay"], [{"start_s": 0.0, "end_s": 2.0}])
        self.assertNotIn("dự đoán yếu hoặc bị che", s4["reason"])

        rows = timeline(["placing_gauze"])
        rows[0][5] = "uncertain"
        uncertain_only = self.score(rows, full=False)
        s4_weak = next(step for step in uncertain_only["steps"] if step["step_id"] == "S4")
        self.assertEqual(s4_weak["status"], "Chưa đủ bằng chứng")
        self.assertEqual(s4_weak["replay"], [{"start_s": 0.0, "end_s": 2.0}])
        self.assertIn("dự đoán yếu hoặc bị che", s4_weak["reason"])


if __name__ == "__main__":
    unittest.main()
