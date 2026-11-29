"""Synthetic end-to-end checks for terminal descents and line decisions."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "line_judge"))
from auto_judge import candidate_events, judge_point  # noqa: E402


class LineJudgeTest(unittest.TestCase):
    def setUp(self):
        self.court = np.array([[100, 100], [500, 100],
                               [500, 400], [100, 400]], dtype=np.float32)
        self.background = np.full((480, 600, 3), (55, 130, 40), dtype=np.uint8)
        cv2.polylines(self.background, [self.court.astype(np.int32)],
                      True, (245, 245, 245), 6)

    def track_to(self, endpoint):
        track = [None] * 80
        for frame in range(10, 24):
            track[frame] = (300, endpoint - 12 * (23 - frame))
        return track

    def test_terminal_descent_at_safe_inside_point(self):
        events = candidate_events(self.track_to(330), self.court, 21)
        self.assertEqual([e["frame"] for e in events], [23])
        self.assertEqual(judge_point(events[0]["point_px"], self.court,
                                     self.background)[0], "IN")

    def test_white_baseline_is_review_and_clear_out_is_out(self):
        for endpoint, expected in [(402, "REVIEW"), (425, "OUT")]:
            with self.subTest(endpoint=endpoint):
                events = candidate_events(self.track_to(endpoint), self.court, 21)
                self.assertEqual(len(events), 1)
                verdict, nearest, _ = judge_point(events[0]["point_px"],
                                                   self.court, self.background)
                self.assertEqual(verdict, expected)
                self.assertTrue(nearest["found"])

    def test_visible_white_line_counts_as_inside_when_position_is_exact(self):
        verdict, nearest, _ = judge_point((300, 400), self.court,
                                          self.background, uncertainty_px=0)
        self.assertEqual(verdict, "IN")
        self.assertGreaterEqual(nearest["outer_margin_px"], 0)

    def test_no_visible_nearest_line_needs_review(self):
        blank = np.full_like(self.background, (55, 130, 40))
        verdict, nearest, _ = judge_point((300, 425), self.court, blank)
        self.assertEqual(verdict, "REVIEW")
        self.assertFalse(nearest["found"])

    def test_static_false_positive_above_court_is_ignored(self):
        track = [None] * 80
        for frame in range(10, 24):
            track[frame] = (300, 20 + 12 * (frame - 10))
        for frame in range(24, 55):
            track[frame] = (300, 176)
        self.assertEqual(candidate_events(track, self.court, 21), [])


if __name__ == "__main__":
    unittest.main()
