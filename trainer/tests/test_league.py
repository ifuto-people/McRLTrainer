"""PFSP league sampling follows the AlphaStar main-agent mixture."""
from __future__ import annotations

import pathlib
import random
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trainer.league import League, pfsp_weight  # noqa: E402


class LeagueTest(unittest.TestCase):
    def test_hard_weight_prefers_opponents_that_beat_us(self) -> None:
        self.assertGreater(pfsp_weight(0.1), pfsp_weight(0.9))
        self.assertEqual(pfsp_weight(1.0), 0.0)

    def test_empty_pool_is_current_self_play(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            league = League(pathlib.Path(tmp))
            opponent = league.sample_opponent(random.Random(0))
            self.assertEqual(opponent["id"], "current")

    def test_forgotten_snapshot_is_sampled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            league = League(pathlib.Path(tmp))
            league.state["snapshots"] = [{
                "id": "step_10",
                "path": "league/snapshots/step_10/policy.onnx",
                "elo": 1200.0,
                "games": 10,
                "wins": 1.0,
            }]
            rng = random.Random(1)
            kinds = [league.sample_opponent(rng)["id"] for _ in range(400)]
            self.assertIn("step_10", kinds)
            self.assertIn("current", kinds)
            self.assertGreater(kinds.count("step_10"), kinds.count("current") * 0.4)

    def test_result_updates_win_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            league = League(pathlib.Path(tmp))
            league.state["snapshots"] = [{
                "id": "step_10",
                "path": "league/snapshots/step_10/policy.onnx",
                "elo": 1200.0,
                "games": 0,
                "wins": 0.0,
            }]
            league.record_result("step_10", 0.0)
            self.assertEqual(league.snapshots()[0]["games"], 1)
            self.assertLess(league.win_rate(league.snapshots()[0]), 0.5)


if __name__ == "__main__":
    unittest.main()
