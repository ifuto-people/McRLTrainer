"""Fight analysis remembers the recent close, predicts ahead, and drops confidence when wrong."""
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from fight_analysis import FightAnalysis  # noqa: E402


def frame(dist: float, visible: float = 1.0, side_vel: float = 0.0) -> list[float]:
    obs = [0.0] * 450
    obs[0] = 20.0
    obs[128] = visible
    obs[129] = dist
    obs[134] = side_vel
    obs[135] = dist
    obs[136] = 1.0
    obs[137] = 1.0
    obs[139] = 20.0 if visible > 0.5 else 0.0
    return obs


class FightAnalysisTest(unittest.TestCase):
    def test_recent_close_and_prediction(self) -> None:
        analysis = FightAnalysis()
        obs = frame(4.0)
        for step in range(12):
            obs = frame(4.0 - 0.1 * step)
            analysis.apply(obs)
        self.assertGreater(obs[148], 0.05)
        self.assertGreater(obs[151], 0.05)
        self.assertLess(obs[152] * 8.0, obs[135])
        self.assertGreater(obs[156], 0.5)

    def test_wrong_prediction_lowers_accuracy(self) -> None:
        analysis = FightAnalysis()
        obs = frame(4.0)
        for step in range(10):
            obs = frame(4.0 - 0.08 * step)
            analysis.apply(obs)
        steady = obs[156]
        obs = frame(6.5, side_vel=0.4)
        analysis.apply(obs)
        self.assertLess(obs[156], steady)
        self.assertGreater(obs[155], 0.05)

    def test_hidden_enemy_lowers_confidence(self) -> None:
        analysis = FightAnalysis()
        visible = frame(3.0)
        for _ in range(8):
            visible = frame(3.0)
            analysis.apply(visible)
        before = visible[146]
        hidden = frame(3.0, visible=0.0)
        for _ in range(10):
            hidden = frame(3.0, visible=0.0)
            analysis.apply(hidden)
        self.assertLess(hidden[146], before)
        self.assertEqual(hidden[128], 0.0)


if __name__ == "__main__":
    unittest.main()
