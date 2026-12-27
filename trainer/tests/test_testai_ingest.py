""" /testai terminal labels must mark a loss even when the death frame was not stored. """
from __future__ import annotations

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from ingest_testai import label_episode, terminal_from_hp  # noqa: E402


def frame(ai: float, enemy: float, visible: float = 1.0, **extra) -> dict:
    obs = [0.0] * 450
    obs[0] = ai
    obs[128] = visible
    obs[139] = enemy if visible > 0.5 else 0.0
    row = {
        "obs": obs,
        "reward": 0.01,
        "reward_term": 0.0,
        "terminated": True,
        "done": True,
        "truncated": False,
    }
    row.update(extra)
    return row


class TestAiIngestTest(unittest.TestCase):
    def test_loss_gets_negative_terminal(self) -> None:
        rows = [frame(4.0, 12.0), frame(0.33, 15.4)]
        self.assertEqual(terminal_from_hp(rows), -1.0)
        labeled, term = label_episode(rows)
        self.assertEqual(term, -1.0)
        self.assertEqual(labeled[-1]["reward_term"], -1.0)
        self.assertAlmostEqual(labeled[-1]["reward"], -0.99)

    def test_win_gets_positive_terminal(self) -> None:
        rows = [frame(8.0, 3.0), frame(8.86, 0.04)]
        self.assertEqual(terminal_from_hp(rows), 1.0)

    def test_close_finish_stays_unlabeled(self) -> None:
        rows = [frame(0.50, 0.44)]
        self.assertIsNone(terminal_from_hp(rows))

    def test_truncated_quit_is_not_a_loss(self) -> None:
        rows = [frame(20.0, 20.0, terminated=False, done=False, truncated=True)]
        self.assertIsNone(terminal_from_hp(rows))


if __name__ == "__main__":
    unittest.main()
