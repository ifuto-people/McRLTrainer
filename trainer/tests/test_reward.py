"""Unit tests for the Sword reward spec."""
from __future__ import annotations

import math
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trainer.reward import (  # noqa: E402
    ALPHA_MIN,
    ANNEAL_STEPS,
    GAMMA,
    AlphaSchedule,
    Transition,
    discounted_sum,
    phi,
    remaining_time_obs,
    step_reward,
    terminal_reward,
)


def _hp_episode(length: int, seed: int) -> list[Transition]:
    rng = seed
    h_self = 20.0
    h_opp = 20.0
    out: list[Transition] = []
    for tick in range(length):
        rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
        dealt = 0.3 if rng % 17 == 0 and h_opp > 0 else 0.0
        rng = (1103515245 * rng + 12345) & 0x7FFFFFFF
        taken = 0.3 if rng % 19 == 0 and h_self > 0 else 0.0
        h_self2 = max(0.0, h_self - taken)
        h_opp2 = max(0.0, h_opp - dealt)
        done = tick == length - 1 or h_self2 <= 0.0 or h_opp2 <= 0.0
        out.append(Transition(h_self, h_opp, h_self2, h_opp2, dealt, taken, done))
        if done:
            break
        h_self, h_opp = h_self2, h_opp2
    return out


class RewardSpecTest(unittest.TestCase):
    def test_terminal_cases(self) -> None:
        self.assertEqual(terminal_reward(4.0, 0.0, True), 1.0)
        self.assertEqual(terminal_reward(0.0, 4.0, True), -1.0)
        self.assertEqual(terminal_reward(8.0, 9.0, True), 0.0)
        self.assertEqual(terminal_reward(0.0, 0.0, True), 0.0)
        self.assertEqual(terminal_reward(8.0, 9.0, False), 0.0)

    def test_pbrs_discounted_sum_is_minus_initial_phi(self) -> None:
        for length in (600, 1200, 12000):
            episode = _hp_episode(length, seed=7 + length)
            pbrs = [step_reward(step, alpha=0.0)[1]["pbrs"] for step in episode]
            expected = -phi(episode[0].h_self, episode[0].h_opp)
            self.assertAlmostEqual(discounted_sum(pbrs), expected, places=12)

    def test_zero_alpha_is_zero_sum_without_terminal(self) -> None:
        step = Transition(20.0, 20.0, 19.2, 18.5, 1.5, 0.8, False)
        a, _ = step_reward(step, alpha=0.0)
        mirrored = Transition(20.0, 20.0, 18.5, 19.2, 0.8, 1.5, False)
        b, _ = step_reward(mirrored, alpha=0.0)
        self.assertAlmostEqual(a + b, 0.0, places=12)

    def test_no_damage_draw_return_is_zero(self) -> None:
        episode = [
            Transition(20.0, 20.0, 20.0, 20.0, 0.0, 0.0, False),
            Transition(20.0, 20.0, 20.0, 20.0, 0.0, 0.0, True),
        ]
        rewards = [step_reward(step, alpha=1.0)[0] for step in episode]
        self.assertAlmostEqual(discounted_sum(rewards), 0.0, places=12)

    def test_alpha_schedule_gate_and_floor(self) -> None:
        schedule = AlphaSchedule()
        self.assertEqual(schedule(10, 0.9, 100), 1.0)
        self.assertEqual(schedule(20, 0.29, 5000), 1.0)
        self.assertEqual(schedule(30, 0.30, 5000), 1.0)
        self.assertEqual(schedule.start, 30)
        mid = schedule(30 + ANNEAL_STEPS // 2, 0.0, 0)
        self.assertAlmostEqual(mid, 0.55, places=6)
        self.assertAlmostEqual(schedule(30 + ANNEAL_STEPS, 0.0, 0), ALPHA_MIN, places=6)
        self.assertAlmostEqual(schedule(30 + ANNEAL_STEPS * 2, 1.0, 9000), ALPHA_MIN, places=6)

    def test_remaining_time_observation(self) -> None:
        self.assertEqual(remaining_time_obs(0, 12000), 1.0)
        self.assertAlmostEqual(remaining_time_obs(11700, 12000), 0.5)
        self.assertEqual(remaining_time_obs(12000, 12000), 0.0)

    def test_gae_does_not_leak_across_terminal(self) -> None:
        from trainer.ppo import PPOTrainer
        import numpy as np

        trainer = PPOTrainer.__new__(PPOTrainer)
        rewards = np.array([0.1, 0.2, 1.0, 0.4], dtype=np.float32)
        values = np.array([0.0, 0.0, 0.0, 0.0, 9.0], dtype=np.float32)
        terminated = np.array([False, False, True, False])
        truncated = np.array([False, False, False, False])
        advantages, _ = trainer.compute_gae(rewards, values, terminated, truncated)
        self.assertAlmostEqual(float(advantages[2]), 1.0, places=5)
        self.assertGreater(float(advantages[3]), 0.0)
        leaked = 1.0 + GAMMA * 0.4
        self.assertFalse(math.isclose(float(advantages[2]), leaked, rel_tol=0.0, abs_tol=1e-4))


if __name__ == "__main__":
    unittest.main()
