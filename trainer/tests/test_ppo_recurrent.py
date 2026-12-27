"""Recurrent PPO must replay the behavior policy before the first update."""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trainer.model import CATEGORICAL_HEADS, GRU_HIDDEN, OBS_DIM  # noqa: E402
from trainer.ppo import PPOTrainer  # noqa: E402


class RecurrentPpoTest(unittest.TestCase):
    def test_behavior_replay_matches_before_update(self) -> None:
        trainer = PPOTrainer(str(ROOT / "tests" / "_ppo_tmp"))
        length = 80
        rng = np.random.default_rng(0)
        obs = rng.normal(size=(length, OBS_DIM)).astype(np.float32)
        kit_ids = np.zeros(length, dtype=np.int64)
        actions = []
        for _ in range(length):
            action = {f"a{idx}": int(rng.integers(0, size)) for idx, size in enumerate(CATEGORICAL_HEADS.values())}
            action["dyaw"] = float(np.tanh(rng.normal()))
            action["dpitch"] = float(np.tanh(rng.normal()))
            actions.append(action)
        terminated = np.zeros(length, dtype=bool)
        truncated = np.zeros(length, dtype=bool)
        terminated[39] = True
        truncated[-1] = True
        rewards = rng.normal(scale=0.05, size=length).astype(np.float32)
        values = trainer.rollout_values(obs, kit_ids, terminated, truncated)
        advantages, returns = trainer.compute_gae(rewards, values, terminated, truncated)

        action_tensors, cont = trainer._action_tensors(actions)
        ended = np.logical_or(terminated, truncated)
        first = trainer.replay_behavior(obs, kit_ids, action_tensors, cont, ended)
        second = trainer.replay_behavior(obs, kit_ids, action_tensors, cont, ended)
        self.assertLess(float((first["log_prob"] - second["log_prob"]).abs().max()), 1e-5)
        self.assertEqual(tuple(first["hidden"].shape), (length, GRU_HIDDEN))
        # Episode boundary clears the hidden state used by the next step.
        self.assertTrue(torch.allclose(first["hidden"][40], torch.zeros(GRU_HIDDEN), atol=1e-6))

        metrics = trainer.ppo_update(
            obs, kit_ids, actions, np.zeros(length, dtype=np.float32),
            advantages, returns, values[:length], terminated, truncated)
        self.assertLess(metrics["approx_kl"], 0.2)
        self.assertGreaterEqual(metrics["clip_fraction"], 0.0)
        self.assertLessEqual(metrics["clip_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
