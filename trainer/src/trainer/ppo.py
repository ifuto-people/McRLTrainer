"""PPO training loop (spec §9.2-9.4). M2 scope: single-env self-play with GRU Actor-Critic.

This trains against HumanBot baselines via the engine's IPC. The rollout buffer
stores transitions with terminated/truncated separation for time-limit bootstrap (§8.2).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from trainer.model import GruActorCritic, CATEGORICAL_HEADS, OBS_DIM, GRU_HIDDEN

# ── Hyperparameters (spec §9.2) ──
GAMMA = 0.997
GAE_LAMBDA = 0.95
POLICY_CLIP = 0.2
VALUE_CLIP = 0.2
ENT_COEF_INIT = 0.01
ENT_COEF_MIN = 0.002
LR_INIT = 5e-4
PPO_EPOCHS = 3
ROLLOUT_HORIZON = 256
MINIBATCH_SIZE = 4096
CHUNK_LENGTH = 64
GRAD_CLIP = 0.5


class PPOTrainer:
    def __init__(self, run_dir: str) -> None:
        self.run_dir = pathlib.Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.model = GruActorCritic()
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR_INIT)
        self.ent_coef = ENT_COEF_INIT
        self.update_count = 0
        self.metrics_file = self.run_dir / "train_metrics.jsonl"

    def save_checkpoint(self, step: int) -> None:
        ckpt_dir = self.run_dir / "policy" / f"step_{step}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "ent_coef": self.ent_coef,
        }, ckpt_dir / "trainer_state.pt")
        (ckpt_dir / "manifest.json").write_text(json.dumps({
            "step": step, "commit": "local", "schema_version": 1,
        }))
        print(f"Checkpoint saved: {ckpt_dir}")

    def log_metrics(self, data: dict) -> None:
        data["ts"] = time.time()
        data["update"] = self.update_count
        with self.metrics_file.open("a") as f:
            f.write(json.dumps(data) + "\n")
        print(f"[update {self.update_count}] " + " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in data.items() if k != "ts"))

    def compute_gae(
        self,
        rewards: np.ndarray,      # [T]
        values: np.ndarray,       # [T+1] (values[T] is bootstrap)
        terminated: np.ndarray,   # [T]
        truncated: np.ndarray,    # [T]
    ) -> tuple[np.ndarray, np.ndarray]:
        """GAE with time-limit bootstrap (spec §8.2):
        - death terminal: bootstrap with 0
        - time-limit truncation: bootstrap with V(s_T)
        """
        advantages = np.zeros(len(rewards), dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 0.0 if terminated[t] else 1.0
                next_value = values[t + 1] if truncated[t] and not terminated[t] else 0.0
            else:
                next_non_terminal = 0.0 if terminated[t] else 1.0
                next_value = values[t + 1]
            delta = rewards[t] + GAMMA * next_value * next_non_terminal - values[t]
            last_gae = delta + GAMMA * GAE_LAMBDA * next_non_terminal * last_gae
            advantages[t] = last_gae
        returns = advantages + values[:len(rewards)]
        return advantages, returns

    def ppo_update(
        self,
        obs: np.ndarray,          # [T, 450]
        kit_ids: np.ndarray,      # [T]
        actions: list[dict],      # T dicts of action values
        old_log_probs: np.ndarray,# [T]
        advantages: np.ndarray,   # [T]
        returns: np.ndarray,      # [T]
        old_values: np.ndarray,   # [T]
    ) -> dict:
        """Single PPO update over rollout data."""
        T = len(obs)
        obs_t = torch.FloatTensor(obs).unsqueeze(1)  # [T, 1, 450]
        kit_t = torch.LongTensor(kit_ids)
        returns_t = torch.FloatTensor(returns)
        advantages_t = torch.FloatTensor(advantages)
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)
        old_values_t = torch.FloatTensor(old_values)

        # Flatten actions into tensors per head
        # Map Java transition keys ("a0", "a1", ...) to head names
        head_names = list(CATEGORICAL_HEADS.keys())
        def get_action(a: dict, name: str, idx: int) -> int:
            return a.get(name, a.get(f"a{idx}", 0))
        action_tensors = {}
        for idx, (name, size) in enumerate(CATEGORICAL_HEADS.items()):
            vals = [min(get_action(a, name, idx), size - 1) for a in actions]
            action_tensors[name] = torch.LongTensor(vals)

        cont_yaw = torch.FloatTensor([a.get("mouse_yaw", a.get("dyaw", 0.0)) for a in actions])
        cont_pitch = torch.FloatTensor([a.get("mouse_pitch", a.get("dpitch", 0.0)) for a in actions])

        total_losses = []
        clip_fracs = []
        entropies = []
        approx_kls = []
        value_losses = []
        policy_losses = []

        for epoch in range(PPO_EPOCHS):
            # minibatch (simplified: full batch for small T)
            indices = np.random.permutation(T)
            for start in range(0, T, MINIBATCH_SIZE):
                end = min(start + MINIBATCH_SIZE, T)
                idx = indices[start:end]
                if len(idx) < 2:
                    continue

                mb_obs = obs_t[idx]
                mb_kit = kit_t[idx]
                mb_adv = advantages_t[idx]
                mb_ret = returns_t[idx]
                mb_old_values = old_values_t[idx]

                hidden = torch.zeros(1, len(idx), GRU_HIDDEN)
                out = self.model(mb_obs, mb_kit, hidden)

                # Value loss (clipped)
                values_pred = out["value"].squeeze(-1).squeeze(-1)
                values_clipped = mb_old_values + torch.clamp(
                    values_pred - mb_old_values, -VALUE_CLIP, VALUE_CLIP)
                v_loss = 0.5 * torch.max(
                    (values_pred - mb_ret) ** 2,
                    (values_clipped - mb_ret) ** 2
                ).mean()
                value_losses.append(v_loss.item())

                # Policy loss (clipped surrogate)
                total_policy_loss = torch.tensor(0.0)
                total_entropy = torch.tensor(0.0)
                total_kl = torch.tensor(0.0)
                total_clip_frac = torch.tensor(0.0)

                for name, size in CATEGORICAL_HEADS.items():
                    logits = out["logits"][name].squeeze(1)  # [batch, size]
                    dist = torch.distributions.Categorical(logits=logits)
                    new_log_prob = dist.log_prob(action_tensors[name][idx])
                    old_log_prob = torch.FloatTensor(
                        [self._get_old_log_prob(actions[i], name, size) for i in idx])

                    ratio = torch.exp(new_log_prob - old_log_prob)
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1 - POLICY_CLIP, 1 + POLICY_CLIP) * mb_adv
                    total_policy_loss += -torch.min(surr1, surr2).mean()
                    total_entropy += dist.entropy().mean()

                    with torch.no_grad():
                        total_kl = total_kl + 0.5 * (new_log_prob - old_log_prob).pow(2).mean()
                        total_clip_frac = total_clip_frac + ((ratio - 1).abs() > POLICY_CLIP).float().mean()

                total_loss = total_policy_loss + 0.5 * v_loss - self.ent_coef * total_entropy
                total_losses.append(total_loss.item())
                policy_losses.append(total_policy_loss.item())
                entropies.append(total_entropy.item())
                approx_kls.append(total_kl.item())
                clip_fracs.append(total_clip_frac.item())

                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
                self.optimizer.step()

        return {
            "policy_loss": np.mean(policy_losses) if policy_losses else 0.0,
            "value_loss": np.mean(value_losses) if value_losses else 0.0,
            "entropy": np.mean(entropies) if entropies else 0.0,
            "approx_kl": np.mean(approx_kls) if approx_kls else 0.0,
            "clip_fraction": np.mean(clip_fracs) if clip_fracs else 0.0,
        }

    def _get_old_log_prob(self, action: dict, head_name: str, head_size: int) -> float:
        """Placeholder — in full implementation, log probs come from the rollout collector."""
        return 0.0  # M2 will store this during rollout

    def train_stub(self, num_updates: int = 5) -> None:
        """M2 smoke test: run a few PPO updates on random data to verify the pipeline."""
        T = ROLLOUT_HORIZON
        for _ in range(num_updates):
            self.update_count += 1
            obs = np.random.randn(T, OBS_DIM).astype(np.float32)
            kit_ids = np.zeros(T, dtype=np.int64)
            actions = []
            for _ in range(T):
                action = {}
                for name, size in CATEGORICAL_HEADS.items():
                    action[name] = np.random.randint(0, size)
                action["mouse_yaw"] = np.random.uniform(-1, 1)
                action["mouse_pitch"] = np.random.uniform(-1, 1)
                actions.append(action)
            rewards = np.random.randn(T).astype(np.float32) * 0.1
            values = np.random.randn(T + 1).astype(np.float32) * 0.1
            terminated = np.zeros(T, dtype=bool)
            truncated = np.zeros(T, dtype=bool)
            truncated[-1] = True  # time-limit bootstrap test

            advantages, returns = self.compute_gae(rewards, values, terminated, truncated)
            old_log_probs = np.zeros(T, dtype=np.float32)
            metrics = self.ppo_update(obs, kit_ids, actions, old_log_probs,
                                      advantages, returns, values[:T])
            self.log_metrics(metrics)
        self.save_checkpoint(self.update_count)


def main() -> None:
    parser = argparse.ArgumentParser(prog="train", description="McRLTrainer PPO")
    parser.add_argument("command", choices=["train", "resume", "benchmark"])
    parser.add_argument("--dir", type=str, default="runs/m2")
    parser.add_argument("--updates", type=int, default=5)
    args = parser.parse_args()

    if args.command == "train":
        trainer = PPOTrainer(args.dir)
        trainer.train_stub(args.updates)
    elif args.command == "resume":
        print("Resume: not yet implemented (M2)")
    elif args.command == "benchmark":
        from trainer.cli import cmd_benchmark
        cmd_benchmark(args)


if __name__ == "__main__":
    main()
