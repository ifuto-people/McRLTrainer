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

HEAD_NAMES = list(CATEGORICAL_HEADS.keys())
TARGET_KL = 0.03
CHUNKS_PER_BATCH = 8

# ── Hyperparameters (spec §9.2) ──
GAMMA = 0.997
GAE_LAMBDA = 0.95
POLICY_CLIP = 0.2
VALUE_CLIP = 0.2
VALUE_CLIP_ENABLED = False
ADV_STD_FLOOR = 0.05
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

    def load_checkpoint(self, path: pathlib.Path) -> bool:
        state_path = path / "trainer_state.pt" if path.is_dir() else path
        if not state_path.is_file():
            return False
        payload = torch.load(state_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.update_count = int(payload.get("update_count", 0))
        self.ent_coef = float(payload.get("ent_coef", self.ent_coef))
        print(f"Checkpoint loaded: {state_path}")
        return True

    def latest_checkpoint(self) -> pathlib.Path | None:
        root = self.run_dir / "policy"
        if not root.is_dir():
            return None
        found = sorted(root.glob("step_*/trainer_state.pt"), key=lambda p: p.stat().st_mtime)
        return found[-1] if found else None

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
        """GAE for Sword episodes.
        Death, timeout, and double-KO are terminals: bootstrap with 0.
        Technical truncation may bootstrap with V(s_T).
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
        terminated: np.ndarray | None = None,
        truncated: np.ndarray | None = None,
    ) -> dict:
        """Recurrent PPO update. Behavior log-probs are replayed before any gradient step."""
        del old_log_probs  # rollout files do not store behavior log-probs
        T = len(obs)
        if terminated is None:
            terminated = np.zeros(T, dtype=bool)
        if truncated is None:
            truncated = np.zeros(T, dtype=bool)
        ended = np.logical_or(terminated, truncated)

        advantages_t = torch.FloatTensor(advantages)
        adv_std = advantages_t.std(unbiased=False)
        advantages_t = (advantages_t - advantages_t.mean()) / torch.clamp(adv_std, min=ADV_STD_FLOOR)
        returns_t = torch.FloatTensor(returns)
        old_values_t = torch.FloatTensor(old_values)
        action_tensors, cont_actions = self._action_tensors(actions)

        behavior = self.replay_behavior(obs, kit_ids, action_tensors, cont_actions, ended)
        old_log_prob_t = behavior["log_prob"]
        hidden_in = behavior["hidden"]

        clip_fracs = []
        entropies = []
        approx_kls = []
        value_losses = []
        policy_losses = []
        chunks = self._chunks(T)
        stop = False

        self.model.train()
        for _epoch in range(PPO_EPOCHS):
            order = np.random.permutation(len(chunks))
            for batch_start in range(0, len(order), CHUNKS_PER_BATCH):
                batch_ids = [int(chunk_id) for chunk_id in order[batch_start:batch_start + CHUNKS_PER_BATCH]]
                if not batch_ids:
                    continue
                loss, stats = self._batch_loss(
                    obs, kit_ids, action_tensors, cont_actions, ended,
                    advantages_t, returns_t, old_values_t, old_log_prob_t, hidden_in,
                    [chunks[chunk_id] for chunk_id in batch_ids])
                kl_vals = [stats["kl"]]
                clip_vals = [stats["clip"]]
                ent_vals = [stats["entropy"]]
                v_vals = [stats["value"]]
                p_vals = [stats["policy"]]
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), GRAD_CLIP)
                self.optimizer.step()
                policy_losses.append(float(np.mean(p_vals)))
                value_losses.append(float(np.mean(v_vals)))
                entropies.append(float(np.mean(ent_vals)))
                approx_kls.append(float(np.mean(kl_vals)))
                clip_fracs.append(float(np.mean(clip_vals)))
                if float(np.mean(kl_vals)) > TARGET_KL:
                    stop = True
                    break
            if stop:
                break

        target_var = float(np.var(returns))
        if target_var < 1e-4:
            explained = None
        else:
            explained = float(1.0 - np.var(returns - old_values) / target_var)
        return {
            "policy_loss": np.mean(policy_losses) if policy_losses else 0.0,
            "value_loss": np.mean(value_losses) if value_losses else 0.0,
            "entropy": np.mean(entropies) if entropies else 0.0,
            "approx_kl": np.mean(approx_kls) if approx_kls else 0.0,
            "clip_fraction": np.mean(clip_fracs) if clip_fracs else 0.0,
            "explained_variance": explained,
        }

    def replay_behavior(
        self,
        obs: np.ndarray,
        kit_ids: np.ndarray,
        action_tensors: dict[str, torch.Tensor],
        cont_actions: torch.Tensor,
        ended: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        """Recompute behavior log-probs and pre-step GRU hidden states."""
        log_probs = []
        hiddens = []
        hidden = torch.zeros(1, 1, GRU_HIDDEN)
        self.model.eval()
        with torch.no_grad():
            for t in range(len(obs)):
                hiddens.append(hidden.reshape(-1).clone())
                obs_t = torch.FloatTensor(obs[t]).view(1, 1, -1)
                kit_t = torch.LongTensor([int(kit_ids[t])])
                out = self.model(obs_t, kit_t, hidden)
                log_prob, _entropy = self._step_log_prob(out, action_tensors, cont_actions, t)
                log_probs.append(log_prob.reshape(()))
                hidden = torch.zeros(1, 1, GRU_HIDDEN) if bool(ended[t]) else out["hidden_out"]
        self.model.train()
        return {
            "log_prob": torch.stack(log_probs),
            "hidden": torch.stack(hiddens),
        }

    def _action_tensors(self, actions: list[dict]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        def get_action(action: dict, name: str, idx: int) -> int:
            return int(action.get(name, action.get(f"a{idx}", 0)))

        action_tensors = {}
        for idx, (name, size) in enumerate(CATEGORICAL_HEADS.items()):
            vals = [min(max(get_action(action, name, idx), 0), size - 1) for action in actions]
            action_tensors[name] = torch.LongTensor(vals)
        yaw = [float(action.get("mouse_yaw", action.get("dyaw", 0.0))) for action in actions]
        pitch = [float(action.get("mouse_pitch", action.get("dpitch", 0.0))) for action in actions]
        cont = torch.FloatTensor(list(zip(yaw, pitch)))
        return action_tensors, cont

    def _chunks(self, length: int) -> list[tuple[int, int]]:
        return [(start, min(start + CHUNK_LENGTH, length)) for start in range(0, length, CHUNK_LENGTH)]

    def _batch_loss(
        self,
        obs: np.ndarray,
        kit_ids: np.ndarray,
        action_tensors: dict[str, torch.Tensor],
        cont_actions: torch.Tensor,
        ended: np.ndarray,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
        old_log_probs: torch.Tensor,
        hidden_in: torch.Tensor,
        spans: list[tuple[int, int]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        max_len = max(end - start for start, end in spans)
        batch = len(spans)
        hidden = torch.stack([hidden_in[start] for start, _end in spans]).view(1, batch, GRU_HIDDEN)
        policy_terms = []
        value_terms = []
        entropy_terms = []
        kl_terms = []
        clip_terms = []
        for offset in range(max_len):
            active = []
            index = []
            for row, (start, end) in enumerate(spans):
                t = start + offset
                if t >= end:
                    continue
                if offset > 0 and bool(ended[t - 1]):
                    hidden[:, row, :] = 0
                active.append(row)
                index.append(t)
            if not active:
                continue
            rows = torch.LongTensor(active)
            steps = torch.LongTensor(index)
            obs_t = torch.FloatTensor(obs[index]).unsqueeze(1)
            kit_t = torch.LongTensor(kit_ids[index])
            out = self.model(obs_t, kit_t, hidden[:, rows, :])
            hidden = hidden.clone()
            hidden[:, rows, :] = out["hidden_out"]
            new_log_prob, entropy = self._step_log_prob(out, action_tensors, cont_actions, steps)
            value = out["value"].reshape(-1)
            adv = advantages[steps]
            ratio = torch.exp(new_log_prob - old_log_probs[steps])
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - POLICY_CLIP, 1 + POLICY_CLIP) * adv
            policy_terms.append(-torch.min(surr1, surr2))
            entropy_terms.append(entropy)
            ret = returns[steps]
            if VALUE_CLIP_ENABLED:
                old = old_values[steps]
                clipped = old + torch.clamp(value - old, -VALUE_CLIP, VALUE_CLIP)
                value_terms.append(0.5 * torch.max((value - ret) ** 2, (clipped - ret) ** 2))
            else:
                value_terms.append(0.5 * (value - ret) ** 2)
            with torch.no_grad():
                log_ratio = new_log_prob - old_log_probs[steps]
                kl_terms.append(((torch.exp(log_ratio) - 1) - log_ratio))
                clip_terms.append(((ratio - 1).abs() > POLICY_CLIP).float())
        policy_loss = torch.cat(policy_terms).mean()
        value_loss = torch.cat(value_terms).mean()
        # Summed head entropy is ~10; average keeps the 0.01 coefficient from overwhelming the policy loss.
        entropy = torch.cat(entropy_terms).mean() / (len(HEAD_NAMES) + 2)
        loss = policy_loss + 0.5 * value_loss - self.ent_coef * entropy
        return loss, {
            "policy": float(policy_loss.detach()),
            "value": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "kl": float(torch.cat(kl_terms).mean()),
            "clip": float(torch.cat(clip_terms).mean()),
        }

    def _step_log_prob(
        self,
        out: dict,
        action_tensors: dict[str, torch.Tensor],
        cont_actions: torch.Tensor,
        index: torch.Tensor | int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(index, int):
            index = torch.LongTensor([index])
            squeeze = True
        else:
            squeeze = False
        log_prob = torch.zeros(index.shape[0])
        entropy = torch.zeros(index.shape[0])
        for name in HEAD_NAMES:
            logits = out["logits"][name].reshape(index.shape[0], -1)
            dist = torch.distributions.Categorical(logits=logits)
            log_prob = log_prob + dist.log_prob(action_tensors[name][index])
            entropy = entropy + dist.entropy()
        mean = out["cont_mean"].reshape(index.shape[0], -1)
        log_std = out["cont_log_std"].reshape(index.shape[0], -1)
        normal = torch.distributions.Normal(mean, log_std.exp())
        action = cont_actions[index].clamp(-1 + 1e-6, 1 - 1e-6)
        pre_tanh = torch.atanh(action)
        cont_log_prob = normal.log_prob(pre_tanh) - torch.log(1 - action.pow(2))
        log_prob = log_prob + cont_log_prob.sum(dim=-1)
        entropy = entropy + normal.entropy().sum(dim=-1)
        if squeeze:
            return log_prob.reshape(()), entropy.reshape(())
        return log_prob, entropy

    def rollout_values(self, obs: np.ndarray, kit_ids: np.ndarray,
                       terminated: np.ndarray | None = None,
                       truncated: np.ndarray | None = None) -> np.ndarray:
        """Critic values along a rollout, carrying GRU hidden state."""
        values = np.zeros(len(obs) + 1, dtype=np.float32)
        hidden = torch.zeros(1, 1, GRU_HIDDEN)
        self.model.eval()
        with torch.no_grad():
            for t in range(len(obs)):
                obs_t = torch.FloatTensor(obs[t]).view(1, 1, -1)
                kit_t = torch.LongTensor([int(kit_ids[t])])
                out = self.model(obs_t, kit_t, hidden)
                values[t] = float(out["value"].reshape(-1)[0])
                ended = False
                if terminated is not None and bool(terminated[t]):
                    ended = True
                if truncated is not None and bool(truncated[t]):
                    ended = True
                hidden = torch.zeros(1, 1, GRU_HIDDEN) if ended else out["hidden_out"]
            if len(obs) > 0:
                values[len(obs)] = values[len(obs) - 1]
        self.model.train()
        return values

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
