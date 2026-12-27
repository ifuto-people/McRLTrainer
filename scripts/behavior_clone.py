"""Behavior-clone the GRU policy from Quantum sword teacher transitions.

Categorical heads use cross-entropy. Mouse uses MSE between tanh(mean) and the
recorded delta. Sequences keep GRU state, matching rollout inference.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer" / "src"))

from trainer.model import CATEGORICAL_HEADS, GRU_HIDDEN, GruActorCritic, export_onnx
from trainer.ppo import PPOTrainer

HEADS = list(CATEGORICAL_HEADS.items())


def load_episodes(path: pathlib.Path) -> list[list[dict]]:
    episodes: list[list[dict]] = []
    current: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        current.append(row)
        if row.get("terminated") or row.get("truncated") or row.get("done"):
            if len(current) >= 8:
                episodes.append(current)
            current = []
    if len(current) >= 8:
        episodes.append(current)
    return episodes


def chunk_batch(episodes: list[list[dict]], length: int, count: int, rng: np.random.Generator):
    obs = np.zeros((count, length, 450), dtype=np.float32)
    actions = {name: np.zeros((count, length), dtype=np.int64) for name, _ in HEADS}
    mouse = np.zeros((count, length, 2), dtype=np.float32)
    mask = np.zeros((count, length), dtype=np.float32)
    for i in range(count):
        episode = episodes[int(rng.integers(0, len(episodes)))]
        start = 0 if len(episode) <= length else int(rng.integers(0, len(episode) - length + 1))
        piece = episode[start:start + length]
        for t, row in enumerate(piece):
            obs[i, t] = np.asarray(row["obs"], dtype=np.float32)
            stored = row.get("actions", {})
            for idx, (name, size) in enumerate(HEADS):
                actions[name][i, t] = min(max(int(stored.get(f"a{idx}", 0)), 0), size - 1)
            mouse[i, t, 0] = float(row.get("dyaw", 0.0))
            mouse[i, t, 1] = float(row.get("dpitch", 0.0))
            mask[i, t] = 1.0
    return obs, actions, mouse, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", default=str(ROOT / "runs" / "sword_v1"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lmb-weight", type=float, default=8.0)
    parser.add_argument("--move-x-weight", type=float, default=0.4)
    args = parser.parse_args()

    episodes = load_episodes(pathlib.Path(args.data))
    if not episodes:
        raise SystemExit("no teacher episodes")
    clicks = sum(1 for ep in episodes for row in ep if int(row.get("actions", {}).get("a3", 0)) == 1)
    frames = sum(len(ep) for ep in episodes)
    print(f"episodes={len(episodes)} frames={frames} clicks={clicks}")

    trainer = PPOTrainer(args.run)
    if args.checkpoint:
        if not trainer.load_checkpoint(pathlib.Path(args.checkpoint)):
            raise SystemExit(f"checkpoint missing: {args.checkpoint}")
    model = trainer.model
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(7)
    weights = {"move_x": args.move_x_weight, "move_z": 2.0, "jump": 1.5, "lmb": args.lmb_weight}
    ema = {name: param.detach().clone() for name, param in model.named_parameters()}
    ema_decay = 0.995

    for epoch in range(args.epochs):
        total = 0.0
        for _ in range(args.steps):
            obs, actions, mouse, mask = chunk_batch(episodes, 64, 16, rng)
            obs_t = torch.from_numpy(obs)
            mask_t = torch.from_numpy(mask)
            hidden = torch.zeros(1, obs_t.shape[0], GRU_HIDDEN)
            kit = torch.zeros(obs_t.shape[0], dtype=torch.int64)
            out = model(obs_t, kit, hidden)
            loss = obs_t.new_zeros(())
            denom = mask_t.sum().clamp_min(1.0)
            for name, _size in HEADS:
                logits = out["logits"][name]
                target = torch.from_numpy(actions[name])
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
                loss = loss + weights.get(name, 0.05) * (ce.reshape_as(mask_t) * mask_t).sum() / denom
            pred = torch.tanh(out["cont_mean"])
            mse = ((pred - torch.from_numpy(mouse)) ** 2).sum(dim=-1)
            loss = loss + 6.0 * (mse * mask_t).sum() / denom
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for name, param in model.named_parameters():
                    ema[name].mul_(ema_decay).add_(param.detach(), alpha=1.0 - ema_decay)
            total += float(loss.item())
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / args.steps:.4f}")

    run = pathlib.Path(args.run)
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(ema[name])
        model.continuous_log_std.fill_(-2.0)
    trainer.update_count = int(time.time()) % 100000
    trainer.save_checkpoint(trainer.update_count)
    onnx = run / "policy_current.onnx"
    model.eval()
    export_onnx(model, str(onnx), opset=17)
    for dest in (ROOT / "engine" / "policy_current.onnx", ROOT / "engine" / "run" / "policy_current.onnx"):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(onnx.read_bytes())
        data = onnx.with_suffix(".onnx.data")
        if data.is_file():
            dest.with_suffix(".onnx.data").write_bytes(data.read_bytes())
    print(f"cloned policy exported: {onnx}")


if __name__ == "__main__":
    main()
