"""Train the sword policy on finished /testai fights.

/testai writes one episode per fight. Death is often noticed after the last
stored frame, so the recorded terminal reward stays 0. This script restores
the win/loss from the final HP, then runs the same recurrent PPO update as
the sword trainer and exports policy_current.onnx for the next /testai.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAINER = ROOT / "trainer"
RUN_DIR = ROOT / "runs" / "sword_v1"
INBOX = RUN_DIR / "testai_inbox"
CONSUMED = INBOX / "consumed"
ENGINE = ROOT / "engine"
ACCEPTED = RUN_DIR / "testai_policy" / "trainer_state.pt"
BASE_CHECKPOINT = RUN_DIR / "policy" / "step_69247" / "trainer_state.pt"
LEARNING_RATE = 3e-5
MAX_ACTION_CHANGE = 0.08
MAX_MOUSE_SHIFT = 0.04

sys.path.insert(0, str(TRAINER / "src"))

SELF_HP = 0
ENEMY_VISIBLE = 128
ENEMY_HP = 139


def policy_actions(transition: dict) -> dict:
    action = dict(transition.get("actions", {}))
    action["dyaw"] = float(transition.get("dyaw", action.get("dyaw", 0.0)))
    action["dpitch"] = float(transition.get("dpitch", action.get("dpitch", 0.0)))
    return action


def read_episode(path: pathlib.Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if len(row.get("obs", [])) != 450:
            return []
        rows.append(row)
    return rows


def terminal_from_hp(rows: list[dict]) -> float | None:
    """Return +1 if the AI won, -1 if it lost, or None when the result is unclear."""
    if not rows:
        return None
    last = rows[-1]
    recorded = float(last.get("reward_term", 0.0))
    if recorded > 0.0 or recorded < 0.0:
        return recorded
    if last.get("truncated") and not last.get("terminated") and not last.get("done"):
        return None
    ai_hp = float(last["obs"][SELF_HP])
    visible = [row for row in rows if float(row["obs"][ENEMY_VISIBLE]) > 0.5]
    if not visible:
        return -1.0 if ai_hp <= 1.5 else None
    enemy_hp = float(visible[-1]["obs"][ENEMY_HP])
    if enemy_hp <= 1.25 and ai_hp >= enemy_hp + 0.4:
        return 1.0
    if ai_hp <= 1.25 and enemy_hp >= ai_hp + 0.4:
        return -1.0
    return None


def label_episode(rows: list[dict]) -> tuple[list[dict], float | None]:
    labeled = [dict(row) for row in rows]
    term = terminal_from_hp(labeled)
    if term is None or not labeled:
        return labeled, None
    last = labeled[-1]
    old_term = float(last.get("reward_term", 0.0))
    last["reward"] = float(last.get("reward", 0.0)) - old_term + term
    last["reward_term"] = term
    last["terminated"] = True
    last["done"] = True
    last["truncated"] = False
    return labeled, term


def pending_files(inbox: pathlib.Path) -> list[pathlib.Path]:
    if not inbox.is_dir():
        return []
    return sorted(path for path in inbox.glob("episode_*.jsonl") if path.is_file())


def load_training_model(trainer) -> None:
    import torch

    source = ACCEPTED if ACCEPTED.is_file() else BASE_CHECKPOINT
    if not source.is_file() or not trainer.load_checkpoint(source):
        raise SystemExit(f"policy checkpoint missing: {source}")
    trainer.optimizer = torch.optim.Adam(trainer.model.parameters(), lr=LEARNING_RATE)


def action_drift(trainer, rows: list[dict]) -> tuple[float, float]:
    import torch
    from trainer.model import GRU_HIDDEN

    changed = 0
    mouse = 0.0
    hidden = torch.zeros(1, 1, GRU_HIDDEN)
    trainer.model.eval()
    with torch.no_grad():
        for row in rows:
            obs = torch.tensor(row["obs"], dtype=torch.float32).view(1, 1, -1)
            out = trainer.model(obs, torch.tensor([0]), hidden)
            hidden = out["hidden_out"]
            pred = [int(out["logits"][name].argmax()) for name in ("move_x", "move_z", "jump", "lmb")]
            stored = [int(row["actions"].get(f"a{idx}", 0)) for idx in range(4)]
            if pred != stored:
                changed += 1
            mean = torch.tanh(out["cont_mean"]).reshape(-1)
            mouse += abs(float(mean[0]) - float(row.get("dyaw", 0.0)))
            mouse += abs(float(mean[1]) - float(row.get("dpitch", 0.0)))
    count = max(1, len(rows))
    return changed / count, mouse / (2 * count)


def export_policy(trainer, onnx_path: pathlib.Path) -> None:
    from trainer.model import export_onnx

    export_onnx(trainer.model, str(onnx_path), opset=17)
    data = onnx_path.with_name("policy_current.onnx.data")
    for dest_dir in (ENGINE, ENGINE / "run", RUN_DIR):
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "policy_current.onnx"
        if dest.resolve() != onnx_path.resolve():
            shutil.copy2(onnx_path, dest)
        dest_data = dest.with_name("policy_current.onnx.data")
        if data.is_file() and dest_data.resolve() != data.resolve():
            shutil.copy2(data, dest_data)


def backup_policy(onnx_path: pathlib.Path) -> None:
    backup = RUN_DIR / "backup_before_testai"
    backup.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for src in (onnx_path, onnx_path.with_name("policy_current.onnx.data")):
        if src.is_file():
            shutil.copy2(src, backup / f"{stamp}_{src.name}")


def train_once(files: list[pathlib.Path]) -> dict:
    from trainer.ppo import PPOTrainer

    episodes = []
    wins = losses = skipped = 0
    used = []
    for path in files:
        rows = read_episode(path)
        if len(rows) < 8:
            skipped += 1
            continue
        labeled, term = label_episode(rows)
        if term == 1.0:
            wins += 1
        elif term == -1.0:
            losses += 1
        episodes.append(labeled)
        used.append(path)
    transitions = [row for episode in episodes for row in episode]
    if len(transitions) < 64 or (wins + losses) == 0:
        return {"trained": False, "frames": len(transitions), "wins": wins, "losses": losses, "skipped": skipped}

    onnx_path = RUN_DIR / "policy_current.onnx"
    engine_onnx = ENGINE / "policy_current.onnx"
    source = engine_onnx if engine_onnx.is_file() else onnx_path
    policy_mtime = source.stat().st_mtime
    kept_episodes = []
    kept_used = []
    wins = losses = 0
    for path, episode in zip(used, episodes):
        stamp = path.stem.split("_")[-1]
        recorded_at = int(stamp) / 1000.0 if stamp.isdigit() else path.stat().st_mtime
        if recorded_at + 1.0 < policy_mtime:
            skipped += 1
            continue
        kept_episodes.append(episode)
        kept_used.append(path)
        term = float(episode[-1].get("reward_term", 0.0))
        if term == 1.0:
            wins += 1
        elif term == -1.0:
            losses += 1
    episodes = kept_episodes
    used = kept_used
    transitions = [row for episode in episodes for row in episode]
    if len(transitions) < 64 or (wins + losses) == 0:
        return {"trained": False, "frames": len(transitions), "wins": wins, "losses": losses, "skipped": skipped}

    trainer = PPOTrainer(str(RUN_DIR))
    load_training_model(trainer)
    import trainer.ppo as ppo_mod
    ppo_mod.PPO_EPOCHS = 1

    obs = np.array([row["obs"] for row in transitions], dtype=np.float32)
    kit_ids = np.zeros(len(transitions), dtype=np.int64)
    rewards = np.array([row.get("reward", 0.0) for row in transitions], dtype=np.float32)
    terminated = np.array([bool(row.get("terminated", row.get("done", False))) for row in transitions])
    truncated = np.array([bool(row.get("truncated", False)) for row in transitions])
    actions = [policy_actions(row) for row in transitions]
    values = trainer.rollout_values(obs, kit_ids, terminated, truncated)
    advantages, returns = trainer.compute_gae(rewards, values, terminated, truncated)
    loss_adv = []
    cursor = 0
    for episode in episodes:
        end = cursor + len(episode)
        if float(episode[-1].get("reward_term", 0.0)) < 0.0:
            loss_adv.append(float(np.mean(advantages[cursor:end])))
        cursor = end
    metrics = trainer.ppo_update(
        obs, kit_ids, actions, np.zeros(len(transitions), dtype=np.float32),
        advantages, returns, values[:len(transitions)], terminated, truncated)
    probe = episodes[-1][: min(240, len(episodes[-1]))]
    changed, mouse_shift = action_drift(trainer, probe)
    if changed > MAX_ACTION_CHANGE or mouse_shift > MAX_MOUSE_SHIFT:
        load_training_model(trainer)
        return {
            "trained": False,
            "rejected": True,
            "frames": len(transitions),
            "wins": wins,
            "losses": losses,
            "action_change": changed,
            "mouse_shift": mouse_shift,
            "loss_advantage": float(np.mean(loss_adv)) if loss_adv else 0.0,
        }
    backup_policy(source)
    export_policy(trainer, onnx_path)
    trainer.update_count += 1
    ACCEPTED.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(trainer.update_count)
    import torch
    torch.save({
        "model": trainer.model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "update_count": trainer.update_count,
        "ent_coef": trainer.ent_coef,
    }, ACCEPTED)
    trainer.log_metrics({
        "source": "testai",
        "frames": len(transitions),
        "wins": wins,
        "losses": losses,
        "loss_advantage": float(np.mean(loss_adv)) if loss_adv else 0.0,
        **{key: float(value) for key, value in metrics.items() if isinstance(value, (int, float)) and value is not None},
    })
    CONSUMED.mkdir(parents=True, exist_ok=True)
    for path in used:
        dest = CONSUMED / path.name
        if path.resolve() != dest.resolve():
            path.replace(dest)
    return {
        "trained": True,
        "frames": len(transitions),
        "wins": wins,
        "losses": losses,
        "skipped": skipped,
        "loss_advantage": float(np.mean(loss_adv)) if loss_adv else 0.0,
        "approx_kl": float(metrics.get("approx_kl") or 0.0),
        "action_change": changed,
        "mouse_shift": mouse_shift,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=8.0)
    args = parser.parse_args()
    while True:
        files = pending_files(INBOX)
        if not files and not ACCEPTED.is_file():
            files = pending_files(CONSUMED)
        if files:
            result = train_once(files)
            print(json.dumps(result), flush=True)
        elif not args.watch:
            print(json.dumps({"trained": False, "frames": 0, "wins": 0, "losses": 0}), flush=True)
        if not args.watch:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
