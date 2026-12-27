"""Imitate the All-On Quantum sword teacher, fight it until about 6 wins, then self-play."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
TRAINER = ROOT / "trainer"
RUN_DIR = ROOT / "runs" / "sword_v1"
PYTHON = TRAINER / ".venv" / "Scripts" / "python.exe"
ENGINE_RUN = ENGINE / "run" / "run"
WIN_TARGET = 6

sys.path.insert(0, str(TRAINER / "src"))


def rcon():
    from trainer.engine_connector import RconClient
    return RconClient("127.0.0.1", 25575, "envmod")


def wait_done(timeout: float) -> bool:
    done = ENGINE_RUN / "rollout_done.txt"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if done.is_file():
            return True
        time.sleep(0.2)
    return False


def publish_policy() -> None:
    onnx = RUN_DIR / "policy_current.onnx"
    data = RUN_DIR / "policy_current.onnx.data"
    for dest_dir in (ENGINE, ENGINE / "run"):
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx, dest_dir / "policy_current.onnx")
        shutil.copy2(onnx, dest_dir / "policy_random.onnx")
        if data.is_file():
            shutil.copy2(data, dest_dir / "policy_current.onnx.data")
            shutil.copy2(data, dest_dir / "policy_random.onnx.data")


def collect(command: str, batches: int, ticks: int, arenas: int, out: pathlib.Path) -> dict:
    client = rcon()
    if out.exists():
        out.unlink()
    stats = {"frames": 0, "max_dealt": 0.0, "fall_frames": 0, "hits": 0, "crit_hits": 0}
    for batch in range(batches):
        done = ENGINE_RUN / "rollout_done.txt"
        if done.exists():
            done.unlink()
        print(client.command(f"envmod {command} {ticks} {arenas}"), flush=True)
        if not wait_done(max(ticks / 3.0, 50)):
            client.close()
            raise SystemExit(f"{command} batch {batch} did not finish")
        text = (ENGINE_RUN / "env_transitions.jsonl").read_text(encoding="utf-8")
        with out.open("a", encoding="utf-8") as handle:
            handle.write(text)
        for line in text.splitlines():
            row = json.loads(line)
            stats["frames"] += 1
            dealt = float(row.get("dealt", 0.0))
            stats["max_dealt"] = max(stats["max_dealt"], dealt)
            obs = row.get("obs") or []
            if len(obs) > 13 and float(obs[13]) > 0.0:
                stats["fall_frames"] += 1
            if dealt > 0.0:
                stats["hits"] += 1
                if dealt > 1.05:
                    stats["crit_hits"] += 1
        print(
            f"{command} {batch + 1}/{batches} frames={stats['frames']} "
            f"max_dealt={stats['max_dealt']:.3f} fall={stats['fall_frames']} crits={stats['crit_hits']}",
            flush=True,
        )
    client.close()
    return stats


def clone(data: pathlib.Path, checkpoint: str = "") -> None:
    cmd = [str(PYTHON), str(ROOT / "scripts" / "behavior_clone.py"), "--data", str(data), "--epochs", "6", "--steps", "300"]
    if checkpoint:
        cmd.extend(["--checkpoint", checkpoint])
    subprocess.check_call(cmd, cwd=str(ROOT))
    publish_policy()


def write_quantum_matches(arenas: int) -> None:
    plan = {
        "arenas": [
            {
                "arena": i,
                "opponent_id": "quantum",
                "opponent_kind": "quantum",
                "opponent_path": "policy_random.onnx",
                "learner_side": 1 if i % 2 == 0 else 2,
                "opponent_trainable": False,
            }
            for i in range(arenas)
        ]
    }
    ENGINE_RUN.mkdir(parents=True, exist_ok=True)
    (ENGINE_RUN / "selfplay_match.json").write_text(json.dumps(plan), encoding="utf-8")
    curriculum = {"stage": 0, "spawn_distance": 2.4, "batch_ko_rates": []}
    text = json.dumps(curriculum, indent=2)
    (RUN_DIR / "curriculum.json").write_text(text, encoding="utf-8")
    (ENGINE_RUN / "curriculum.json").write_text(text, encoding="utf-8")


def fight_quantum(trainer, arenas: int, ticks: int) -> tuple[int, list[dict]]:
    write_quantum_matches(arenas)
    done = ENGINE_RUN / "rollout_done.txt"
    if done.exists():
        done.unlink()
    client = rcon()
    print(client.command(f"envmod ai {ticks} {arenas}"), flush=True)
    client.close()
    if not wait_done(max(ticks / 3.0, 50)):
        raise SystemExit("quantum fight did not finish")
    results = []
    results_file = ENGINE_RUN / "selfplay_results.jsonl"
    for line in results_file.read_text(encoding="utf-8").splitlines():
        results.append(json.loads(line))
    wins = sum(1 for row in results if row.get("winner") == "learner")
    transitions = []
    for line in (ENGINE_RUN / "env_transitions.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("train", True):
            transitions.append(row)
    if transitions:
        import numpy as np
        obs = np.array([t["obs"] for t in transitions], dtype=np.float32)
        kit_ids = np.zeros(len(transitions), dtype=np.int64)
        rewards = np.array([t.get("reward", 0.0) for t in transitions], dtype=np.float32)
        terminated = np.array([t.get("terminated", t.get("done", False)) for t in transitions])
        truncated = np.array([t.get("truncated", False) for t in transitions])
        actions = [policy_actions(t) for t in transitions]
        values = trainer.rollout_values(obs, kit_ids, terminated, truncated)
        advantages, returns = trainer.compute_gae(rewards, values, terminated, truncated)
        old_log_probs = np.zeros(len(transitions), dtype=np.float32)
        trainer.ppo_update(obs, kit_ids, actions, old_log_probs, advantages, returns, values[:len(transitions)], terminated, truncated)
        from trainer.model import export_onnx
        export_onnx(trainer.model, str(RUN_DIR / "policy_current.onnx"), opset=17)
        publish_policy()
        trainer.save_checkpoint(trainer.update_count)
    return wins, results


def policy_actions(transition: dict) -> dict:
    action = dict(transition.get("actions", {}))
    action["dyaw"] = float(transition.get("dyaw", action.get("dyaw", 0.0)))
    action["dpitch"] = float(transition.get("dpitch", action.get("dpitch", 0.0)))
    return action


def main() -> None:
    from trainer.ppo import PPOTrainer

    print("All On教師の模倣を集めます", flush=True)
    stats = collect("imitate", 3, 700, 8, RUN_DIR / "imitation_allon.jsonl")
    print(json.dumps(stats), flush=True)
    if stats["fall_frames"] <= 0 or stats["crit_hits"] <= 0:
        raise SystemExit("All On teacher did not record fall distance or crit damage")

    trainer = PPOTrainer(str(RUN_DIR))
    latest = trainer.latest_checkpoint()
    checkpoint = str(latest) if latest is not None else ""
    print("All On教師の動きをクローンします", flush=True)
    clone(RUN_DIR / "imitation_allon.jsonl", checkpoint)

    print("学習側の軌跡に教師ラベルを付け直します", flush=True)
    dagger = collect("dagger", 2, 700, 8, RUN_DIR / "imitation_allon_dagger.jsonl")
    print(json.dumps(dagger), flush=True)
    merged = RUN_DIR / "imitation_allon_merged.jsonl"
    merged.write_text(
        (RUN_DIR / "imitation_allon.jsonl").read_text(encoding="utf-8")
        + (RUN_DIR / "imitation_allon_dagger.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    latest = trainer.latest_checkpoint()
    clone(merged, str(latest) if latest is not None else "")
    trainer = PPOTrainer(str(RUN_DIR))
    latest = trainer.latest_checkpoint()
    if latest is not None:
        trainer.load_checkpoint(latest)

    wins = 0
    update = 0
    print("All On Botとの対戦を始めます", flush=True)
    while wins < WIN_TARGET and update < 40:
        update += 1
        trainer.update_count = update
        batch_wins, results = fight_quantum(trainer, 8, 800)
        wins += batch_wins
        print(f"update {update} batch_wins={batch_wins} total_wins={wins} results={results}", flush=True)
    if wins < WIN_TARGET:
        raise SystemExit(f"only {wins} wins against All On")

    print(f"{wins}勝したのでSelfPlayに切り替えます", flush=True)
    subprocess.Popen(
        [str(PYTHON), str(ROOT / "scripts" / "run_sword_training.py"), "--attach", "--resume", "--updates", "30", "--ticks", "800", "--arenas", "4"],
        cwd=str(ROOT),
    )


if __name__ == "__main__":
    main()
