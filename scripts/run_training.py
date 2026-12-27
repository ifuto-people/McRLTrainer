"""One-click PPO training runner: starts server, runs training loop, monitors milestones."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
TRAINER = ROOT / "trainer"
RUN_DIR = ROOT / "runs" / "m2"

# resolve from script location
sys.path.insert(0, str(TRAINER / "src"))
from trainer.ppo import PPOTrainer
from trainer.model import GruActorCritic, export_onnx
from trainer.engine_connector import RconClient


def main() -> None:
    num_updates = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    ticks_per_rollout = int(sys.argv[2]) if len(sys.argv) > 2 else 600

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    trainer = PPOTrainer(str(RUN_DIR))
    onnx_path = RUN_DIR / "policy_current.onnx"

    # Export initial model
    export_onnx(trainer.model, str(onnx_path), opset=17)
    # Copy to engine working dir
    for f in ["policy_current.onnx", "policy_current.onnx.data"]:
        src = onnx_path.with_name(f)
        if src.is_file():
            (ENGINE / f).write_bytes(src.read_bytes())
    print(f"Initial model exported: {onnx_path}")

    # Start server
    print("Starting Minecraft server...")
    env_vars = {"JAVA_HOME": r"C:\Program Files\Eclipse Adoptium\jdk-21.0.12.101-hotspot"}
    full_env = {**dict(__import__("os").environ), **env_vars}
    env_vars["Path"] = env_vars["JAVA_HOME"] + r"\bin;" + full_env.get("Path", "")
    full_env["Path"] = env_vars["Path"]

    server_proc = subprocess.Popen(
        [str(ENGINE / "gradlew.bat"), "runServer", "--no-daemon"],
        cwd=str(ENGINE),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=full_env,
    )
    print("Waiting for server boot...")
    time.sleep(45)

    # RCON connect
    rcon = RconClient("127.0.0.1", 25575, "envmod")
    print("RCON connected")

    # Engine writes transitions to engine/run/env_transitions.jsonl
    transitions_file = ENGINE / "run" / "env_transitions.jsonl"
    milestones_file = ENGINE / "run" / "milestones.jsonl"

    try:
        for update in range(1, num_updates + 1):
            trainer.update_count = update
            start = time.time()

            # 1. Start rollout
            print(f"\n=== Update {update}/{num_updates} ===")
            try:
                rcon.command(f"envmod ai {ticks_per_rollout}")
            except Exception as e:
                print(f"RCON error: {e}, reconnecting...")
                rcon.close()
                time.sleep(5)
                rcon = RconClient("127.0.0.1", 25575, "envmod")
                rcon.command(f"envmod ai {ticks_per_rollout}")

            # 2. Wait for completion (ticks / TPS + margin)
            wait = max(ticks_per_rollout / 20.0 + 10, 15)
            print(f"Waiting {wait:.0f}s for rollout...")
            time.sleep(wait)

            # 3. Read transitions
            if transitions_file.is_file():
                lines = transitions_file.read_text(encoding="utf-8").splitlines()
                transitions = []
                for line in lines:
                    try:
                        transitions.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
                print(f"Read {len(transitions)} transitions")
            else:
                print("No transitions file, skipping")
                continue

            if not transitions:
                continue

            # 4. PPO update
            import numpy as np
            obs = np.array([t["obs"] for t in transitions], dtype=np.float32)
            kit_ids = np.zeros(len(transitions), dtype=np.int64)
            rewards = np.array([t.get("reward", 0.0) for t in transitions], dtype=np.float32)
            terminated = np.array([t.get("terminated", t.get("done", False)) for t in transitions])
            truncated = np.array([t.get("truncated", False) for t in transitions])
            actions = [t.get("actions", {}) for t in transitions]
            values = trainer.rollout_values(obs, kit_ids)
            advantages, returns = trainer.compute_gae(rewards, values, terminated, truncated)
            old_log_probs = np.zeros(len(transitions), dtype=np.float32)

            metrics = trainer.ppo_update(obs, kit_ids, actions, old_log_probs,
                                         advantages, returns, values[:len(transitions)])
            metrics["reward_mean"] = float(rewards.mean())
            metrics["reward_sum"] = float(rewards.sum())
            metrics["wall_time_s"] = round(time.time() - start, 2)
            trainer.log_metrics(metrics)

            # 5. Export updated model + copy to engine
            export_onnx(trainer.model, str(onnx_path), opset=17)
            for f in ["policy_current.onnx", "policy_current.onnx.data"]:
                src = onnx_path.with_name(f)
                if src.is_file():
                    (ENGINE / f).write_bytes(src.read_bytes())
                    (ENGINE / "run" / f).write_bytes(src.read_bytes())

            # 6. Check milestones
            if milestones_file.is_file():
                for line in milestones_file.read_text(encoding="utf-8").splitlines():
                    try:
                        m = json.loads(line)
                        print(f"  ★ MILESTONE: {m.get('desc', m.get('id', '?'))}")
                    except json.JSONDecodeError:
                        continue

            if (update) % 5 == 0:
                trainer.save_checkpoint(update)

    except KeyboardInterrupt:
        print("\nTraining interrupted")
    finally:
        try:
            rcon.command("stop")
        except Exception:
            pass
        rcon.close()
        time.sleep(3)
        server_proc.terminate()
        trainer.save_checkpoint(trainer.update_count)
        print("Done")


if __name__ == "__main__":
    main()
