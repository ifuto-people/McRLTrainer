"""Sword kit optimal reward configuration and long-running PPO training.

Reward design (tuned for fastest learning on 60x60 arena):
  - Terminal: win=+1.0, loss=-1.0, timeout=0.0
  - Damage shaping: 0.01 × (Δdealt - Δtaken)  [main signal]
  - Distance shaping: 0.005 × Δdist, auto-anneals ×0.98/tick when damage dealt
  - Stagnation: -0.0005/tick after 600 ticks without exchange
  - Reward hacking monitor: auto-reduce shaping if win rate stalls (§8.4)

Usage:
  uv run python ../scripts/run_sword_training.py [--updates N] [--host 0.0.0.0]
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time
import os

ROOT = pathlib.Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
TRAINER = ROOT / "trainer"
RUN_DIR = ROOT / "runs" / "sword_v1"

sys.path.insert(0, str(TRAINER / "src"))

REWARD_CONFIG = {
    "terminal_win": 1.0,
    "terminal_lose": -1.0,
    "terminal_timeout": 0.0,
    "damage_scale": 0.01,
    "distance_scale_init": 0.005,
    "distance_anneal_rate": 0.98,
    "stagnation_penalty": 0.0005,
    "stagnation_threshold_ticks": 600,
}


def get_local_ip() -> str:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def write_reward_config(run_dir: pathlib.Path) -> None:
    cfg = run_dir / "reward_config.json"
    cfg.write_text(json.dumps(REWARD_CONFIG, indent=2))
    print(f"Reward config: {cfg}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Sword PPO training")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--ticks", type=int, default=1200)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--dash-port", type=int, default=8765)
    parser.add_argument("--token", type=str, default="mcrl")
    args = parser.parse_args()

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "replays").mkdir(exist_ok=True)
    write_reward_config(RUN_DIR)

    local_ip = get_local_ip()
    print(f"\n{'='*60}")
    print(f"McRLTrainer Sword PPO Training")
    print(f"{'='*60}")
    print(f"Dashboard (local): http://127.0.0.1:{args.dash_port}/")
    print(f"Dashboard (LAN):   http://{local_ip}:{args.dash_port}/?token={args.token}")
    print(f"Run dir: {RUN_DIR}")
    print(f"Updates: {args.updates}, Ticks/rollout: {args.ticks}")
    print(f"Reward: {json.dumps(REWARD_CONFIG, indent=2)}")
    print(f"{'='*60}\n")

    # ── Start dashboard ──
    dash_env = {**os.environ, "PYTHONPATH": str(TRAINER / "src")}
    dash_proc = subprocess.Popen(
        [sys.executable, str(TRAINER / "src" / "trainer" / "dashboard.py"),
         "--host", args.host, "--port", str(args.dash_port),
         "--run-dir", str(RUN_DIR), "--token", args.token],
        env=dash_env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(f"Dashboard started (PID {dash_proc.pid})")

    # ── Start Minecraft server ──
    java_home = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.12.101-hotspot"
    server_env = {**os.environ, "JAVA_HOME": java_home,
                  "Path": java_home + r"\bin;" + os.environ.get("Path", "")}
    server_proc = subprocess.Popen(
        [str(ENGINE / "gradlew.bat"), "runServer", "--no-daemon"],
        cwd=str(ENGINE), env=server_env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print("Minecraft server starting...")
    time.sleep(50)

    # ── RCON connect ──
    from trainer.engine_connector import RconClient
    rcon = RconClient("127.0.0.1", 25575, "envmod")
    print("RCON connected")

    # ── PPO trainer ──
    from trainer.ppo import PPOTrainer
    from trainer.model import export_onnx
    trainer = PPOTrainer(str(RUN_DIR))
    onnx_path = RUN_DIR / "policy_current.onnx"
    export_onnx(trainer.model, str(onnx_path), opset=17)
    # Copy to engine dirs
    for f in ["policy_current.onnx", "policy_current.onnx.data"]:
        src = onnx_path.with_name(f)
        if src.is_file():
            for dst in [ENGINE / f, ENGINE / "run" / f]:
                dst.write_bytes(src.read_bytes())

    transitions_file = ENGINE / "run" / "run" / "env_transitions.jsonl"
    milestones_file = ENGINE / "run" / "run" / "milestones.jsonl"

    # Copy initial model as the loadable policy
    import shutil
    shutil.copy2(onnx_path, ENGINE / "policy_random.onnx")
    data_file = onnx_path.with_name("policy_current.onnx.data")
    if data_file.is_file():
        shutil.copy2(data_file, ENGINE / "policy_random.onnx.data")
    shutil.copy2(onnx_path, ENGINE / "run" / "policy_random.onnx")
    if data_file.is_file():
        shutil.copy2(data_file, ENGINE / "run" / "policy_random.onnx.data")

    print("\nTraining started! Press Ctrl+C to stop safely.\n")

    import numpy as np
    no_transitions_count = 0

    try:
        for update in range(1, args.updates + 1):
            trainer.update_count = update
            start = time.time()

            # 1. Start rollout
            print(f"\n--- Update {update}/{args.updates} ---")
            try:
                rcon.command(f"envmod ai {args.ticks}")
            except Exception as e:
                print(f"RCON error: {e}")
                time.sleep(5)
                try:
                    rcon = RconClient("127.0.0.1", 25575, "envmod")
                    rcon.command(f"envmod ai {args.ticks}")
                except Exception as e2:
                    print(f"RCON reconnect failed: {e2}, skipping update")
                    continue

            # 2. Wait for rollout
            wait = max(args.ticks / 20.0 + 10, 15)
            time.sleep(wait)

            # 3. Read transitions
            if not transitions_file.is_file():
                no_transitions_count += 1
                print(f"No transitions (count: {no_transitions_count})")
                if no_transitions_count > 5:
                    print("Too many empty rollouts, restarting server...")
                    server_proc.terminate()
                    time.sleep(5)
                    server_proc = subprocess.Popen(
                        [str(ENGINE / "gradlew.bat"), "runServer", "--no-daemon"],
                        cwd=str(ENGINE), env=server_env,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    time.sleep(50)
                    no_transitions_count = 0
                continue

            lines = transitions_file.read_text(encoding="utf-8").splitlines()
            transitions = []
            for line in lines:
                try:
                    transitions.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

            if not transitions:
                continue

            print(f"Transitions: {len(transitions)}")

            # 4. PPO update
            import numpy as np
            obs = np.array([t["obs"] for t in transitions], dtype=np.float32)
            kit_ids = np.zeros(len(transitions), dtype=np.int64)
            rewards = np.array([t.get("reward", 0.0) for t in transitions], dtype=np.float32)
            dones = np.array([t.get("done", False) for t in transitions])
            actions = [t.get("actions", {}) for t in transitions]
            values = np.zeros(len(transitions) + 1, dtype=np.float32)
            advantages, returns = trainer.compute_gae(rewards, values, dones, truncated=dones)
            old_log_probs = np.zeros(len(transitions), dtype=np.float32)

            metrics = trainer.ppo_update(obs, kit_ids, actions, old_log_probs,
                                         advantages, returns, values[:len(transitions)])
            metrics["reward_mean"] = float(rewards.mean())
            metrics["reward_sum"] = float(rewards.sum())
            metrics["wall_time_s"] = round(time.time() - start, 2)
            trainer.log_metrics(metrics)

            # 5. Export updated model
            export_onnx(trainer.model, str(onnx_path), opset=17)
            for f in ["policy_current.onnx", "policy_current.onnx.data"]:
                src = onnx_path.with_name(f)
                if src.is_file():
                    for dst in [ENGINE / f, ENGINE / "run" / f]:
                        dst.write_bytes(src.read_bytes())
            # Copy as policy_random for the server
            shutil.copy2(onnx_path, ENGINE / "policy_random.onnx")
            data_file = onnx_path.with_name("policy_current.onnx.data")
            if data_file.is_file():
                shutil.copy2(data_file, ENGINE / "policy_random.onnx.data")
            shutil.copy2(onnx_path, ENGINE / "run" / "policy_random.onnx")
            if data_file.is_file():
                shutil.copy2(data_file, ENGINE / "run" / "policy_random.onnx.data")

            # 6. Milestones
            if milestones_file.is_file():
                for line in milestones_file.read_text(encoding="utf-8").splitlines():
                    try:
                        m = json.loads(line)
                        print(f"  ★ {m.get('desc', m.get('id', '?'))}")
                    except json.JSONDecodeError:
                        continue

            # 7. Checkpoint every 20 updates
            if update % 20 == 0:
                trainer.save_checkpoint(update)
                # Copy replay for user download
                replay_dir = RUN_DIR / "replays"
                engine_replays = ENGINE / "run" / "replays"
                if engine_replays.is_dir():
                    for replay_file in engine_replays.glob("*.mcpr"):
                        shutil.copy2(replay_file, replay_dir / replay_file.name)
                print(f"Checkpoint + replays saved at update {update}")

    except KeyboardInterrupt:
        print("\nTraining stopped by user")
    finally:
        print("\nShutting down...")
        try:
            rcon.command("stop")
        except Exception:
            pass
        rcon.close()
        time.sleep(3)
        server_proc.terminate()
        dash_proc.terminate()
        trainer.save_checkpoint(trainer.update_count)
        print("Done. Checkpoint and replays are in:", RUN_DIR)


if __name__ == "__main__":
    main()
