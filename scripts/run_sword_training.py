"""Sword kit optimal reward configuration and long-running PPO training.

Reward design (2026-12-27 Sword spec):
  - Terminal: win=+1.0, loss=-1.0, timeout/double-KO=0.0
  - HP-difference PBRS with terminal Phi=0
  - Annealed explore damage: alpha * 0.5 * (dealt - 0.8 * taken) / 20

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

SNAPSHOT_SEED = 10

REWARD_CONFIG = {
    "terminal_win": 1.0,
    "terminal_lose": -1.0,
    "terminal_timeout": 0.0,
    "terminal_double_ko": 0.0,
    "c_phi": 0.5,
    "c_dmg": 0.5,
    "w_taken": 0.8,
    "alpha_init": 1.0,
    "alpha_min": 0.1,
    "gamma": 0.997,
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


def update_reward_state(run_dir: pathlib.Path, transitions: list[dict], update: int) -> None:
    from trainer.reward import AlphaSchedule

    state_path = run_dir / "reward_state.json"
    state = {"alpha": 1.0, "episodes": 0, "kos": 0, "steps": 0, "anneal_start": None}
    if state_path.is_file():
        state.update(json.loads(state_path.read_text(encoding="utf-8")))
    episodes = sum(1 for transition in transitions if transition.get("terminated") or transition.get("done"))
    kos = sum(1 for transition in transitions if float(transition.get("reward_term", 0.0)) > 0.0)
    state["episodes"] = int(state.get("episodes", 0)) + max(1, episodes)
    state["steps"] = int(state.get("steps", 0)) + len(transitions)
    state["kos"] = int(state.get("kos", 0)) + kos
    schedule = AlphaSchedule(state.get("anneal_start"))
    ko_rate = state["kos"] / max(1, state["episodes"])
    state["alpha"] = schedule(state["steps"], ko_rate, state["episodes"])
    state["anneal_start"] = schedule.start
    state["ko_rate"] = ko_rate
    state["update"] = update
    text = json.dumps(state, indent=2)
    state_path.write_text(text, encoding="utf-8")
    engine_state = ROOT / "engine" / "run" / "run" / "reward_state.json"
    engine_state.parent.mkdir(parents=True, exist_ok=True)
    engine_state.write_text(text, encoding="utf-8")


def policy_actions(transition: dict) -> dict:
    """Mouse deltas are stored beside the action dict, and PPO reads them from that dict."""
    action = dict(transition.get("actions", {}))
    action["dyaw"] = float(transition.get("dyaw", action.get("dyaw", 0.0)))
    action["dpitch"] = float(transition.get("dpitch", action.get("dpitch", 0.0)))
    return action


CURRICULUM_STAGES = (2.4, 3.2, 4.0, 5.0)
CURRICULUM_WINDOW = 4
CURRICULUM_KO_RATE = 0.40


def load_curriculum(run_dir: pathlib.Path) -> dict:
    path = run_dir / "curriculum.json"
    state = {"stage": 0, "spawn_distance": CURRICULUM_STAGES[0], "batch_ko_rates": []}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except json.JSONDecodeError:
            pass
    stage = int(state.get("stage", 0))
    stage = max(0, min(stage, len(CURRICULUM_STAGES) - 1))
    state["stage"] = stage
    state["spawn_distance"] = CURRICULUM_STAGES[stage]
    rates = state.get("batch_ko_rates", [])
    state["batch_ko_rates"] = [float(x) for x in rates] if isinstance(rates, list) else []
    return state


def write_curriculum(run_dir: pathlib.Path, state: dict) -> None:
    text = json.dumps(state, indent=2)
    (run_dir / "curriculum.json").write_text(text, encoding="utf-8")
    engine_path = ROOT / "engine" / "run" / "run" / "curriculum.json"
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_text(text, encoding="utf-8")


def read_batch_results(results_file: pathlib.Path) -> list[dict]:
    if not results_file.is_file():
        return []
    rows = []
    for line in results_file.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def advance_curriculum(state: dict, results: list[dict]) -> dict:
    games = len(results)
    kos = sum(1 for row in results if str(row.get("winner", "timeout")) in ("learner", "opponent"))
    rate = kos / max(1, games)
    rates = list(state.get("batch_ko_rates", []))
    rates.append(rate)
    state["batch_ko_rates"] = rates[-CURRICULUM_WINDOW:]
    stage = int(state.get("stage", 0))
    if (
        stage < len(CURRICULUM_STAGES) - 1
        and len(state["batch_ko_rates"]) >= CURRICULUM_WINDOW
        and (sum(state["batch_ko_rates"]) / len(state["batch_ko_rates"])) >= CURRICULUM_KO_RATE
    ):
        stage += 1
        state["batch_ko_rates"] = []
    state["stage"] = stage
    state["spawn_distance"] = CURRICULUM_STAGES[stage]
    state["last_kos"] = kos
    state["last_games"] = games
    state["last_ko_rate"] = rate
    return state


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Sword PPO training")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--ticks", type=int, default=2400)
    parser.add_argument("--arenas", type=int, default=4)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--dash-port", type=int, default=8765)
    parser.add_argument("--token", type=str, default="mcrl")
    parser.add_argument("--attach", action="store_true",
                        help="Use the already running dashboard and Minecraft server")
    parser.add_argument("--resume", action="store_true",
                        help="Continue update numbering and keep the current policy file")
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except Exception:
        pass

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

    dash_proc = None
    server_proc = None
    java_home = r"C:\Program Files\Eclipse Adoptium\jdk-21.0.12.101-hotspot"
    server_env = {**os.environ, "JAVA_HOME": java_home,
                  "Path": java_home + r"\bin;" + os.environ.get("Path", "")}
    stop_flag = RUN_DIR / "stop_flag"
    if stop_flag.exists():
        stop_flag.unlink()

    if not args.attach:
        dash_env = {**os.environ, "PYTHONPATH": str(TRAINER / "src")}
        dash_proc = subprocess.Popen(
            [sys.executable, str(TRAINER / "src" / "trainer" / "dashboard.py"),
             "--host", args.host, "--port", str(args.dash_port),
             "--run-dir", str(RUN_DIR), "--token", args.token],
            env=dash_env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print(f"Dashboard started (PID {dash_proc.pid})")
        server_proc = subprocess.Popen(
            [str(ENGINE / "gradlew.bat"), "runServer", "--no-daemon"],
            cwd=str(ENGINE), env=server_env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        print("Minecraft server starting...")
        time.sleep(50)
    else:
        print("Attaching to the running dashboard and Minecraft server")

    # ── RCON connect ──
    from trainer.engine_connector import RconClient
    rcon = None
    for _ in range(20):
        try:
            rcon = RconClient("127.0.0.1", 25575, "envmod")
            break
        except Exception:
            time.sleep(2)
    if rcon is None:
        raise SystemExit("RCON is not reachable on 127.0.0.1:25575")
    print("RCON connected")

    # ── PPO trainer ──
    from trainer.ppo import PPOTrainer
    from trainer.model import export_onnx, load_onnx_weights
    from trainer.league import League, publish_opponent, score_from_winner
    trainer = PPOTrainer(str(RUN_DIR))
    onnx_path = RUN_DIR / "policy_current.onnx"
    latest = trainer.latest_checkpoint()
    if args.resume and latest is not None:
        trainer.load_checkpoint(latest)
    elif args.resume and onnx_path.is_file():
        load_onnx_weights(trainer.model, str(onnx_path))
        print(f"Restored policy weights from {onnx_path}")
    elif not onnx_path.is_file():
        export_onnx(trainer.model, str(onnx_path), opset=17)
    start_update = trainer.update_count
    if args.resume and start_update <= 0:
        metrics_file = RUN_DIR / "train_metrics.jsonl"
        if metrics_file.is_file():
            for line in metrics_file.read_text(encoding="utf-8").splitlines():
                try:
                    start_update = max(start_update, int(json.loads(line).get("update", 0)))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
        trainer.update_count = start_update
    if args.resume:
        export_onnx(trainer.model, str(onnx_path), opset=17)
        trainer.save_checkpoint(start_update)
    # Copy to engine dirs
    for f in ["policy_current.onnx", "policy_current.onnx.data"]:
        src = onnx_path.with_name(f)
        if src.is_file():
            for dst in [ENGINE / f, ENGINE / "run" / f]:
                dst.write_bytes(src.read_bytes())

    transitions_file = ENGINE / "run" / "run" / "env_transitions.jsonl"
    milestones_file = ENGINE / "run" / "run" / "milestones.jsonl"
    match_file = ENGINE / "run" / "run" / "selfplay_match.json"
    results_file = ENGINE / "run" / "run" / "selfplay_results.jsonl"
    league = League(RUN_DIR)
    if not league.snapshots() and onnx_path.is_file():
        league.maybe_snapshot(SNAPSHOT_SEED, onnx_path)
    curriculum = load_curriculum(RUN_DIR)
    write_curriculum(RUN_DIR, curriculum)
    print(f"Curriculum stage={curriculum['stage']} spawn={curriculum['spawn_distance']}")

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
        for update in range(start_update + 1, start_update + args.updates + 1):
            if stop_flag.exists():
                print("Stop flag found, ending session")
                break
            trainer.update_count = update
            start = time.time()

            # 1. Start rollout
            print(f"\n--- Update {update}/{start_update + args.updates} ---")
            done_file = ENGINE / "run" / "run" / "rollout_done.txt"
            if done_file.exists():
                done_file.unlink()
            plan = league.plan_batch(args.arenas)
            for arena in plan["arenas"]:
                if arena["opponent_kind"] == "snapshot":
                    arena["opponent_path"] = publish_opponent(
                        RUN_DIR, ENGINE / "run", arena["opponent_path"], arena["opponent_id"])
                else:
                    arena["opponent_path"] = "policy_random.onnx"
            match_file.write_text(json.dumps(plan), encoding="utf-8")
            write_curriculum(RUN_DIR, curriculum)
            print(league.summary() + " opponents=" + ",".join(a["opponent_id"] for a in plan["arenas"])
                  + f" spawn={curriculum['spawn_distance']}")
            try:
                rcon.command(f"envmod ai {args.ticks} {args.arenas}")
            except Exception as e:
                print(f"RCON error: {e}")
                time.sleep(5)
                try:
                    rcon = RconClient("127.0.0.1", 25575, "envmod")
                    rcon.command(f"envmod ai {args.ticks} {args.arenas}")
                except Exception as e2:
                    print(f"RCON reconnect failed: {e2}, skipping update")
                    continue

            # 2. Wait until the sprinting batch writes rollout_done.txt
            deadline = time.time() + max(args.ticks / 5.0, 30)
            finished = False
            while time.time() < deadline:
                if stop_flag.exists():
                    print("Stop flag found, ending session")
                    break
                if done_file.is_file():
                    finished = True
                    break
                time.sleep(0.2)
            if stop_flag.exists():
                break
            if not finished:
                print("Rollout did not finish before the deadline")
                continue

            # 3. Read transitions
            if not transitions_file.is_file():
                no_transitions_count += 1
                print(f"No transitions (count: {no_transitions_count})")
                if no_transitions_count > 5 and server_proc is not None:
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

            transitions = [t for t in transitions if t.get("train", True)]
            if not transitions:
                continue

            print(f"Transitions: {len(transitions)}")
            batch_results = read_batch_results(results_file)
            for result in batch_results:
                league.record_result(str(result.get("opponent_id", "current")),
                                     score_from_winner(str(result.get("winner", "timeout"))))
            curriculum = advance_curriculum(curriculum, batch_results)
            write_curriculum(RUN_DIR, curriculum)
            print(
                f"Batch KO {curriculum['last_kos']}/{curriculum['last_games']} "
                f"next_stage={curriculum['stage']} spawn={curriculum['spawn_distance']}"
            )

            # 4. PPO update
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

            metrics = trainer.ppo_update(obs, kit_ids, actions, old_log_probs,
                                         advantages, returns, values[:len(transitions)],
                                         terminated, truncated)
            metrics["reward_mean"] = float(rewards.mean())
            metrics["reward_sum"] = float(rewards.sum())
            metrics["reward_term"] = float(np.mean([t.get("reward_term", 0.0) for t in transitions]))
            metrics["reward_pbrs"] = float(np.mean([t.get("reward_pbrs", 0.0) for t in transitions]))
            metrics["reward_explore"] = float(np.mean([t.get("reward_explore", 0.0) for t in transitions]))
            metrics["ko_rate"] = float(curriculum.get("last_ko_rate", 0.0))
            metrics["spawn_distance"] = float(curriculum.get("spawn_distance", 5.0))
            update_reward_state(RUN_DIR, transitions, trainer.update_count)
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

            trainer.save_checkpoint(update)
            snapped = league.maybe_snapshot(update, onnx_path)
            if snapped is not None:
                print(f"League snapshot: {snapped}")
            # Copy replays every 20 updates
            if update % 20 == 0:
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
        if not args.attach:
            try:
                rcon.command("stop")
            except Exception:
                pass
        if rcon is not None:
            rcon.close()
        if server_proc is not None:
            time.sleep(3)
            server_proc.terminate()
        if dash_proc is not None:
            dash_proc.terminate()
        trainer.save_checkpoint(trainer.update_count)
        if stop_flag.exists():
            stop_flag.unlink()
        print("Done. Checkpoint and replays are in:", RUN_DIR)


if __name__ == "__main__":
    main()
