"""Connect the PPO training loop to the Java engine via RCON + file IPC.

M2 rollout: 
  1. Send `/envmod ai <ticks>` to the server (RCON)
  2. Server runs ticks with ONNX inference, writes observations + actions to JSONL
  3. Trainer reads the JSONL, runs PPO update
  4. Hot-swap the updated ONNX model into the server
  5. Repeat

This is the simplest possible connection for M2. A shared-memory ring buffer (spec §2 ipc/)
is M2+ optimization.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import socket
import struct
import time

import numpy as np

from trainer.ppo import PPOTrainer
from trainer.model import CATEGORICAL_HEADS, OBS_DIM, GRU_HIDDEN


class RconClient:
    """Minimal RCON client for sending commands to the Minecraft server."""

    def __init__(self, host: str, port: int, password: str) -> None:
        self.sock = socket.create_connection((host, port), timeout=5)
        self._send(1, 3, password)  # SERVERDATA_AUTH
        resp = self._recv()
        if resp[0] == -1:
            raise ConnectionError("RCON auth failed")

    def _send(self, req_id: int, pkt_type: int, body: str) -> None:
        payload = body.encode("utf-8")
        size = 4 + 4 + len(payload) + 2
        self.sock.sendall(struct.pack("<iii", size, req_id, pkt_type) + payload + b"\x00\x00")

    def _recv(self) -> tuple[int, int, str]:
        raw_len = self._recv_exact(4)
        size = struct.unpack("<i", raw_len)[0]
        body = self._recv_exact(size)
        req_id, pkt_type = struct.unpack("<ii", body[:8])
        text = body[8:-2].decode("utf-8", errors="replace")
        return req_id, pkt_type, text

    def _recv_exact(self, n: int) -> bytes:
        data = b""
        while len(data) < n:
            chunk = self.sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Connection closed")
            data += chunk
        return data

    def command(self, cmd: str) -> str:
        self._send(2, 2, cmd)
        _, _, text = self._recv()
        return text

    def close(self) -> None:
        self.sock.close()


def read_env_output(path: pathlib.Path, start_line: int) -> list[dict]:
    """Reads environment transition lines from the server's output JSONL."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines[start_line:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def training_loop(
    rcon_host: str,
    rcon_port: int,
    rcon_pass: str,
    run_dir: str,
    num_updates: int,
    ticks_per_rollout: int,
) -> None:
    trainer = PPOTrainer(run_dir)
    run_path = pathlib.Path(run_dir)
    env_output = run_path / "env_transitions.jsonl"
    onnx_path = run_path / "policy_current.onnx"

    # Export initial (random) model
    from trainer.model import GruActorCritic, export_onnx
    export_onnx(trainer.model, str(onnx_path), opset=17)

    rcon = RconClient(rcon_host, rcon_port, rcon_pass)
    print(f"RCON connected: {rcon_host}:{rcon_port}")

    for update in range(num_updates):
        trainer.update_count += 1
        start = time.time()

        # 1. Start a rollout on the server
        rcon.command(f"envmod ai {ticks_per_rollout}")

        # 2. Wait for the server to finish (poll for completion)
        #    In M2 simplified version, we wait a fixed time based on measured TPS.
        #    A proper implementation uses a completion signal file.
        wait_seconds = ticks_per_rollout / 20.0  # minimum at vanilla 20 TPS
        time.sleep(max(wait_seconds, 1.0))

        # 3. Read transitions from the environment output
        transitions = read_env_output(env_output, 0)
        if not transitions:
            print(f"[update {update}] No transitions received, skipping")
            continue

        # 4. Build training batch from transitions
        obs = np.array([t["obs"] for t in transitions], dtype=np.float32)
        kit_ids = np.zeros(len(transitions), dtype=np.int64)
        rewards = np.array([t.get("reward", 0.0) for t in transitions], dtype=np.float32)
        terminated = np.array([t.get("terminated", t.get("done", False)) for t in transitions])
        truncated = np.array([t.get("truncated", False) for t in transitions])

        # 5. PPO update
        actions = [t.get("actions", {}) for t in transitions]
        values = trainer.rollout_values(obs, kit_ids)
        advantages, returns = trainer.compute_gae(rewards, values, terminated, truncated)
        old_log_probs = np.zeros(len(transitions), dtype=np.float32)
        metrics = trainer.ppo_update(obs, kit_ids, actions, old_log_probs,
                                     advantages, returns, values[:len(transitions)])
        metrics["rollout_ticks"] = len(transitions)
        metrics["wall_time_s"] = round(time.time() - start, 2)
        trainer.log_metrics(metrics)

        # 6. Export updated model for hot-swap
        export_onnx(trainer.model, str(onnx_path), opset=17)

        if (update + 1) % 10 == 0:
            trainer.save_checkpoint(trainer.update_count)

    rcon.close()
    trainer.save_checkpoint(trainer.update_count)
    print(f"Training complete: {num_updates} updates")


def main() -> None:
    parser = argparse.ArgumentParser(prog="train", description="McRLTrainer PPO with engine")
    parser.add_argument("command", choices=["train", "resume", "benchmark"])
    parser.add_argument("--dir", type=str, default="runs/m2")
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--ticks", type=int, default=256)
    parser.add_argument("--rcon-host", type=str, default="127.0.0.1")
    parser.add_argument("--rcon-port", type=int, default=25575)
    parser.add_argument("--rcon-pass", type=str, default="envmod")
    args = parser.parse_args()

    if args.command == "train":
        training_loop(args.rcon_host, args.rcon_port, args.rcon_pass,
                      args.dir, args.updates, args.ticks)
    elif args.command == "benchmark":
        from trainer.cli import cmd_benchmark
        cmd_benchmark(args)
    else:
        print(f"Command '{args.command}' not yet implemented")


if __name__ == "__main__":
    main()
