"""Collect Quantum sword teacher fights and keep the merged transition file."""
from __future__ import annotations

import json
import pathlib
import shutil
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "trainer" / "src"))
from trainer.engine_connector import RconClient

ENGINE_RUN = ROOT / "engine" / "run" / "run"
OUT = ROOT / "runs" / "sword_v1" / "imitation_transitions.jsonl"


def wait_done(timeout: float) -> bool:
    done = ENGINE_RUN / "rollout_done.txt"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if done.is_file():
            return True
        time.sleep(0.2)
    return False


def main() -> None:
    batches = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    arenas = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    command = sys.argv[4] if len(sys.argv) > 4 else "imitate"
    rcon = RconClient("127.0.0.1", 25575, "envmod")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    for batch in range(batches):
        done = ENGINE_RUN / "rollout_done.txt"
        if done.exists():
            done.unlink()
        print(rcon.command(f"envmod {command} {ticks} {arenas}"))
        if not wait_done(max(ticks / 4.0, 40)):
            raise SystemExit(f"imitation batch {batch} did not finish")
        src = ENGINE_RUN / "env_transitions.jsonl"
        text = src.read_text(encoding="utf-8")
        with OUT.open("a", encoding="utf-8") as handle:
            handle.write(text)
        results = ENGINE_RUN / "selfplay_results.jsonl"
        wins = {"learner": 0, "opponent": 0, "draw": 0, "timeout": 0}
        dealt = 0.0
        for line in results.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            wins[row.get("winner", "timeout")] = wins.get(row.get("winner", "timeout"), 0) + 1
        for line in text.splitlines():
            row = json.loads(line)
            dealt += float(row.get("dealt", 0.0))
        print(f"batch {batch + 1}/{batches} lines={text.count(chr(10))} dealt_sum={dealt:.1f} results={wins}")
        shutil.copy2(src, OUT.with_name(f"imitation_batch_{batch}.jsonl"))
    rcon.close()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
