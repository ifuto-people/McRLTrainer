"""AlphaStar main-agent league sampling for sword self-play.

Main-agent mixture from Vinyals et al., Nature 2019:
  35% current self-play,
  50% PFSP against every past snapshot,
  15% PFSP against forgotten snapshots the current policy no longer beats.
PFSP uses f_hard(x) = (1 - x)^2, where x is the current policy's win rate.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import shutil
from typing import Any

SNAPSHOT_EVERY = 10
POOL_CAP = 16
ELO_K = 32.0
ELO_INIT = 1200.0
FORGOTTEN_WINRATE = 0.30
PFSP_POWER = 2.0


def pfsp_weight(win_rate: float, power: float = PFSP_POWER) -> float:
    clipped = min(1.0, max(0.0, win_rate))
    return (1.0 - clipped) ** power


def elo_expected(rating: float, opponent: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((opponent - rating) / 400.0))


class League:
    def __init__(self, run_dir: pathlib.Path) -> None:
        self.run_dir = pathlib.Path(run_dir)
        self.root = self.run_dir / "league"
        self.snapshot_dir = self.root / "snapshots"
        self.state_path = self.root / "state.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.state = self._load()

    def _load(self) -> dict[str, Any]:
        if self.state_path.is_file():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {
            "current_elo": ELO_INIT,
            "snapshots": [],
        }

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def snapshots(self) -> list[dict[str, Any]]:
        return list(self.state.get("snapshots", []))

    def win_rate(self, snapshot: dict[str, Any]) -> float:
        games = float(snapshot.get("games", 0))
        wins = float(snapshot.get("wins", 0.0))
        # Beta(1,1) prior keeps an unseen snapshot near 50% so PFSP still samples it.
        return (wins + 1.0) / (games + 2.0)

    def forgotten(self) -> list[dict[str, Any]]:
        forgotten = []
        for snapshot in self.snapshots():
            if int(snapshot.get("games", 0)) >= 4 and self.win_rate(snapshot) <= FORGOTTEN_WINRATE:
                forgotten.append(snapshot)
        return forgotten

    def sample_pfsp(self, candidates: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
        weights = [pfsp_weight(self.win_rate(item)) for item in candidates]
        total = sum(weights)
        if total <= 0.0:
            return candidates[rng.randrange(len(candidates))]
        pick = rng.random() * total
        for item, weight in zip(candidates, weights):
            pick -= weight
            if pick <= 0.0:
                return item
        return candidates[-1]

    def sample_opponent(self, rng: random.Random) -> dict[str, Any]:
        pool = self.snapshots()
        if not pool:
            return {"id": "current", "kind": "self"}
        roll = rng.random()
        forgotten = self.forgotten()
        if roll < 0.35 or (roll >= 0.85 and not forgotten):
            return {"id": "current", "kind": "self"}
        if roll < 0.85:
            chosen = self.sample_pfsp(pool, rng)
            return {"id": chosen["id"], "kind": "snapshot", "path": chosen["path"]}
        chosen = self.sample_pfsp(forgotten, rng)
        return {"id": chosen["id"], "kind": "snapshot", "path": chosen["path"]}

    def plan_batch(self, arenas: int, rng: random.Random | None = None) -> dict[str, Any]:
        rng = rng or random.Random()
        arenas_plan = []
        for index in range(arenas):
            opponent = self.sample_opponent(rng)
            learner_side = 1 if rng.random() < 0.5 else 2
            arenas_plan.append({
                "arena": index,
                "opponent_id": opponent["id"],
                "opponent_kind": opponent["kind"],
                "opponent_path": opponent.get("path", "policy_random.onnx"),
                "learner_side": learner_side,
                "opponent_trainable": opponent["kind"] == "self",
            })
        return {"arenas": arenas_plan}

    def record_result(self, opponent_id: str, score: float) -> None:
        if opponent_id == "current":
            return
        for snapshot in self.state["snapshots"]:
            if snapshot["id"] != opponent_id:
                continue
            snapshot["games"] = int(snapshot.get("games", 0)) + 1
            snapshot["wins"] = float(snapshot.get("wins", 0.0)) + float(score)
            expected = elo_expected(float(self.state["current_elo"]), float(snapshot.get("elo", ELO_INIT)))
            delta = ELO_K * (float(score) - expected)
            self.state["current_elo"] = float(self.state["current_elo"]) + delta
            snapshot["elo"] = float(snapshot.get("elo", ELO_INIT)) - delta
            break
        self.save()

    def maybe_snapshot(self, update: int, onnx_path: pathlib.Path) -> str | None:
        if update <= 0 or update % SNAPSHOT_EVERY != 0:
            return None
        snapshot_id = f"step_{update}"
        if any(item["id"] == snapshot_id for item in self.snapshots()):
            return None
        dest_dir = self.snapshot_dir / snapshot_id
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "policy.onnx"
        shutil.copy2(onnx_path, dest)
        sidecar = onnx_path.parent / (onnx_path.name + ".data")
        if sidecar.is_file():
            shutil.copy2(sidecar, dest_dir / "policy.onnx.data")
        relative = dest.relative_to(self.run_dir).as_posix()
        self.state["snapshots"].append({
            "id": snapshot_id,
            "path": relative,
            "elo": float(self.state["current_elo"]),
            "games": 0,
            "wins": 0.0,
            "update": update,
        })
        if len(self.state["snapshots"]) > POOL_CAP:
            self.state["snapshots"].sort(key=lambda item: float(item.get("elo", ELO_INIT)))
            dropped = self.state["snapshots"].pop(0)
            drop_dir = self.snapshot_dir / dropped["id"]
            if drop_dir.is_dir():
                shutil.rmtree(drop_dir, ignore_errors=True)
        self.save()
        return snapshot_id

    def summary(self) -> str:
        pool = self.snapshots()
        forgotten = len(self.forgotten())
        return (
            f"league snapshots={len(pool)} forgotten={forgotten} "
            f"elo={float(self.state['current_elo']):.1f}"
        )


def score_from_winner(winner: str) -> float:
    if winner == "learner":
        return 1.0
    if winner == "draw":
        return 0.5
    if winner == "opponent":
        return 0.0
    return 0.5


def publish_opponent(run_dir: pathlib.Path, engine_run: pathlib.Path, relative_onnx: str, snapshot_id: str) -> str:
    """Copy a snapshot next to the server so the match file stays run-relative."""
    source = run_dir / relative_onnx
    dest_dir = engine_run / "opponents" / snapshot_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "policy.onnx"
    shutil.copy2(source, dest)
    sidecar = source.parent / "policy.onnx.data"
    if sidecar.is_file():
        shutil.copy2(sidecar, dest_dir / "policy.onnx.data")
    return f"opponents/{snapshot_id}/policy.onnx"
