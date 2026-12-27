"""Sword reward: terminal outcome + HP-difference PBRS + annealed explore damage.

Matches the 2026-12-27 Sword PvP reward spec. One decision is one tick.
"""
from __future__ import annotations

from dataclasses import dataclass

H = 20.0
C_PHI = 0.5
C_DMG = 0.5
W_TAKEN = 0.8
GAMMA = 0.997
ALPHA_MIN = 0.1
KO_GATE = 0.30
ANNEAL_STEPS = 50_000_000
KO_WINDOW = 5_000
TIME_NORM = 600.0


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def phi(h_self: float, h_opp: float) -> float:
    return C_PHI * (clamp(h_self, 0.0, H) - clamp(h_opp, 0.0, H)) / H


def remaining_time_obs(elapsed_ticks: int, limit_ticks: int) -> float:
    return clamp((limit_ticks - elapsed_ticks) / TIME_NORM, 0.0, 1.0)


@dataclass
class Transition:
    h_self: float
    h_opp: float
    h_self2: float
    h_opp2: float
    dealt: float
    taken: float
    done: bool


def terminal_reward(h_self2: float, h_opp2: float, done: bool) -> float:
    if not done:
        return 0.0
    me, op = h_self2 <= 0.0, h_opp2 <= 0.0
    if op and not me:
        return 1.0
    if me and not op:
        return -1.0
    return 0.0


def step_reward(t: Transition, alpha: float) -> tuple[float, dict[str, float]]:
    r_term = terminal_reward(t.h_self2, t.h_opp2, t.done)
    phi2 = 0.0 if t.done else phi(t.h_self2, t.h_opp2)
    r_pbrs = GAMMA * phi2 - phi(t.h_self, t.h_opp)
    r_exp = alpha * C_DMG * (t.dealt - W_TAKEN * t.taken) / H
    total = r_term + r_pbrs + r_exp
    return total, {"term": r_term, "pbrs": r_pbrs, "explore": r_exp}


class AlphaSchedule:
    def __init__(self, start: int | None = None) -> None:
        self.start = start

    def __call__(self, step: int, ko_rate: float, n_episodes: int) -> float:
        if self.start is None:
            if n_episodes >= KO_WINDOW and ko_rate >= KO_GATE:
                self.start = step
            return 1.0
        frac = clamp((step - self.start) / ANNEAL_STEPS, 0.0, 1.0)
        return 1.0 + frac * (ALPHA_MIN - 1.0)


def discounted_sum(rewards: list[float], gamma: float = GAMMA) -> float:
    total = 0.0
    weight = 1.0
    for reward in rewards:
        total += weight * reward
        weight *= gamma
    return total
