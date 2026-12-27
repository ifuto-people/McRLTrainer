"""Replay the Java fight analysis over recorded observations."""
from __future__ import annotations

import math

BASE = 146
WINDOW = 16
HORIZON = 6


class FightAnalysis:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.lateral = [0.0] * WINDOW
        self.closing = [0.0] * WINDOW
        self.distance = [0.0] * WINDOW
        self.airborne = [0.0] * WINDOW
        self.sprint = [0.0] * WINDOW
        self.count = 0
        self.cursor = 0
        self.previous_distance = math.nan
        self.previous_self_hp = math.nan
        self.previous_enemy_hp = math.nan
        self.unseen = 0
        self.combo = 0
        self.taken = 0
        self.since_exchange = 40
        self.self_drop = 0.0
        self.enemy_drop = 0.0
        self.has_prediction = False
        self.predicted_lateral = 0.0
        self.predicted_closing = 0.0
        self.predicted_distance = 0.0
        self.horizon_distance = 0.0
        self.lateral_error = 0.0
        self.closing_error = 0.0
        self.distance_error = 0.0
        self.accuracy = 0.5
        self.surprise = 0.0

    def apply(self, obs: list[float]) -> None:
        self_hp = float(obs[0])
        if not math.isnan(self.previous_self_hp) and self_hp < self.previous_self_hp - 0.01:
            self.taken += 1
            self.self_drop += self.previous_self_hp - self_hp
            self.since_exchange = 0
        self.previous_self_hp = self_hp

        if float(obs[128]) > 0.5:
            self.unseen = 0
            dist = float(obs[135])
            side = self._lateral(obs)
            close = 0.0 if math.isnan(self.previous_distance) else self.previous_distance - dist
            self._score(side, close, dist)
            self.previous_distance = dist
            self._push(side, close, dist, 1.0 if float(obs[136]) < 0.5 else 0.0, float(obs[137]))
            enemy_hp = float(obs[139])
            if enemy_hp > 0.0:
                if not math.isnan(self.previous_enemy_hp) and enemy_hp < self.previous_enemy_hp - 0.01:
                    self.combo += 1
                    self.enemy_drop += self.previous_enemy_hp - enemy_hp
                    self.since_exchange = 0
                self.previous_enemy_hp = enemy_hp
            self._predict(dist)
        else:
            self.unseen += 1
            self.previous_distance = math.nan
            self.has_prediction = False
        self.since_exchange += 1
        self._write(obs)

    def _score(self, side: float, close: float, dist: float) -> None:
        if not self.has_prediction:
            return
        lat_miss = abs(self.predicted_lateral - side)
        close_miss = abs(self.predicted_closing - close)
        dist_miss = abs(self.predicted_distance - dist)
        self.lateral_error = self._ema(self.lateral_error, lat_miss)
        self.closing_error = self._ema(self.closing_error, close_miss)
        self.distance_error = self._ema(self.distance_error, dist_miss)
        self.surprise = lat_miss
        self.accuracy = 1.0 / (1.0 + self.lateral_error + self.closing_error + self.distance_error / 4.0)

    def _predict(self, dist: float) -> None:
        side = self._mean(self.lateral)
        close = self._mean(self.closing)
        self.predicted_lateral = side + 0.4 * self._trend(self.lateral)
        self.predicted_closing = close + 0.4 * self._trend(self.closing)
        self.predicted_distance = dist - self.predicted_closing
        self.horizon_distance = dist - self.predicted_closing * HORIZON
        self.has_prediction = True

    @staticmethod
    def _lateral(obs: list[float]) -> float:
        dx = float(obs[129])
        dz = float(obs[131])
        horiz = math.sqrt(dx * dx + dz * dz)
        if horiz <= 1.0e-4:
            return 0.0
        return float(obs[132]) * (-dz / horiz) + float(obs[134]) * (dx / horiz)

    def _push(self, side: float, close: float, dist: float, air: float, sprinting: float) -> None:
        self.lateral[self.cursor] = side
        self.closing[self.cursor] = close
        self.distance[self.cursor] = dist
        self.airborne[self.cursor] = air
        self.sprint[self.cursor] = sprinting
        self.cursor = (self.cursor + 1) % WINDOW
        if self.count < WINDOW:
            self.count += 1

    def _write(self, obs: list[float]) -> None:
        if self.count == 0:
            return
        fill = min(1.0, self.count / float(WINDOW))
        visible = max(0.0, 1.0 - self.unseen / 30.0)
        now = self.distance[(self.cursor + WINDOW - 1) % WINDOW]
        ago = min(self.count, WINDOW)
        old = self.distance[(self.cursor + WINDOW - ago) % WINDOW]
        obs[BASE] = fill * visible * self.accuracy
        obs[BASE + 1] = self._mean(self.lateral)
        obs[BASE + 2] = self._mean(self.closing)
        obs[BASE + 3] = (now - old) / 4.0
        obs[BASE + 4] = self.predicted_lateral
        obs[BASE + 5] = self.predicted_closing
        obs[BASE + 6] = self.horizon_distance / 8.0
        obs[BASE + 7] = self.lateral_error
        obs[BASE + 8] = self.closing_error
        obs[BASE + 9] = self.distance_error / 4.0
        obs[BASE + 10] = self.accuracy
        obs[BASE + 11] = max(-1.0, min(1.0, (self.enemy_drop - self.self_drop) / 8.0))
        obs[BASE + 12] = min(1.0, self.combo / 6.0)
        obs[BASE + 13] = min(1.0, self.taken / 6.0)
        obs[BASE + 14] = self.surprise
        obs[BASE + 15] = self._mean(self.sprint)
        obs[BASE + 16] = self._mean(self.airborne)
        obs[BASE + 17] = min(1.0, self.since_exchange / 40.0)

    def _trend(self, values: list[float]) -> float:
        if self.count < 4:
            return 0.0
        latest = values[(self.cursor + WINDOW - 1) % WINDOW]
        earlier = values[(self.cursor + WINDOW - 4) % WINDOW]
        return latest - earlier

    def _mean(self, values: list[float]) -> float:
        return sum(values[i] for i in range(self.count)) / self.count

    @staticmethod
    def _ema(previous: float, sample: float) -> float:
        return sample if previous == 0.0 else previous * 0.8 + sample * 0.2


def fill_episode(rows: list[dict]) -> list[dict]:
    analysis = FightAnalysis()
    filled = []
    for row in rows:
        copied = dict(row)
        obs = list(copied["obs"])
        analysis.apply(obs)
        copied["obs"] = obs
        filled.append(copied)
    return filled
