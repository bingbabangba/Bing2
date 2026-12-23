"""선형 정책과 관측 정규화 (ARS용). 저장·불러오기 포함."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class RunningStat:
    """Welford 방식 평균·분산."""

    def __init__(self, dim: int):
        self.n = 0
        self.mean = np.zeros(dim)
        self.m2 = np.zeros(dim)

    def push_batch(self, n: int, mean: np.ndarray, m2: np.ndarray) -> None:
        if n == 0:
            return
        tot = self.n + n
        delta = mean - self.mean
        self.mean = self.mean + delta * n / tot
        self.m2 = self.m2 + m2 + delta**2 * self.n * n / tot
        self.n = tot

    @property
    def std(self) -> np.ndarray:
        if self.n < 2:
            return np.ones_like(self.mean)
        return np.sqrt(np.maximum(self.m2 / (self.n - 1), 1e-4))


class LinearPolicy:
    def __init__(self, obs_dim: int, act_dim: int):
        self.W = np.zeros((act_dim, obs_dim))
        self.mean = np.zeros(obs_dim)
        self.std = np.ones(obs_dim)

    def act(self, obs: np.ndarray, W: np.ndarray | None = None) -> np.ndarray:
        W = self.W if W is None else W
        return np.clip(W @ ((obs - self.mean) / self.std), -1.0, 1.0)

    def save(self, path: str | Path, meta: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W=self.W, mean=self.mean, std=self.std, meta=json.dumps(meta))

    @staticmethod
    def load(path: str | Path) -> tuple["LinearPolicy", dict]:
        z = np.load(path, allow_pickle=False)
        act_dim, obs_dim = z["W"].shape
        p = LinearPolicy(obs_dim, act_dim)
        p.W, p.mean, p.std = z["W"], z["mean"], z["std"]
        return p, json.loads(str(z["meta"]))
