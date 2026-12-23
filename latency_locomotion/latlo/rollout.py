"""병렬 롤아웃 도우미. 학습(train.py)과 평가(evaluate.py)가 함께 쓴다.

각 프로세스는 환경을 한 번만 만들고 지연 설정만 바꿔 가며 재사용한다.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass

import numpy as np

from . import EnvConfig, LatencyConfig, make_env

_ENV = None


def _init_worker(env_cfg_dict: dict) -> None:
    global _ENV
    _ENV = make_env(EnvConfig.from_dict(env_cfg_dict), LatencyConfig())


@dataclass
class RolloutResult:
    ret: float
    steps: int
    success: bool
    fell: bool
    progress: float
    mean_age_s: float
    obs_n: int
    obs_mean: np.ndarray
    obs_m2: np.ndarray


def rollout(args) -> RolloutResult:
    """args = (W, mean, std, latency_cfg_dict, seed, max_steps)"""
    W, mean, std, lat, seed, max_steps = args
    env = _ENV
    env.set_latency(LatencyConfig(**lat))
    obs, _ = env.reset(seed=int(seed))
    total, steps, ages = 0.0, 0, []
    obs_list = [obs]
    info = {"success": False, "fell": False, "progress": 0.0}
    for _ in range(max_steps):
        a = np.clip(W @ ((obs - mean) / std), -1.0, 1.0)
        obs, r, term, trunc, info = env.step(a)
        total += r
        steps += 1
        ages.append(info["perception_age_s"])
        obs_list.append(obs)
        if term or trunc:
            break
    o = np.asarray(obs_list, dtype=np.float64)
    m = o.mean(axis=0)
    return RolloutResult(
        ret=total, steps=steps, success=bool(info["success"]), fell=bool(info["fell"]),
        progress=float(info["progress"]), mean_age_s=float(np.mean(ages)) if ages else 0.0,
        obs_n=len(o), obs_mean=m, obs_m2=((o - m) ** 2).sum(axis=0),
    )


def make_pool(env_cfg: EnvConfig, workers: int):
    ctx = mp.get_context("spawn")
    return ctx.Pool(workers, initializer=_init_worker, initargs=(env_cfg.to_dict(),))
