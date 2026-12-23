"""인식 지연 주입 래퍼.

모델링하는 인식 파이프라인
    카메라 촬영(capture) --[처리 지연 latency_ms ± jitter]--> 높이맵 사용 가능(ready)

- perception_hz: 촬영 주기. 물리 스텝(2 ms) 해상도로 찍는다.
- latency_ms: 촬영부터 정책이 쓸 수 있을 때까지 걸리는 시간.
- jitter_ms: 지연에 더하는 균등분포 잡음 (0 ~ jitter_ms).
- drop_prob: 프레임이 통째로 사라질 확률.
- random_phase: 에피소드마다 촬영 시각을 정책 주기와 어긋나게 무작위로 둔다.

정책 스텝마다 "ready 시각 <= 지금" 인 가장 최근 프레임을 관측의 높이 스캔 자리에 넣는다.
latency_ms=0, perception_hz>=control_hz 이면 지연 없는 원래 환경과 같아진다.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np


@dataclass
class LatencyConfig:
    latency_ms: float = 0.0
    perception_hz: float = 50.0
    jitter_ms: float = 0.0
    drop_prob: float = 0.0
    random_phase: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


class PerceptionLatencyWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, cfg: LatencyConfig | None = None):
        super().__init__(env)
        self.cfg = cfg or LatencyConfig()
        base = env.unwrapped
        if not hasattr(base, "substep_callbacks") or not hasattr(base, "scan_slice"):
            raise TypeError("substep_callbacks와 scan_slice를 가진 환경이 필요합니다 (G1TerrainEnv).")
        self._base = base
        self._rng = np.random.default_rng()
        self._queue: deque[tuple[float, float, np.ndarray]] = deque()  # (capture_t, ready_t, scan)
        self._current: np.ndarray | None = None
        self._current_capture_t = 0.0
        self._next_capture_t = 0.0
        base.substep_callbacks.append(self._on_substep)

    def set_latency(self, cfg: LatencyConfig) -> None:
        """평가 중 지연 조건을 바꿀 때 사용. 다음 reset부터 적용하는 것을 권장."""
        self.cfg = cfg

    # ------------------------------------------------------------ 내부
    @property
    def _period(self) -> float:
        return 1.0 / self.cfg.perception_hz

    def _on_substep(self, base) -> None:
        t = base.sim_time
        # 부동소수 오차 때문에 아주 작은 여유를 둔다
        while t + 1e-9 >= self._next_capture_t:
            capture_t = self._next_capture_t
            self._next_capture_t += self._period
            if self.cfg.drop_prob > 0 and self._rng.random() < self.cfg.drop_prob:
                continue
            lat = self.cfg.latency_ms
            if self.cfg.jitter_ms > 0:
                lat += self._rng.uniform(0.0, self.cfg.jitter_ms)
            self._queue.append((capture_t, capture_t + lat / 1000.0, base.scan_heights()))

    def _deliver(self, t: float) -> None:
        # jitter 때문에 ready 순서가 뒤집힐 수 있으므로 전부 훑고, 더 최근 촬영만 채택
        keep: deque = deque()
        for capture_t, ready_t, scan in self._queue:
            if ready_t <= t + 1e-9:
                if capture_t >= self._current_capture_t:
                    self._current, self._current_capture_t = scan, capture_t
            else:
                keep.append((capture_t, ready_t, scan))
        self._queue = keep

    def _apply(self, obs: np.ndarray, info: dict) -> np.ndarray:
        t = self._base.sim_time
        self._deliver(t)
        obs = obs.copy()
        obs[self._base.scan_slice] = self._current
        info["perception_age_s"] = t - self._current_capture_t
        return obs

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed + 7919)
        obs, info = self.env.reset(seed=seed, options=options)
        t0 = self._base.sim_time
        self._queue.clear()
        # 시작 시점에는 정지 상태의 스캔 하나가 이미 준비돼 있다고 가정한다
        self._current = obs[self._base.scan_slice].copy()
        self._current_capture_t = t0
        phase = self._rng.uniform(0.0, self._period) if self.cfg.random_phase else 0.0
        self._next_capture_t = t0 + phase
        return self._apply(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._apply(obs, info), reward, terminated, truncated, info
