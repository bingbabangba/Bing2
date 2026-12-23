"""Isaac Lab용 지연 높이 스캔 관측 항목 (배치, torch).

⚠ 미검증 초안: 클라우드에 GPU/Isaac Sim이 없어 실행해 보지 못했다.
   MuJoCo 쪽 latlo/latency.py 와 같은 모델을 정책 스텝 해상도로 구현한다.

모델
    env i 마다 reset 때 지연 L_i (ms, 범위에서 균등 샘플), 인식 주기 f_i (후보 중 하나),
    촬영 위상 φ_i ∈ [0, 1/f_i) 를 뽑는다.
    촬영 시각: φ_i + m / f_i  (m = 0, 1, 2, ...)
    시각 t 의 관측 = 촬영 시각 c ≤ t - L_i 중 가장 늦은 c 의 스캔.
    스캔은 정책 스텝마다 링 버퍼에 쌓고, c 를 그 이하의 가장 가까운 정책 스텝으로 내림한다.
    → 지연 해상도는 step_dt (기본 20 ms). 더 세밀하게 하려면 decimation을 줄일 것.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import torch
from isaaclab.envs import mdp
from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedHeightScan(ManagerTermBase):
    def __init__(self, cfg: ObservationTermCfg, env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        p = cfg.params
        self.lat_range = tuple(float(x) for x in p.get("latency_ms_range", (0.0, 0.0)))
        self.hz_choices = torch.tensor([float(x) for x in p.get("perception_hz_choices", (50.0,))], device=self.device)
        self.dt = float(env.step_dt)
        max_period = 1.0 / float(self.hz_choices.min())
        self.H = int(math.ceil((self.lat_range[1] / 1000.0 + max_period) / self.dt)) + 2

        n = self.num_envs
        self.latency = torch.zeros(n, device=self.device)
        self.period = torch.full((n,), 1.0 / float(self.hz_choices[0]), device=self.device)
        self.phase = torch.zeros(n, device=self.device)
        self.counter = torch.zeros(n, dtype=torch.long, device=self.device)
        self.buffer: torch.Tensor | None = None  # (H, N, R)
        self.head = -1
        self._last_step = -1
        self._last_out: torch.Tensor | None = None
        self.reset(None)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
            k = self.num_envs
        else:
            k = len(env_ids)
        lo, hi = self.lat_range
        self.latency[env_ids] = (lo + (hi - lo) * torch.rand(k, device=self.device)) / 1000.0
        idx = torch.randint(len(self.hz_choices), (k,), device=self.device)
        self.period[env_ids] = 1.0 / self.hz_choices[idx]
        self.phase[env_ids] = torch.rand(k, device=self.device) * self.period[env_ids]
        self.counter[env_ids] = 0

    def __call__(
        self,
        env: "ManagerBasedEnv",
        sensor_cfg: SceneEntityCfg,
        offset: float = 0.5,
        latency_ms_range: tuple[float, float] = (0.0, 0.0),
        perception_hz_choices: tuple[float, ...] = (50.0,),
    ) -> torch.Tensor:
        # 같은 스텝에 두 번 불리면 버퍼를 두 번 밀지 않도록 캐시를 돌려준다
        step = int(getattr(env, "common_step_counter", -1))
        if step == self._last_step and self._last_out is not None and step >= 0:
            return self._last_out

        scan = mdp.height_scan(env, sensor_cfg, offset)  # (N, R)
        if self.buffer is None:
            self.buffer = scan.unsqueeze(0).repeat(self.H, 1, 1)
        self.head = (self.head + 1) % self.H
        self.buffer[self.head] = scan

        t = self.counter.float() * self.dt
        c = t - self.latency
        m = torch.floor((c - self.phase) / self.period)
        cap = self.phase + m * self.period
        k = torch.floor(cap / self.dt + 1e-6).long()
        k = torch.where(c < self.phase, torch.zeros_like(k), k)  # 아직 첫 프레임 전이면 에피소드 첫 스캔
        delay = (self.counter - k).clamp(min=0)
        delay = torch.minimum(delay, self.counter).clamp(max=self.H - 1)

        rows = (self.head - delay) % self.H
        out = self.buffer[rows, torch.arange(self.num_envs, device=self.device)]

        self.counter += 1
        self._last_step, self._last_out = step, out
        return out
