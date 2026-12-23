"""보행 중 휴머노이드 머리 카메라의 회전 움직임(roll, pitch, yaw)을 생성한다.

모델 (가정, README의 '가정' 절 참고):
  * 보행 주기(stride) 주파수 f_stride = 걸음 주파수 / 2.
  * pitch: 한 걸음마다 한 번 오르내림 -> 걸음 주파수(2 * f_stride) 성분이 지배적.
  * roll, yaw: 좌우 발 교대 -> stride 주파수(f_stride) 성분이 지배적.
  * 발 착지(heel strike)마다 감쇠 진동(충격)이 pitch/roll 에 더해진다.
    사람보다 휴머노이드에서 이 성분이 크다고 보고 severity 로 키운다.
  * 저주파 랜덤 흔들림(목/몸통 제어 오차)을 작은 노이즈로 더한다.

카메라 병진(머리 상하 이동 수 cm)은 먼 물체에선 회전보다 블러 기여가 훨씬 작아
1차 버전에서는 무시한다.

모든 각도는 라디안, 시간은 초.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GaitParams:
    """보행 머리 움직임 파라미터. 기본값은 사람의 보통 걸음(약 1 m/s)에 가깝게 잡은 가정치."""

    step_freq_hz: float = 1.8          # 초당 걸음 수 (좌+우 = 2걸음이 1 stride)
    pitch_amp_deg: float = 2.0         # 걸음 주파수 pitch 진폭
    roll_amp_deg: float = 2.0          # stride 주파수 roll 진폭
    yaw_amp_deg: float = 1.5           # stride 주파수 yaw 진폭
    impact_amp_deg: float = 0.6        # 착지 충격 감쇠진동 진폭 (pitch 기준, roll 은 절반)
    impact_freq_hz: float = 12.0       # 충격 진동 주파수
    impact_decay_s: float = 0.04       # 충격 감쇠 시간상수
    noise_deg: float = 0.2             # 저주파 랜덤 흔들림 표준편차
    severity: float = 1.0              # 전체 진폭 배율 (휴머노이드/빠른 걸음 = 1.5~3)
    phase_offsets: tuple = field(default_factory=lambda: (0.0, 0.3, 0.1))  # roll, pitch, yaw 위상(rad)


class HeadMotion:
    """시간 t 에서의 머리 카메라 회전 (roll, pitch, yaw) 을 돌려주는 연속 함수."""

    def __init__(self, params: GaitParams | None = None, seed: int = 0):
        self.p = params or GaitParams()
        rng = np.random.default_rng(seed)
        # 저주파 노이즈: 0.3~3 Hz 사인 몇 개의 합 (매끄럽고 미분 가능)
        n = 6
        self._nf = rng.uniform(0.3, 3.0, size=(3, n))
        self._nph = rng.uniform(0, 2 * np.pi, size=(3, n))
        self._na = rng.normal(size=(3, n))
        self._na /= np.sqrt((self._na ** 2).sum(axis=1, keepdims=True) / 2) + 1e-9  # 축별 std ~ 1

    def angles(self, t) -> np.ndarray:
        """t: 스칼라 또는 (N,) 배열 -> (N, 3) [roll, pitch, yaw] 라디안."""
        p = self.p
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        d = np.deg2rad
        fs = p.step_freq_hz / 2.0
        r0, p0, y0 = p.phase_offsets

        roll = d(p.roll_amp_deg) * np.sin(2 * np.pi * fs * t + r0)
        pitch = d(p.pitch_amp_deg) * np.sin(2 * np.pi * p.step_freq_hz * t + p0)
        yaw = d(p.yaw_amp_deg) * np.sin(2 * np.pi * fs * t + y0)

        # 착지 충격: 각 걸음 시작 시각 k / step_freq 에서 시작하는 감쇠 진동
        step_T = 1.0 / p.step_freq_hz
        tau = np.mod(t, step_T)                      # 마지막 착지 이후 경과 시간
        k = np.floor(t / step_T)
        side = np.where(np.mod(k, 2) == 0, 1.0, -1.0)  # 좌/우 발 -> roll 부호 반전
        imp = np.exp(-tau / p.impact_decay_s) * np.sin(2 * np.pi * p.impact_freq_hz * tau)
        pitch = pitch + d(p.impact_amp_deg) * imp
        roll = roll + 0.5 * d(p.impact_amp_deg) * imp * side

        noise = (self._na[:, :, None] * np.sin(
            2 * np.pi * self._nf[:, :, None] * t[None, None, :] + self._nph[:, :, None])).sum(axis=1)
        out = np.stack([roll, pitch, yaw], axis=1) + d(p.noise_deg) * noise.T
        return out * p.severity

    def exposure_samples(self, t_mid: float, exposure_s: float, n: int) -> np.ndarray:
        """노출 구간 [t_mid - e/2, t_mid + e/2] 의 n 개 시점 회전을, 중간 시점 기준 상대각으로 반환.

        중간 시점을 기준(0)으로 두므로 블러 영상의 '평균 위치'가 원본과 거의 같고,
        GT 박스를 그대로 쓸 수 있다.
        """
        if exposure_s <= 0 or n <= 1:
            return np.zeros((1, 3))
        ts = np.linspace(t_mid - exposure_s / 2, t_mid + exposure_s / 2, n)
        return self.angles(ts) - self.angles(t_mid)

    def angular_speed(self, t, dt: float = 1e-4) -> np.ndarray:
        """(N,) 각속도 크기 [rad/s] (수치미분)."""
        a1 = self.angles(np.asarray(t) + dt)
        a0 = self.angles(np.asarray(t) - dt)
        return np.linalg.norm((a1 - a0) / (2 * dt), axis=1)


def export_trajectory_csv(path: str, params: GaitParams | None = None, seed: int = 0,
                          duration_s: float = 10.0, rate_hz: float = 240.0) -> None:
    """Isaac Sim 등 외부 렌더러에서 재생할 수 있도록 궤적을 CSV 로 저장한다 (t, roll, pitch, yaw [deg])."""
    hm = HeadMotion(params, seed)
    t = np.arange(0, duration_s, 1.0 / rate_hz)
    a = np.rad2deg(hm.angles(t))
    np.savetxt(path, np.column_stack([t, a]), delimiter=",",
               header="t_s,roll_deg,pitch_deg,yaw_deg", comments="", fmt="%.6f")
