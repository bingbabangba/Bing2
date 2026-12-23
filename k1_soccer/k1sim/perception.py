"""공 인식 모델: 카메라 프레임 주기, 지연, 지터, 위치 잡음.

카메라는 hz 주기로 실제 공 위치를 찍고(잡음 추가), 그 측정은 latency(+지터) 뒤에 제어기에 도착한다.
제어기는 도착한 측정들로 공 속도를 추정해 키킹 지점 도착 시각을 예측한다.
- naive: 측정이 도착한 시각을 찍힌 시각으로 착각한다 (지연 무시).
- comp:  지연 추정값 latency_est 만큼 거슬러 올라간 시각을 찍힌 시각으로 쓴다 (지연 보정).
"""
from collections import deque
from dataclasses import dataclass
import numpy as np


@dataclass
class PerceptionCfg:
    hz: float = 30.0
    latency: float = 0.1        # s
    jitter: float = 0.0         # s, 지연의 표준편차 (0 이상으로 자름)
    noise: float = 0.01         # m, 위치 잡음 표준편차
    mode: str = "naive"         # "naive" | "comp"
    latency_est: float | None = None  # comp 모드가 아는 지연값 (None이면 실제값)
    decel: float = 0.0          # m/s^2, 공 구름 감속 모델 (scene 에서 잰 값을 넣는다)
    fit_window: int = 10        # 속도 추정에 쓰는 최근 프레임 수 (30 Hz 에서 0.33 s)


class BallPerception:
    def __init__(self, cfg: PerceptionCfg, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.next_capture = None
        self.in_flight = []          # (도착 시각, 찍힌 시각, xy)
        self.received = deque(maxlen=cfg.fit_window)  # (제어기가 믿는 찍힌 시각, xy)

    def step(self, t, ball_xy):
        c = self.cfg
        if self.next_capture is None:
            self.next_capture = t
        if t >= self.next_capture:
            lat = max(0.0, c.latency + (self.rng.normal(0, c.jitter) if c.jitter > 0 else 0.0))
            meas = np.asarray(ball_xy) + self.rng.normal(0, c.noise, 2)
            self.in_flight.append((t + lat, t, meas))
            self.next_capture += 1.0 / c.hz
        arrived = [m for m in self.in_flight if m[0] <= t]
        self.in_flight = [m for m in self.in_flight if m[0] > t]
        for t_arr, _t_cap, xy in sorted(arrived, key=lambda m: m[1]):
            if c.mode == "naive":
                believed = t_arr
            else:
                est = c.latency if c.latency_est is None else c.latency_est
                believed = t_arr - est
            self.received.append((believed, xy))

    def estimate(self):
        """(기준 시각, 위치, 속도) 또는 None. 최소제곱 직선 맞춤."""
        if len(self.received) < 3:
            return None
        ts = np.array([r[0] for r in self.received])
        xy = np.array([r[1] for r in self.received])
        tm = ts.mean()
        A = ts - tm
        denom = (A * A).sum()
        if denom < 1e-9:
            return None
        vel = (A[:, None] * (xy - xy.mean(0))).sum(0) / denom   # 창 중앙 시각 tm 의 속도
        dt = ts[-1] - tm
        a = self.cfg.decel
        speed = np.linalg.norm(vel)
        if a > 0 and speed > 1e-6:
            u = vel / speed
            pos_at_last = xy.mean(0) + u * (speed * dt - 0.5 * a * dt * dt)
            vel = u * max(speed - a * dt, 0.0)
        else:
            pos_at_last = xy.mean(0) + vel * dt
        return ts[-1], pos_at_last, vel

    def predict_arrival(self, y_target):
        """공이 y=y_target 을 지나는 예상 시각. 공이 다가오지 않으면 None."""
        est = self.estimate()
        if est is None:
            return None
        t_ref, pos, vel = est
        dy = y_target - pos[1]
        vy = vel[1]
        if abs(vy) < 0.05:
            return None
        a = self.cfg.decel * abs(vy) / max(np.linalg.norm(vel), 1e-6)
        if a > 0 and dy * vy > 0:
            # |dy| = |vy| t - a t^2 / 2 의 작은 근
            disc = vy * vy - 2 * a * abs(dy)
            if disc <= 0:
                return None   # 도착 전에 멈춤
            return t_ref + (abs(vy) - np.sqrt(disc)) / a
        return t_ref + dy / vy
