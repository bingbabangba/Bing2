"""성공·실패 판정.

판정 로직은 시뮬레이터와 무관한 순수 numpy 함수(evaluate_state)로 두고,
MuJoCo 에서 값을 읽어 오는 부분(observe_mujoco)과 시간 누적(SuccessMonitor)을 분리했다.
Isaac Lab 태스크(isaaclab_task/mdp/terminations.py)는 같은 조건을 torch 로 옮긴 것이다.

성공 = 아래를 hold_time 동안 연속 만족
  1. 용기 중심이 목표 중심에서 xy 로 pos_tol 이내
  2. 용기 yaw 가 목표 yaw 와 yaw_tol 이내 (FOUP 은 앞뒤 방향이 있으므로 180도 대칭 인정 안 함)
  3. 용기 기울기 tilt_tol 이내
  4. 용기 바닥이 목표 받침대 윗면에 얹혀 있음 (z_tol)
  5. 용기 선속도·각속도가 작음 (정지)
  6. 로봇이 용기를 놓았음 (require_release)
실패 = 하나라도 발생하면 즉시 종료
  - 용기가 바닥에 닿음 (떨어뜨림)
  - 운반 중 기울기가 max_carry_tilt 초과
  - 로봇 골반 높이가 min_pelvis_height 미만 (넘어짐)
  - timeout 초과
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import mujoco
import numpy as np

from .config import SuccessSpec, TaskSpec


class Outcome(str, Enum):
    RUNNING = "running"
    SUCCESS = "success"
    DROPPED = "fail_dropped"
    TILTED = "fail_tilted"
    ROBOT_FELL = "fail_robot_fell"
    TIMEOUT = "fail_timeout"


@dataclass
class FoupState:
    pos: np.ndarray        # 용기 원점(바닥면 중심) 월드 위치
    quat: np.ndarray       # wxyz
    linvel: np.ndarray
    angvel: np.ndarray
    target_pos: np.ndarray  # 목표 받침대 윗면 중심
    target_yaw: float
    robot_touching: bool
    floor_touching: bool
    pelvis_z: float
    time: float


def quat_to_tilt_yaw(q: np.ndarray) -> tuple[float, float]:
    """wxyz 쿼터니언 -> (기울기: 몸체 z축과 월드 z축 사이 각, yaw)."""
    w, x, y, z = q
    zz = 1.0 - 2.0 * (x * x + y * y)  # 회전행렬 R[2,2]
    tilt = math.acos(max(-1.0, min(1.0, zz)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return tilt, yaw


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Checks:
    pos_err: float
    yaw_err: float
    tilt: float
    z_err: float
    lin_speed: float
    ang_speed: float
    placed: dict = field(default_factory=dict)
    failure: Outcome | None = None

    @property
    def all_placed(self) -> bool:
        return all(self.placed.values())


def evaluate_state(s: FoupState, spec: SuccessSpec) -> Checks:
    tilt, yaw = quat_to_tilt_yaw(s.quat)
    c = Checks(
        pos_err=float(np.linalg.norm(s.pos[:2] - s.target_pos[:2])),
        yaw_err=abs(wrap_angle(yaw - s.target_yaw)),
        tilt=tilt,
        z_err=abs(float(s.pos[2] - s.target_pos[2])),
        lin_speed=float(np.linalg.norm(s.linvel)),
        ang_speed=float(np.linalg.norm(s.angvel)),
    )
    c.placed = {
        "position": c.pos_err <= spec.pos_tol,
        "yaw": c.yaw_err <= spec.yaw_tol,
        "tilt": c.tilt <= spec.tilt_tol,
        "on_stand": c.z_err <= spec.z_tol,
        "at_rest": c.lin_speed <= spec.lin_vel_tol and c.ang_speed <= spec.ang_vel_tol,
        "released": (not s.robot_touching) or (not spec.require_release),
    }
    if s.floor_touching:
        c.failure = Outcome.DROPPED
    elif tilt > spec.max_carry_tilt:
        c.failure = Outcome.TILTED
    elif s.pelvis_z < spec.min_pelvis_height:
        c.failure = Outcome.ROBOT_FELL
    elif s.time > spec.timeout:
        c.failure = Outcome.TIMEOUT
    return c


def observe_mujoco(scene) -> FoupState:
    """FoupScene 에서 판정에 필요한 값을 읽는다."""
    m, d = scene.model, scene.data
    a, v = scene.foup_qadr, scene.foup_dadr
    robot_touch = floor_touch = False
    for i in range(d.ncon):
        g1, g2 = d.contact[i].geom1, d.contact[i].geom2
        pair = {g1, g2}
        if pair & scene.foup_geoms:
            other = (pair - scene.foup_geoms) or pair
            if other & scene.robot_geoms:
                robot_touch = True
            if scene.floor_geom in other:
                floor_touch = True
    tgt_mat = d.site_xmat[scene.target_site].reshape(3, 3)
    return FoupState(
        pos=d.qpos[a:a + 3].copy(),
        quat=d.qpos[a + 3:a + 7].copy(),
        linvel=d.qvel[v:v + 3].copy(),
        angvel=d.qvel[v + 3:v + 6].copy(),
        target_pos=d.site_xpos[scene.target_site].copy(),
        target_yaw=math.atan2(tgt_mat[1, 0], tgt_mat[0, 0]),
        robot_touching=robot_touch,
        floor_touching=floor_touch,
        pelvis_z=float(d.xpos[scene.pelvis_body][2]),
        time=float(d.time),
    )


class SuccessMonitor:
    """매 스텝 update() 를 부르면 hold_time 누적과 실패 래치를 처리한다."""

    def __init__(self, task: TaskSpec, check_robot_fall: bool = True):
        self.spec = task.success
        self.check_robot_fall = check_robot_fall
        self.reset()

    def reset(self) -> None:
        self.outcome = Outcome.RUNNING
        self.hold_start: float | None = None
        self.last: Checks | None = None

    def update(self, state: FoupState) -> Outcome:
        if self.outcome != Outcome.RUNNING:
            return self.outcome
        c = evaluate_state(state, self.spec)
        if c.failure == Outcome.ROBOT_FELL and not self.check_robot_fall:
            c.failure = None
        self.last = c
        if c.failure is not None:
            self.outcome = c.failure
        elif c.all_placed:
            if self.hold_start is None:
                self.hold_start = state.time
            if state.time - self.hold_start >= self.spec.hold_time:
                self.outcome = Outcome.SUCCESS
        else:
            self.hold_start = None
        return self.outcome
