"""굴러오는 공을 오른발로 차는 한 에피소드.

1) 0~t_lean: 기본 자세에서 왼발로 체중을 옮긴다.
2) t_ball_start: 공이 오른쪽 옆(-y)에서 키킹 지점(ball_y)을 향해 굴러온다.
3) 제어기는 인식 모델이 준 (지연된) 측정으로 도착 시각을 예측하고,
   예측 도착 시각 - t_hit <= 현재 이면 킥을 시작한다. t_hit 은 정지 공 보정으로 잰 값.
4) 성공 = 공이 골라인(goal_x)을 골대 안(|y|<1.3, z<1.2)으로 넘고, 로봇이 서 있음.
"""
from dataclasses import dataclass, asdict
import numpy as np
import mujoco
from .robot import Q0, pd_torque
from .scene import build, SceneCfg, GOAL_HALF_W, GOAL_H, BALL_R
from .kick import KickParams, KickMotion, balance_offset
from .perception import PerceptionCfg, BallPerception

UPRIGHT_Z = 0.45


@dataclass
class EpisodeCfg:
    ball_speed: float = 1.0       # m/s, 키킹 지점에 도착할 때의 대략적 속도 기준 초기 속도
    t_ball_start: float = 0.7
    lead_time: float = 1.5        # 공이 출발해서 키킹 지점까지 걸리는 (등속 기준) 시간
    t_hit: float = 0.40           # 킥 트리거 -> 발-공 접촉까지 시간 (calibrate()로 갱신)
    t_max: float = 4.5
    speed_jitter: float = 0.05    # 초기 속도 ±비율 (균등)
    # 균형 보조(가상 하네스): 몸통 x,y 위치와 자세를 약한 스프링-댐퍼로 붙잡는다. z(체중)는 다리가 받친다.
    # 넘어짐을 빼고 발-공 접촉 타이밍만 보려는 1단계용. assist=False 면 완전 자유 로봇.
    assist: bool = True
    assist_k: float = 400.0       # N/m
    assist_c: float = 40.0        # N s/m
    assist_kr: float = 150.0      # N m/rad
    assist_cr: float = 8.0        # N m s/rad


class World:
    """모델은 프로세스마다 한 번만 만든다."""
    _cache = {}

    @classmethod
    def get(cls, scfg=SceneCfg()):
        key = tuple(asdict(scfg).values())
        if key not in cls._cache:
            m = build(scfg)
            ids = dict(
                ball_body=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball"),
                ball_geom=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball"),
                ground=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground"),
                ball_qpos=m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball")],
                ball_qvel=m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball")],
            )
            cls._cache[key] = (m, ids)
        return cls._cache[key]


def _ball_touch(m, d, ids):
    for i in range(d.ncon):
        c = d.contact[i]
        g = {c.geom1, c.geom2}
        if ids["ball_geom"] in g and ids["ground"] not in g:
            return True
    return False


def _apply_assist(m, d, e: EpisodeCfg, ref_xy):
    d.xfrc_applied[1, :] = 0
    if not e.assist:
        return
    d.xfrc_applied[1, 0:2] = -e.assist_k * (d.qpos[0:2] - ref_xy) - e.assist_c * d.qvel[0:2]
    q = d.qpos[3:7]
    rv = np.zeros(3)
    mujoco.mju_quat2Vel(rv, q, 1.0)       # 몸통 자세의 회전 벡터 (world 기준 근사)
    w_world = d.xmat[1].reshape(3, 3) @ d.qvel[3:6]
    d.xfrc_applied[1, 3:6] = -e.assist_kr * rv - e.assist_cr * w_world


def run_episode(ecfg: EpisodeCfg, pcfg: PerceptionCfg | None, kp: KickParams,
                seed=0, scfg=SceneCfg(), static_ball=False):
    """pcfg=None 이고 static_ball=True 이면 t_ball_start 에 바로 킥 (보정용)."""
    m, ids = World.get(scfg)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    motion = KickMotion(kp)
    dt = m.opt.timestep
    bq, bv = ids["ball_qpos"], ids["ball_qvel"]

    d.qpos[7:29] = Q0
    d.qpos[2] = 0.56
    v0 = ecfg.ball_speed * (1 + rng.uniform(-ecfg.speed_jitter, ecfg.speed_jitter))
    if static_ball:
        d.qpos[bq:bq + 3] = [scfg.ball_x, scfg.ball_y, BALL_R]
    else:
        # 공을 화면 밖 멀리 대기시켰다가 출발 시각에 놓는다
        d.qpos[bq:bq + 3] = [scfg.ball_x, -20.0, BALL_R]
    mujoco.mj_forward(m, d)

    ref_xy = np.array([0.0, 0.0])
    percep = BallPerception(pcfg, rng) if pcfg is not None else None
    t_trigger = None
    t_contact = None
    contact_ball_y = None
    min_z = 1.0
    scored = False
    crossed = False
    released = static_ball
    n = int(ecfg.t_max / dt)
    for i in range(n):
        t = i * dt
        if not released and t >= ecfg.t_ball_start:
            d.qpos[bq:bq + 3] = [scfg.ball_x, scfg.ball_y - v0 * ecfg.lead_time, BALL_R]
            d.qvel[bv:bv + 6] = 0
            d.qvel[bv + 1] = v0
            d.qvel[bv + 3] = -v0 / BALL_R  # 미끄러짐 없이 구르는 상태로 출발 (+y로 구르려면 -x축 회전)
            released = True
        ball_xy = d.qpos[bq:bq + 2].copy()

        if t_trigger is None and t >= kp.t_lean:
            if static_ball and t >= ecfg.t_ball_start:
                t_trigger = t
            elif percep is not None and released:
                t_arr = percep.predict_arrival(scfg.ball_y)
                if t_arr is not None and t_arr - ecfg.t_hit <= t:
                    t_trigger = t
        if percep is not None and released:
            percep.step(t, ball_xy)

        q_tgt = motion.target(t, None if t_trigger is None else t - t_trigger)
        q_tgt = q_tgt + balance_offset(kp, d, kicking=t_trigger is not None)
        d.ctrl[:] = pd_torque(q_tgt, d.qpos[7:29], d.qvel[6:28])
        if t < kp.t_lean + 0.2:        # 체중 이동이 끝난 자리를 하네스 기준점으로 쓴다
            ref_xy = d.qpos[0:2].copy()
        _apply_assist(m, d, ecfg, ref_xy)
        mujoco.mj_step(m, d)

        min_z = min(min_z, d.qpos[2])
        if t_contact is None and released and _ball_touch(m, d, ids):
            t_contact = t
            contact_ball_y = float(d.qpos[bq + 1])
        if not crossed and d.qpos[bq] >= scfg.goal_x:
            crossed = True
            scored = abs(d.qpos[bq + 1]) < GOAL_HALF_W and d.qpos[bq + 2] < GOAL_H

    upright = min_z > UPRIGHT_Z
    return dict(
        triggered=t_trigger is not None,
        t_trigger=t_trigger,
        t_contact=t_contact,
        touched=t_contact is not None,
        contact_dy=None if contact_ball_y is None else contact_ball_y - scfg.ball_y,
        hit_delay=None if (t_trigger is None or t_contact is None) else t_contact - t_trigger,
        ball_final=d.qpos[bq:bq + 3].round(3).tolist(),
        ball_speed_out=float(np.linalg.norm(d.qvel[bv:bv + 2])),
        crossed=crossed,
        upright=upright,
        goal=bool(scored and upright),
        v0=v0,
    )


def calibrate_t_hit(kp: KickParams, scfg=SceneCfg(), assist=True):
    """정지 공을 차서 트리거 -> 접촉 시간을 잰다."""
    r = run_episode(EpisodeCfg(t_ball_start=1.2, assist=assist), None, kp, scfg=scfg, static_ball=True)
    return r["hit_delay"], r


def measure_ball_decel(scfg=SceneCfg(), v0=1.0, T=1.5):
    """로봇과 떨어진 곳에서 공만 굴려 구름 감속(m/s^2)을 잰다."""
    m, ids = World.get(scfg)
    d = mujoco.MjData(m)
    bq, bv = ids["ball_qpos"], ids["ball_qvel"]
    d.qpos[7:29] = Q0
    d.qpos[2] = 0.56
    d.qpos[bq:bq + 3] = [3.0, -3.0, BALL_R]
    d.qvel[bv + 1] = v0
    d.qvel[bv + 3] = -v0 / BALL_R
    mujoco.mj_step(m, d)
    va = d.qvel[bv + 1]
    for _ in range(int(T / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return float((va - d.qvel[bv + 1]) / T)
