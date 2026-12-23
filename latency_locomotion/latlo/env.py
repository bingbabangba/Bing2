"""Unitree G1 지형 보행 환경 (MuJoCo, CPU).

관측 = [고유감각(proprio) | 높이 스캔]. 높이 스캔은 카메라/깊이 센서로 얻은
지형 높이맵을 흉내 낸 것으로, 지연 주입 래퍼(latlo.latency)가 이 부분만
늦게/드물게 갱신한다. 환경 자체는 항상 "지금" 스캔을 넣는다(지연 0).

시간 구조
- 물리 dt = 0.002 s (G1 Menagerie 기본값)
- 정책 주기 = control_hz (기본 50 Hz, decimation = 10)
- substep_callbacks: 물리 한 스텝마다 호출된다. 지연 래퍼가 2 ms 해상도로
  인식 샘플을 찍는 데 쓴다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import gymnasium as gym
import mujoco
import numpy as np

from .terrain import TERRAIN_GROUP, TerrainConfig, build_terrain

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "assets" / "unitree_g1" / "g1.xml"

LEG_JOINTS = [
    f"{side}_{name}_joint"
    for side in ("left", "right")
    for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
]


@dataclass
class EnvConfig:
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    model_path: str = str(DEFAULT_MODEL)
    control_hz: float = 50.0
    command_vx: float = 0.5  # 목표 전진 속도 [m/s]
    action_scale: float = 0.25  # 행동 1.0 = 기본 자세에서 0.25 rad
    max_time_s: float = 20.0
    gait_period_s: float = 0.8
    # 높이 스캔 격자 (로봇 yaw 기준, 앞쪽을 더 많이 봄)
    scan_x: tuple[float, float, int] = (-0.3, 1.2, 11)  # 시작, 끝, 점 개수
    scan_y: tuple[float, float, int] = (-0.3, 0.3, 7)
    scan_offset: float = 0.75  # base 높이 - 지형 높이 - offset 을 관측으로 씀
    fall_height: float = 0.45  # 골반이 지면에서 이보다 낮으면 넘어짐
    fall_tilt_cos: float = 0.5  # 기울기 > 60도면 넘어짐
    reset_noise: float = 0.02

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "EnvConfig":
        d = dict(d)
        d["terrain"] = TerrainConfig(**d.get("terrain", {}))
        for k in ("scan_x", "scan_y"):
            if k in d:
                d[k] = tuple(d[k])
        return EnvConfig(**d)


class G1TerrainEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, cfg: EnvConfig | None = None, render_mode: str | None = None):
        self.cfg = cfg or EnvConfig()
        self.render_mode = render_mode
        model_path = Path(self.cfg.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"G1 모델이 없습니다: {model_path}\n"
                "먼저 `python scripts/fetch_assets.py` 를 실행하세요."
            )

        spec = mujoco.MjSpec.from_file(str(model_path))
        self.goal_x = build_terrain(spec, self.cfg.terrain)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        self.physics_dt = self.model.opt.timestep
        self.decimation = max(1, int(round(1.0 / (self.cfg.control_hz * self.physics_dt))))
        self.control_dt = self.decimation * self.physics_dt

        key = self.model.key("stand").id
        self.init_qpos = self.model.key_qpos[key].copy()
        self.init_ctrl = self.model.key_ctrl[key].copy()

        self.leg_qadr = np.array([self.model.joint(j).qposadr[0] for j in LEG_JOINTS])
        self.leg_vadr = np.array([self.model.joint(j).dofadr[0] for j in LEG_JOINTS])
        self.leg_act = np.array([self.model.actuator(j).id for j in LEG_JOINTS])
        self.default_leg = self.init_qpos[self.leg_qadr].copy()
        self.pelvis_id = self.model.body("pelvis").id

        # 높이 스캔 격자 (base yaw 좌표계)
        gx = np.linspace(*self.cfg.scan_x[:2], int(self.cfg.scan_x[2]))
        gy = np.linspace(*self.cfg.scan_y[:2], int(self.cfg.scan_y[2]))
        xx, yy = np.meshgrid(gx, gy, indexing="ij")
        self.scan_points = np.stack([xx.ravel(), yy.ravel()], axis=1)
        self.scan_shape = (len(gx), len(gy))
        self._geomgroup = np.zeros(6, dtype=np.uint8)
        self._geomgroup[TERRAIN_GROUP] = 1
        self._geomid = np.zeros(1, dtype=np.int32)

        n_act = len(LEG_JOINTS)
        self.proprio_dim = 3 + 3 + 1 + 2 + n_act * 3
        self.scan_dim = len(self.scan_points)
        self.scan_slice = slice(self.proprio_dim, self.proprio_dim + self.scan_dim)
        obs_dim = self.proprio_dim + self.scan_dim
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_act,), np.float32)

        self.substep_callbacks: list[Callable[["G1TerrainEnv"], None]] = []
        self.last_action = np.zeros(n_act)
        self._renderer = None

    # ------------------------------------------------------------------ 센서
    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    def _ground_height(self, x: float, y: float) -> float:
        pnt = np.array([x, y, 5.0])
        d = mujoco.mj_ray(
            self.model, self.data, pnt, np.array([0.0, 0.0, -1.0]),
            self._geomgroup, 1, -1, self._geomid,
        )
        return 5.0 - d if d >= 0 else 0.0

    def scan_heights(self) -> np.ndarray:
        """지금 순간의 높이 스캔 (base z - 지형 z - offset), [-1, 1]로 자름."""
        base = self.data.xpos[self.pelvis_id]
        yaw = self._yaw()
        c, s = np.cos(yaw), np.sin(yaw)
        wx = base[0] + c * self.scan_points[:, 0] - s * self.scan_points[:, 1]
        wy = base[1] + s * self.scan_points[:, 0] + c * self.scan_points[:, 1]
        h = np.array([self._ground_height(x, y) for x, y in zip(wx, wy)])
        return np.clip(base[2] - h - self.cfg.scan_offset, -1.0, 1.0)

    def _yaw(self) -> float:
        w, x, y, z = self.data.qpos[3:7]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def _projected_gravity(self) -> np.ndarray:
        rot = self.data.xmat[self.pelvis_id].reshape(3, 3)
        return rot.T @ np.array([0.0, 0.0, -1.0])

    def proprio(self) -> np.ndarray:
        q = self.data.qpos
        v = self.data.qvel
        phase = 2 * np.pi * self.sim_time / self.cfg.gait_period_s
        return np.concatenate([
            v[3:6] * 0.25,  # base 각속도 (body frame)
            self._projected_gravity(),
            [self.cfg.command_vx],
            [np.sin(phase), np.cos(phase)],
            q[self.leg_qadr] - self.default_leg,
            v[self.leg_vadr] * 0.05,
            self.last_action,
        ])

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.proprio(), self.scan_heights()]).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        qpos = self.init_qpos.copy()
        qpos[self.leg_qadr] += self.np_random.uniform(
            -self.cfg.reset_noise, self.cfg.reset_noise, len(self.leg_qadr)
        )
        self.data.qpos[:] = qpos
        self.data.ctrl[:] = self.init_ctrl
        self.last_action[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {"goal_x": self.goal_x}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[self.leg_act] = self.default_leg + self.cfg.action_scale * a
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
            for cb in self.substep_callbacks:
                cb(self)

        base = self.data.xpos[self.pelvis_id]
        vx = float(self.data.qvel[0])
        grav = self._projected_gravity()
        height = base[2] - self._ground_height(base[0], base[1])

        fell = bool(height < self.cfg.fall_height or -grav[2] < self.cfg.fall_tilt_cos)
        success = bool(base[0] >= self.goal_x and not fell)
        timeout = self.sim_time >= self.cfg.max_time_s

        reward = (
            np.exp(-((vx - self.cfg.command_vx) ** 2) / 0.25)
            + 0.5 * np.exp(-(float(self.data.qvel[1]) ** 2) / 0.25)
            - 0.05 * float(np.sum(self.data.qvel[3:5] ** 2))
            - 0.01 * float(np.sum((a - self.last_action) ** 2))
            - 1.0 * float(np.sum(grav[:2] ** 2))
            + 0.2  # 살아있음 보상
        )
        if fell:
            reward -= 10.0
        if success:
            reward += 10.0
        self.last_action = a

        info = {
            "x": float(base[0]),
            "goal_x": self.goal_x,
            "progress": float(np.clip(base[0] / self.goal_x, 0.0, 1.0)),
            "fell": fell,
            "success": success,
            "time": self.sim_time,
        }
        return self._obs(), float(reward), fell or success, bool(timeout and not (fell or success)), info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = self.data.xpos[self.pelvis_id]
        cam.distance, cam.azimuth, cam.elevation = 3.0, 120.0, -20.0
        self._renderer.update_scene(self.data, cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
