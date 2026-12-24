"""Shared K1 MuJoCo helpers (pure numpy, CPU) used by Exp2-4.

Joint order = MJCF order = booster_deploy K1_CFG.joint_names:
 0 head_yaw 1 head_pitch
 2 L_sh_pitch 3 L_sh_roll 4 L_elb_pitch 5 L_elb_yaw
 6 R_sh_pitch 7 R_sh_roll 8 R_elb_pitch 9 R_elb_yaw
10 L_hip_pitch 11 L_hip_roll 12 L_hip_yaw 13 L_knee 14 L_ank_pitch 15 L_ank_roll
16 R_hip_pitch 17 R_hip_roll 18 R_hip_yaw 19 R_knee 20 R_ank_pitch 21 R_ank_roll
"""
from __future__ import annotations

import os
import numpy as np
import mujoco

EXT = os.environ.get("K1_EXT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ext"))
MJCF = os.path.join(EXT, "booster_assets", "robots", "K1", "K1_22dof.xml")

NJ = 22
LEG_L = slice(10, 16)
LEG_R = slice(16, 22)

# Values from booster_deploy tasks/locomotion/robots/k1 (official walking policy)
DEFAULT_POS = np.array([
    0, 0,
    0.2, -1.25, 0, -0.5,
    0.2, 1.25, 0, 0.5,
    -0.15, 0, 0, 0.3, -0.15, 0,
    -0.15, 0, 0, 0.3, -0.15, 0,
], dtype=np.float64)
KP = np.array([4, 4, 20, 20, 20, 20, 20, 20, 20, 20,
               100, 100, 100, 100, 65, 65, 100, 100, 100, 100, 65, 65], dtype=np.float64)
KD = np.array([1, 1, 2, 2, 2, 2, 2, 2, 2, 2,
               2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 1, 1], dtype=np.float64)
# Firmware "prepare" gains (stiff position hold), useful for model-based control
KP_STIFF = np.array([40, 40, 40, 50, 20, 20, 40, 50, 20, 20,
                     350, 350, 180, 350, 250, 250, 350, 350, 180, 350, 250, 250], dtype=np.float64)
KD_STIFF = np.array([1.5, 1.5, .5, 1.5, .2, .2, .5, 1.5, .2, .2,
                     7.5, 7.5, 3, 5.5, 5, 5, 7.5, 7.5, 3, 5.5, 5, 5], dtype=np.float64)
EFFORT = np.array([6, 6, 14, 14, 14, 14, 14, 14, 14, 14,
                   30, 20, 15, 35, 24, 15, 30, 20, 15, 35, 24, 15], dtype=np.float64)


def load_model(physics_dt=0.002, friction=None):
    m = mujoco.MjModel.from_xml_path(MJCF)
    m.opt.timestep = physics_dt
    if friction is not None:
        m.geom_friction[:, 0] = friction
    return m


def quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def projected_gravity(q):
    return quat_to_mat(q).T @ np.array([0.0, 0.0, -1.0])


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class K1Sim:
    """Minimal PD-position-controlled K1 in MuJoCo."""

    def __init__(self, physics_dt=0.002, decimation=10, kp=KP, kd=KD,
                 friction=None, init_height=None, seed=0):
        self.m = load_model(physics_dt, friction)
        self.d = mujoco.MjData(self.m)
        self.decimation = decimation
        self.dt = physics_dt * decimation
        self.kp = np.array(kp, dtype=np.float64)
        self.kd = np.array(kd, dtype=np.float64)
        self.rng = np.random.default_rng(seed)
        self.trunk = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self.lfoot = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.rfoot = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.floor = 0
        self.init_height = init_height
        self.reset()

    def reset(self, qj=None, noise=0.0):
        mujoco.mj_resetData(self.m, self.d)
        qj = DEFAULT_POS.copy() if qj is None else np.array(qj, dtype=np.float64)
        if noise:
            qj = qj + self.rng.uniform(-noise, noise, NJ)
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[7:] = qj
        self.d.qpos[2] = 1.0
        mujoco.mj_kinematics(self.m, self.d)
        # put lowest foot geom on the ground
        zmin = min(self._foot_bottom(self.lfoot), self._foot_bottom(self.rfoot))
        self.d.qpos[2] = 1.0 - zmin + 0.001 if self.init_height is None else self.init_height
        mujoco.mj_forward(self.m, self.d)
        self.t = 0.0
        return self

    def _foot_bottom(self, body):
        zs = []
        for g in range(self.m.ngeom):
            if self.m.geom_bodyid[g] == body and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                c = self.d.geom_xpos[g]
                R = self.d.geom_xmat[g].reshape(3, 3)
                s = self.m.geom_size[g]
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        for sz in (-1, 1):
                            zs.append((c + R @ (s * np.array([sx, sy, sz])))[2])
        return min(zs)

    # --- state accessors ---
    @property
    def qj(self):
        return self.d.qpos[7:].copy()

    @property
    def dqj(self):
        return self.d.qvel[6:].copy()

    @property
    def base_quat(self):
        return self.d.qpos[3:7].copy()

    @property
    def base_ang_vel_b(self):
        return self.d.qvel[3:6].copy()

    @property
    def base_lin_vel_b(self):
        return quat_to_mat(self.d.qpos[3:7]).T @ self.d.qvel[:3]

    def foot_contacts(self):
        lc = rc = False
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if self.lfoot in (b1, b2):
                lc = True
            if self.rfoot in (b1, b2):
                rc = True
        return lc, rc

    def bad_contact(self):
        """True if anything other than the feet touches the floor."""
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            other = b2 if b1 == 0 else (b1 if b2 == 0 else None)
            if other is not None and other not in (self.lfoot, self.rfoot):
                return True
        return False

    def step(self, target, push=None):
        if push is not None:
            self.d.xfrc_applied[self.trunk, :3] = push
        else:
            self.d.xfrc_applied[self.trunk, :3] = 0
        for _ in range(self.decimation):
            tau = self.kp * (target - self.d.qpos[7:]) - self.kd * self.d.qvel[6:]
            self.d.ctrl[:] = np.clip(tau, -EFFORT, EFFORT)
            mujoco.mj_step(self.m, self.d)
        self.t += self.dt

    def fallen(self):
        return self.d.qpos[2] < 0.30 or projected_gravity(self.d.qpos[3:7])[2] > -0.6
