"""Vectorized K1 locomotion env on CPU using mujoco.rollout (multithreaded C).

- 50 Hz policy, 200 Hz physics (dt=0.005, 4 substeps) -- same as Booster's Isaac Lab setup.
- PD implemented *inside MuJoCo* as affine 'general' actuators (kp, kd), so the
  4 physics substeps of all envs run in one multithreaded C call.
- Actions: 12 leg joints (arms/head held at default pose).
- Domain randomization: friction, trunk mass/CoM, Kp/Kd scale, action latency
  (uniform 0..max_delay_ms per episode, 5 ms resolution), random pushes (base
  velocity kicks), observation noise.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import mujoco
from mujoco import rollout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.k1 import MJCF, DEFAULT_POS, KP, KD, EFFORT  # noqa: E402

LEG_IDX = np.arange(10, 22)
NA = len(LEG_IDX)
PHYS_DT = 0.005
DECIM = 4
POLICY_DT = PHYS_DT * DECIM


def build_model(kp_scale=1.0, kd_scale=1.0, friction=1.0, trunk_mass_add=0.0, com_shift=(0, 0, 0),
                kp=KP, kd=KD):
    spec = mujoco.MjSpec.from_file(MJCF)
    spec.option.timestep = PHYS_DT
    # implicitfast is REQUIRED: with Euler the light arm joints chatter at the substep
    # rate (see common/check_chatter.py) and corrupt gyro observations and rewards.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.iterations = 10
    spec.option.ls_iterations = 10
    for i, a in enumerate(spec.actuators):
        kpi, kdi = kp[i] * kp_scale, kd[i] * kd_scale
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm = np.r_[kpi, np.zeros(9)]
        a.biasprm = np.r_[0.0, -kpi, -kdi, np.zeros(7)]
        a.forcelimited = 1
        a.forcerange = np.array([-EFFORT[i], EFFORT[i]])
        a.ctrllimited = 0
    # feet sensors
    for side in ("left", "right"):
        b = spec.body(f"{side}_ankle_roll_link")
        s = b.add_site(name=f"{side}_sole", pos=[0.026, 0, -0.038], size=[0.09, 0.035, 0.005],
                       type=mujoco.mjtGeom.mjGEOM_BOX)
        s.group = 4
    for side in ("left", "right"):
        spec.add_sensor(name=f"{side}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_sole")
    for side in ("left", "right"):
        spec.add_sensor(name=f"{side}_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_sole")
        spec.add_sensor(name=f"{side}_vel", type=mujoco.mjtSensor.mjSENS_FRAMELINVEL,
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{side}_sole")
    m = spec.compile()
    m.geom_friction[:, 0] = friction
    tid = m.body("trunk").id
    m.body_mass[tid] += trunk_mass_add
    m.body_ipos[tid] += np.array(com_shift)
    return m


def quat_rotate_inv(q, v):
    """q: (N,4) wxyz, v: (N,3) -> R(q)^T v"""
    w, x, y, z = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    qv = np.concatenate([x, y, z], 1)
    a = v * (2.0 * w * w - 1.0)
    b = np.cross(qv, v) * w * 2.0
    c = qv * np.sum(qv * v, 1, keepdims=True) * 2.0
    return a - b + c


class K1VecEnv:
    def __init__(self, num_envs=256, nthread=4, seed=0, randomize=True, n_models=16,
                 cmd_ranges=None, episode_s=20.0, push=True, max_delay_ms=60.0, act_hist=0):
        self.N = num_envs
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        self.push = push and randomize
        # latency in physics substeps; the pending commands live in act_hist (newest first)
        self.max_lag = int(round(max_delay_ms / 1000 / PHYS_DT)) if randomize else 0
        self.lag_cap = self.max_lag  # train_ppo.py may ramp this up (curriculum)
        self.n_hist = act_hist  # older actions given to the policy (besides the last one)
        self.H = max(-(-self.max_lag // DECIM), act_hist) + 1
        self.cmd_ranges = cmd_ranges or dict(vx=(-0.4, 1.0), vy=(-0.3, 0.3), wz=(-1.0, 1.0))
        self.max_steps = int(episode_s / POLICY_DT)
        # a pool of randomized models; envs are assigned to models
        if randomize:
            self.models = []
            for _ in range(n_models):
                self.models.append(build_model(
                    kp_scale=self.rng.uniform(0.85, 1.15), kd_scale=self.rng.uniform(0.8, 1.2),
                    friction=self.rng.uniform(0.3, 1.2), trunk_mass_add=self.rng.uniform(-0.5, 2.0),
                    com_shift=self.rng.uniform(-0.02, 0.02, 3)))
        else:
            self.models = [build_model()]
        self.m0 = self.models[0]
        self.env_model = self.rng.integers(0, len(self.models), self.N)
        self.model_list = [self.models[i] for i in self.env_model]
        self.datas = [mujoco.MjData(self.m0) for _ in range(nthread)]
        self.roller = rollout.Rollout(nthread=nthread)
        self.spec_state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.nstate = mujoco.mj_stateSize(self.m0, self.spec_state)
        self.nq, self.nv, self.nu = self.m0.nq, self.m0.nv, self.m0.nu
        self.q0 = 1  # time occupies index 0
        self.v0 = 1 + self.nq
        # sensors
        self.ns = self.m0.nsensordata
        self.sadr = {self.m0.sensor(i).name: int(self.m0.sensor_adr[i]) for i in range(self.m0.nsensor)}
        # default state
        d = mujoco.MjData(self.m0)
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[7:] = DEFAULT_POS
        d.qpos[2] = 1.0
        mujoco.mj_forward(self.m0, d)
        sole_z = min(d.site("left_sole").xpos[2], d.site("right_sole").xpos[2])
        d.qpos[2] = 1.0 - (sole_z - 0.005)
        mujoco.mj_forward(self.m0, d)
        self.base_h0 = d.qpos[2]
        self.default_state = np.zeros(self.nstate)
        mujoco.mj_getState(self.m0, d, self.default_state, self.spec_state)
        self.state = np.tile(self.default_state, (self.N, 1))
        self.sens = np.zeros((self.N, self.ns))
        self.ctrl = np.tile(DEFAULT_POS, (self.N, 1))
        self.actions = np.zeros((self.N, NA))
        self.last_actions = np.zeros((self.N, NA))
        self.act_hist = np.zeros((self.N, self.H, NA))
        self.cmd = np.zeros((self.N, 3))
        self.phase = np.zeros(self.N)
        self.gait_period = 0.6
        self.ep_len = np.zeros(self.N, dtype=np.int64)
        self.lag = np.zeros(self.N, dtype=np.int64)
        self.push_timer = self.rng.integers(150, 400, self.N)
        self.air_time = np.zeros((self.N, 2))
        self.last_contact = np.zeros((self.N, 2), dtype=bool)
        self.obs_dim = 3 + 3 + 3 + NA * 3 + 2 + NA * act_hist
        self.reset_idx(np.arange(self.N))
        self.ep_rew_terms = {}

    # ------------------------------------------------------------------
    def sample_cmd(self, idx):
        n = len(idx)
        r = self.cmd_ranges
        c = np.stack([self.rng.uniform(*r["vx"], n), self.rng.uniform(*r["vy"], n),
                      self.rng.uniform(*r["wz"], n)], 1)
        stand = self.rng.random(n) < 0.1
        c[stand] = 0
        small = np.linalg.norm(c[:, :2], axis=1) < 0.1
        c[small, :2] = 0
        self.cmd[idx] = c

    def reset_idx(self, idx):
        if len(idx) == 0:
            return
        st = np.tile(self.default_state, (len(idx), 1))
        if self.randomize:
            st[:, self.q0 + 7:self.q0 + self.nq] += self.rng.uniform(-0.05, 0.05, (len(idx), 22))
            st[:, self.v0:self.v0 + 6] += self.rng.uniform(-0.2, 0.2, (len(idx), 6))
            yaw = self.rng.uniform(-np.pi, np.pi, len(idx))
            st[:, self.q0 + 3] = np.cos(yaw / 2)
            st[:, self.q0 + 6] = np.sin(yaw / 2)
        st[:, self.q0:self.q0 + 2] = 0
        self.state[idx] = st
        self.actions[idx] = 0
        self.last_actions[idx] = 0
        self.act_hist[idx] = 0
        self.ep_len[idx] = 0
        self.phase[idx] = self.rng.random(len(idx))
        self.air_time[idx] = 0
        self.last_contact[idx] = True
        self.sample_cmd(idx)
        self.lag[idx] = self.rng.integers(0, self.lag_cap + 1, len(idx))
        self.sens[idx] = 0

    # ------------------------------------------------------------------
    def _parts(self):
        s = self.state
        qpos = s[:, self.q0:self.q0 + self.nq]
        qvel = s[:, self.v0:self.v0 + self.nv]
        return qpos, qvel

    def observe(self):
        qpos, qvel = self._parts()
        quat = qpos[:, 3:7]
        g = quat_rotate_inv(quat, np.tile([0.0, 0.0, -1.0], (self.N, 1)))
        angv = qvel[:, 3:6]  # free joint angular velocity is in body frame
        dq = qpos[:, 7:][:, LEG_IDX] - DEFAULT_POS[LEG_IDX]
        dv = qvel[:, 6:][:, LEG_IDX]
        ph = 2 * np.pi * self.phase
        obs = np.concatenate([
            angv * 0.25, g, self.cmd * np.array([2.0, 2.0, 0.25]),
            dq, dv * 0.05, self.actions, np.sin(ph)[:, None], np.cos(ph)[:, None]], 1)
        if self.randomize:
            noise = np.concatenate([np.full(3, 0.05), np.full(3, 0.05), np.zeros(3),
                                    np.full(NA, 0.01), np.full(NA, 0.075), np.zeros(NA), np.zeros(2)])
            obs = obs + self.rng.uniform(-1, 1, obs.shape) * noise
        # older actions, newest first: lets the policy infer the latency and what is still in flight
        obs = np.concatenate([obs, self.act_hist[:, 1:1 + self.n_hist].reshape(self.N, -1)], 1)
        return obs.astype(np.float32)

    def step(self, actions):
        actions = np.clip(actions, -10, 10)
        self.last_actions = self.actions.copy()
        self.actions = actions.copy()
        self.act_hist = np.concatenate([actions[:, None], self.act_hist[:, :-1]], 1)
        # substep j of this policy step runs the command computed ceil((lag - j) / DECIM) steps ago
        back = np.maximum(0, -((np.arange(DECIM)[None] - self.lag[:, None]) // DECIM))
        ctrl = np.repeat(self.ctrl[:, None, :], DECIM, axis=1)
        ctrl[:, :, LEG_IDX] += 0.25 * self.act_hist[np.arange(self.N)[:, None], back]
        # pushes: base velocity kick
        if self.push:
            self.push_timer -= 1
            p = np.where(self.push_timer <= 0)[0]
            if len(p):
                self.state[p, self.v0:self.v0 + 2] += self.rng.uniform(-0.6, 0.6, (len(p), 2))
                self.push_timer[p] = self.rng.integers(250, 500, len(p))
        if not hasattr(self, "_st_out") or self._st_out.shape[0] != self.N:
            self._st_out = np.zeros((self.N, DECIM, self.nstate))
            self._sd_out = np.zeros((self.N, DECIM, self.ns))
        self.roller.rollout(self.model_list, self.datas, np.ascontiguousarray(self.state),
                            np.ascontiguousarray(ctrl),
                            nstep=DECIM, skip_checks=True, state=self._st_out, sensordata=self._sd_out)
        self.state = self._st_out[:, -1].copy()
        self.sens = self._sd_out[:, -1].copy()
        self.ep_len += 1
        self.phase = (self.phase + POLICY_DT / self.gait_period) % 1.0
        rew, terms = self.compute_reward()
        done, timeout = self.check_done()
        rew = rew + np.where(done & ~timeout, -2.0, 0.0)
        # resample commands every 5 s
        resample = np.where(self.ep_len % 250 == 0)[0]
        self.sample_cmd(resample)
        reset = np.where(done)[0]
        info = dict(terms=terms, timeout=timeout, done_idx=reset, ep_len=self.ep_len[reset].copy())
        self.reset_idx(reset)
        return self.observe(), rew.astype(np.float32), done, info

    def check_done(self):
        qpos, _ = self._parts()
        g = quat_rotate_inv(qpos[:, 3:7], np.tile([0.0, 0.0, -1.0], (self.N, 1)))
        fall = (qpos[:, 2] < 0.32) | (g[:, 2] > -0.6) | ~np.isfinite(qpos).all(1)
        timeout = self.ep_len >= self.max_steps
        return fall | timeout, timeout & ~fall

    def compute_reward(self):
        qpos, qvel = self._parts()
        quat = qpos[:, 3:7]
        v_b = quat_rotate_inv(quat, qvel[:, 0:3])
        w_b = qvel[:, 3:6]
        g = quat_rotate_inv(quat, np.tile([0.0, 0.0, -1.0], (self.N, 1)))
        dqj = qvel[:, 6:]
        qj = qpos[:, 7:]
        a = self.sadr
        touch = self.sens[:, [a["left_touch"], a["right_touch"]]]
        contact = touch > 1.0
        lpos, lvel = self.sens[:, a["left_pos"]:a["left_pos"] + 3], self.sens[:, a["left_vel"]:a["left_vel"] + 3]
        rpos, rvel = self.sens[:, a["right_pos"]:a["right_pos"] + 3], self.sens[:, a["right_vel"]:a["right_vel"] + 3]
        feet_z = np.stack([lpos[:, 2], rpos[:, 2]], 1)
        feet_vxy = np.stack([np.linalg.norm(lvel[:, :2], axis=1), np.linalg.norm(rvel[:, :2], axis=1)], 1)
        cmd = self.cmd
        standing = np.linalg.norm(cmd, axis=1) < 0.05

        # gait clock: left stance for phase<0.5, right stance for phase>=0.5
        stance_l = self.phase < 0.5
        des_contact = np.stack([stance_l, ~stance_l], 1)
        des_contact[standing] = True

        t = {}
        t["track_lin"] = 1.5 * np.exp(-np.sum((cmd[:, :2] - v_b[:, :2]) ** 2, 1) / 0.1)
        t["track_ang"] = 1.5 * np.exp(-(cmd[:, 2] - w_b[:, 2]) ** 2 / 0.25)
        t["lin_z"] = -1.0 * v_b[:, 2] ** 2
        t["ang_xy"] = -0.05 * np.sum(w_b[:, :2] ** 2, 1)
        t["orient"] = -5.0 * np.sum(g[:, :2] ** 2, 1)
        t["height"] = -20.0 * (qpos[:, 2] - (self.base_h0 - 0.02)) ** 2
        t["action_rate"] = -0.01 * np.sum((self.actions - self.last_actions) ** 2, 1)
        t["dof_vel"] = -1e-4 * np.sum(dqj[:, LEG_IDX] ** 2, 1)
        # K1 motor envelope: keep leg joints well below the no-load speed (12-17 rad/s, knee 12.57)
        t["speed_lim"] = -0.05 * np.sum(np.clip(np.abs(dqj[:, LEG_IDX]) - 7.0, 0, None) ** 2, 1)
        t["contact"] = 1.0 * np.mean(contact == des_contact, 1)
        swing = ~des_contact
        t["clearance"] = -100.0 * np.sum(swing * np.clip(0.06 - feet_z, 0, None) ** 2, 1) * (~standing)
        t["slip"] = -0.1 * np.sum(contact * feet_vxy ** 2, 1)
        t["hip_dev"] = -0.5 * np.sum((qj[:, [11, 12, 17, 18]] - DEFAULT_POS[[11, 12, 17, 18]]) ** 2, 1)
        t["feet_dist"] = -2.0 * np.clip(0.17 - np.abs(quat_rotate_inv(quat, lpos - rpos)[:, 1]), 0, None)
        t["alive"] = np.full(self.N, 0.3)
        rew = sum(t.values())
        return rew, {k: float(np.mean(v)) for k, v in t.items()}
