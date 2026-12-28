"""Vectorized env with the *official* K1 policy interface, for fine-tuning k1_walk.pt.

Same observation (10 x 69), action (20 joints, scale 0.25, 0.8 target filter) and gains as
booster_deploy, so a fine-tuned network is a drop-in replacement for k1_walk.pt.
Adds what common/stability.py showed (or what a real robot has): 0-80 ms command delay at
5 ms resolution, joint-zero and IMU-mounting errors, sensor noise, soft floors, pushes.
Uneven tiles and slopes are deliberately NOT trained on; they are held-out tests.
"""
from __future__ import annotations

import os, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from common.k1 import DEFAULT_POS  # noqa: E402
from exp4_ppo_cpu.k1_vec_env import (K1VecEnv, quat_rotate_inv, build_model, DECIM, LEG_IDX)  # noqa: E402

# policy joint -> MJCF index, from booster_deploy/tasks/locomotion/robots/k1
PMAP = np.array([2, 6, 10, 16, 3, 7, 11, 17, 4, 8, 12, 18, 5, 9, 13, 19, 14, 20, 15, 21])
NAP, NF, HIST = 20, 69, 10
ARM_FIX = 8          # right_elbow_pitch
MAX_DELAY = 16       # substeps of 5 ms


class FTEnv(K1VecEnv):
    def __init__(self, num_envs=1024, nthread=4, seed=0, max_delay=MAX_DELAY, **kw):
        N = num_envs
        self.max_delay = max_delay
        self.hist = np.zeros((N, HIST, NF), np.float32)
        self.a = np.zeros((N, NAP))
        self.filt = np.tile(DEFAULT_POS, (N, 1))
        self.buf = np.tile(DEFAULT_POS, (N, 8, 1))        # last 8 targets, newest first
        self.dly = np.zeros(N, int)
        self.zero = np.zeros((N, 22))
        self.imu = np.zeros((N, 3))
        super().__init__(num_envs=N, nthread=nthread, seed=seed, latency=False,
                         cmd_ranges=dict(vx=(-0.3, 1.2), vy=(-0.3, 0.3), wz=(-1.2, 1.2)), n_models=24, **kw)
        for i, m in enumerate(self.models):               # a third of the models: soft floor
            if i % 3 == 0:
                m.geom_solref[:, 0] = self.rng.uniform(.02, .06)
        self.weight = np.array([m.body_mass.sum() * 9.81 for m in self.models])[self.env_model]

    def sample_cmd(self, idx):
        super().sample_cmd(idx)
        mode = self.rng.random(len(idx))                  # single-axis commands / mixed
        self.cmd[idx[mode < .35], 1:] = 0
        i = idx[(mode >= .35) & (mode < .5)]
        self.cmd[i, :2] = 0
        self.cmd[i, 2] = self.rng.uniform(.3, 1.2, len(i)) * self.rng.choice([-1, 1], len(i))
        i = idx[(mode >= .5) & (mode < .6)]                # sideways only
        self.cmd[i] = 0
        self.cmd[i, 1] = self.rng.uniform(.1, .3, len(i)) * self.rng.choice([-1, 1], len(i))
        i = idx[(mode >= .6) & (mode < .68)]               # backwards only
        self.cmd[i] = 0
        self.cmd[i, 0] = self.rng.uniform(-.3, -.1, len(i))

    def reset_idx(self, idx):
        if len(idx) == 0:
            return
        super().reset_idx(idx)
        n = len(idx)
        self.dly[idx] = self.rng.integers(0, self.max_delay + 1, n)
        self.zero[idx] = 0
        self.zero[np.ix_(idx, LEG_IDX)] = np.deg2rad(self.rng.uniform(-2, 2, (n, 12)))
        self.imu[idx, :2] = np.deg2rad(self.rng.uniform(-1.5, 1.5, (n, 2)))
        self.a[idx] = 0
        self.filt[idx] = DEFAULT_POS
        self.buf[idx] = DEFAULT_POS
        self.hist[idx] = self.frame()[idx][:, None]       # history_init == "repeat"

    def frame(self, noisy=True):
        qpos, qvel = self._parts()
        g = quat_rotate_inv(qpos[:, 3:7], np.tile([0., 0., -1.], (self.N, 1)))
        w = qvel[:, 3:6]
        g, w = g - np.cross(self.imu, g), w - np.cross(self.imu, w)
        q = (qpos[:, 7:] - self.zero - DEFAULT_POS)[:, PMAP]
        o = np.concatenate([w, g, self.cmd, q, qvel[:, 6:][:, PMAP] * .1, self.a], 1)
        if noisy and self.randomize:
            s = np.r_[np.full(3, .15), np.full(3, .03), np.zeros(3), np.full(20, .01), np.full(20, .08), np.zeros(20)]
            o = o + self.rng.uniform(-1, 1, o.shape) * s
        return np.clip(o, -100, 100).astype(np.float32)

    def observe(self):
        return self.hist.reshape(self.N, -1).copy()

    def privileged(self):
        """Critic input: noise-free frame + things the robot cannot measure."""
        qpos, qvel = self._parts()
        v = quat_rotate_inv(qpos[:, 3:7], qvel[:, :3])
        a = self.sadr
        load = self.sens[:, [a["left_touch"], a["right_touch"]]] / self.weight[:, None]
        fz = self.sens[:, [a["left_pos"] + 2, a["right_pos"] + 2]]
        tgt = (self.buf[:, 1:5, LEG_IDX[0]:] - DEFAULT_POS[LEG_IDX]).reshape(self.N, -1)
        return np.concatenate([self.frame(noisy=False), v, qpos[:, 2:3], load, fz * 10, tgt,
                               self.dly[:, None] / self.max_delay if self.max_delay else self.dly[:, None]], 1).astype(np.float32)

    def targets(self, act):
        """raw policy output -> joint targets (booster_deploy _action_to_targets)."""
        r = np.zeros((len(act), 22))
        r[:, PMAP] = act
        r[:, ARM_FIX] -= .2
        self.filt += .8 * (DEFAULT_POS + .25 * r - self.filt)
        return self.filt

    def step(self, act):
        act = np.clip(act, -100, 100)
        self.prev_a, self.a = self.a, act.astype(float)
        self.buf = np.roll(self.buf, 1, axis=1)
        self.buf[:, 0] = self.targets(act)
        d = np.clip(self.dly + self.rng.integers(-1, 2, self.N) * (self.dly > 0), 0, None)   # +-5 ms jitter
        lag = np.ceil(np.clip(d[:, None] - np.arange(DECIM)[None], 0, None) / DECIM).astype(int)
        ctrl = self.buf[np.arange(self.N)[:, None], lag] + self.zero[:, None]
        if self.push:
            self.push_timer -= 1
            p = np.where(self.push_timer <= 0)[0]
            if len(p):
                self.state[p, self.v0:self.v0 + 2] += self.rng.uniform(-.7, .7, (len(p), 2))
                self.state[p, self.v0 + 3:self.v0 + 5] += self.rng.uniform(-.5, .5, (len(p), 2))
                self.push_timer[p] = self.rng.integers(150, 400, len(p))
        if not hasattr(self, "_so"):
            self._so, self._sd = np.zeros((self.N, DECIM, self.nstate)), np.zeros((self.N, DECIM, self.ns))
        self.roller.rollout(self.model_list, self.datas, np.ascontiguousarray(self.state), np.ascontiguousarray(ctrl),
                            nstep=DECIM, skip_checks=True, state=self._so, sensordata=self._sd)
        self.state, self.sens = self._so[:, -1].copy(), self._sd[:, -1].copy()
        self.load = self._sd[:, :, [self.sadr["left_touch"], self.sadr["right_touch"]]].mean(1) / self.weight[:, None]
        self.ep_len += 1
        rew, terms = self.compute_reward()
        done, timeout = self.check_done()
        rew = rew - 5. * (done & ~timeout)
        self.sample_cmd(np.where(self.ep_len % 250 == 0)[0])
        self.hist[:, :-1] = self.hist[:, 1:].copy()
        self.hist[:, -1] = self.frame()
        idx = np.where(done)[0]
        info = dict(terms=terms, timeout=timeout, done_idx=idx, ep_len=self.ep_len[idx].copy())
        self.reset_idx(idx)
        return self.observe(), rew.astype(np.float32), done, info

    def compute_reward(self):
        qpos, qvel = self._parts()
        quat, a, cmd = qpos[:, 3:7], self.sadr, self.cmd
        v, w = quat_rotate_inv(quat, qvel[:, :3]), qvel[:, 3:6]
        g = quat_rotate_inv(quat, np.tile([0., 0., -1.], (self.N, 1)))
        dq = qvel[:, 6:][:, LEG_IDX]
        P = [self.sens[:, a[f"{s}_pos"]:a[f"{s}_pos"] + 3] for s in ("left", "right")]
        V = [self.sens[:, a[f"{s}_vel"]:a[f"{s}_vel"] + 3] for s in ("left", "right")]
        fz = np.stack([P[0][:, 2], P[1][:, 2]], 1)
        fv = np.stack([np.linalg.norm(V[0][:, :2], axis=1), np.linalg.norm(V[1][:, :2], axis=1)], 1)
        contact = self.load > .02
        stand = np.linalg.norm(cmd, axis=1) < .05
        ev = ((cmd[:, :2] - v[:, :2]) ** 2).sum(1)
        ew = (cmd[:, 2] - w[:, 2]) ** 2
        # steadiness is only paid while the command is followed; without this gate the policy learned to
        # stand still for turn/back/side commands (runs/v2_ignores_turn), and to walk slowly before that
        gate = np.exp(-ev / .1) * np.exp(-ew / .25)
        t = dict(
            track_lin=2.0 * np.exp(-ev / .1) + 1.5 * np.exp(-ev / .02),
            track_ang=1.5 * np.exp(-ew / .25),
            upright=2.0 * gate * np.exp(-(g[:, 0] / .06) ** 2 - (g[:, 1] / .03) ** 2),   # pitch 3.4 deg, roll 1.7 deg
            calm=1.5 * gate * np.exp(-(w[:, :2] ** 2).sum(1) / .35 ** 2),             # 0.35 rad/s = 20 deg/s
            lin_z=-1.0 * v[:, 2] ** 2,
            action_rate=-.01 * ((self.a - self.prev_a) ** 2).sum(1),
            dof_vel=-2e-4 * (dq ** 2).sum(1),
            speed_lim=-.05 * (np.clip(np.abs(dq) - 9., 0, None) ** 2).sum(1),
            impact=-1. * (np.clip(self.load - 1.3, 0, None) ** 2).sum(1),
            slip=-.2 * (contact * fv ** 2).sum(1),
            clearance=-3. * (np.clip(.05 - fz, 0, None) * fv * ~contact).sum(1),
            feet_dist=-2. * np.clip(.15 - np.abs(quat_rotate_inv(quat, P[0] - P[1])[:, 1]), 0, None),
            stand_still=-.3 * stand * (np.abs(dq).mean(1) + (~contact).sum(1)),
            alive=np.full(self.N, .3))
        return sum(t.values()), {k: float(np.mean(x)) for k, x in t.items()}
