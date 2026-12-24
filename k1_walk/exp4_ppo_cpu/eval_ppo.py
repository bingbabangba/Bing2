"""Evaluate an exported PPO policy (runs/<run>/policy.pt) with the same test
battery as Exp1. Pushes are applied as trunk forces (xfrc) for 0.1 s, like Exp1.

Usage: python eval_ppo.py --run main [--policy path]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import deque

import numpy as np
import mujoco
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from exp4_ppo_cpu.k1_vec_env import build_model, LEG_IDX, NA, DECIM, POLICY_DT, quat_rotate_inv  # noqa: E402
from common.k1 import DEFAULT_POS  # noqa: E402

torch.set_num_threads(1)


class Runner:
    def __init__(self, policy, friction=1.0, extra_mass=0.0, kp_scale=1.0, latency_steps=0, gait_period=0.6):
        self.pol = policy
        self.m = build_model(kp_scale=kp_scale, friction=friction, trunk_mass_add=extra_mass)
        self.d = mujoco.MjData(self.m)
        self.d.qpos[3:7] = [1, 0, 0, 0]
        self.d.qpos[7:] = DEFAULT_POS
        self.d.qpos[2] = 1.0
        mujoco.mj_forward(self.m, self.d)
        sole = min(self.d.site("left_sole").xpos[2], self.d.site("right_sole").xpos[2])
        self.d.qpos[2] = 1.0 - (sole - 0.005)
        mujoco.mj_forward(self.m, self.d)
        self.trunk = self.m.body("trunk").id
        self.act = np.zeros(NA)
        self.phase = 0.0
        self.period = gait_period
        self.q = deque()
        self.lat = latency_steps
        self.push = []

    def obs(self, cmd):
        qp, qv = self.d.qpos, self.d.qvel
        g = quat_rotate_inv(qp[None, 3:7], np.array([[0, 0, -1.0]]))[0]
        ph = 2 * np.pi * self.phase
        return np.concatenate([qv[3:6] * 0.25, g, np.array(cmd) * [2, 2, 0.25],
                               qp[7:][LEG_IDX] - DEFAULT_POS[LEG_IDX], qv[6:][LEG_IDX] * 0.05,
                               self.act, [np.sin(ph), np.cos(ph)]]).astype(np.float32)

    def run(self, cmd, duration=12.0):
        n = int(duration / POLICY_DT)
        vels, yaws = [], []
        fell, fall_t = False, None
        for i in range(n):
            with torch.no_grad():
                a = self.pol(torch.from_numpy(self.obs(cmd))[None])[0].numpy().astype(np.float64)
            self.act = a
            self.q.append(a)
            applied = self.q.popleft() if len(self.q) > self.lat else self.q[0]
            ctrl = DEFAULT_POS.copy()
            ctrl[LEG_IDX] += 0.25 * applied
            t = self.d.time
            f = np.zeros(6)
            for (t0, dur, F) in self.push:
                if t0 <= t < t0 + dur:
                    f[:3] = F
            self.d.xfrc_applied[self.trunk] = f
            self.d.ctrl[:] = ctrl
            for _ in range(DECIM):
                mujoco.mj_step(self.m, self.d)
            self.phase = (self.phase + POLICY_DT / self.period) % 1.0
            g = quat_rotate_inv(self.d.qpos[None, 3:7], np.array([[0, 0, -1.0]]))[0]
            if self.d.qpos[2] < 0.3 or g[2] > -0.5:
                fell, fall_t = True, i * POLICY_DT
                break
            if i * POLICY_DT > 2.0:
                vb = quat_rotate_inv(self.d.qpos[None, 3:7], self.d.qvel[None, :3])[0]
                vels.append(vb[:2])
                yaws.append(self.d.qvel[5])
        v = np.mean(vels, 0) if vels else np.zeros(2)
        return dict(cmd=list(cmd), fell=fell, fall_t=fall_t, vx=float(v[0]), vy=float(v[1]),
                    yaw_rate=float(np.mean(yaws)) if yaws else 0.0,
                    dist=float(np.linalg.norm(self.d.qpos[:2])))


def evaluate(policy, dur=12.0, verbose=True):
    R = {}
    tr = []
    for cmd in [(0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (1.0, 0, 0), (1.4, 0, 0),
                (-0.3, 0, 0), (0, 0.3, 0), (0, 0, 1.0), (0.5, 0, 0.5)]:
        r = Runner(policy).run(cmd, dur)
        tr.append(r)
        verbose and print("track", r, flush=True)
    R["tracking"] = tr
    rob = {}
    for name, kw in [("nominal", {}), ("friction_0.25", dict(friction=0.25)), ("payload_+1.5kg", dict(extra_mass=1.5)),
                     ("payload_+3kg", dict(extra_mass=3.0)), ("kp_x0.8", dict(kp_scale=0.8)), ("kp_x1.2", dict(kp_scale=1.2)),
                     ("latency_20ms", dict(latency_steps=1)), ("latency_40ms", dict(latency_steps=2)),
                     ("latency_60ms", dict(latency_steps=3)), ("latency_100ms", dict(latency_steps=5))]:
        rob[name] = Runner(policy, **kw).run((0.5, 0, 0), dur)
        verbose and print(name, rob[name], flush=True)
    R["robustness"] = rob
    push = {}
    for dname, vec in [("forward", np.array([1, 0, 0])), ("lateral", np.array([0, 1, 0]))]:
        ok_max = 0
        for F in [20, 40, 60, 80, 100, 130, 160, 200, 250, 300]:
            r = Runner(policy)
            r.push = [(4.0, 0.1, vec * F)]
            res = r.run((0.3, 0, 0), 8.0)
            if res["fell"]:
                break
            ok_max = F
        push[dname] = dict(max_force_N_0p1s=ok_max, impulse_Ns=ok_max * 0.1)
        verbose and print("push", dname, push[dname], flush=True)
    R["push"] = push
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--policy", default=None)
    args = ap.parse_args()
    path = args.policy or os.path.join(os.path.dirname(__file__), "runs", args.run, "policy.pt")
    pol = torch.jit.load(path)
    R = evaluate(pol)
    out = os.path.join(os.path.dirname(__file__), "..", "results", f"exp4_ppo_{args.run}.json")
    json.dump(R, open(out, "w"), indent=2)
    print("saved", out)
