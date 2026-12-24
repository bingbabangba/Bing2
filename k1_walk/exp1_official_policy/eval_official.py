"""Exp1: headless MuJoCo evaluation of Booster's official K1 RL walking policy
(booster_deploy/tasks/locomotion/robots/k1/models/k1_walk.pt).

Runs the *same* policy/observation code that booster_deploy uses on the real
robot, but replaces the viewer loop with a headless loop and adds stress tests:
velocity tracking, pushes, friction, payload, PD-gain error and action latency.

Usage:  python eval_official.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque

import numpy as np

EXT = os.environ.get("K1_EXT", "/tmp/claude-0/s/485268019531/scratchpad/ext")
sys.path.insert(0, os.path.join(EXT, "booster_deploy"))

import mujoco  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

import tasks.locomotion.robots.k1  # noqa: E402,F401  (registers k1_walk)
from booster_deploy.utils.registry import get_task  # noqa: E402
from booster_deploy.controllers.mujoco_controller import MujocoController  # noqa: E402


class HeadlessK1(MujocoController):
    """MujocoController without viewer, with disturbance hooks."""

    def __init__(self, cfg, latency_steps=0, kp_scale=1.0, friction=None,
                 extra_mass=0.0, seed=0):
        super().__init__(cfg)
        self.rng = np.random.default_rng(seed)
        self.latency_steps = latency_steps
        self.target_queue = deque()
        if kp_scale != 1.0:
            self.robot.joint_stiffness = self.robot.joint_stiffness * kp_scale
        if friction is not None:
            self.mj_model.geom_friction[:, 0] = friction
        trunk = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        self.trunk_id = trunk
        if extra_mass:
            self.mj_model.body_mass[trunk] += extra_mass
        mujoco.mj_setConst(self.mj_model, self.mj_data)
        self.push_schedule = []  # list of (t_start, duration, force_xyz)

    def update_vel_command(self):  # no stdin in headless mode
        pass

    def ctrl_step(self, dof_targets):
        # emulate command latency by queuing policy outputs (in policy steps)
        self.target_queue.append(dof_targets.clone())
        if len(self.target_queue) > self.latency_steps:
            tgt = self.target_queue.popleft()
        else:
            tgt = self.target_queue[0]
        t = self.mj_data.time
        f = np.zeros(6)
        for (t0, dur, force) in self.push_schedule:
            if t0 <= t < t0 + dur:
                f[:3] = force
        self.mj_data.xfrc_applied[self.trunk_id] = f
        super().ctrl_step(tgt)

    def run_episode(self, cmd, duration=10.0):
        vc = self.vel_command
        vc.lin_vel_x, vc.lin_vel_y, vc.ang_vel_yaw = cmd
        self.update_state()
        self.start()
        n = int(duration / self.cfg.policy_dt)
        xs, vels, yaw_rates = [], [], []
        fell = False
        fall_t = None
        try:
            for i in range(n):
                self.update_state()
                dof_targets = self.policy_step()
                if not self.is_running:  # safety fallback triggered
                    fell, fall_t = True, i * self.cfg.policy_dt
                    break
                self.ctrl_step(dof_targets)
                z = self.mj_data.qpos[2]
                if z < 0.25:
                    fell, fall_t = True, i * self.cfg.policy_dt
                    break
                if i * self.cfg.policy_dt > 2.0:  # skip transient
                    # body-frame linear velocity (MuJoCo free joint qvel[:3] is world frame)
                    q = self.mj_data.qpos[3:7]
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, q)
                    R = R.reshape(3, 3)
                    v_b = R.T @ self.mj_data.qvel[:3]
                    vels.append(v_b[:2].copy())
                    yaw_rates.append(self.mj_data.qvel[5])
        except SystemExit:
            fell = True
        v = np.mean(vels, axis=0) if vels else np.zeros(2)
        return dict(
            cmd=list(cmd), fell=fell, fall_t=fall_t,
            vx=float(v[0]), vy=float(v[1]),
            yaw_rate=float(np.mean(yaw_rates)) if yaw_rates else 0.0,
            dist=float(np.linalg.norm(self.mj_data.qpos[:2])),
        )


def make(**kw):
    cfg = get_task("k1_walk")
    cfg.policy.device = "cpu"
    return HeadlessK1(cfg, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "exp1_official.json"))
    args = ap.parse_args()
    dur = 6.0 if args.quick else 12.0
    results = {}
    t0 = time.time()

    # 1) velocity tracking
    track = []
    for cmd in [(0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (1.0, 0, 0), (1.4, 0, 0),
                (-0.3, 0, 0), (0, 0.3, 0), (0, 0, 1.0), (0.5, 0, 0.5)]:
        r = make().run_episode(cmd, dur)
        track.append(r)
        print("track", r, flush=True)
    results["tracking"] = track

    # 2) robustness at vx=0.5
    rob = {}
    base = (0.5, 0.0, 0.0)
    for name, kw in [
        ("nominal", {}),
        ("friction_0.25", dict(friction=0.25)),
        ("friction_1.0", dict(friction=1.0)),
        ("payload_+1.5kg", dict(extra_mass=1.5)),
        ("payload_+3kg", dict(extra_mass=3.0)),
        ("kp_x0.8", dict(kp_scale=0.8)),
        ("kp_x1.2", dict(kp_scale=1.2)),
        ("latency_20ms", dict(latency_steps=1)),
        ("latency_40ms", dict(latency_steps=2)),
        ("latency_60ms", dict(latency_steps=3)),
        ("latency_100ms", dict(latency_steps=5)),
    ]:
        r = make(**kw).run_episode(base, dur)
        rob[name] = r
        print(name, r, flush=True)
    results["robustness"] = rob

    # 3) push recovery: lateral / forward impulses of increasing size, 0.1 s
    push = {}
    for direction, vec in [("forward", np.array([1, 0, 0])), ("lateral", np.array([0, 1, 0]))]:
        max_ok = 0.0
        for F in [20, 40, 60, 80, 100, 130, 160, 200]:
            c = make()
            c.push_schedule = [(4.0, 0.1, vec * F)]
            r = c.run_episode((0.3, 0, 0), 8.0)
            ok = not r["fell"]
            print(f"push {direction} {F}N x0.1s ->", "OK" if ok else "FELL", flush=True)
            if ok:
                max_ok = F
            else:
                break
        push[direction] = dict(max_force_N_0p1s=max_ok, impulse_Ns=max_ok * 0.1)
    results["push"] = push
    results["wall_time_s"] = time.time() - t0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
