"""Diagnose substep chatter: hold the default pose for 3 s and look at velocities.
A robot that is standing still should have ~0 joint/trunk velocity."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, mujoco
from common.k1 import K1Sim, DEFAULT_POS, KP, KD, KP_STIFF, KD_STIFF
from exp4_ppo_cpu.k1_vec_env import build_model
I = mujoco.mjtIntegrator

def report(name, w, dq, m):
    s = np.abs(dq).max(0); j = np.argsort(-s)[:3]
    print(f"{name:42s} trunk wz mean {w.mean():+.3f} std {w.std():.3f} | worst joints",
          [(m.joint(int(k) + 1).name, round(float(s[k]), 2)) for k in j])

for dt in (0.005, 0.002):
    for integ in (I.mjINT_EULER, I.mjINT_IMPLICITFAST):
        m = build_model(); m.opt.timestep = dt; m.opt.integrator = integ
        d = mujoco.MjData(m); d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[2] = .5521; d.qpos[7:] = DEFAULT_POS
        d.ctrl[:] = DEFAULT_POS; W = []; Q = []
        for i in range(int(3 / dt)):
            mujoco.mj_step(m, d)
            if i * dt > 1.5: W.append(d.qvel[5]); Q.append(d.qvel[6:].copy())
        report(f"actuator-PD dt={dt} {integ.name}", np.array(W), np.array(Q), m)
for nm, kp, kd in (("policy gains", KP, KD), ("stiff gains", KP_STIFF, KD_STIFF)):
    s = K1Sim(decimation=1, kp=kp, kd=kd); W = []; Q = []
    for i in range(1500):
        s.step(DEFAULT_POS)
        if i > 750: W.append(s.d.qvel[5]); Q.append(s.dqj)
    report(f"python explicit PD dt=0.002 {nm}", np.array(W), np.array(Q), s.m)
