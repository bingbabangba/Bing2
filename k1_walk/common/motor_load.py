"""Are the walking methods inside K1's motor torque-speed envelope?

Envelope from booster_train/assets/robots/actuator.py (E6408, E4315, E4310, E6416): full torque up
to knee_point_velocity, then linear down to zero at velocity_limit. Ankles are a parallel
mechanism; the serial-joint values used here are the vendor's own approximation (ratio 1)."""
import json, os, sys
import numpy as np, mujoco
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import bench as B
LIM = dict(hip_pitch=(68., 1.88, 14.66), hip_roll=(43., 8.38, 12.15), hip_yaw=(38.3, 7.85, 17.59),
           knee_pitch=(112., 2.09, 12.57), ankle_pitch=(38.3, 7.85, 17.59), ankle_roll=(38.3, 7.85, 17.59))
NAMES = list(LIM)


def run(ctl, cmd, T=10):
    m = B.build_model(kp=ctl.kp, kd=ctl.kd); m.opt.timestep = B.DT
    d = mujoco.MjData(m)
    d.qpos[3], d.qpos[7:], d.qpos[2], d.ctrl[:] = 1, ctl.q0, 1, ctl.q0
    mujoco.mj_forward(m, d); d.qpos[2] = 1 - d.site("left_sole").xpos[2] + .005
    for _ in range(250): mujoco.mj_step(m, d)
    ctl.reset(); tau, w = [], []
    for k in range(int(T / B.DT)):
        if k % round(ctl.dt / B.DT) == 0:
            d.ctrl[:] = ctl.act(dict(q=d.qpos[7:].copy(), dq=d.qvel[6:].copy(), quat=d.qpos[3:7].copy(), w=d.qvel[3:6].copy()), cmd)
        mujoco.mj_step(m, d)
        if k > 1000: tau.append(d.actuator_force[10:].copy()); w.append(d.qvel[16:].copy())
    return np.abs(tau).reshape(-1, 6), np.abs(w).reshape(-1, 6)   # left+right pooled


if __name__ == "__main__":
    out = {}
    cases = [("official 0.5", B.Official, (.5, 0, 0)), ("official 1.0", B.Official, (1., 0, 0)), ("official 1.4", B.Official, (1.4, 0, 0)),
             ("finetuned 0.5", B.Finetuned, (.5, 0, 0)), ("finetuned 1.0", B.Finetuned, (1., 0, 0)), ("finetuned 1.4", B.Finetuned, (1.4, 0, 0)),
             ("ppo 0.5", B.PPO, (.5, 0, 0)), ("cpg 0.3", B.CPG, None), ("zmp 0.2", B.ZMP, None)]
    for name, C, cmd in cases:
        t, w = run(C(), cmd); row = {}
        for j, n in enumerate(NAMES):
            e, kv, vm = LIM[n]
            avail = e * np.clip((vm - w[:, j]) / (vm - kv), 0, 1)
            row[n] = dict(peak_Nm=round(float(t[:, j].max()), 1), rms_Nm=round(float(np.sqrt((t[:, j] ** 2).mean())), 1),
                          peak_rad_s=round(float(w[:, j].max()), 1), over_envelope_pct=round(100 * float((t[:, j] > avail).mean()), 2))
        out[name] = row
        print(name, {k: tuple(v.values()) for k, v in row.items()}, flush=True)
    json.dump(out, open(os.path.join(B.ROOT, "results/motor_load.json"), "w"), indent=1)
