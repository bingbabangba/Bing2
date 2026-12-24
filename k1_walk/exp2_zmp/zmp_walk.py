"""Exp2: classical model-based walking for K1 (no learning).

LIPM + ZMP preview control (Kajita 2003) -> CoM trajectory
+ swing-foot trajectories -> whole-leg numerical IK -> stiff joint PD.
Optional feedback: torso-attitude ankle/hip correction and DCM error feedback.

Usage: python zmp_walk.py [--vx 0.2] [--steps 20] [--feedback]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import mujoco
from scipy.linalg import solve_discrete_are

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.k1 import (K1Sim, DEFAULT_POS, KP_STIFF, KD_STIFF, NJ,  # noqa: E402
                       quat_to_mat, projected_gravity)

G = 9.81


# ---------------------------------------------------------------- preview ctrl
class PreviewController:
    def __init__(self, dt, zc, horizon=1.6, Qe=1.0, R=1e-6):
        A = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
        B = np.array([[dt ** 3 / 6], [dt * dt / 2], [dt]])
        C = np.array([[1, 0, -zc / G]])
        # augmented system with integrated error
        Aa = np.block([[np.eye(1), C @ A], [np.zeros((3, 1)), A]])
        Ba = np.vstack([C @ B, B])
        Q = np.zeros((4, 4))
        Q[0, 0] = Qe
        P = solve_discrete_are(Aa, Ba, Q, R * np.eye(1))
        K = np.linalg.solve(R + Ba.T @ P @ Ba, Ba.T @ P @ Aa)
        self.Ke, self.Kx = K[0, 0], K[0, 1:]
        N = int(horizon / dt)
        Ac = Aa - Ba @ K
        X = -Ac.T @ P @ np.array([[1], [0], [0], [0]])
        self.Gd = np.zeros(N)
        for i in range(N):
            self.Gd[i] = (np.linalg.solve(R + Ba.T @ P @ Ba, Ba.T @ X))[0, 0]
            X = Ac.T @ X
        self.A, self.B, self.C, self.N = A, B, C, N

    def run(self, zmp_ref, x0=0.0):
        n = len(zmp_ref)
        ref = np.concatenate([zmp_ref, np.full(self.N, zmp_ref[-1])])
        x = np.array([x0, 0.0, 0.0])
        e = 0.0
        out = np.zeros((n, 3))
        for k in range(n):
            p = (self.C @ x)[0]
            e += p - ref[k]
            u = -self.Ke * e - self.Kx @ x - self.Gd @ ref[k + 1:k + 1 + self.N]
            x = self.A @ x + self.B[:, 0] * u
            out[k] = x
        return out


# ---------------------------------------------------------------- gait plan
def plan_footsteps(n_steps, step_len, step_width, first_left=True):
    """Returns list of (t-index-agnostic) footholds [(side, x, y)]."""
    steps = []
    x = 0.0
    side = "L" if first_left else "R"
    for i in range(n_steps):
        if i == 0:
            x += step_len / 2
        elif i == n_steps - 1:
            pass  # final step: bring feet together
        else:
            x += step_len
        y = step_width / 2 if side == "L" else -step_width / 2
        steps.append((side, x if i < n_steps - 1 else steps[-1][1], y))
        side = "R" if side == "L" else "L"
    return steps


def build_trajectories(dt, n_steps, step_len, step_width, t_ss, t_ds, swing_h, t_init=1.0):
    lf = np.array([0.0, step_width / 2])
    rf = np.array([0.0, -step_width / 2])
    footsteps = plan_footsteps(n_steps, step_len, step_width)
    T = t_init + n_steps * (t_ss + t_ds) + 1.5
    n = int(T / dt)
    zmp = np.zeros((n, 2))
    L = np.zeros((n, 3))
    Rr = np.zeros((n, 3))
    phase = np.zeros(n, dtype=int)  # 0 DS, 1 left swing, 2 right swing
    t = 0
    k_init = int(t_init / dt)
    # initial DS: ZMP moves from center to first stance foot
    first_stance = rf if footsteps[0][0] == "L" else lf
    for k in range(k_init):
        a = min(1.0, k / k_init * 1.5)
        zmp[t] = (1 - a) * (lf + rf) / 2 + a * first_stance
        L[t, :2], Rr[t, :2] = lf, rf
        t += 1
    for (side, fx, fy) in footsteps:
        stance = rf if side == "L" else lf
        swing0 = (lf if side == "L" else rf).copy()
        swing1 = np.array([fx, fy])
        nss, nds = int(t_ss / dt), int(t_ds / dt)
        for k in range(nss):
            s = k / nss
            sm = 0.5 - 0.5 * np.cos(np.pi * s)
            p = swing0 + (swing1 - swing0) * sm
            h = swing_h * np.sin(np.pi * s)
            zmp[t] = stance
            if side == "L":
                L[t] = [p[0], p[1], h]
                Rr[t, :2] = rf
                phase[t] = 1
            else:
                Rr[t] = [p[0], p[1], h]
                L[t, :2] = lf
                phase[t] = 2
            t += 1
        if side == "L":
            lf = swing1
        else:
            rf = swing1
        nxt_stance = lf  # after L swing, next swing is R, so stance = L
        if side == "R":
            nxt_stance = rf
        for k in range(nds):
            a = k / nds
            zmp[t] = (1 - a) * stance + a * nxt_stance
            L[t, :2], Rr[t, :2] = lf, rf
            t += 1
    while t < n:
        zmp[t] = (lf + rf) / 2
        L[t, :2], Rr[t, :2] = lf, rf
        t += 1
    return zmp, L, Rr, phase


# ---------------------------------------------------------------- IK
class LegIK:
    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)
        self.lf = model.body("left_ankle_roll_link").id
        self.rf = model.body("right_ankle_roll_link").id
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))

    def com(self):
        return self.d.subtree_com[1].copy()

    def solve(self, base_pos, lpos, rpos, q_init, iters=30):
        d = self.d
        d.qpos[:3] = base_pos
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[7:] = q_init
        for _ in range(iters):
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            err_all = 0
            for body, tgt, sl in ((self.lf, lpos, slice(10, 16)), (self.rf, rpos, slice(16, 22))):
                ep = tgt - d.xpos[body]
                Rm = d.xmat[body].reshape(3, 3)
                # orientation error to identity (flat foot, yaw 0)
                er = 0.5 * (np.cross(Rm[:, 0], [1, 0, 0]) + np.cross(Rm[:, 1], [0, 1, 0]) + np.cross(Rm[:, 2], [0, 0, 1]))
                mujoco.mj_jacBody(self.m, d, self.jacp, self.jacr, body)
                J = np.vstack([self.jacp[:, 6 + sl.start:6 + sl.stop], self.jacr[:, 6 + sl.start:6 + sl.stop]])
                e = np.concatenate([ep, er])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
                d.qpos[7 + sl.start:7 + sl.stop] += dq
                err_all += np.linalg.norm(e)
            if err_all < 1e-5:
                break
        lo, hi = self.m.jnt_range[1:, 0], self.m.jnt_range[1:, 1]
        d.qpos[7:] = np.clip(d.qpos[7:], lo, hi)
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.qpos[7:].copy(), err_all


def run(vx=0.2, n_steps=16, t_ss=0.35, t_ds=0.1, swing_h=0.04, step_width=0.19,
        com_h=None, feedback=True, kp_att=(0.6, 0.6), dcm_gain=0.0, ctrl_dt=0.01,
        push=None, friction=None, verbose=True, zmp_y_scale=1.0, com_fb=0.0):
    sim = K1Sim(physics_dt=0.002, decimation=int(ctrl_dt / 0.002), kp=KP_STIFF, kd=KD_STIFF,
                friction=friction)
    ik = LegIK(sim.m)
    step_len = vx * (t_ss + t_ds)

    # nominal crouched pose: knees bent, find base height via IK
    sim.reset()
    lfoot0 = sim.d.xpos[sim.lfoot].copy()
    rfoot0 = sim.d.xpos[sim.rfoot].copy()
    ankle_h = lfoot0[2]
    base0 = sim.d.qpos[:3].copy()
    crouch = 0.035 if com_h is None else com_h
    base_nom = base0 + np.array([0, 0, -crouch])
    q_nom, _ = ik.solve(base_nom, np.array([lfoot0[0], step_width / 2, ankle_h]),
                        np.array([rfoot0[0], -step_width / 2, ankle_h]), DEFAULT_POS)
    com_nom = ik.com()
    com_off = com_nom[:2] - base_nom[:2]  # base = com - off
    zc = com_nom[2] - 0.0
    pc = PreviewController(ctrl_dt, zc)
    zmp, Lt, Rt, phase = build_trajectories(ctrl_dt, n_steps, step_len, step_width, t_ss, t_ds, swing_h)
    zmp[:, 0] += lfoot0[0] * 0 + com_nom[0] - 0  # keep x origin consistent
    Lt[:, 0] += 0
    zmp[:, 1] *= zmp_y_scale
    cx = pc.run(zmp[:, 0], com_nom[0])
    cy = pc.run(zmp[:, 1], com_nom[1])

    # start sim in the nominal pose
    sim.reset(qj=q_nom)
    for _ in range(50):
        sim.step(q_nom)
    q = q_nom.copy()
    log = dict(t=[], com=[], com_ref=[], zmp_ref=[], base=[])
    fell = False
    for k in range(len(zmp)):
        com_ref = np.array([cx[k, 0], cy[k, 0]])
        com_cmd = com_ref
        if com_fb:
            # CoM position feedback (admittance-like): push commanded CoM against the error
            com_cmd = com_ref + com_fb * (com_ref - sim.d.subtree_com[1][:2])
        base_xy = com_cmd - com_off
        # CoM correction iteration in the kinematic model
        for _ in range(2):
            bp = np.array([base_xy[0], base_xy[1], base_nom[2]])
            lp = np.array([Lt[k, 0] + lfoot0[0], Lt[k, 1], ankle_h + Lt[k, 2]])
            rp = np.array([Rt[k, 0] + rfoot0[0], Rt[k, 1], ankle_h + Rt[k, 2]])
            q, _ = ik.solve(bp, lp, rp, q, iters=8)
            base_xy = base_xy + (com_cmd - ik.com()[:2])
        tgt = q.copy()
        if feedback:
            g = projected_gravity(sim.base_quat)
            pitch_err, roll_err = np.arcsin(np.clip(-g[0], -1, 1)), np.arcsin(np.clip(g[1], -1, 1))
            # hip strategy: rotate stance hip to re-level torso; ankle strategy for CoP
            for sl, (hp, hr, ap, ar) in ((slice(10, 16), (10, 11, 14, 15)), (slice(16, 22), (16, 17, 20, 21))):
                tgt[hp] -= kp_att[0] * pitch_err
                tgt[hr] -= kp_att[1] * roll_err
            if dcm_gain:
                # DCM (capture point) error -> shift both ankles' pitch/roll (CoP modulation)
                w0 = np.sqrt(G / zc)
                com_meas = sim.d.subtree_com[1][:2]
                comv = sim.d.subtree_linvel[1][:2] if hasattr(sim.d, "subtree_linvel") else np.zeros(2)
                dcm = com_meas + comv / w0
                dcm_ref = com_ref + np.array([cx[k, 1], cy[k, 1]]) / w0
                e = dcm - dcm_ref
                tgt[[14, 20]] += dcm_gain * e[0]
                tgt[[15, 21]] -= dcm_gain * e[1]
        f = None
        if push is not None and push[0] <= k * ctrl_dt < push[0] + push[1]:
            f = np.array(push[2], dtype=float)
        sim.step(tgt, push=f)
        if k % 5 == 0:
            log["t"].append(k * ctrl_dt)
            log["com"].append(sim.d.subtree_com[1].tolist())
            log["com_ref"].append(com_ref.tolist())
            log["zmp_ref"].append(zmp[k].tolist())
            log["base"].append(sim.d.qpos[:3].tolist())
        if sim.fallen() or sim.bad_contact():
            fell = True
            break
    dur = k * ctrl_dt
    dist = sim.d.qpos[0] - base0[0]
    res = dict(vx_cmd=vx, fell=fell, t=dur, dist_x=float(dist),
               lateral_drift=float(sim.d.qpos[1]), mean_vx=float(dist / max(dur - 1.0, 1e-3)),
               planned_dist=float(step_len * (n_steps - 1)))
    if verbose:
        print(res, flush=True)
    return res, log


def plan_joint_trajectory(vx, n_steps, t_ss, t_ds, swing_h, zmp_y_scale, com_h,
                          step_width=0.19, ctrl_dt=0.01):
    """Joint trajectory of run() without feedback (feedback only adds hip offsets online)."""
    sim = K1Sim()
    ik = LegIK(sim.m)
    lf0, rf0, base0 = sim.d.xpos[sim.lfoot].copy(), sim.d.xpos[sim.rfoot].copy(), sim.d.qpos[:3].copy()
    h = lf0[2]
    base = base0 - np.array([0, 0, com_h])
    q, _ = ik.solve(base, np.array([lf0[0], step_width / 2, h]), np.array([rf0[0], -step_width / 2, h]), DEFAULT_POS)
    com = ik.com()
    off = com[:2] - base[:2]
    pc = PreviewController(ctrl_dt, com[2])
    zmp, L, R, _ = build_trajectories(ctrl_dt, n_steps, vx * (t_ss + t_ds), step_width, t_ss, t_ds, swing_h)
    cx, cy = pc.run(zmp[:, 0] + com[0], com[0]), pc.run(zmp[:, 1] * zmp_y_scale, com[1])
    out = [q.copy()]
    for k in range(len(zmp)):
        ref = np.array([cx[k, 0], cy[k, 0]])
        xy = ref - off
        for _ in range(2):
            q, _ = ik.solve(np.array([*xy, base[2]]), np.array([L[k, 0] + lf0[0], L[k, 1], h + L[k, 2]]),
                            np.array([R[k, 0] + rf0[0], R[k, 1], h + R[k, 2]]), q, iters=8)
            xy = xy + (ref - ik.com()[:2])
        out.append(q.copy())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vx", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--no-feedback", action="store_true")
    args = ap.parse_args()
    res, log = run(args.vx, args.steps, feedback=not args.no_feedback)
    out = os.path.join(os.path.dirname(__file__), "..", "results", "exp2_single.json")
    with open(out, "w") as f:
        json.dump(dict(res=res, log=log), f)


if __name__ == "__main__":
    main()
