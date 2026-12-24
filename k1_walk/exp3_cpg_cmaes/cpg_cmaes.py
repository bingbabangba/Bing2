"""Exp3: open-loop CPG (sinusoidal joint-space gait) + simple attitude feedback,
parameters optimized with CMA-ES in MuJoCo (CPU).

Gait: phase phi = 2*pi*f*t. For leg s in {L:+1, R:-1 (half period shift)}:
  hip_pitch  = h0 + A_hp * sin(phi_s)
  knee       = k0 + A_k  * max(0, sin(phi_s + dk))     (lift during swing)
  ankle_pitch= a0 + A_ap * sin(phi_s + da)
  hip_roll   = A_hr * sin(phi)        (lateral weight shift, same sign both legs)
  ankle_roll = -A_ar * sin(phi)
Feedback: hip pitch/roll += k_p*pitch_err, k_r*roll_err (torso stabilization).

Usage: python cpg_cmaes.py --gens 60 --vx 0.3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.k1 import K1Sim, DEFAULT_POS, KP_STIFF, KD_STIFF, projected_gravity, yaw_of  # noqa: E402

PARAM_NAMES = ["freq", "h0", "A_hp", "k0", "A_k", "dk", "a0", "A_ap", "da", "A_hr", "A_ar", "k_p", "k_r", "lean"]
LO = np.array([0.8, -0.6, 0.0, 0.0, 0.0, -1.5, -0.6, -0.4, -2.0, 0.0, 0.0, -1.0, -1.0, -0.2])
HI = np.array([2.5, 0.2, 0.5, 0.9, 0.9, 1.5, 0.2, 0.4, 2.0, 0.15, 0.15, 1.0, 1.0, 0.2])
X0 = np.array([1.6, -0.25, 0.15, 0.45, 0.35, 0.0, -0.2, 0.05, 0.0, 0.04, 0.03, 0.3, 0.3, 0.0])


def gait_targets(p, t, g):
    (freq, h0, A_hp, k0, A_k, dk, a0, A_ap, da, A_hr, A_ar, k_p, k_r, lean) = p
    phi = 2 * np.pi * freq * t
    q = DEFAULT_POS.copy()
    ramp = min(1.0, t / 1.0)
    pitch_err = np.arcsin(np.clip(-g[0], -1, 1))
    roll_err = np.arcsin(np.clip(g[1], -1, 1))
    for (hp, hr, kn, ap, ar), ph in (((10, 11, 13, 14, 15), phi), ((16, 17, 19, 20, 21), phi + np.pi)):
        q[hp] = h0 + lean + ramp * A_hp * np.sin(ph) - k_p * pitch_err
        q[kn] = k0 + ramp * A_k * max(0.0, np.sin(ph + dk))
        q[ap] = a0 + ramp * A_ap * np.sin(ph + da)
        q[hr] = ramp * A_hr * np.sin(phi) - k_r * roll_err
        q[ar] = -ramp * A_ar * np.sin(phi)
    return q


def rollout(p, vx_target=0.3, T=10.0, seed=0, push=None, friction=None, return_info=False):
    p = np.clip(p, LO, HI)
    sim = K1Sim(physics_dt=0.002, decimation=5, kp=KP_STIFF, kd=KD_STIFF, friction=friction, seed=seed)
    q0 = gait_targets(p, 0.0, np.array([0, 0, -1.0]))
    sim.reset(qj=q0)
    for _ in range(40):
        sim.step(q0)
    sim.t = 0.0
    x0 = sim.d.qpos[:2].copy()
    n = int(T / sim.dt)
    cost_orient = 0.0
    fell_t = T
    for k in range(n):
        g = projected_gravity(sim.base_quat)
        tgt = gait_targets(p, sim.t, g)
        f = None
        if push is not None and push[0] <= sim.t < push[0] + push[1]:
            f = np.array(push[2], float)
        sim.step(tgt, push=f)
        cost_orient += np.sum(g[:2] ** 2) * sim.dt
        if sim.fallen() or sim.bad_contact():
            fell_t = sim.t
            break
    disp = sim.d.qpos[:2] - x0
    yaw = yaw_of(sim.base_quat)
    vx = disp[0] / max(fell_t, 1e-3)
    # fitness to MINIMIZE
    alive = fell_t / T
    # progress term: reward distance up to the target speed (prevents the 'stand still' optimum)
    prog = min(disp[0], vx_target * T) / (vx_target * T)
    f = (-10 * alive
         - 10 * prog
         + 5 * abs(vx - vx_target) * alive
         + 3 * abs(disp[1]) / T
         + 2 * abs(yaw)
         + 2 * cost_orient / T)
    if return_info:
        return dict(fitness=float(f), survived_s=float(fell_t), vx=float(vx), lateral=float(disp[1]),
                    yaw=float(yaw), dist=float(disp[0]))
    return f


def _eval(args):
    p, vx, seed = args
    # robust fitness: nominal + low-friction + small push
    f = rollout(p, vx, seed=seed)
    f += rollout(p, vx, seed=seed, friction=0.5)
    f += rollout(p, vx, seed=seed, push=(5.0, 0.1, [0, 30, 0]))
    return f / 3


def main():
    import cma
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--vx", type=float, default=0.3)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--popsize", type=int, default=16)
    args = ap.parse_args()
    x0n = (X0 - LO) / (HI - LO)
    es = cma.CMAEvolutionStrategy(x0n, 0.15, {"bounds": [0, 1], "popsize": args.popsize, "seed": 1, "verbose": -9})
    t0 = time.time()
    hist = []
    pool = Pool(args.procs) if args.procs > 1 else None
    for g in range(args.gens):
        X = es.ask()
        P = [LO + np.array(x) * (HI - LO) for x in X]
        jobs = [(p, args.vx, 0) for p in P]
        F = pool.map(_eval, jobs) if pool else list(map(_eval, jobs))
        es.tell(X, F)
        best = LO + np.array(es.result.xbest) * (HI - LO)
        info = rollout(best, args.vx, return_info=True)
        hist.append(dict(gen=g, fbest=float(es.result.fbest), fmean=float(np.mean(F)), **info))
        print(json.dumps(hist[-1]), flush=True)
    best = LO + np.array(es.result.xbest) * (HI - LO)
    out = os.path.join(os.path.dirname(__file__), "..", "results", f"exp3_cpg_vx{args.vx}.json")
    tests = dict(
        nominal=rollout(best, args.vx, T=20, return_info=True),
        friction_0p4=rollout(best, args.vx, T=20, friction=0.4, return_info=True),
        push_lat_40N=rollout(best, args.vx, T=20, push=(5.0, 0.1, [0, 40, 0]), return_info=True),
        push_fwd_60N=rollout(best, args.vx, T=20, push=(5.0, 0.1, [60, 0, 0]), return_info=True),
    )
    json.dump(dict(params=dict(zip(PARAM_NAMES, best.tolist())), history=hist, tests=tests,
                   wall=time.time() - t0), open(out, "w"), indent=1)
    print("TESTS", json.dumps(tests, indent=1))


if __name__ == "__main__":
    main()
