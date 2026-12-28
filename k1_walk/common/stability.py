"""How *steady* is the walk (not just: does it fall)?

Measures trunk sway for each controller under the disturbances a real K1 can have, and
tries cheap fixes (command ramp, extra damping, target low-pass) that need no training.

sway  = RMS of trunk roll/pitch around its own mean [deg]    peak = largest tilt from that mean [deg]
gyro  = RMS roll/pitch rate [deg/s]                          impact = 99th pct. of 20 ms-averaged foot load / body weight
All are measured after t = 2 s. `start_stop` commands 0 -> v at 2 s and v -> 0 at 7 s.

Usage: python common/stability.py [--seeds 10] [--part causes|fixes|speeds|matched] -> results/stability_<part>.json
"""
from __future__ import annotations

import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
import mujoco

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from common.bench import Official, Finetuned, PPO, CPG, DT  # noqa: E402
from common.k1 import projected_gravity, quat_to_mat  # noqa: E402
from exp4_ppo_cpu.k1_vec_env import build_model  # noqa: E402

CTL, _ctl, _models = dict(official=Official, finetuned=Finetuned, ppo=PPO, cpg=CPG), {}, {}


def model(c, friction, mass, gain, kd_leg, tiles, soft):
    key = (type(c).__name__, friction, mass, gain, kd_leg, tiles, soft)
    if key not in _models:
        kd = c.kd.copy()
        kd[10:] *= kd_leg
        m = build_model(friction=friction, trunk_mass_add=mass, kp=c.kp * gain, kd=kd, tiles=tiles)
        m.opt.timestep, m.opt.iterations, m.opt.ls_iterations = DT, 100, 50
        if soft:                       # carpet / foam: slower contact time constant
            m.geom_solref[:, 0] = soft
        _models[key] = m
    return _models[key]


def episode(a):
    name, cmd, seed, kw = a
    if name not in _ctl:
        _ctl[name] = CTL[name]()
    c = _ctl[name]
    p = dict(friction=1., mass=0., gain=1., kd_leg=1., tiles=0., soft=0., latency=0., noise=0., zero=0., imu=0.,
             slope=0., ramp=0., lpf=0., start_stop=False, T=12.0)
    p.update(kw)
    rng = np.random.default_rng(seed)
    m = model(c, p["friction"], p["mass"], p["gain"], p["kd_leg"], p["tiles"], p["soft"])
    sl = np.deg2rad(p["slope"])        # slope = tilted gravity; + is downhill in x
    m.opt.gravity[:] = 9.81 * np.array([np.sin(sl), 0, -np.cos(sl)])
    q_sl = np.array([np.cos(sl / 2), 0, np.sin(sl / 2), 0])
    weight = m.body_mass.sum() * 9.81
    off = np.zeros(22)
    off[10:] = np.deg2rad(rng.uniform(-1, 1, 12) * p["zero"])          # joint zero (encoder) error
    b = np.deg2rad(p["imu"]) * (rng.integers(0, 2) * 2 - 1)
    q_imu = np.array([np.cos(b / 2), 0, np.sin(b / 2), 0])              # IMU mounted tilted in pitch
    d = mujoco.MjData(m)
    feet = {m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id}
    d.qpos[3], d.qpos[2] = 1, 1
    d.qpos[7:] = c.q0 + rng.uniform(-.03, .03, 22)
    mujoco.mj_forward(m, d)
    d.qpos[2] = 1.0 - min(d.site("left_sole").xpos[2], d.site("right_sole").xpos[2]) + .005 + p["tiles"]
    d.ctrl[:] = c.q0 + off
    for _ in range(int(.5 / DT)):
        mujoco.mj_step(m, d)
    c.reset()
    dec, lag = round(c.dt / DT), round(p["latency"] / DT)
    queue, G, W, F, V, tgt, cur, fell = [], [], [], [], [], None, np.zeros(3), None
    ta = [m.sensor_adr[m.sensor(s).id] for s in ("left_touch", "right_touch")]
    for k in range(int(p["T"] / DT)):
        t = k * DT
        if k % dec == 0:
            want = np.array(cmd, float) if cmd is not None else np.zeros(3)
            if p["start_stop"]:
                want = want * (2 <= t < 7)
            step = p["ramp"] * c.dt
            cur = cur + np.clip(want - cur, -step, step) if p["ramp"] else want
            n = lambda s, z: rng.uniform(-1, 1, z) * s * p["noise"]
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, q_sl, d.qpos[3:7])
            g_true = projected_gravity(q)
            q2 = np.zeros(4)
            mujoco.mju_mulQuat(q2, q, q_imu)
            if p["noise"]:
                mujoco.mju_quatIntegrate(q2, n(.05, 3), 1.0)
            s = dict(q=d.qpos[7:] - off + n(.01, 22), dq=d.qvel[6:] + n(1., 22), quat=q2, w=d.qvel[3:6] + n(.2, 3))
            new = c.act(s, tuple(cur))
            tgt = new if tgt is None or not p["lpf"] else p["lpf"] * tgt + (1 - p["lpf"]) * new
            queue.append((k + lag, tgt + off))
            if t > 2:
                G.append((np.arctan2(-g_true[1], -g_true[2]), np.arcsin(np.clip(g_true[0], -1, 1))))
                W.append(d.qvel[3:5].copy())
                V.append((quat_to_mat(d.qpos[3:7]).T @ d.qvel[:3])[:2])
            bad = any(0 in (m.geom_bodyid[x.geom1], m.geom_bodyid[x.geom2]) and
                      not ({m.geom_bodyid[x.geom1], m.geom_bodyid[x.geom2]} & feet) for x in d.contact[:d.ncon])
            if d.qpos[2] < .3 or g_true[2] > -.6 or bad:
                fell = t
                break
        while queue and queue[0][0] <= k:
            d.ctrl[:] = queue.pop(0)[1]
        mujoco.mj_step(m, d)
        if t > 2:
            F.append(max(d.sensordata[ta[0]], d.sensordata[ta[1]]) / weight)
    if fell is not None:
        return dict(ok=False)
    G = np.rad2deg(np.array(G))
    e = G - G.mean(0)
    return dict(ok=True, sway=float(np.sqrt((e ** 2).sum(1).mean())), roll=float(e[:, 0].std()), pitch=float(e[:, 1].std()),
                peak=float(np.sqrt((e ** 2).sum(1)).max()), gyro=float(np.rad2deg(np.sqrt((np.array(W) ** 2).sum(1).mean()))),
                impact=float(np.percentile(np.array(F)[:len(F) // 10 * 10].reshape(-1, 10).mean(1), 99)), vx=float(np.mean(V, 0)[0]))


CAUSES = dict(nominal={}, latency_40ms=dict(latency=.04), latency_60ms=dict(latency=.06), latency_80ms=dict(latency=.08),
              zero_err_1deg=dict(zero=1.), zero_err_3deg=dict(zero=3.), imu_tilt_2deg=dict(imu=2.),
              weak_joints_0p7=dict(gain=.7), sensor_noise=dict(noise=1.), slippery_0p25=dict(friction=.25),
              soft_floor=dict(soft=.06), uneven_1cm=dict(tiles=.01), uneven_2cm=dict(tiles=.02),
              downhill_4deg=dict(slope=4.), uphill_4deg=dict(slope=-4.),
              realistic=dict(latency=.03, zero=1.5, imu=1., gain=.9, noise=.5, tiles=.005, mass=.5))
REAL = CAUSES["realistic"]


def table(jobs, seeds, pool, seed0=0):
    flat = [(n, cmd, seed0 + s, kw) for _, n, cmd, kw in jobs for s in range(seeds)]
    R = pool.map(episode, flat, chunksize=max(1, seeds // 2))
    out = {}
    for i, (label, n, cmd, kw) in enumerate(jobs):
        r = R[i * seeds:(i + 1) * seeds]
        good = [x for x in r if x["ok"]]
        row = dict(success=len(good) / seeds)
        if good:
            row.update({k: round(float(np.mean([x[k] for x in good])), 2) for k in good[0] if k != "ok"})
        out.setdefault(n, {})[label] = row
        print(f"{n:10s}{label:26s}", row, flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--part", default="causes", choices=["causes", "fixes", "speeds", "matched"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--methods", nargs="+", default=list(CTL))
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--only", nargs="+", default=None, help="labels to run; nothing is saved")
    a = ap.parse_args()
    W = (.5, 0, 0)
    if a.part == "causes":
        jobs = [(l, n, W, kw) for n in a.methods for l, kw in CAUSES.items()]
    elif a.part == "speeds":
        jobs = [(f"{lab}{c}", n, c, kw) for n in a.methods if n != "cpg" for lab, kw in (("", {}), ("real ", REAL))
                for c in ((0, 0, 0), (.2, 0, 0), (.3, 0, 0), (.5, 0, 0), (.8, 0, 0), (0, .2, 0), (0, 0, .8))]
    elif a.part == "matched":      # sway at the SAME actual speed: sweep the command, then interpolate
        jobs = [(f"{int(L * 1000)}ms {c}", n, (c, 0, 0), {**REAL, "latency": L}) for n in a.methods if n != "cpg"
                for L in (0., .02, .04, .06, .08, .1) for c in (.3, .4, .5, .6, .7)]
    else:
        fx = dict(none={}, kd_x1p5=dict(kd_leg=1.5), kd_x2=dict(kd_leg=2.), gain_x1p2=dict(gain=1.2 * REAL["gain"]),
                  lpf_0p3=dict(lpf=.3), lpf_0p5=dict(lpf=.5))
        jobs = [(l, n, W, {**REAL, **kw}) for n in a.methods if n != "cpg" for l, kw in fx.items()]
        jobs += [(f"start_stop ramp={r}", n, W, {**REAL, "start_stop": True, "ramp": r, "T": 9.})
                 for n in a.methods if n != "cpg" for r in (0., 1., .5, .25)]
    if a.only:
        jobs = [j for j in jobs if j[0] in a.only]
    with Pool(a.procs) as pool:
        R = table(jobs, a.seeds, pool, a.seed0)
    if a.part == "matched":
        V = .4
        for n, r in R.items():
            for L in (0, 20, 40, 60, 80, 100):
                x = [r[f"{L}ms {c}"] for c in (.3, .4, .5, .6, .7)]
                ok = sorted((e["vx"], e["sway"], e["peak"], e["gyro"]) for e in x if e["success"] == 1)
                v = [e[0] for e in ok]
                at = lambda j: round(float(np.interp(V, v, [e[j] for e in ok])), 2) if v and v[0] <= V <= v[-1] else None
                r[f"at_{V}mps {L}ms"] = q = dict(min_success=min(e["success"] for e in x), sway=at(1), peak=at(2), gyro=at(3))
                print(f"{n:10s} actual {V} m/s, {L} ms:", q)
    if not a.only:
        path = os.path.join(ROOT, f"results/stability_{a.part}.json")
        old = json.load(open(path)) if os.path.exists(path) else {}
        json.dump({**old, **R}, open(path, "w"), indent=1)
