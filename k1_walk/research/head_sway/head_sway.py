"""How much does the K1 head camera shake while walking, and how much can the two neck joints cancel?

The walking policies neither observe nor command head_yaw / head_pitch, so a head controller can be
added without retraining. K1 has no neck roll joint: camera roll can only be fixed by the gait.

sway = RMS angle of the camera [deg] (roll, pitch around their mean; yaw around a 2 s moving average)
rate = RMS angular velocity of the camera [deg/s], measured after t = 2 s

Usage: python research/head_sway/head_sway.py [--part main|ablation|mismatch|speeds] [--seeds 10]
"""
from __future__ import annotations

import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, ROOT)
from common.bench import Official, Finetuned, DT  # noqa: E402
from common.k1 import projected_gravity, quat_to_mat  # noqa: E402
from exp4_ppo_cpu.k1_vec_env import build_model  # noqa: E402

CTL = dict(official=Official, finetuned=Finetuned)
CAM = "head_booster_stereo_rgb_link"
LIM = np.array([[-1.012, 1.012], [-.314, .794]])     # head joint range
SOFT, STIFF = (4., 1.), (40., 1.5)                   # walking-task and firmware "prepare" head gains (kp, kd)
IMU_ATT, IMU_GYRO = np.deg2rad(.2), .02              # assumed white noise seen by the head loop [rad, rad/s]; not measured on a K1
_ctl, _models = {}, {}


class HeadComp:
    """Keep the camera axis on a slowly moving heading and a fixed pitch, using only the trunk IMU.

    lead: how far ahead [s] the trunk attitude is predicted (loop delay).
    predict="gyro": constant angular velocity over the lead time (classic inertial stabilisation).
    predict="gait": walking repeats itself, so look up what the trunk did next the last times it moved like this.
    """
    # trust=True: scale each axis by how well its past predictions matched what then happened, so an unpredictable
    # gait is left alone instead of being shaken further.
    WIN, LAGS, KEEP, MEM = .4, (.3, 1.2), 4., 1.5          # matched window, searched stride periods, history, trust memory [s]

    def __init__(self, dt=.02, gains=STIFF, lead=.01, pitch=0., tau=1., axes=(1, 1), predict="gyro", att_tau=.5, trust=False):
        self.dt, self.r, self.lead, self.pitch, self.tau, self.axes = dt, gains[1] / gains[0], lead, pitch, tau, np.array(axes)
        self.predict, self.att_tau, self.ref, self.q, self.n, self.lags = predict, att_tau, None, None, 0, []
        self.trust, self.sent, self.cxy, self.cxx, self.mean = trust, [], np.zeros(2), np.full(2, 1e-9), None
        self.H = np.zeros((round(self.KEEP / dt), 6))      # roll, pitch, yaw, and their rates; newest last

    def _joints(self, a, ref):
        cr, sr, cp, sp, cy, sy = *(f(a[0]) for f in (np.cos, np.sin)), *(f(a[1]) for f in (np.cos, np.sin)), *(f(a[2]) for f in (np.cos, np.sin))
        R = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])
        c = np.cos(self.pitch)
        f = R.T @ np.array([np.cos(ref) * c, np.sin(ref) * c, -np.sin(self.pitch)])   # wanted axis in the trunk frame
        return np.array([np.arctan2(f[1], f[0]), -np.arctan2(f[2], np.hypot(f[0], f[1]))])

    def _match(self):
        """Up to two stride-length lags at which the recent angular velocity looked most like now."""
        w, lo, hi, ds = round(self.WIN / self.dt), *(round(x / self.dt) for x in self.LAGS), max(1, round(.004 / self.dt))
        V = self.H[-(w + hi):, 3:][::-1][::ds]             # newest first
        n, m = w // ds, len(V) - w // ds
        e = np.array([((V[k:k + n] - V[:n]) ** 2).sum() for k in range(lo // ds, m)]) / ((V[:n] ** 2).sum() + 1e-9)
        out = []
        for _ in range(2):
            k = int(e.argmin())
            if e[k] < .8:                                  # 0 = identical, 2 = unrelated
                out.append(((k + lo // ds) * ds, max(1e-3, 1 - e[k])))
            e[max(0, k - round(.1 / self.dt / ds)):k + round(.1 / self.dt / ds)] = 9
        return out

    def step(self, quat, w, wz_cmd=0.):
        w = np.array(w, float)
        if self.q is None:
            self.q = np.array(quat, float)
        mujoco.mju_quatIntegrate(self.q, w, self.dt)       # gyro for fast motion, attitude only to stop drift
        dq, dv = np.zeros(4), np.zeros(3)
        mujoco.mju_mulQuat(dq, self.q * [1, -1, -1, -1], np.array(quat, float))
        mujoco.mju_quat2Vel(dv, dq, 1.)
        mujoco.mju_quatIntegrate(self.q, dv, min(1., self.dt / self.att_tau))
        a = rpy(quat_to_mat(self.q))
        if self.n:
            a[2] = self.H[-1, 2] + (a[2] - self.H[-1, 2] + np.pi) % (2 * np.pi) - np.pi
        else:
            self.ref = a[2]
        self.ref += self.dt * (wz_cmd + (a[2] - self.ref) / self.tau)
        sr, cr, tp, cp = np.sin(a[0]), np.cos(a[0]), np.tan(a[1]), np.cos(a[1])
        da = np.array([w[0] + sr * tp * w[1] + cr * tp * w[2], cr * w[1] - sr * w[2], (sr * w[1] + cr * w[2]) / cp])
        self.H[:-1] = self.H[1:]
        self.H[-1] = np.r_[a, da]
        self.n += 1
        if self.predict == "gait" and self.n * self.dt > self.WIN + self.LAGS[1] and self.n % max(1, round(.02 / self.dt)) == 0:
            self.lags = self._match()

        def ahead(t):
            g = da * t
            if self.predict == "gait" and self.lags:
                k, W = round(t / self.dt), sum(c for _, c in self.lags)
                c = min(1., 1.5 * max(c for _, c in self.lags))
                p = sum(c_ * (self.H[-1 - L + k, :3] - self.H[-1 - L, :3]) for L, c_ in self.lags) / W
                g = c * p + (1 - c) * g
            return self._joints(a + g, self.ref + wz_cmd * t)
        h = max(self.dt, .01)
        b0, b, b1 = ahead(max(0., self.lead - h / 2)), ahead(self.lead), ahead(self.lead + h / 2)
        v = (b1 - b0) / (h if self.lead >= h / 2 else self.lead + h / 2)
        if self.trust:
            f = self.dt / self.MEM
            self.mean = b if self.mean is None else self.mean + f * (b - self.mean)
            self.sent.append(v)
            if len(self.sent) > round(self.lead / self.dt):
                then, now = self.sent.pop(0), (ahead(self.dt) - ahead(0.)) / self.dt     # wanted joint speed: predicted, and real
                self.cxy += f * (then * now - self.cxy)
                self.cxx += f * (then * then - self.cxx)
            g = np.clip(self.cxy / self.cxx, 0, 1)
            b, v = self.mean + g * (b - self.mean), g * v
        q = b + self.r * v                                 # the motor damps towards zero speed: add kd/kp * wanted speed
        return np.clip(np.where(self.axes, q, [0, self.pitch]), LIM[:, 0], LIM[:, 1])


def get_model(c, friction, mass, gain, tiles, head):
    key = (friction, mass, gain, tiles, head)
    if key not in _models:
        m = build_model(friction=friction, trunk_mass_add=mass, kp=c.kp * gain, kd=c.kd, tiles=tiles)
        m.opt.timestep, m.opt.iterations, m.opt.ls_iterations = DT, 100, 50
        m.actuator_gainprm[:2, 0], m.actuator_biasprm[:2, 1], m.actuator_biasprm[:2, 2] = head[0], -head[0], -head[1]
        _models[key] = m
    return _models[key]


def rpy(R):
    """Camera attitude; R columns = forward, left, up."""
    return np.array([np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(-R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def episode(a):
    """head: None (joints held at zero) or dict of HeadComp options. keep=True also returns the camera path."""
    name, cmd, seed, kw = a
    c = _ctl.setdefault(name, None) or CTL[name]()
    _ctl[name] = c
    p = dict(friction=1., mass=0., gain=1., tiles=0., latency=0., noise=0., zero=0., imu=0., T=12., head=None, hz=500, imu_noise=1., gains=SOFT, keep=False)
    p.update(kw)
    rng = np.random.default_rng(seed)
    m = get_model(c, p["friction"], p["mass"], p["gain"], p["tiles"], tuple(p["gains"]))
    off = np.zeros(22)
    off[10:] = np.deg2rad(rng.uniform(-1, 1, 12) * p["zero"])
    b = np.deg2rad(p["imu"]) * (rng.integers(0, 2) * 2 - 1)
    q_imu = np.array([np.cos(b / 2), 0, np.sin(b / 2), 0])
    d = mujoco.MjData(m)
    feet = {m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id}
    d.qpos[3], d.qpos[2] = 1, 1
    d.qpos[7:] = c.q0 + rng.uniform(-.03, .03, 22)
    mujoco.mj_forward(m, d)
    d.qpos[2] = 1. - min(d.site("left_sole").xpos[2], d.site("right_sole").xpos[2]) + .005 + p["tiles"]
    d.ctrl[:] = c.q0 + off
    for _ in range(int(.5 / DT)):
        mujoco.mj_step(m, d)
    c.reset()
    h = HeadComp(dt=1 / p["hz"], gains=p["gains"], **p["head"]) if p["head"] is not None else None
    dec, lag = round(c.dt / DT), round(p["latency"] / DT)
    cam, trunk, vel6 = m.body(CAM).id, m.body("trunk").id, np.zeros(6)
    C = np.array([[0, 0, 1.], [-1, 0, 0], [0, -1, 0]])       # optical frame (x right, y down, z forward) -> forward, left, up
    hdec, hq = round(1 / p["hz"] / DT), []
    queue, A, W, P, V, TR, sat = [], [], [], [], [], [], 0.
    for k in range(int(p["T"] / DT)):
        t = k * DT
        if k % dec == 0:
            n = lambda s, z: rng.uniform(-1, 1, z) * s * p["noise"]
            q2 = np.zeros(4)
            mujoco.mju_mulQuat(q2, d.qpos[3:7], q_imu)
            if p["noise"]:
                mujoco.mju_quatIntegrate(q2, n(.05, 3), 1.)
            s = dict(q=d.qpos[7:] - off + n(.01, 22), dq=d.qvel[6:] + n(1., 22), quat=q2, w=d.qvel[3:6] + n(.2, 3))
            u = c.act(s, cmd) + off
            queue.append((k + lag, u))
            bad = any(0 in (m.geom_bodyid[x.geom1], m.geom_bodyid[x.geom2]) and
                      not ({m.geom_bodyid[x.geom1], m.geom_bodyid[x.geom2]} & feet) for x in d.contact[:d.ncon])
            if d.qpos[2] < .3 or projected_gravity(d.qpos[3:7])[2] > -.6 or bad:
                return dict(ok=False)
        if h and k % hdec == 0:          # the head loop has its own rate and its own sensor sample
            q2 = np.zeros(4)
            mujoco.mju_mulQuat(q2, d.qpos[3:7], q_imu)
            mujoco.mju_quatIntegrate(q2, rng.normal(0, IMU_ATT, 3) * p["imu_noise"], 1.)
            hq.append((k + lag, h.step(q2, d.qvel[3:6] + rng.normal(0, IMU_GYRO, 3) * p["imu_noise"], cmd[2])))
        while queue and queue[0][0] <= k:
            d.ctrl[:] = np.r_[d.ctrl[:2], queue.pop(0)[1][2:]]
        while hq and hq[0][0] <= k:
            d.ctrl[:2] = hq.pop(0)[1]
        mujoco.mj_step(m, d)
        if t >= 2:
            R = d.xmat[cam].reshape(3, 3) @ C.T
            A.append(rpy(R))
            TR.append(rpy(d.xmat[trunk].reshape(3, 3)))
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, cam, vel6, 1)
            W.append(C @ vel6[:3])
            P.append(d.xpos[cam].copy())
            V.append((quat_to_mat(d.qpos[3:7]).T @ d.qvel[:3])[0])
            sat = max(sat, float(np.abs(d.actuator_force[:2]).max()))
    out = dict(ok=True, vx=float(np.mean(V)), head_torque=sat)
    for lab, X in (("", A), ("trunk_", TR)):
        X = np.unwrap(np.array(X), axis=0)
        e = np.rad2deg(X - X.mean(0))
        w = round(2 / DT)
        y = np.rad2deg(X[:, 2])
        e = e[w // 2: len(e) - w // 2]
        e[:, 2] = y[w // 2: len(y) - w // 2] - np.convolve(y, np.ones(w + 1) / (w + 1), "valid")[:len(e)]
        out.update({lab + n: float(np.sqrt((e[:, i] ** 2).mean())) for i, n in enumerate(("roll", "pitch", "yaw"))})
    r = np.rad2deg(np.sqrt((np.array(W) ** 2).mean(0)))
    out.update(rate_roll=float(r[0]), rate_pitch=float(r[1]), rate_yaw=float(r[2]))
    if p["keep"]:
        out["path"] = np.hstack([np.array(P), np.array(A)]).astype(np.float32)
    return out


REAL = dict(latency=.03, zero=1.5, imu=1., gain=.9, noise=.5, tiles=.005, mass=.5)   # same as common/stability.py


def table(jobs, seeds, pool, seed0=0):
    flat = [(n, cmd, seed0 + s, kw) for _, n, cmd, kw in jobs for s in range(seeds)]
    R = pool.map(episode, flat, chunksize=2)
    out = {}
    for i, (label, n, cmd, kw) in enumerate(jobs):
        r = [x for x in R[i * seeds:(i + 1) * seeds] if x["ok"]]
        row = dict(success=len(r) / seeds)
        for k in (r[0] if r else {}):
            if k not in ("ok", "path"):
                v = np.array([x[k] for x in r])
                row[k] = [round(float(v.mean()), 3), round(float(1.96 * v.std(ddof=1) / np.sqrt(len(v))), 3)] if len(v) > 1 else [float(v[0]), None]
        out[f"{n}|{label}"] = row
        print(f"{n:9s} {label:34s} ok {row['success']:.1f} " + " ".join(
            f"{k} {row[k][0]:.2f}" for k in ("vx", "trunk_roll", "roll", "pitch", "yaw", "rate_roll", "rate_pitch", "rate_yaw", "head_torque") if k in row), flush=True)
    return out


HARD = (40., 3.)
HEAD = {   # head controllers compared; lat = loop delay the controller assumes
    "fixed": lambda lat: {},
    "gyro": lambda lat: dict(gains=HARD, head=dict(lead=lat)),
    "gait": lambda lat: dict(gains=HARD, head=dict(lead=lat, predict="gait", trust=True))}
W5 = (.5, 0, 0)
M = ("official", "finetuned")


def parts(part):
    if part == "main":
        L = {**{f"{int(1000 * t)}ms": dict(latency=t) for t in (0., .02, .04, .06)}, "realistic": REAL}
        return [(f"{l}|{h}", n, W5, {**kw, **f(kw["latency"])}) for l, kw in L.items() for n in M for h, f in HEAD.items()]
    if part == "ablation":
        kw, g = dict(REAL), lambda **k: dict(gains=k.pop("gains", HARD), hz=k.pop("hz", 500), head=dict(lead=.03, **{**dict(predict="gait", trust=True), **k}))
        return [(l, "finetuned", W5, {**kw, **k}) for l, k in {
            "fixed, soft (walking task gains)": {}, "fixed, stiff": dict(gains=HARD), "full": g(), "no trust": g(trust=False), "gyro + trust": g(predict="gyro"),
            "50 Hz commands": g(hz=50), "soft gains 4/1": g(gains=SOFT), "gains 10/1": g(gains=(10., 1.)),
            "pitch only": g(axes=(0, 1)), "yaw only": g(axes=(1, 0)), "IMU noise x5": dict(**g(), imu_noise=5.)}.items()]
    if part == "mismatch":          # the controller assumes a wrong delay
        return [(f"true 30ms, assumed {int(1000 * x)}ms", "finetuned", W5, {**REAL, **HEAD["gait"](x)}) for x in (0., .01, .02, .03, .04, .05, .06, .08)]
    return [(f"{c}|{h}", n, c, {**REAL, **HEAD[h](.03)}) for c in ((0, 0, 0), (.3, 0, 0), (.8, 0, 0), (0, 0, .5), (.4, 0, .4)) for n in M for h in ("fixed", "gait")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="main", choices=["main", "ablation", "mismatch", "speeds"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        R = table(parts(a.part), a.seeds, pool, a.seed0)
    json.dump(R, open(os.path.join(HERE, f"{a.part}{f'_seed{a.seed0}' if a.seed0 else ''}.json"), "w"), indent=1)
