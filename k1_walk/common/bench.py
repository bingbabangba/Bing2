"""One benchmark for every walking method, on one identical MuJoCo plant.

Plant: K1_22dof.xml, 2 ms steps, implicitfast integrator, joint PD with the method's own
gains, the same torque limits for everybody. Each condition is run with several seeds
(random initial joint offsets, random push time -> random gait phase).

Usage: python common/bench.py --method official|ppo|cpg|zmp [--seeds 10] [--procs 4]
       [--policy other/policy.pt --out results/bench_other.json]   (PPO only)
"""
from __future__ import annotations

import argparse, json, os, sys
import numpy as np
import mujoco

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from common.k1 import (DEFAULT_POS, KP, KD, KP_STIFF, KD_STIFF, EFFORT, EXT,  # noqa: E402
                       projected_gravity, quat_to_mat, yaw_of)
from exp4_ppo_cpu.k1_vec_env import build_model  # noqa: E402

DT = 0.002


class Official:
    """Booster's k1_walk.pt through booster_deploy's own observation/action code."""
    dt, kp, kd, cmds = 0.02, KP, KD, True

    def __init__(self):
        sys.path.insert(0, os.path.join(EXT, "booster_deploy"))
        import torch
        torch.set_num_threads(1)
        import tasks.locomotion.robots.k1  # noqa: F401
        from booster_deploy.utils.registry import get_task
        from booster_deploy.controllers.base_controller import BaseController
        self.torch = torch
        cfg = get_task("k1_walk")
        cfg.policy.enable_safety_fallback = False

        class C(BaseController):
            def ctrl_step(self, t): pass
            def update_state(self): pass
            def run(self): pass
        self.c = C(cfg)
        assert np.allclose(cfg.robot.joint_stiffness, KP) and np.allclose(cfg.robot.effort_limit, EFFORT)
        self.q0 = np.array(cfg.robot.default_joint_pos, float)

    def reset(self):
        self.c.start()

    def act(self, s, cmd):
        f = lambda a: self.torch.tensor(np.asarray(a), dtype=self.torch.float32)
        d = self.c.robot.data
        d.joint_pos, d.joint_vel, d.root_quat_w, d.root_ang_vel_b = map(f, (s["q"], s["dq"], s["quat"], s["w"]))
        v = self.c.vel_command
        v.lin_vel_x, v.lin_vel_y, v.ang_vel_yaw = cmd
        return self.c.policy_step().numpy().astype(float)


class PPO:
    """Our CPU-trained policy (Exp4)."""
    dt, kp, kd, cmds, q0 = 0.02, KP, KD, True, DEFAULT_POS

    def __init__(self, path=os.path.join(ROOT, "exp4_ppo_cpu/runs/main/policy.pt")):
        import torch
        torch.set_num_threads(1)
        self.torch, self.pol = torch, torch.jit.load(path)
        self.n_hist = (self.pol.state_dict()["actor.0.weight"].shape[1] - 47) // 12

    def reset(self):
        self.a, self.ph = np.zeros(12), 0.0
        self.old = np.zeros((self.n_hist, 12))   # older actions, newest first

    def act(self, s, cmd):
        p = 2 * np.pi * self.ph
        o = np.concatenate([s["w"] * .25, projected_gravity(s["quat"]), np.array(cmd) * [2, 2, .25],
                            s["q"][10:] - DEFAULT_POS[10:], s["dq"][10:] * .05, self.a,
                            [np.sin(p), np.cos(p)], self.old.ravel()]).astype(np.float32)
        if self.n_hist:
            self.old = np.concatenate([self.a[None], self.old[:-1]])
        with self.torch.no_grad():
            self.a = np.clip(self.pol(self.torch.from_numpy(o)[None])[0].numpy().astype(float), -10, 10)
        self.ph = (self.ph + self.dt / 0.6) % 1.0
        t = DEFAULT_POS.copy()
        t[10:] += .25 * self.a
        return t


class CPG:
    dt, kp, kd, cmds = 0.01, KP_STIFF, KD_STIFF, False
    speed = 0.3

    def __init__(self):
        from exp3_cpg_cmaes.cpg_cmaes import gait_targets, PARAM_NAMES
        P = json.load(open(os.path.join(ROOT, "results/exp3_cpg_vx0.3.json")))["params"]
        self.p, self.g = np.array([P[k] for k in PARAM_NAMES]), gait_targets
        self.q0 = gait_targets(self.p, 0.0, np.array([0, 0, -1.0]))

    def reset(self):
        self.t = 0.0

    def act(self, s, cmd):
        t = self.g(self.p, self.t, projected_gravity(s["quat"]))
        self.t += self.dt
        return t


class ZMP:
    """Preview-control gait: joint trajectory precomputed, torso-attitude feedback online."""
    dt, kp, kd, cmds = 0.01, KP_STIFF, KD_STIFF, False
    speed = 0.2

    def __init__(self, T=14.0):
        from exp2_zmp.zmp_walk import plan_joint_trajectory
        E = json.load(open(os.path.join(ROOT, "results/exp2_zmp_eval.json")))
        self.k = E["kp_att"]
        b = E["best"]
        n = int(T / (b["t_ss"] + b["t_ds"])) + 1
        self.traj = plan_joint_trajectory(vx=self.speed, n_steps=n, **{k: b[k] for k in
                                          ("t_ss", "t_ds", "com_h", "swing_h", "zmp_y_scale")})
        self.q0 = self.traj[0]

    def reset(self):
        self.i = 0

    def act(self, s, cmd):
        t = self.traj[min(self.i, len(self.traj) - 1)].copy()
        self.i += 1
        g = projected_gravity(s["quat"])
        t[[10, 16]] += self.k * np.arcsin(np.clip(g[0], -1, 1))
        t[[11, 17]] -= self.k * np.arcsin(np.clip(g[1], -1, 1))
        return t


_models = {}


def episode(ctl, cmd, T=12.0, seed=0, friction=1.0, mass=0.0, gain=1.0, latency=0.0, noise=0.0, push=None):
    rng = np.random.default_rng(seed)
    key = (type(ctl).__name__, friction, mass, gain)
    if key not in _models:
        m = build_model(friction=friction, trunk_mass_add=mass, kp=ctl.kp * gain, kd=ctl.kd)
        m.opt.timestep = DT
        m.opt.iterations, m.opt.ls_iterations = 100, 50
        _models[key] = m
    m = _models[key]
    d = mujoco.MjData(m)
    feet = {m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id}
    trunk = m.body("trunk").id
    d.qpos[3] = 1
    d.qpos[7:] = ctl.q0 + rng.uniform(-.03, .03, 22)
    d.qpos[2] = 1
    mujoco.mj_forward(m, d)
    d.qpos[2] = 1.0 - min(d.site("left_sole").xpos[2], d.site("right_sole").xpos[2]) + 0.005
    d.ctrl[:] = ctl.q0
    for _ in range(int(0.5 / DT)):   # settle
        mujoco.mj_step(m, d)
    ctl.reset()
    dec, lag = round(ctl.dt / DT), round(latency / DT)
    queue, vel, yaws, foot_up = [], [], [yaw_of(d.qpos[3:7])], [0.0, 0.0]
    trunk_rate, leg_acc = [], []   # shaking: trunk roll/pitch rate, leg joint speed change per 20 ms
    dq_prev = None
    t_push = 4.0 + rng.uniform(0, 1.0)
    p0 = d.qpos[:2].copy()
    fell = None
    for k in range(int(T / DT)):
        t = k * DT
        if k % dec == 0:
            n = lambda s, z: rng.uniform(-1, 1, z) * s * noise
            quat = d.qpos[3:7].copy()
            if noise:
                mujoco.mju_quatIntegrate(quat, n(.05, 3), 1.0)
            s = dict(q=d.qpos[7:] + n(.01, 22), dq=d.qvel[6:] + n(1.0, 22), quat=quat, w=d.qvel[3:6] + n(.2, 3))
            queue.append((k + lag, ctl.act(s, cmd)))
            yaws.append(yaw_of(d.qpos[3:7]))
            if t > 2:
                vel.append((quat_to_mat(d.qpos[3:7]).T @ d.qvel[:3])[:2])
                trunk_rate.append(d.qvel[3:5].copy())
                if dq_prev is not None:
                    leg_acc.append((d.qvel[16:28] - dq_prev) * (0.02 / ctl.dt))
                dq_prev = d.qvel[16:28].copy()
            for i, nme in enumerate(("left_sole", "right_sole")):
                foot_up[i] = max(foot_up[i], d.site(nme).xpos[2]) if t > 2 else 0.0
        while queue and queue[0][0] <= k:
            d.ctrl[:] = queue.pop(0)[1]
        d.xfrc_applied[trunk, :3] = push if push is not None and t_push <= t < t_push + .1 else 0
        mujoco.mj_step(m, d)
        bad = any(0 in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) and
                  not ({m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} & feet) for c in d.contact[:d.ncon]) \
            if k % dec == 0 else False
        if d.qpos[2] < .3 or projected_gravity(d.qpos[3:7])[2] > -.6 or bad:
            fell = t
            break
    v = np.mean(vel, 0) if vel else np.zeros(2)
    yaw = np.unwrap(yaws)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")
    return dict(trunk_rate=rms(trunk_rate), leg_acc=rms(leg_acc), ok=fell is None, fell_t=fell, vx=float(v[0]), vy=float(v[1]),
                wz=float((yaw[-1] - yaw[0]) / (len(yaws) * ctl.dt)),
                dist=float(np.linalg.norm(d.qpos[:2] - p0)), foot_up=min(foot_up))


_pool = _worker_ctl = None


def _init(cls, args):
    global _worker_ctl
    _worker_ctl = cls(*args)


def _one(job):
    cmd, seed, kw = job
    return episode(_worker_ctl, cmd, seed=seed, **kw)


def many(ctl, cmd, seeds, **kw):
    if _pool:
        R = _pool.map(_one, [(cmd, s, kw) for s in range(seeds)], chunksize=1)
    else:
        R = [episode(ctl, cmd, seed=s, **kw) for s in range(seeds)]
    a = lambda k: round(float(np.mean([r[k] for r in R if r["ok"]] or [np.nan])), 3)
    return dict(success=sum(r["ok"] for r in R) / seeds, vx=a("vx"), vy=a("vy"), wz=a("wz"), foot_up=a("foot_up"))


def bench(ctl, seeds):
    walk = (0.5, 0, 0) if ctl.cmds else (ctl.speed, 0, 0)
    pcmd = (0.3, 0, 0) if ctl.cmds else walk
    out = dict(walk_cmd=walk, seeds=seeds, tracking={}, robustness={}, push={})
    if ctl.cmds:
        for c in [(0, 0, 0), (.3, 0, 0), (.6, 0, 0), (1., 0, 0), (1.4, 0, 0), (-.3, 0, 0), (0, .3, 0), (0, 0, 1.), (.5, 0, .5)]:
            out["tracking"][str(c)] = r = many(ctl, c, seeds)
            print("track", c, r, flush=True)
    for name, kw in dict(nominal={}, friction_0p5=dict(friction=.5), friction_0p25=dict(friction=.25),
                         payload_3kg=dict(mass=3.), gain_x0p8=dict(gain=.8), gain_x1p2=dict(gain=1.2),
                         latency_20ms=dict(latency=.02), latency_40ms=dict(latency=.04), latency_60ms=dict(latency=.06),
                         latency_100ms=dict(latency=.1), sensor_noise=dict(noise=1.)).items():
        out["robustness"][name] = r = many(ctl, walk, seeds, **kw)
        print(name, r, flush=True)
    for dn, vec in dict(forward=(1, 0, 0), backward=(-1, 0, 0), lateral=(0, 1, 0)).items():
        lv = {}
        for F in (20, 40, 60, 80, 100, 150, 200, 250, 300, 400, 500, 600):
            lv[F] = many(ctl, pcmd, seeds, T=8.0, push=np.array(vec) * F)["success"]
            if lv[F] < .5:
                break
        good = 0
        for F, s in lv.items():
            if s < .8:
                break
            good = F
        out["push"][dn] = dict(levels=lv, max_N_80pct=good)
        print("push", dn, out["push"][dn], flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["official", "ppo", "cpg", "zmp"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--policy", help="policy.pt to test instead of runs/main (with --method ppo)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.policy and not (a.method == "ppo" and a.out):
        ap.error("--policy needs --method ppo and --out, so the released results are not overwritten")
    cls, cargs = dict(official=Official, ppo=PPO, cpg=CPG, zmp=ZMP)[a.method], ([a.policy] if a.policy else [])
    if a.procs > 1:
        from multiprocessing import get_context
        _pool = get_context("spawn").Pool(a.procs, _init, (cls, cargs))
    R = bench(cls(*cargs), a.seeds)
    json.dump(R, open(a.out or os.path.join(ROOT, f"results/bench_{a.method}.json"), "w"), indent=1)
