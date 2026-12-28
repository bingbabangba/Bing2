"""Do Booster's whole-body motion policies (k1_fight = boxing, k1_mj2 = dance) survive on our MuJoCo plant?

Runs booster_deploy's own BeyondMimic code. ok = no fall during the motion and for 2 s of holding its last frame.
hand/foot = mean position error of forearms/feet relative to the trunk [cm], head = RMS head joint error [deg], tilt = mean trunk orientation error [deg],
over = worst joint's share of time outside the motor torque-speed envelope [%] (common/motor_load.py).
motor_curve* = the simulator also enforces that envelope, so the legs cannot be driven faster than the real motors.

Usage: python common/motion_bench.py [--seeds 10] -> results/motion_bench.json
"""
import argparse, copy, json, os, sys
from multiprocessing import Pool
import numpy as np
import mujoco

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from common.k1 import EXT, projected_gravity  # noqa: E402
from common.motor_load import LIM  # noqa: E402
from exp4_ppo_cpu.k1_vec_env import build_model  # noqa: E402

DT, _c = 0.002, {}
PEAK, KV, VM = (np.tile([v[i] for v in LIM.values()], 2) for i in range(3))


class Motion:
    def __init__(self, task):
        sys.path.insert(0, os.path.join(EXT, "booster_deploy"))
        import torch
        torch.set_num_threads(1)
        import tasks.beyond_mimic.robots.k1  # noqa: F401
        from booster_deploy.utils.registry import get_task
        from booster_deploy.controllers.base_controller import BaseController
        self.torch = torch
        cfg = copy.deepcopy(get_task(task))
        cfg.policy.enable_safety_fallback = False

        class C(BaseController):
            def ctrl_step(self, t): pass
            def update_state(self): pass
            def run(self): pass
        self.c = C(cfg)
        r = cfg.robot
        self.kp, self.kd, self.eff = (np.array(x, float) for x in (r.joint_stiffness, r.joint_damping, r.effort_limit))
        self.default = self.c.robot.default_joint_pos.numpy().astype(float)
        self.n = self.c.policy.motion.time_step_total

    def ref(self, i):
        p, i = self.c.policy, min(i, self.n - 1)
        q = p.motion.joint_pos[i][self.c.robot.data.sim2real_joint_indexes].numpy().astype(float)
        return q, p.motion.body_quat_w[i, p.anchor_index].numpy().astype(float)

    def points(self, m, d, q):
        """Forearm centres and ankles in the trunk frame for joint angles q (joint angles alone mislead: the arm has two poses per hand position)."""
        d.qpos[:7], d.qpos[7:] = (0, 0, 0, 1, 0, 0, 0), q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        return np.array([d.xipos[m.body(b).id] for b in ("left_elbow_yaw_link", "right_elbow_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")])

    def act(self, d):
        f, D = (lambda a: self.torch.tensor(np.asarray(a), dtype=self.torch.float32)), self.c.robot.data
        D.joint_pos, D.joint_vel, D.root_quat_w = f(d.qpos[7:]), f(d.qvel[6:]), f(d.qpos[3:7])
        D.root_ang_vel_b, D.root_pos_w = f(d.qvel[3:6]), f(d.qpos[:3])
        return self.c.policy_step().numpy().astype(float)


def episode(a):
    task, seed, start, latency, friction, gain, push, motor = a
    if task not in _c:
        _c[task] = Motion(task)
    c, rng = _c[task], np.random.default_rng(seed)
    m = build_model(friction=friction, kp=c.kp * gain, kd=c.kd)
    m.opt.timestep, m.opt.iterations, m.opt.ls_iterations = DT, 100, 50
    m.actuator_forcerange[:] = np.stack([-c.eff, c.eff], 1)
    d = mujoco.MjData(m)
    d.qpos[3] = 1
    c.c.start()
    q0 = c.default if start == "stand" else c.ref(0)[0]
    d.qpos[7:] = q0 + rng.uniform(-.03, .03, 22)
    d.qpos[2] = 1
    mujoco.mj_forward(m, d)
    d.qpos[2] = 1 - min(d.site("left_sole").xpos[2], d.site("right_sole").xpos[2]) + .005
    d.ctrl[:] = q0
    for _ in range(100 if start != "stand" else 250):
        mujoco.mj_step(m, d)
    D = c.c.robot.data
    D.root_quat_w = c.torch.tensor(d.qpos[3:7], dtype=c.torch.float32)
    c.c.start()
    lag, queue, E, P, G, T, W, dk = round(latency / DT), [], [], [], [], [], [], mujoco.MjData(m)
    tp = rng.uniform(.2, .8) * c.n * .02
    for k in range(int((c.n * .02 + 2) / DT)):
        t = k * DT
        if k % 10 == 0:
            q, rq = c.ref(k // 10)
            queue.append((k + lag, c.act(d)))
            if k // 10 < c.n:
                E.append(d.qpos[7:9] - q[:2])
                P.append(np.linalg.norm(c.points(m, dk, d.qpos[7:]) - c.points(m, dk, q), axis=1))
                G.append(np.degrees(np.arccos(np.clip(projected_gravity(d.qpos[3:7]) @ projected_gravity(rq), -1, 1))))
            if d.qpos[2] < .28 or G[-1] > 60:
                return dict(ok=False, t=t)
        while queue and queue[0][0] <= k:
            d.ctrl[:] = queue.pop(0)[1]
        if motor:   # leg torque falls to zero at the motor's no-load speed (driving direction only)
            w = d.qvel[16:]
            m.actuator_forcerange[10:, 1] = np.minimum(c.eff[10:], PEAK * np.clip((VM - np.maximum(w, 0)) / (VM - KV), 0, 1))
            m.actuator_forcerange[10:, 0] = -np.minimum(c.eff[10:], PEAK * np.clip((VM - np.maximum(-w, 0)) / (VM - KV), 0, 1))
        d.xfrc_applied[m.body("trunk").id, 1] = push * (tp <= t < tp + .1) * (1 if seed % 2 else -1)
        mujoco.mj_step(m, d)
        T.append(np.abs(d.actuator_force[10:])); W.append(np.abs(d.qvel[16:]))
    T, W = np.array(T).reshape(-1, 6), np.array(W).reshape(-1, 6)
    over = max(100 * float((T[:, j] > e * np.clip((vm - W[:, j]) / (vm - kv), 0, 1)).mean()) for j, (e, kv, vm) in enumerate(LIM.values()))
    P = 100 * np.array(P).mean(0)
    return dict(ok=True, hand=float(P[:2].mean()), foot=float(P[2:].mean()), head=float(np.degrees(np.sqrt((np.array(E) ** 2).mean()))), tilt=float(np.mean(G)), over=over,
                knee_speed=float(W[:, 3].max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tasks", nargs="+", default=["k1_fight", "k1_mj2"])
    s = ap.parse_args()
    base = dict(start="first_frame", latency=0., friction=1., gain=1., push=0., motor=False)
    C = dict(nominal={}, start_from_stand=dict(start="stand"), latency_20ms=dict(latency=.02), latency_40ms=dict(latency=.04),
             latency_60ms=dict(latency=.06), latency_80ms=dict(latency=.08), friction_0p5=dict(friction=.5),
             gain_x0p8=dict(gain=.8), push_100N=dict(push=100.),
             push_200N=dict(push=200.), motor_curve=dict(motor=True), motor_curve_40ms=dict(motor=True, latency=.04),
             motor_curve_60ms=dict(motor=True, latency=.06))
    jobs = [(t, l, {**base, **k}) for t in s.tasks for l, k in C.items()]
    with Pool(4) as p:
        R = p.map(episode, [(t, i, *k.values()) for t, _, k in jobs for i in range(s.seeds)], chunksize=2)
    out = {}
    for j, (t, l, _) in enumerate(jobs):
        r = R[j * s.seeds:(j + 1) * s.seeds]
        g = [x for x in r if x["ok"]]
        row = dict(success=len(g) / s.seeds, **{k: round(float(np.mean([x[k] for x in g])), 2) for k in (g[0] if g else {}) if k != "ok"})
        if len(g) < len(r):
            row["mean_fall_t"] = round(float(np.mean([x["t"] for x in r if not x["ok"]])), 1)
        out.setdefault(t, {})[l] = row
        print(f"{t:9s}{l:18s}", row, flush=True)
    json.dump(out, open(os.path.join(ROOT, "results/motion_bench.json"), "w"), indent=1)
