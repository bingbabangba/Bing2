"""Which basic motions already work without any new training?

Arm motions: scripted hand key points -> arm IK -> arm/head joint targets, while k1_walk_ft keeps controlling the legs.
Leg motions: slow foot/CoM key points -> leg IK -> stiff joint PD (no policy).
The policy must not see the scripted arms: it is given its own nominal arm pose instead ("*_arms_seen" rows show what happens otherwise).
Scripted baselines to compare trained policies with, not motions ready for the robot.

ok = no fall. sway = RMS trunk roll/pitch around its mean [deg]. drift = largest horizontal trunk displacement [cm] (standing motions).
hand = mean hand position error to the script [cm]. reach = error at the key points [cm]. arm_speed = peak arm joint speed [rad/s].
lift = height held by the lifted foot, at its lowest during the hold [cm].

Usage: python common/basic_motions.py [--seeds 10] [--video out.mp4] -> results/basic_motions.json
"""
import argparse, json, os, sys
from multiprocessing import Pool
import numpy as np
import mujoco

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from common.bench import DT, Finetuned, build_model  # noqa: E402
from common.k1 import DEFAULT_POS, KP_STIFF, KD_STIFF, projected_gravity, quat_to_mat  # noqa: E402

TIP = np.array([0, .23, 0])           # hand tip in the left forearm frame (mirrored for the right)
L = lambda x, y, z: (x, y, z)         # left-hand point in the trunk frame; right hands use the mirrored y
GUARD = L(.20, .08, .24)
JAB, HOOK0, HOOK1 = L(.34, .10, .20), L(.17, .33, .19), L(.26, .04, .20)
# (time, left hand, right hand, head yaw[deg]); None = resting arm; right-hand y is given mirrored
A = {
    "wave": [(1, None, None, 0), (1.8, None, L(.08, .28, .42), 0)] + [(1.8 + .35 * i, None, L(.08, .20 if i % 2 else .34, .42), 0) for i in range(1, 7)] + [(5, None, None, 0)],
    "point": [(1, None, None, 0), (1.8, L(.36, .16, .17), None, 20), (3.3, L(.36, .16, .17), None, 20), (4.2, None, None, 0)],
    "look": [(1, None, None, 0), (1.8, None, None, 45), (2.8, None, None, -45), (3.6, None, None, 0)],
    "guard": [(1, None, None, 0), (1.6, GUARD, GUARD, 0), (4, GUARD, GUARD, 0), (4.8, None, None, 0)],
    "jab": [(1, None, None, 0), (1.6, GUARD, GUARD, 0)] + [k for i in range(3) for k in ((2.2 + i, GUARD, GUARD, 0), (2.4 + i, JAB, GUARD, 0), (2.65 + i, GUARD, GUARD, 0))] + [(5.4, GUARD, GUARD, 0), (6.2, None, None, 0)],
    "one_two_hook": [(1, None, None, 0), (1.6, GUARD, GUARD, 0), (2.2, GUARD, GUARD, 0), (2.4, JAB, GUARD, 0), (2.62, GUARD, JAB, 0), (2.85, HOOK0, GUARD, 0), (3.05, HOOK1, GUARD, 0),
                     (3.3, GUARD, GUARD, 0), (4, GUARD, GUARD, 0), (4.8, None, None, 0)],
}
WALK = {"wave_walking": ("wave", .4), "jab_walking": ("jab", .3)}
# (time, squat depth, CoM shift toward left [fraction of half stance], left foot lift, right foot lift)
G = {
    "knee_bend": [(1, 0, 0, 0, 0), (2.2, .06, 0, 0, 0), (3, .06, 0, 0, 0), (4.2, 0, 0, 0, 0)],
    "weight_shift": [(1, 0, 0, 0, 0), (2, .02, .7, 0, 0), (2.6, .02, .7, 0, 0), (4.2, .02, -.7, 0, 0), (4.8, .02, -.7, 0, 0), (5.8, 0, 0, 0, 0)],
    "one_leg_lift": [(1, 0, 0, 0, 0), (2.4, .02, 1, 0, 0), (3, .02, 1, 0, .05), (4.5, .02, 1, 0, .05), (5.1, .02, 1, 0, 0), (6.5, 0, 0, 0, 0)],
}


def smooth(keys, t):
    """Minimum-jerk interpolation between (time, vector) key points."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (a, x), (b, y) in zip(keys, keys[1:]):
        if t < b:
            s = (t - a) / (b - a)
            return x + (y - x) * s ** 3 * (10 - 15 * s + 6 * s * s)
    return keys[-1][1]


class Arms:
    def __init__(self, m):
        self.m, self.d, self.J = m, mujoco.MjData(m), np.zeros((3, m.nv))

    def hand(self, q, side):
        self.d.qpos[:7], self.d.qpos[7:] = (0, 0, 0, 1, 0, 0, 0), q
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
        b = self.m.body(("left", "right")[side] + "_elbow_yaw_link").id
        p = self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ (-TIP if side else TIP)
        return p, b

    def ik(self, target, side, q):
        q, s = q.copy(), slice(2 + 4 * side, 6 + 4 * side)
        lo, hi = self.m.jnt_range[1:][s].T
        rest = q[s].copy()
        for _ in range(200):
            p, b = self.hand(q, side)
            mujoco.mj_jac(self.m, self.d, self.J, None, p, b)
            J = self.J[:, 6:][:, s]
            iJ = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(3))
            q[s] = np.clip(q[s] + np.clip(iJ @ (target - p), -.2, .2) + (np.eye(4) - iJ @ J) @ (rest - q[s]) * .05, lo + .05, hi - .05)
        return q, float(np.linalg.norm(target - self.hand(q, side)[0]))


def arm_script(name, m, q0):
    a, keys, tips = Arms(m), [], []
    bent = q0.copy()
    bent[[4, 8]] = -.8, -.8
    bent[[5, 9]] = -1.2, 1.2
    for t, l, r, yaw in A[name]:
        q = q0.copy()
        q[0] = np.radians(yaw)
        for side, p in enumerate((l, r)):
            if p is not None:
                sol, e = a.ik(np.array(p) * (1, -1 if side else 1, 1), side, bent)
                assert e < .02, (name, t, side, e)
                q[2 + 4 * side:6 + 4 * side] = sol[2 + 4 * side:6 + 4 * side]
        keys.append((t, q))
    return keys


def leg_script(name, m, q0):
    from exp2_zmp.zmp_walk import LegIK
    ik, keys = LegIK(m), []
    d = mujoco.MjData(m)
    d.qpos[2], d.qpos[3], d.qpos[7:] = 0, 1, q0
    mujoco.mj_forward(m, d)
    f0 = [d.xpos[m.body(s + "_ankle_roll_link").id].copy() for s in ("left", "right")]
    c0, half, q = d.subtree_com[1][:2] - np.mean(f0, 0)[:2], (f0[0][1] - f0[1][1]) / 2, q0
    for t, depth, shift, ll, rl in G[name]:
        base, goal = np.array([0., 0, -depth]), np.array([np.mean(f0, 0)[0] + max(c0[0], .01), shift * half])
        for _ in range(6):   # move the trunk until the CoM is where we want it
            q, _ = ik.solve(base, f0[0] + (0, 0, ll), f0[1] + (0, 0, rl), q)
            base[:2] += goal - ik.com()[:2]
        keys.append((t, q.copy()))
    return keys


_c = {}


def run(a, frame=None):
    name, seed, latency = a
    label, name = name, name.replace("_arms_seen", "")
    leg, base = name in G, WALK.get(name, (name, 0.))[0]
    if name not in _c:
        c = _c.setdefault("ctl", Finetuned()) if not leg else None
        m = build_model(kp=KP_STIFF if leg else c.kp, kd=KD_STIFF if leg else c.kd)
        m.opt.timestep, m.opt.iterations, m.opt.ls_iterations = DT, 100, 50
        q0 = DEFAULT_POS if leg else c.q0
        _c[name] = c, m, q0, (leg_script if leg else arm_script)(base, m, q0)
    c, m, q0, keys = _c[name]
    rng, d, arms, dk = np.random.default_rng(seed), mujoco.MjData(m), Arms(m), {t for t, _ in keys}
    vx = WALK.get(name, (0, 0.))[1]
    d.qpos[3], d.qpos[7:], d.qpos[2] = 1, q0 + rng.uniform(-.03, .03, 22), 1
    mujoco.mj_forward(m, d)
    d.qpos[2] = 1 - min(d.site("left_sole").xpos[2], d.site("right_sole").xpos[2]) + .005
    d.ctrl[:] = q0
    for _ in range(250):
        mujoco.mj_step(m, d)
    if c:
        c.reset()
    p0, lag, q, S, D, H, K, W, F, V = d.qpos[:2].copy(), round(latency / DT), [], [], [], [], [], [], [], []
    hold = [t for t, *k in G.get(name, []) if max(k[2:]) > 0]
    for k in range(int((keys[-1][0] + 2) / DT)):
        t = k * DT
        if k % 10 == 0:
            u = smooth(keys, t).copy()
            if c:
                jq, jv = d.qpos[7:].copy(), d.qvel[6:].copy()
                if label == name:
                    jq[:10], jv[:10] = q0[:10], 0
                p = c.act(dict(q=jq, dq=jv, quat=d.qpos[3:7], w=d.qvel[3:6]), (vx, 0, 0))
                on = smooth([(keys[0][0], np.zeros(1)), (keys[0][0] + .3, np.ones(1)), (keys[-1][0], np.ones(1)), (keys[-1][0] + .3, np.zeros(1))], t)[0]
                p[2:10] += on * (u[2:10] - p[2:10])     # scripted arms fade in and out over the policy's own arm swing
                p[:2] = u[:2]
                if keys[1][0] <= t <= keys[-2][0]:
                    e = [100 * np.linalg.norm(arms.hand(d.qpos[7:], i)[0] - arms.hand(u, i)[0]) for i in (0, 1)]
                    H.append(max(e))
                    if any(abs(t - x) < .011 for x in dk):
                        K.append(max(e))
                u = p
            else:                                       # ankle feedback against leaning
                g = projected_gravity(d.qpos[3:7])
                u[[14, 20]] += .5 * g[0]
                u[[15, 21]] -= .5 * g[1]
                if hold and hold[0] <= t <= hold[-1]:
                    F.append(100 * (d.site("right_sole").xpos[2] - d.site("left_sole").xpos[2]))
            q.append((k + lag, u))
            g = projected_gravity(d.qpos[3:7])
            S.append(np.degrees(np.arcsin(np.clip(g[:2], -1, 1)))); D.append(np.linalg.norm(d.qpos[:2] - p0))
            W.append(np.abs(d.qvel[8:16]).max()); V.append((quat_to_mat(d.qpos[3:7]).T @ d.qvel[:3])[0])
            if d.qpos[2] < .3 or g[2] > -.6:
                return dict(ok=False, t=t)
        while q and q[0][0] <= k:
            d.ctrl[:] = q.pop(0)[1]
        mujoco.mj_step(m, d)
        if frame and k % 20 == 0:
            frame(m, d, f"{name}  t={t:.1f} s")
    r = dict(ok=True, sway=float(np.sqrt((np.array(S) - np.mean(S, 0)).__pow__(2).mean())), arm_speed=float(max(W)))
    r.update(dict(hand=float(np.mean(H)), reach=float(np.mean(K))) if c else {})
    r.update(dict(speed=float(np.mean(V[100:]))) if vx else dict(drift=100 * float(max(D))))
    r.update(dict(lift=float(min(F))) if F else {})
    return r


def video(out):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import imageio_ffmpeg
    from PIL import Image, ImageDraw
    w = imageio_ffmpeg.write_frames(out, (640, 480), fps=25, quality=6); w.send(None)
    R, cam, shots = {}, mujoco.MjvCamera(), {}
    cam.distance, cam.azimuth, cam.elevation = 1.7, 150, -8

    def frame(m, d, text):
        m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
        r = R.setdefault(id(m), None) or R.__setitem__(id(m), mujoco.Renderer(m, 480, 640)) or R[id(m)]
        cam.lookat[:] = d.qpos[0], d.qpos[1], .5
        r.update_scene(d, cam)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0   # fast on CPU
        im = Image.fromarray(r.render()); g = ImageDraw.Draw(im)
        g.rectangle((0, 0, 640, 26), fill=(20, 20, 20)); g.text((8, 5), text, fill=(255, 255, 255), font_size=15)
        f = np.asarray(im); w.send(np.ascontiguousarray(f)); shots.setdefault(text.split()[0], []).append(f)
    pick = dict(knee_bend=2.6, weight_shift=2.4, one_leg_lift=2.9, wave=2.9, guard=2.5, one_two_hook=2.44, wave_walking=2.9, jab_walking=2.46)
    for n in pick:
        run((n, 0, .02), frame)
    w.close()
    T = [shots[n][min(int(t * 25), len(shots[n]) - 1)][::2, ::2] for n, t in pick.items()]
    T += [np.zeros_like(T[0])] * (-len(T) % 4)
    Image.fromarray(np.vstack([np.hstack(T[i:i + 4]) for i in range(0, len(T), 4)])).save(os.path.splitext(out)[0] + ".png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--video")
    s = ap.parse_args()
    if s.video:
        sys.exit(video(s.video))
    jobs = [(n, l) for n in (*G, *A, *WALK, "guard_arms_seen", "jab_arms_seen") for l in (0., .04, .08)]
    with Pool(4) as p:
        R = p.map(run, [(n, i, l) for n, l in jobs for i in range(s.seeds)], chunksize=s.seeds)
    out = {}
    for j, (n, l) in enumerate(jobs):
        r = R[j * s.seeds:(j + 1) * s.seeds]
        g = [x for x in r if x["ok"]]
        row = dict(success=len(g) / s.seeds, **{k: round(float(np.mean([x[k] for x in g])), 2) for k in (g[0] if g else {}) if k != "ok"})
        out.setdefault(n, {})[f"latency_{l * 1000:.0f}ms"] = row
        print(f"{n:16s}{l * 1000:3.0f} ms", row, flush=True)
    json.dump(out, open(os.path.join(ROOT, "results/basic_motions.json"), "w"), indent=1)
