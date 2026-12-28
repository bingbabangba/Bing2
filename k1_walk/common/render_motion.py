"""Video of a whole-body motion policy next to its kinematic reference (left: reference, right: physics).
MUJOCO_GL=egl python common/render_motion.py k1_fight out.mp4 [--latency 0.02]"""
import argparse, os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio_ffmpeg
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.motion_bench import Motion, build_model, DT

W, H, FPS = 640, 480, 25


def main(task, out, latency):
    c = Motion(task)
    m = build_model(kp=c.kp, kd=c.kd)
    m.opt.timestep = DT
    m.actuator_forcerange[:] = np.stack([-c.eff, c.eff], 1)
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    d, dr = mujoco.MjData(m), mujoco.MjData(m)
    c.c.start()
    d.qpos[3], d.qpos[7:], d.qpos[2] = 1, c.ref(0)[0], 1
    mujoco.mj_forward(m, d)
    d.qpos[2] = 1 - min(d.site("left_sole").xpos[2], d.site("right_sole").xpos[2]) + .005
    d.ctrl[:] = c.ref(0)[0]
    for _ in range(100):
        mujoco.mj_step(m, d)
    c.c.robot.data.root_quat_w = c.torch.tensor(d.qpos[3:7], dtype=c.torch.float32)
    c.c.start()
    r, cam, q, act, ref, shots = mujoco.Renderer(m, H, W), mujoco.MjvCamera(), [], [], [], []
    cam.distance, cam.azimuth, cam.elevation = 1.9, 160, -8
    p = c.c.policy
    w = imageio_ffmpeg.write_frames(out, (2 * W, H), fps=FPS, quality=6)
    w.send(None)
    for k in range(c.n * 10):
        if k % 10 == 0:
            q.append((k + round(latency / DT), c.act(d)))
            act.append(d.qpos[7:].copy()); ref.append(c.ref(k // 10)[0])
        while q and q[0][0] <= k:
            d.ctrl[:] = q.pop(0)[1]
        mujoco.mj_step(m, d)
        if k % round(1 / FPS / DT) == 0:
            i = k // 10
            dr.qpos[:3], dr.qpos[3:7], dr.qpos[7:] = p.motion.body_pos_w[i, p.anchor_index], p.motion.body_quat_w[i, p.anchor_index], c.ref(i)[0]
            mujoco.mj_forward(m, dr)
            ims = []
            for x, lab in ((dr, f"{task}: reference motion"), (d, f"{task}: physics, delay {latency * 1000:.0f} ms, t={k * DT:.1f} s")):
                cam.lookat[:] = x.qpos[0], x.qpos[1], .45
                r.update_scene(x, cam)
                im = Image.fromarray(r.render())
                g = ImageDraw.Draw(im)
                g.rectangle((0, 0, W, 26), fill=(20, 20, 20))
                g.text((8, 5), lab, fill=(255, 255, 255), font_size=15)
                ims.append(np.asarray(im))
            f = np.ascontiguousarray(np.hstack(ims))
            w.send(f); shots.append(f)
    w.close()
    n = len(shots)
    Image.fromarray(np.vstack([shots[int(n * a)][::2, ::2] for a in (.1, .23, .36, .5, .63, .76)])).save(os.path.splitext(out)[0] + ".png")
    return np.array(act), np.array(ref)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("out"); ap.add_argument("--latency", type=float, default=.02)
    a = ap.parse_args()
    A, R = main(a.task, a.out, a.latency)
    N = "head_yaw head_pitch L_sh_p L_sh_r L_elb_p L_elb_y R_sh_p R_sh_r R_elb_p R_elb_y L_hip_p L_hip_r L_hip_y L_knee L_ank_p L_ank_r R_hip_p R_hip_r R_hip_y R_knee R_ank_p R_ank_r".split()
    C = np.corrcoef(A.T, R.T)[:22, 22:]
    print(a.task, {n: (N[int(np.nanargmax(np.nan_to_num(C[i])))], round(float(C[i, i]), 2), f"mean act {np.degrees(A[:, i].mean()):.0f} ref {np.degrees(R[:, i].mean()):.0f}") for i, n in enumerate(N[:10])})
