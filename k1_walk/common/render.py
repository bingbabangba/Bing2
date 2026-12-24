"""Side-by-side video of the four methods on the benchmark plant (needs EGL/OSMesa and
`pip install imageio-ffmpeg pillow`).   MUJOCO_GL=egl python common/render.py out.mp4"""
import os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio_ffmpeg
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.bench import Official, PPO, CPG, ZMP, DT
from common.k1 import projected_gravity
from exp4_ppo_cpu.k1_vec_env import build_model

W, H, FPS, T, PUSH_T, PUSH = 640, 400, 25, 10.0, 7.0, 80.0


def frames(ctl, cmd, label):
    m = build_model(kp=ctl.kp, kd=ctl.kd)
    m.opt.timestep = DT
    m.vis.global_.offwidth, m.vis.global_.offheight = W, H
    d = mujoco.MjData(m)
    d.qpos[3], d.qpos[7:], d.qpos[2], d.ctrl[:] = 1, ctl.q0, 1, ctl.q0
    mujoco.mj_forward(m, d)
    d.qpos[2] = 1 - d.site("left_sole").xpos[2] + .005
    for _ in range(250):
        mujoco.mj_step(m, d)
    ctl.reset()
    r, cam, out = mujoco.Renderer(m, H, W), mujoco.MjvCamera(), []
    opt = mujoco.MjvOption()
    cam.distance, cam.azimuth, cam.elevation = 2.0, 125, -14
    fell = False
    for k in range(int(T / DT)):
        t = k * DT
        if k % round(ctl.dt / DT) == 0:
            d.ctrl[:] = ctl.act(dict(q=d.qpos[7:].copy(), dq=d.qvel[6:].copy(), quat=d.qpos[3:7].copy(), w=d.qvel[3:6].copy()), cmd)
        pushing = PUSH_T <= t < PUSH_T + .1
        d.xfrc_applied[1, 1] = PUSH if pushing else 0
        mujoco.mj_step(m, d)
        fell |= d.qpos[2] < .3 or projected_gravity(d.qpos[3:7])[2] > -.6
        if k % round(1 / FPS / DT) == 0:
            cam.lookat[:] = d.qpos[0], d.qpos[1], .35
            r.update_scene(d, cam, opt)
            im = Image.fromarray(r.render())
            g = ImageDraw.Draw(im)
            g.rectangle((0, 0, W, 24), fill=(20, 20, 20))
            note = "  FELL" if fell else ("  <- 80 N side push" if PUSH_T <= t < PUSH_T + .7 else "")
            g.text((8, 5), f"{label}   t={t:4.1f}s  x={d.qpos[0]:.2f} m{note}", fill=(255, 255, 255), font_size=14)
            out.append(np.asarray(im))
    return out


if __name__ == "__main__":
    L = [frames(Official(), (.5, 0, 0), "A. Booster official RL policy (cmd 0.5 m/s)"),
         frames(PPO(), (.5, 0, 0), "B. Our CPU-trained PPO (cmd 0.5 m/s)"),
         frames(CPG(), None, "C. CPG + CMA-ES (0.3 m/s)"), frames(ZMP(), None, "D. ZMP preview control (0.2 m/s)")]
    w = imageio_ffmpeg.write_frames(sys.argv[1], (2 * W, 2 * H), fps=FPS, quality=6)
    w.send(None)
    for a, b, c, e in zip(*L):
        w.send(np.ascontiguousarray(np.vstack([np.hstack([a, b]), np.hstack([c, e])])))
    w.close()
    Image.fromarray(np.vstack([np.hstack([x[190] for x in L[:2]]), np.hstack([x[190] for x in L[2:]])])).save(sys.argv[1] + ".png")
