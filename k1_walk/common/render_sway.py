"""Official vs fine-tuned policy side by side at matched real speed, with the trunk tilt drawn below.
MUJOCO_GL=egl python common/render_sway.py out.mp4 [--latency 0.08] [--cmds 0.5 0.5]"""
import argparse, os, sys
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, mujoco, imageio_ffmpeg
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.bench import Official, Finetuned, DT
from common.k1 import projected_gravity
from exp4_ppo_cpu.k1_vec_env import build_model

W, H, G, FPS, T = 640, 440, 140, 25, 10.0


def run(ctl, cmd, label, latency):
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
    r, cam, q, tilt, out = mujoco.Renderer(m, H, W), mujoco.MjvCamera(), [], [], []
    cam.distance, cam.azimuth, cam.elevation = 1.9, 140, -10
    for k in range(int(T / DT)):
        if k % 10 == 0:
            q.append((k + round(latency / DT), ctl.act(dict(q=d.qpos[7:].copy(), dq=d.qvel[6:].copy(), quat=d.qpos[3:7].copy(),
                                                           w=d.qvel[3:6].copy()), (cmd, 0, 0))))
        while q and q[0][0] <= k:
            d.ctrl[:] = q.pop(0)[1]
        mujoco.mj_step(m, d)
        if k % round(1 / FPS / DT) == 0:
            g = projected_gravity(d.qpos[3:7])
            tilt.append(np.rad2deg([np.arctan2(-g[1], -g[2]), np.arcsin(np.clip(g[0], -1, 1))]))
            cam.lookat[:] = d.qpos[0], d.qpos[1], .35
            r.update_scene(d, cam)
            im = Image.new("RGB", (W, H + G), (20, 20, 20))
            im.paste(Image.fromarray(r.render()), (0, 0))
            p = ImageDraw.Draw(im)
            p.rectangle((0, 0, W, 26), fill=(20, 20, 20))
            p.text((8, 5), f"{label}  |  delay {latency * 1000:.0f} ms  |  t={k * DT:4.1f} s  x={d.qpos[0]:.2f} m", fill=(255, 255, 255), font_size=15)
            y = lambda a: H + G / 2 + 8 - np.clip(a, -20, 20) * (G / 2 - 14) / 20
            for a in (-20, -10, 0, 10, 20):
                p.line((44, y(a), W - 8, y(a)), fill=(70, 70, 70))
                p.text((8, y(a) - 7), f"{a:+d}" if a else "0", fill=(170, 170, 170), font_size=12)
            X = 44 + np.arange(len(tilt)) * (W - 52) / (T * FPS)
            for j, c in ((0, (90, 170, 255)), (1, (255, 170, 60))):
                if len(tilt) > 1:
                    p.line([(x, y(v[j])) for x, v in zip(X, tilt)], fill=c, width=2)
            p.text((52, H + 4), "trunk roll [deg]", fill=(90, 170, 255), font_size=13)
            p.text((170, H + 4), "trunk pitch [deg]", fill=(255, 170, 60), font_size=13)
            out.append(np.asarray(im))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--latency", type=float, default=.08)
    ap.add_argument("--cmds", type=float, nargs=2, default=(.5, .5))
    a = ap.parse_args()
    A = run(Official(), a.cmds[0], "Booster k1_walk", a.latency)
    B = run(Finetuned(), a.cmds[1], "Fine-tuned (Exp5)", a.latency)
    w = imageio_ffmpeg.write_frames(a.out, (2 * W, H + G), fps=FPS, quality=6, macro_block_size=4)
    w.send(None)
    for x, y in zip(A, B):
        w.send(np.ascontiguousarray(np.hstack([x, y])))
    w.close()
    Image.fromarray(np.hstack([A[-1], B[-1]])).save(os.path.splitext(a.out)[0] + ".png")
