"""Does the head shake matter for seeing things? Turns simulated camera paths into blurred pictures and counts
detected ArUco markers of different sizes (a stand-in for small or distant objects).

The marker wall moves along with the smoothed walk, so only the shake is left. Virtual camera: 640x480, 15 fps, focal length
F px (assumed: the K1 camera intrinsics are not published in the sources we found), exposure = average of the views every 2 ms.

Usage: python research/head_sway/image_test.py [--seeds 4] [--exposures 10 20 33]  -> image_test.json, image_test.jpg
"""
from __future__ import annotations

import argparse, json, os
from multiprocessing import Pool
import numpy as np
import cv2
from head_sway import episode, HEAD, REAL, W5, HERE, DT

W, H, F, FPS, D = 640, 480, 450., 15, 3.0
SIZES = (12, 14, 16, 20, 24, 32)             # marker width in the image [px]
UP = 3                                       # texture pixels per image pixel
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
COND = {"official 0.06": ("official", dict(latency=.06)), "official real": ("official", REAL),
        "finetuned 0.06": ("finetuned", dict(latency=.06)), "finetuned real": ("finetuned", REAL)}


def wall():
    """Texture (UP px per image px at distance D) and the size of every marker id."""
    T, owner, i, y = np.full((H * UP, W * UP), 170, np.uint8), {}, 0, 45
    for s in SIZES:
        for x in np.linspace(60, W - 60, 10):
            m, q = cv2.aruco.generateImageMarker(DICT, i, s * UP), 5 * UP
            x0, y0 = int(x * UP - s * UP / 2), y * UP
            T[y0 - q:y0 + s * UP + q, x0 - q:x0 + s * UP + q] = 225
            T[y0:y0 + s * UP, x0:x0 + s * UP] = np.where(m > 0, 225, 30)
            owner[i] = s
            i += 1
        y += s + 48
    return cv2.GaussianBlur(T, (0, 0), UP / 2.5), owner


def rot(a):
    (cr, cp, cy), (sr, sp, sy) = np.cos(a), np.sin(a)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def smooth(x, sec):
    w = round(sec / DT) | 1
    return np.apply_along_axis(lambda c: np.convolve(np.pad(c, w // 2, "edge"), np.ones(w) / w, "valid"), 0, x)


CF = np.array([[0, -1., 0], [0, 0, -1], [1, 0, 0]])          # forward, left, up -> right, down, forward
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])


def homographies(path):
    """Texture pixel -> image pixel for every 2 ms sample."""
    p, a = path[:, :3].astype(float), np.unwrap(path[:, 3:].astype(float), axis=0)
    p0, a0 = smooth(p, 2.), np.c_[np.zeros(len(a)), np.full(len(a), a[:, 1].mean()), smooth(a[:, 2:], 2.)[:, 0]]
    S = np.array([[1 / (UP * F), 0, -W / 2 / F], [0, 1 / (UP * F), -H / 2 / F], [0, 0, 1]]) * np.array([[D], [D], [D]])
    out = []
    for i in range(len(p)):
        R0, R = rot(a0[i]), rot(a[i])
        # wall point = p0 + R0 * CF^T * (S @ [u v 1]);  camera sees CF * R^T * (point - p)
        A = CF @ R.T @ R0 @ CF.T @ S
        A[:, 2] += CF @ R.T @ (p0[i] - p[i])
        out.append(K @ A)
    return np.array(out)


def job(a):
    cond, head, seed, exps = a
    T, owner = wall()
    det = cv2.aruco.ArucoDetector(DICT)
    det_p = det.getDetectorParameters()
    det_p.minMarkerPerimeterRate, det_p.adaptiveThreshWinSizeMin, det_p.adaptiveThreshWinSizeStep = .02, 5, 6
    det.setDetectorParameters(det_p)
    if head == "still":
        Hs = homographies(np.zeros((2000, 6)))
    else:
        n, kw = COND[cond]
        r = episode((n, W5, seed, {**kw, **HEAD[head](kw["latency"]), "keep": True}))
        if not r["ok"]:
            return None
        Hs = homographies(r["path"])[1000:-1000]              # the smoothing windows need 1 s on each side
    rng, out, sample = np.random.default_rng(seed), {}, None
    for e in exps:
        n, hit, blur, frames, ims = round(e / 1000 / DT), {s: 0 for s in SIZES}, [], 0, []
        for i in range(0, len(Hs) - n, round(1 / FPS / DT)):
            im = np.mean([cv2.warpPerspective(T, Hs[k], (W, H), flags=cv2.INTER_AREA, borderValue=170) for k in range(i, i + n)], 0, dtype=np.float32)
            im = np.clip(im + rng.normal(0, 4, im.shape), 0, 255).astype(np.uint8)
            ids = det.detectMarkers(im)[1]
            for q in set(ids.ravel() if ids is not None else ()):
                if q in owner:
                    hit[owner[q]] += 1
            c = np.array([[W / 2 * UP, H / 2 * UP, 1.]]).T
            q0, q1 = Hs[i] @ c, Hs[i + n - 1] @ c
            blur.append(float(np.hypot(*(q0[:2] / q0[2] - q1[:2] / q1[2]).ravel())))
            frames += 1
            if e == exps[-1]:
                ims.append(im)
        if ims:                                                # show a typical frame: median blur
            sample = ims[int(np.argsort(blur)[len(blur) // 2])]
        out[e] = dict(rate={s: hit[s] / frames / 10 for s in SIZES}, blur=float(np.mean(blur)), blur95=float(np.percentile(blur, 95)))
    return out, sample


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--exposures", type=int, nargs="+", default=[10, 20, 33])
    ap.add_argument("--seed0", type=int, default=0, help="first seed; anything but 0 writes image_test_seed<N>.json")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    J = [("still", "still", 0, a.exposures)] + [(c, h, s, a.exposures) for c in COND for h in ("fixed", "gait") for s in range(a.seed0, a.seed0 + a.seeds)]
    with Pool(a.procs) as pool:
        R = pool.map(job, J, chunksize=1)
    out, pics = {}, {}
    for c, h in dict.fromkeys((j[0], j[1]) for j in J):
        r = [x for j, x in zip(J, R) if (j[0], j[1]) == (c, h) and x]
        pics[c, h] = r[0][1]
        for e in a.exposures:
            row = dict(blur=round(float(np.mean([x[0][e]["blur"] for x in r])), 2), blur95=round(float(np.mean([x[0][e]["blur95"] for x in r])), 2),
                       rate={s: round(float(np.mean([x[0][e]["rate"][s] for x in r])), 3) for s in SIZES})
            row["mean_rate"] = round(float(np.mean(list(row["rate"].values()))), 3)
            row["mean_rate_seeds"] = [round(float(np.mean(list(x[0][e]["rate"].values()))), 3) for x in r]
            out[f"{c}|{h}|{e}ms"] = row
            print(f"{c:15s} {h:6s} {e:2d} ms  blur {row['blur']:5.2f} px (95% {row['blur95']:5.2f})  mean {row['mean_rate']:.2f} ", row["rate"], flush=True)
    json.dump(out, open(os.path.join(HERE, f"image_test{f'_seed{a.seed0}' if a.seed0 else ''}.json"), "w"), indent=1)
    if a.seed0:
        raise SystemExit
    names = {"official 0.06": "official, 60 ms delay", "official real": "official, realistic", "finetuned 0.06": "k1_walk_ft, 60 ms delay", "finetuned real": "k1_walk_ft, realistic"}
    rows = []
    for c in COND:
        r = []
        for h in ("fixed", "gait"):
            im = cv2.copyMakeBorder(pics[c, h][:470, :640], 26, 0, 0, 6, cv2.BORDER_CONSTANT, value=255)
            r.append(cv2.putText(im, f"{names[c]} | head {'fixed' if h == 'fixed' else 'stabilised'}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, 0, 1, cv2.LINE_AA))
        rows.append(np.hstack(r))
    cv2.imwrite(os.path.join(HERE, "image_test.jpg"), np.vstack(rows))
