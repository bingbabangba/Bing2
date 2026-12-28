"""Success rate, speed and shaking versus action latency, many seeds, in parallel.

Seeds start at 1000, so they never overlap with bench.py (0-9).
Usage: python common/eval_latency.py old=exp4_ppo_cpu/runs/main/policy.pt new=... official=official
       [--ms 0 20 40 60 80 100] [--seeds 40] [--cmd 0.5 0 0] [--push 80] [--out results/x.json]
"""
from __future__ import annotations

import argparse, json, math, os, sys
from multiprocessing import get_context

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
SEED0 = 1000
_ctl = {}


def work(job):
    from common import bench as B
    path, ms, seed, cmd, push = job
    if path not in _ctl:
        _ctl[path] = B.Official() if path == "official" else B.PPO(path)
    f = None
    if push:   # 0.1 s push in a seed-dependent horizontal direction
        a = np.random.default_rng(seed + 7).uniform(0, 2 * np.pi)
        f = push * np.array([np.cos(a), np.sin(a), 0])
    return B.episode(_ctl[path], cmd, seed=seed, latency=ms / 1000, push=f)


def wilson(k, n, z=1.96):
    p, c = k / n, 1 + z * z / n
    m, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((m - h) / c, 2), round((m + h) / c, 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("policies", nargs="+", help="name=path or name=official")
    ap.add_argument("--ms", type=int, nargs="+", default=[0, 20, 40, 60, 80, 100])
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.5, 0, 0])
    ap.add_argument("--push", type=float, default=0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    pol = dict(p.split("=", 1) for p in a.policies)
    keys = [(n, ms) for n in pol for ms in a.ms]
    jobs = [(pol[n], ms, SEED0 + s, tuple(a.cmd), a.push) for n, ms in keys for s in range(a.seeds)]
    with get_context("spawn").Pool(a.procs) as p:
        R = p.map(work, jobs, chunksize=max(1, a.seeds // 4))
    out = dict(cmd=a.cmd, push_N=a.push, seeds=a.seeds, seed0=SEED0, results={n: {} for n in pol})
    for i, (n, ms) in enumerate(keys):
        r = R[i * a.seeds:(i + 1) * a.seeds]
        ok = [x for x in r if x["ok"]]
        mean = lambda k: round(float(np.mean([x[k] for x in ok])), 3) if ok else None
        out["results"][n][ms] = o = dict(success=len(ok) / a.seeds, ci95=wilson(len(ok), a.seeds),
                                         **{k: mean(k) for k in ("vx", "vy", "wz", "trunk_rate", "leg_acc")})
        print(f"{n:10s} {ms:4d} ms  {o}", flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
