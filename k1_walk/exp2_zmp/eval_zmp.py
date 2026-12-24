"""Refine best ZMP config, then stress-test it (speeds, long walk, pushes, friction)."""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from zmp_walk import run  # noqa: E402

base = dict(t_ss=0.3, t_ds=0.2, com_h=0.035, swing_h=0.05, zmp_y_scale=0.8, com_fb=0.0)
kp = 0.3

# 1) local refinement at vx=0.2, 30 steps
refine = []
for t_ss, swing_h, zy, kpa in itertools.product([0.25, 0.3, 0.35], [0.04, 0.05, 0.06, 0.07], [0.7, 0.8, 0.9], [0.2, 0.3, 0.45]):
    p = dict(base, t_ss=t_ss, swing_h=swing_h, zmp_y_scale=zy)
    r, _ = run(vx=0.2, n_steps=30, feedback=True, kp_att=(kpa, kpa), verbose=False, **p)
    r.update(p, kp_att=kpa)
    refine.append(r)
    print(json.dumps(r), flush=True)
refine.sort(key=lambda r: (not r["fell"], r["t"], r["dist_x"] - abs(r["lateral_drift"])), reverse=True)
best = {k: refine[0][k] for k in base}
kp = refine[0]["kp_att"]
print("BEST", best, kp, flush=True)

# 2) speed sweep, 40 steps
speeds = {}
for vx in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    r, _ = run(vx=vx, n_steps=40, feedback=True, kp_att=(kp, kp), verbose=False, **best)
    speeds[vx] = r
    print("speed", vx, r, flush=True)

# 3) robustness at vx=0.2
rob = {}
for name, kw in [("friction_0.5", dict(friction=0.5)), ("friction_0.25", dict(friction=0.25))]:
    r, _ = run(vx=0.2, n_steps=30, feedback=True, kp_att=(kp, kp), verbose=False, **best, **kw)
    rob[name] = r
    print(name, r, flush=True)
push = {}
for dname, vec in [("forward", (1, 0, 0)), ("lateral", (0, 1, 0))]:
    okmax = 0
    for F in [10, 20, 30, 40, 60, 80, 100]:
        r, _ = run(vx=0.2, n_steps=30, feedback=True, kp_att=(kp, kp), verbose=False,
                   push=(4.0, 0.1, [F * v for v in vec]), **best)
        if r["fell"]:
            break
        okmax = F
    push[dname] = dict(max_force_N_0p1s=okmax)
    print("push", dname, okmax, flush=True)
json.dump(dict(best=best, kp_att=kp, refine_top=refine[:10], n_refine=len(refine),
               n_refine_survived=sum(not r["fell"] for r in refine), speeds=speeds, robustness=rob, push=push),
          open(os.path.join(os.path.dirname(__file__), "..", "results", "exp2_zmp_eval.json"), "w"), indent=1)
