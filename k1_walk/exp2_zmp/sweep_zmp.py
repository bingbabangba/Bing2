"""Grid search over ZMP gait parameters; score = distance walked without falling."""
import itertools
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from zmp_walk import run  # noqa: E402

out = os.path.join(os.path.dirname(__file__), "..", "results", "exp2_sweep.json")
grid = dict(t_ss=[0.3, 0.45], t_ds=[0.1, 0.2], kp_att=[0.0, 0.3], com_h=[0.035, 0.07],
            swing_h=[0.03, 0.05], zmp_y_scale=[0.6, 0.8, 1.0], com_fb=[0.0, 0.5, 1.0])
vx = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
res = []
t0 = time.time()
for vals in itertools.product(*grid.values()):
    p = dict(zip(grid.keys(), vals))
    kp = p.pop("kp_att")
    r, _ = run(vx=vx, n_steps=16, feedback=kp > 0, kp_att=(kp, kp), verbose=False, **p)
    r.update(p, kp_att=kp)
    res.append(r)
    print(json.dumps(r), flush=True)
res.sort(key=lambda r: (not r["fell"], r["dist_x"] - abs(r["lateral_drift"])), reverse=True)
json.dump(dict(vx=vx, results=res, wall=time.time() - t0), open(out.replace(".json", f"_vx{vx}.json"), "w"), indent=1)
print("BEST", res[:3])
