"""Quick look at a PPO policy: velocity tracking, 2 seeds, 8 s."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.bench import PPO, episode
c = PPO(*sys.argv[1:2])
for cmd in [(0, 0, 0), (.3, 0, 0), (.6, 0, 0), (1., 0, 0), (-.3, 0, 0), (0, .3, 0), (0, 0, 1.), (0, 0, -1.)]:
    for s in range(2):
        r = episode(c, cmd, T=8, seed=s)
        print(cmd, "ok " if r["ok"] else "FELL", "vx %.2f vy %.2f wz %.2f foot_up %.3f" % (r["vx"], r["vy"], r["wz"], r["foot_up"]))
