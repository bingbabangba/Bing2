"""One-minute check that a policy follows every kind of command. python common/quick_track.py finetuned"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common import bench as B
c = dict(official=B.Official, finetuned=B.Finetuned, ppo=B.PPO)[sys.argv[1]]()
for cmd in [(0, 0, 0), (.3, 0, 0), (.8, 0, 0), (-.3, 0, 0), (0, .3, 0), (0, -.2, 0), (0, 0, .8), (0, 0, -.8), (.5, 0, .5)]:
    print(cmd, B.many(c, cmd, 2, latency=.03, T=8.), flush=True)
