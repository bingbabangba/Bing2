"""booster_deploy task: Booster's k1_walk policy fine-tuned for command delay and low trunk sway (Exp5).

Same network, observations, gains and speed limits as k1_walk; only the weights differ.
Install (from the k1_walk folder; BD = your booster_deploy checkout):
  mkdir -p $BD/tasks/k1_walk_ft
  cp deploy/k1_walk_ft_task.py         $BD/tasks/k1_walk_ft/__init__.py
  cp exp5_finetune/runs/main/policy.pt $BD/tasks/k1_walk_ft/policy.pt
Run robot: python autowalk.py --task k1_walk_ft ...   (sim only so far: harness first)
"""
import os

from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task
from tasks.locomotion.robots.k1 import K1WalkControllerCfg


@configclass
class K1WalkFTTaskCfg(K1WalkControllerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.policy.checkpoint_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policy.pt")


register_task("k1_walk_ft", K1WalkFTTaskCfg())
