"""booster_deploy task for the CPU-trained PPO policy (Exp4).

Install (from the k1_walk folder; BD = your booster_deploy checkout):
  mkdir -p $BD/tasks/k1_ppo_cpu
  cp deploy/k1_ppo_cpu_task.py        $BD/tasks/k1_ppo_cpu/__init__.py
  cp exp4_ppo_cpu/runs/delay60/policy.pt $BD/tasks/k1_ppo_cpu/policy.pt
     (trained with 0-60 ms latency; runs/main is the earlier 0-20 ms policy, same inputs)
Keep it at 0.5 m/s or below: at 1.0 m/s the knee briefly leaves the motor envelope in simulation.
Run sim2sim: python scripts/deploy.py --task k1_ppo_cpu --mujoco
Run robot  : python scripts/deploy.py --task k1_ppo_cpu --exit-mode damping

Observation (47) must match exp4_ppo_cpu/k1_vec_env.py exactly:
  ang_vel_b*0.25 (3), projected_gravity (3), cmd*[2,2,0.25] (3),
  leg_q - default (12), leg_dq*0.05 (12), last_action (12), sin/cos(gait phase) (2)
Action (12 leg joints, MJCF order 10..21): target = default + 0.25*a
"""
from __future__ import annotations

import os
import numpy as np
import torch

from booster_deploy.controllers.base_controller import BaseController, Policy
from booster_deploy.controllers.controller_cfg import ControllerCfg, PolicyCfg, PrepareStateCfg, VelocityCommandCfg
from booster_deploy.robots.k1 import K1_CFG
from booster_deploy.utils.isaaclab import math as lab_math
from booster_deploy.utils.isaaclab.configclass import configclass
from booster_deploy.utils.registry import register_task

DEFAULT = [0, 0, 0.2, -1.25, 0, -0.5, 0.2, 1.25, 0, 0.5,
           -0.15, 0, 0, 0.3, -0.15, 0, -0.15, 0, 0, 0.3, -0.15, 0]
LEG = list(range(10, 22))


class K1PPOPolicy(Policy):
    def __init__(self, cfg, controller: BaseController):
        super().__init__(cfg, controller)
        self.cfg = cfg
        self.robot = controller.robot
        path = cfg.checkpoint_path
        if not os.path.isabs(path):
            path = os.path.join(self.task_path, path)
        self.model = torch.jit.load(path, map_location="cpu")
        self.default = torch.tensor(DEFAULT, dtype=torch.float32)
        self.leg = torch.tensor(LEG)
        self.reset()

    def reset(self):
        self.last_action = torch.zeros(12)
        self.phase = 0.0

    def inference(self) -> torch.Tensor:
        d = self.robot.data
        g = lab_math.quat_apply_inverse(d.root_quat_w, torch.tensor([0.0, 0.0, -1.0]))
        if self.cfg.enable_safety_fallback and g[2] > -0.5:
            print("Falling detected -> stop")
            self.controller.stop()
        c = self.controller.vel_command
        cmd = torch.tensor([c.lin_vel_x, c.lin_vel_y, c.ang_vel_yaw], dtype=torch.float32)
        ph = 2 * np.pi * self.phase
        obs = torch.cat([
            d.root_ang_vel_b * 0.25, g, cmd * torch.tensor([2.0, 2.0, 0.25]),
            d.joint_pos[self.leg] - self.default[self.leg], d.joint_vel[self.leg] * 0.05,
            self.last_action, torch.tensor([np.sin(ph), np.cos(ph)], dtype=torch.float32)])
        with torch.no_grad():
            a = self.model(obs[None])[0].clamp(-10, 10)
        self.last_action = a.clone()
        self.phase = (self.phase + self.controller.cfg.policy_dt / self.cfg.gait_period) % 1.0
        tgt = self.default.clone()
        tgt[self.leg] += 0.25 * a
        return tgt


@configclass
class K1PPOPolicyCfg(PolicyCfg):
    constructor = K1PPOPolicy
    checkpoint_path: str = "policy.pt"
    gait_period: float = 0.6


@configclass
class K1PPOControllerCfg(ControllerCfg):
    policy_dt: float = 0.02
    robot = K1_CFG.replace(  # type: ignore
        default_joint_pos=DEFAULT,
        joint_stiffness=[4, 4, 20, 20, 20, 20, 20, 20, 20, 20,
                         100, 100, 100, 100, 65, 65, 100, 100, 100, 100, 65, 65],
        joint_damping=[1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 1, 1],
        effort_limit=[6, 6, 14, 14, 14, 14, 14, 14, 14, 14,
                      30, 20, 15, 35, 24, 15, 30, 20, 15, 35, 24, 15],
        prepare_mode="standing",
        # interpolate (1 s) straight to the policy's default pose before the policy starts
        prepare_state=PrepareStateCfg(stiffness=K1_CFG.prepare_state.stiffness,
                                      damping=K1_CFG.prepare_state.damping,
                                      joint_pos=DEFAULT),
    )
    vel_command: VelocityCommandCfg = VelocityCommandCfg(vx_forward_max=1.0, vx_backward_max=0.4, vy_max=0.3, vyaw_max=1.0)
    policy: K1PPOPolicyCfg = K1PPOPolicyCfg()


cfg = K1PPOControllerCfg()
cfg.mujoco.decimation = 4  # 200 Hz physics, same as training
cfg.__post_init__()
register_task("k1_ppo_cpu", cfg)
