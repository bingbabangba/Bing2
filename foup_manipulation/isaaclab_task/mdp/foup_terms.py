"""FOUP 운반 태스크 전용 관측·보상·종료 항목. (미실행 초안)

성공·실패 조건은 foup_sim/success.py(MuJoCo 에서 검증한 것)를 torch 로 옮긴 것이고
허용오차 값은 foup_sim/config.py 의 SuccessSpec 을 그대로 쓴다.

주의: Isaac Lab 3.x 는 쿼터니언을 xyzw 순서로 쓴다 (MuJoCo 는 wxyz).
Isaac Lab 3.x 의 asset.data 필드는 warp 배열이며 .torch 로 torch 텐서를 얻는다.

MuJoCo 쪽과 다른 점:
- "떨어뜨림"은 바닥 접촉 대신 용기 높이가 받침대 윗면보다 drop_margin 이상 낮아지면으로 판정
- "로봇이 놓았음"은 용기에 붙인 접촉 센서(필터: 로봇)의 힘 크기로 판정
- hold_time 연속 유지는 env 마다 카운터 버퍼(env.extras 에 저장)로 처리
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from foup_sim.config import DEFAULT_TASK

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

SPEC = DEFAULT_TASK.success
TARGET_LOCAL = (*DEFAULT_TASK.layout.target_xy, DEFAULT_TASK.stand.top_height)
TARGET_YAW = DEFAULT_TASK.layout.target_yaw


# ---------- 공통 계산 ----------

def _tilt_yaw_xyzw(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x, y, z, w = q.unbind(-1)
    zz = 1.0 - 2.0 * (x * x + y * y)
    tilt = torch.acos(zz.clamp(-1.0, 1.0))
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return tilt, yaw


def _target_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.scene.env_origins + torch.tensor(TARGET_LOCAL, device=env.device)


def _foup(env: ManagerBasedRLEnv, cfg: SceneEntityCfg):
    d = env.scene[cfg.name].data
    return d.root_pos_w.torch, d.root_quat_w.torch, d.root_lin_vel_w.torch, d.root_ang_vel_w.torch


def _robot_touching(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0) -> torch.Tensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    fm = sensor.data.force_matrix_w  # (N, bodies, filters, 3)
    fm = fm.torch if hasattr(fm, "torch") else fm
    return fm.norm(dim=-1).amax(dim=(1, 2)) > threshold


def placed_mask(env, foup_cfg, sensor_cfg) -> torch.Tensor:
    pos, quat, lv, av = _foup(env, foup_cfg)
    tgt = _target_pos_w(env)
    tilt, yaw = _tilt_yaw_xyzw(quat)
    yaw_err = torch.remainder(yaw - TARGET_YAW + math.pi, 2 * math.pi) - math.pi
    ok = (pos[:, :2] - tgt[:, :2]).norm(dim=-1) <= SPEC.pos_tol
    ok &= yaw_err.abs() <= SPEC.yaw_tol
    ok &= tilt <= SPEC.tilt_tol
    ok &= (pos[:, 2] - tgt[:, 2]).abs() <= SPEC.z_tol
    ok &= (lv.norm(dim=-1) <= SPEC.lin_vel_tol) & (av.norm(dim=-1) <= SPEC.ang_vel_tol)
    if SPEC.require_release:
        ok &= ~_robot_touching(env, sensor_cfg)
    return ok


# ---------- 관측 ----------

def foup_pose_in_robot_frame(env, foup_cfg=SceneEntityCfg("foup"), robot_cfg=SceneEntityCfg("robot")):
    """로봇 골반 기준 용기 위치(3) + 용기 기울기 성분(projected gravity, 3)."""
    from isaaclab.utils.math import quat_apply_inverse

    r = env.scene[robot_cfg.name].data
    pos, quat, _, _ = _foup(env, foup_cfg)
    rel = quat_apply_inverse(r.root_quat_w.torch, pos - r.root_pos_w.torch)
    g = torch.zeros_like(pos)
    g[:, 2] = -1.0
    foup_up = quat_apply_inverse(quat, g)
    return torch.cat([rel, foup_up], dim=-1)


def target_in_robot_frame(env, robot_cfg=SceneEntityCfg("robot")):
    from isaaclab.utils.math import quat_apply_inverse

    r = env.scene[robot_cfg.name].data
    return quat_apply_inverse(r.root_quat_w.torch, _target_pos_w(env) - r.root_pos_w.torch)


def foup_to_target(env, foup_cfg=SceneEntityCfg("foup")):
    pos, quat, _, _ = _foup(env, foup_cfg)
    _, yaw = _tilt_yaw_xyzw(quat)
    d = _target_pos_w(env) - pos
    return torch.cat([d, torch.sin(TARGET_YAW - yaw)[:, None], torch.cos(TARGET_YAW - yaw)[:, None]], dim=-1)


# ---------- 보상 ----------

def foup_target_distance_tanh(env, std: float, foup_cfg=SceneEntityCfg("foup")):
    pos, _, _, _ = _foup(env, foup_cfg)
    return 1.0 - torch.tanh((pos - _target_pos_w(env)).norm(dim=-1) / std)


def robot_foup_distance_tanh(env, std: float, foup_cfg=SceneEntityCfg("foup"), robot_cfg=SceneEntityCfg("robot")):
    """초반 탐색용: 로봇이 용기에 다가가도록."""
    pos, _, _, _ = _foup(env, foup_cfg)
    r = env.scene[robot_cfg.name].data.root_pos_w.torch
    return 1.0 - torch.tanh((pos[:, :2] - r[:, :2]).norm(dim=-1) / std)


def foup_lifted(env, min_clearance: float = 0.03, foup_cfg=SceneEntityCfg("foup")):
    pos, _, _, _ = _foup(env, foup_cfg)
    return (pos[:, 2] > DEFAULT_TASK.stand.top_height + min_clearance).float()


def foup_tilt_l2(env, foup_cfg=SceneEntityCfg("foup")):
    _, quat, _, _ = _foup(env, foup_cfg)
    tilt, _ = _tilt_yaw_xyzw(quat)
    return tilt.square()


def foup_placed(env, foup_cfg=SceneEntityCfg("foup"), sensor_cfg=SceneEntityCfg("foup_contact")):
    return placed_mask(env, foup_cfg, sensor_cfg).float()


# ---------- 종료 ----------

def foup_success(env, foup_cfg=SceneEntityCfg("foup"), sensor_cfg=SceneEntityCfg("foup_contact")):
    """placed 조건을 hold_time 동안 연속 만족하면 True."""
    key = "_foup_hold_steps"
    buf = env.extras.get(key)
    if buf is None or buf.shape[0] != env.num_envs:
        buf = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    ok = placed_mask(env, foup_cfg, sensor_cfg)
    buf = torch.where(ok, buf + 1, torch.zeros_like(buf))
    buf[env.episode_length_buf <= 1] = 0  # 리셋 직후 초기화
    env.extras[key] = buf
    return buf * env.step_dt >= SPEC.hold_time


def foup_dropped(env, drop_margin: float = 0.15, foup_cfg=SceneEntityCfg("foup")):
    pos, _, _, _ = _foup(env, foup_cfg)
    return pos[:, 2] < DEFAULT_TASK.stand.top_height - drop_margin


def foup_tilted(env, foup_cfg=SceneEntityCfg("foup")):
    _, quat, _, _ = _foup(env, foup_cfg)
    tilt, _ = _tilt_yaw_xyzw(quat)
    return tilt > SPEC.max_carry_tilt


__all__ = [
    "foup_pose_in_robot_frame", "target_in_robot_frame", "foup_to_target",
    "foup_target_distance_tanh", "robot_foup_distance_tanh", "foup_lifted", "foup_tilt_l2", "foup_placed",
    "foup_success", "foup_dropped", "foup_tilted",
]
