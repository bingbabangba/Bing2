"""K1 상수. 값은 BoosterRobotics/booster_deploy 의 K1 설정에서 가져왔다.

- 관절 순서, 토크 한계: booster_deploy/robots/k1.py (K1_CFG)
- 기본 자세: tasks/locomotion/robots/k1 (걷기 정책의 default_joint_pos)
- PD 게인: K1_CFG.prepare_state (서 있기 준비 자세용, 걷기 정책 게인보다 높음)
"""
import pathlib
import numpy as np

ASSET_XML = (pathlib.Path(__file__).resolve().parents[1]
             / "assets" / "booster_assets" / "robots" / "K1" / "K1_22dof.xml")

JOINTS = [
    "aahead_yaw_joint", "aahead_pitch_joint",
    "aaleft_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_elbow_pitch_joint", "left_elbow_yaw_joint",
    "aaright_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_elbow_pitch_joint", "right_elbow_yaw_joint",
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_pitch_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_pitch_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
IDX = {n: i for i, n in enumerate(JOINTS)}

KP = np.array([40, 40, 40, 50, 20, 20, 40, 50, 20, 20,
               350, 350, 180, 350, 250, 250, 350, 350, 180, 350, 250, 250.])
KD = np.array([1.5, 1.5, .5, 1.5, .2, .2, .5, 1.5, .2, .2,
               7.5, 7.5, 3, 5.5, 5, 5, 7.5, 7.5, 3, 5.5, 5, 5])
Q0 = np.array([0, 0, 0.2, -1.25, 0, -0.5, 0.2, 1.25, 0, 0.5,
               -0.15, 0, 0, 0.3, -0.15, 0, -0.15, 0, 0, 0.3, -0.15, 0])
TAU_LIM = np.array([6, 6, 14, 14, 14, 14, 14, 14, 14, 14,
                    30, 35, 20, 40, 20, 20, 30, 35, 20, 40, 20, 20.])


def pd_torque(q_target, q, qd):
    return np.clip(KP * (q_target - q) - KD * qd, -TAU_LIM, TAU_LIM)
