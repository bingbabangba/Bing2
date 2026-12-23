"""오른발 킥 동작: 키프레임 + 부드러운 보간 + 관절 PD.

단계: 왼발로 체중 옮기기(lean) -> 오른발 들기(lift) -> 차기(swing) -> 되돌리기(recover) -> 기본 자세.
lean 자세는 공이 오기 전에 미리 잡아 두고, 트리거가 오면 lift부터 시작한다.
"""
from dataclasses import dataclass, asdict
import json
import pathlib
import numpy as np
from .robot import Q0, IDX

PARAM_FILE = pathlib.Path(__file__).resolve().parents[1] / "results" / "kick_params.json"


@dataclass
class KickParams:
    lean_roll: float = -0.195     # 엉덩이/발목 roll (음수 = 왼발 쪽으로 체중 이동)
    swing_hip: float = -1.048     # 차는 순간 오른쪽 엉덩이 pitch 오프셋
    swing_knee: float = 0.157     # 차는 순간 오른쪽 무릎 오프셋
    t_swing: float = 0.192        # 들기 끝 -> 차기 끝 시간 (s)
    t_return: float = 0.351       # 되돌리기 시간 (s)
    support_pitch: float = 0.033  # 지지발 엉덩이 pitch 보정
    t_lean: float = 0.5
    t_lift: float = 0.3
    # 몸통 기울기(IMU) 피드백: 지지발 발목/엉덩이에 더하는 보정 (rad per rad, rad per rad/s)
    bal_pitch_p: float = 0.0
    bal_pitch_d: float = 0.0
    bal_roll_p: float = 0.0
    bal_roll_d: float = 0.0

    def save(self, path=PARAM_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path=PARAM_FILE):
        if pathlib.Path(path).exists():
            return cls(**json.loads(pathlib.Path(path).read_text()))
        return cls()


def _pose(**offsets):
    q = Q0.copy()
    for k, v in offsets.items():
        q[IDX[k + "_joint"]] += v
    return q


class KickMotion:
    def __init__(self, p: KickParams):
        r, sp = p.lean_roll, p.support_pitch
        lean = dict(left_hip_roll=r, right_hip_roll=r, left_ankle_roll=-r,
                    right_ankle_roll=-r, left_hip_pitch=sp, left_ankle_pitch=-sp)
        self.lean_pose = _pose(**lean)
        lift = _pose(**lean, right_hip_pitch=0.1, right_knee_pitch=1.2, right_ankle_pitch=-0.4)
        swing = _pose(**lean, right_hip_pitch=p.swing_hip, right_knee_pitch=p.swing_knee,
                      right_ankle_pitch=-0.1)
        recover = _pose(**lean, right_hip_pitch=-0.15, right_knee_pitch=0.6, right_ankle_pitch=-0.3)
        self.p = p
        # 트리거 시각을 0으로 둔 키프레임
        t1 = p.t_lift
        t2 = t1 + p.t_swing
        t3 = t2 + 0.3
        t4 = t3 + p.t_return
        self.frames = [(0.0, self.lean_pose), (t1, lift), (t2, swing), (t3, recover), (t4, Q0)]
        self.duration = t4

    @staticmethod
    def _interp(frames, t):
        for (t0, a), (t1, b) in zip(frames, frames[1:]):
            if t < t1:
                s = (t - t0) / (t1 - t0)
                s = s * s * (3 - 2 * s)
                return a + (b - a) * s
        return frames[-1][1]

    def target(self, t_since_start, t_since_trigger=None):
        """t_since_start: 에피소드 시작부터, t_since_trigger: 킥 트리거부터 (None=아직)."""
        if t_since_trigger is None:
            return self._interp([(0.0, Q0), (self.p.t_lean, self.lean_pose)], t_since_start)
        return self._interp(self.frames, t_since_trigger)


def trunk_tilt(d):
    """몸통의 (roll, pitch, roll 속도, pitch 속도). 자유 관절 qpos[3:7]=wxyz, qvel[3:6]=몸통 좌표 각속도."""
    w, x, y, z = d.qpos[3:7]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return roll, pitch, d.qvel[3], d.qvel[4]


def balance_offset(p: KickParams, d, kicking: bool):
    """지지발(왼발) 발목 pitch/roll 과 엉덩이 roll 에 더할 보정. 차지 않을 때는 양발 모두."""
    roll, pitch, wr, wp = trunk_tilt(d)
    dp = p.bal_pitch_p * pitch + p.bal_pitch_d * wp
    dr = p.bal_roll_p * roll + p.bal_roll_d * wr
    off = np.zeros(len(Q0))
    legs = ["left"] if kicking else ["left", "right"]
    for leg in legs:
        off[IDX[f"{leg}_ankle_pitch_joint"]] += dp
        off[IDX[f"{leg}_ankle_roll_joint"]] += dr
        off[IDX[f"{leg}_hip_roll_joint"]] += dr
    return off
