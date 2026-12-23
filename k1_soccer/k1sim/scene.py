"""K1 + 공 + 골대 장면을 MjSpec으로 만든다.

규격 (RoboCup Humanoid League 2024 규칙, KidSize):
- 골대 기둥 간격 2.6 m, 크로스바 아래 1.2 m.
- 공은 "FIFA size 1". 규칙에 지름·무게가 없어 지름 0.15 m, 0.22 kg 으로 가정한다.
"""
from dataclasses import dataclass
import mujoco
from .robot import ASSET_XML

BALL_R = 0.075
BALL_MASS = 0.22
GOAL_HALF_W = 1.3
GOAL_H = 1.2


@dataclass
class SceneCfg:
    goal_x: float = 3.23      # 공(키킹 지점 x=0.23)에서 3 m 앞
    ball_x: float = 0.23
    ball_y: float = -0.10     # 오른발 앞


def build(cfg: SceneCfg = SceneCfg()):
    spec = mujoco.MjSpec.from_file(str(ASSET_XML))
    ball = spec.worldbody.add_body(name="ball", pos=[cfg.ball_x, cfg.ball_y, BALL_R])
    ball.add_freejoint(name="ball")
    ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0],
                  mass=BALL_MASS, condim=6, friction=[0.4, 0.01, 0.001],
                  rgba=[1, 0.55, 0.1, 1])
    for side in (-1, 1):  # 시각용 골대 기둥 (충돌 없음)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                pos=[cfg.goal_x, side * GOAL_HALF_W, GOAL_H / 2],
                                size=[0.05, GOAL_H / 2, 0], contype=0, conaffinity=0,
                                rgba=[1, 1, 1, 1])
    return spec.compile()
