"""보행 코스(평지, 계단, 장애물)를 MjSpec에 상자 geom으로 추가한다.

모든 지형 geom은 group 0에 둔다. 로봇 geom은 group 2(시각)와 3(충돌)이므로
높이 스캔 광선은 group 0만 보게 해서 로봇 몸을 무시한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

TERRAIN_GROUP = 0
TERRAIN_TYPES = ("flat", "stairs", "obstacles")


@dataclass
class TerrainConfig:
    kind: str = "stairs"
    start_x: float = 1.5  # 로봇(원점)에서 코스 시작까지 거리 [m]
    # 계단
    num_steps: int = 6
    step_height: float = 0.10  # [m]
    step_depth: float = 0.30  # [m]
    top_length: float = 1.5  # 계단 위 평지 길이 [m]
    # 장애물
    num_obstacles: int = 5
    obstacle_height: tuple[float, float] = (0.05, 0.12)  # 최소·최대 [m]
    obstacle_depth: float = 0.10  # 진행 방향 두께 [m]
    obstacle_spacing: tuple[float, float] = (0.8, 1.2)  # 장애물 간격 [m]
    width: float = 2.0  # 코스 폭 [m]
    goal_margin: float = 1.0  # 마지막 구조물 뒤 이만큼 지나면 성공 [m]
    seed: int = 0
    extra: dict = field(default_factory=dict)


def _box(body: mujoco.MjsBody, name: str, center, half, rgba) -> None:
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=list(center),
        size=list(half),
        rgba=list(rgba),
        group=TERRAIN_GROUP,
        friction=[1.0, 0.005, 0.0001],
    )


def build_terrain(spec: mujoco.MjSpec, cfg: TerrainConfig) -> float:
    """지형을 spec에 추가하고 성공 판정용 목표 x 좌표를 돌려준다."""
    if cfg.kind not in TERRAIN_TYPES:
        raise ValueError(f"알 수 없는 지형 '{cfg.kind}'. 가능: {TERRAIN_TYPES}")

    world = spec.worldbody
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        rgba=[0.25, 0.35, 0.45, 1],
        group=TERRAIN_GROUP,
    )
    world.add_light(pos=[1, 0, 3.5], dir=[0, 0, -1])

    hw = cfg.width / 2
    x = cfg.start_x

    if cfg.kind == "flat":
        return cfg.start_x + 3.0

    if cfg.kind == "stairs":
        # 계단 i는 바닥부터 (i+1)*h 높이의 상자. 윗면이 계단 디딤면이 된다.
        for i in range(cfg.num_steps):
            h = (i + 1) * cfg.step_height
            depth = cfg.step_depth if i < cfg.num_steps - 1 else cfg.top_length
            _box(
                world,
                f"step_{i}",
                (x + depth / 2, 0.0, h / 2),
                (depth / 2, hw, h / 2),
                (0.55, 0.5, 0.45, 1),
            )
            x += depth
        return x - cfg.top_length / 2  # 꼭대기 평지 중간에 도달하면 성공

    # obstacles: 진행 방향을 가로지르는 낮은 턱들
    rng = np.random.default_rng(cfg.seed)
    for i in range(cfg.num_obstacles):
        h = rng.uniform(*cfg.obstacle_height)
        _box(
            world,
            f"obstacle_{i}",
            (x + cfg.obstacle_depth / 2, 0.0, h / 2),
            (cfg.obstacle_depth / 2, hw, h / 2),
            (0.7, 0.4, 0.3, 1),
        )
        x += cfg.obstacle_depth + rng.uniform(*cfg.obstacle_spacing)
    return x + cfg.goal_margin
