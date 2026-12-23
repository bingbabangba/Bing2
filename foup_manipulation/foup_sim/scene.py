"""MuJoCo 장면 생성: Unitree G1(손 포함) + FOUP + 받침대 2개.

G1 모델은 scripts/fetch_assets.sh 로 받은 MuJoCo Menagerie 의 unitree_g1/g1_with_hands.xml
을 그대로 쓰고, 나머지는 config.py 값으로 MjSpec 에서 만든다. 그래서 용기 치수나
받침대 높이를 바꾸면 XML 을 손으로 고치지 않아도 장면이 따라 바뀐다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .config import DEFAULT_TASK, TaskSpec

PKG_ROOT = Path(__file__).resolve().parents[1]
G1_XML = PKG_ROOT / "third_party" / "mujoco_menagerie" / "unitree_g1" / "g1_with_hands.xml"

FOUP_BODY = "foup"
SOURCE_STAND = "source_stand"
TARGET_STAND = "target_stand"
TARGET_SITE = "target_site"
ROBOT_ROOT = "pelvis"
CARRIER_BODY = "carrier"
CARRIER_WELD = "carrier_weld"


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _add_foup(world: mujoco.MjsBody, task: TaskSpec) -> None:
    f = task.foup
    lay = task.layout
    body = world.add_body(
        name=FOUP_BODY,
        pos=[lay.source_xy[0], lay.source_xy[1], task.foup_rest_z()],
        quat=_yaw_quat(lay.source_yaw),
    )
    body.add_freejoint(name="foup_freejoint")
    body.explicitinertial = True
    body.mass = f.mass
    body.ipos = [0.0, 0.0, f.com_z]
    body.inertia = list(f.box_inertia())

    shell = [0.85, 0.85, 0.80, 0.55]  # 반투명 폴리카보네이트 느낌
    dark = [0.25, 0.25, 0.3, 1.0]
    common = dict(friction=[f.friction, 0.005, 0.0001], condim=4, density=0)
    bh = f.body_height
    body.add_geom(
        name="foup_shell", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[f.depth / 2, f.width / 2, bh / 2], pos=[0, 0, bh / 2], rgba=shell, **common,
    )
    body.add_geom(
        name="foup_neck", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[f.flange_neck_size / 2] * 2 + [f.flange_neck_height / 2],
        pos=[0, 0, bh + f.flange_neck_height / 2], rgba=dark, **common,
    )
    body.add_geom(
        name="foup_flange", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[f.flange_size / 2, f.flange_size / 2, f.flange_thickness / 2],
        pos=[0, 0, bh + f.flange_neck_height + f.flange_thickness / 2], rgba=dark, **common,
    )
    for side, sign in (("left", 1.0), ("right", -1.0)):
        y = sign * (f.width / 2 + f.handle_standoff)
        body.add_geom(
            name=f"foup_handle_{side}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[f.handle_radius, f.handle_length / 2, 0],
            pos=[0, y, f.handle_z], quat=[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0],
            rgba=dark, **common,
        )
        # 손잡이와 몸체를 잇는 받침 두 개
        for i, x in enumerate((-f.handle_length / 2, f.handle_length / 2)):
            body.add_geom(
                name=f"foup_handle_{side}_post{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.008, f.handle_standoff / 2, 0.008],
                pos=[x, sign * (f.width / 2 + f.handle_standoff / 2), f.handle_z],
                rgba=dark, **common,
            )
        body.add_site(name=f"foup_handle_{side}_site", pos=[0, y, f.handle_z], size=[0.015, 0, 0])
    body.add_site(name="foup_com", pos=[0, 0, f.com_z], size=[0.01, 0, 0])


def _add_stand(world: mujoco.MjsBody, name: str, xy, yaw: float, task: TaskSpec, rgba) -> mujoco.MjsBody:
    s = task.stand
    h = s.top_height
    body = world.add_body(name=name, pos=[xy[0], xy[1], 0.0], quat=_yaw_quat(yaw))
    # 상판(얇은 판) + 기둥. 상판 윗면이 정확히 top_height 가 되게 한다.
    body.add_geom(
        name=f"{name}_top", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[s.top_size_x / 2, s.top_size_y / 2, 0.02], pos=[0, 0, h - 0.02], rgba=rgba,
        friction=[0.8, 0.005, 0.0001],
    )
    body.add_geom(
        name=f"{name}_column", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.08, 0.08, (h - 0.04) / 2], pos=[0, 0, (h - 0.04) / 2], rgba=[0.4, 0.4, 0.45, 1],
    )
    return body


def build_spec(
    task: TaskSpec = DEFAULT_TASK, g1_xml: Path = G1_XML, with_carrier: bool = False
) -> tuple[mujoco.MjSpec, np.ndarray]:
    """MjSpec 과 로봇 서 있는 자세(qpos, 로봇 부분만)를 돌려준다.

    with_carrier=True 이면 용기를 옮겨 주는 보이지 않는 mocap 몸체와 weld 구속을 추가한다.
    로봇 제어기 없이 장면·접촉·성공 조건만 검증할 때 쓰는 것으로, 학습 태스크에는 넣지 않는다.
    """
    if not g1_xml.exists():
        raise FileNotFoundError(
            f"G1 모델이 없습니다: {g1_xml}\n먼저 foup_manipulation/scripts/fetch_assets.sh 를 실행하세요."
        )
    spec = mujoco.MjSpec.from_file(str(g1_xml))
    spec.modelname = "g1_foup_carry"

    # Menagerie 'stand' 키프레임을 꺼내 두고 지운다 (용기 freejoint 가 붙으면 길이가 안 맞음).
    stand_key = next(k for k in spec.keys if k.name == "stand")
    robot_qpos = np.array(stand_key.qpos, dtype=float)
    robot_qpos[0:2] = task.layout.robot_xy
    for k in list(spec.keys):
        spec.delete(k)

    spec.option.timestep = 0.002
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    world = spec.worldbody

    # 바닥, 조명
    tex = spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=300, height=300,
    )
    mat = spec.add_material(name="grid", texrepeat=[5, 5], texuniform=True, reflectance=0.1)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid")
    world.add_light(pos=[1, -1, 3.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)

    lay = task.layout
    _add_stand(world, SOURCE_STAND, lay.source_xy, lay.source_yaw, task, [0.3, 0.5, 0.8, 1])
    tgt = _add_stand(world, TARGET_STAND, lay.target_xy, lay.target_yaw, task, [0.3, 0.75, 0.4, 1])
    tgt.add_site(
        name=TARGET_SITE, pos=[0, 0, task.stand.top_height], size=[0.02, 0, 0],
        rgba=[1, 0.2, 0.2, 1],
    )
    # 목표 위치 표시용 얇은 테두리 (충돌 없음)
    f = task.foup
    tgt.add_geom(
        name="target_outline", type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[f.depth / 2, f.width / 2, 0.0005], pos=[0, 0, task.stand.top_height + 0.0005],
        rgba=[1, 0.3, 0.3, 0.35], contype=0, conaffinity=0, group=1,
    )

    _add_foup(world, task)

    if with_carrier:
        carrier = world.add_body(
            name=CARRIER_BODY, mocap=True,
            pos=[lay.source_xy[0], lay.source_xy[1], task.foup_rest_z()], quat=_yaw_quat(lay.source_yaw),
        )
        carrier.add_site(name="carrier_site", size=[0.01, 0, 0], rgba=[1, 1, 0, 0.5])
        spec.add_equality(
            name=CARRIER_WELD, type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
            name1=CARRIER_BODY, name2=FOUP_BODY, active=False,
            data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
        )
    return spec, robot_qpos


@dataclass
class FoupScene:
    model: mujoco.MjModel
    data: mujoco.MjData
    task: TaskSpec
    robot_qpos0: np.ndarray

    # 자주 쓰는 인덱스
    foup_body: int = -1
    foup_qadr: int = -1
    foup_dadr: int = -1
    pelvis_body: int = -1
    target_site: int = -1
    floor_geom: int = -1

    def __post_init__(self):
        m = self.model
        self.foup_body = m.body(FOUP_BODY).id
        jnt = m.joint("foup_freejoint")
        self.foup_qadr = jnt.qposadr[0]
        self.foup_dadr = jnt.dofadr[0]
        self.pelvis_body = m.body(ROBOT_ROOT).id
        self.target_site = m.site(TARGET_SITE).id
        self.floor_geom = m.geom("floor").id
        self.foup_geoms = {i for i in range(m.ngeom) if m.geom_bodyid[i] == self.foup_body}
        robot_root = self.pelvis_body
        self.robot_geoms = {
            i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]] == robot_root
        }

    def reset(self) -> None:
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        n = len(self.robot_qpos0)
        d.qpos[:n] = self.robot_qpos0
        # 로봇 관절 액추에이터 목표를 서 있는 자세로
        for a in range(m.nu):
            j = m.actuator_trnid[a, 0]
            d.ctrl[a] = d.qpos[m.jnt_qposadr[j]]
        lay = self.task.layout
        self.set_foup_pose(
            [lay.source_xy[0], lay.source_xy[1], self.task.foup_rest_z()], _yaw_quat(lay.source_yaw)
        )
        mujoco.mj_forward(m, d)

    def set_foup_pose(self, pos, quat, linvel=(0, 0, 0), angvel=(0, 0, 0)) -> None:
        a = self.foup_qadr
        self.data.qpos[a:a + 3] = pos
        self.data.qpos[a + 3:a + 7] = quat
        v = self.foup_dadr
        self.data.qvel[v:v + 3] = linvel
        self.data.qvel[v + 3:v + 6] = angvel


def build_scene(task: TaskSpec = DEFAULT_TASK, with_carrier: bool = False) -> FoupScene:
    spec, robot_qpos = build_spec(task, with_carrier=with_carrier)
    model = spec.compile()
    data = mujoco.MjData(model)
    scene = FoupScene(model, data, task, robot_qpos)
    scene.reset()
    return scene
