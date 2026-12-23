"""Isaac Lab 환경 설정: G1 + FOUP + 받침대 2개. (미실행 초안, Isaac Lab v3.1.0 API 기준)

치수·질량·배치·허용오차는 foup_sim/config.py 와 같은 값을 쓴다.
MuJoCo 장면과 다른 점:
- 용기 손잡이·상단 플랜지는 넣지 않고 상자 하나로 단순화했다 (TODO: MJCF -> USD 변환으로 교체)
- 로봇은 Isaac Lab 의 G1_CFG (손가락 3개 손 포함 G1, Isaac Nucleus USD) 를 쓴다.
  MuJoCo 쪽 Menagerie g1_with_hands 와 관절 이름·개수가 다르다.
"""

from __future__ import annotations

from isaaclab_isaacsim.sim.spawners.materials import PhysxRigidBodyMaterialCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_assets.robots.unitree import G1_CFG  # isort: skip

from foup_sim.config import DEFAULT_TASK

from . import mdp

T = DEFAULT_TASK
F = T.foup
IDENTITY_XYZW = (0.0, 0.0, 0.0, 1.0)  # Isaac Lab 3.x 쿼터니언 순서


def _stand_cfg(name: str, xy, color) -> RigidObjectCfg:
    h = T.stand.top_height
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.CuboidCfg(
            size=(T.stand.top_size_x, T.stand.top_size_y, h),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(xy[0], xy[1], h / 2), rot=IDENTITY_XYZW),
    )


@configclass
class FoupSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = G1_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 용기 원점이 상자 중심이므로 z 를 반 높이만큼 올린다 (MuJoCo 쪽은 바닥면 중심이 원점).
    foup: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Foup",
        spawn=sim_utils.CuboidCfg(
            size=(F.depth, F.width, F.body_height),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            mass_props=sim_utils.MassCfg(mass=F.mass),
            physics_material=PhysxRigidBodyMaterialCfg(static_friction=F.friction, dynamic_friction=F.friction),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.8), opacity=0.6),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(T.layout.source_xy[0], T.layout.source_xy[1], T.stand.top_height + F.body_height / 2),
            rot=IDENTITY_XYZW,
        ),
    )

    source_stand: RigidObjectCfg = _stand_cfg("SourceStand", T.layout.source_xy, (0.3, 0.5, 0.8))
    target_stand: RigidObjectCfg = _stand_cfg("TargetStand", T.layout.target_xy, (0.3, 0.75, 0.4))

    # 용기와 로봇 사이 접촉만 걸러 보는 센서 ("놓았는지" 판정용)
    foup_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Foup",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"],
        history_length=1,
    )
    robot_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)

    ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)
        # 태스크 관측 (특권 정보: 실제 로봇에서는 인식 모듈이 대신해야 함)
        foup_pose = ObsTerm(func=mdp.foup_pose_in_robot_frame)
        target = ObsTerm(func=mdp.target_in_robot_frame)
        foup_to_target = ObsTerm(func=mdp.foup_to_target)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_robot_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
            "velocity_range": {},
        },
    )
    # 용기 시작 위치를 받침대 위에서 조금씩 흔든다 (연구 질문: 놓인 위치 오차에 대한 강건성)
    reset_foup = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("foup"),
            "pose_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "yaw": (-0.1, 0.1)},
            "velocity_range": {},
        },
    )


@configclass
class RewardsCfg:
    # 보상 가중치는 출발점일 뿐 조정되지 않은 값 [가정]
    alive = RewTerm(func=mdp.is_alive, weight=0.5)
    approach = RewTerm(func=mdp.robot_foup_distance_tanh, weight=0.5, params={"std": 0.5})
    lifted = RewTerm(func=mdp.foup_lifted, weight=1.0)
    to_target = RewTerm(func=mdp.foup_target_distance_tanh, weight=2.0, params={"std": 0.5})
    placed = RewTerm(func=mdp.foup_placed, weight=10.0)
    foup_tilt = RewTerm(func=mdp.foup_tilt_l2, weight=-2.0)
    base_flat = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    terminated = RewTerm(func=mdp.is_terminated, weight=-50.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.foup_success)
    dropped = DoneTerm(func=mdp.foup_dropped)
    tilted = DoneTerm(func=mdp.foup_tilted)
    robot_fell = DoneTerm(
        func=mdp.root_height_below_minimum, params={"minimum_height": T.success.min_pelvis_height}
    )


@configclass
class FoupCarryG1EnvCfg(ManagerBasedRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=4)
    decimation: int = 4  # 정책 50 Hz
    episode_length_s: float = T.success.timeout
    scene: FoupSceneCfg = FoupSceneCfg(num_envs=1024, env_spacing=5.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.viewer.eye = (3.0, 2.0, 2.5)
        self.viewer.lookat = (0.6, -1.0, 0.8)
        self.scene.foup_contact.update_period = self.sim.dt
        self.scene.robot_contact.update_period = self.sim.dt
