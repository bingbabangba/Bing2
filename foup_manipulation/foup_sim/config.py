"""작업 파라미터 한 곳 모음.

MuJoCo 장면(scene.py), 성공 판정(success.py), Isaac Lab 태스크(isaaclab_task/)가
모두 이 파일의 값을 쓴다. 각 값 옆에 [출처] 또는 [가정]을 적었다.

좌표계: 월드 z 위쪽, 로봇은 원점에서 +x 를 바라보고 시작한다. 단위는 m, kg, s, rad.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FoupSpec:
    """300 mm FOUP 근사 모델.

    [출처] 외형 416(W) x 333(D) x 335(H) mm, 빈 용기 4.2 kg, 웨이퍼 포함 7.3 kg:
        Entegris Spectra FOUP 데이터시트
        https://www.entegris.com/content/dam/product-assets/spectrafoups/datasheet-spectrafoups.pdf
        (데이터시트는 "with wafers" 웨이퍼 수를 밝히지 않음. 300 mm 웨이퍼 1장은
        pi*0.15^2*775e-6 m^3 * 2330 kg/m^3 ~= 0.128 kg 이므로 25장이면 +3.2 kg,
        4.2 + 3.2 = 7.4 kg 으로 데이터시트 값과 거의 맞는다.)
    [가정] 상단 로봇 플랜지·측면 손잡이 치수, 질량 중심, 관성: 규격(SEMI E47.1)이
        유료 문서라 확인하지 못해서 손으로 잡을 수 있는 정도의 값으로 정했다.
    """

    # 외형 포락선 (x: 앞뒤 깊이, y: 좌우 폭, z: 높이)
    depth: float = 0.333          # [출처]
    width: float = 0.416          # [출처]
    height: float = 0.335         # [출처] 상단 플랜지 포함 높이로 해석 [가정]
    mass_loaded: float = 7.3      # [출처]
    mass_empty: float = 4.2       # [출처]
    use_loaded_mass: bool = True

    # 상단 로봇 플랜지 (OHT 그리퍼가 잡는 부분) [가정]
    flange_size: float = 0.20     # 정사각 판 한 변
    flange_thickness: float = 0.012
    flange_neck_height: float = 0.033
    flange_neck_size: float = 0.10

    # 측면 수동 손잡이 (데이터시트상 액세서리) [가정]
    handle_length: float = 0.15   # x 방향 길이
    handle_radius: float = 0.0125
    handle_standoff: float = 0.04  # 몸체 옆면에서 손잡이 중심까지
    handle_z: float = 0.20        # 바닥에서 손잡이 중심 높이

    # 질량 중심: 바닥에서의 높이 [가정] 웨이퍼가 몸체 아래·가운데 쪽에 있음
    com_z: float = 0.14

    friction: float = 0.6         # [가정] 폴리카보네이트-금속 대략치

    @property
    def mass(self) -> float:
        return self.mass_loaded if self.use_loaded_mass else self.mass_empty

    @property
    def body_height(self) -> float:
        """플랜지를 뺀 몸체 상자 높이."""
        return self.height - self.flange_thickness - self.flange_neck_height

    def box_inertia(self) -> tuple[float, float, float]:
        """몸체 상자를 균일 고체로 본 대각 관성 [가정]."""
        m, a, b, c = self.mass, self.depth, self.width, self.body_height
        return (
            m * (b * b + c * c) / 12.0,
            m * (a * a + c * c) / 12.0,
            m * (a * a + b * b) / 12.0,
        )


@dataclass(frozen=True)
class StandSpec:
    """용기를 올려두는 받침대 (로드 포트를 단순화한 상자).

    [출처] 높이 0.90 m: 로드 포트 높이를 공장 바닥에서 약 900 mm 로 적은 특허
        US7445415 (SEMI E15.1 준수 장비 설명). 규격 원문은 확인하지 못함.
    [가정] 상판 크기, 위치.
    """

    top_height: float = 0.90
    top_size_x: float = 0.45
    top_size_y: float = 0.50


@dataclass(frozen=True)
class LayoutSpec:
    """장면 배치 [가정]. 로봇이 집고, 돌아서 걷고, 내려놓는 loco-manipulation 이 되게 함."""

    robot_xy: tuple[float, float] = (0.0, 0.0)
    source_xy: tuple[float, float] = (0.62, 0.0)      # 로봇 정면
    source_yaw: float = 0.0
    target_xy: tuple[float, float] = (0.62, -2.0)     # 오른쪽 2 m
    target_yaw: float = 0.0


@dataclass(frozen=True)
class SuccessSpec:
    """성공·실패 조건. 전부 [가정]이며 연구하면서 조정할 값이다.

    위치 허용오차 15 mm 는 로드 포트의 키네마틱 커플링 핀이 용기를 끌어 맞출 수
    있다고 보는 정도로 잡았다. 실제 포착 범위는 SEMI E57 에서 확인해야 한다.
    """

    pos_tol: float = 0.015               # 목표 중심과 xy 거리
    yaw_tol: float = math.radians(5.0)
    tilt_tol: float = math.radians(3.0)  # 내려놓은 뒤 기울기
    z_tol: float = 0.005                 # 받침대 위에 얹혀 있는지
    lin_vel_tol: float = 0.02
    ang_vel_tol: float = 0.10
    hold_time: float = 0.5               # 위 조건을 연속으로 만족해야 하는 시간
    require_release: bool = True         # 로봇 손이 용기에서 떨어져 있어야 성공

    # 실패 조건
    max_carry_tilt: float = math.radians(20.0)  # 운반 중 기울기 (웨이퍼 미끄럼 우려)
    min_pelvis_height: float = 0.45             # 로봇 넘어짐
    timeout: float = 60.0


@dataclass(frozen=True)
class TaskSpec:
    foup: FoupSpec = field(default_factory=FoupSpec)
    stand: StandSpec = field(default_factory=StandSpec)
    layout: LayoutSpec = field(default_factory=LayoutSpec)
    success: SuccessSpec = field(default_factory=SuccessSpec)

    def foup_rest_z(self) -> float:
        """받침대 위에 놓였을 때 용기 본체 원점(바닥면 중심)의 z."""
        return self.stand.top_height


DEFAULT_TASK = TaskSpec()
