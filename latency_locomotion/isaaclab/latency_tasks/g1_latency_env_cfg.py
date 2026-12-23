"""Isaac Lab의 G1 험지 보행 작업에 지연 높이 스캔을 끼운 설정.

⚠ 미검증 초안 (Isaac Lab 2.x 모듈 경로 기준). 처음 실행할 때 오류가 나면 메시지를 공유해 주세요.

지연 조건은 환경 변수로 정한다 (Hydra 덮어쓰기보다 확실하게 동작하도록):
    LATENCY_MS="0,100"        학습/평가 지연 범위 [ms] (한 값이면 고정, 예: "80")
    PERCEPTION_HZ="10,30,50"  인식 주기 후보 [Hz]
"""

from __future__ import annotations

import os

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import (
    G1RoughEnvCfg,
    G1RoughEnvCfg_PLAY,
)

from .delayed_height_scan import DelayedHeightScan


def _floats(name: str, default: str) -> tuple[float, ...]:
    return tuple(float(x) for x in os.environ.get(name, default).split(",") if x.strip())


def _apply_latency(cfg) -> None:
    if cfg.scene.height_scanner is None:
        raise RuntimeError("이 Isaac Lab 버전의 G1 설정에 height_scanner가 없습니다. 설정을 확인해야 합니다.")
    lat = _floats("LATENCY_MS", "0")
    if len(lat) == 1:
        lat = (lat[0], lat[0])
    hz = _floats("PERCEPTION_HZ", "50")
    cfg.observations.policy.height_scan = ObsTerm(
        func=DelayedHeightScan,
        params={
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "offset": 0.5,
            "latency_ms_range": lat,
            "perception_hz_choices": hz,
        },
        noise=Unoise(n_min=-0.1, n_max=0.1),
        clip=(-1.0, 1.0),
    )
    print(f"[latency_tasks] 지연 {lat} ms, 인식 주기 후보 {hz} Hz")


@configclass
class G1LatencyRoughEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _apply_latency(self)


@configclass
class G1LatencyRoughEnvCfg_PLAY(G1RoughEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _apply_latency(self)
