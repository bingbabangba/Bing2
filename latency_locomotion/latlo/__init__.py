"""인식 지연 보행 연구용 MuJoCo 기본 틀."""

from .env import EnvConfig, G1TerrainEnv
from .latency import LatencyConfig, PerceptionLatencyWrapper
from .terrain import TERRAIN_TYPES, TerrainConfig


def make_env(env_cfg: EnvConfig | None = None, lat_cfg: LatencyConfig | None = None):
    """지연 래퍼까지 씌운 환경을 만든다."""
    return PerceptionLatencyWrapper(G1TerrainEnv(env_cfg), lat_cfg)


__all__ = [
    "EnvConfig", "G1TerrainEnv", "LatencyConfig", "PerceptionLatencyWrapper",
    "TERRAIN_TYPES", "TerrainConfig", "make_env",
]
