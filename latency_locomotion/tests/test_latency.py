"""지연 래퍼 검증. `python -m pytest tests` 또는 `python tests/test_latency.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latlo import EnvConfig, G1TerrainEnv, LatencyConfig, PerceptionLatencyWrapper, TerrainConfig  # noqa: E402


def _make(lat: LatencyConfig, kind: str = "stairs"):
    base = G1TerrainEnv(EnvConfig(terrain=TerrainConfig(kind=kind, start_x=0.5)))
    return base, PerceptionLatencyWrapper(base, lat)


def _walk(env, steps: int, rng):
    """앞으로 기울며 움직여 스캔이 시간에 따라 바뀌게 만든다."""
    out = []
    obs, info = env.reset(seed=0)
    out.append((obs, info))
    for _ in range(steps):
        obs, _, term, trunc, info = env.step(rng.uniform(-0.3, 0.3, env.action_space.shape))
        out.append((obs, info))
        if term or trunc:
            break
    return out


def test_zero_latency_matches_raw():
    base, env = _make(LatencyConfig(latency_ms=0, perception_hz=50, random_phase=False))
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    for _ in range(30):
        obs, *_ = env.step(rng.uniform(-0.3, 0.3, 12))
        np.testing.assert_allclose(obs[base.scan_slice], base.scan_heights(), atol=1e-6)


def test_delay_equals_past_scan():
    """50 Hz 촬영, 60 ms 지연이면 정확히 3 정책 스텝 전 스캔이 보여야 한다."""
    rng = np.random.default_rng(1)
    base0, raw = _make(LatencyConfig(latency_ms=0, perception_hz=50, random_phase=False))
    raw_traj = _walk(raw, 40, rng)
    rng = np.random.default_rng(1)
    base1, delayed = _make(LatencyConfig(latency_ms=60, perception_hz=50, random_phase=False))
    del_traj = _walk(delayed, 40, rng)
    sl = base0.scan_slice
    assert len(raw_traj) == len(del_traj) and len(raw_traj) > 10
    changed = False
    for k in range(3, len(raw_traj)):
        np.testing.assert_allclose(del_traj[k][0][sl], raw_traj[k - 3][0][sl], atol=1e-6)
        changed |= not np.allclose(raw_traj[k][0][sl], raw_traj[k - 3][0][sl], atol=1e-4)
    assert changed, "스캔이 시간에 따라 변하지 않아 시험이 무의미합니다"


def test_perception_age_bounds():
    for lat_ms, hz in [(0, 10), (100, 30), (200, 10), (35, 50)]:
        _, env = _make(LatencyConfig(latency_ms=lat_ms, perception_hz=hz))
        traj = _walk(env, 60, np.random.default_rng(2))
        ages = np.array([info["perception_age_s"] for _, info in traj[15:]])
        lo, hi = lat_ms / 1000, lat_ms / 1000 + 1 / hz + 0.002
        assert ages.min() >= lo - 1e-6, (lat_ms, hz, ages.min())
        assert ages.max() <= hi + 1e-6, (lat_ms, hz, ages.max())


def test_scan_sees_stairs_not_robot():
    base = G1TerrainEnv(EnvConfig(terrain=TerrainConfig(kind="stairs", start_x=0.5, step_height=0.1)))
    base.reset(seed=0)
    s = base.scan_heights().reshape(base.scan_shape)
    # 뒤쪽(x<0)은 평지, 앞쪽 끝(x=1.2 m)은 계단 위: 관측값이 계단 높이만큼 작아진다
    assert abs(s[0].mean() - s[-1].mean()) > 0.15
    assert np.allclose(s[0], s[0, 0], atol=1e-6)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("통과:", name)
