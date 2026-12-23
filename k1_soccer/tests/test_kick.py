"""시뮬레이션 스모크 테스트 (assets 필요: python scripts/fetch_assets.py)."""
import pytest
from k1sim.robot import ASSET_XML

pytestmark = pytest.mark.skipif(not ASSET_XML.exists(), reason="run scripts/fetch_assets.py first")


def test_static_kick_scores():
    from k1sim.kick import KickParams
    from k1sim.episode import calibrate_t_hit
    th, r = calibrate_t_hit(KickParams())
    assert r["goal"] and r["upright"]
    assert 0.3 < th < 0.6


def test_rolling_ball_zero_latency_scores():
    from k1sim.kick import KickParams
    from k1sim.episode import run_episode, EpisodeCfg, calibrate_t_hit, measure_ball_decel
    from k1sim.perception import PerceptionCfg
    kp = KickParams()
    th, _ = calibrate_t_hit(kp)
    r = run_episode(EpisodeCfg(ball_speed=1.0, t_hit=th),
                    PerceptionCfg(latency=0.0, decel=measure_ball_decel()), kp, seed=0)
    assert r["touched"] and r["goal"]
