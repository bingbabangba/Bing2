import numpy as np
from k1sim.perception import BallPerception, PerceptionCfg


def feed(cfg, v=1.0, y0=-1.0, T=0.6, dt=0.001):
    p = BallPerception(cfg, np.random.default_rng(0))
    t = 0.0
    while t < T:
        p.step(t, (0.23, y0 + v * t))
        t += dt
    return p, t


def test_zero_latency_predicts_true_arrival():
    p, t = feed(PerceptionCfg(latency=0.0, noise=0.0))
    # 진짜 도착: y0 + v t = -0.1 -> t = 0.9
    assert abs(p.predict_arrival(-0.1) - 0.9) < 0.04


def test_naive_mode_is_late_by_latency():
    p, _ = feed(PerceptionCfg(latency=0.2, noise=0.0, mode="naive"))
    assert abs(p.predict_arrival(-0.1) - (0.9 + 0.2)) < 0.04


def test_comp_mode_removes_latency():
    p, _ = feed(PerceptionCfg(latency=0.2, noise=0.0, mode="comp"))
    assert abs(p.predict_arrival(-0.1) - 0.9) < 0.04


def test_frames_arrive_at_camera_rate():
    p = BallPerception(PerceptionCfg(hz=30, latency=0.0, noise=0.0, fit_window=100), np.random.default_rng(0))
    for i in range(1000):
        p.step(i * 0.001, (0, 0))
    assert 29 <= len(p.received) <= 31


def test_decel_model_delays_arrival():
    a = 0.5
    p = BallPerception(PerceptionCfg(latency=0.0, noise=0.0, decel=a), np.random.default_rng(0))
    t, y, v = 0.0, -1.0, 1.0
    while t < 0.6:
        p.step(t, (0.23, y))
        y += v * 0.001
        v -= a * 0.001
        t += 0.001
    # 정확해: -1 + t - a t^2/2 = -0.1
    true_t = (1 - np.sqrt(1 - 2 * a * 0.9)) / a
    assert abs(p.predict_arrival(-0.1) - true_t) < 0.04
