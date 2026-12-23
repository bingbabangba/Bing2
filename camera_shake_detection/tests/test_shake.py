import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shake import GaitParams, HeadMotion, apply_motion_blur  # noqa: E402


def _img():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)


def test_zero_exposure_is_identity():
    img = _img()
    out, px = apply_motion_blur(img, HeadMotion(), 1.0, 0.0)
    assert px == 0.0 and np.array_equal(out, img)


def test_blur_grows_with_exposure_and_severity():
    img = _img()
    lens = [apply_motion_blur(img, HeadMotion(GaitParams(severity=s)), 1.23, e)[1]
            for s, e in [(1, 0.005), (1, 0.02), (1, 0.033), (3, 0.033)]]
    assert all(a < b for a, b in zip(lens, lens[1:])), lens


def test_reference_pose_is_mid_exposure():
    rel = HeadMotion().exposure_samples(2.0, 0.033, 11)
    assert np.allclose(rel[5], 0.0)


def test_head_angles_plausible():
    hm = HeadMotion()
    t = np.linspace(0, 10, 5000)
    a = np.rad2deg(hm.angles(t))
    assert np.abs(a).max() < 6.0           # 사람 보행 기본값: 수 도 이내
    w = np.rad2deg(hm.angular_speed(t))
    assert 20 < w.max() < 300               # 최대 각속도 deg/s
