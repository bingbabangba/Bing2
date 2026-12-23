"""pytest -q foup_manipulation/tests  (G1 모델은 scripts/fetch_assets.sh 로 먼저 받기)"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from foup_sim import DEFAULT_TASK, Outcome, build_scene  # noqa: E402
from foup_sim.scene import G1_XML  # noqa: E402
from foup_sim.success import FoupState, evaluate_state, quat_to_tilt_yaw  # noqa: E402

needs_g1 = pytest.mark.skipif(not G1_XML.exists(), reason="G1 모델 없음: scripts/fetch_assets.sh 실행 필요")


def _state(**kw):
    base = dict(
        pos=np.array([0.62, -2.0, 0.9]), quat=np.array([1.0, 0, 0, 0]), linvel=np.zeros(3), angvel=np.zeros(3),
        target_pos=np.array([0.62, -2.0, 0.9]), target_yaw=0.0, robot_touching=False, floor_touching=False,
        pelvis_z=0.79, time=1.0,
    )
    base.update(kw)
    return FoupState(**base)


def test_placed_state_passes():
    c = evaluate_state(_state(), DEFAULT_TASK.success)
    assert c.all_placed and c.failure is None


def test_holding_is_not_success():
    c = evaluate_state(_state(robot_touching=True), DEFAULT_TASK.success)
    assert not c.placed["released"]


def test_robot_fall_and_timeout():
    sp = DEFAULT_TASK.success
    assert evaluate_state(_state(pelvis_z=0.3), sp).failure == Outcome.ROBOT_FELL
    assert evaluate_state(_state(time=sp.timeout + 1), sp).failure == Outcome.TIMEOUT


def test_yaw_wraps():
    yaw = math.radians(179)
    q = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    c = evaluate_state(_state(quat=q, target_yaw=-math.radians(179)), DEFAULT_TASK.success)
    assert c.yaw_err < math.radians(3)


def test_tilt():
    t = math.radians(10)
    tilt, _ = quat_to_tilt_yaw(np.array([math.cos(t / 2), math.sin(t / 2), 0, 0]))
    assert abs(tilt - t) < 1e-9


def test_foup_mass_matches_spec():
    f = DEFAULT_TASK.foup
    assert f.mass == 7.3 and f.body_height > 0.25


@needs_g1
def test_scene_compiles_and_foup_mass():
    s = build_scene()
    assert s.model.body_mass[s.foup_body] == pytest.approx(DEFAULT_TASK.foup.mass)


@needs_g1
def test_scenarios():
    import check_scene as cs

    scene = build_scene(with_carrier=True)
    ok, msg = cs.check_idle(scene, seconds=1.0)
    assert ok, msg
    assert cs.run_carry(scene)[0] == Outcome.SUCCESS
    assert cs.run_carry(scene, place_offset=(0, 0.04))[0] == Outcome.RUNNING
    assert cs.run_carry(scene, place_offset=(0, 0.6))[0] == Outcome.DROPPED
