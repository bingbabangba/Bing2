"""MuJoCo CPU 에서 장면·용기 모델·성공 조건을 검증한다.

    python scripts/check_scene.py            # 시나리오 검증만
    python scripts/check_scene.py --render   # docs/ 에 장면 스냅샷 PNG 도 저장 (MUJOCO_GL=egl 등 필요)

로봇 보행·조작 제어기는 아직 없으므로, 용기 운반은 보이지 않는 mocap 몸체(carrier)가
대신한다. 로봇은 Menagerie 기본 PD 로 서 있는 자세만 유지한다.
각 시나리오는 기대한 판정(Outcome)이 나오는지 확인한다.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foup_sim import DEFAULT_TASK, Outcome, SuccessMonitor, build_scene, observe_mujoco  # noqa: E402
from foup_sim.scene import CARRIER_BODY, CARRIER_WELD, _yaw_quat  # noqa: E402

PKG = Path(__file__).resolve().parents[1]


def _lerp(a, b, t):
    return (1 - t) * np.asarray(a) + t * np.asarray(b)


def run_carry(scene, place_offset=(0.0, 0.0), place_yaw=0.0, release_height=0.0, carry_tilt=0.0,
              settle=2.0, speed=0.4, frames=None, frame_every=None):
    """carrier 로 용기를 들어 목표로 옮기고 놓은 뒤 판정 결과를 돌려준다.

    place_offset/place_yaw: 목표에서 일부러 벗어나게 놓기
    release_height: 받침대 위 몇 m 에서 놓을지 (크면 떨어뜨림)
    carry_tilt: 운반 중간에 용기를 기울이는 각도
    """
    m, d, task = scene.model, scene.data, scene.task
    scene.reset()
    mon = SuccessMonitor(task)
    mocap = m.body_mocapid[m.body(CARRIER_BODY).id]
    weld = m.equality(CARRIER_WELD).id

    lay = task.layout
    z0 = task.foup_rest_z()
    lift = 0.10
    src = np.array([*lay.source_xy, z0])
    dst = np.array([lay.target_xy[0] + place_offset[0], lay.target_xy[1] + place_offset[1], z0])
    # 경유점: 들기 -> (뒤로 빼기) -> 목표 위 -> 내리기
    back = 0.25
    waypoints = [
        (src, lay.source_yaw, 0.0),
        (src + [0, 0, lift], lay.source_yaw, 0.0),
        (src + [-back, 0, lift], lay.source_yaw, 0.0),
        (_lerp(src, dst, 0.5) + [-back, 0, lift], _lerp(lay.source_yaw, lay.target_yaw + place_yaw, 0.5), carry_tilt),
        (dst + [-back, 0, lift], lay.target_yaw + place_yaw, 0.0),
        (dst + [0, 0, lift], lay.target_yaw + place_yaw, 0.0),
        (dst + [0, 0, release_height + 0.002], lay.target_yaw + place_yaw, 0.0),
    ]

    d.mocap_pos[mocap] = src
    d.mocap_quat[mocap] = _yaw_quat(lay.source_yaw)
    d.eq_active[weld] = 1

    def pose_quat(yaw, tilt):
        q = np.zeros(4)
        qt = np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0, 0])  # 몸체 x축 기준 기울임
        mujoco.mju_mulQuat(q, np.array(_yaw_quat(yaw)), qt)
        return q

    dt = m.opt.timestep
    step = 0
    outcome = Outcome.RUNNING
    for (p0, y0, t0), (p1, y1, t1) in zip(waypoints[:-1], waypoints[1:]):
        dist = float(np.linalg.norm(p1 - p0))
        n = max(int(dist / speed / dt), int(0.3 / dt))
        for i in range(n):
            s = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / n)  # 부드러운 속도 프로파일
            d.mocap_pos[mocap] = _lerp(p0, p1, s)
            d.mocap_quat[mocap] = pose_quat(_lerp(y0, y1, s), _lerp(t0, t1, s))
            mujoco.mj_step(m, d)
            outcome = mon.update(observe_mujoco(scene))
            if frames is not None and step % frame_every == 0:
                frames.append(d.time)
            step += 1
            if outcome != Outcome.RUNNING:
                return outcome, mon
    d.eq_active[weld] = 0  # 놓기
    for _ in range(int(settle / dt)):
        mujoco.mj_step(m, d)
        outcome = mon.update(observe_mujoco(scene))
        if outcome != Outcome.RUNNING:
            break
    if not np.all(np.isfinite(d.qpos)):
        raise RuntimeError("시뮬레이션 발산 (qpos NaN)")
    return outcome, mon


def check_idle(scene, seconds=3.0):
    """아무것도 안 할 때: 발산 없음, 용기는 원래 받침대에 그대로, 로봇은 서 있음."""
    m, d = scene.model, scene.data
    scene.reset()
    mon = SuccessMonitor(scene.task)
    p0 = d.qpos[scene.foup_qadr:scene.foup_qadr + 3].copy()
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        out = mon.update(observe_mujoco(scene))
    drift = float(np.linalg.norm(d.qpos[scene.foup_qadr:scene.foup_qadr + 3] - p0))
    ok = np.all(np.isfinite(d.qpos)) and drift < 1e-3 and out == Outcome.RUNNING
    return ok, f"용기 이동 {drift * 1000:.2f} mm, 골반 높이 {d.xpos[scene.pelvis_body][2]:.3f} m, 판정 {out.value}"


def payload_note(task):
    f = task.foup
    per_arm = f.mass * 9.81 / 2
    return (
        f"용기 질량 {f.mass:.1f} kg -> 양팔로 들면 팔당 약 {per_arm:.0f} N. "
        f"Unitree 공개 사양의 G1 팔 최대 하중은 약 2 kg(EDU 3 kg), 즉 약 20~29 N 이라 "
        f"웨이퍼를 채운 FOUP 은 사양을 넘는다 (빈 용기 {f.mass_empty} kg 도 팔당 약 {f.mass_empty * 9.81 / 2:.0f} N)."
    )


def render_snapshots(scene, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    m, d = scene.model, scene.data
    r = mujoco.Renderer(m, 540, 960)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.4, -1.0, 0.7]
    cam.distance, cam.azimuth, cam.elevation = 4.2, -150, -22
    scene.reset()
    mujoco.mj_forward(m, d)
    r.update_scene(d, cam)
    paths = []
    from PIL import Image  # noqa: WPS433 (선택 의존성)

    p = out_dir / "scene_overview.png"
    Image.fromarray(r.render()).save(p)
    paths.append(p)

    # 용기 근접 (손잡이·플랜지 확인용)
    lay = scene.task.layout
    cam.lookat[:] = [lay.source_xy[0], lay.source_xy[1], scene.task.foup_rest_z() + 0.15]
    cam.distance, cam.azimuth, cam.elevation = 1.3, -135, -25
    r.update_scene(d, cam)
    p = out_dir / "foup_closeup.png"
    Image.fromarray(r.render()).save(p)
    paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    scene = build_scene(DEFAULT_TASK, with_carrier=True)
    m = scene.model
    print(f"장면 컴파일 완료: nq={m.nq}, nv={m.nv}, nu={m.nu}, ngeom={m.ngeom}, timestep={m.opt.timestep}")
    print("참고:", payload_note(DEFAULT_TASK))

    results = []
    ok, msg = check_idle(scene)
    results.append(("정지 상태 3초 (발산·미끄러짐 없음)", ok, msg))

    sp = DEFAULT_TASK.success
    cases = [
        ("정확히 운반 후 내려놓기", dict(), Outcome.SUCCESS),
        ("위치 1 cm 벗어나게 놓기 (허용오차 안)", dict(place_offset=(0.01, 0.0)), Outcome.SUCCESS),
        ("위치 4 cm 벗어나게 놓기", dict(place_offset=(0.0, 0.04)), Outcome.RUNNING),
        ("yaw 10도 틀어서 놓기", dict(place_yaw=math.radians(10)), Outcome.RUNNING),
        ("받침대 옆(바닥)에 떨어뜨리기", dict(place_offset=(0.0, 0.6), release_height=0.0), Outcome.DROPPED),
        ("운반 중 30도 기울이기", dict(carry_tilt=math.radians(30)), Outcome.TILTED),
    ]
    for name, kw, expected in cases:
        out, mon = run_carry(scene, **kw)
        c = mon.last
        detail = (
            f"판정 {out.value} (기대 {expected.value}); 위치오차 {c.pos_err * 1000:.1f} mm, "
            f"yaw오차 {math.degrees(c.yaw_err):.1f}°, 기울기 {math.degrees(c.tilt):.2f}°"
        )
        results.append((name, out == expected, detail))

    print()
    for name, ok, msg in results:
        print(f"[{'통과' if ok else '실패'}] {name}: {msg}")
    n_ok = sum(ok for _, ok, _ in results)
    print(f"\n{n_ok}/{len(results)} 통과, {time.time() - t0:.1f} s 소요 (허용오차: 위치 {sp.pos_tol * 1000:.0f} mm, "
          f"yaw {math.degrees(sp.yaw_tol):.0f}°, 기울기 {math.degrees(sp.tilt_tol):.0f}°, 유지 {sp.hold_time} s)")

    if args.render:
        for p in render_snapshots(build_scene(DEFAULT_TASK), PKG / "docs"):
            print("저장:", p)
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
