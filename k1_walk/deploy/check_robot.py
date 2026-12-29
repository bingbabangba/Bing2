"""K1에서 상태만 읽어 점검한다. 로봇을 움직이는 명령은 보내지 않는다.

관절 명령을 보내는 발행자를 만들지 않고, 펌웨어에는 조회용 RPC 두 개(현재 모드, 로봇 정보)만 보낸다.

  python check_robot.py                 # 약 15초 점검, reports/ 에 결과 저장
  python check_robot.py --watch         # 손으로 관절을 움직이며 순서와 부호 확인 (Ctrl+C로 끝)

정책은 실제 센서값으로 계산만 해 보고(그림자 모드) 출력은 버린다.
종료 코드: 0 = 실패 항목 없음, 1 = 실패 항목 있음
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pkgutil
import re
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
READ_ONLY_API = {"status": 2018, "info": 2022}      # kGetStatus, kGetRobotInfo (booster_robotics_sdk b1_loco_api.hpp)
MODES = {-1: "UNKNOWN", 0: "DAMPING", 1: "PREPARE", 2: "WALKING", 3: "CUSTOM", 4: "SOCCER"}
MIN_FIRMWARE = (1, 7, 2)                            # booster_deploy README

# 관절 순서, 한계(도, K1_22dof.xml), + 방향의 뜻
JOINTS = [
    ("head_yaw", -58.0, 58.0, "고개 왼쪽으로 돌림"), ("head_pitch", -18.0, 45.5, "고개 숙임"),
    ("L_shoulder_pitch", -168.0, 68.5, "내린 팔을 뒤로"), ("L_shoulder_roll", -94.1, 93.3, "팔을 옆으로 벌림"),
    ("L_elbow_pitch", -108.0, 108.0, "위팔 비틀기"), ("L_elbow_yaw", -128.5, 46.8, "내린 팔의 손을 뒤로 (앞으로 굽히면 -)"),
    ("R_shoulder_pitch", -168.0, 68.5, "내린 팔을 뒤로"), ("R_shoulder_roll", -94.1, 93.3, "팔을 몸쪽으로 (벌리면 -)"),
    ("R_elbow_pitch", -108.0, 108.0, "위팔 비틀기"), ("R_elbow_yaw", -46.8, 128.5, "내린 팔의 손을 앞으로 굽힘"),
    ("L_hip_pitch", -169.5, 127.5, "다리를 뒤로 (앞으로 들면 -)"), ("L_hip_roll", -21.5, 88.0, "다리를 왼쪽으로"),
    ("L_hip_yaw", -58.0, 58.0, "발끝을 왼쪽으로"), ("L_knee", 0.0, 133.0, "무릎 굽힘"),
    ("L_ankle_pitch", -49.8, 19.8, "발끝을 아래로"), ("L_ankle_roll", -19.8, 19.8, "발 왼쪽 가장자리를 위로"),
    ("R_hip_pitch", -169.5, 127.5, "다리를 뒤로 (앞으로 들면 -)"), ("R_hip_roll", -88.0, 21.5, "다리를 왼쪽으로"),
    ("R_hip_yaw", -58.0, 58.0, "발끝을 왼쪽으로"), ("R_knee", 0.0, 133.0, "무릎 굽힘"),
    ("R_ankle_pitch", -49.8, 19.8, "발끝을 아래로"), ("R_ankle_roll", -19.8, 19.8, "발 왼쪽 가장자리를 위로"),
]
N = len(JOINTS)
LO, HI = (np.array([j[k] for j in JOINTS]) for k in (1, 2))


class Report:
    MARK = {"OK": "[ 정상 ]", "WARN": "[ 주의 ]", "FAIL": "[ 실패 ]", "INFO": "[ 정보 ]"}

    def __init__(self):
        self.rows = []

    def add(self, level, name, text):
        self.rows.append(dict(level=level, name=name, text=text))
        print(f"{self.MARK[level]} {name}: {text}", flush=True)

    def levels(self):
        return {r["name"]: r["level"] for r in self.rows}


def gravity(rpy):
    """몸통 좌표계에서 본 위쪽 방향 (roll, pitch만 사용)."""
    r, p = rpy[..., 0], rpy[..., 1]
    return np.stack([-np.sin(p), np.sin(r) * np.cos(p), np.cos(r) * np.cos(p)], -1)


class Reader:
    """/low_state 구독. 발행자는 만들지 않는다."""

    def __init__(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from booster_interface.msg import LowState
        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.samples, self.error, self.count, self.run = [], None, None, True
        self.node = rclpy.create_node("k1_check_low_state")
        self.node.create_subscription(LowState, "/low_state", self._on_state, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST))
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        while self.run:
            self.ex.spin_once(timeout_sec=0.1)

    def _on_state(self, msg):
        t = time.perf_counter()
        try:
            ms, imu = msg.motor_state_serial, msg.imu_state
            self.count = len(ms)
            if self.count != N:
                return
            self.samples.append((t, np.array([(m.q, m.dq, m.tau_est, m.temperature, m.lost) for m in ms], float),
                                 np.array([imu.rpy, imu.gyro, imu.acc], float)))
        except Exception as e:      # 메시지 형식이 다르면 멈추지 않고 보고한다
            self.error = f"{type(e).__name__}: {e}"

    def arrays(self, start=0):
        s = self.samples[start:]
        return np.array([x[0] for x in s]), np.array([x[1] for x in s]), np.array([x[2] for x in s])

    def close(self):
        self.run = False
        self.thread.join(1)
        self.node.destroy_node()


class Query:
    """조회용 RPC만 보낸다."""

    def __init__(self, rclpy):
        from booster_interface.srv import RpcService
        self.rclpy, self.Srv = rclpy, RpcService
        self.node = rclpy.create_node("k1_check_query")
        self.cli = self.node.create_client(RpcService, "booster_rpc_service")

    def get(self, what):
        from booster_interface.msg import BoosterApiReqMsg
        req = self.Srv.Request()
        req.msg = BoosterApiReqMsg()
        req.msg.api_id, req.msg.body = READ_ONLY_API[what], ""
        fut = self.cli.call_async(req)
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None or res.msg.status != 0:
            return None
        return json.loads(res.msg.body or "null")


def load_policy(task):
    """booster_deploy의 관측·출력 코드를 그대로 쓰는 정책. 출력은 반환만 한다."""
    import torch
    from booster_deploy.controllers.base_controller import BaseController
    from booster_deploy.utils.isaaclab import math as lab_math
    from booster_deploy.utils.registry import get_task
    cfg = copy.deepcopy(get_task(task))
    cfg.policy.device, cfg.policy.enable_safety_fallback = "cpu", False

    class Shadow(BaseController):
        def ctrl_step(self, t): pass
        def update_state(self): pass
        def run(self): pass
    c = Shadow(cfg)

    def act(motor, imu, first=False):
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        d = c.robot.data
        d.joint_pos, d.joint_vel, d.root_ang_vel_b = f(motor[:, 0]), f(motor[:, 1]), f(imu[1])
        d.root_quat_w = lab_math.quat_from_euler_xyz(*f(imu[0])).squeeze()
        d.root_pos_w = d.root_lin_vel_b = torch.zeros(3)
        if first:
            c.start()
        return c.policy_step().numpy().astype(float)
    return act


def check_environment(rep, tasks):
    rep.add("OK" if sys.version_info >= (3, 10) else "FAIL", "Python", sys.version.split()[0])
    try:
        import torch
        ok = hasattr(torch, "jit") and hasattr(torch.jit, "script")
        rep.add("OK" if ok else "FAIL", "PyTorch", torch.__version__ + ("" if ok else " (torch.jit.script 없음: 2.8.0을 설치하세요)"))
    except Exception as e:
        rep.add("FAIL", "PyTorch", f"{e}. 먼저 robot_setup.sh install 을 실행하세요")
        return []
    try:
        import rclpy  # noqa: F401
        import booster_interface.msg  # noqa: F401
        import booster_deploy.controllers.booster_robot_controller  # noqa: F401  실제 실행 때 쓰는 모듈도 불러와지는지
        rep.add("OK", "ROS 2", os.environ.get("ROS_DISTRO", "불러옴"))
    except Exception as e:
        rep.add("FAIL", "ROS 2", f"{type(e).__name__}: {e}. BoosterRos2Interface의 setup.bash와 install 단계를 확인하세요")
        return []
    loaded = []
    try:
        import tasks as pkg
        for mod in pkgutil.walk_packages(pkg.__path__, prefix="tasks."):
            __import__(mod.name)
        for t in tasks:
            loaded.append((t, load_policy(t)))
        rep.add("OK", "정책 파일", ", ".join(tasks) or "확인할 정책 없음")
    except Exception as e:
        rep.add("FAIL", "정책 파일", f"{type(e).__name__}: {e}")
    return loaded


def check_firmware(rep, rclpy):
    out = {}
    try:
        q = Query(rclpy)
        if not q.cli.wait_for_service(timeout_sec=5.0):
            rep.add("FAIL", "펌웨어 응답", "booster_rpc_service가 없습니다. 모드를 바꿀 수 없는 상태입니다")
            return out
        info, status = q.get("info"), q.get("status")
    except Exception as e:
        rep.add("FAIL", "펌웨어 응답", f"{type(e).__name__}: {e}")
        return out
    info = {k: v for k, v in (info or {}).items() if k in ("version", "model", "edition")}   # 일련번호는 남기지 않는다
    v = re.search(r"(\d+)\.(\d+)\.(\d+)", str(info.get("version", "")))
    if not v:
        rep.add("WARN", "펌웨어 버전", f"읽지 못했습니다 {info}. 앱에서 v1.7.2 이상인지 확인하세요")
    else:
        ok = tuple(map(int, v.groups())) >= MIN_FIRMWARE
        rep.add("OK" if ok else "FAIL", "펌웨어 버전", f"{info['version']} ({info.get('model', '?')})" + ("" if ok else ", v1.7.2 이상이 필요합니다"))
    mode = MODES.get(int(status["current_mode"]), "?") if status and "current_mode" in status else None
    rep.add("INFO" if mode else "WARN", "현재 모드", mode or "읽지 못했습니다")
    return dict(info=info, mode=mode)


def check_state(rep, t, motor, imu, end):
    """motor: [시간, 관절, (q, dq, tau, 온도, lost)], imu: [시간, (rpy, gyro, acc), 3]"""
    dt = np.diff(np.append(t, end)) * 1000           # end: 측정이 끝난 시각. 도중에 끊긴 것도 잡는다
    rate, gap = len(t) / (end - t[0]), float(dt.max())
    late = 100 * float((dt > 20).mean())
    level = "FAIL" if rate < 50 or gap > 100 else "WARN" if rate < 200 or gap > 20 else "OK"
    rep.add(level, "상태 수신", f"초당 {rate:.0f}회, 최대 간격 {gap:.1f} ms, 20 ms 넘는 비율 {late:.2f}%")

    if not np.isfinite(motor).all() or not np.isfinite(imu).all():
        rep.add("FAIL", "센서값", "숫자가 아닌 값(NaN, inf)이 있습니다")
        return
    q = np.degrees(motor[:, :, 0])
    over = np.maximum(LO - q.min(0), q.max(0) - HI)
    bad = [f"{JOINTS[i][0]} {over[i]:.0f}°" for i in np.argsort(-over) if over[i] > 3]
    rep.add("FAIL" if over.max() > 10 else "WARN" if bad else "OK", "관절 각도",
            "모델 한계를 넘음: " + ", ".join(bad) + ". 영점이나 관절 순서를 확인하세요" if bad else "22개 모두 모델 한계 안")

    still = np.abs(motor[:, :, 1]).max() < .3 and np.abs(imu[:, 1]).max() < .15
    rep.add("INFO", "움직임", "가만히 있음" if still else "움직이는 중. IMU 점검은 로봇이 가만히 있을 때 다시 하세요")
    rpy, acc = imu[:, 0].mean(0), imu[:, 2].mean(0)
    rep.add("INFO", "기울기", f"roll {np.degrees(rpy[0]):+.1f}°, pitch {np.degrees(rpy[1]):+.1f}°")
    if still:
        bias = np.degrees(np.abs(imu[:, 1].mean(0)).max())
        rep.add("OK" if bias < 1 else "WARN", "자이로 영점", f"{bias:.2f}°/s")
        g = np.linalg.norm(acc)
        if g < .1:
            rep.add("WARN", "IMU 방향", "가속도 값이 비어 있어 확인하지 못했습니다")
        else:
            a = float(np.degrees(np.arccos(np.clip(gravity(rpy) @ acc / g, -1, 1))))
            if a > 90:      # 가속도계가 중력 방향을 +로 쓰는 경우
                a = 180 - a
            rep.add("OK" if a < 5 else "FAIL", "IMU 방향", f"기울기 값과 가속도계의 차이 {a:.1f}°" +
                    ("" if a < 5 else ". 정책이 넘어지는 방향을 거꾸로 볼 수 있으니 걷지 마세요"))
    temp, lost = motor[-1, :, 3], motor[-1, :, 4] - motor[0, :, 4]
    i = int(temp.argmax())
    rep.add("INFO" if temp.max() == 0 else "WARN" if temp.max() >= 60 else "OK", "모터 온도",
            "값이 비어 있음" if temp.max() == 0 else f"최고 {temp[i]:.0f}°C ({JOINTS[i][0]})")
    bad = [f"{JOINTS[i][0]} {int(lost[i])}회" for i in np.flatnonzero(lost > 0)]
    rep.add("WARN" if bad else "OK", "모터 통신", "측정 중 끊김: " + ", ".join(bad) if bad else "측정 중 끊김 없음")


def shadow(rep, name, act, reader, seconds):
    """실제 센서값으로 정책을 50 Hz로 계산만 한다."""
    ms, big, wild, nxt = [], np.zeros(N), 0., time.perf_counter()
    for k in range(int(seconds * 50)):
        time.sleep(max(0, nxt - time.perf_counter()))
        nxt += .02
        _, motor, imu = reader.samples[-1]
        t0 = time.perf_counter()
        u = act(motor, imu, first=k == 0)
        ms.append(1000 * (time.perf_counter() - t0))
        if u.shape != (N,) or not np.isfinite(u).all():
            rep.add("FAIL", f"그림자 {name}", "정책 출력이 이상합니다 (개수 또는 NaN)")
            return None
        u = np.degrees(u)
        big = np.maximum(big, np.abs(u - np.degrees(motor[:, 0])))
        wild = max(wild, float(np.maximum(LO - u, u - HI).max()))
    warm, run = max(ms[:10]), np.array(ms[10:])
    p99, arm, leg = float(np.percentile(run, 99)), int(big[:10].argmax()), 10 + int(big[10:].argmax())
    rep.add("FAIL" if p99 > 20 else "WARN" if p99 > 10 or run.max() > 20 else "OK", f"그림자 {name}",
            f"계산 시간 중간값 {np.median(run):.1f} / 99% {p99:.1f} / 최대 {run.max():.1f} ms (한도 20 ms), 시작할 때 최대 {warm:.0f} ms")
    rep.add("INFO", f"그림자 {name} 출력", f"지금 자세와 목표의 최대 차이: 다리 {big[leg]:.0f}° ({JOINTS[leg][0]}), 머리·팔 {big[arm]:.0f}° ({JOINTS[arm][0]}). "
            "곧게 선 자세를 넣었을 때 참고값은 다리 8~14°, 팔 24~42°")
    return dict(median_ms=float(np.median(run)), p99_ms=p99, max_ms=float(run.max()), warmup_ms=warm,
                max_target_offset_deg=big.round(1).tolist(), beyond_limit_deg=round(max(wild, 0.), 1))


def watch(reader):
    print("관절을 하나씩 손으로 천천히 움직이세요. 처음 자세에서 5° 넘게 바뀐 관절만 보입니다. Ctrl+C로 끝냅니다.")
    print("로봇은 하네스에 매달려 있고 관절 힘이 빠진 상태여야 합니다. 이 프로그램은 모드를 바꾸지 않습니다.\n")
    _, m0, _ = reader.samples[-1]
    try:
        while True:
            time.sleep(.5)
            _, m, imu = reader.samples[-1]
            del reader.samples[:-1]
            d = np.degrees(m[:, 0] - m0[:, 0])
            txt = [f"{JOINTS[i][0]} {d[i]:+.0f}° (+: {JOINTS[i][3]})" for i in np.argsort(-np.abs(d)) if abs(d[i]) > 5][:3]
            r, p = np.degrees(imu[0][:2])
            print(f"roll {r:+5.1f} (+: 오른쪽으로 기움)  pitch {p:+5.1f} (+: 앞으로 숙임) | " + (", ".join(txt) or "변화 없음"), flush=True)
    except KeyboardInterrupt:
        print()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=["k1_walk", "k1_walk_ft"])
    ap.add_argument("--seconds", type=float, default=5., help="상태 수신 측정 시간. 정책마다 4초가 더해진다")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "reports"))
    a = ap.parse_args(argv)
    sys.path.insert(0, os.environ.get("BOOSTER_DEPLOY", HERE))
    rep = Report()
    print("상태만 읽습니다. 로봇을 움직이는 명령은 보내지 않습니다.\n")
    policies = check_environment(rep, [] if a.watch else a.tasks)
    extra, reader = {}, None
    if rep.levels().get("ROS 2") == "OK":
        reader = Reader()
        end = time.monotonic() + 10
        while time.monotonic() < end and not reader.samples and not reader.error and reader.count in (None, N):
            time.sleep(.05)
        if reader.error or not reader.samples:
            rep.add("FAIL", "상태 수신", reader.error or (f"관절이 {reader.count}개입니다 (22개여야 함)" if reader.count is not None
                    else "10초 동안 /low_state가 오지 않았습니다. 로봇 전원과 ROS_DOMAIN_ID를 확인하세요"))
        elif a.watch:
            watch(reader)
            reader.close()
            return 0
        else:
            extra.update(check_firmware(rep, reader.rclpy))
            try:
                pubs = [p.node_name for p in reader.node.get_publishers_info_by_topic("/joint_ctrl")]
                rep.add("WARN" if pubs else "OK", "관절 명령", "이미 명령을 보낼 수 있는 프로그램: " + ", ".join(pubs) if pubs else "다른 프로그램 없음")
            except Exception as e:
                rep.add("WARN", "관절 명령", f"다른 프로그램이 있는지 확인하지 못했습니다 ({e})")
            start = len(reader.samples)
            time.sleep(a.seconds)
            end = time.perf_counter()
            t, motor, imu = reader.arrays(start)
            if len(t) < 10:
                rep.add("FAIL", "상태 수신", f"{a.seconds:.0f}초 동안 {len(t)}번만 왔습니다")
            else:
                check_state(rep, t, motor, imu, max(end, t[-1]))
                extra["joint_deg"] = {j[0]: round(float(np.degrees(motor[:, i, 0].mean())), 2) for i, j in enumerate(JOINTS)}
                extra["shadow"] = {n: shadow(rep, n, act, reader, 4) for n, act in policies}
        reader.close()
    fails = [r["name"] for r in rep.rows if r["level"] == "FAIL"]
    warns = [r["name"] for r in rep.rows if r["level"] == "WARN"]
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, time.strftime("check_%Y%m%d_%H%M%S"))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(result="FAIL" if fails else "OK", rows=rep.rows, **extra), f, ensure_ascii=False, indent=1)
    if reader and reader.samples:
        t, motor, imu = reader.arrays()
        np.savez_compressed(base + ".npz", t=t - t[0], motor=motor.astype(np.float32), imu=imu.astype(np.float32))
    print(f"\n결과: 실패 {len(fails)}개, 주의 {len(warns)}개  (저장: {base}.json)")
    print("실패 항목을 고치기 전에는 걷기 시험을 하지 마세요." if fails else
          "읽기 점검만 통과했습니다. 모드 전환과 실제 움직임은 아직 확인하지 않은 상태입니다.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
