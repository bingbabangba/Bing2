"""End-to-end test of autowalk.py without hardware.

Stubs rclpy / booster_interface / evdev and puts a MuJoCo K1 with a minimal model of the firmware
(DAMPING / PREPARE / CUSTOM mode rules, per-joint q/kp/kd commands, 500 Hz /low_state) behind
them. booster_deploy and autowalk.py run unmodified, in real time, including the forked process.

  python fake_robot.py --task k1_walk [autowalk options...]
"""
import json, multiprocessing as mp, os, sys, threading, time, types
import numpy as np
import mujoco

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from common.k1 import EXT, DEFAULT_POS, projected_gravity, quat_to_mat  # noqa: E402
from exp4_ppo_cpu.k1_vec_env import build_model  # noqa: E402

CMD = mp.RawArray("d", 22 * 3)  # q, kp, kd (written by the forked inference process)
NAMES = {0: "DAMPING", 1: "PREPARE", 2: "WALKING", 3: "CUSTOM"}


class Robot:
    def __init__(self):
        self.m = build_model()
        self.m.opt.timestep = 0.002
        self.m.opt.iterations, self.m.opt.ls_iterations = 100, 50
        self.d = mujoco.MjData(self.m)
        self.d.qpos[3], self.d.qpos[7:], self.d.qpos[2] = 1, DEFAULT_POS, 1
        mujoco.mj_forward(self.m, self.d)
        self.d.qpos[2] = 1 - self.d.site("left_sole").xpos[2] + .005
        self.mode, self.log, self.trace, self.violations = 1, [], [], []
        from booster_deploy.robots.k1 import K1_CFG
        p = K1_CFG.prepare_state
        self.prep = [np.array(x, float) for x in (p.joint_pos, p.stiffness, p.damping)]
        self.lock, self.run = threading.Lock(), True
        self.t0 = time.monotonic()
        threading.Thread(target=self.loop, daemon=True).start()

    def gains(self):
        if self.mode == 1:
            return self.prep
        if self.mode == 3:
            return np.array(CMD).reshape(3, 22)
        return np.zeros(22), np.zeros(22), np.full(22, 2.0)

    def loop(self):
        k = 0
        while self.run:
            if self.d.time > time.monotonic() - self.t0:
                time.sleep(.0005)
                continue
            with self.lock:
                q, kp, kd = self.gains()
                self.m.actuator_gainprm[:, 0], self.m.actuator_biasprm[:, 1] = kp, -kp
                self.m.actuator_biasprm[:, 2], self.d.ctrl[:] = -kd, q
                mujoco.mj_step(self.m, self.d)
                if k % 50 == 0:
                    v = quat_to_mat(self.d.qpos[3:7]).T @ self.d.qvel[:3]
                    self.trace.append((self.d.time, self.mode, *self.d.qpos[:3], v[0],
                                       projected_gravity(self.d.qpos[3:7])[2]))
            k += 1

    def change(self, mode):
        if mode != self.mode:
            if (mode == 3 and self.mode not in (0, 1)) or (self.mode == 3 and mode not in (0, 1)) or mode == 2:
                self.violations.append((NAMES[self.mode], NAMES[mode]))
                return
            self.log.append((round(self.d.time, 2), NAMES[self.mode] + "->" + NAMES[mode]))
            self.mode = mode

    def low_state(self):
        with self.lock:
            q, dq, w, R = self.d.qpos[7:].copy(), self.d.qvel[6:].copy(), self.d.qvel[3:6].copy(), quat_to_mat(self.d.qpos[3:7])
        rpy = [np.arctan2(R[2, 1], R[2, 2]), np.arcsin(-np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])]
        N = types.SimpleNamespace
        return N(imu_state=N(rpy=rpy, gyro=w), motor_state_serial=[N(q=a, dq=b, tau_est=0.) for a, b in zip(q, dq)])


def install_stubs():
    st = dict(ok=False, robot=None)

    class Pub:
        def publish(self, msg):
            for i, c in enumerate(msg.motor_cmd):
                CMD[i], CMD[22 + i], CMD[44 + i] = c.q, c.kp, c.kd

        def get_subscription_count(self): return 1

    class Client:
        def wait_for_service(self, timeout_sec=None): return True

        def call_async(self, req):
            if req.msg.api_id == 2000:
                st["robot"].change(json.loads(req.msg.body)["mode"])
            r = types.SimpleNamespace(msg=types.SimpleNamespace(status=0, body=json.dumps({"current_mode": st["robot"].mode})))
            return types.SimpleNamespace(result=lambda: r)

    class Node:
        cb = None
        def create_subscription(self, typ, topic, cb, qos): self.cb = cb
        def create_publisher(self, *a): return Pub()
        def create_client(self, *a): return Client()
        def destroy_node(self): pass

    class Exec:
        def add_node(self, n): self.n = n
        def shutdown(self): pass

        def spin_once(self, timeout_sec=None):
            time.sleep(.002)
            self.n.cb(st["robot"].low_state())

    def mod(name, **kw):
        m = types.ModuleType(name)
        m.__dict__.update(kw)
        sys.modules[name] = m
        return m
    any_ = lambda *a, **k: types.SimpleNamespace(**k)
    enum = types.SimpleNamespace(BEST_EFFORT=0, RELIABLE=1, KEEP_LAST=0)
    ex = mod("rclpy.executors", SingleThreadedExecutor=Exec, ExternalShutdownException=type("E", (Exception,), {}))
    qos = mod("rclpy.qos", QoSProfile=any_, ReliabilityPolicy=enum, HistoryPolicy=enum)
    pubm = mod("rclpy.publisher", Publisher=Pub)
    mod("rclpy", ok=lambda: st["ok"], init=lambda: st.update(ok=True), shutdown=lambda: st.update(ok=False),
        create_node=lambda n: Node(), spin_until_future_complete=lambda *a: None, executors=ex, qos=qos, publisher=pubm)

    class LowCmd:
        CMD_TYPE_SERIAL = 1
        def __init__(self): self.motor_cmd = []
    cls = lambda n: type(n, (), {})
    msg = mod("booster_interface.msg", BoosterApiReqMsg=cls("Req"), LowState=cls("LowState"), LowCmd=LowCmd,
              MotorCmd=cls("MotorCmd"), RemoteControllerState=cls("RC"))
    srv = mod("booster_interface.srv", RpcService=type("RpcService", (), {"Request": cls("Request")}))
    mod("booster_interface", msg=msg, srv=srv)

    class Codes:
        def __getattr__(self, k): return 0
    mod("evdev", ecodes=Codes(), InputDevice=object, list_devices=lambda: [])
    return st


if __name__ == "__main__":
    mp.set_start_method("fork")
    bd = os.environ.setdefault("BOOSTER_DEPLOY", os.path.join(EXT, "booster_deploy"))
    sys.path[:0] = [bd, os.path.dirname(os.path.abspath(__file__))]
    st = install_stubs()
    st["robot"] = r = Robot()
    import autowalk
    autowalk.main(sys.argv[1:] + ["--i-have-a-harness"])
    time.sleep(1.5)
    r.run = False
    T = np.array(r.trace)
    c = T[T[:, 1] == 3]
    print("\nmode changes :", r.log)
    print("rule violations:", r.violations)
    print("trunk height in CUSTOM: min %.3f  | min upright cos %.3f" % (c[:, 4].min(), -c[:, 6].max()))
    print("forward distance in CUSTOM: %.2f m" % (c[-1, 2] - c[0, 2]))
    ts = c[:, 0] - c[0, 0]
    print("mean body vx per second:", [round(float(c[(ts >= s) & (ts < s + 1), 5].mean()), 2) for s in range(int(ts[-1]))])
    print("height 1.5 s after exit: %.3f (mode %s)" % (T[-1, 4], NAMES[r.mode]))
