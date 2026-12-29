import json, os, time
from types import SimpleNamespace as N
import numpy as np

FAULT = os.environ.get("FAKE_FAULT", "")
_st = dict(ok=False, k=0)
rng = np.random.default_rng(0)
Q = np.array([0, 0, .2, -1.25, 0, -.5, .2, 1.25, 0, .5, -.15, 0, 0, .3, -.15, 0, -.15, 0, 0, .3, -.15, 0])


def forbidden(what):
    print("FORBIDDEN:", what, flush=True)
    os._exit(99)


def low_state():
    _st["k"] += 1
    q, rpy = Q + rng.normal(0, 1e-3, 22), np.array([.02, .15, .4])
    r, p = rpy[:2]
    acc = 9.81 * np.array([-np.sin(p), np.sin(r) * np.cos(p), np.cos(r) * np.cos(p)]) + rng.normal(0, .05, 3)
    if FAULT == "imu_flip":
        rpy[1] = -rpy[1]
    if FAULT == "zero_offset":
        q[13] -= .6
    if FAULT == "nan":
        q[5] = np.nan
    m = [N(mode=0, q=float(a), dq=float(rng.normal(0, .01)), ddq=0., tau_est=0., temperature=70 if FAULT == "hot" and i == 13 else 35,
           lost=3 + (_st["k"] // 50 if FAULT == "lost" and i == 4 else 0)) for i, a in enumerate(q)]
    if FAULT == "joints":
        m.append(m[0])
    return N(imu_state=N(rpy=rpy, gyro=rng.normal(0, .003, 3), acc=acc), motor_state_serial=m, motor_state_parallel=m)


class Future:
    def __init__(self, r): self.r = r
    def result(self): return self.r


class Client:
    def wait_for_service(self, timeout_sec=None): return FAULT != "no_rpc"

    def call_async(self, req):
        body = {2018: {"current_mode": 1, "current_body_control": 2, "current_actions": []},
                2022: {"name": "K1", "version": "v1.6.0" if FAULT == "old_firmware" else "v1.7.4", "model": "K1", "serial_number": "SECRET-SERIAL"}}
        if req.msg.api_id not in body:
            forbidden(f"RPC {req.msg.api_id}")
        return Future(N(msg=N(status=0, body=json.dumps(body[req.msg.api_id]))))


class Node:
    cb = None
    def __init__(self, name): self.name = name
    def create_subscription(self, typ, topic, cb, qos): self.cb = cb if topic == "/low_state" else None
    def create_publisher(self, *a, **k): forbidden("create_publisher")
    def create_client(self, *a): return Client()
    def get_publishers_info_by_topic(self, topic): return [N(node_name="other_program")] if FAULT == "other_publisher" else []
    def destroy_node(self): pass


def ok(): return _st["ok"]
def init(*a, **k): _st["ok"] = True
def shutdown(): _st["ok"] = False
def create_node(name): return Node(name)
def spin_until_future_complete(node, fut, timeout_sec=None): pass
