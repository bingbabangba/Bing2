"""Walk a real Booster K1 without the remote controller and without the firmware's walking mode.

Drives booster_deploy with a scripted "remote":
  0. asks the firmware for PREPARE (static two-foot stand) over RPC   [skip: --no-prepare]
  1. after --custom-delay s asks for CUSTOM: from here only our process commands the joints
  2. after --rl-delay s starts the policy and follows --schedule
  3. at "end" (or Ctrl+C) leaves CUSTOM into --exit (damping | prepare), never into WALKING

Schedule: "t:vx,vy,wz;...;t:end"  -- t in s after policy start, speeds in REAL units (m/s, rad/s).

SAFETY
  * NOT tested on a real robot. Tested only against fake_robot.py (MuJoCo + stubbed ROS 2).
  * First runs: robot in a harness that can carry its full weight, nobody within reach.
  * --exit damping makes all joints limp: a robot that is not in a harness WILL collapse.
  * --exit prepare keeps it standing, but falls back to damping if the trunk is tilted.
  * Losing the SSH session kills this process; run it inside tmux.

On the robot, from the booster_deploy checkout:
  source .venv/bin/activate && source /opt/booster/BoosterRos2Interface/install/setup.bash
  python autowalk.py --task k1_walk --i-have-a-harness
"""
from __future__ import annotations

import argparse
import math
import os
import pkgutil
import sys
import time

PREPARE = 1  # booster::robot::RobotMode::kPrepare


def parse_schedule(text):
    out = []
    for item in text.split(";"):
        t, v = item.split(":")
        v = None if v.strip() == "end" else tuple(float(x) for x in v.split(","))
        if v is not None and len(v) != 3:
            raise ValueError(f"need vx,vy,wz in {item!r}")
        out.append((float(t), v))
    ts = [t for t, _ in out]
    if ts != sorted(ts):
        raise ValueError("schedule times must increase")
    if len(out) < 2 or out[-1][1] is not None or any(v is None for _, v in out[:-1]):
        raise ValueError("schedule must finish with exactly one 't:end'")
    if any(out[-2][1]) or out[-1][0] - out[-2][0] < 1.5:
        raise ValueError("schedule must command 0,0,0 for at least 1.5 s before 'end'")
    return out


class ScriptedRemote:
    """Replaces booster_deploy's RemoteControlService.

    booster_deploy expects NORMALIZED stick values in [-1, 1] from get_v*_cmd() and multiplies
    them by the task's velocity limits, so the schedule's m/s must be divided by those limits.
    """

    def __init__(self, schedule, limits, custom_delay, rl_delay):
        self.schedule, self.lim = schedule, limits
        self.custom_delay, self.rl_delay = custom_delay, rl_delay
        self.t_ready = self.t_custom = self.t_rl = None
        self.on_finish = lambda: None
        for t, v in schedule:
            if v is not None and any(abs(x) > 1 + 1e-9 for x in self._normalize(v)):
                raise ValueError(f"speed {v} at t={t} exceeds the policy's limits {limits}")

    def _normalize(self, v):
        f, b, y, w = self.lim
        return (v[0] / (f if v[0] >= 0 else b), v[1] / y, v[2] / w)

    def get_custom_mode_operation_hint(self):
        return f"[autowalk] CUSTOM mode in {self.custom_delay} s (Ctrl+C to abort)"

    def get_rl_gait_operation_hint(self):
        return f"[autowalk] policy starts {self.rl_delay} s after CUSTOM"

    def get_operation_hint(self):
        return f"[autowalk] running schedule {self.schedule}; Ctrl+C = stop"

    def start_custom_mode(self):
        now = time.monotonic()
        self.t_ready = self.t_ready or now
        if now - self.t_ready < self.custom_delay:
            return False
        self.t_custom = now
        return True

    def start_rl_gait(self):
        now = time.monotonic()
        if now - self.t_custom < self.rl_delay:
            return False
        self.t_rl = self.t_rl or now
        return True

    def _cmd(self):
        if self.t_rl is None:
            return (0.0, 0.0, 0.0)
        t, cur = time.monotonic() - self.t_rl, (0.0, 0.0, 0.0)
        for ts, v in self.schedule:
            if t >= ts:
                if v is None:
                    self.on_finish()
                    return (0.0, 0.0, 0.0)
                cur = v
        return self._normalize(cur)

    def get_vx_cmd(self):
        return self._cmd()[0]

    def get_vy_cmd(self):
        return self._cmd()[1]

    def get_vyaw_cmd(self):
        return self._cmd()[2]

    def close(self):
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="k1_walk", help="k1_walk (Booster), k1_walk_ft (fine-tuned, Exp5) or k1_ppo_cpu (Exp4)")
    ap.add_argument("--booster-deploy", default=os.environ.get("BOOSTER_DEPLOY", "."))
    ap.add_argument("--custom-delay", type=float, default=5.0)
    ap.add_argument("--rl-delay", type=float, default=3.0)
    ap.add_argument("--schedule", default="0:0,0,0;3:0.3,0,0;13:0,0,0;16:end")
    ap.add_argument("--exit", choices=("damping", "prepare"), default="damping")
    ap.add_argument("--no-prepare", action="store_true")
    ap.add_argument("--i-have-a-harness", action="store_true")
    args = ap.parse_args(argv)
    schedule = parse_schedule(args.schedule)
    if not args.i_have_a_harness:
        sys.exit("Refusing to start without --i-have-a-harness (read SAFETY in this file).")

    sys.path.insert(0, os.path.abspath(args.booster_deploy))
    import tasks as tasks_pkg
    for mod in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod.name)
    from booster_deploy.utils.registry import get_task
    import booster_deploy.controllers.booster_robot_controller as brc

    cfg = get_task(args.task)
    cfg.policy.device = "cpu"
    cfg.booster.exit_mode = args.exit
    vc = cfg.vel_command
    remote = ScriptedRemote(schedule, (vc.vx_forward_max or vc.vx_max, vc.vx_backward_max or vc.vx_max,
                                       vc.vy_max, vc.vyaw_max), args.custom_delay, args.rl_delay)
    brc.RemoteControlService = lambda *a, **k: remote

    class Portal(brc.BoosterRobotPortal):
        def _change_robot_mode(self, name):
            if name == "walking":
                raise RuntimeError("autowalk never enters the firmware WALKING mode")
            if name != "prepare":
                return super()._change_robot_mode(name)
            roll, pitch, _ = self.synced_state.read()[0]["root_rpy_w"]
            if math.cos(roll) * math.cos(pitch) < 0.8:
                self.logger.error("Trunk is tilted; using damping instead of prepare")
                return super()._change_robot_mode("damping")
            for _ in range(20):
                self._call_booster_rpc(brc._LOC_API_CHANGE_MODE, {"mode": PREPARE})
                ok, st = self._call_booster_rpc(brc._LOC_API_GET_STATUS)
                if ok and st and int(st.get("current_mode", -1)) == PREPARE:
                    return True
                time.sleep(0.5)
            return False

    with Portal(cfg) as portal:
        remote.on_finish = portal.exit_event.set
        if not args.no_prepare:
            if not portal.low_state_received_event.wait(10):
                sys.exit("No /low_state from the robot; nothing was commanded.")
            if not portal.rpc_service_client.wait_for_service(timeout_sec=15.0) or \
                    not portal._change_robot_mode("prepare"):
                sys.exit("Could not enter PREPARE; stopping.")
        portal.run()


if __name__ == "__main__":
    main()
