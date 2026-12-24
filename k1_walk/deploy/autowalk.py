"""Walk the real K1 with NO remote controller and NO built-in (firmware) walking program.

Runs on the robot (or on a PC on the robot's network with ROS 2 booster_interface),
from inside a booster_deploy checkout. It replaces booster_deploy's RemoteControlService
(joystick / remote / keyboard) with a scripted one:

  1. waits --custom-delay s, then requests CUSTOM mode (= keyboard 'x')
     -> firmware gives up all joint control; our process sends /joint_ctrl at 50 Hz
  2. waits --rl-delay s, then starts the policy        (= keyboard 'r')
  3. follows a velocity schedule "t:vx,vy,wz;t:vx,vy,wz;..." (t = s after RL start)
  4. after the schedule ends: commands zero velocity, then exits -> DAMPING mode
     (not the firmware walking mode), so no default program is ever used.

Ctrl+C at any time stops the controller and switches to damping.

SAFETY: first runs MUST be done with the robot hung from a gantry/harness,
feet just touching the ground. Keep a hand on Ctrl+C (or the e-stop).

Usage (on the robot):
  source .venv/bin/activate
  source /opt/booster/BoosterRos2Interface/install/setup.bash
  python /path/to/autowalk.py --task k1_walk --schedule "0:0,0,0;3:0.3,0,0;13:0,0,0;16:end" --i-have-a-harness
  (task k1_walk = Booster's official RL policy; k1_ppo_cpu = our CPU-trained policy)
"""
from __future__ import annotations

import argparse
import os
import pkgutil
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="k1_walk")
ap.add_argument("--booster-deploy", default=os.environ.get("BOOSTER_DEPLOY", "."))
ap.add_argument("--custom-delay", type=float, default=5.0)
ap.add_argument("--rl-delay", type=float, default=3.0)
ap.add_argument("--schedule", default="0:0,0,0;3:0.3,0,0;13:0,0,0;16:end")
ap.add_argument("--i-have-a-harness", action="store_true")
ap.add_argument("--mujoco", action="store_true", help="dry-run the same task in MuJoCo instead")
args = ap.parse_args()

sys.path.insert(0, os.path.abspath(args.booster_deploy))


def parse_schedule(s):
    out = []
    for item in s.split(";"):
        t, v = item.split(":")
        out.append((float(t), None if v.strip() == "end" else tuple(map(float, v.split(",")))))
    return sorted(out, key=lambda x: x[0])


SCHEDULE = parse_schedule(args.schedule)


class ScriptedRemote:
    """Drop-in replacement for booster_deploy RemoteControlService."""

    def __init__(self, *a, **k):
        self.t0 = time.time()
        self.rl_t0 = None
        self.vx = self.vy = self.vyaw = 0.0
        self.finished = threading.Event()
        print(f"[autowalk] schedule: {SCHEDULE}")

    # hints used by the controller
    def get_operation_hint(self):
        return "[autowalk] velocity follows the schedule; Ctrl+C = stop + damping"

    def get_custom_mode_operation_hint(self):
        return f"[autowalk] CUSTOM mode will be requested in {args.custom_delay:.1f} s"

    def get_rl_gait_operation_hint(self):
        return f"[autowalk] policy will start {args.rl_delay:.1f} s after CUSTOM mode"

    def start_custom_mode(self):
        if time.time() - self.t0 >= args.custom_delay:
            self.t_custom = time.time()
            return True
        time.sleep(0.05)
        return False

    def start_rl_gait(self):
        tc = getattr(self, "t_custom", self.t0)
        if time.time() - tc >= args.rl_delay:
            if self.rl_t0 is None:
                self.rl_t0 = time.time()
            return True
        time.sleep(0.05)
        return False

    def _cmd(self):
        if self.rl_t0 is None:
            return (0.0, 0.0, 0.0)
        t = time.time() - self.rl_t0
        cur = (0.0, 0.0, 0.0)
        for ts, v in SCHEDULE:
            if t >= ts:
                if v is None:
                    if not self.finished.is_set():
                        print("[autowalk] schedule finished -> stopping (damping)")
                        self.finished.set()
                        os.kill(os.getpid(), 2)  # SIGINT -> controller's clean shutdown
                    return (0.0, 0.0, 0.0)
                cur = v
        return cur

    def get_vx_cmd(self):
        return self._cmd()[0]

    def get_vy_cmd(self):
        return self._cmd()[1]

    def get_vyaw_cmd(self):
        return self._cmd()[2]

    def close(self):
        pass


def main():
    import tasks as tasks_pkg
    for mod in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod.name)
    from booster_deploy.utils.registry import get_task
    cfg = get_task(args.task)
    cfg.policy.device = "cpu"
    cfg.booster.exit_mode = "damping"  # never fall back to the firmware walking program
    if args.mujoco:
        from booster_deploy.controllers.mujoco_controller import MujocoController
        MujocoController(cfg).run()
        return
    if not args.i_have_a_harness:
        sys.exit("Refusing to start on the real robot without --i-have-a-harness (see SAFETY).")
    import booster_deploy.controllers.booster_robot_controller as brc
    brc.RemoteControlService = ScriptedRemote
    with brc.BoosterRobotPortal(cfg) as portal:
        portal.run()


if __name__ == "__main__":
    main()
