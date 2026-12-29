import time
from . import FAULT, low_state


class ExternalShutdownException(Exception): pass


class SingleThreadedExecutor:
    next = t0 = 0
    def add_node(self, n): self.n = n
    def shutdown(self): pass

    def spin_once(self, timeout_sec=None):
        self.t0 = self.t0 or time.monotonic()
        if FAULT == "silent" or (FAULT == "cut" and time.monotonic() - self.t0 > 1.5):
            return time.sleep(timeout_sec)
        self.next = max(self.next + (.05 if FAULT == "slow" else .002), time.perf_counter() - .01)
        time.sleep(max(0, self.next - time.perf_counter()))
        self.n.cb(low_state())
