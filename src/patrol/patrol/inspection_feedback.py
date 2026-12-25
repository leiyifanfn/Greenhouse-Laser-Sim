"""Feedback from an inspection path, independent of ROS and of camera coverage."""
from math import isfinite
from threading import RLock

class InspectionFeedback:
    """Collect distinct, ordered joint samples while one trajectory is in flight."""

    def __init__(self, names):
        self.names = tuple(names)
        self.lock = RLock()
        self.stamp = 0
        self.position = None
        self.path = None

    def update(self, msg, now_ns):
        with self.lock:
            if not set(self.names).intersection(msg.name):
                return
            self.position = None
            if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
                return
            values = dict(zip(msg.name, msg.position))
            if not all(k in values and isfinite(values[k]) for k in self.names):
                return
            t = msg.header.stamp
            stamp = t.sec * 1_000_000_000 + t.nanosec

            if stamp <= 0 or stamp < self.stamp or abs(now_ns - stamp) > 100_000_000:
                return
            q = tuple(values[k] for k in self.names)
            self.position = q
            if stamp == self.stamp:
                return
            self.stamp = stamp
            if self.path is None or stamp <= self.start:
                return

            for i in range(self.cursor, len(self.path)):
                if max(abs(a-b) for a, b in zip(q, self.path[i])) < self.tol:
                    self.hits[i] = stamp
                    self.cursor = i + 1
                    break

    def latest(self, now_ns):
        with self.lock:
            if not self.stamp or abs(now_ns - self.stamp) > 100_000_000:
                return None
            return self.position

    def begin(self, sols, start_ns, tol):
        with self.lock:
            self.path = [tuple(qp[0]) for qp in sols]
            self.start = max(start_ns, self.stamp)
            self.cursor = 0
            self.tol = tol
            self.hits = {}

    def finish(self):
        with self.lock:
            self.path = None
            return dict(self.hits)
