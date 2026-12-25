"""Bounded exact-stamp pairing with monotonic arrival deadlines."""
from collections import Counter, OrderedDict
import math
from threading import RLock

def validate_input_queue_depth(value):
    if type(value) is not int or not 1 <= value <= 10:
        raise ValueError('input_queue_depth must be an integer from 1 to 10')
    return value

def sensor_input_qos(depth, best_effort=False):
    """Opt-in nonblocking sensor delivery; legacy integer QoS stays unchanged."""
    depth = validate_input_queue_depth(depth)
    if type(best_effort) is not bool:
        raise ValueError('input_best_effort must be a boolean')
    if not best_effort:
        return depth
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    return QoSProfile(depth=depth, reliability=ReliabilityPolicy.BEST_EFFORT)

class ExactInputPairer:
    def __init__(self, capacity=4, wait_s=0.5, policy='oldest'):
        if isinstance(capacity, bool) or int(capacity) != capacity or capacity < 1:
            raise ValueError('capacity must be a positive integer')
        if not math.isfinite(wait_s) or wait_s <= 0:
            raise ValueError('wait_s must be finite and positive')
        if policy not in ('oldest', 'latest'):
            raise ValueError('pairing policy must be oldest or latest')
        self.policy = policy
        self.capacity, self.wait_s = int(capacity), wait_s
        self.rgb, self.depth = OrderedDict(), OrderedDict()
        self.counts = Counter()
        self.last_consumed = -1

        self._lock = RLock()

    def add(self, stream, stamp, message, now):
        if stream not in ('rgb', 'depth'):
            raise ValueError('unknown stream')
        with self._lock:
            self.counts[stream + '_received'] += 1
            if stamp <= self.last_consumed:
                self.counts[stream + '_old'] += 1
                return
            queue = getattr(self, stream)
            if stamp in queue:
                self.counts[stream + '_duplicate'] += 1
                return
            queue[stamp] = (message, now)
            while len(queue) > self.capacity:
                queue.popitem(last=False)
                self.counts[stream + '_overflow'] += 1

    def pop(self, now):
        with self._lock:
            for queue, name in ((self.rgb, 'rgb'), (self.depth, 'depth')):
                for stamp, (_, arrived) in list(queue.items()):
                    if now - arrived > self.wait_s:
                        del queue[stamp]
                        self.counts[name + '_expired'] += 1
            common = sorted(self.rgb.keys() & self.depth.keys())
            if not common:
                return None
            stamp = common[-1] if self.policy == 'latest' else common[0]
            rgb = self.rgb.pop(stamp)[0]
            depth = self.depth.pop(stamp)[0]
            self.last_consumed = stamp
            for queue, name in ((self.rgb, 'rgb'), (self.depth, 'depth')):
                for old in list(queue):
                    if old <= stamp:
                        del queue[old]
                        self.counts[name + '_superseded'] += 1
            self.counts['paired'] += 1
            return rgb, depth

    def snapshot(self):
        with self._lock:
            return dict(self.counts, rgb_buffered=len(self.rgb), depth_buffered=len(self.depth))

def validate_detection_period(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not .02 <= value <= 1.):
        raise ValueError('detection period must be finite and within 0.02..1 s')
    return float(value)
