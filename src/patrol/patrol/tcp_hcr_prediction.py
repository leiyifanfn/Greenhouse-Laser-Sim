"""Acquisition-stamped CV state and causal time-of-arrival projection."""
from dataclasses import dataclass
import math
from threading import Lock

import numpy as np

from .kalman_axis import CVKalmanAxis

@dataclass
class Track:
    axes: tuple
    stamp_ns: int
    samples: int

class SourceKalmanBank:
    """Update only from measured positions in a single simulation clock epoch."""

    def __init__(self, *, r, q, fresh_s, min_samples, innovation_limit_sq, max_horizon_s):
        scalars = (r, q, fresh_s, innovation_limit_sq, max_horizon_s)
        if (not all(math.isfinite(x) and x > 0 for x in scalars)
                or type(min_samples) is not int or min_samples < 3):
            raise ValueError('invalid stamped Kalman configuration')
        self.r, self.q = r, q
        self.fresh_ns = round(fresh_s * 1e9)
        self.min_samples = min_samples
        self.innovation_limit_sq = innovation_limit_sq
        self.max_horizon_ns = round(max_horizon_s * 1e9)
        self.lock = Lock()
        self.epoch = 0
        self.tracks = {}

    def _accept_epoch(self, epoch):
        if epoch < self.epoch:
            return False
        if epoch > self.epoch:
            self.tracks.clear()
            self.epoch = epoch
        return True

    def discard(self, target_id):
        with self.lock:
            self.tracks.pop(target_id, None)

    def observe(self, target_id, stamp_ns, receipt_ns, point, epoch):
        if len(point) != 3 or not all(math.isfinite(x) for x in point):
            return 'invalid_position'
        if stamp_ns <= 0 or not 0 <= receipt_ns - stamp_ns <= self.fresh_ns:
            return 'stale_or_future_observation'
        with self.lock:
            if not self._accept_epoch(epoch):
                return 'expired_epoch'
            track = self.tracks.get(target_id)
            if track is not None and stamp_ns <= track.stamp_ns:
                return 'duplicate_or_regressed_stamp'
            if track is None or stamp_ns - track.stamp_ns > 2_000_000_000:
                axes = tuple(CVKalmanAxis(self.r, self.q) for _ in range(3))
                for axis, value in zip(axes, point):
                    axis.init(value)
                self.tracks[target_id] = Track(axes, stamp_ns, 1)
                return 'initialized'
            dt = (stamp_ns - track.stamp_ns) * 1e-9
            distance_sq = 0.
            for axis, value in zip(track.axes, point):
                x, covariance = axis.project(max(dt, 1e-4))
                distance_sq += (value - x[0]) ** 2 / (covariance[0, 0] + self.r)
            if distance_sq > self.innovation_limit_sq:
                return 'innovation_rejected'
            for axis, value in zip(track.axes, point):
                axis.step(value, dt)
            track.stamp_ns = stamp_ns
            track.samples += 1
            return 'updated'

    def forecast(self, target_id, now_ns, arrival_ns, epoch):
        with self.lock:
            if not self._accept_epoch(epoch):
                return dict(ready=False, reason='expired_epoch')
            track = self.tracks.get(target_id)
            if track is None or track.samples < self.min_samples:
                return dict(ready=False, reason='source_state_not_ready')
            age_ns = now_ns - track.stamp_ns
            if not 0 <= age_ns <= self.fresh_ns:
                return dict(ready=False, reason='stale_or_future_state')
            if not 0 <= arrival_ns - now_ns <= self.max_horizon_ns:
                return dict(ready=False, reason='arrival_horizon_outside_budget')
            state_covariance = np.zeros((6, 6))
            position, velocity, projected, variances = [], [], [], []
            for i, axis in enumerate(track.axes):
                at_now, _ = axis.project(age_ns * 1e-9)
                x, covariance = axis.project((arrival_ns - track.stamp_ns) * 1e-9)
                state_covariance[np.ix_((i, i + 3), (i, i + 3))] = axis.P
                position.append(float(at_now[0]))
                velocity.append(float(at_now[1]))
                projected.append(float(x[0]))
                variances.append(float(covariance[0, 0]))
            return dict(
                ready=True, reason='source_cv_forecast', target=projected,
                target_id=target_id, epoch=epoch, sample_count=track.samples,
                source_stamp_ns=track.stamp_ns, source_age_s=age_ns * 1e-9,
                decision_stamp_ns=now_ns, estimated_arrival_stamp_ns=arrival_ns,
                decision_position_m=position, velocity_m_per_sim_s=velocity,
                covariance_at_source=state_covariance.tolist(),
                predicted_position_variance_m2=variances,
                predicted_position_sigma_max_m=math.sqrt(max(variances)))

def estimated_arrival_ns(now_ns, trajectory_sim_s, planner_wall_s, handoff_wall_s,
                         wall_per_sim):
    """Convert only future wall intervals. Trajectory duration is already sim time."""
    if (not all(math.isfinite(x) and x >= 0 for x in
                (trajectory_sim_s, planner_wall_s, handoff_wall_s))
            or not math.isfinite(wall_per_sim) or wall_per_sim <= 0):
        raise ValueError('invalid timing model')
    remaining_sim_s = trajectory_sim_s + (planner_wall_s + handoff_wall_s) / wall_per_sim
    return now_ns + round(remaining_sim_s * 1e9)
