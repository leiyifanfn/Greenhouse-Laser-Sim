"""Select a causal RGB-D target for one bounded prefire correction."""

import math
import statistics

import numpy as np

def aligned_rotation(current, direction, max_angle_rad=.25):
    current = np.asarray(current, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if (current.shape != (3, 3) or direction.shape != (3,) or
            not np.isfinite(current).all() or not np.isfinite(direction).all() or
            not np.allclose(current.T @ current, np.eye(3), atol=1e-5) or
            np.linalg.det(current) < .999 or np.linalg.norm(direction) < 1e-9):
        raise ValueError('invalid local orientation geometry')
    direction = direction / np.linalg.norm(direction)
    axis = current[:, 2]
    cosine = float(np.clip(axis @ direction, -1., 1.))
    if math.acos(cosine) > max_angle_rad:
        raise ValueError('local orientation change exceeds bound')
    cross = np.cross(axis, direction)
    x, y, z = cross
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return (np.eye(3) + skew + skew @ skew / (1. + cosine)) @ current

def source_target(observations, arrival_ns, now_ns, required_count, fresh_s):
    if required_count < 1 or not math.isfinite(fresh_s) or fresh_s <= 0:
        raise ValueError('invalid source observation requirements')
    if arrival_ns is None or now_ns is None:
        return dict(ready=False, reason='missing_time', count=0)
    cutoff = now_ns - int(fresh_s * 1_000_000_000)
    recent = {}
    for stamp, position in observations:
        if not arrival_ns < stamp <= now_ns or stamp < cutoff:
            continue
        try:
            point = tuple(float(value) for value in position)
        except (TypeError, ValueError):
            continue
        if len(point) != 3 or not all(math.isfinite(value) for value in point):
            continue
        recent[stamp] = point
    frames = sorted(recent.items())[-required_count:]
    cohort = dict(source_stamps_ns=[row[0] for row in frames],
                  source_positions=[row[1] for row in frames],
                  newest_age_s=(now_ns-frames[-1][0])*1e-9 if frames else None)
    if len(frames) < required_count:
        return dict(ready=False, reason='insufficient_fresh_source_positions',
                    count=len(frames), **cohort)
    point = tuple(statistics.median(row[1][axis] for row in frames)
                  for axis in range(3))
    spread = max(math.dist(row[1], point) for row in frames)
    return dict(ready=True, reason='accepted', count=len(frames),
                position=point, spread_m=spread, **cohort)
