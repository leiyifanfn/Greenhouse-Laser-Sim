"""Experimental stationary lock gate; no truth or prediction inputs."""
import math

def consistent_lock(samples, now, stationary_since, *, window_s, min_samples,
                    tolerance_m):
    if not (math.isfinite(window_s) and window_s > 0 and
            math.isfinite(tolerance_m) and tolerance_m > 0 and
            isinstance(min_samples, int) and min_samples >= 2):
        raise ValueError("gate requires positive window/tolerance and >=2 samples")
    points = [p for t, p in samples
              if max(stationary_since, now - window_s) <= t <= now]
    if len(points) < min_samples:
        return None, "insufficient_samples"
    if any(len(p) != 3 or not all(math.isfinite(v) for v in p) for p in points):
        return None, "invalid_position"
    spread = max(math.dist(a, b) for a in points for b in points)
    if spread > tolerance_m:
        return None, "unstable_window"

    return points[-1], "accepted"
