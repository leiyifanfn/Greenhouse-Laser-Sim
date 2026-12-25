"""Laser-axis tracking task; produces a bounded Cartesian velocity, not joint IK."""
import math

import numpy as np

def tracking_twist(target, tip, tool_origin, *, standoff=.30, gain=2.,
                   linear_limit=.02, angular_limit=.20, capture_limit=.03):
    target, tip, tool_origin = (np.asarray(v, dtype=float)
                                for v in (target, tip, tool_origin))
    if (target.shape != (3,) or tip.shape != (4, 4) or tool_origin.shape != (3,)
            or not all(np.isfinite(v).all() for v in (target, tip, tool_origin))):
        return dict(valid=False, reason='invalid_geometry')
    if not all(math.isfinite(v) and v > 0 for v in
               (standoff, gain, linear_limit, angular_limit, capture_limit)):
        return dict(valid=False, reason='invalid_limits')
    rotation = tip[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
        return dict(valid=False, reason='invalid_rotation')
    origin, axis = tip[:3, 3], rotation[:, 2]
    offset = target - origin
    distance = float(np.linalg.norm(offset))
    axial = float(axis @ offset)
    lateral = float(np.linalg.norm(offset - axial * axis))
    if distance <= 1e-9 or axial <= 0 or math.hypot(lateral, axial-standoff) > capture_limit:
        return dict(valid=False, reason='outside_local_capture', lateral_m=lateral,
                    axial_m=axial)
    angular = gain * np.cross(axis, offset/distance)
    angular *= min(1., angular_limit/max(float(np.linalg.norm(angular)), 1e-12))
    linear_tip = gain * (axial-standoff) * axis
    linear_tip *= min(1., linear_limit/max(float(np.linalg.norm(linear_tip)), 1e-12))

    linear = linear_tip - np.cross(angular, origin-tool_origin)

    scale = min(1., linear_limit/max(float(np.linalg.norm(linear)), 1e-12))
    linear *= scale
    angular *= scale
    return dict(valid=True, reason='tracking', linear=linear.tolist(),
                angular=angular.tolist(), lateral_m=lateral, axial_m=axial)
