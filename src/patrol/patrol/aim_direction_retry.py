"""Bounded global aim alternative; collision planning remains mandatory."""
import math
import numpy as np
from .visual_refine import aligned_rotation

def shoulderward_pose(tool_pose, tool_from_tip, shoulder, standoff, turn_rad):
    tool_pose = np.asarray(tool_pose, dtype=float)
    tool_from_tip = np.asarray(tool_from_tip, dtype=float)
    shoulder = np.asarray(shoulder, dtype=float)
    for matrix in (tool_pose, tool_from_tip):
        if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
                not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-9) or
                not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6) or
                np.linalg.det(matrix[:3, :3]) < .999999):
            raise ValueError('invalid rigid transform')
    if (shoulder.shape != (3,) or not np.isfinite(shoulder).all() or
            not math.isfinite(standoff) or standoff <= 0 or
            not math.isfinite(turn_rad) or not 0 < turn_rad <= math.pi/12 + 1e-12):
        raise ValueError('invalid bounded aiming geometry')
    tip = tool_pose @ tool_from_tip
    direction = tip[:3, 2]
    anchor = tip[:3, 3] + standoff * direction
    radial = anchor - shoulder
    if np.linalg.norm(radial) < 1e-9:
        raise ValueError('target coincides with shoulder')
    radial /= np.linalg.norm(radial)
    angle = math.acos(float(np.clip(direction @ radial, -1., 1.)))
    cross = np.cross(direction, radial)
    if np.linalg.norm(cross) < 1e-9:
        raise ValueError('no unique shoulderward direction')
    turn = min(turn_rad, angle)
    axis = cross / np.linalg.norm(cross)
    next_direction = math.cos(turn)*direction + math.sin(turn)*np.cross(axis, direction)
    candidate = tip.copy()
    candidate[:3, :3] = aligned_rotation(tip[:3, :3], next_direction, turn_rad + 1e-10)
    candidate[:3, 3] = anchor - standoff * next_direction
    return candidate @ np.linalg.inv(tool_from_tip), {
        'turn_rad': turn, 'standoff_m': standoff, 'anchor_base_m': anchor.tolist(),
        'anchor_preservation_error_m': float(np.linalg.norm(
            candidate[:3, 3] + standoff*candidate[:3, 2] - anchor)),
    }
