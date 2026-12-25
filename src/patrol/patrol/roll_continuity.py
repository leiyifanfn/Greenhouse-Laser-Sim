"""Pure diagnostics for the optional global aiming roll reference."""

import math

import numpy as np

def _finite_matrix(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    return matrix

def _finite_point(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        return None
    return point

def rotation_delta_rad(first, second):
    """Return the unsigned angle between two finite rotation matrices, or None."""
    first, second = _finite_matrix(first), _finite_matrix(second)
    if first is None or second is None:
        return None
    cosine = (np.trace(first.T @ second) - 1.0) / 2.0
    return float(math.acos(float(np.clip(cosine, -1.0, 1.0))))

def roll_reference_diagnostic(pid, stamp_ns, timebasis, current_tip, target,
                              current_rotation, old_rotation, new_rotation,
                              applied, old_tip_goal, new_tip_goal):
    """Make a JSON-safe, finite-aware record without influencing control."""
    current_tip, target = _finite_point(current_tip), _finite_point(target)
    old_tip_goal, new_tip_goal = (_finite_point(old_tip_goal),
                                  _finite_point(new_tip_goal))
    current_rotation = _finite_matrix(current_rotation)
    old_rotation, new_rotation = (_finite_matrix(old_rotation),
                                  _finite_matrix(new_rotation))
    axis_position_delta_m = (None if old_tip_goal is None or new_tip_goal is None
                             else float(np.linalg.norm(old_tip_goal - new_tip_goal)))
    return {
        'pid': int(pid),
        'stamp_ns': int(stamp_ns),
        'timebasis': str(timebasis),
        'world_current_tip_xyz': None if current_tip is None else current_tip.tolist(),
        'world_target_xyz': None if target is None else target.tolist(),
        'old_tip_goal_xyz': None if old_tip_goal is None else old_tip_goal.tolist(),
        'new_tip_goal_xyz': None if new_tip_goal is None else new_tip_goal.tolist(),
        'current_R': None if current_rotation is None else current_rotation.tolist(),
        'old_R': None if old_rotation is None else old_rotation.tolist(),
        'new_R': None if new_rotation is None else new_rotation.tolist(),
        'applied': bool(applied),
        'old_new_orientation_delta_rad': rotation_delta_rad(old_rotation, new_rotation),
        'current_old_orientation_delta_rad': rotation_delta_rad(current_rotation, old_rotation),
        'current_new_orientation_delta_rad': rotation_delta_rad(current_rotation, new_rotation),
        'old_new_axis_delta': (None if old_rotation is None or new_rotation is None else
                               float(np.linalg.norm(old_rotation[:, 2] - new_rotation[:, 2]))),
        'axis_position_delta_m': axis_position_delta_m,
    }

def global_roll_limit(aim, simulated):
    """Validate the opt-in global geometry range; local alignment is separate."""
    value = aim.get('global_roll_max_axis_change_rad', .25)
    if isinstance(value, bool):
        raise ValueError('global roll range must be a finite angle')
    try:
        limit = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError('global roll range must be a finite angle') from error
    if not math.isfinite(limit) or not 0 < limit <= math.pi / 2:
        raise ValueError('global roll range must be within (0, pi/2]')
    if limit > .25 and (aim.get('global_roll_continuity_enabled') is not True or
                        aim.get('mode') != 'predict_replan' or not simulated):
        raise ValueError('extended global roll range requires explicit simulated predict_replan comparison')
    return limit
