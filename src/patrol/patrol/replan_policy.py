"""Pure decision helpers for bounded execution-phase visual re-observation."""

from __future__ import annotations

import math

def geometry_decision(elapsed_s, nominal_s, window_s, tip, observation, target,
                      target_width_m, lateral_sigma_m, coverage_k,
                      depth_min_m, depth_max_m, lateral_cap_m=None,
                      uncertainty_record_only=False):
    """Evaluate lateral body containment and axial working distance separately."""
    remaining = max(0.0, float(nominal_s) - float(elapsed_s))
    if remaining > max(0.0, float(window_s)):
        return {"evaluate": False, "remaining_s": remaining}
    if tip is None or observation is None or target is None:
        return {"evaluate": False, "remaining_s": remaining}
    try:
        tip = tuple(float(v) for v in tip)
        observation = tuple(float(v) for v in observation)
        target = tuple(float(v) for v in target)
        if any(len(p) != 3 or not all(math.isfinite(v) for v in p)
               for p in (tip, observation, target)):
            return {"evaluate": False, "remaining_s": remaining}
        axis = tuple(b - a for a, b in zip(tip, target))
        axis_norm = math.sqrt(sum(v * v for v in axis))
        if axis_norm <= 1e-9:
            return {"evaluate": False, "remaining_s": remaining}
        axis = tuple(v / axis_norm for v in axis)
        obs_vec = tuple(b - a for a, b in zip(tip, observation))
        axial = sum(a * b for a, b in zip(obs_vec, axis))
        lateral_vec = tuple(v - axial * a for v, a in zip(obs_vec, axis))
        lateral = math.sqrt(sum(v * v for v in lateral_vec))
    except (TypeError, ValueError):
        return {"evaluate": False, "remaining_s": remaining}

    body_radius = 0.5 * float(target_width_m)
    uncertainty = float(coverage_k) * float(lateral_sigma_m)
    configured_margin = body_radius - uncertainty
    lateral_limit = body_radius if uncertainty_record_only else configured_margin
    if uncertainty_record_only and lateral_cap_m is None:
        raise ValueError('record-only uncertainty requires a lateral cap')
    if lateral_cap_m is not None:
        lateral_cap_m = float(lateral_cap_m)
        if not math.isfinite(lateral_cap_m) or lateral_cap_m <= 0:
            raise ValueError('lateral_cap_m must be positive and finite')
        if uncertainty_record_only and lateral_cap_m > .003:
            raise ValueError('record-only uncertainty requires cap <= 3 mm')
        lateral_limit = min(lateral_limit, lateral_cap_m)
    if lateral_limit < 0.0:
        reason = "uncertainty_limited"
    elif lateral > lateral_limit:
        reason = "lateral"
    elif axial < float(depth_min_m):
        reason = "depth_near"
    elif axial > float(depth_max_m):
        reason = "depth_far"
    else:
        reason = None
    return {
        "evaluate": True,
        "remaining_s": remaining,
        "trigger": reason is not None,
        "reason": reason,
        "lateral_m": lateral,
        "lateral_limit_m": lateral_limit,
        "configured_lateral_cap_m": lateral_cap_m,
        "uncertainty_m": uncertainty,
        "uncertainty_record_only": bool(uncertainty_record_only),
        "configured_uncertainty_margin_m": configured_margin,
        "axial_m": axial,
    }
