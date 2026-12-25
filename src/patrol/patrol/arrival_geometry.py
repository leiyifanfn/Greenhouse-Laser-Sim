"""Arrival diagnostics in the measured beam frame; no control decisions."""

import math

def arrival_tf_timing(now_ns, stamp_ns, max_age_s=0.1):
    if not math.isfinite(max_age_s) or max_age_s <= 0:
        raise ValueError('arrival TF age limit must be positive')
    age_ns = now_ns - stamp_ns
    return dict(arrival_clock_s=now_ns / 1e9, arrival_tf_stamp_s=stamp_ns / 1e9,
                arrival_tf_age_s=age_ns / 1e9,
                arrival_tf_valid=0 <= age_ns <= round(max_age_s * 1e9))

def arrival_components(tip, axis, anchor, target):
    vectors = [tuple(float(x) for x in v) for v in (tip, axis, anchor, target)]
    if any(len(v) != 3 or not all(math.isfinite(x) for x in v) for v in vectors):
        raise ValueError('arrival vectors must contain three finite coordinates')
    tip, axis, anchor, target = vectors
    norm = math.sqrt(sum(x * x for x in axis))
    if norm <= 1e-12:
        raise ValueError('beam axis must be nonzero')
    axis = tuple(x / norm for x in axis)

    def project(vector):
        axial = sum(x * b for x, b in zip(vector, axis))
        lateral = tuple(x - axial * b for x, b in zip(vector, axis))
        return axial, lateral

    anchor_axial, anchor_lat = project(tuple(a - t for a, t in zip(anchor, tip)))
    residual_axial, residual_lat = project(tuple(t - a for t, a in zip(target, anchor)))
    target_lat = tuple(a + r for a, r in zip(anchor_lat, residual_lat))
    return {
        'beam_anchor_axial': anchor_axial,
        'beam_anchor_lateral': math.sqrt(sum(x * x for x in anchor_lat)),
        'target_anchor_axial': residual_axial,
        'target_anchor_lateral': math.sqrt(sum(x * x for x in residual_lat)),
        'beam_anchor_lateral_vec': anchor_lat,
        'target_anchor_lateral_vec': residual_lat,
        'beam_axis_arr': axis,
        'beam_target_lateral_reconstructed': math.sqrt(sum(x * x for x in target_lat)),
    }
