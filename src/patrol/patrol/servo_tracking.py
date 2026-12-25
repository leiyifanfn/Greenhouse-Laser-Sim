"""Causal source-frame and geometry gate for the opt-in local tracking loop."""
import math

import numpy as np

from patrol.reuse_guard import reuse_decision
from patrol.servo_task import tracking_twist
from patrol.visual_refine import source_target

def local_fire_cap(value, replan_cap=.003):
    if value is None:
        return min(.003, replan_cap)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or not 0 < value <= min(.003, replan_cap)):
        raise ValueError('local fire cap must be positive and no wider than the replanning cap or 3 mm')
    return float(value)

def tracking_sample(observations, arrival_ns, now_ns, tip, tool_origin, *,
                    width=.01, sigma=.035, k=2.448, cap=.003, fresh_s=.5,
                    count=3, depth_min=.28, depth_max=.32, standoff=.30,
                    record_only=False, capture=.03, gain=2., fire_cap=None):
    if (count != 3 or fresh_s != .5 or not math.isfinite(cap) or
            not 0 < cap <= .003 or not isinstance(record_only, bool)):
        raise ValueError('local tracking retains three frames, 0.5 s and <=3 mm')
    fire_limit = local_fire_cap(fire_cap, cap)
    observed = source_target(observations, arrival_ns, now_ns, count, fresh_s)
    cohort = dict(frame_count=observed['count'],
                  source_stamps_ns=observed.get('source_stamps_ns', []),
                  source_age_s=observed.get('newest_age_s'))
    if not observed['ready']:
        return dict(valid=False, aligned=False, reason=observed['reason'], **cohort)
    if observed['spread_m'] > width:
        return dict(valid=False, aligned=False, reason='inconsistent_source_positions',
                    spread_m=observed['spread_m'], **cohort)
    task = tracking_twist(observed['position'], tip, tool_origin,
                          standoff=standoff, capture_limit=capture, gain=gain)
    if not task['valid']:
        return dict(task, aligned=False, position=list(observed['position']), **cohort)
    tip = np.asarray(tip)
    configured = reuse_decision(tip[:3, 3], tip[:3, 2], observed['position'],
                                width, sigma, k, depth_min, depth_max)
    if configured['reason'] == 'invalid_geometry':
        return dict(valid=False, aligned=False, reason='invalid_geometry')
    limit = min(cap, fire_limit, width/2 if record_only else configured['lateral_limit_m'])
    if limit < 0:
        return dict(valid=False, aligned=False, reason='uncertainty_limited',
                    configured_margin_m=configured['lateral_limit_m'])
    gates = [reuse_decision(tip[:3, 3], tip[:3, 2], position,
                           width, 0. if record_only else sigma, k,
                           depth_min, depth_max)
             for position in observed['source_positions']]
    aligned = all(gate['allow'] and gate['lateral_m'] <= limit for gate in gates)
    source_gates = [dict(source_stamp_ns=stamp,
                         lateral_m=gate.get('lateral_m'), axial_m=gate.get('axial_m'),
                         allow=gate['allow'] and gate['lateral_m'] <= limit,
                         reason=(gate['reason'] if not gate['allow'] else
                                 'lateral_cap' if gate['lateral_m'] > limit else 'accepted'))
                    for stamp, gate in zip(observed['source_stamps_ns'], gates)]
    return dict(task, aligned=aligned, position=list(observed['position']),
                source_gates=source_gates,
                lateral_limit_m=limit, configured_margin_m=configured['lateral_limit_m'],
                uncertainty_record_only=record_only,
                newest_stamp_ns=observed['source_stamps_ns'][-1], **cohort)
