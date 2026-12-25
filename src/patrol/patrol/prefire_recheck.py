"""Pure, default-off prefire beam containment decision."""

import math

from patrol.reuse_guard import reuse_decision

def prefire_decision(observations, arrival_ns, now_ns, tip, axis,
                     width, sigma, k, depth_min, depth_max,
                     required_count, fresh_s):
    if required_count < 1 or not math.isfinite(fresh_s) or fresh_s <= 0:
        raise ValueError('invalid prefire observation requirements')
    if arrival_ns is None or now_ns is None:
        return dict(ready=False, allow=False, reason='missing_time', count=0)
    cutoff = now_ns - int(fresh_s * 1_000_000_000)
    recent = []
    last_stamp = None
    for stamp, position in observations:
        if arrival_ns < stamp <= now_ns and stamp >= cutoff and stamp != last_stamp:
            recent.append((stamp, position))
            last_stamp = stamp
    if len(recent) < required_count:
        return dict(ready=False, allow=False,
                    reason='insufficient_fresh_observations', count=len(recent))
    decisions = [reuse_decision(tip, axis, position, width, sigma, k,
                                depth_min, depth_max)
                 for _, position in recent[-required_count:]]
    reasons = [decision['reason'] for decision in decisions]
    last = decisions[-1]
    if all(decision['allow'] for decision in decisions):
        return dict(ready=True, allow=True, reason='accepted',
                    count=required_count, **{key: last[key] for key in
                    ('lateral_m', 'axial_m', 'lateral_limit_m')})
    if all(not decision['allow'] for decision in decisions):
        reason = reasons[0] if len(set(reasons)) == 1 else 'mixed_violation'
        return dict(ready=True, allow=False, reason=reason,
                    count=required_count, **{key: last.get(key) for key in
                    ('lateral_m', 'axial_m', 'lateral_limit_m')})
    return dict(ready=False, allow=False, reason='inconsistent_observations',
                count=required_count)

def prefire_action(decision, replan, attempt, max_replans):
    if decision.get('allow'):
        return 'fire'
    if (decision.get('ready') and replan and attempt < max_replans and
            decision.get('reason') in ('lateral', 'depth_near', 'depth_far')):
        return 'replan'
    return 'skip'
