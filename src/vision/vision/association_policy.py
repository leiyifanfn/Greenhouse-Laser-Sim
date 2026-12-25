"""Policies for existing per-frame canonical association."""

import math

def validate_policy(policy):
    if policy not in ('legacy', 'reject_occupied_nearest', 'frame_nearest_cost'):
        raise ValueError('unsupported association_policy: ' + str(policy))
    return policy

def select_target(point, canonical, used_ids, threshold, policy='legacy'):
    validate_policy(policy)
    if policy == 'frame_nearest_cost':
        raise ValueError('frame_nearest_cost requires frame selection')
    best_id, best_d2 = None, threshold ** 2
    for pid, xyz in canonical.items():
        if policy == 'legacy' and pid in used_ids:
            continue
        d2 = sum((a - b) ** 2 for a, b in zip(point, xyz))
        if d2 < best_d2:
            best_id, best_d2 = pid, d2
    if policy == 'reject_occupied_nearest' and best_id in used_ids:
        return None, best_d2
    return best_id, best_d2

def select_frame_targets(points, canonical, threshold, tie_breakers=None):
    "Choose one lowest-cost observation for each observation's nearest ID."
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError('frame association threshold must be positive and finite')
    keys = tie_breakers or {}

    def metadata_key(index):
        return keys(index) if callable(keys) else keys.get(index, '')

    anchors = [(pid, tuple(xyz)) for pid, xyz in sorted(canonical.items())
               if len(xyz) == 3 and all(math.isfinite(x) for x in xyz)]
    decisions = {}
    winners = {}
    for index, xyz in points.items():
        point = tuple(xyz)
        entry = dict(order=index, nearest_id=None, distance_m=None,
                     selected_id=None, reason='invalid_point')
        decisions[index] = entry
        if len(point) != 3 or not all(math.isfinite(x) for x in point):
            continue
        if not anchors:
            entry['reason'] = 'no_canonical_targets'
            continue
        distance2, pid = min((sum((a - b) ** 2 for a, b in zip(point, anchor)), pid)
                            for pid, anchor in anchors)
        entry.update(nearest_id=pid, distance_m=math.sqrt(distance2))
        if distance2 >= threshold ** 2:
            entry['reason'] = 'outside_gate'
            continue
        rank = (distance2, point)
        entry['reason'] = 'better_same_frame_candidate'
        previous = winners.get(pid)
        if previous is None or rank < previous[0] or (
                rank == previous[0]
                and metadata_key(index) < metadata_key(previous[1])):
            winners[pid] = (rank, index)
    matches = {}
    for pid, (rank, index) in winners.items():
        matches[index] = (pid, rank[0])
        decisions[index].update(selected_id=pid, reason='selected')
    return dict(matches=matches, decisions=[decisions[i] for i in sorted(decisions)])
