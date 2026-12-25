"""Pure helpers for ranging evidence and view-validity checks."""

import json

def summarize_target_association(candidates, selected_index=None, gate_m=0.15):
    'Summarize target-relative candidates without changing association.'
    if gate_m <= 0.0:
        raise ValueError('gate_m must be positive')
    if selected_index is not None and not 0 <= selected_index < len(candidates):
        raise ValueError('selected_index is outside candidates')
    eligible = [
        (index, candidate) for index, candidate in enumerate(candidates)
        if float(candidate['distance_m']) < gate_m
    ]
    best = min(eligible, key=lambda item: (float(item[1]['distance_m']), item[0])) \
        if eligible else None
    serialized_candidates = []
    for index, candidate in enumerate(candidates):
        distance_m = float(candidate['distance_m'])
        serialized_candidates.append({
            'order': index + 1,
            'distance_m': distance_m,
            'confidence': (float(candidate['confidence'])
                           if candidate.get('confidence') is not None else None),
            'bbox_cx': candidate.get('bbox_cx'),
            'bbox_cy': candidate.get('bbox_cy'),
            'bbox_w': candidate.get('bbox_w'),
            'bbox_h': candidate.get('bbox_h'),
            'inside_target_gate': int(distance_m < gate_m),
        })
    summary = {
        'assoc_class0_count': len(candidates),
        'assoc_target_gate_count': len(eligible),
        'assoc_candidates_json': json.dumps(
            serialized_candidates, separators=(',', ':'), sort_keys=True),
        'assoc_selected_order': None,
        'assoc_selected_distance_rank': None,
        'assoc_selected_conf_rank': None,
        'assoc_selected_is_nearest': None,
        'assoc_best_match_distance_m': (
            float(best[1]['distance_m']) if best is not None else None),
        'assoc_best_bbox_cx': best[1].get('bbox_cx') if best is not None else None,
        'assoc_best_bbox_cy': best[1].get('bbox_cy') if best is not None else None,
    }
    if selected_index is None:
        return summary
    summary['assoc_selected_order'] = selected_index + 1
    eligible_indices = {index for index, _candidate in eligible}
    if selected_index not in eligible_indices:
        return summary
    distance_order = sorted(
        eligible, key=lambda item: (float(item[1]['distance_m']), item[0]))
    confidence_order = sorted(
        eligible,
        key=lambda item: (-float(item[1].get('confidence', float('-inf'))), item[0]))
    summary['assoc_selected_distance_rank'] = next(
        rank for rank, (index, _candidate) in enumerate(distance_order, 1)
        if index == selected_index)
    summary['assoc_selected_conf_rank'] = next(
        rank for rank, (index, _candidate) in enumerate(confidence_order, 1)
        if index == selected_index)
    summary['assoc_selected_is_nearest'] = int(
        summary['assoc_selected_distance_rank'] == 1)
    return summary

def segment_intersects_aabb(start, end, center, size, margin=0.0):
    'Return whether a finite 3-D segment intersects an inflated axis-aligned box.'
    if len(start) != 3 or len(end) != 3 or len(center) != 3 or len(size) != 3:
        raise ValueError('start, end, center, and size must be 3-D')
    if margin < 0.0 or any(value <= 0.0 for value in size):
        raise ValueError('box size must be positive and margin non-negative')
    lower = [center[i] - size[i] / 2.0 - margin for i in range(3)]
    upper = [center[i] + size[i] / 2.0 + margin for i in range(3)]
    enter, leave = 0.0, 1.0
    for axis in range(3):
        delta = end[axis] - start[axis]
        if abs(delta) < 1e-12:
            if start[axis] < lower[axis] or start[axis] > upper[axis]:
                return False
            continue
        first = (lower[axis] - start[axis]) / delta
        second = (upper[axis] - start[axis]) / delta
        if first > second:
            first, second = second, first
        enter = max(enter, first)
        leave = min(leave, second)
        if enter > leave:
            return False
    return True

def nearest_stamped_item(items, target_ns):
    """Return (item, absolute_delta_ns), or (None, None) for an empty input."""
    if not items:
        return None, None
    item = min(items, key=lambda value: abs(value[0] - target_ns))
    return item, abs(item[0] - target_ns)

def evidence_geometry(row):
    """Build optional overlay geometry without inventing missing detections."""
    points = {}
    if row.get('bbox_cx') not in (None, '') and row.get('bbox_cy') not in (None, ''):
        points['bbox'] = (float(row['bbox_cx']), float(row['bbox_cy']))
    if row.get('u_gt_det') not in (None, '') and row.get('v_gt_det') not in (None, ''):
        points['gt'] = (float(row['u_gt_det']), float(row['v_gt_det']))
    if row.get('kpx_kx') not in (None, '') and row.get('kpx_ky') not in (None, ''):
        points['keypoint'] = (float(row['kpx_kx']), float(row['kpx_ky']))
    bbox_size = None
    if row.get('bbox_w') not in (None, '') and row.get('bbox_h') not in (None, ''):
        bbox_size = (float(row['bbox_w']), float(row['bbox_h']))
    return points, bbox_size
