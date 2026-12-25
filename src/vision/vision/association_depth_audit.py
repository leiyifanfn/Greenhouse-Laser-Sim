"""Compact, read-only evidence for a large canonical association residual."""

def association_depth_record(
    detection, *, stamp_ns, order, selected_id, selected_distance_m,
    nearest_id, nearest_distance_m, threshold_m=0.1,
):
    if selected_distance_m < threshold_m:
        return None

    center = detection.bbox.center.position
    hypotheses = {}
    for result in detection.results:
        name = result.hypothesis.class_id
        if name.rsplit('_', 1)[-1] not in {
            'min', 'base', 'm1', 'm2', 'm3', 'ds1', 'ds2', 'ds3'
        }:
            continue
        point = result.pose.pose.position
        hypotheses[name] = [float(point.x), float(point.y), float(point.z)]

    return {
        'frame_stamp_ns': int(stamp_ns),
        'order': int(order),
        'selected_id': int(selected_id),
        'selected_distance_m': float(selected_distance_m),
        'nearest_id': int(nearest_id),
        'nearest_distance_m': float(nearest_distance_m),
        'bbox_center_px': [float(center.x), float(center.y)],
        'bbox_size_px': [float(detection.bbox.size_x), float(detection.bbox.size_y)],
        'hypotheses_camera_m': hypotheses,
    }
