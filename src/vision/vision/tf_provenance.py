"""Serialize the transform actually consumed by localization, without ROS imports."""

def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

def transform_record(requested_stamp, order, transform, camera_point,
                     world_point, historical, error):
    translation = transform.transform.translation
    rotation = transform.transform.rotation
    return {
        'requested_stamp_ns': stamp_ns(requested_stamp),
        'order': order,
        'lookup_mode': 'historical' if historical else 'latest_fallback',
        'historical_error': error,
        'transform_stamp_ns': stamp_ns(transform.header.stamp),
        'target_frame': transform.header.frame_id,
        'source_frame': transform.child_frame_id,
        'translation_m': [translation.x, translation.y, translation.z],
        'quaternion_xyzw': [rotation.x, rotation.y, rotation.z, rotation.w],
        'camera_point_m': [camera_point.x, camera_point.y, camera_point.z],
        'world_point_m': [world_point.x, world_point.y, world_point.z],
    }
