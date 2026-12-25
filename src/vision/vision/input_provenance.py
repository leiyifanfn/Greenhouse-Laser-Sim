"""ROS-free record-only input timing diagnostics."""

def input_timing(rgb_ns, depth_ns, published_ns, previous=None):
    previous = previous or {}
    return dict(rgb_stamp_ns=rgb_ns, depth_stamp_ns=depth_ns,
                published_stamp_ns=published_ns,
                depth_minus_rgb_s=(depth_ns-rgb_ns)/1e9,
                rgb_regressed=rgb_ns < previous.get('rgb_stamp_ns', rgb_ns),
                depth_regressed=depth_ns < previous.get('depth_stamp_ns', depth_ns),
                published_matches_rgb=published_ns == rgb_ns)
