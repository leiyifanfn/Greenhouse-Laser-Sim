"""Owner-approved, opt-in request budget for patrol segment relocation."""
import math

def relocation_request(inspection):
    enabled = inspection.get('patrol_relocate_bounded_request', False)
    if not isinstance(enabled, bool):
        raise ValueError('patrol relocation switch must be boolean')
    if not enabled:
        return None
    client = inspection.get('rrt_fallback_timeout_sec', 20.)
    server = inspection.get('rrt_fallback_server_timeout_sec', 5.)
    if (isinstance(client, bool) or isinstance(server, bool) or
            not isinstance(client, (int, float)) or not isinstance(server, (int, float)) or
            not math.isfinite(client) or not math.isfinite(server) or
            client != 10. or server != 5.):
        raise ValueError('approved patrol relocation requires server=5s and client=10s')
    return dict(planner='RRTConnectkConfigDefault', client_timeout_s=10., server_timeout_s=5.)
