"""Pure cached-plan beam containment check, independent of ROS."""
import math

def reuse_decision(tip, axis, target, width, sigma, k, depth_min, depth_max):
    try:
        tip, axis, target = [tuple(float(v) for v in p) for p in (tip, axis, target)]
        params = tuple(float(v) for v in (width, sigma, k, depth_min, depth_max))
        if any(len(p) != 3 for p in (tip, axis, target)):
            raise ValueError('shape')
        if not all(math.isfinite(v) for p in (tip, axis, target, params) for v in p):
            raise ValueError('nonfinite')
        width, sigma, k, depth_min, depth_max = params
        norm = math.sqrt(sum(a*a for a in axis))
        if norm <= 1e-9 or width <= 0 or sigma < 0 or k < 0 or not 0 < depth_min <= depth_max:
            raise ValueError('geometry')
        axis = tuple(a/norm for a in axis)
        delta = tuple(t-p for t, p in zip(target, tip))
        axial = sum(d*a for d, a in zip(delta, axis))
        lateral = math.sqrt(sum((d-axial*a)**2 for d, a in zip(delta, axis)))
        limit = width/2-k*sigma
        reason = ('uncertainty_limited' if limit < 0 else
                  'lateral' if lateral > limit else
                  'depth_near' if axial < depth_min else
                  'depth_far' if axial > depth_max else 'accepted')
        return dict(allow=reason == 'accepted', reason=reason,
                    lateral_m=lateral, axial_m=axial, lateral_limit_m=limit)
    except (TypeError, ValueError, OverflowError):
        return dict(allow=False, reason='invalid_geometry')
