"""Source-frame availability check for the opt-in prefire experiment."""

import math

def observation_readiness(source_stamps_ns, arrival_ns, now_ns,
                          required_count, fresh_s):
    if (required_count < 1 or not math.isfinite(fresh_s) or fresh_s <= 0 or
            arrival_ns is None or now_ns is None):
        raise ValueError('invalid observation readiness requirements')
    cutoff = now_ns - int(fresh_s * 1_000_000_000)
    valid = {stamp for stamp in source_stamps_ns
             if isinstance(stamp, int) and arrival_ns < stamp <= now_ns
             and stamp >= cutoff}
    count = len(valid)
    return dict(ready=count >= required_count,
                reason='ready' if count >= required_count
                else 'insufficient_postarrival_source_frames',
                count=count,
                newest_source_age_s=(now_ns - max(valid)) * 1e-9
                if valid else None)
