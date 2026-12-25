"""Bounded, distinct-frame base stability checks before a scene transaction."""
from collections import deque
import time
import numpy as np

def wait_base_stable(read, timeout_s=90., window_s=2.,
                     translation_m=1e-5, rotation_norm=1e-5,
                     clock=time.monotonic, sleep=time.sleep):
    start = clock()
    history = deque()
    previous_stamp = None
    while clock() - start < timeout_s:
        now = clock()
        sample = read()
        if sample is not None:
            stamp, matrix = sample
            matrix = np.asarray(matrix, dtype=float)
            if matrix.shape != (4,4) or not np.isfinite(matrix).all():
                return dict(ready=False,reason='invalid_base_transform',wait_s=clock()-start)
            if stamp != previous_stamp:
                if previous_stamp is not None and stamp < previous_stamp:
                    history.clear()
                previous_stamp = stamp
                history.append((now,matrix.copy()))
                while len(history)>1 and history[1][0] <= now-window_s:
                    history.popleft()
                if len(history)>=3 and now-history[0][0]>=window_s:
                    translation = max(np.linalg.norm(m[:3,3]-matrix[:3,3]) for _,m in history)
                    rotation = max(np.linalg.norm(m[:3,:3]-matrix[:3,:3]) for _,m in history)
                    if translation <= translation_m and rotation <= rotation_norm:
                        return dict(ready=True,reason='base_stable_window',wait_s=clock()-start,
                                    translation_span_m=float(translation),rotation_span=float(rotation))
        sleep(.05)
    return dict(ready=False,reason='base_stability_timeout',wait_s=clock()-start)
