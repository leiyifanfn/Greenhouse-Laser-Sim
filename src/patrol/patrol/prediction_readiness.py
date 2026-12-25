"""Pure readiness and queue-selection helpers for prediction engagement."""

def readiness_snapshot(real_frame_stamps, stop_ns, history, now_mono,
                       model_hist_s, real_observation_age_s, active_timeout,
                       min_real_frames=6, min_model_samples=6,
                       min_model_span_s=6.0):
    """Evaluate the unchanged prediction gate and expose its blockers."""
    real_frames = (sum(stamp >= stop_ns for stamp in real_frame_stamps)
                   if stop_ns is not None else 0)
    model_times = [stamp for stamp, _ in history
                   if 0 <= now_mono - stamp <= model_hist_s]
    model_window = len(model_times)
    model_span = (max(model_times) - min(model_times)
                  if model_window >= 2 else 0.0)
    fresh = (real_observation_age_s is not None and
             0 <= real_observation_age_s <= active_timeout)
    blockers = []
    if real_frames < min_real_frames:
        blockers.append('post_stop_real_frames')
    if model_window < min_model_samples:
        blockers.append('model_window_samples')
    if model_span < min_model_span_s:
        blockers.append('model_window_span')
    if not fresh:
        blockers.append('real_observation_freshness')
    return dict(ready=not blockers, blockers=blockers, real_frames=real_frames,
                model_samples=len(history), model_window_count=model_window,
                model_window_span_s=model_span, fresh=fresh)

def prioritize_ready_pids(pids, readiness_by_pid):
    """Keep active-pid order while separating ready candidates from blockers."""
    ready, pending, blockers = [], [], {}
    for pid in pids:
        snapshot = readiness_by_pid[pid]
        if snapshot['ready']:
            ready.append(pid)
        else:
            pending.append(pid)
            blockers[pid] = list(snapshot['blockers'])
    return dict(ready=ready, pending=pending, blockers=blockers)
