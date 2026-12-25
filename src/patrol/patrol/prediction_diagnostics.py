"""Read-only diagnostics for the existing motion-model eligibility gate."""

def prediction_history(history, now_wall, hist_s, has_state, enabled):
    rows = list(history)
    window = [r for r in rows if now_wall is not None and r[0] >= now_wall - hist_s]
    if not enabled:
        reason = 'model_disabled'
    elif not has_state:
        reason = 'state_missing'
    elif now_wall is None:
        reason = 'time_missing'
    elif len(rows) < 6:
        reason = 'total_history_below_six'
    elif len(window) < 6:
        reason = 'recent_history_below_six'
    else:
        reason = 'eligible'
    return dict(model_history_count=len(rows), model_window_count=len(window),
                model_window_span_s=window[-1][0] - window[0][0] if window else None,
                model_last_sample_age_s=now_wall - rows[-1][0]
                if rows and now_wall is not None else None,
                model_history_reason=reason)
