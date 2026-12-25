"""Select a primary hypothesis without changing estimator calculations."""

def validate_primary_strategy(strategy):
    if strategy not in ('current', 'm1', 'visible_body_pixel'):
        raise ValueError('primary_strategy must be current, m1 or visible_body_pixel')
    return strategy

def order_primary_hypotheses(results, strategy):
    """Drop an unavailable requested strategy, preventing mixed-estimator trials."""
    validate_primary_strategy(strategy)
    ordered = list(results)
    if strategy == 'current':
        return ordered
    suffix = '_vbp' if strategy == 'visible_body_pixel' else '_m1'
    for index, result in enumerate(ordered):
        if result.hypothesis.class_id.endswith(suffix):
            return [result] + ordered[:index] + ordered[index + 1:]
    return None
