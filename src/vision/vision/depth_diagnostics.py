"""Pure depth-distribution diagnostics used by non-control experiment probes."""

import numpy as np

def depth_distribution(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return None
    q05, q10, q25, q50, q75, q90, q95 = np.percentile(
        values, [5, 10, 25, 50, 75, 90, 95])
    mad = float(np.median(np.abs(values - q50)))
    central = np.unique(values[(values >= q05) & (values <= q95)])
    max_gap = 0.0
    split_fraction = 1.0
    if central.size >= 2:
        gaps = np.diff(central)
        index = int(np.argmax(gaps))
        max_gap = float(gaps[index])
        split = float((central[index] + central[index + 1]) / 2.0)
        split_fraction = float(np.mean(values <= split))
    return {
        'q10': float(q10), 'q25': float(q25), 'q50': float(q50),
        'q75': float(q75), 'q90': float(q90), 'mad': mad,
        'max_gap': max_gap, 'split_fraction': split_fraction,
        'valid_count': int(values.size),
    }
