"""Paired validation metrics for the GT-posterior reconstruction probe."""

import numpy as np

from evaluation_protocol import volume_metrics


def reconstruction_metrics(prediction, target, spacing):
    """Measure a single case on a common full-volume query grid."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape or target.ndim != 3 or min(target.shape) < 2:
        raise ValueError('Predictions and targets must match on a three-dimensional volume grid')
    metrics = volume_metrics(target, prediction, spacing)
    return {'mse': metrics['unclipped_mse'], 'boundary_error': metrics['boundary_error']}


def summarize_paired_cases(rows, *, seed=0, bootstrap_samples=2000):
    """Case-weighted averages and paired gains, where positive gains favor correct GT."""
    if not rows or bootstrap_samples < 1:
        raise ValueError('Paired validation requires at least one case and bootstrap sample')
    if len({row['case'] for row in rows}) != len(rows):
        raise ValueError('Each validation case must appear once')

    rng = np.random.default_rng(seed)
    means = {}
    gains = {}
    arms = ('baseline', 'swapped', 'correct')
    for key in ('mse', 'boundary_error'):
        values = np.array([[row[arm][key] for arm in arms] for row in rows], dtype=np.float64)
        # A case can lack a target-derived boundary band. Exclude it from all arms for this metric.
        values = values[np.isfinite(values).all(axis=1)]
        count = len(values)
        means[key] = dict(zip(arms, values.mean(axis=0).tolist())) if count else dict.fromkeys(arms)
        gains[key] = {}
        bootstrap = rng.integers(count, size=(bootstrap_samples, count)) if count >= 2 else None
        for index, arm in enumerate(arms[:2]):
            differences = values[:, index] - values[:, 2]
            gains[key][f'{arm}_minus_correct'] = {
                'cases': count,
                'mean': float(differences.mean()) if count else None,
                'ci95': np.quantile(differences[bootstrap].mean(axis=1), [.025, .975]).tolist()
                if bootstrap is not None else None,
                'correct_wins': int((differences > 0).sum()),
            }
    return {'case_count': len(rows), 'means': means, 'paired_gains': gains}
