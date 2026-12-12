# evaluation/bootstrap.py

import numpy as np


def bootstrap_confidence_interval(
    clip_metrics,
    num_bootstrap=10000,
    confidence=0.95,
    seed=42,
):
    """
    Clip-level bootstrap confidence interval.

    Parameters
    ----------
    clip_metrics : list or array
        One metric value per clip.

    Returns
    -------
    dict
        Mean, lower CI, upper CI and valid clip count.
    """

    values = np.asarray(clip_metrics, dtype=float)

    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("No valid clip metrics.")

    if num_bootstrap < 1:
        raise ValueError("num_bootstrap must be positive.")

    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")

    rng = np.random.default_rng(seed)

    num_clips = len(values)

    bootstrap_means = np.empty(num_bootstrap)

    for i in range(num_bootstrap):
        sample = rng.choice(
            values,
            size=num_clips,
            replace=True,
        )

        bootstrap_means[i] = sample.mean()

    alpha = 1.0 - confidence

    lower = np.quantile(
        bootstrap_means,
        alpha / 2,
    )

    upper = np.quantile(
        bootstrap_means,
        1 - alpha / 2,
    )

    return {
        "mean": float(values.mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "confidence": confidence,
        "num_clips": num_clips,
        "num_bootstrap": num_bootstrap,
    }


def compare_models_bootstrap(
    model_a_clip_metrics,
    model_b_clip_metrics,
    num_bootstrap=10000,
    confidence=0.95,
    seed=42,
):
    """
    Paired clip-level bootstrap for model comparisons.

    Both arrays must contain metrics for the same clips
    in the same order.

    Positive difference means model A has a higher error.
    """

    a = np.asarray(model_a_clip_metrics, dtype=float)
    b = np.asarray(model_b_clip_metrics, dtype=float)

    if a.shape != b.shape:
        raise ValueError("Model metric arrays must have equal shapes.")

    valid = np.isfinite(a) & np.isfinite(b)

    differences = a[valid] - b[valid]

    if len(differences) == 0:
        raise ValueError("No paired valid clips.")

    rng = np.random.default_rng(seed)

    samples = np.empty(num_bootstrap)

    for i in range(num_bootstrap):
        selected = rng.choice(
            differences,
            size=len(differences),
            replace=True,
        )

        samples[i] = selected.mean()

    alpha = 1 - confidence

    return {
        "mean_difference": float(differences.mean()),
        "ci_lower": float(np.quantile(samples, alpha / 2)),
        "ci_upper": float(np.quantile(samples, 1 - alpha / 2)),
        "num_clips": len(differences),
        "confidence": confidence,
    }
