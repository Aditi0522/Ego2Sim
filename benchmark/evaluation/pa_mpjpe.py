# evaluation/pa_mpjpe.py

import numpy as np


def procrustes_align(prediction, reference):
    """
    Similarity Procrustes alignment.

    Finds the rotation, translation and positive scale that
    best align prediction to reference.

    Returns
    -------
    aligned_prediction : (J, 3)
    scale : float
    """

    prediction = np.asarray(prediction, dtype=float)
    reference = np.asarray(reference, dtype=float)

    valid = (
        np.isfinite(prediction).all(axis=-1)
        & np.isfinite(reference).all(axis=-1)
    )

    pred = prediction[valid]
    ref = reference[valid]

    if len(pred) < 3:
        return np.full_like(prediction, np.nan), np.nan

    pred_mean = pred.mean(axis=0)
    ref_mean = ref.mean(axis=0)

    pred_centered = pred - pred_mean
    ref_centered = ref - ref_mean

    pred_norm = np.linalg.norm(pred_centered)

    if pred_norm < 1e-12:
        return np.full_like(prediction, np.nan), np.nan

    covariance = pred_centered.T @ ref_centered

    u, singular_values, vt = np.linalg.svd(covariance)

    correction = np.eye(3)

    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1

    rotation = u @ correction @ vt

    scale = (
        np.sum(singular_values * np.diag(correction))
        / (pred_norm ** 2)
    )

    aligned_valid = (
        scale * (pred_centered @ rotation)
        + ref_mean
    )
    aligned = np.full_like(prediction, np.nan)
    aligned[valid] = aligned_valid

    return aligned, float(scale)


def pa_mpjpe_per_frame(predictions, reference):
    """
    Returns per-frame PA-MPJPE and Procrustes scale.
    """

    if predictions.shape != reference.shape:
        raise ValueError("Prediction and reference shapes differ.")

    errors = np.full(len(predictions), np.nan)
    scales = np.full(len(predictions), np.nan)

    for frame in range(len(predictions)):
        pred = predictions[frame]
        ref = reference[frame]

        valid = (
            np.isfinite(pred).all(axis=-1)
            & np.isfinite(ref).all(axis=-1)
        )

        if valid.sum() < 3:
            continue

        aligned, scale = procrustes_align(pred, ref)

        distances = np.linalg.norm(
            aligned[valid] - ref[valid],
            axis=-1,
        )

        errors[frame] = distances.mean() * 1000.0
        scales[frame] = scale

    return errors, scales


def calculate_pa_mpjpe(predictions, reference):
    errors, scales = pa_mpjpe_per_frame(
        predictions,
        reference,
    )

    return {
        "pa_mpjpe_mm": float(np.nanmean(errors)),
        "mean_scale_factor": float(np.nanmean(scales)),
        "median_scale_factor": float(np.nanmedian(scales)),
        "per_frame": errors,
        "scale_factors": scales,
    }
