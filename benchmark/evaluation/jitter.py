# evaluation/jitter.py

import numpy as np


def calculate_acceleration(
    predictions,
    timestamps,
):
    """
    Calculate acceleration using non-uniform timestamps.

    predictions: (T, J, 3)
    timestamps: (T,) seconds

    Returns
    -------
    acceleration: (T-2, J, 3)
    acceleration_magnitude: (T-2, J)
    """

    predictions = np.asarray(predictions, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    if len(predictions) != len(timestamps):
        raise ValueError("Timestamp and prediction lengths differ.")

    if len(timestamps) < 3:
        shape = (0, predictions.shape[1])

        return (
            np.empty((0, predictions.shape[1], 3)),
            np.empty(shape),
        )

    dt1 = timestamps[1:-1] - timestamps[:-2]
    dt2 = timestamps[2:] - timestamps[1:-1]

    valid_dt = (
        np.isfinite(dt1)
        & np.isfinite(dt2)
        & (dt1 > 0)
        & (dt2 > 0)
    )

    p0 = predictions[:-2]
    p1 = predictions[1:-1]
    p2 = predictions[2:]

    valid_points = (
        np.isfinite(p0).all(axis=-1)
        & np.isfinite(p1).all(axis=-1)
        & np.isfinite(p2).all(axis=-1)
        & valid_dt[:, None]
    )

    v1 = (p1 - p0) / dt1[:, None, None]
    v2 = (p2 - p1) / dt2[:, None, None]

    acceleration = (
        2.0 * (v2 - v1)
        / (dt1 + dt2)[:, None, None]
    )

    acceleration[~valid_points] = np.nan

    magnitude = np.linalg.norm(acceleration, axis=-1)

    return acceleration, magnitude


def calculate_error_vector_variation(
    predictions,
    reference,
    timestamps,
):
    """
    Temporal variation of prediction error vectors.

    Error vector:
        prediction - reference

    Variation:
        ||error[t+1] - error[t]|| / dt

    Returns
    -------
    variation: (T-1, J)
        Metres per second.
    """

    predictions = np.asarray(predictions, dtype=float)
    reference = np.asarray(reference, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    if predictions.shape != reference.shape:
        raise ValueError("Prediction and reference shapes differ.")

    if len(predictions) != len(timestamps):
        raise ValueError("Timestamp and prediction lengths differ.")

    errors = predictions - reference

    dt = timestamps[1:] - timestamps[:-1]

    valid = (
        np.isfinite(errors[:-1]).all(axis=-1)
        & np.isfinite(errors[1:]).all(axis=-1)
        & np.isfinite(dt[:, None])
        & (dt[:, None] > 0)
    )

    variation = np.full(
        (len(dt), predictions.shape[1]),
        np.nan,
    )

    difference = np.linalg.norm(
        errors[1:] - errors[:-1],
        axis=-1,
    )

    variation[valid] = (
        difference[valid]
        / np.broadcast_to(dt[:, None], difference.shape)[valid]
    )

    return variation


def calculate_jitter(predictions, reference, timestamps):
    acceleration, acceleration_magnitude = calculate_acceleration(
        predictions,
        timestamps,
    )

    error_variation = calculate_error_vector_variation(
        predictions,
        reference,
        timestamps,
    )

    return {
        "mean_acceleration_m_s2": float(
            np.nanmean(acceleration_magnitude)
        ),
        "mean_error_vector_variation_m_s": float(
            np.nanmean(error_variation)
        ),
        "acceleration": acceleration,
        "acceleration_magnitude": acceleration_magnitude,
        "error_vector_variation": error_variation,
    }
