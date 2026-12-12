# evaluation/alignment.py

import numpy as np


WRIST_INDEX = 0


def root_align(predictions, reference, root_index=WRIST_INDEX):
    """
    Root-align predictions and reference independently.

    Parameters
    ----------
    predictions : (T, J, 3)
    reference : (T, J, 3)

    Returns
    -------
    aligned_predictions, aligned_reference
    """

    predictions = np.asarray(predictions, dtype=float)
    reference = np.asarray(reference, dtype=float)

    if predictions.shape != reference.shape:
        raise ValueError("Prediction and reference shapes differ.")

    if predictions.ndim != 3 or predictions.shape[-1] != 3:
        raise ValueError("Expected arrays with shape (T, J, 3).")

    pred_root = predictions[:, root_index:root_index + 1]
    ref_root = reference[:, root_index:root_index + 1]

    aligned_predictions = predictions - pred_root
    aligned_reference = reference - ref_root

    invalid_pred = ~np.isfinite(pred_root).all(axis=-1, keepdims=True)
    invalid_ref = ~np.isfinite(ref_root).all(axis=-1, keepdims=True)

    aligned_predictions = np.where(
        invalid_pred,
        np.nan,
        aligned_predictions,
    )

    aligned_reference = np.where(
        invalid_ref,
        np.nan,
        aligned_reference,
    )

    return aligned_predictions, aligned_reference


def root_alignment_error(predictions, reference, root_index=WRIST_INDEX):
    """
    Returns wrist-position error before alignment, per frame.
    """

    pred_root = predictions[:, root_index]
    ref_root = reference[:, root_index]

    valid = (
        np.isfinite(pred_root).all(axis=-1)
        & np.isfinite(ref_root).all(axis=-1)
    )

    errors = np.full(len(predictions), np.nan)

    errors[valid] = np.linalg.norm(
        pred_root[valid] - ref_root[valid],
        axis=-1,
    )

    return errors
