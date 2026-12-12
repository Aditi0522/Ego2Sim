# evaluation/reprojection.py

import numpy as np

WRIST_INDEX = 0
MIDDLE_TIP_INDEX = 12


def calculate_hand_size(reference_2d):
    """
    Reference wrist-to-middle-fingertip distance in pixels.

    reference_2d: (T, 21, 2)
    """

    wrist = reference_2d[:, WRIST_INDEX]
    middle_tip = reference_2d[:, MIDDLE_TIP_INDEX]

    valid = (
        np.isfinite(wrist).all(axis=-1)
        & np.isfinite(middle_tip).all(axis=-1)
    )

    sizes = np.full(len(reference_2d), np.nan)

    sizes[valid] = np.linalg.norm(
        wrist[valid] - middle_tip[valid],
        axis=-1,
    )

    return sizes


def reprojection_error_per_frame(
    predictions_2d,
    reference_2d,
    min_hand_size_px=1.0,
):
    """
    Normalized 2D reprojection error.

    Returns
    -------
    pixel_errors : (T,)
    normalized_errors : (T,)
    """

    if predictions_2d.shape != reference_2d.shape:
        raise ValueError("2D prediction and reference shapes differ.")

    if predictions_2d.ndim != 3 or predictions_2d.shape[-1] != 2:
        raise ValueError("Expected arrays with shape (T, J, 2).")

    hand_sizes = calculate_hand_size(reference_2d)

    valid = (
        np.isfinite(predictions_2d).all(axis=-1)
        & np.isfinite(reference_2d).all(axis=-1)
    )

    distances = np.linalg.norm(
        predictions_2d - reference_2d,
        axis=-1,
    )

    distances[~valid] = np.nan

    joint_counts = valid.sum(axis=1)

    pixel_errors = np.full(len(predictions_2d), np.nan)

    valid_frames = joint_counts > 0

    pixel_errors[valid_frames] = (
        np.nansum(distances[valid_frames], axis=1)
        / joint_counts[valid_frames]
    )

    normalized_errors = np.full(len(predictions_2d), np.nan)

    usable = (
        np.isfinite(pixel_errors)
        & np.isfinite(hand_sizes)
        & (hand_sizes >= min_hand_size_px)
    )

    normalized_errors[usable] = (
        pixel_errors[usable] / hand_sizes[usable]
    )

    return pixel_errors, normalized_errors


def calculate_reprojection_error(predictions_2d, reference_2d):
    pixel_errors, normalized_errors = reprojection_error_per_frame(
        predictions_2d,
        reference_2d,
    )

    return {
        "reprojection_error_px": float(np.nanmean(pixel_errors)),
        "normalized_reprojection_error": float(
            np.nanmean(normalized_errors)
        ),
        "valid_frames": int(np.isfinite(normalized_errors).sum()),
        "per_frame_px": pixel_errors,
        "per_frame_normalized": normalized_errors,
    }
