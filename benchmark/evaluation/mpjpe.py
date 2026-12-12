# evaluation/mpjpe.py

import numpy as np

from .alignment import root_align


def mpjpe_per_frame(predictions, reference):
    """
    Root-relative MPJPE.

    Returns
    -------
    errors : (T,)
        Per-frame MPJPE in millimetres.
    """

    pred, ref = root_align(predictions, reference)

    valid = (
        np.isfinite(pred).all(axis=-1)
        & np.isfinite(ref).all(axis=-1)
    )

    distances = np.linalg.norm(pred - ref, axis=-1)

    distances[~valid] = np.nan

    valid_counts = valid.sum(axis=1)

    errors = np.full(len(predictions), np.nan)

    frame_valid = valid_counts > 0

    errors[frame_valid] = (
        np.nansum(distances[frame_valid], axis=1)
        / valid_counts[frame_valid]
    ) * 1000.0

    return errors


def calculate_mpjpe(predictions, reference):
    errors = mpjpe_per_frame(predictions, reference)

    return {
        "mpjpe_mm": float(np.nanmean(errors)),
        "valid_frames": int(np.isfinite(errors).sum()),
        "total_frames": len(errors),
        "per_frame": errors,
    }
