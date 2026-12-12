# evaluation/slices.py

import numpy as np
import pandas as pd


def define_slices(metadata):
    """
    Create evaluation slice masks from frame-level metadata.

    Parameters
    ----------
    metadata : pandas.DataFrame

    Expected optional columns:
        clip_id
        task
        hand
        blur_category
        occlusion_category
        distance_category
        reference_confidence

    Returns
    -------
    dict[str, np.ndarray]
        Boolean masks for each slice.
    """

    metadata = metadata.reset_index(drop=True)

    slices = {
        "all": np.ones(len(metadata), dtype=bool),
    }

    columns = [
        "task",
        "hand",
        "blur_category",
        "occlusion_category",
        "distance_category",
    ]

    for column in columns:
        if column not in metadata.columns:
            continue

        values = metadata[column].dropna().unique()

        for value in values:
            name = f"{column}_{value}"

            slices[name] = (
                metadata[column].to_numpy() == value
            )

    if "reference_confidence" in metadata.columns:
        confidence = pd.to_numeric(
            metadata["reference_confidence"],
            errors="coerce",
        )

        slices["high_reference_confidence"] = (
            confidence >= 0.7
        ).to_numpy()

        slices["medium_reference_confidence"] = (
            (confidence >= 0.3) & (confidence < 0.7)
        ).to_numpy()

        slices["low_reference_confidence"] = (
            (confidence >= 0) & (confidence < 0.3)
        ).to_numpy()

    return slices


def evaluate_slices(
    metadata,
    frame_metrics,
    metric_column,
):
    """
    Aggregate frame-level metrics within each slice.

    frame_metrics must have the same row order as metadata.
    """

    if len(metadata) != len(frame_metrics):
        raise ValueError(
            "Metadata and metric row counts differ."
        )

    slices = define_slices(metadata)

    values = pd.to_numeric(
        frame_metrics[metric_column],
        errors="coerce",
    ).to_numpy()

    results = []

    for name, mask in slices.items():
        selected = values[mask]
        selected = selected[np.isfinite(selected)]

        results.append({
            "slice": name,
            "valid_frames": len(selected),
            "mean": (
                float(selected.mean())
                if len(selected)
                else np.nan
            ),
            "median": (
                float(np.median(selected))
                if len(selected)
                else np.nan
            ),
        })

    return pd.DataFrame(results)
