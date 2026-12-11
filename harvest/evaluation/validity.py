import numpy as np
import pandas as pd

CONFIDENCE_THRESHOLDS = [0.3, 0.5, 0.7]


def build_validity_manifest(df):

    records = []

    for (clip_id, frame_idx, hand), group in df.groupby(
        ["clip_id", "frame_idx", "hand"]
    ):

        mask = {}
        available_confidences = []

        for _, row in group.iterrows():

            joint = row["joint"]

            confidence = row["confidence"]
            confidence_state = row["confidence_state"]

            confidence_available = (
                confidence_state == "available"
                and pd.notna(confidence)
            )

            if confidence_available:
                available_confidences.append(float(confidence))

            mask[joint] = bool(
                confidence_available
                and confidence >= 0.5
                and row["reference_state"] == "available"
            )

        coverage = {}

        for threshold in CONFIDENCE_THRESHOLDS:

            coverage[f"confidence_coverage_{threshold}"] = (
                float(np.mean([
                    c >= threshold
                    for c in available_confidences
                ]))
                if available_confidences else np.nan
            )

        records.append({
            "clip_id": clip_id,
            "frame_idx": frame_idx,
            "hand": hand,
            "joint_validity_mask": mask,
            "valid_joint_count": sum(mask.values()),
            "available_confidence_count": len(available_confidences),
            **coverage
        })

    return pd.DataFrame(records)
