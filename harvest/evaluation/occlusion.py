import numpy as np
import pandas as pd


def build_occlusion_features(df, confidence_threshold=0.5):

    records = []

    for (clip_id, frame_idx, hand), group in df.groupby(
        ["clip_id", "frame_idx", "hand"]
    ):

        available = group[
            group["reference_state"].eq("available")
        ]

        confidence_available = available[
            available["confidence_state"].eq("available")
            & available["confidence"].notna()
        ]

        if len(confidence_available):

            low_confidence_ratio = float(
                (
                    confidence_available["confidence"]
                    < confidence_threshold
                ).mean()
            )

        else:
            low_confidence_ratio = np.nan

        if len(available):

            outside_image_ratio = float(
                (
                    available["in_image"] == False
                ).mean()
            )

        else:
            outside_image_ratio = np.nan

        if not len(available):
            proxy = "unknown"

        elif (
            low_confidence_ratio > 0.3
            if np.isfinite(low_confidence_ratio)
            else False
        ) or (
            outside_image_ratio > 0.1
            if np.isfinite(outside_image_ratio)
            else False
        ):
            proxy = "possible_occlusion"

        elif np.isfinite(low_confidence_ratio) or np.isfinite(outside_image_ratio):
            proxy = "no_proxy_detected"

        else:
            proxy = "unknown"

        records.append({
            "clip_id": clip_id,
            "frame_idx": frame_idx,
            "hand": hand,
            "low_confidence_ratio": low_confidence_ratio,
            "outside_image_ratio": outside_image_ratio,
            "occlusion_proxy": proxy
        })

    return pd.DataFrame(records)
