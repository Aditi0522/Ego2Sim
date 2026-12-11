import numpy as np
import pandas as pd


def build_distance_features(df):

    records = []

    for (clip_id, frame_idx, hand), group in df.groupby(
        ["clip_id", "frame_idx", "hand"]
    ):

        wrist = group[group["joint"] == f"{hand}Hand"]

        if len(wrist) == 0:
            depth = np.nan
        else:
            depth = wrist.iloc[0]["depth"]

        records.append({
            "clip_id": clip_id,
            "frame_idx": frame_idx,
            "hand": hand,
            "wrist_depth_m": depth
        })

    result = pd.DataFrame(records)

    valid = result["wrist_depth_m"].dropna()

    if len(valid):
        cutoff = float(valid.median())

        result["distance_category"] = np.where(
            result["wrist_depth_m"].isna(),
            "unknown",
            np.where(
                result["wrist_depth_m"] <= cutoff,
                "near",
                "far"
            )
        )
    else:
        cutoff = np.nan
        result["distance_category"] = "unknown"

    result["distance_cutoff_m"] = cutoff

    return result
