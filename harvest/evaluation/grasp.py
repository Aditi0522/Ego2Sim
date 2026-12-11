import numpy as np
import pandas as pd

FINGERTIPS = [
    "ThumbTip",
    "IndexFingerTip",
    "MiddleFingerTip",
    "RingFingerTip",
    "LittleFingerTip"
]


def build_grasp_features(df):

    records = []

    for (clip_id, hand), group in df.groupby(["clip_id", "hand"]):

        wrist = (
            group[group["joint"] == f"{hand}Hand"]
            .sort_values("frame_idx")
            .drop_duplicates("frame_idx")
        )

        wrist = wrist.set_index("frame_idx")

        for frame_idx, wrist_row in wrist.iterrows():

            wrist_xyz = wrist_row[["x", "y", "z"]].to_numpy(
                dtype=float
            )

            distances = []

            for fingertip in FINGERTIPS:

                joint_name = f"{hand}{fingertip}"

                finger = group[
                    (group["joint"] == joint_name)
                    & (group["frame_idx"] == frame_idx)
                ]

                if len(finger) == 0:
                    continue

                finger_xyz = finger.iloc[0][
                    ["x", "y", "z"]
                ].to_numpy(dtype=float)

                if (
                    np.isfinite(wrist_xyz).all()
                    and np.isfinite(finger_xyz).all()
                ):
                    distances.append(
                        np.linalg.norm(finger_xyz - wrist_xyz)
                    )

            median_distance = (
                float(np.median(distances))
                if distances else np.nan
            )

            previous = wrist.loc[
                wrist.index < frame_idx
            ]

            if len(previous) and np.isfinite(wrist_xyz).all():

                previous_row = previous.iloc[-1]

                previous_xyz = previous_row[
                    ["x", "y", "z"]
                ].to_numpy(dtype=float)

                dt = (
                    wrist_row["timestamp_s"]
                    - previous_row["timestamp_s"]
                )

                if (
                    np.isfinite(previous_xyz).all()
                    and dt > 0
                ):
                    wrist_speed = float(
                        np.linalg.norm(wrist_xyz - previous_xyz) / dt
                    )
                else:
                    wrist_speed = np.nan

            else:
                wrist_speed = np.nan

            records.append({
                "clip_id": clip_id,
                "frame_idx": frame_idx,
                "hand": hand,
                "fingertip_wrist_distance_m": median_distance,
                "wrist_speed_m_per_s": wrist_speed
            })

    return pd.DataFrame(records)


def classify_grasp(df, distance_threshold, speed_threshold):

    result = df.copy()

    valid = (
        result["fingertip_wrist_distance_m"].notna()
        & result["wrist_speed_m_per_s"].notna()
    )

    result["grasp_proxy"] = "unknown"

    result.loc[
        valid
        & (
            result["fingertip_wrist_distance_m"]
            <= distance_threshold
        )
        & (
            result["wrist_speed_m_per_s"]
            <= speed_threshold
        ),
        "grasp_proxy"
    ] = "possible_grasp"

    result.loc[
        valid
        & ~(
            (
                result["fingertip_wrist_distance_m"]
                <= distance_threshold
            )
            & (
                result["wrist_speed_m_per_s"]
                <= speed_threshold
            )
        ),
        "grasp_proxy"
    ] = "free_or_moving"

    return result
