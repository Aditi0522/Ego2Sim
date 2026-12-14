import warnings
from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path("harvest/output/reference/arkit_reference.parquet")
OUTPUT = Path("motion_analysis/output/interaction/interaction_signals.parquet")

FINGERS = ["Index", "Middle", "Ring", "Little"]

# --- confidence handling -------------------------------------------------
CONF_COL = "confidence"       # per-joint tracking confidence column in INPUT
CONFIDENCE_MIN = 0.5          # placeholder: check coverage at 0.3 / 0.5 / 0.7 before settling
MIN_VALID_FINGERS = 2         # fingers required for the multi-finger confidence-aware apertures
SMOOTH_WINDOW = 5             # frames, centered; for smoothed speed only
SMOOTH_MIN_PERIODS = 3

# NOTE: metacarpal joints have ~0 confidence everywhere (not measured per frame)
# and palm width is a constant skeleton length, so palm joints are NOT gated on.


def nanmean_rows(values):
    """Row-wise nanmean that returns NaN (without warnings) for all-NaN rows."""
    values = np.asarray(values, dtype=float)
    count = np.isfinite(values).sum(axis=1)
    total = np.nansum(values, axis=1)
    return np.divide(
        total,
        count,
        out=np.full(len(values), np.nan),
        where=count > 0,
    )


def smooth_speed(frame_idx, speed, window=SMOOTH_WINDOW, min_periods=SMOOTH_MIN_PERIODS):
    """Centered rolling mean on the true frame grid, so frame gaps are never bridged.

    Raw speed is NaN across gaps, and NaNs are excluded from the window,
    so a smoothed value never mixes samples from either side of a gap.
    """
    series = pd.Series(speed, index=frame_idx)
    full_index = np.arange(frame_idx.min(), frame_idx.max() + 1)
    smoothed = (
        series.reindex(full_index)
        .rolling(window, center=True, min_periods=min_periods)
        .mean()
    )
    return smoothed.reindex(frame_idx).to_numpy()


def extract_hand_signals(group):
    hand = group["hand"].iloc[0]

    prefix = hand
    wrist_joint = f"{prefix}Hand"
    thumb_joint = f"{prefix}ThumbTip"
    index_palm_joint = f"{prefix}IndexFingerMetacarpal"
    little_palm_joint = f"{prefix}LittleFingerMetacarpal"

    wide = group.pivot(
        index=["frame_idx", "timestamp_s"],
        columns="joint",
        values=["x", "y", "z", CONF_COL],
    ).sort_index()

    def get_xyz(joint):
        return wide[
            [("x", joint), ("y", joint), ("z", joint)]
        ].to_numpy(dtype=float)

    def get_conf(joint):
        return wide[(CONF_COL, joint)].to_numpy(dtype=float)

    frame_idx = wide.index.get_level_values("frame_idx").to_numpy()
    timestamps = wide.index.get_level_values("timestamp_s").to_numpy()

    def distance(a, b):
        return np.linalg.norm(a - b, axis=1)

    wrist = get_xyz(wrist_joint)
    thumb = get_xyz(thumb_joint)
    index_palm = get_xyz(index_palm_joint)
    little_palm = get_xyz(little_palm_joint)

    palm_width = distance(index_palm, little_palm)

    # Confidence is preserved per joint group and never used to drop frames.
    hand_root_conf = get_conf(wrist_joint)
    thumb_conf = get_conf(thumb_joint)

    result = pd.DataFrame({
        "frame_idx": frame_idx,
        "timestamp_s": timestamps,
        "hand": hand,
        "hand_root_x": wrist[:, 0],
        "hand_root_y": wrist[:, 1],
        "hand_root_z": wrist[:, 2],
        "palm_width_m": palm_width,
        "hand_root_confidence": hand_root_conf,
        "thumb_confidence": thumb_conf,
    })

    aperture_distances = []
    fingertip_confs = []
    valid_masks = []

    for finger in FINGERS:
        fingertip_joint = f"{prefix}{finger}FingerTip"
        fingertip = get_xyz(fingertip_joint)
        tip_conf = get_conf(fingertip_joint)

        raw_distance = distance(thumb, fingertip)

        normalized_distance = np.divide(
            raw_distance,
            palm_width,
            out=np.full_like(raw_distance, np.nan),
            where=palm_width > 1e-6,
        )

        result[f"thumb_{finger.lower()}_distance_m"] = raw_distance
        result[f"thumb_{finger.lower()}_distance_norm"] = normalized_distance
        result[f"{finger.lower()}_tip_confidence"] = tip_conf

        aperture_distances.append(normalized_distance)
        fingertip_confs.append(tip_conf)

        # A finger contributes only if the joints that carry per-frame information
        # (thumb tip and this fingertip) are confident. NaN confidence compares False,
        # so missing confidence counts as invalid.
        valid_masks.append(
            np.isfinite(normalized_distance)
            & (thumb_conf >= CONFIDENCE_MIN)
            & (tip_conf >= CONFIDENCE_MIN)
        )

    distances = np.column_stack(aperture_distances)
    valid = np.column_stack(valid_masks)
    n_valid = valid.sum(axis=1)
    masked = np.where(valid, distances, np.nan)

    result["fingertip_confidence_mean"] = nanmean_rows(np.column_stack(fingertip_confs))

    # Existing unweighted aperture, unchanged in meaning.
    result["finger_aperture_norm"] = nanmean_rows(distances)

    # Absolute mean over confident fingers.
    # Composition-biased: fingers differ in typical distance (index < middle < ring < little),
    # so the level shifts with which fingers happened to pass. Kept for comparison.
    conf_aperture = nanmean_rows(masked)
    conf_aperture[n_valid < MIN_VALID_FINGERS] = np.nan
    result["finger_aperture_conf_norm"] = conf_aperture
    result["n_valid_aperture_fingers"] = n_valid

    # Composition-robust version: each finger is divided by its own median over confident
    # frames in this clip/hand, so the finger subset no longer shifts the level.
    # ~1.0 at typical opening; unitless. Fingers never confident in this clip drop out.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        finger_ref = np.nanmedian(masked, axis=0)
    with np.errstate(all="ignore"):
        relative = masked / finger_ref
    relative[~np.isfinite(relative)] = np.nan
    rel_aperture = nanmean_rows(relative)
    rel_aperture[n_valid < MIN_VALID_FINGERS] = np.nan
    result["finger_aperture_rel"] = rel_aperture

    # Pinch aperture: thumb-index only, the best-tracked pair.
    # FINGERS[0] == "Index". Needs only thumb + index-tip confidence.
    result["thumb_index_aperture_conf_norm"] = masked[:, 0]

    # Quality indicators (rows are kept regardless of these flags).
    result["hand_root_conf_missing"] = np.isnan(hand_root_conf)   # no_confidence rows, not low scores
    result["hand_root_conf_ok"] = hand_root_conf >= CONFIDENCE_MIN
    result["aperture_conf_ok"] = n_valid >= MIN_VALID_FINGERS
    result["thumb_index_conf_ok"] = valid[:, 0]

    # Wrist / hand-root speed in ARKit reference coordinates.
    # Raw and unchanged: fingertip confidence plays no role here.
    speed = np.full(len(result), np.nan)

    dt = np.diff(timestamps)
    frame_gap = np.diff(frame_idx)

    displacement = np.linalg.norm(np.diff(wrist, axis=0), axis=1)

    valid_intervals = (
        (dt > 0)
        & (frame_gap == 1)
        & np.isfinite(displacement)
    )

    interval_speed = np.full(len(dt), np.nan)
    interval_speed[valid_intervals] = (
        displacement[valid_intervals] / dt[valid_intervals]
    )

    speed[1:] = interval_speed
    result["hand_root_speed_m_s"] = speed

    # Signed change in speed: negative values indicate deceleration. Raw, unchanged.
    acceleration = np.full(len(result), np.nan)

    speed_dt = np.diff(timestamps)
    speed_gap = np.diff(frame_idx)

    valid_acceleration = (
        (speed_dt > 0)
        & (speed_gap == 1)
        & np.isfinite(speed[:-1])
        & np.isfinite(speed[1:])
    )

    acceleration[1:][valid_acceleration] = (
        np.diff(speed)[valid_acceleration] / speed_dt[valid_acceleration]
    )

    result["hand_root_acceleration_m_s2"] = acceleration

    # Smoothed speed: a separate derived signal; raw speed is preserved above.
    result["hand_root_speed_smooth_m_s"] = smooth_speed(frame_idx, speed)

    return result


def main():
    df = pd.read_parquet(INPUT)

    if CONF_COL not in df.columns:
        raise KeyError(
            f"Confidence column '{CONF_COL}' not found in {INPUT}. "
            f"Available columns: {list(df.columns)}"
        )

    output = []

    for (clip_id, task, hand), group in df.groupby(
        ["clip_id", "task", "hand"],
        sort=False,
    ):
        signals = extract_hand_signals(group)

        signals.insert(0, "task", task)
        signals.insert(0, "clip_id", clip_id)

        output.append(signals)

    result = pd.concat(output, ignore_index=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT, index=False)

    signal_cols = [
        "finger_aperture_norm",
        "finger_aperture_conf_norm",
        "finger_aperture_rel",
        "thumb_index_aperture_conf_norm",
        "hand_root_speed_m_s",
        "hand_root_speed_smooth_m_s",
        "hand_root_acceleration_m_s2",
    ]
    conf_cols = ["hand_root_confidence", "thumb_confidence", "fingertip_confidence_mean"]
    flag_cols = [
        "hand_root_conf_missing",
        "hand_root_conf_ok",
        "aperture_conf_ok",
        "thumb_index_conf_ok",
    ]

    print("INTERACTION SIGNAL EXTRACTION")
    print("=============================")
    print("Rows:", len(result))
    print("Clips:", result["clip_id"].nunique())
    print("Hands:", result["hand"].value_counts().to_dict())
    print("Output:", OUTPUT)

    print("\nSIGNAL SUMMARY")
    print(result[signal_cols].describe().to_string())

    print("\nCONFIDENCE SUMMARY")
    print(result[conf_cols].describe().to_string())

    print("\nMISSING VALUES")
    print(result[signal_cols].isna().mean())

    print(f"\nQUALITY FLAGS (CONFIDENCE_MIN = {CONFIDENCE_MIN}), by hand")
    print(result.groupby("hand")[flag_cols].mean().round(3).to_string())

    print("\nVALID-FINGER COUNT, by hand")
    print(
        result.groupby("hand")["n_valid_aperture_fingers"]
        .value_counts(normalize=True)
        .unstack()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
