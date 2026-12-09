from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

AUDIT_DIR = ROOT / "data_audit" / "egodex" / "audits"
METADATA_PATH = ROOT / "data_audit" / "egodex" / "selection" / "metadata.parquet"

FRAME_METRICS_PATH = AUDIT_DIR / "frame_visual_metrics_5fps.parquet"
VIDEO_AUDIT_PATH = AUDIT_DIR / "video_metadata_audit.parquet"

OUTPUT_DIR = ROOT / "harvest" / "output"

# ---------------------------------------------------------
# Filter configuration
# ---------------------------------------------------------

FILTER_CONFIG = {
    "version": "hf-0.1",
    "profile": "hand_trajectory_supervision",

    "min_duration_s": 1.0,
    "min_sampled_frames": 3,

    # Approximately the 5th percentile of the observed
    # frame-level blur distribution (3,885 frames).
    # This is a heuristic, not a manually validated boundary.
    "blur_frame_thr": 3.365,

    # Reject if at least 50% of sampled frames are below
    # the selected frame-level blur threshold.
    "blur_reject_frac": 0.50,

    "min_hand_visible_fraction": 0.10,

    # Soft flags: these do not cause rejection.
    "flag_hand_visible_below": 0.30,
    "flag_brightness_below": 50,
    "flag_clipped_frac_above": 0.20,
    "flag_short_clip_s": 2.0,
    "flag_finger_conf_below": 0.50,
    "flag_motion_valid_below": 0.80,

    "blur_threshold_basis": (
        "Approximately the 5th percentile of 3,885 sampled "
        "frame-level Laplacian variance measurements. "
        "Distribution-based heuristic; not manually validated."
    ),
}


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def parse_bool(series: pd.Series) -> pd.Series:
    """Convert common boolean representations without treating
    missing values as False."""
    mapping = {
        True: True,
        False: False,
        1: True,
        0: False,
        "True": True,
        "False": False,
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }

    return series.map(mapping).astype("boolean")


def require_columns(df: pd.DataFrame, columns: list[str], name: str):
    missing = sorted(set(columns) - set(df.columns))

    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}"
        )


# ---------------------------------------------------------
# Load and prepare inputs
# ---------------------------------------------------------

def load_inputs():
    for path in [
        METADATA_PATH,
        FRAME_METRICS_PATH,
        VIDEO_AUDIT_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    meta = pd.read_parquet(METADATA_PATH)
    frames = pd.read_parquet(FRAME_METRICS_PATH)
    video = pd.read_parquet(VIDEO_AUDIT_PATH)

    require_columns(
        meta,
        [
            "clip_id",
            "task",
            "cv_duration_s",
            "cv_sampled_frames",
            "cv_blur_median",
            "cv_brightness_mean",
            "cv_dark_fraction_mean",
            "cv_bright_fraction_mean",
            "cv_motion_valid_fraction",
            "mp_hand_visible_fraction",
        ],
        "metadata",
    )

    require_columns(
        frames,
        ["clip_id", "timestamp_s", "blur_laplacian"],
        "frame_visual_metrics",
    )

    require_columns(
        video,
        [
            "clip_id",
            "file_exists",
            "is_opened",
            "is_decodable",
            "fps",
            "frame_count",
            "width",
            "height",
            "duration_s",
            "first_frame_decoded",
            "middle_frame_decoded",
            "last_frame_decoded",
        ],
        "video_metadata_audit",
    )

    if meta["clip_id"].duplicated().any():
        raise ValueError("Metadata contains duplicate clip IDs.")

    if frames.empty:
        raise ValueError("Frame-level visual metrics are empty.")

    if video["clip_id"].duplicated().any():
        raise ValueError("Video metadata audit contains duplicate clip IDs.")

    if set(meta["clip_id"]) != set(video["clip_id"]):
        raise ValueError(
            "Metadata and video audit contain different clip IDs."
        )

    if not set(frames["clip_id"]).issubset(set(meta["clip_id"])):
        raise ValueError(
            "Frame metrics contain clip IDs absent from metadata."
        )

    return meta, frames, video


# ---------------------------------------------------------
# Video audit fields
# ---------------------------------------------------------

def prepare_video_audit(video: pd.DataFrame) -> pd.DataFrame:
    video = video.copy()

    bool_columns = [
        "file_exists",
        "is_opened",
        "is_decodable",
        "first_frame_decoded",
        "middle_frame_decoded",
        "last_frame_decoded",
    ]

    for column in bool_columns:
        video[column] = parse_bool(video[column])

    numeric_columns = [
        "fps",
        "frame_count",
        "width",
        "height",
        "duration_s",
    ]

    for column in numeric_columns:
        video[column] = pd.to_numeric(
            video[column],
            errors="coerce",
        )

    # Explicit failures are distinguishable from missing audit values.
    decode_checks = bool_columns

    explicit_decode_failure = pd.concat(
        [video[c].eq(False).rename(c) for c in decode_checks],
        axis=1,
    ).any(axis=1)

    decode_check_missing = video[decode_checks].isna().any(axis=1)

    metadata_checks = [
        video["fps"].gt(0),
        video["frame_count"].gt(0),
        video["width"].gt(0),
        video["height"].gt(0),
        video["duration_s"].gt(0),
    ]

    metadata_check_missing = pd.concat(
        [
            video[c].isna().rename(c)
            for c in numeric_columns
        ],
        axis=1,
    ).any(axis=1)

    metadata_invalid = pd.concat(
        [
            check.eq(False).rename(str(i))
            for i, check in enumerate(metadata_checks)
        ],
        axis=1,
    ).any(axis=1)

    video["probe_decode_success"] = pd.Series(
        pd.NA,
        index=video.index,
        dtype="boolean",
    )

    video.loc[
        ~decode_check_missing,
        "probe_decode_success",
    ] = ~explicit_decode_failure.loc[~decode_check_missing]

    video["probe_metadata_ok"] = pd.Series(
        pd.NA,
        index=video.index,
        dtype="boolean",
    )

    video.loc[
        ~metadata_check_missing,
        "probe_metadata_ok",
    ] = ~metadata_invalid.loc[~metadata_check_missing]

    rename = {
        "file_exists": "probe_file_exists",
        "is_opened": "probe_is_opened",
        "is_decodable": "probe_is_decodable",
        "first_frame_decoded": "probe_first_frame_decoded",
        "middle_frame_decoded": "probe_middle_frame_decoded",
        "last_frame_decoded": "probe_last_frame_decoded",
        "fps": "probe_fps",
        "frame_count": "probe_frame_count",
        "width": "probe_width",
        "height": "probe_height",
        "duration_s": "probe_duration_s",
        "decode_status": "probe_decode_status",
    }

    available_rename = {
        old: new
        for old, new in rename.items()
        if old in video.columns
    }

    video = video.rename(columns=available_rename)

    keep = [
        "clip_id",
        *available_rename.values(),
        "probe_decode_success",
        "probe_metadata_ok",
    ]

    return video[keep]


# ---------------------------------------------------------
# Frame-level blur aggregation
# ---------------------------------------------------------

def calculate_blur_fraction(
    frames: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:

    frames = frames.copy()

    frames["blur_laplacian"] = pd.to_numeric(
        frames["blur_laplacian"],
        errors="coerce",
    )

    valid = frames.dropna(subset=["blur_laplacian"]).copy()

    valid["below_blur_threshold"] = (
        valid["blur_laplacian"] < threshold
    )

    result = (
        valid.groupby("clip_id")
        .agg(
            cv_blur_frac_below=(
                "below_blur_threshold",
                "mean",
            ),
            cv_blur_frames_evaluated=(
                "below_blur_threshold",
                "size",
            ),
        )
        .reset_index()
    )

    return result


# ---------------------------------------------------------
# Apply hard filters
# ---------------------------------------------------------

def apply_hard_filters(
    meta: pd.DataFrame,
    frames: pd.DataFrame,
    video: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:

    threshold = cfg["blur_frame_thr"]

    if threshold is None:
        raise ValueError("Set blur_frame_thr before running filters.")

    blur = calculate_blur_fraction(frames, threshold)

    d = meta.merge(
        blur,
        on="clip_id",
        how="left",
        validate="one_to_one",
    )

    video_prepared = prepare_video_audit(video)

    d = d.merge(
        video_prepared,
        on="clip_id",
        how="left",
        validate="one_to_one",
    )

    # Numeric conversion for filter inputs.
    numeric_columns = [
        "cv_duration_s",
        "cv_sampled_frames",
        "cv_blur_median",
        "cv_brightness_mean",
        "cv_dark_fraction_mean",
        "cv_bright_fraction_mean",
        "cv_motion_valid_fraction",
        "mp_hand_visible_fraction",
        "probe_duration_s",
    ]

    for column in numeric_columns:
        d[column] = pd.to_numeric(
            d[column],
            errors="coerce",
        )

    # Prefer video-audit duration when available.
    d["filter_duration_s"] = d["probe_duration_s"].combine_first(
        d["cv_duration_s"]
    )

    # Explicit decode failures are hard rejections.
    decode_error = (
        d["probe_decode_success"].eq(False)
        | d["probe_metadata_ok"].eq(False)
    ).fillna(False)

    reasons = {
        "decode_error": decode_error,

        "too_short": (
            d["filter_duration_s"] < cfg["min_duration_s"]
        ).fillna(False),

        "no_sampled_frames": (
            d["cv_sampled_frames"] < cfg["min_sampled_frames"]
        ).fillna(False),

        "extreme_blur": (
            d["cv_blur_frac_below"] >= cfg["blur_reject_frac"]
        ).fillna(False),

        "no_hands": (
            d["mp_hand_visible_fraction"]
            < cfg["min_hand_visible_fraction"]
        ).fillna(False),
    }

    reason_df = pd.DataFrame(reasons, index=d.index)
    reason_order = list(reasons)

    # Soft flags never cause rejection.
    finger_columns = [
        c for c in d.columns
        if c.startswith("ref_finger_mean_confidence_")
    ]

    if finger_columns:
        finger_confidence = d[finger_columns].apply(
            pd.to_numeric,
            errors="coerce",
        ).min(axis=1)
    else:
        finger_confidence = pd.Series(
            np.nan,
            index=d.index,
        )

    soft = {
        "low_hand_visibility": (
            d["mp_hand_visible_fraction"]
            < cfg["flag_hand_visible_below"]
        ),

        "dim_footage": (
            d["cv_brightness_mean"]
            < cfg["flag_brightness_below"]
        ),

        "clipped_pixels": (
            d["cv_dark_fraction_mean"].fillna(0)
            + d["cv_bright_fraction_mean"].fillna(0)
            > cfg["flag_clipped_frac_above"]
        ),

        "short_clip": (
            d["filter_duration_s"]
            < cfg["flag_short_clip_s"]
        ),

        "low_finger_conf": (
            finger_confidence
            < cfg["flag_finger_conf_below"]
        ),

        "motion_tracking_unreliable": (
            d["cv_motion_valid_fraction"]
            < cfg["flag_motion_valid_below"]
        ),

        "hand_label_conflict": (
            d["attr_hand_label_conflict"]
            .fillna(False)
            .astype(bool)
            if "attr_hand_label_conflict" in d.columns
            else pd.Series(False, index=d.index)
        ),
    }

    soft_df = pd.DataFrame(soft, index=d.index).fillna(False)

    # Missing inputs are recorded separately, not silently treated
    # as successful measurements.
    required_measurements = [
        "cv_blur_frac_below",
        "cv_sampled_frames",
        "filter_duration_s",
        "mp_hand_visible_fraction",
        "probe_decode_success",
        "probe_metadata_ok",
    ]

    missing_df = pd.DataFrame(
        {
            f"missing:{column}": d[column].isna()
            for column in required_measurements
        },
        index=d.index,
    )

    out = d[["clip_id", "task"]].copy()

    out["decision"] = np.where(
        reason_df.any(axis=1),
        "reject",
        "keep",
    )

    out["primary_reason"] = reason_df.apply(
        lambda row: next(
            (
                name for name in reason_order
                if row[name]
            ),
            "passed_all_hard_filters",
        ),
        axis=1,
    )

    out["reject_reasons"] = reason_df.apply(
        lambda row: ";".join(
            name for name in reason_order
            if row[name]
        ),
        axis=1,
    )

    out["flags"] = pd.concat(
        [soft_df, missing_df],
        axis=1,
    ).apply(
        lambda row: ";".join(
            name for name in row.index
            if row[name]
        ),
        axis=1,
    )

    # Keep useful measurements in the decision log.
    output_columns = [
        "filter_duration_s",
        "cv_sampled_frames",
        "cv_blur_median",
        "cv_blur_frac_below",
        "cv_blur_frames_evaluated",
        "mp_hand_visible_fraction",
        "cv_brightness_mean",
        "cv_dark_fraction_mean",
        "cv_bright_fraction_mean",
        "cv_motion_valid_fraction",
        "probe_decode_success",
        "probe_metadata_ok",
        "manual_usability_1to5",
        "manual_tags",
    ]

    for column in output_columns:
        if column in d.columns:
            out[column] = d[column]

    out["reject_depends_on_model"] = (
        out["reject_reasons"]
        .str.contains(r"(?:^|;)no_hands(?:;|$)", regex=True)
    )

    out["filter_version"] = cfg["version"]
    out["profile"] = cfg["profile"]

    return out


# ---------------------------------------------------------
# Validation and output
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    meta, frames, video = load_inputs()

    print("Loaded metadata:", len(meta), "clips")
    print("Loaded frame metrics:", len(frames), "frames")
    print("Loaded video audit:", len(video), "clips")

    decisions = apply_hard_filters(
        meta,
        frames,
        video,
        FILTER_CONFIG,
    )

    assert len(decisions) == len(meta)
    assert decisions["clip_id"].is_unique

    print("\n=== HARD FILTER DECISIONS ===")
    print(decisions["decision"].value_counts().to_string())

    print("\n=== REJECTED CLIPS ===")
    rejected = decisions.loc[
        decisions["decision"] == "reject",
        ["clip_id", "primary_reason", "reject_reasons"],
    ]

    if rejected.empty:
        print("No clips rejected.")
    else:
        print(rejected.to_string(index=False))

    print("\n=== FLAGGED BUT KEPT ===")
    flagged = decisions.loc[
        (decisions["decision"] == "keep")
        & (decisions["flags"] != ""),
        ["clip_id", "flags"],
    ]

    if flagged.empty:
        print("No kept clips have soft flags.")
    else:
        print(flagged.to_string(index=False))

    # Compare with manual review. This is a diagnostic,
    # not an automatic correction of filter decisions.
    if "manual_usability_1to5" in decisions.columns:
        ratings = pd.to_numeric(
            decisions["manual_usability_1to5"],
            errors="coerce",
        )

        print("\n=== MANUAL REVIEW VALIDATION ===")

        valid = ratings.notna()

        if valid.any():
            print(
                pd.crosstab(
                    ratings[valid],
                    decisions.loc[valid, "decision"],
                ).to_string()
            )

            print(
                "\nManual rating <= 2 but kept:",
                decisions.loc[
                    (ratings <= 2)
                    & (decisions["decision"] == "keep"),
                    "clip_id",
                ].tolist(),
            )

            print(
                "Manual rating >= 4 but rejected:",
                decisions.loc[
                    (ratings >= 4)
                    & (decisions["decision"] == "reject"),
                    "clip_id",
                ].tolist(),
            )

    # Save artifacts.
    decisions.to_parquet(
        OUTPUT_DIR / "hard_filter_decisions.parquet",
        index=False,
    )

    decisions.to_csv(
        OUTPUT_DIR / "hard_filter_decisions.csv",
        index=False,
    )

    config_to_save = {
        **FILTER_CONFIG,
        "built_at_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),
        "input_metadata": str(METADATA_PATH.relative_to(ROOT)),
        "input_frame_metrics": str(FRAME_METRICS_PATH.relative_to(ROOT)),
        "input_video_audit": str(VIDEO_AUDIT_PATH.relative_to(ROOT)),
        "n_clips": len(meta),
        "n_frames": len(frames),
    }

    (OUTPUT_DIR / "filter_config.json").write_text(
        json.dumps(config_to_save, indent=2),
        encoding="utf-8",
    )

    print("\nSaved outputs to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

