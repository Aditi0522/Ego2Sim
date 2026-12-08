
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ROOT = Path("data/egodex_phase1")
AUDITS = ROOT / "audits"
OUT = AUDITS / "yield_analysis"
OUT.mkdir(parents=True, exist_ok=True)

# Heuristic thresholds, not ground-truth calibrated values.
BLUR_QUANTILE = 0.05
IDLE_QUANTILE = 0.05
SHAKE_QUANTILE = 0.95
EXPOSURE_LIMIT = 0.05

PROFILES = {
    "hand_trajectory_supervision": [
        "hands_visible",
        "not_idle",
        "sharp",
        "exposure_ok",
        "stable",
    ],
    "action_segmentation": [
        "not_idle",
        "exposure_ok",
    ],
}

PRIORITY = [
    "hands_visible",
    "not_idle",
    "sharp",
    "exposure_ok",
    "stable",
]


# ------------------------------------------------------------
# Load existing outputs
# ------------------------------------------------------------

manual = pd.read_csv(ROOT / "manual_review.csv")

visual = pd.read_parquet(
    AUDITS / "frame_visual_metrics_5fps.parquet"
)

hands = pd.read_parquet(
    AUDITS / "frame_mediapipe_hands_5fps.parquet"
)

clip_visual = pd.read_parquet(
    AUDITS / "clip_visual_metrics_5fps.parquet"
)

required_visual = {
    "clip_id", "timestamp_s", "blur_laplacian",
    "dark_pixel_fraction", "bright_pixel_fraction",
    "frame_diff_mean_abs", "motion_frac_per_s",
}

required_hands = {
    "clip_id", "timestamp_s", "hand_detected",
}

assert required_visual.issubset(visual.columns)
assert required_hands.issubset(hands.columns)
assert {"clip_id", "duration_s"}.issubset(clip_visual.columns)

# Ensure IDs are consistently represented as strings.
manual["clip_id"] = manual["clip_id"].astype(str)
visual["clip_id"] = visual["clip_id"].astype(str)
hands["clip_id"] = hands["clip_id"].astype(str)
clip_visual["clip_id"] = clip_visual["clip_id"].astype(str)

assert manual["clip_id"].is_unique
assert clip_visual["clip_id"].is_unique

# Manual review and audit IDs should now match exactly.
audit_ids = set(clip_visual["clip_id"])
manual_ids = set(manual["clip_id"])

if manual_ids != audit_ids:
    raise ValueError(
        f"Clip ID mismatch.\n"
        f"Only in manual: {sorted(manual_ids - audit_ids)}\n"
        f"Only in audit: {sorted(audit_ids - manual_ids)}"
    )

if len(manual) != 50 or manual["clip_id"].nunique() != 50:
    raise ValueError("Expected 50 unique manually reviewed clips.")

print("Manual-to-audit mapping: 50/50 clips matched.")


# ------------------------------------------------------------
# Merge frame-level metrics
# ------------------------------------------------------------

frame = visual.merge(
    hands[
        ["clip_id", "timestamp_s", "hand_detected"]
    ],
    on=["clip_id", "timestamp_s"],
    how="left",
    validate="one_to_one",
    indicator=True,
)

# Verify that every visual frame has a corresponding hand result.
if not (frame["_merge"] == "both").all():
    missing = frame.loc[
        frame["_merge"] != "both",
        ["clip_id", "timestamp_s"],
    ]
    raise ValueError(
        "Some visual frames have no matching MediaPipe result:\n"
        + missing.head(20).to_string(index=False)
    )

frame = frame.drop(columns="_merge")

frame = frame.merge(
    clip_visual[["clip_id", "duration_s"]],
    on="clip_id",
    how="left",
    validate="many_to_one",
)

if frame["duration_s"].isna().any():
    raise ValueError("Some frame rows have no clip duration.")

frame = frame.sort_values(
    ["clip_id", "timestamp_s"]
).reset_index(drop=True)



# ------------------------------------------------------------
# Assign represented duration to each sampled frame
#
# Each sampled frame represents the interval until the next
# sampled timestamp. The first frame also covers the interval
# from time zero to its timestamp.
# The final frame covers the remaining clip duration.
# ------------------------------------------------------------

frame = frame.sort_values(
    ["clip_id", "timestamp_s"]
).reset_index(drop=True)

# Validate timestamps before calculating frame weights.
if (frame["timestamp_s"] < 0).any():
    raise ValueError("Negative frame timestamps detected.")

if (
    frame["timestamp_s"] > frame["duration_s"]
).any():
    raise ValueError("Frame timestamp exceeds clip duration.")

if frame.duplicated(["clip_id", "timestamp_s"]).any():
    raise ValueError("Duplicate frame timestamps detected.")

# Get the next sampled timestamp within each clip.
next_timestamp = (
    frame.groupby("clip_id")["timestamp_s"]
    .shift(-1)
)

# For the final frame, use the clip's actual duration.
next_timestamp = next_timestamp.fillna(frame["duration_s"])

# Each frame represents the interval until the next sample.
frame["frame_seconds"] = (
    next_timestamp - frame["timestamp_s"]
).clip(lower=0)

# Extend the first frame's represented interval back to time zero.
first_frame_mask = ~frame["clip_id"].duplicated()

frame.loc[first_frame_mask, "frame_seconds"] += (
    frame.loc[first_frame_mask, "timestamp_s"]
)

# Verify that represented frame durations cover each clip.
duration_check = (
    frame.groupby("clip_id")["frame_seconds"]
    .sum()
    .rename("represented_seconds")
    .reset_index()
    .merge(
        clip_visual[["clip_id", "duration_s"]],
        on="clip_id",
        validate="one_to_one",
    )
)

duration_check["duration_difference"] = (
    duration_check["duration_s"]
    - duration_check["represented_seconds"]
)

if not np.allclose(
    duration_check["represented_seconds"],
    duration_check["duration_s"],
    atol=0.05,
):
    raise ValueError(
        "Frame duration weights do not cover the full clip duration:\n"
        + duration_check.loc[
            ~np.isclose(
                duration_check["represented_seconds"],
                duration_check["duration_s"],
                atol=0.05,
            )
        ].to_string(index=False)
    )

print("Frame duration weights validated for all clips.")


# ------------------------------------------------------------
# Define frame-level pass/fail checks
# ------------------------------------------------------------

frame["exposure_clipped_fraction"] = (
    frame["dark_pixel_fraction"].fillna(0)
    + frame["bright_pixel_fraction"].fillna(0)
)

thresholds = {
    "blur_min": float(
        frame["blur_laplacian"].quantile(BLUR_QUANTILE)
    ),
    "activity_min": float(
        frame["frame_diff_mean_abs"].quantile(IDLE_QUANTILE)
    ),
    "motion_max": float(
        frame["motion_frac_per_s"].quantile(SHAKE_QUANTILE)
    ),
    "exposure_max": EXPOSURE_LIMIT,
}

# Nullable checks: missing measurements remain unknown.
frame["hands_visible"] = (
    frame["hand_detected"].astype("boolean")
)

frame["not_idle"] = (
    frame["frame_diff_mean_abs"] >= thresholds["activity_min"]
).where(frame["frame_diff_mean_abs"].notna())

frame["sharp"] = (
    frame["blur_laplacian"] >= thresholds["blur_min"]
).where(frame["blur_laplacian"].notna())

frame["exposure_ok"] = (
    frame["exposure_clipped_fraction"] <= thresholds["exposure_max"]
).where(
    frame["dark_pixel_fraction"].notna()
    & frame["bright_pixel_fraction"].notna()
)

frame["stable"] = (
    frame["motion_frac_per_s"] <= thresholds["motion_max"]
).where(frame["motion_frac_per_s"].notna())


# ------------------------------------------------------------
# Calculate yield for each profile
#
# Only seconds with all required measurements available enter
# the evaluated denominator. Unknown seconds are reported
# separately as coverage.
# ------------------------------------------------------------

clip_results = []

for profile_name, checks in PROFILES.items():

    valid = frame[checks].notna().all(axis=1)

    passed = frame[checks].fillna(False).all(axis=1)

    evaluated_seconds = (
        frame.loc[valid]
        .groupby("clip_id")["frame_seconds"]
        .sum()
    )

    usable_seconds = (
        frame.loc[valid & passed]
        .groupby("clip_id")["frame_seconds"]
        .sum()
    )

    total_seconds = (
        frame.groupby("clip_id")["frame_seconds"]
        .sum()
    )

    result = pd.DataFrame({
        "total_seconds": total_seconds,
        "evaluated_seconds": evaluated_seconds,
        "usable_seconds": usable_seconds,
    }).fillna(0)

    result["unevaluated_seconds"] = (
        result["total_seconds"] - result["evaluated_seconds"]
    ).clip(lower=0)

    result["evaluation_coverage"] = (
        result["evaluated_seconds"]
        / result["total_seconds"].replace(0, np.nan)
    )

    result["yield_fraction"] = (
        result["usable_seconds"]
        / result["evaluated_seconds"].replace(0, np.nan)
    )

    result["profile"] = profile_name
    result = result.reset_index()

    clip_results.append(result)


yield_by_clip = pd.concat(
    clip_results,
    ignore_index=True,
)

yield_by_clip = yield_by_clip.merge(
    clip_visual[["clip_id", "task", "duration_s"]],
    on="clip_id",
    how="left",
)

yield_by_clip = yield_by_clip.merge(
    manual[
        [
            "clip_id", "tags",
            "usability_1to5", "notes", "worst_timestamp",
        ]
    ],
    on="clip_id",
    how="left",
    validate="many_to_one",
)

yield_by_clip.to_csv(
    OUT / "yield_by_clip.csv",
    index=False,
)


# ------------------------------------------------------------
# Failure breakdown
#
# Overlapping failure seconds: a frame can fail multiple checks.
# First-failure seconds: each evaluated frame is assigned only
# to the first failed check in PRIORITY order.
# ------------------------------------------------------------

failure_rows = []

for profile_name, checks in PROFILES.items():

    valid = frame[checks].notna().all(axis=1)

    evaluated = frame.loc[valid].copy()

    for check in checks:
        failed = ~evaluated[check].astype(bool)

        failure_rows.append({
            "profile": profile_name,
            "failure_check": check,
            "overlapping_failed_seconds": float(
                evaluated.loc[failed, "frame_seconds"].sum()
            ),
            "first_failure_seconds": np.nan,
        })

    remaining = pd.Series(
        True,
        index=evaluated.index,
    )

    for check in [x for x in PRIORITY if x in checks]:

        failed_here = (
            remaining
            & ~evaluated[check].astype(bool)
        )

        failure_rows.append({
            "profile": profile_name,
            "failure_check": check,
            "overlapping_failed_seconds": np.nan,
            "first_failure_seconds": float(
                evaluated.loc[
                    failed_here, "frame_seconds"
                ].sum()
            ),
        })

        remaining &= evaluated[check].astype(bool)


loss_breakdown = pd.DataFrame(failure_rows)

loss_breakdown.to_csv(
    OUT / "yield_loss_breakdown.csv",
    index=False,
)


# ------------------------------------------------------------
# Save thresholds
# ------------------------------------------------------------

pd.DataFrame(
    [
        {"threshold": key, "value": value}
        for key, value in thresholds.items()
    ]
).to_csv(
    OUT / "yield_thresholds.csv",
    index=False,
)


# ------------------------------------------------------------
# Overall summaries and clip-level bootstrap intervals
#
# Bootstrap resamples clips, not individual frames.
# ------------------------------------------------------------

rng = np.random.default_rng(42)


def bootstrap_clip_ci(data, iterations=5000):

    data = data[
        data["evaluated_seconds"] > 0
    ].copy()

    if len(data) == 0:
        return np.nan, np.nan

    yields = data["yield_fraction"].to_numpy()
    weights = data["evaluated_seconds"].to_numpy()

    estimates = []

    for _ in range(iterations):

        indices = rng.integers(
            0,
            len(data),
            len(data),
        )

        sampled_yields = yields[indices]
        sampled_weights = weights[indices]

        estimates.append(
            np.average(
                sampled_yields,
                weights=sampled_weights,
            )
        )

    return tuple(
        np.quantile(estimates, [0.025, 0.975])
    )


summaries = {}

for profile_name in PROFILES:

    data = yield_by_clip[
        yield_by_clip["profile"] == profile_name
    ].copy()

    total = data["total_seconds"].sum()
    evaluated = data["evaluated_seconds"].sum()
    usable = data["usable_seconds"].sum()

    overall_yield = (
        usable / evaluated if evaluated else np.nan
    )

    coverage = (
        evaluated / total if total else np.nan
    )

    ci_low, ci_high = bootstrap_clip_ci(data)

    summaries[profile_name] = {
        "clips": int(data["clip_id"].nunique()),
        "total_seconds": float(total),
        "evaluated_seconds": float(evaluated),
        "usable_seconds": float(usable),
        "unevaluated_seconds": float(total - evaluated),
        "evaluation_coverage": float(coverage),
        "yield_fraction_of_evaluated_seconds": float(overall_yield),
        "yield_percent": float(overall_yield * 100),
        "bootstrap_95_ci_percent": [
            float(ci_low * 100),
            float(ci_high * 100),
        ],
    }


# ------------------------------------------------------------
# Manual review summary
# ------------------------------------------------------------

manual["tags"] = (
    manual["tags"]
    .fillna("unlabelled")
    .astype(str)
)

tag_counts = (
    manual.assign(
        individual_tag=manual["tags"].str.split(r"\s*,\s*")
    )
    .explode("individual_tag")["individual_tag"]
    .value_counts()
    .to_dict()
)

manual_rating_counts = (
    manual["usability_1to5"]
    .value_counts(dropna=False)
    .sort_index()
    .to_dict()
)

# Exploratory association only; not a validation metric.
trajectory = yield_by_clip[
    yield_by_clip["profile"] == "hand_trajectory_supervision"
].copy()

spearman = trajectory[
    ["yield_fraction", "usability_1to5"]
].corr(method="spearman").iloc[0, 1]



# ------------------------------------------------------------
# Good / bad examples based on manual review
#
# Good: manually tagged only as "ok".
# Bad: manually tagged with at least one failure mode.
# Ranking within each group uses automated trajectory yield.
# ------------------------------------------------------------

trajectory = yield_by_clip[
    yield_by_clip["profile"] == "hand_trajectory_supervision"
].copy()

def parse_tags(value):
    if pd.isna(value):
        return set()

    return {
        tag.strip().lower()
        for tag in str(value).split(",")
        if tag.strip()
    }


trajectory["manual_tags"] = trajectory["tags"].apply(parse_tags)

failure_tags = {
    "camera_angle",
    "occlusion",
    "lighting",
}

trajectory["has_manual_failure"] = trajectory[
    "manual_tags"
].apply(lambda tags: bool(tags & failure_tags))

trajectory["manually_ok"] = trajectory[
    "manual_tags"
].apply(lambda tags: tags == {"ok"})

# Highest-yield manually approved clips.
good_examples = (
    trajectory[
        trajectory["manually_ok"]
        & trajectory["yield_fraction"].notna()
    ]
    .sort_values(
        "yield_fraction",
        ascending=False,
    )
    .head(5)
)

# Lowest-yield clips with manually identified failure modes.
bad_examples = (
    trajectory[
        trajectory["has_manual_failure"]
        & trajectory["yield_fraction"].notna()
    ]
    .sort_values(
        "yield_fraction",
        ascending=True,
    )
    .head(5)
)


def example_records(df):
    return (
        df[
            [
                "clip_id",
                "task",
                "yield_fraction",
                "evaluation_coverage",
                "tags",
                "usability_1to5",
                "notes",
            ]
        ]
        .astype(object)
        .where(pd.notna(df[
            [
                "clip_id",
                "task",
                "yield_fraction",
                "evaluation_coverage",
                "tags",
                "usability_1to5",
                "notes",
            ]
        ]), None)
        .to_dict(orient="records")
    )


print("\n=== GOOD EXAMPLES: MANUALLY TAGGED OK ===")
print(
    good_examples[
        ["clip_id", "yield_fraction", "tags", "usability_1to5"]
    ].to_string(index=False)
)

print("\n=== BAD EXAMPLES: MANUAL FAILURE TAGS ===")
print(
    bad_examples[
        ["clip_id", "yield_fraction", "tags", "usability_1to5"]
    ].to_string(index=False)
)

print(
    f"\nSelected {len(good_examples)} good examples "
    f"and {len(bad_examples)} manually flagged bad examples."
)


# ------------------------------------------------------------
# Save summary
# ------------------------------------------------------------

summary = {
    "method": (
        "Heuristic frame-level yield estimate. "
        "No frame-level ground-truth usable intervals are available."
    ),
    "thresholds": thresholds,
    "profiles": summaries,
    "manual_tag_counts": tag_counts,
    "manual_usability_rating_counts": {
        str(k): int(v)
        for k, v in manual_rating_counts.items()
    },
    "exploratory_spearman_yield_vs_manual_rating": (
        float(spearman) if pd.notna(spearman) else None
    ),
    "good_examples_hand_trajectory": example_records(good_examples),
    "bad_examples_hand_trajectory": example_records(bad_examples),
    "limitations": [
        "Manual review is clip-level, not frame-level.",
        "Thresholds are heuristic quantiles, not calibrated against labelled intervals.",
        "No independent held-out validation cohort exists.",
        "MediaPipe hand detection is a visibility proxy, not hand-pose ground truth.",
        "Frame difference is an activity proxy, not definitive idle detection.",
        "Global motion is a camera-stability proxy and may include scene motion.",
        "Yield is conditional on the selected task profile and thresholds.",
        "The 50-clip pilot is not necessarily representative of all EgoDex footage.",
    ],
}

with open(OUT / "yield_summary.json", "w") as f:
    json.dump(
        summary,
        f,
        indent=2,
        allow_nan=False,
    )


# ------------------------------------------------------------
# Plot profile yields
# ------------------------------------------------------------

plot_data = yield_by_clip.pivot(
    index="clip_id",
    columns="profile",
    values="yield_fraction",
)

ax = plot_data.plot(
    kind="box",
    figsize=(9, 5),
    ylabel="Usable fraction of evaluated seconds",
    title="Estimated yield by task profile",
)

ax.set_ylim(0, 1)

plt.tight_layout()

plt.savefig(
    OUT / "yield_figures.png",
    dpi=180,
)

plt.close()


# ------------------------------------------------------------
# Print report
# ------------------------------------------------------------

print("\n=== THRESHOLDS ===")
print(json.dumps(thresholds, indent=2))

print("\n=== YIELD SUMMARY ===")

for profile, result in summaries.items():

    print(f"\n{profile}")

    print(
        f"  Yield: {result['yield_percent']:.2f}%"
    )

    print(
        "  95% clip-bootstrap CI: "
        f"{result['bootstrap_95_ci_percent'][0]:.2f}% – "
        f"{result['bootstrap_95_ci_percent'][1]:.2f}%"
    )

    print(
        f"  Evaluation coverage: "
        f"{result['evaluation_coverage'] * 100:.2f}%"
    )

    print(
        f"  Usable seconds: {result['usable_seconds']:.2f} / "
        f"{result['evaluated_seconds']:.2f} evaluated seconds"
    )

print("\n=== MANUAL TAG COUNTS ===")
print(tag_counts)

print("\n=== MANUAL RATING COUNTS ===")
print(manual_rating_counts)

print(
    "\nExploratory Spearman correlation "
    "between trajectory yield and manual rating:",
    spearman,
)

print("\n=== GOOD EXAMPLES ===")
print(
    good_examples[
        ["clip_id", "yield_fraction", "tags", "usability_1to5"]
    ].to_string(index=False)
)

print("\n=== BAD EXAMPLES ===")
print(
    bad_examples[
        ["clip_id", "yield_fraction", "tags", "usability_1to5"]
    ].to_string(index=False)
)

print(f"\nOutputs saved to: {OUT.resolve()}")


