from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


# Project root: /home/new/projects/ego2sim
ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = ROOT / "data_audit" / "egodex" / "audits"
OUTPUT_DIR = ROOT / "data_audit" / "egodex" / "selection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# EgoDex dataset licence, as stated by Apple's official repository.
EGODEX_LICENSE = "CC BY-NC-ND 4.0"
EGODEX_LICENSE_URL = "https://creativecommons.org/licenses/by-nc-nd/4.0/"
EGODEX_SOURCE_URL = "https://github.com/apple-aiml-research/ml-egodex"


def load_table(name: str) -> pd.DataFrame:
    """Load a Parquet audit table, falling back to CSV."""
    parquet_path = AUDIT_DIR / f"{name}.parquet"
    csv_path = AUDIT_DIR / f"{name}.csv"

    if parquet_path.exists():
        return pd.read_parquet(parquet_path)

    if csv_path.exists():
        return pd.read_csv(csv_path)

    raise FileNotFoundError(
        f"Could not find {name}.parquet or {name}.csv in {AUDIT_DIR}"
    )


def assert_one_row_per_clip(df: pd.DataFrame, name: str) -> None:
    if "clip_id" not in df.columns:
        raise ValueError(f"{name} has no clip_id column")

    duplicates = df.loc[df["clip_id"].duplicated(), "clip_id"].unique()

    if len(duplicates):
        raise ValueError(
            f"{name} contains duplicate clip_id values: "
            f"{duplicates[:10].tolist()}"
        )


def attach(
    meta: pd.DataFrame,
    df: pd.DataFrame,
    prefix: str,
    cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Attach a one-row-per-clip table.

    Prefixes preserve the origin of each group of fields.
    A one-to-one merge prevents accidental row multiplication.
    """
    assert_one_row_per_clip(df, f"{prefix} source table")

    if cols is None:
        cols = [c for c in df.columns if c != "clip_id"]

    missing_cols = [c for c in cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"{prefix} source table is missing requested columns: {missing_cols}"
        )

    selected = df[["clip_id"] + cols].copy()
    selected = selected.rename(
        columns={c: f"{prefix}{c}" for c in cols}
    )

    result = meta.merge(
        selected,
        on="clip_id",
        how="left",
        validate="one_to_one",
    )

    if len(result) != len(meta):
        raise AssertionError(
            f"Row count changed while attaching {prefix}"
        )

    return result


# ---------------------------------------------------------------------
# 1. Load the existing Stage 1 tables
# ---------------------------------------------------------------------

manifest = load_table("manifest_50")
hdf5 = load_table("hdf5_summary")
confidence = load_table("hand_confidence_audit")
visual = load_table("clip_visual_metrics_5fps")
mediapipe = load_table("clip_mediapipe_hands_5fps")
labels = load_table("label_alignment_checks")
manual = load_table("manual_review")

assert_one_row_per_clip(manifest, "manifest_50")
assert_one_row_per_clip(hdf5, "hdf5_summary")
assert_one_row_per_clip(visual, "clip_visual_metrics_5fps")
assert_one_row_per_clip(mediapipe, "clip_mediapipe_hands_5fps")
assert_one_row_per_clip(labels, "label_alignment_checks")
assert_one_row_per_clip(manual, "manual_review")

expected_ids = set(manifest["clip_id"])

for name, table in {
    "hdf5_summary": hdf5,
    "clip_visual_metrics_5fps": visual,
    "clip_mediapipe_hands_5fps": mediapipe,
    "label_alignment_checks": labels,
    "manual_review": manual,
}.items():
    actual_ids = set(table["clip_id"])
    missing = expected_ids - actual_ids
    extra = actual_ids - expected_ids

    if missing or extra:
        raise ValueError(
            f"{name} does not match the manifest. "
            f"Missing: {len(missing)}, extra: {len(extra)}. "
            f"Missing examples: {list(missing)[:5]}, "
            f"extra examples: {list(extra)[:5]}"
        )


# ---------------------------------------------------------------------
# 2. Start with one row per manifest clip
# ---------------------------------------------------------------------

base_columns = [
    c for c in [
        "clip_id",
        "task",
        "video_path",
        "hdf5_path",
    ]
    if c in manifest.columns
]

meta = manifest[base_columns].copy()

meta["source_dataset"] = "EgoDex"
meta["license"] = EGODEX_LICENSE
meta["license_url"] = EGODEX_LICENSE_URL
meta["dataset_source_url"] = EGODEX_SOURCE_URL


# ---------------------------------------------------------------------
# 3. Attach HDF5 annotation summary
# ---------------------------------------------------------------------

hdf5_columns = [
    c for c in [
        "frame_count",
        "transform_count",
        "confidence_count",
        "has_intrinsics",
    ]
    if c in hdf5.columns
]

meta = attach(meta, hdf5, "ref_", hdf5_columns)


# ---------------------------------------------------------------------
# 4. Convert long-form HDF5 confidence data into one row per clip
# ---------------------------------------------------------------------

confidence_available = confidence[
    confidence["confidence_available"].fillna(False).astype(bool)
].copy()

confidence_metrics = [
    "hand_mean_confidence",
    "hand_zero_fraction",
    "hand_positive_fraction",
    "finger_mean_confidence",
    "finger_zero_fraction",
    "finger_positive_fraction",
]

confidence_metrics = [
    c for c in confidence_metrics if c in confidence_available.columns
]

if not confidence_available.empty:
    # A clip should have at most one row per side.
    if confidence_available.duplicated(["clip_id", "side"]).any():
        raise ValueError(
            "hand_confidence_audit contains duplicate clip_id/side rows. "
            "Inspect the source table before pivoting."
        )

    confidence_wide = confidence_available.pivot(
        index="clip_id",
        columns="side",
        values=confidence_metrics,
    )

    confidence_wide.columns = [
        f"{metric}_{side}"
        for metric, side in confidence_wide.columns
    ]

    confidence_wide = confidence_wide.reset_index()

    meta = attach(
        meta,
        confidence_wide,
        "ref_",
        [c for c in confidence_wide.columns if c != "clip_id"],
    )


# ---------------------------------------------------------------------
# 5. Attach dataset label and alignment information
# ---------------------------------------------------------------------

label_columns = [
    c for c in [
        "human_hands",
        "llm_hands",
        "env_hand",
        "hand_label_conflict",
    ]
    if c in labels.columns
]

meta = attach(meta, labels, "attr_", label_columns)


# ---------------------------------------------------------------------
# 6. Attach computed visual metrics
# ---------------------------------------------------------------------

visual_columns = [
    c for c in visual.columns
    if c not in {"clip_id", "task", "video_path"}
]

meta = attach(meta, visual, "cv_", visual_columns)


# ---------------------------------------------------------------------
# 7. Attach MediaPipe predictions
# ---------------------------------------------------------------------

mp_columns = [
    c for c in mediapipe.columns
    if c != "clip_id"
]

meta = attach(meta, mediapipe, "mp_", mp_columns)


# ---------------------------------------------------------------------
# 8. Attach manual review
# ---------------------------------------------------------------------

manual_columns = [
    c for c in manual.columns
    if c not in {"clip_id", "task", "duration_s"}
]

meta = attach(meta, manual, "manual_", manual_columns)


# ---------------------------------------------------------------------
# 9. Record missing source groups without treating them as failures
# ---------------------------------------------------------------------

PROVENANCE = {
    "ref_": "EgoDex device annotation/reference; not independently verified ground truth",
    "attr_": "EgoDex dataset labels or derived label-alignment check",
    "cv_": "Computed from video pixels",
    "mp_": "Model prediction: MediaPipe Hands",
    "manual_": "Human manual review",
}

def provenance_for_column(column: str) -> str:
    for prefix, description in PROVENANCE.items():
        if column.startswith(prefix):
            return description

    if column in {
        "clip_id", "task", "video_path", "hdf5_path",
        "source_dataset", "license", "license_url",
        "dataset_source_url",
    }:
        return "Dataset manifest or dataset-level source information"

    return "Pipeline-generated"


provenance = {
    column: provenance_for_column(column)
    for column in meta.columns
}

# This is a completeness indicator only. Missing values are NOT rejections.
source_prefixes = list(PROVENANCE)

def missing_groups(row: pd.Series) -> str:
    missing = []

    for prefix in source_prefixes:
        columns = [
            c for c in meta.columns if c.startswith(prefix)
        ]

        if columns and row[columns].isna().all():
            missing.append(prefix.rstrip("_"))

    return ";".join(missing)


meta["missing_metadata_groups"] = meta.apply(
    missing_groups,
    axis=1,
)

provenance["missing_metadata_groups"] = (
    "Pipeline completeness indicator; missing source data is not a quality failure"
)


# ---------------------------------------------------------------------
# 10. Validate and save
# ---------------------------------------------------------------------

assert meta["clip_id"].is_unique
assert len(meta) == len(manifest)

if set(meta["clip_id"]) != expected_ids:
    raise AssertionError("Final metadata clip IDs differ from the manifest")

meta = meta.sort_values("clip_id").reset_index(drop=True)

meta.to_parquet(
    OUTPUT_DIR / "metadata.parquet",
    index=False,
)

meta.to_csv(
    OUTPUT_DIR / "metadata.csv",
    index=False,
)

(OUTPUT_DIR / "column_provenance.json").write_text(
    json.dumps(provenance, indent=2),
    encoding="utf-8",
)

print(f"Metadata shape: {meta.shape}")
print(f"Unique clips: {meta['clip_id'].nunique()}")
print(f"Expected clips: {len(manifest)}")
print("\nMissing metadata groups:")
print(meta["missing_metadata_groups"].value_counts(dropna=False))

print(f"\nSaved files to: {OUTPUT_DIR}")

