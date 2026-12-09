from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import h5py
import mediapipe
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "harvest" / "output"

METADATA_PATH = ROOT / "data_audit" / "egodex" / "selection" / "metadata.parquet"
DECISIONS_PATH = ROOT / "harvest" / "output" / "hard_filter_decisions.parquet"

PIPELINE_VERSION = "stage2-provenance-0.1"

MEDIAPIPE_PARAMETERS = {
    "model": "hand_landmarker_full",
    "sampling_fps": 5,
    "min_detection_confidence": 0.5,
    "min_presence_confidence": 0.5,
    "input_is_mirrored": False,
}

MANUAL_PARAMETERS = {
    "annotator": "Aditi",
    "rubric_version": "informal_clip_level_review",
    "review_date": "Dec-08",
}


def package_version(module):
    return getattr(module, "__version__", "unknown")


@lru_cache(maxsize=1)
def ffmpeg_version():
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.splitlines()[0] if result.stdout else "unknown"
    except (FileNotFoundError, IndexError):
        return "unknown"


# ---------------------------------------------------------
# Provenance taxonomy
# ---------------------------------------------------------

STATUSES = {
    "ground_truth",
    "reference_annotation",
    "human_annotation",
    "model_prediction",
    "measured",
    "derived",
    "dataset_metadata",
    "pipeline_metadata",
    "unverified_origin",
}


def provenance(
    status,
    producer,
    version="not_applicable",
    parameters=None,
    upstream_status=None,
    note="",
):
    if status not in STATUSES:
        raise ValueError(f"Invalid provenance status: {status}")

    return {
        "status": status,
        "producer": producer,
        "version": version,
        "parameters": parameters or {},
        "upstream_status": upstream_status,
        "note": note,
    }


# ---------------------------------------------------------
# Column classification
# ---------------------------------------------------------

def classify_column(column: str, table_name: str) -> dict:

    # Dataset and pipeline identity
    if column in {
        "clip_id",
        "task",
        "cohort",
        "video_path",
        "hdf5_path",
        "source_dataset",
        "license",
        "license_url",
        "dataset_source_url",
    }:
        return provenance(
            "dataset_metadata",
            "EgoDex dataset manifest",
            note="Dataset identity or metadata.",
        )

    if column in {
        "is_synthetic",
        "pipeline_version",
        "built_at_utc",
    }:
        return provenance(
            "pipeline_metadata",
            "ego2sim pipeline",
            version=PIPELINE_VERSION,
            note="Processing-run metadata.",
        )

    # Metadata assembly diagnostics
    if column == "missing_metadata_groups":
        return provenance(
            "derived",
            "ego2sim metadata assembly pipeline",
            version=PIPELINE_VERSION,
            upstream_status="multiple_sources",
            note=(
                "Records metadata groups unavailable during metadata "
                "assembly. Not a ground-truth annotation."
            ),
        )

    # Selection decisions
    if column in {
        "decision",
        "primary_reason",
        "reject_reasons",
        "flags",
        "reject_depends_on_model",
        "filter_version",
        "profile",
    }:
        return provenance(
            "derived",
            "ego2sim hard-filter rules",
            version="hf-0.1",
            note="Rule output; inherits uncertainty from its inputs.",
        )

    # Derived hard-filter aggregates.
    # These must appear before the generic cv_ rule below.
    if column in {
        "cv_blur_frac_below",
        "cv_blur_frames_evaluated",
        "filter_duration_s",
    }:
        return provenance(
            "derived",
            "ego2sim hard-filter pipeline",
            version="hf-0.1",
            note=(
                "Computed from existing frame-level visual metrics "
                "or video metadata measurements."
            ),
        )

    # ffprobe / ffmpeg
    if column.startswith("probe_"):
        return provenance(
            "measured",
            "ffprobe / ffmpeg",
            version=ffmpeg_version(),
            note="Video metadata or decode validation.",
        )

    # Computer vision measurements
    if column.startswith("cv_"):
        return provenance(
            "measured",
            "OpenCV",
            version=package_version(cv2),
            parameters={
                "sampling_fps": 5,
                "work_width": 960,
            },
            note="Pixel-derived measurement, not a semantic label.",
        )

    # EgoDex device-provided tracking confidence
    if re.match(r"^ref_(hand|finger)_", column):
        return provenance(
            "reference_annotation",
            "EgoDex device-provided tracking confidence",
            note=(
                "Device tracking confidence. "
                "Not independently validated ground-truth accuracy."
            ),
        )

    # HDF5 structural metadata
    if column.startswith("ref_"):
        return provenance(
            "measured",
            "h5py HDF5 structural audit",
            version=package_version(h5py),
            note="HDF5 structure, counts or availability.",
        )

    # Raw LLM-generated descriptions, if added later
    if column.startswith("attr_llm_description"):
        return provenance(
            "model_prediction",
            "GPT-4",
            note="LLM-generated language description.",
        )

    if column == "attr_llm_type":
        return provenance(
            "dataset_metadata",
            "EgoDex HDF5 attributes",
            note="Identifies the LLM annotation type.",
        )

    # Parsed label indicators
    if column == "attr_human_hands":
        return provenance(
            "derived",
            "ego2sim label-alignment parser",
            upstream_status="human_annotation",
            note="Parsed from collector-provided language metadata.",
        )

    if column == "attr_llm_hands":
        return provenance(
            "derived",
            "ego2sim label-alignment parser",
            upstream_status="model_prediction",
            note="Parsed from LLM-generated language metadata.",
        )

    if column == "attr_env_hand":
        return provenance(
            "derived",
            "ego2sim label-alignment parser",
            upstream_status="human_annotation",
            note="Parsed from collector-provided environment metadata.",
        )

    if column == "attr_hand_label_conflict":
        return provenance(
            "derived",
            "ego2sim label-alignment check",
            upstream_status="multiple_sources",
            note="Heuristic conflict indicator.",
        )

    if column.startswith("attr_"):
        return provenance(
            "unverified_origin",
            "EgoDex dataset attributes",
            note=(
                "Verify the original producer before using "
                "as an evaluation label."
            ),
        )

    # MediaPipe predictions
    if column.startswith("mp_"):
        return provenance(
            "model_prediction",
            "MediaPipe Hands",
            version=package_version(mediapipe),
            parameters=MEDIAPIPE_PARAMETERS,
            note=(
                "Model output; detection miss does not prove "
                "hand absence."
            ),
        )

    # Human review
    if column.startswith("manual_"):
        return provenance(
            "human_annotation",
            "Manual clip review",
            parameters=MANUAL_PARAMETERS,
            note="Clip-level manual tags, ratings or notes.",
        )

    # Selection scores and clusters
    if column in {
        "quality_score",
        "interaction_score",
        "novelty_score",
        "annotation_suitability_score",
        "final_score",
        "selection_status",
        "cluster_id",
    }:
        return provenance(
            "derived",
            "ego2sim selection pipeline",
            version=PIPELINE_VERSION,
            note="Computed selection result, not ground truth.",
        )

    raise ValueError(
        f"Unclassified column {column!r} in {table_name}. "
        "Add an explicit provenance rule."
    )


def build_registry(df: pd.DataFrame, table_name: str):
    records = []

    for column in df.columns:
        details = classify_column(column, table_name)

        records.append({
            "table": table_name,
            "column": column,
            "status": details["status"],
            "producer": details["producer"],
            "version": details["version"],
            "parameters": json.dumps(
                details["parameters"],
                sort_keys=True,
            ),
            "upstream_status": details["upstream_status"],
            "note": details["note"],
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------
# Load existing local outputs
# ---------------------------------------------------------

def main():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {METADATA_PATH}. Run build_metadata.py first."
        )

    if not DECISIONS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {DECISIONS_PATH}. Run hard_filters.py first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_parquet(METADATA_PATH)
    decisions = pd.read_parquet(DECISIONS_PATH)

    for name, df in [
        ("metadata", meta),
        ("decisions", decisions),
    ]:
        if "clip_id" not in df.columns:
            raise ValueError(f"{name} is missing the clip_id column.")

        if df["clip_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate clip IDs.")

    if set(meta["clip_id"]) != set(decisions["clip_id"]):
        raise ValueError(
            "Metadata and decisions do not contain the same clip IDs."
        )

    # Row-level provenance
    if "cohort" in meta.columns:
        meta["is_synthetic"] = meta["cohort"].eq("synthetic")
    else:
        meta["is_synthetic"] = False

    meta["pipeline_version"] = PIPELINE_VERSION
    meta["built_at_utc"] = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    if "reject_reasons" in decisions.columns:
        decisions["reject_depends_on_model"] = (
            decisions["reject_reasons"]
            .fillna("")
            .str.contains("no_hands", case=False)
        )

    decisions = decisions.drop(
        columns=[
            c for c in (
                "is_synthetic",
                "pipeline_version",
                "built_at_utc",
            )
            if c in decisions.columns
        ],
        errors="ignore",
    )

    decisions = decisions.merge(
        meta[
            [
                "clip_id",
                "is_synthetic",
                "pipeline_version",
                "built_at_utc",
            ]
        ],
        on="clip_id",
        how="left",
        validate="one_to_one",
    )

    # Build registry
    registry = pd.concat(
        [
            build_registry(meta, "metadata"),
            build_registry(decisions, "hard_filter_decisions"),
        ],
        ignore_index=True,
    )

    if registry.duplicated(["table", "column"]).any():
        raise AssertionError("Duplicate registry entries.")

    # Save artifacts
    registry.to_parquet(
        OUTPUT_DIR / "column_registry.parquet",
        index=False,
    )

    registry.to_csv(
        OUTPUT_DIR / "column_registry.csv",
        index=False,
    )

    (OUTPUT_DIR / "column_provenance.json").write_text(
        registry.to_json(orient="records", indent=2),
        encoding="utf-8",
    )

    meta.to_parquet(METADATA_PATH, index=False)

    decisions.to_parquet(
        DECISIONS_PATH,
        index=False,
    )

    print("\n=== PROVENANCE SUMMARY ===")
    print(registry["status"].value_counts().to_string())

    print(
        "\nGround-truth columns:",
        (registry["status"] == "ground_truth").sum(),
    )

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

