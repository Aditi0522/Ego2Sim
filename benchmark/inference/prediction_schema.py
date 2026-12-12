import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.mapping.joint_mapping import JOINT_NAMES, NUM_JOINTS


PREDICTION_COLUMNS = [
    "clip_id",
    "frame_index",
    "timestamp_s",
    "hand",
    "joint_name",
    "x_2d",
    "y_2d",
    "x_3d",
    "y_3d",
    "z_3d",
    "confidence",
    "detection_status",
    "inference_latency_ms",
]

COORDINATE_COLUMNS = ["x_2d", "y_2d", "x_3d", "y_3d", "z_3d"]
NUMERIC_COLUMNS = [*COORDINATE_COLUMNS, "confidence", "inference_latency_ms"]

VALID_HANDS = {"left", "right"}
VALID_DETECTION_STATUSES = {"detected", "missing", "failed"}


def _fail_if(condition, message):
    if condition:
        raise ValueError(message)


def empty_predictions() -> pd.DataFrame:
    return pd.DataFrame(columns=PREDICTION_COLUMNS)


def _normalize_landmarks(landmarks, dimensions: int, field_name: str):
    """Return landmarks as a (NUM_JOINTS, dimensions) array; None becomes NaN."""
    if landmarks is None:
        return np.full((NUM_JOINTS, dimensions), np.nan, dtype=np.float64)

    landmarks = np.asarray(landmarks, dtype=np.float64)
    expected_shape = (NUM_JOINTS, dimensions)

    _fail_if(
        landmarks.shape != expected_shape,
        f"{field_name} must have shape {expected_shape}, "
        f"received {landmarks.shape}",
    )
    return landmarks


def _normalize_confidence(confidence):
    """Return one confidence per joint from None, a scalar or a (NUM_JOINTS,) array."""
    if confidence is None:
        return np.full(NUM_JOINTS, np.nan, dtype=np.float64)

    confidence = np.asarray(confidence, dtype=np.float64)

    if confidence.ndim == 0:
        return np.full(NUM_JOINTS, float(confidence), dtype=np.float64)

    _fail_if(
        confidence.shape != (NUM_JOINTS,),
        f"Confidence must be a scalar or an array of shape ({NUM_JOINTS},).",
    )
    _fail_if(
        np.any(np.isfinite(confidence) & ((confidence < 0) | (confidence > 1))),
        "Confidence values must be between 0 and 1.",
    )
    return confidence


def create_hand_records(
    clip_id: str,
    frame_index: int,
    timestamp_s: float,
    hand: str,
    landmarks_2d=None,
    landmarks_3d=None,
    confidence=None,
    detection_status: str = "detected",
    inference_latency_ms: float = np.nan,
) -> list[dict]:
    """
    Create exactly NUM_JOINTS prediction records for one hand in one frame.

    landmarks_2d: (21, 2) in original-image pixels.
    landmarks_3d: (21, 3); the coordinate convention is documented separately.
    confidence: scalar or (21,) array.
    inference_latency_ms: repeated across the joint records.
    'missing' and 'failed' detections must pass no landmarks or confidence.
    """
    _fail_if(
        not isinstance(clip_id, str) or not clip_id.strip(),
        "clip_id must be a non-empty string.",
    )
    _fail_if(
        hand not in VALID_HANDS,
        f"Invalid hand '{hand}'. Expected 'left' or 'right'.",
    )
    _fail_if(
        detection_status not in VALID_DETECTION_STATUSES,
        f"Invalid detection_status: {detection_status}",
    )
    _fail_if(
        not isinstance(frame_index, (int, np.integer)) or frame_index < 0,
        "frame_index must be a non-negative integer.",
    )
    _fail_if(
        not np.isfinite(timestamp_s) or timestamp_s < 0,
        "timestamp_s must be finite and non-negative.",
    )
    _fail_if(
        np.isfinite(inference_latency_ms) and inference_latency_ms < 0,
        "Inference latency cannot be negative.",
    )

    if detection_status != "detected":
        _fail_if(
            landmarks_2d is not None or landmarks_3d is not None,
            "For 'missing' or 'failed' detections, "
            "pass landmarks_2d and landmarks_3d as None.",
        )
        _fail_if(
            confidence is not None,
            "For 'missing' or 'failed' detections, confidence must be None.",
        )

    coords_2d = _normalize_landmarks(landmarks_2d, 2, "landmarks_2d")
    coords_3d = _normalize_landmarks(landmarks_3d, 3, "landmarks_3d")
    joint_confidence = _normalize_confidence(confidence)

    return [
        {
            "clip_id": clip_id,
            "frame_index": int(frame_index),
            "timestamp_s": float(timestamp_s),
            "hand": hand,
            "joint_name": joint_name,
            "x_2d": float(coords_2d[i, 0]),
            "y_2d": float(coords_2d[i, 1]),
            "x_3d": float(coords_3d[i, 0]),
            "y_3d": float(coords_3d[i, 1]),
            "z_3d": float(coords_3d[i, 2]),
            "confidence": float(joint_confidence[i]),
            "detection_status": detection_status,
            "inference_latency_ms": float(inference_latency_ms),
        }
        for i, joint_name in enumerate(JOINT_NAMES)
    ]


def build_prediction_dataframe(records: list[dict]) -> pd.DataFrame:
    """Convert records into the canonical, validated DataFrame."""
    if not records:
        return empty_predictions()

    df = pd.DataFrame(records)

    missing_columns = set(PREDICTION_COLUMNS) - set(df.columns)
    _fail_if(
        missing_columns,
        f"Missing prediction columns: {sorted(missing_columns)}",
    )

    df = df[PREDICTION_COLUMNS].copy()
    df["clip_id"] = df["clip_id"].astype("string")
    df["frame_index"] = pd.to_numeric(
        df["frame_index"], errors="raise"
    ).astype("int64")

    for column in ["timestamp_s", *NUMERIC_COLUMNS]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    validate_predictions(df)
    return df


def validate_predictions(
    df: pd.DataFrame,
    require_complete_hands: bool = True,
) -> bool:
    """Validate schema, values, duplicates and (optionally) 21 joints per hand."""
    missing_columns = set(PREDICTION_COLUMNS) - set(df.columns)
    _fail_if(missing_columns, f"Missing columns: {sorted(missing_columns)}")

    if df.empty:
        return True

    _fail_if(
        df[PREDICTION_COLUMNS].isnull().all(axis=1).any(),
        "Completely empty prediction records found.",
    )
    _fail_if(df["clip_id"].isna().any(), "Missing clip IDs found.")
    _fail_if(df["hand"].isna().any(), "Missing hand labels found.")
    _fail_if(not df["hand"].isin(VALID_HANDS).all(), "Invalid hand labels found.")

    unknown = df.loc[~df["joint_name"].isin(JOINT_NAMES), "joint_name"].unique()
    _fail_if(
        len(unknown),
        f"Unknown canonical joint names: {unknown.tolist()}",
    )

    _fail_if(
        not df["detection_status"].isin(VALID_DETECTION_STATUSES).all(),
        "Invalid detection statuses found.",
    )
    _fail_if((df["frame_index"] < 0).any(), "Negative frame indices found.")
    _fail_if(
        (df["timestamp_s"].notna() & (df["timestamp_s"] < 0)).any(),
        "Negative timestamps found.",
    )
    _fail_if(
        (df["inference_latency_ms"].notna() & (df["inference_latency_ms"] < 0)).any(),
        "Negative inference latency found.",
    )
    _fail_if(
        (
            df["confidence"].notna()
            & ((df["confidence"] < 0) | (df["confidence"] > 1))
        ).any(),
        "Confidence must be between 0 and 1.",
    )
    _fail_if(
        df.duplicated(["clip_id", "frame_index", "hand", "joint_name"]).any(),
        "Duplicate clip-frame-hand-joint records found.",
    )

    unavailable = df["detection_status"].isin({"missing", "failed"})
    _fail_if(
        df.loc[unavailable, COORDINATE_COLUMNS].notna().any().any(),
        "Missing/failed detections must have NaN coordinates.",
    )

    if require_complete_hands:
        counts = df.groupby(
            ["clip_id", "frame_index", "hand"], dropna=False
        )["joint_name"].nunique()
        invalid_groups = counts[counts != NUM_JOINTS]

        _fail_if(
            not invalid_groups.empty,
            "Each clip-frame-hand combination must contain "
            f"{NUM_JOINTS} unique joints. Invalid groups:\n"
            f"{invalid_groups.head(10)}",
        )

    return True


def save_predictions(df: pd.DataFrame, output_path: Path) -> Path:
    """Validate and save predictions as Parquet."""
    output_path = Path(output_path)

    _fail_if(
        output_path.suffix.lower() != ".parquet",
        "Prediction output must use .parquet extension.",
    )
    validate_predictions(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df[PREDICTION_COLUMNS].to_parquet(output_path, index=False)

    return output_path


def load_predictions(input_path: Path) -> pd.DataFrame:
    """Load and validate a prediction Parquet file."""
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    df = pd.read_parquet(input_path)
    validate_predictions(df)

    return df


def save_run_metadata(metadata: dict, output_path: Path) -> Path:
    """Save model/run information (model, checkpoint, device, bbox source, ...) as JSON."""
    if not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary.")

    output_path = Path(output_path)

    _fail_if(
        output_path.suffix.lower() != ".json",
        "Run metadata must use .json extension.",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, allow_nan=False)

    return output_path
