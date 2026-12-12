
import argparse
import json
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from benchmark.mapping.joint_mapping import JOINT_NAMES
from benchmark.inference.mediapipe_adapter import adapt_mediapipe_hand
from benchmark.inference.prediction_schema import (
    build_prediction_dataframe,
    validate_predictions,
    save_predictions,
    save_run_metadata,
)


def load_frame_manifest(path):
    path = Path(path)

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("Manifest must be CSV or Parquet")

    required = {
        "clip_id",
        "frame_index",
        "timestamp_s",
        "image_path",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Manifest missing columns: {missing}")

    df = df.sort_values(
        ["clip_id", "frame_index"]
    ).reset_index(drop=True)

    for image_path in df["image_path"]:
        if not Path(image_path).is_file():
            raise FileNotFoundError(image_path)

    return df


def make_hand_records(
    frame,
    hand,
    detection_status,
    latency_ms,
    detection=None,
):
    """
    Generate exactly 21 records for one hand in one frame.
    """
    if detection_status == "detected":
        landmarks_2d = detection["landmarks_2d"]
        landmarks_3d = detection["landmarks_3d"]

        # This is the handedness classification score, not a
        # per-joint localization confidence.
        confidence = detection["handedness_score"]

    else:
        landmarks_2d = np.full((21, 2), np.nan)
        landmarks_3d = np.full((21, 3), np.nan)
        confidence = np.nan

    records = []

    for joint_index, joint_name in enumerate(JOINT_NAMES):
        records.append({
            "clip_id": str(frame["clip_id"]),
            "frame_index": int(frame["frame_index"]),
            "timestamp_s": float(frame["timestamp_s"]),
            "hand": hand,
            "joint_name": joint_name,

            "x_2d": float(landmarks_2d[joint_index, 0]),
            "y_2d": float(landmarks_2d[joint_index, 1]),

            "x_3d": float(landmarks_3d[joint_index, 0]),
            "y_3d": float(landmarks_3d[joint_index, 1]),
            "z_3d": float(landmarks_3d[joint_index, 2]),

            "confidence": confidence,
            "detection_status": detection_status,

            # One frame-level inference latency repeated across
            # all 21 rows for this hand.
            "inference_latency_ms": float(latency_ms),
        })

    return records


def initialize_landmarker(model_path, confidence):
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence,
        min_tracking_confidence=confidence,
    )

    return HandLandmarker.create_from_options(options)


def run_inference(args):
    manifest = load_frame_manifest(args.manifest)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = []

    total_frames = len(manifest)
    failed_frames = 0

    with initialize_landmarker(
        args.model,
        args.confidence,
    ) as landmarker:

        for row_index, frame in manifest.iterrows():
            image_path = Path(frame["image_path"])

            image_bgr = cv2.imread(str(image_path))

            if image_bgr is None:
                raise RuntimeError(f"Could not read image: {image_path}")

            image_height, image_width = image_bgr.shape[:2]

            image_rgb = cv2.cvtColor(
                image_bgr,
                cv2.COLOR_BGR2RGB,
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=image_rgb,
            )

            try:
                start = time.perf_counter()

                result = landmarker.detect(mp_image)

                latency_ms = (
                    time.perf_counter() - start
                ) * 1000.0

                # Keep only the highest handedness-score detection
                # for each side to avoid duplicate schema rows.
                detections = {}

                for i, image_landmarks in enumerate(
                    result.hand_landmarks
                ):
                    adapted = adapt_mediapipe_hand(
                        image_landmarks=image_landmarks,
                        world_landmarks=result.hand_world_landmarks[i],
                        handedness_classifications=result.handedness[i],
                        image_width=image_width,
                        image_height=image_height,
                    )

                    hand = adapted["hand"]

                    if (
                        hand not in detections
                        or adapted["handedness_score"]
                        > detections[hand]["handedness_score"]
                    ):
                        detections[hand] = adapted

                for hand in ("left", "right"):
                    if hand in detections:
                        records.extend(
                            make_hand_records(
                                frame,
                                hand,
                                "detected",
                                latency_ms,
                                detections[hand],
                            )
                        )
                    else:
                        records.extend(
                            make_hand_records(
                                frame,
                                hand,
                                "missing",
                                latency_ms,
                            )
                        )

            except Exception as exc:
                failed_frames += 1
                print(
                    f"[FAILED] {frame['clip_id']} "
                    f"frame {frame['frame_index']}: {exc}"
                )

                for hand in ("left", "right"):
                    records.extend(
                        make_hand_records(
                            frame,
                            hand,
                            "failed",
                            np.nan,
                        )
                    )

            if (row_index + 1) % 50 == 0:
                print(
                    f"Processed {row_index + 1}/{total_frames} frames"
                )

    df = build_prediction_dataframe(records)

    validate_predictions(df)

    prediction_path = (
        output_dir / "mediapipe_predictions.parquet"
    )

    save_predictions(df, prediction_path)

    metadata = {
        "model": "MediaPipe Hand Landmarker",
        "mediapipe_version": mp.__version__,
        "model_asset": str(args.model),
        "running_mode": "IMAGE",
        "num_hands": 2,
        "confidence_threshold": args.confidence,
        "device": "CPU",
        "handedness_convention": (
            "MediaPipe Tasks subject-left/subject-right labels; "
            "verify against EgoDex reference before final evaluation"
        ),
        "coordinate_convention_2d": (
            "Original JPEG pixel coordinates"
        ),
        "coordinate_convention_3d": (
            "MediaPipe hand-centred world coordinates in meters; "
            "not EgoDex camera coordinates"
        ),
        "confidence_semantics": (
            "Handedness classification score, not per-joint confidence"
        ),
        "latency_definition": (
            "Frame-level landmarker.detect() wall-clock latency in ms; "
            "repeated for each joint row"
        ),
        "total_frames": total_frames,
        "failed_frames": failed_frames,
    }

    save_run_metadata(
        metadata,
        output_dir / "mediapipe_run_metadata.json",
    )

    print("\n=== MEDIAPIPE COMPLETE ===")
    print(f"Frames: {total_frames}")
    print(f"Failed frames: {failed_frames}")
    print(f"Rows: {len(df)}")
    print(f"Saved: {prediction_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manifest",
        required=True,
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Path to hand_landmarker.task",
    )

    parser.add_argument(
        "--output-dir",
        default="benchmark/output/predictions",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()

    run_inference(args)


if __name__ == "__main__":
    main()

