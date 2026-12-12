
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import hamer

from hamer.configs import CACHE_DIR_HAMER
from hamer.models import (
    DEFAULT_CHECKPOINT,
    download_models,
    load_hamer,
)
from hamer.utils import recursive_to
from hamer.utils.geometry import perspective_projection
from hamer.utils.renderer import cam_crop_to_full
from hamer.datasets.vitdet_dataset import ViTDetDataset
from hamer.utils.utils_detectron2 import DefaultPredictor_Lazy

from detectron2.config import LazyConfig

from vitpose_model import ViTPoseModel

from benchmark.mapping.joint_mapping import JOINT_NAMES

from benchmark.inference.prediction_schema import (
    build_prediction_dataframe,
    validate_predictions,
    save_predictions,
    save_run_metadata,
)


# ------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------

NUM_JOINTS = 21

PERSON_CONFIDENCE_THRESHOLD = 0.5
HAND_KEYPOINT_CONFIDENCE_THRESHOLD = 0.5

VITDET_CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/detectron2/ViTDet/"
    "COCO/cascade_mask_rcnn_vitdet_h/"
    "f328730692/model_final_f05665.pkl"
)


# ------------------------------------------------------------
# 1. LOAD FRAME MANIFEST
# ------------------------------------------------------------

def load_manifest(path):
    """
    Load the shared JPEG frame manifest.

    Required columns:
        clip_id
        frame_index
        timestamp_s
        image_path
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)

    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)

    else:
        raise ValueError(
            "Manifest must be CSV or Parquet."
        )

    required = {
        "clip_id",
        "frame_index",
        "timestamp_s",
        "image_path",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Manifest is missing columns: {missing}"
        )

    if df.empty:
        raise ValueError("Frame manifest is empty.")

    if df.duplicated(
        ["clip_id", "frame_index"]
    ).any():
        raise ValueError(
            "Duplicate clip_id/frame_index entries found."
        )

    df = df.sort_values(
        ["clip_id", "frame_index"]
    ).reset_index(drop=True)

    return df


# ------------------------------------------------------------
# 2. INITIALIZE HAMER
# ------------------------------------------------------------

def initialize_hamer(checkpoint):
    """
    Download and initialize the official HaMeR model.
    """
    download_models(CACHE_DIR_HAMER)

    checkpoint = checkpoint or DEFAULT_CHECKPOINT

    model, model_cfg = load_hamer(checkpoint)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)
    model.eval()

    return model, model_cfg, device


# ------------------------------------------------------------
# 3. INITIALIZE VITDET PERSON DETECTOR
# ------------------------------------------------------------

def initialize_detector():
    """
    Initialize the official HaMeR ViTDet person detector.
    """
    cfg_path = (
        Path(hamer.__file__).parent
        / "configs"
        / "cascade_mask_rcnn_vitdet_h_75ep.py"
    )

    cfg = LazyConfig.load(str(cfg_path))

    cfg.train.init_checkpoint = VITDET_CHECKPOINT_URL

    for i in range(3):
        cfg.model.roi_heads.box_predictors[
            i
        ].test_score_thresh = 0.25

    detector = DefaultPredictor_Lazy(cfg)

    return detector


# ------------------------------------------------------------
# 4. DETECT HAND BOUNDING BOXES USING VITPOSE
# ------------------------------------------------------------

def detect_hand_boxes(image_bgr, detector, vitpose):
    """
    Follow the hand detection procedure used in official HaMeR demo.

    Pipeline:
        Image
          -> ViTDet person detection
          -> ViTPose keypoints
          -> Left/right hand keypoints
          -> Hand bounding boxes

    Returns:
        boxes:
            (N, 4) hand boxes in original image coordinates.

        right_flags:
            (N,) 1 = right hand, 0 = left hand.

        box_scores:
            (N,) mean confidence of visible hand keypoints.
    """

    detector_output = detector(image_bgr)

    instances = detector_output["instances"]

    valid_people = (
        (instances.pred_classes == 0)
        & (
            instances.scores
            > PERSON_CONFIDENCE_THRESHOLD
        )
    )

    person_boxes = (
        instances.pred_boxes.tensor[valid_people]
        .detach()
        .cpu()
        .numpy()
    )

    person_scores = (
        instances.scores[valid_people]
        .detach()
        .cpu()
        .numpy()
    )

    if len(person_boxes) == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
        )

    image_rgb = image_bgr[:, :, ::-1].copy()

    pose_results = vitpose.predict_pose(
        image_rgb,
        [
            np.concatenate(
                [
                    person_boxes,
                    person_scores[:, None],
                ],
                axis=1,
            )
        ],
    )

    boxes = []
    right_flags = []
    box_scores = []

    for pose in pose_results:

        keypoints = pose["keypoints"]

        # Official ViTPose hand-keypoint indexing.
        left_hand_keypoints = keypoints[-42:-21]
        right_hand_keypoints = keypoints[-21:]

        for hand_keypoints, is_right in [
            (left_hand_keypoints, 0),
            (right_hand_keypoints, 1),
        ]:

            valid = (
                hand_keypoints[:, 2]
                > HAND_KEYPOINT_CONFIDENCE_THRESHOLD
            )

            # Require at least four visible keypoints.
            if valid.sum() < 4:
                continue

            visible = hand_keypoints[valid]

            box = np.array(
                [
                    visible[:, 0].min(),
                    visible[:, 1].min(),
                    visible[:, 0].max(),
                    visible[:, 1].max(),
                ],
                dtype=np.float32,
            )

            if (
                box[2] <= box[0]
                or box[3] <= box[1]
            ):
                continue

            boxes.append(box)

            right_flags.append(is_right)

            box_scores.append(
                float(visible[:, 2].mean())
            )

    if not boxes:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
        )

    return (
        np.asarray(boxes, dtype=np.float32),
        np.asarray(right_flags, dtype=np.int32),
        np.asarray(box_scores, dtype=np.float32),
    )


# ------------------------------------------------------------
# 5. SELECT BEST DETECTION PER HAND SIDE
# ------------------------------------------------------------

def select_best_hand_per_side(
    boxes,
    right_flags,
    box_scores,
):
    """
    Retain at most one detection per hand side.

    If multiple left or right hands are detected,
    retain the detection with the highest ViTPose score.

    Returns:
        selected_boxes
        selected_right_flags
        selected_scores
    """

    selected = {}

    for i, is_right in enumerate(right_flags):

        side = "right" if is_right else "left"

        if (
            side not in selected
            or box_scores[i] > box_scores[selected[side]]
        ):
            selected[side] = i

    selected_indices = sorted(
        selected.values()
    )

    return (
        boxes[selected_indices],
        right_flags[selected_indices],
        box_scores[selected_indices],
    )


# ------------------------------------------------------------
# 6. GPU SYNCHRONIZATION
# ------------------------------------------------------------

def synchronize(device):
    """
    Ensure GPU operations have completed before timing ends.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ------------------------------------------------------------
# 7. PROJECT HAMER 3D JOINTS INTO ORIGINAL IMAGE
# ------------------------------------------------------------

def project_joints_to_original_image(
    output,
    batch,
    model_cfg,
    image_width,
    image_height,
):
    """
    Convert HaMeR's 3D joint predictions into original-image
    pixel coordinates using the official full-frame camera
    transformation.

    Returns:
        landmarks_2d: (21, 2), original-image pixels.
        landmarks_3d: (21, 3), HaMeR/MANO model coordinates.

    IMPORTANT:
        landmarks_3d are NOT EgoDex camera-space coordinates.
    """

    device = output["pred_keypoints_3d"].device

    # HaMeR predicts joints in its MANO model coordinate frame.
    joints_3d = output["pred_keypoints_3d"].clone()

    if joints_3d.shape[1] != NUM_JOINTS:
        raise ValueError(
            f"Expected {NUM_JOINTS} HaMeR joints, "
            f"got {joints_3d.shape[1]}"
        )

    # HaMeR uses a right-hand model.
    # Mirror the X coordinate for left-hand predictions,
    # following the official demo's left-hand convention.
    is_right = batch["right"].float()

    multiplier = 2.0 * is_right - 1.0

    joints_3d[:, :, 0] *= multiplier[:, None]

    # --------------------------------------------------------
    # Convert crop camera prediction to full-image camera
    # --------------------------------------------------------

    pred_cam = output["pred_cam"].clone()

    # This is the left/right camera correction used in
    # the official HaMeR demo.
    pred_cam[:, 1] *= multiplier

    box_center = batch["box_center"].float()

    box_size = batch["box_size"].float()

    img_size = batch["img_size"].float()

    scaled_focal_length = (
        model_cfg.EXTRA.FOCAL_LENGTH
        / model_cfg.MODEL.IMAGE_SIZE
        * img_size.max()
    )

    pred_cam_t_full = cam_crop_to_full(
        pred_cam,
        box_center,
        box_size,
        img_size,
        scaled_focal_length,
    )

    # --------------------------------------------------------
    # Project 3D joints into the original image
    # --------------------------------------------------------

    focal_length = torch.ones(
        (joints_3d.shape[0], 2),
        device=device,
        dtype=joints_3d.dtype,
    ) * scaled_focal_length

    camera_center = torch.tensor(
        [
            image_width / 2.0,
            image_height / 2.0,
        ],
        device=device,
        dtype=joints_3d.dtype,
    ).unsqueeze(0).expand(
        joints_3d.shape[0],
        -1,
    )

    projected_2d = perspective_projection(
        joints_3d,
        translation=pred_cam_t_full,
        focal_length=focal_length,
        camera_center=camera_center,
    )

    landmarks_2d = (
        projected_2d[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    landmarks_3d = (
        joints_3d[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if landmarks_2d.shape != (NUM_JOINTS, 2):
        raise ValueError(
            f"Invalid 2D landmark shape: {landmarks_2d.shape}"
        )

    if landmarks_3d.shape != (NUM_JOINTS, 3):
        raise ValueError(
            f"Invalid 3D landmark shape: {landmarks_3d.shape}"
        )

    return landmarks_2d, landmarks_3d


# ------------------------------------------------------------
# 8. CREATE PREDICTION RECORDS
# ------------------------------------------------------------

def make_records(
    frame,
    hand,
    status,
    latency_ms,
    landmarks_2d=None,
    landmarks_3d=None,
):
    """
    Create exactly 21 records for one hand in one frame.
    """

    if len(JOINT_NAMES) != NUM_JOINTS:
        raise ValueError(
            f"Expected {NUM_JOINTS} canonical joints, "
            f"found {len(JOINT_NAMES)}"
        )

    if status == "detected":

        if landmarks_2d is None or landmarks_3d is None:
            raise ValueError(
                "Detected hand must have 2D and 3D landmarks."
            )

        landmarks_2d = np.asarray(
            landmarks_2d,
            dtype=np.float32,
        )

        landmarks_3d = np.asarray(
            landmarks_3d,
            dtype=np.float32,
        )

        if landmarks_2d.shape != (NUM_JOINTS, 2):
            raise ValueError(
                f"Invalid 2D shape: {landmarks_2d.shape}"
            )

        if landmarks_3d.shape != (NUM_JOINTS, 3):
            raise ValueError(
                f"Invalid 3D shape: {landmarks_3d.shape}"
            )

    else:

        landmarks_2d = np.full(
            (NUM_JOINTS, 2),
            np.nan,
            dtype=np.float32,
        )

        landmarks_3d = np.full(
            (NUM_JOINTS, 3),
            np.nan,
            dtype=np.float32,
        )

    records = []

    for index, joint_name in enumerate(JOINT_NAMES):

        records.append({

            "clip_id": str(frame["clip_id"]),

            "frame_index": int(frame["frame_index"]),

            "timestamp_s": float(frame["timestamp_s"]),

            "hand": hand,

            "joint_name": joint_name,

            "x_2d": float(landmarks_2d[index, 0]),

            "y_2d": float(landmarks_2d[index, 1]),

            "x_3d": float(landmarks_3d[index, 0]),

            "y_3d": float(landmarks_3d[index, 1]),

            "z_3d": float(landmarks_3d[index, 2]),

            # HaMeR does not provide calibrated per-joint
            # confidence in this pipeline.
            "confidence": np.nan,

            "detection_status": status,

            # Per-hand HaMeR forward-pass latency.
            # Repeated across all 21 joints.
            "inference_latency_ms": float(latency_ms),

        })

    return records


# ------------------------------------------------------------
# 9. RUN INFERENCE
# ------------------------------------------------------------

def run(args):

    manifest = load_manifest(args.manifest)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Initializing HaMeR...")

    model, model_cfg, device = initialize_hamer(
        args.checkpoint
    )

    print("Initializing ViTDet...")

    detector = initialize_detector()

    print("Initializing ViTPose...")

    vitpose = ViTPoseModel(device)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    records = []

    detector_latencies = []

    hamer_latencies = []

    total_frames = len(manifest)

    failed_frames = 0

    # --------------------------------------------------------
    # Process every shared JPEG
    # --------------------------------------------------------

    for row_index, frame in manifest.iterrows():

        image_path = Path(frame["image_path"])

        image_bgr = cv2.imread(str(image_path))

        # ----------------------------------------------------
        # Handle unreadable image
        # ----------------------------------------------------

        if image_bgr is None:

            failed_frames += 1

            print(
                f"[FAILED] Could not read {image_path}"
            )

            for hand in ("left", "right"):

                records.extend(
                    make_records(
                        frame,
                        hand,
                        "failed",
                        np.nan,
                    )
                )

            continue

        image_height, image_width = image_bgr.shape[:2]

        # Temporary frame records.
        # They are committed only after the entire frame succeeds.
        frame_records = []

        try:

            # ------------------------------------------------
            # STEP 1: PERSON + HAND DETECTION
            # ------------------------------------------------

            detection_start = time.perf_counter()

            boxes, right_flags, box_scores = detect_hand_boxes(
                image_bgr,
                detector,
                vitpose,
            )

            detection_latency_ms = (
                time.perf_counter() - detection_start
            ) * 1000.0

            detector_latencies.append(
                detection_latency_ms
            )

            # ------------------------------------------------
            # STEP 2: SELECT BEST DETECTION PER SIDE
            # ------------------------------------------------

            boxes, right_flags, box_scores = (
                select_best_hand_per_side(
                    boxes,
                    right_flags,
                    box_scores,
                )
            )

            # ------------------------------------------------
            # STEP 3: NO HAND DETECTED
            # ------------------------------------------------

            if len(boxes) == 0:

                for hand in ("left", "right"):

                    frame_records.extend(
                        make_records(
                            frame,
                            hand,
                            "missing",
                            np.nan,
                        )
                    )

                records.extend(frame_records)

                continue

            # ------------------------------------------------
            # STEP 4: CREATE OFFICIAL HAMER CROPS
            # ------------------------------------------------

            dataset = ViTDetDataset(
                model_cfg,
                image_bgr,
                boxes,
                right_flags,
                rescale_factor=args.rescale_factor,
            )

            detected_sides = set()

            # ------------------------------------------------
            # STEP 5: RUN HAMER ON EACH SELECTED HAND
            # ------------------------------------------------

            for index in range(len(dataset)):

                batch_item = dataset[index]

                # Add batch dimension to each item.
                batch = {
                    key: torch.as_tensor(value).unsqueeze(0)
                    for key, value in batch_item.items()
                }

                batch = recursive_to(
                    batch,
                    device,
                )

                # Synchronize GPU before timing.
                synchronize(device)

                inference_start = time.perf_counter()

                with torch.inference_mode():

                    output = model(batch)

                # Synchronize GPU after inference.
                synchronize(device)

                hamer_latency_ms = (
                    time.perf_counter() - inference_start
                ) * 1000.0

                hamer_latencies.append(
                    hamer_latency_ms
                )

                # ------------------------------------------------
                # STEP 6: GET 2D AND 3D LANDMARKS
                # ------------------------------------------------

                landmarks_2d, landmarks_3d = (
                    project_joints_to_original_image(
                        output=output,
                        batch=batch,
                        model_cfg=model_cfg,
                        image_width=image_width,
                        image_height=image_height,
                    )
                )

                # ------------------------------------------------
                # STEP 7: DETERMINE HAND SIDE
                # ------------------------------------------------

                is_right = bool(
                    batch["right"][0].item()
                )

                hand = (
                    "right" if is_right else "left"
                )

                detected_sides.add(hand)

                # ------------------------------------------------
                # STEP 8: CREATE 21 JOINT RECORDS
                # ------------------------------------------------

                frame_records.extend(
                    make_records(
                        frame=frame,
                        hand=hand,
                        status="detected",
                        latency_ms=hamer_latency_ms,
                        landmarks_2d=landmarks_2d,
                        landmarks_3d=landmarks_3d,
                    )
                )

            # ------------------------------------------------
            # STEP 9: REPRESENT MISSING HANDS
            # ------------------------------------------------

            for hand in ("left", "right"):

                if hand not in detected_sides:

                    frame_records.extend(
                        make_records(
                            frame=frame,
                            hand=hand,
                            status="missing",
                            latency_ms=np.nan,
                        )
                    )

            # ------------------------------------------------
            # STEP 10: COMMIT FRAME RECORDS
            # ------------------------------------------------

            records.extend(frame_records)

        except Exception as exc:

            failed_frames += 1

            print(
                f"[FAILED] {frame['clip_id']} "
                f"frame {frame['frame_index']}: {exc}"
            )

            # Discard any partially generated records.
            frame_records = []

            # Mark both hands as failed for this frame.
            for hand in ("left", "right"):

                records.extend(
                    make_records(
                        frame=frame,
                        hand=hand,
                        status="failed",
                        latency_ms=np.nan,
                    )
                )

        if (row_index + 1) % 25 == 0:

            print(
                f"Processed {row_index + 1}/{total_frames} "
                f"frames | Rows: {len(records)}"
            )

    # --------------------------------------------------------
    # 11. BUILD PREDICTION DATAFRAME
    # --------------------------------------------------------

    print("\nBuilding prediction DataFrame...")

    df = build_prediction_dataframe(records)

    # --------------------------------------------------------
    # 12. VALIDATE PREDICTIONS
    # --------------------------------------------------------

    print("Validating predictions...")

    validate_predictions(df)

    # --------------------------------------------------------
    # 13. SAVE PARQUET
    # --------------------------------------------------------

    prediction_path = (
        output_dir / "hamer_predictions.parquet"
    )

    save_predictions(
        df,
        prediction_path,
    )

    # --------------------------------------------------------
    # 14. RUN METADATA
    # --------------------------------------------------------

    metadata = {

        "model": "HaMeR",

        "checkpoint": str(
            args.checkpoint or DEFAULT_CHECKPOINT
        ),

        "device": str(device),

        "gpu_name": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        ),

        "person_detector": "ViTDet",

        "hand_keypoint_detector": "ViTPose",

        "box_source": "ViTPose hand keypoints",

        "person_confidence_threshold": (
            PERSON_CONFIDENCE_THRESHOLD
        ),

        "hand_keypoint_confidence_threshold": (
            HAND_KEYPOINT_CONFIDENCE_THRESHOLD
        ),

        "hand_selection_policy": (
            "Highest mean visible ViTPose keypoint confidence "
            "per hand side; maximum one left and one right hand "
            "per frame"
        ),

        "rescale_factor": args.rescale_factor,

        "coordinate_convention_2d": (
            "HaMeR predicted 3D joints projected into original "
            "image pixels using cam_crop_to_full and "
            "perspective_projection"
        ),

        "coordinate_convention_3d": (
            "HaMeR/MANO model coordinates, with left-hand "
            "X reflection; not EgoDex camera-space coordinates"
        ),

        "joint_order": list(JOINT_NAMES),

        "confidence_semantics": (
            "No calibrated per-joint confidence available; NaN"
        ),

        "latency_definition": (
            "Per-hand HaMeR forward-pass wall-clock latency in ms; "
            "CUDA synchronized; excludes ViTDet and ViTPose"
        ),

        "detector_latency_definition": (
            "Combined ViTDet and ViTPose wall-clock latency per frame"
        ),

        "mean_detector_latency_ms": (
            float(np.mean(detector_latencies))
            if detector_latencies
            else None
        ),

        "mean_hamer_latency_ms": (
            float(np.mean(hamer_latencies))
            if hamer_latencies
            else None
        ),

        "total_frames": int(total_frames),

        "failed_frames": int(failed_frames),

        "prediction_rows": int(len(df)),

    }

    save_run_metadata(
        metadata,
        output_dir / "hamer_run_metadata.json",
    )

    # --------------------------------------------------------
    # 15. FINAL SUMMARY
    # --------------------------------------------------------

    print("\n========== HAMER COMPLETE ==========")

    print(f"Total frames: {total_frames}")

    print(f"Failed frames: {failed_frames}")

    print(f"Prediction rows: {len(df)}")

    print(
        f"Detected hand records: "
        f"{(df['detection_status'] == 'detected').sum()}"
    )

    print(
        f"Missing hand records: "
        f"{(df['detection_status'] == 'missing').sum()}"
    )

    print(
        f"Failed hand records: "
        f"{(df['detection_status'] == 'failed').sum()}"
    )

    print(
        f"Mean HaMeR latency: "
        f"{metadata['mean_hamer_latency_ms']} ms"
    )

    print(f"Saved predictions: {prediction_path}")

    print("====================================")


# ------------------------------------------------------------
# 16. CLI
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="HaMeR inference on shared EgoDex JPEG frames"
    )

    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to shared frame manifest (CSV or Parquet)",
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional HaMeR checkpoint path",
    )

    parser.add_argument(
        "--output-dir",
        default="benchmark/output/predictions",
    )

    parser.add_argument(
        "--rescale-factor",
        type=float,
        default=2.0,
    )

    args = parser.parse_args()

    run(args)


if __name__ == "__main__":
    main()

