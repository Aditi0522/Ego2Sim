from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .sampling import sample_reference
from .validity import build_validity_manifest
from .blur import get_hand_bbox, calculate_blur_score, classify_blur
from .distance import build_distance_features
from .occlusion import build_occlusion_features
from .grasp import build_grasp_features, classify_grasp
from .overlap import build_overlap_features


REFERENCE_FILE = Path(
    "/home/new/projects/ego2sim/harvest/output/reference/arkit_reference.parquet"
)

ACTIVE_HAND_FILE = Path(
    "/home/new/projects/ego2sim/harvest/output/reference/active_hand_classification.parquet"
)

DATA = Path(
    "/home/new/projects/ego2sim/data_audit/egodex/dataset/test"
)

OUTPUT = Path(
    "/home/new/projects/ego2sim/harvest/output/evaluation"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


# These are provisional thresholds.
# Calibrate them using your dataset before finalizing the manifest.

GRASP_DISTANCE_THRESHOLD = 0.10
GRASP_SPEED_THRESHOLD = 0.10

OVERLAP_THRESHOLD = 0.10


def build_blur_manifest(sampled):

    records = []

    for (clip_id, frame_idx), group in sampled.groupby(
        ["clip_id", "frame_idx"]
    ):

        video_path = DATA / f"{clip_id}.mp4"

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))

        ok, frame = cap.read()

        if not ok:
            cap.release()
            continue

        height, width = frame.shape[:2]

        for hand in ["left", "right"]:

            hand_group = group[group["hand"] == hand]

            bbox = get_hand_bbox(
                hand_group,
                width,
                height
            )

            score = calculate_blur_score(frame, bbox)

            records.append({
                "clip_id": clip_id,
                "frame_idx": frame_idx,
                "hand": hand,
                "blur_score": score
            })

        cap.release()

    result = pd.DataFrame(records)

    if len(result):
        categories, cutoff = classify_blur(
            result["blur_score"].to_numpy()
        )

        result["blur_category"] = categories
        result["blur_cutoff"] = cutoff

    return result


def main():

    print("Loading reference dataset...")

    reference = pd.read_parquet(REFERENCE_FILE)

    print("Sampling frames...")

    sampled = sample_reference(reference)

    print("Building validity masks...")

    validity = build_validity_manifest(sampled)

    print("Calculating blur features...")

    blur = build_blur_manifest(sampled)

    print("Calculating wrist depth...")

    distance = build_distance_features(sampled)

    print("Calculating occlusion proxies...")

    occlusion = build_occlusion_features(sampled)

    print("Calculating grasp features...")

    grasp = build_grasp_features(sampled)

    grasp = classify_grasp(
        grasp,
        GRASP_DISTANCE_THRESHOLD,
        GRASP_SPEED_THRESHOLD
    )

    print("Calculating two-hand overlap...")

    overlap_records = []

    for clip_id, group in sampled.groupby("clip_id"):

        video_path = DATA / f"{clip_id}.mp4"

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            cap.release()
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        cap.release()

        overlap_records.append(
            build_overlap_features(
                group,
                width,
                height,
                OVERLAP_THRESHOLD
            )
        )

    overlap = (
        pd.concat(overlap_records, ignore_index=True)
        if overlap_records
        else pd.DataFrame()
    )

    print("Combining features...")

    manifest = (
        validity
        .merge(distance, on=["clip_id", "frame_idx", "hand"], how="left")
        .merge(blur, on=["clip_id", "frame_idx", "hand"], how="left")
        .merge(occlusion, on=["clip_id", "frame_idx", "hand"], how="left")
        .merge(grasp, on=["clip_id", "frame_idx", "hand"], how="left")
        .merge(overlap, on=["clip_id", "frame_idx"], how="left")
    )

    # Add task and timestamp metadata.
    frame_metadata = (
        sampled[
            ["clip_id", "task", "frame_idx", "timestamp_s"]
        ]
        .drop_duplicates(["clip_id", "frame_idx"])
    )

    manifest = manifest.merge(
        frame_metadata,
        on=["clip_id", "frame_idx"],
        how="left",
        validate="many_to_one"
    )

    # Add clip-level active-hand classification.
    if ACTIVE_HAND_FILE.exists():

        active_hands = pd.read_parquet(ACTIVE_HAND_FILE)

        manifest = manifest.merge(
            active_hands[
                ["clip_id", "hand", "active_hand", "hand_status"]
            ],
            on=["clip_id", "hand"],
            how="left",
            validate="many_to_one"
        )

    manifest = manifest.sort_values(
        ["clip_id", "frame_idx", "hand"]
    ).reset_index(drop=True)

    output_file = OUTPUT / "evaluation_frame_manifest.parquet"

    manifest.to_parquet(
        output_file,
        engine="pyarrow",
        index=False
    )

    print("\n=== EVALUATION MANIFEST ===")
    print(f"Rows: {len(manifest)}")
    print(f"Clips: {manifest['clip_id'].nunique()}")
    print(f"Frames: {manifest['frame_idx'].nunique()}")

    print("\n=== HAND DISTRIBUTION ===")
    print(manifest["hand"].value_counts())

    print("\n=== BLUR DISTRIBUTION ===")
    print(manifest["blur_category"].value_counts(dropna=False))

    print("\n=== OCCLUSION PROXY ===")
    print(manifest["occlusion_proxy"].value_counts(dropna=False))

    print("\n=== GRASP PROXY ===")
    print(manifest["grasp_proxy"].value_counts(dropna=False))

    assert not manifest.duplicated(
        ["clip_id", "frame_idx", "hand"]
    ).any()

    print(f"\nSaved: {output_file}")

    return manifest


if __name__ == "__main__":
    manifest = main()
