import re
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd


DATA = Path("/home/new/projects/ego2sim/data_audit/egodex/dataset/test")
OUTPUT_DIR = Path("/home/new/projects/ego2sim/harvest/output/reference")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_FILE = OUTPUT_DIR / "arkit_reference.parquet"
AUDIT_FILE = OUTPUT_DIR / "arkit_reference_audit.parquet"
ACTIVE_HAND_FILE = OUTPUT_DIR / "active_hand_classification.parquet"

hdf5_files = sorted(DATA.rglob("*.hdf5"))

HANDS = ["left", "right"]
CONFIDENCE_THRESHOLDS = [0.0, 0.3, 0.5, 0.7]
XYZ = ["x", "y", "z"]

JOINT_PARTS = ["IntermediateBase", "IntermediateTip", "Knuckle", "Metacarpal", "Tip"]
JOINT_INVENTORY = sorted(
    f"{hand}{name}"
    for hand in HANDS
    for name in (
        ["Hand"]
        + [
            f"{finger}Finger{part}"
            for finger in ["Index", "Little", "Middle", "Ring"]
            for part in JOINT_PARTS
        ]
        + [f"Thumb{part}" for part in JOINT_PARTS if part != "Metacarpal"]
    )
)


def get_video_metadata(video_path):
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Invalid FPS: {video_path}")
    if min(frames, width, height) <= 0:
        raise ValueError(f"Invalid video metadata: {video_path}")

    return fps, frames, width, height


def decode_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return " ".join(decode_text(v) for v in value.ravel())
    if isinstance(value, (str, np.str_)):
        return str(value)
    return ""


def get_text_labels(file):
    labels = {"description": "", "llm_description": ""}

    def inspect_attrs(obj):
        for key, value in obj.attrs.items():
            if key.lower() in labels:
                labels[key.lower()] = decode_text(value)

    def inspect_object(name, obj):
        key = name.split("/")[-1].lower()
        if key in labels and isinstance(obj, h5py.Dataset):
            labels[key] = decode_text(obj[()])
        inspect_attrs(obj)

    inspect_attrs(file)
    file.visititems(inspect_object)
    return labels


def extract_hand_label(text):
    sides = set(re.findall(r"\b(left|right)\b", text.lower()))
    return sides.pop() if len(sides) == 1 else None


def project_to_pixels(xyz, intrinsic, width, height):
    x, y, z = xyz.T
    depth = -z  # ARKit camera convention: camera looks along negative Z.

    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    valid = np.isfinite(xyz).all(axis=1) & (depth > 0)

    u = np.full(len(xyz), np.nan)
    v = np.full(len(xyz), np.nan)
    u[valid] = fx * x[valid] / depth[valid] + cx
    v[valid] = cy - fy * y[valid] / depth[valid]

    in_image = np.full(len(xyz), None, dtype=object)
    in_image[valid] = (
        (u[valid] >= 0) & (u[valid] < width)
        & (v[valid] >= 0) & (v[valid] < height)
    )

    return u, v, depth, in_image


def calculate_path_length(positions):
    valid = np.isfinite(positions).all(axis=1)
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    return float(steps[valid[:-1] & valid[1:]].sum())


def build_audit(df):
    audit_records = []

    for (clip_id, hand), group in df.groupby(["clip_id", "hand"]):
        available_conf = group.loc[
            group["confidence_state"] == "available", "confidence"
        ].dropna()

        confidence_stats = {
            f"confidence_{t:g}": (
                (available_conf > 0 if t == 0.0 else available_conf >= t).mean()
                if len(available_conf) else np.nan
            )
            for t in CONFIDENCE_THRESHOLDS
        }

        wrist = group[group["joint"] == f"{hand}Hand"].sort_values("frame_idx")
        wrist_positions = wrist[XYZ].to_numpy()
        wrist_valid = np.isfinite(wrist_positions).all(axis=1)

        valid_xyz = group[XYZ].to_numpy()
        valid_xyz = valid_xyz[np.isfinite(valid_xyz).all(axis=1)]
        depths = -valid_xyz[:, 2]
        depths = depths[depths > 0]

        in_image = group["in_image"].dropna()

        wrist_xyz = wrist.set_index("frame_idx")[XYZ]
        middle_xyz = (
            group[group["joint"] == f"{hand}MiddleFingerTip"]
            .set_index("frame_idx")[XYZ]
        )
        common = wrist_xyz.index.intersection(middle_xyz.index)
        distances = np.linalg.norm(
            wrist_xyz.loc[common].to_numpy(dtype=float)
            - middle_xyz.loc[common].to_numpy(dtype=float),
            axis=1,
        )
        distances = distances[np.isfinite(distances)]
        median_distance = float(np.median(distances)) if len(distances) else np.nan
        middle_tip_valid_fraction = (
            len(distances) / len(common) if len(common) else 0.0
        )

        if np.isnan(median_distance):
            units_check = "insufficient_data"
        elif 0.15 <= median_distance <= 0.20:
            units_check = "plausible_metres"
        else:
            units_check = "check_units_or_anatomy"

        audit_records.append({
            "clip_id": clip_id,
            "hand": hand,
            "confidence_coverage": len(available_conf) / len(group),
            "wrist_valid_fraction": wrist_valid.mean() if len(wrist) else 0.0,
            "wrist_path_length": calculate_path_length(wrist_positions),
            "mean_depth": float(depths.mean()) if len(depths) else np.nan,
            "in_image_fraction": (
                in_image.astype(bool).mean() if len(in_image) else np.nan
            ),
            "wrist_middle_tip_median_distance": median_distance,
            "wrist_middle_tip_valid_fraction": middle_tip_valid_fraction,
            "units_check": units_check,
            **confidence_stats,
        })

    return pd.DataFrame(audit_records)


def classify_active_hands(audit, labels):
    records = []

    for clip_id, group in audit.groupby("clip_id"):
        stats = {row["hand"]: row for _, row in group.iterrows()}

        scores = {}
        for hand in HANDS:
            row = stats[hand]
            confidence = row["confidence_0.3"]
            eligible = (
                row["wrist_valid_fraction"] >= 0.5
                and row["confidence_coverage"] >= 0.3
                and np.isfinite(confidence)
                and confidence >= 0.3
            )
            scores[hand] = row["wrist_path_length"] * confidence if eligible else np.nan

        active_hand = None
        left_score, right_score = scores["left"], scores["right"]

        if np.isfinite(left_score) and np.isfinite(right_score):
            high, low = max(left_score, right_score), min(left_score, right_score)
            if high > 0.01 and (low == 0 or high >= 1.25 * low):
                active_hand = "left" if left_score > right_score else "right"

        # Text labels are diagnostic only.
        clip_labels = labels.get(clip_id, {})
        description_hand = extract_hand_label(clip_labels.get("description", ""))
        llm_hand = extract_hand_label(clip_labels.get("llm_description", ""))

        for hand in HANDS:
            if not stats[hand]["wrist_valid_fraction"] > 0:
                status = "unavailable_reference"
            elif active_hand is None:
                status = "undetermined"
            elif hand == active_hand:
                status = "active_hand"
            else:
                status = "inactive_hand"

            records.append({
                "clip_id": clip_id,
                "hand": hand,
                "active_hand": active_hand,
                "hand_status": status,
                "wrist_movement_score": scores[hand],
                "description_label": description_hand,
                "llm_description_label": llm_hand,
                "description_agrees": (
                    description_hand == active_hand
                    if description_hand and active_hand else None
                ),
                "llm_description_agrees": (
                    llm_hand == active_hand
                    if llm_hand and active_hand else None
                ),
            })

    return pd.DataFrame(records)


def main():
    joint_frames = []
    clip_labels = {}

    for f in hdf5_files:
        fps, video_frames, width, height = get_video_metadata(f.with_suffix(".mp4"))

        relative_path = f.relative_to(DATA)
        task = relative_path.parent.name
        clip_id = relative_path.with_suffix("").as_posix()

        with h5py.File(f, "r") as file:
            T_camera = file["transforms/camera"][:]
            intrinsic = file["camera/intrinsic"][:]
            num_frames = len(T_camera)

            if video_frames != num_frames:
                raise ValueError(
                    f"Frame mismatch for {clip_id}: "
                    f"HDF5={num_frames}, video={video_frames}"
                )
            if intrinsic.shape != (3, 3):
                raise ValueError(f"Invalid camera intrinsics in {clip_id}")

            T_inv_camera = np.linalg.inv(T_camera)
            clip_labels[clip_id] = get_text_labels(file)
            frame_idx = np.arange(num_frames)

            for j in JOINT_INVENTORY:
                transform_path = f"transforms/{j}"

                if transform_path in file:
                    T_joint = file[transform_path][:]
                    if T_joint.shape != (num_frames, 4, 4):
                        raise ValueError(
                            f"Invalid transform shape for {j} in {clip_id}: "
                            f"{T_joint.shape}"
                        )
                    xyz = (T_inv_camera @ T_joint)[:, :3, 3]
                else:
                    xyz = np.full((num_frames, 3), np.nan)

                u, v, depth, in_image = project_to_pixels(
                    xyz, intrinsic, width, height
                )

                if transform_path not in file:
                    confidence = np.full(num_frames, np.nan)
                    confidence_state = np.full(
                        num_frames, "missing_joint", dtype=object
                    )
                elif f"confidences/{j}" in file:
                    values = file[f"confidences/{j}"][:].astype(float)
                    if values.ndim != 1 or len(values) != num_frames:
                        raise ValueError(f"Confidence shape mismatch: {clip_id}/{j}")

                    valid = np.isfinite(values) & (values >= 0) & (values <= 1)
                    confidence = np.where(valid, values, np.nan)
                    confidence_state = np.where(valid, "available", "invalid")
                else:
                    confidence = np.full(num_frames, np.nan)
                    confidence_state = np.full(
                        num_frames, "no_confidence", dtype=object
                    )

                joint_frames.append(pd.DataFrame({
                    "clip_id": clip_id,
                    "task": task,
                    "frame_idx": frame_idx,
                    "timestamp_s": frame_idx / fps,
                    "hand": "left" if j.startswith("left") else "right",
                    "joint": j,
                    "x": xyz[:, 0],
                    "y": xyz[:, 1],
                    "z": xyz[:, 2],
                    "u": u,
                    "v": v,
                    "depth": depth,
                    "in_image": in_image,
                    "reference_state": np.where(
                        np.isfinite(xyz).all(axis=1),
                        "available",
                        "unavailable_reference",
                    ),
                    "confidence": confidence,
                    "confidence_state": confidence_state,
                }))

    df = pd.concat(joint_frames, ignore_index=True)
    audit = build_audit(df)
    active_hands = classify_active_hands(audit, clip_labels)

    df.to_parquet(REFERENCE_FILE, engine="pyarrow", index=False)
    audit.to_parquet(AUDIT_FILE, engine="pyarrow", index=False)
    active_hands.to_parquet(ACTIVE_HAND_FILE, engine="pyarrow", index=False)

    assert not df.duplicated(["clip_id", "frame_idx", "hand", "joint"]).any()
    assert len(audit) == len(df["clip_id"].unique()) * 2

    expected_frames = 0
    for f in hdf5_files:
        with h5py.File(f, "r") as file:
            expected_frames += len(file["transforms/camera"])

    expected_rows = expected_frames * len(JOINT_INVENTORY)
    assert len(df) == expected_rows

    print("\n=== REFERENCE DATASET ===")
    print(f"Clips: {df['clip_id'].nunique()}")
    print(f"Rows: {len(df)}")
    print(f"Joints: {df['joint'].nunique()}")

    for title, counts in [
        ("REFERENCE STATES", df["reference_state"]),
        ("CONFIDENCE STATES", df["confidence_state"]),
        ("UNITS CHECK", audit["units_check"]),
        ("ACTIVE HAND CLASSIFICATION", active_hands["hand_status"]),
    ]:
        print(f"\n=== {title} ===")
        print(counts.value_counts(dropna=False))

    print("\n=== SAVED FILES ===")
    for path in (REFERENCE_FILE, AUDIT_FILE, ACTIVE_HAND_FILE):
        print(path)

    assert len(pd.read_parquet(REFERENCE_FILE)) == len(df)
    print("\nParquet read-back verification successful!")

    return df, audit, active_hands


if __name__ == "__main__":
    df, audit, active_hands = main()
