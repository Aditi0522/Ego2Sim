from pathlib import Path
import json

import cv2
import h5py
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DATA = Path("/home/new/projects/ego2sim/data_audit/egodex/dataset/test")
OUTPUT = Path("/home/new/projects/ego2sim/harvest/output/reference/reprojection")

FRAMES_PER_CLIP = 10
EXPECTED_WIDTH = 1920
EXPECTED_HEIGHT = 1080
EXPECTED_CX = 960.0
EXPECTED_CY = 540.0
INTRINSIC_TOLERANCE = 1.0

# Leave None until you have manually inspected the overlays.
# After inspection, set to "positive_z" or "negative_z".
VERIFIED_CONVENTION = None

HANDS = ["left", "right"]
FINGERS = ["Index", "Little", "Middle", "Ring"]
JOINT_PARTS = ["IntermediateBase", "IntermediateTip", "Knuckle", "Metacarpal", "Tip"]

JOINT_INVENTORY = sorted(
    f"{hand}{name}"
    for hand in HANDS
    for name in (
        ["Hand"]
        + [
            f"{finger}Finger{part}"
            for finger in FINGERS
            for part in JOINT_PARTS
        ]
        + [f"Thumb{part}" for part in JOINT_PARTS if part != "Metacarpal"]
    )
)

# Each chain uses the exact names in JOINT_INVENTORY.
FINGER_CHAINS = {
    "Thumb": ["Hand", "ThumbKnuckle", "ThumbIntermediateBase",
              "ThumbIntermediateTip", "ThumbTip"],
    "Index": ["Hand", "IndexFingerMetacarpal", "IndexFingerKnuckle",
              "IndexFingerIntermediateBase", "IndexFingerIntermediateTip",
              "IndexFingerTip"],
    "Middle": ["Hand", "MiddleFingerMetacarpal", "MiddleFingerKnuckle",
               "MiddleFingerIntermediateBase", "MiddleFingerIntermediateTip",
               "MiddleFingerTip"],
    "Ring": ["Hand", "RingFingerMetacarpal", "RingFingerKnuckle",
             "RingFingerIntermediateBase", "RingFingerIntermediateTip",
             "RingFingerTip"],
    "Little": ["Hand", "LittleFingerMetacarpal", "LittleFingerKnuckle",
               "LittleFingerIntermediateBase", "LittleFingerIntermediateTip",
               "LittleFingerTip"],
}

# OpenCV BGR colors.
HAND_COLORS = {
    "left": (60, 220, 60),
    "right": (255, 170, 40),
}


# ---------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------

def get_hdf5_files():
    return sorted(DATA.rglob("*.hdf5"))


def get_video_path(hdf5_path):
    return hdf5_path.with_suffix(".mp4")


def load_intrinsic(file):
    intrinsic = np.asarray(file["camera/intrinsic"], dtype=np.float64)

    # Support either one 3x3 matrix or a per-frame N x 3 x 3 array.
    if intrinsic.ndim == 3:
        intrinsic = intrinsic[0]

    if intrinsic.shape != (3, 3):
        raise ValueError(
            f"Expected camera/intrinsic shape (3, 3) or (N, 3, 3), "
            f"got {intrinsic.shape}"
        )

    return intrinsic


def load_camera_space_joints(file, frame_index, num_frames):
    """
    Convert each joint from the ARKit world frame to the camera frame:

        camera_from_joint = inverse(world_from_camera) @ world_from_joint

    Missing or malformed joint transforms are represented by NaN XYZ.
    """
    world_from_camera = np.asarray(
        file["transforms/camera"][frame_index], dtype=np.float64
    )
    camera_from_world = np.linalg.inv(world_from_camera)

    joints = {}

    for joint_name in JOINT_INVENTORY:
        path = f"transforms/{joint_name}"

        if path not in file or len(file[path]) != num_frames:
            joints[joint_name] = np.full(3, np.nan)
            continue

        world_from_joint = np.asarray(
            file[path][frame_index], dtype=np.float64
        )
        camera_from_joint = camera_from_world @ world_from_joint
        xyz = camera_from_joint[:3, 3]

        joints[joint_name] = (
            xyz if np.isfinite(xyz).all() else np.full(3, np.nan)
        )

    return joints


def count_video_frames(video_path):
    """Return width, height, decoded frame count, metadata frame count."""
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        return None, None, None, None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    metadata_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    decoded_frames = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        decoded_frames += 1

    cap.release()
    return width, height, decoded_frames, metadata_frames


def read_video_frame(video_path, frame_index):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    cap.release()

    return frame if ok else None


def sample_frame_indices(num_frames):
    count = min(FRAMES_PER_CLIP, num_frames)
    if count <= 0:
        return []
    return sorted(set(np.linspace(0, num_frames - 1, count, dtype=int).tolist()))


# ---------------------------------------------------------------------
# Projection: compare depth = z against depth = -z
# ---------------------------------------------------------------------

def project_xyz(xyz, intrinsic, width, height, convention):
    """
    Project camera-space XYZ using one candidate depth convention.

    positive_z: depth = z
    negative_z: depth = -z

    The same x/y coordinates and camera intrinsics are used for both.
    With ARKit-style y-up and negative-Z-forward coordinates, using
    depth=-z also produces the corresponding image-y inversion.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    x, y, z = xyz.T

    if convention == "positive_z":
        depth = z
    elif convention == "negative_z":
        depth = -z
    else:
        raise ValueError(f"Unknown convention: {convention}")

    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    finite_xyz = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    positive_depth = np.isfinite(depth) & (depth > 1e-8)
    valid = finite_xyz & positive_depth

    pixels = np.full((len(xyz), 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = fx * x[valid] / depth[valid] + cx
    pixels[valid, 1] = fy * y[valid] / depth[valid] + cy

    finite_pixels = np.isfinite(pixels).all(axis=1)
    in_image = (
        valid
        & finite_pixels
        & (pixels[:, 0] >= 0)
        & (pixels[:, 0] < width)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < height)
    )

    return pixels, depth, valid, in_image


def project_joint_dict(joints, intrinsic, width, height, convention):
    names = list(joints)
    xyz = np.asarray([joints[name] for name in names], dtype=np.float64)

    pixels, depths, valid, in_image = project_xyz(
        xyz, intrinsic, width, height, convention
    )

    return {
        name: {
            "pixel": pixels[i],
            "depth": depths[i],
            "valid": bool(valid[i]),
            "in_image": bool(in_image[i]),
        }
        for i, name in enumerate(names)
    }


# ---------------------------------------------------------------------
# Overlay drawing
# ---------------------------------------------------------------------

def draw_overlay(frame, projected, convention, frame_index):
    overlay = frame.copy()

    for hand in HANDS:
        color = HAND_COLORS[hand]

        for chain in FINGER_CHAINS.values():
            names = [f"{hand}{part}" for part in chain]

            for start_name, end_name in zip(names[:-1], names[1:]):
                start = projected[start_name]
                end = projected[end_name]

                if not start["valid"] or not end["valid"]:
                    continue

                p1 = tuple(np.round(start["pixel"]).astype(int))
                p2 = tuple(np.round(end["pixel"]).astype(int))

                # Draw a bone only when both endpoints are inside the frame.
                if (
                    0 <= p1[0] < frame.shape[1]
                    and 0 <= p1[1] < frame.shape[0]
                    and 0 <= p2[0] < frame.shape[1]
                    and 0 <= p2[1] < frame.shape[0]
                ):
                    cv2.line(overlay, p1, p2, color, 2, cv2.LINE_AA)

        for joint_name, item in projected.items():
            if not joint_name.startswith(hand) or not item["valid"]:
                continue

            px, py = np.round(item["pixel"]).astype(int)
            if 0 <= px < frame.shape[1] and 0 <= py < frame.shape[0]:
                cv2.circle(overlay, (px, py), 4, color, -1, cv2.LINE_AA)

    label = f"{convention} | frame {frame_index}"
    cv2.rectangle(overlay, (10, 10), (470, 48), (0, 0, 0), -1)
    cv2.putText(
        overlay, label, (20, 37), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (255, 255, 255), 2, cv2.LINE_AA
    )

    return overlay


def calculate_metrics(joints, intrinsic, width, height, convention):
    names = list(joints)
    xyz = np.asarray([joints[name] for name in names], dtype=np.float64)

    _, depth, valid, in_image = project_xyz(
        xyz, intrinsic, width, height, convention
    )

    finite_xyz = np.isfinite(xyz).all(axis=1)
    finite_depth = np.isfinite(depth)
    denominator = max(int(finite_xyz.sum()), 1)
    valid_count = int(valid.sum())

    return {
        "finite_xyz_count": int(finite_xyz.sum()),
        "positive_depth_count": int((finite_depth & (depth > 0)).sum()),
        "negative_depth_count": int((finite_depth & (depth < 0)).sum()),
        "positive_depth_fraction": float(
            (finite_depth & (depth > 0)).sum() / denominator
        ),
        "negative_depth_fraction": float(
            (finite_depth & (depth < 0)).sum() / denominator
        ),
        "valid_projection_count": valid_count,
        "valid_projection_fraction": float(valid_count / denominator),
        "in_image_count": int(in_image.sum()),
        "in_image_fraction_of_valid": float(
            in_image.sum() / max(valid_count, 1)
        ),
        "median_positive_depth_m": (
            float(np.median(depth[valid])) if valid_count else None
        ),
    }


# ---------------------------------------------------------------------
# Validate one clip
# ---------------------------------------------------------------------

def validate_clip(hdf5_path):
    relative_path = hdf5_path.relative_to(DATA)
    clip_id = str(relative_path.with_suffix(""))
    video_path = get_video_path(hdf5_path)

    clip_output = OUTPUT / relative_path.parent / hdf5_path.stem
    positive_dir = clip_output / "positive_z"
    negative_dir = clip_output / "negative_z"
    comparison_dir = clip_output / "comparison"

    for directory in (positive_dir, negative_dir, comparison_dir):
        directory.mkdir(parents=True, exist_ok=True)

    clip_record = {
        "clip_id": clip_id,
        "hdf5_path": str(hdf5_path),
        "video_path": str(video_path),
        "video_exists": video_path.exists(),
    }
    frame_records = []

    if not video_path.exists():
        clip_record["status"] = "missing_video"
        return clip_record, frame_records

    with h5py.File(hdf5_path, "r") as file:
        if "transforms/camera" not in file:
            clip_record["status"] = "missing_camera_transform"
            return clip_record, frame_records

        num_hdf5_frames = len(file["transforms/camera"])
        intrinsic = load_intrinsic(file)

        clip_record.update({
            "hdf5_transform_frames": num_hdf5_frames,
            "intrinsic_fx": float(intrinsic[0, 0]),
            "intrinsic_fy": float(intrinsic[1, 1]),
            "intrinsic_cx": float(intrinsic[0, 2]),
            "intrinsic_cy": float(intrinsic[1, 2]),
            "principal_point_matches_expected": bool(
                abs(intrinsic[0, 2] - EXPECTED_CX) <= INTRINSIC_TOLERANCE
                and abs(intrinsic[1, 2] - EXPECTED_CY) <= INTRINSIC_TOLERANCE
            ),
        })

        width, height, decoded_frames, metadata_frames = count_video_frames(
            video_path
        )

        clip_record.update({
            "video_width": width,
            "video_height": height,
            "video_metadata_frames": metadata_frames,
            "video_decoded_frames": decoded_frames,
            "resolution_matches_expected": bool(
                width == EXPECTED_WIDTH and height == EXPECTED_HEIGHT
            ) if width is not None else False,
            "decoded_frame_count_matches_hdf5": bool(
                decoded_frames == num_hdf5_frames
            ) if decoded_frames is not None else False,
        })

        if decoded_frames is None:
            clip_record["status"] = "video_decode_failed"
            return clip_record, frame_records

        frame_indices = sample_frame_indices(num_hdf5_frames)
        clip_record["sampled_frame_indices"] = ",".join(map(str, frame_indices))
        clip_record["sampled_frames_count"] = len(frame_indices)

        for frame_index in frame_indices:
            frame = read_video_frame(video_path, frame_index)

            if frame is None:
                frame_records.append({
                    "clip_id": clip_id,
                    "frame_index": frame_index,
                    "status": "sampled_video_frame_decode_failed",
                })
                continue

            joints = load_camera_space_joints(
                file, frame_index, num_hdf5_frames
            )

            metrics_pos = calculate_metrics(
                joints, intrinsic, width, height, "positive_z"
            )
            metrics_neg = calculate_metrics(
                joints, intrinsic, width, height, "negative_z"
            )

            projected_pos = project_joint_dict(
                joints, intrinsic, width, height, "positive_z"
            )
            projected_neg = project_joint_dict(
                joints, intrinsic, width, height, "negative_z"
            )

            overlay_pos = draw_overlay(
                frame, projected_pos, "positive_z", frame_index
            )
            overlay_neg = draw_overlay(
                frame, projected_neg, "negative_z", frame_index
            )
            side_by_side = np.concatenate([overlay_pos, overlay_neg], axis=1)

            stem = f"frame_{frame_index:06d}"
            pos_path = positive_dir / f"{stem}.png"
            neg_path = negative_dir / f"{stem}.png"
            comparison_path = comparison_dir / f"{stem}_side_by_side.png"

            cv2.imwrite(str(pos_path), overlay_pos)
            cv2.imwrite(str(neg_path), overlay_neg)
            cv2.imwrite(str(comparison_path), side_by_side)

            record = {
                "clip_id": clip_id,
                "frame_index": frame_index,
                "status": "ok",
                "positive_z_overlay": str(pos_path),
                "negative_z_overlay": str(neg_path),
                "comparison_overlay": str(comparison_path),
            }

            record.update({
                f"positive_z_{key}": value
                for key, value in metrics_pos.items()
            })
            record.update({
                f"negative_z_{key}": value
                for key, value in metrics_neg.items()
            })
            frame_records.append(record)

    clip_record["status"] = "validated"
    return clip_record, frame_records


# ---------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------

def write_report(clip_df, frame_df):
    OUTPUT.mkdir(parents=True, exist_ok=True)

    clip_csv = OUTPUT / "reprojection_clip_diagnostics.csv"
    frame_csv = OUTPUT / "reprojection_frame_diagnostics.csv"
    json_path = OUTPUT / "reprojection_validation_summary.json"
    report_path = OUTPUT / "reprojection_validation_report.md"

    clip_df.to_csv(clip_csv, index=False)
    frame_df.to_csv(frame_csv, index=False)

    def count_true(column):
        if column not in clip_df:
            return 0
        return int(clip_df[column].fillna(False).astype(bool).sum())

    summary = {
        "clips_discovered": int(len(clip_df)),
        "clips_with_video": count_true("video_exists"),
        "clips_resolution_match_1920x1080": count_true(
            "resolution_matches_expected"
        ),
        "clips_decoded_frame_count_matches_hdf5": count_true(
            "decoded_frame_count_matches_hdf5"
        ),
        "clips_principal_point_matches_960_540": count_true(
            "principal_point_matches_expected"
        ),
        "sampled_frame_records": int(len(frame_df)),
        "verified_convention": VERIFIED_CONVENTION,
        "visual_inspection_required": True,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Reprojection validation report",
        "",
        "## Scope",
        "",
        f"- HDF5 root: `{DATA}`",
        f"- Clips discovered: {summary['clips_discovered']}",
        f"- Up to {FRAMES_PER_CLIP} evenly spaced frames sampled per clip.",
        "- Both `depth = z` and `depth = -z` are projected.",
        "",
        "## Automated checks",
        "",
        f"- Videos found: {summary['clips_with_video']}/{summary['clips_discovered']}",
        f"- Resolution 1920x1080: "
        f"{summary['clips_resolution_match_1920x1080']}/{summary['clips_discovered']}",
        f"- Decoded video frame count matches HDF5: "
        f"{summary['clips_decoded_frame_count_matches_hdf5']}/{summary['clips_discovered']}",
        f"- Principal point within {INTRINSIC_TOLERANCE} px of (960, 540): "
        f"{summary['clips_principal_point_matches_960_540']}/{summary['clips_discovered']}",
        "",
        "## Depth convention",
        "",
        f"- Manually verified convention: `{VERIFIED_CONVENTION}`",
        "- Numerical depth and in-image fractions are diagnostics, not proof.",
        "- Inspect paired overlays before selecting the convention.",
        "- `None` means the convention has not yet been visually verified.",
        "",
        "## Visual review checklist",
        "",
        "- [ ] Compare both conventions on the same sampled frames.",
        "- [ ] Check whether projected palm and finger joints align with visible hands.",
        "- [ ] Confirm the selected convention is consistent across clips.",
        "- [ ] Set VERIFIED_CONVENTION at the top of this script after inspection.",
        "- [ ] Record the approximate direction and magnitude of any systematic pixel offset.",
        "",
        "## Synthesized-video limitation",
        "",
        "The video may be synthesized separately from the ARKit annotations. "
        "A small systematic pixel offset can therefore exist between projected "
        "reference joints and visible hands. Record the observed offset after "
        "inspection; do not automatically attribute it to a model error.",
        "",
        "## Clip results",
        "",
        clip_df.to_string(index=False) if len(clip_df) else "No clips found.",
        "",
        "## Output files",
        "",
        f"- Clip diagnostics: `{clip_csv}`",
        f"- Frame diagnostics: `{frame_csv}`",
        f"- Summary JSON: `{json_path}`",
        f"- Overlays: `{OUTPUT}`",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    hdf5_files = get_hdf5_files()

    if not hdf5_files:
        raise FileNotFoundError(f"No HDF5 files found under {DATA}")

    clip_records = []
    frame_records = []

    print(f"Found {len(hdf5_files)} HDF5 files.")

    for index, hdf5_path in enumerate(hdf5_files, start=1):
        print(f"[{index}/{len(hdf5_files)}] {hdf5_path}")

        try:
            clip_record, records = validate_clip(hdf5_path)
            clip_records.append(clip_record)
            frame_records.extend(records)
        except Exception as exc:
            clip_records.append({
                "clip_id": str(hdf5_path.relative_to(DATA).with_suffix("")),
                "hdf5_path": str(hdf5_path),
                "status": "error",
                "error": repr(exc),
            })
            print(f"  ERROR: {exc}")

    clip_df = pd.DataFrame(clip_records)
    frame_df = pd.DataFrame(frame_records)

    write_report(clip_df, frame_df)

    print("\n=== REPROJECTION VALIDATION COMPLETE ===")
    print(f"Clips processed: {len(clip_df)}")
    if "status" in clip_df:
        print("\nClip statuses:")
        print(clip_df["status"].value_counts(dropna=False).to_string())

    print(f"\nOutputs saved to: {OUTPUT}")
    print("Inspect the comparison/ folders before choosing a depth convention.")


if __name__ == "__main__":
    main()
