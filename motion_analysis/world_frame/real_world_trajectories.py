
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from motion_analysis.world_frame.transforms import (
    transform_point,
    validate_transform,
)


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

CAMERA_KEY = "transforms/camera"
LEFT_WRIST_KEY = "transforms/leftHand"
RIGHT_WRIST_KEY = "transforms/rightHand"

ROUNDTRIP_ATOL = 1e-6
ROUNDTRIP_RTOL = 1e-6


# ------------------------------------------------------------
# 2. LOAD TRANSFORMATION SEQUENCE
# ------------------------------------------------------------

def load_transform_sequence(hdf5_file, key):
    """
    Load a sequence of 4x4 homogeneous transformations.

    Supports:
        (N, 4, 4)
        (N, 16)

    Returns:
        (N, 4, 4)
    """
    if key not in hdf5_file:
        raise KeyError(f"Missing HDF5 dataset: {key}")

    data = np.asarray(hdf5_file[key][:])

    if data.ndim == 3 and data.shape[1:] == (4, 4):
        transforms = data

    elif data.ndim == 2 and data.shape[1] == 16:
        transforms = data.reshape(-1, 4, 4)

    else:
        raise ValueError(
            f"Unexpected shape for {key}: {data.shape}. "
            "Expected (N, 4, 4) or (N, 16)."
        )

    return transforms.astype(np.float64)


# ------------------------------------------------------------
# 3. RESOLVE HDF5 PATHS
# ------------------------------------------------------------

def resolve_hdf5_path(row, data_root):
    """
    Resolve HDF5 path from the selection manifest.
    """
    if (
        "hdf5_full_path" in row
        and pd.notna(row["hdf5_full_path"])
    ):
        path = Path(row["hdf5_full_path"])

        if path.is_file():
            return path

    if (
        "hdf5_path" in row
        and pd.notna(row["hdf5_path"])
    ):
        path = Path(row["hdf5_path"])

        if not path.is_absolute():
            path = Path(data_root) / path

        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Could not resolve HDF5 file for clip {row['clip_id']}"
    )


# ------------------------------------------------------------
# 4. EXTRACT WRIST TRAJECTORIES
# ------------------------------------------------------------

def extract_clip_trajectories(
    clip_id,
    hdf5_path,
    fps,
    camera_key=CAMERA_KEY,
    left_wrist_key=LEFT_WRIST_KEY,
    right_wrist_key=RIGHT_WRIST_KEY,
):
    """
    Extract camera-frame and world-frame wrist positions.

    Assumed conventions (must be independently verified):

        T_wc = camera-to-world
        T_wh = wrist-to-world

    Computes:

        P_w = T_wh[:3, 3]
        P_c = inverse(T_wc) @ P_w

    Returns one record per frame and hand.
    """

    records = []

    with h5py.File(hdf5_path, "r") as hdf5_file:

        camera_transforms = load_transform_sequence(
            hdf5_file,
            camera_key,
        )

        wrist_transforms = {
            "left": load_transform_sequence(
                hdf5_file,
                left_wrist_key,
            ),
            "right": load_transform_sequence(
                hdf5_file,
                right_wrist_key,
            ),
        }

        # Validate sequence lengths.
        frame_count = len(camera_transforms)

        for hand, transforms in wrist_transforms.items():

            if len(transforms) != frame_count:
                raise ValueError(
                    f"{clip_id}: {hand} wrist has "
                    f"{len(transforms)} frames but camera "
                    f"has {frame_count}."
                )

        # Validate transformation matrices.
        for i in range(frame_count):

            if not validate_transform(camera_transforms[i]):
                raise ValueError(
                    f"Invalid camera transform at frame {i}"
                )

            for hand in ("left", "right"):

                if not validate_transform(
                    wrist_transforms[hand][i]
                ):
                    raise ValueError(
                        f"Invalid {hand} wrist transform "
                        f"at frame {i}"
                    )

        # Extract trajectories.
        for frame_index in range(frame_count):

            T_wc = camera_transforms[frame_index]
            T_cw = np.linalg.inv(T_wc)

            timestamp_s = frame_index / fps

            for hand in ("left", "right"):

                T_wh = wrist_transforms[hand][frame_index]

                # Wrist origin in world coordinates.
                point_world = T_wh[:3, 3].copy()

                # Convert world position to camera coordinates.
                point_camera = transform_point(
                    T_cw,
                    point_world,
                )

                # Reconstruct world coordinates.
                reconstructed_world = transform_point(
                    T_wc,
                    point_camera,
                )

                reconstruction_error = np.linalg.norm(
                    reconstructed_world - point_world
                )

                # Numerical round-trip validation.
                if not np.allclose(
                    reconstructed_world,
                    point_world,
                    atol=ROUNDTRIP_ATOL,
                    rtol=ROUNDTRIP_RTOL,
                ):
                    raise AssertionError(
                        f"Round-trip failed: {clip_id}, "
                        f"frame {frame_index}, {hand}, "
                        f"error={reconstruction_error}"
                    )

                records.append({
                    "clip_id": str(clip_id),
                    "frame_index": frame_index,
                    "timestamp_s": timestamp_s,
                    "hand": hand,
                    "camera_x": point_camera[0],
                    "camera_y": point_camera[1],
                    "camera_z": point_camera[2],
                    "world_x": point_world[0],
                    "world_y": point_world[1],
                    "world_z": point_world[2],
                    "reconstruction_error": reconstruction_error,
                })

    return records


# ------------------------------------------------------------
# 5. PLOT CAMERA VS WORLD TRAJECTORIES
# ------------------------------------------------------------

def plot_clip_trajectories(df, clip_id, output_dir):
    """
    Generate a two-panel 3D trajectory comparison.
    """

    clip_df = df[
        df["clip_id"] == str(clip_id)
    ].copy()

    if clip_df.empty:
        raise ValueError(
            f"No trajectory records for {clip_id}"
        )

    fig = plt.figure(figsize=(15, 7))

    ax_camera = fig.add_subplot(121, projection="3d")
    ax_world = fig.add_subplot(122, projection="3d")

    for hand in ("left", "right"):

        hand_df = (
            clip_df[clip_df["hand"] == hand]
            .sort_values("frame_index")
        )

        if hand_df.empty:
            continue

        ax_camera.plot(
            hand_df["camera_x"],
            hand_df["camera_y"],
            hand_df["camera_z"],
            label=f"{hand} wrist",
        )

        ax_world.plot(
            hand_df["world_x"],
            hand_df["world_y"],
            hand_df["world_z"],
            label=f"{hand} wrist",
        )

        ax_camera.scatter(
            hand_df["camera_x"].iloc[0],
            hand_df["camera_y"].iloc[0],
            hand_df["camera_z"].iloc[0],
            marker="o",
        )

        ax_world.scatter(
            hand_df["world_x"].iloc[0],
            hand_df["world_y"].iloc[0],
            hand_df["world_z"].iloc[0],
            marker="o",
        )

    ax_camera.set_title("Wrist Trajectory in Camera Frame")
    ax_world.set_title("Wrist Trajectory in World Frame")

    for ax in (ax_camera, ax_world):
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend()

    fig.suptitle(f"ARKit Wrist Trajectory: {clip_id}")
    fig.tight_layout()

    output_path = (
        Path(output_dir)
        / f"{clip_id}_camera_vs_world.png"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


# ------------------------------------------------------------
# 6. PLOT COORDINATES OVER TIME
# ------------------------------------------------------------

def plot_coordinate_comparison(
    df,
    clip_id,
    hand,
    output_dir,
):
    """
    Compare camera-frame and world-frame XYZ coordinates
    as a function of time.
    """

    subset = df[
        (df["clip_id"] == str(clip_id))
        & (df["hand"] == hand)
    ].sort_values("timestamp_s")

    if subset.empty:
        return

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 9),
        sharex=True,
    )

    for i, axis_name in enumerate("xyz"):

        axes[i].plot(
            subset["timestamp_s"],
            subset[f"camera_{axis_name}"],
            label=f"Camera {axis_name.upper()}",
        )

        axes[i].plot(
            subset["timestamp_s"],
            subset[f"world_{axis_name}"],
            label=f"World {axis_name.upper()}",
        )

        axes[i].set_ylabel(f"{axis_name.upper()} (m)")
        axes[i].grid(True)
        axes[i].legend()

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(f"{clip_id} | {hand} wrist")
    fig.tight_layout()

    output_path = (
        Path(output_dir)
        / f"{clip_id}_{hand}_coordinates_over_time.png"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# ------------------------------------------------------------
# 7. MAIN PIPELINE
# ------------------------------------------------------------

def run(args):

    manifest = pd.read_parquet(args.manifest)

    if "clip_id" not in manifest.columns:
        raise ValueError("Manifest must contain clip_id.")

    if args.clips:
        manifest = manifest[
            manifest["clip_id"].astype(str).isin(args.clips)
        ]

    if manifest.empty:
        raise ValueError(
            "No clips selected. Check that --clips contains "
            "full task/clip IDs from the manifest."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records = []

    for _, row in manifest.iterrows():

        clip_id = str(row["clip_id"])

        hdf5_path = resolve_hdf5_path(
            row,
            args.data_root,
        )

        print(f"Processing {clip_id}: {hdf5_path}")

        clip_records = extract_clip_trajectories(
            clip_id=clip_id,
            hdf5_path=hdf5_path,
            fps=args.fps,
            camera_key=args.camera_key,
            left_wrist_key=args.left_wrist_key,
            right_wrist_key=args.right_wrist_key,
        )

        all_records.extend(clip_records)

        print(
            f"  Extracted {len(clip_records)} wrist records"
        )

    df = pd.DataFrame(all_records)

    if df.empty:
        raise ValueError("No trajectory records extracted.")

    # Final numerical validation.
    max_error = df["reconstruction_error"].max()

    if max_error > ROUNDTRIP_ATOL:
        raise AssertionError(
            f"Maximum round-trip error {max_error:.12e} "
            f"exceeds tolerance {ROUNDTRIP_ATOL:.1e}"
        )

    print("\n========== VALIDATION ==========")
    print(f"Clips: {df['clip_id'].nunique()}")
    print(f"Records: {len(df)}")
    print(
        "Maximum round-trip error:",
        f"{max_error:.12e}",
    )

    # Save trajectories.
    parquet_path = (
        output_dir / "arkit_wrist_trajectories.parquet"
    )

    df.to_parquet(parquet_path, index=False)

    print(f"\nSaved: {parquet_path}")

    # Generate plots.
    for clip_id in df["clip_id"].unique():

        plot_clip_trajectories(
            df,
            clip_id,
            output_dir,
        )

        for hand in ("left", "right"):

            plot_coordinate_comparison(
                df,
                clip_id,
                hand,
                output_dir,
            )

    print("\nReal EgoDex trajectory extraction complete.")


# ------------------------------------------------------------
# 8. CLI
# ------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare ARKit wrist trajectories in camera "
            "and world coordinate frames."
        )
    )

    parser.add_argument(
        "--manifest",
        default="data_audit/egodex/selection/metadata.parquet",
    )

    parser.add_argument(
        "--data-root",
        default="data_audit/egodex/dataset",
    )

    parser.add_argument(
        "--output-dir",
        default="motion_analysis/output/trajectories",
    )

    parser.add_argument(
        "--clips",
        nargs="*",
        default=None,
        help="Optional full clip IDs, e.g. task_name/109.",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Fallback FPS for frame-index timestamps.",
    )

    parser.add_argument("--camera-key", default=CAMERA_KEY)
    parser.add_argument("--left-wrist-key", default=LEFT_WRIST_KEY)
    parser.add_argument("--right-wrist-key", default=RIGHT_WRIST_KEY)

    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be greater than zero.")

    run(args)


if __name__ == "__main__":
    main()


