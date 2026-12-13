
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from motion_analysis.world_frame.transforms import (
    make_homogeneous_transform,
    transform_point,
    world_to_camera,
    camera_to_world,
    validate_rigid_transform_sequence,
)


def rotation_y(angle):
    """
    Rotation around the Y axis.
    Angle is in radians.
    """
    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ])


def rotation_z(angle):
    """
    Rotation around the Z axis.
    """
    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def generate_camera_poses(num_frames):
    """
    Generate camera-to-world transformations.

    The camera translates and rotates over time.

    Returns:
        transforms: (N, 4, 4)
    """
    transforms = []

    for i in range(num_frames):

        t = i / (num_frames - 1)

        translation = np.array([
            0.8 * np.sin(2.0 * np.pi * t),
            0.3 * np.sin(4.0 * np.pi * t),
            0.2 * t,
        ])

        rotation = (
            rotation_z(0.5 * np.sin(2.0 * np.pi * t))
            @ rotation_y(0.7 * t)
        )

        T_wc = make_homogeneous_transform(
            rotation,
            translation,
        )

        transforms.append(T_wc)

    return np.asarray(transforms)


def run_synthetic_test(output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    num_frames = 100

    # --------------------------------------------------------
    # STEP 1: DEFINE A STATIONARY WORLD POINT
    # --------------------------------------------------------

    point_world = np.array([
        1.5,
        0.8,
        3.0,
    ])

    print("Original world point:")
    print(point_world)

    # --------------------------------------------------------
    # STEP 2: GENERATE CAMERA POSES
    # --------------------------------------------------------

    camera_poses = generate_camera_poses(num_frames)

    validate_rigid_transform_sequence(camera_poses)

    # --------------------------------------------------------
    # STEP 3: TRANSFORM WORLD POINT INTO CAMERA COORDINATES
    # --------------------------------------------------------

    camera_points = []

    reconstructed_world_points = []

    for T_wc in camera_poses:

        point_camera = world_to_camera(
            T_wc,
            point_world,
        )

        reconstructed_world = camera_to_world(
            T_wc,
            point_camera,
        )

        camera_points.append(point_camera)

        reconstructed_world_points.append(
            reconstructed_world
        )

    camera_points = np.asarray(camera_points)

    reconstructed_world_points = np.asarray(
        reconstructed_world_points
    )

    # --------------------------------------------------------
    # STEP 4: NUMERICAL ASSERTIONS
    # --------------------------------------------------------

    reconstruction_errors = np.linalg.norm(
        reconstructed_world_points - point_world,
        axis=1,
    )

    max_error = reconstruction_errors.max()

    mean_error = reconstruction_errors.mean()

    camera_variation = np.ptp(
        camera_points,
        axis=0,
    )

    assert np.allclose(
        reconstructed_world_points,
        point_world[None, :],
        atol=1e-9,
    ), "World-point reconstruction failed."

    assert np.max(camera_variation) > 1e-3, (
        "Camera-frame coordinates did not change. "
        "Check simulated camera motion."
    )

    assert max_error < 1e-9, (
        "Reconstruction error exceeds tolerance."
    )

    print("\n========== SYNTHETIC TEST PASSED ==========")

    print(f"Frames: {num_frames}")

    print(f"Maximum reconstruction error: {max_error:.12e}")

    print(f"Mean reconstruction error: {mean_error:.12e}")

    print("\nCamera-frame coordinate variation:")

    for axis, variation in zip("XYZ", camera_variation):
        print(f"{axis}: {variation:.6f}")

    print("\nWorld-frame point variation:")

    world_variation = np.ptp(
        reconstructed_world_points,
        axis=0,
    )

    for axis, variation in zip("XYZ", world_variation):
        print(f"{axis}: {variation:.12e}")

    # --------------------------------------------------------
    # STEP 5: PLOT COORDINATES OVER TIME
    # --------------------------------------------------------

    frames = np.arange(num_frames)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 10),
        sharex=True,
    )

    axis_names = ["X", "Y", "Z"]

    for i, ax in enumerate(axes):

        ax.plot(
            frames,
            camera_points[:, i],
            label=f"Camera-frame {axis_names[i]}",
        )

        ax.plot(
            frames,
            reconstructed_world_points[:, i],
            "--",
            label=f"Reconstructed world-frame {axis_names[i]}",
        )

        ax.axhline(
            point_world[i],
            linestyle=":",
            label=f"Original world {axis_names[i]}",
        )

        ax.set_ylabel(f"{axis_names[i]} coordinate")

        ax.grid(True)

        ax.legend()

    axes[-1].set_xlabel("Frame")

    fig.suptitle(
        "Synthetic World-Frame Stability Test"
    )

    fig.tight_layout()

    plot_path = (
        output_dir / "synthetic_world_frame_test.png"
    )

    fig.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # STEP 6: PLOT 3D TRAJECTORIES
    # --------------------------------------------------------

    fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(111, projection="3d")

    ax.plot(
        camera_points[:, 0],
        camera_points[:, 1],
        camera_points[:, 2],
        label="Point in camera coordinates",
    )

    ax.scatter(
        [point_world[0]],
        [point_world[1]],
        [point_world[2]],
        label="Fixed world point",
        marker="*",
        s=150,
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.set_title(
        "Stationary World Point Observed by Moving Camera"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_dir / "synthetic_3d_trajectory.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\nSaved plots to: {output_dir}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        default="motion_analysis/output/synthetic",
    )

    args = parser.parse_args()

    run_synthetic_test(args.output_dir)


if __name__ == "__main__":
    main()

