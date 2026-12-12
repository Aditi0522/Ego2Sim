
import numpy as np

from benchmark.mapping.joint_mapping import JOINT_NAMES, NUM_JOINTS


# HaMeR's MANO wrapper maps joints into OpenPose 21-joint ordering.
# This is expected to match the canonical hand ordering.
HAMER_TO_CANONICAL = list(range(21))


def _validate_points(points, dimensions, name):
    points = np.asarray(points, dtype=np.float32)

    expected_shape = (NUM_JOINTS, dimensions)

    if points.shape != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape}, "
            f"got {points.shape}"
        )

    return points


def crop_points_to_original(
    points_crop,
    affine_transform,
    image_width,
    is_right,
):
    """
    Convert crop pixel coordinates into original image coordinates.

    affine_transform maps original-image coordinates (or flipped
    original-image coordinates for left hands) into crop coordinates.
    """
    points_crop = _validate_points(
        points_crop,
        2,
        "HaMeR 2D points",
    )

    inverse_transform = cv2_invert_affine(affine_transform)

    homogeneous = np.concatenate(
        [
            points_crop,
            np.ones((NUM_JOINTS, 1), dtype=np.float32),
        ],
        axis=1,
    )

    points_original = homogeneous @ inverse_transform.T

    # The official HaMeR crop flips left hands before inference.
    # Undo that image flip after applying the inverse crop transform.
    if not is_right:
        points_original[:, 0] = (
            image_width - 1 - points_original[:, 0]
        )

    return points_original[HAMER_TO_CANONICAL]


def cv2_invert_affine(transform):
    import cv2

    return cv2.invertAffineTransform(
        np.asarray(transform, dtype=np.float32)
    )


def adapt_hamer_output(
    predicted_2d_crop_pixels,
    predicted_3d,
    affine_transform,
    image_width,
    is_right,
):
    """
    Adapt HaMeR output into benchmark joint ordering.

    predicted_2d_crop_pixels:
        HaMeR projected 2D points in crop pixel coordinates.

    predicted_3d:
        HaMeR MANO 3D joints in model coordinates.
    """
    points_3d = _validate_points(
        predicted_3d,
        3,
        "HaMeR 3D points",
    )

    points_2d = crop_points_to_original(
        predicted_2d_crop_pixels,
        affine_transform,
        image_width,
        is_right,
    )

    return {
        "landmarks_2d": points_2d,
        "landmarks_3d": points_3d[HAMER_TO_CANONICAL],
    }

