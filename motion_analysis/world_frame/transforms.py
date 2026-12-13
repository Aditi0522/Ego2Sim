
import numpy as np


def make_homogeneous_transform(rotation, translation):
    """
    Construct a 4x4 homogeneous transformation matrix.

    rotation: (3, 3)
    translation: (3,)
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)

    if rotation.shape != (3, 3):
        raise ValueError("Rotation must have shape (3, 3).")

    if translation.shape != (3,):
        raise ValueError("Translation must have shape (3,).")

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation
    T[:3, 3] = translation

    return T


def transform_point(T, point):
    """
    Transform a 3D point using a 4x4 homogeneous matrix.

    T maps coordinates from the source frame to the destination frame.
    """
    T = np.asarray(T, dtype=np.float64)
    point = np.asarray(point, dtype=np.float64)

    if T.shape != (4, 4):
        raise ValueError("Transformation must have shape (4, 4).")

    if point.shape != (3,):
        raise ValueError("Point must have shape (3,).")

    point_h = np.append(point, 1.0)

    transformed = T @ point_h

    if not np.isclose(transformed[3], 1.0):
        raise ValueError(
            "Unexpected homogeneous coordinate. "
            "Check the transformation matrix."
        )

    return transformed[:3]


def world_to_camera(T_wc, point_world):
    """
    Convert a world-frame point into camera coordinates.

    T_wc = camera-to-world transformation.
    """
    T_cw = np.linalg.inv(T_wc)

    return transform_point(T_cw, point_world)


def camera_to_world(T_wc, point_camera):
    """
    Convert a camera-frame point into world coordinates.

    T_wc = camera-to-world transformation.
    """
    return transform_point(T_wc, point_camera)


def validate_transform(T, atol=1e-6):
    """
    Check whether a transformation matrix is a valid rigid transform.
    """
    T = np.asarray(T, dtype=np.float64)

    if T.shape != (4, 4):
        return False

    if not np.allclose(
        T[3],
        [0.0, 0.0, 0.0, 1.0],
        atol=atol,
    ):
        return False

    R = T[:3, :3]

    if not np.allclose(
        R.T @ R,
        np.eye(3),
        atol=atol,
    ):
        return False

    if not np.isclose(
        np.linalg.det(R),
        1.0,
        atol=atol,
    ):
        return False

    return True


def validate_rigid_transform_sequence(transforms):
    """
    Validate a sequence of 4x4 rigid transformations.
    """
    transforms = np.asarray(transforms)

    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
        raise ValueError(
            "Expected transformations with shape (N, 4, 4)."
        )

    invalid = [
        i
        for i, T in enumerate(transforms)
        if not validate_transform(T)
    ]

    if invalid:
        raise ValueError(
            f"Invalid rigid transformations at indices: {invalid[:10]}"
        )

    return True

