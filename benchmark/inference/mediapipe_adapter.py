
import numpy as np

from benchmark.mapping.joint_mapping import JOINT_NAMES, NUM_JOINTS


# MediaPipe Hand Landmarker uses this 21-joint ordering.
# The mapping is identity only if JOINT_NAMES follows this same order.
MEDIAPIPE_TO_CANONICAL = list(range(21))


def _validate_landmark_count(landmarks, name):
    if landmarks is None:
        raise ValueError(f"{name} cannot be None")

    if len(landmarks) != NUM_JOINTS:
        raise ValueError(
            f"Expected {NUM_JOINTS} {name}, got {len(landmarks)}"
        )


def image_landmarks_to_pixels(
    landmarks,
    image_width,
    image_height,
):
    """
    Convert MediaPipe normalized image landmarks to original-image pixels.

    Returns:
        np.ndarray: (21, 2), columns are x_pixel, y_pixel.
    """
    _validate_landmark_count(landmarks, "image landmarks")

    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive")

    points = np.array(
        [
            [landmark.x * image_width, landmark.y * image_height]
            for landmark in landmarks
        ],
        dtype=np.float32,
    )

    return points[MEDIAPIPE_TO_CANONICAL]


def world_landmarks_to_array(landmarks):
    """
    Convert MediaPipe world landmarks into a (21, 3) array.

    These are hand-centred coordinates in meters, NOT EgoDex
    camera-space coordinates.
    """
    if landmarks is None:
        return np.full((NUM_JOINTS, 3), np.nan, dtype=np.float32)

    _validate_landmark_count(landmarks, "world landmarks")

    points = np.array(
        [
            [landmark.x, landmark.y, landmark.z]
            for landmark in landmarks
        ],
        dtype=np.float32,
    )

    return points[MEDIAPIPE_TO_CANONICAL]


def extract_handedness(classifications):
    """
    Extract MediaPipe's handedness label and classification score.
    """
    if not classifications:
        raise ValueError("No handedness classification returned")

    classification = classifications[0]

    label = classification.category_name.strip().lower()

    if label not in {"left", "right"}:
        raise ValueError(f"Unexpected handedness label: {label}")

    score = float(classification.score)

    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Invalid handedness score: {score}")

    return label, score


def adapt_mediapipe_hand(
    image_landmarks,
    world_landmarks,
    handedness_classifications,
    image_width,
    image_height,
):
    """
    Convert one MediaPipe detection into the benchmark representation.
    """
    hand, handedness_score = extract_handedness(
        handedness_classifications
    )

    landmarks_2d = image_landmarks_to_pixels(
        image_landmarks,
        image_width,
        image_height,
    )

    landmarks_3d = world_landmarks_to_array(world_landmarks)

    return {
        "hand": hand,
        "handedness_score": handedness_score,
        "landmarks_2d": landmarks_2d,
        "landmarks_3d": landmarks_3d,
    }

