import cv2
import numpy as np


def get_hand_bbox(group, width, height, padding=20):

    valid = group[
        group["reference_state"].eq("available")
        & group["in_image"].eq(True)
    ]

    valid = valid[
        np.isfinite(valid["u"]) &
        np.isfinite(valid["v"])
    ]

    if len(valid) < 3:
        return None

    x_min = max(0, int(valid["u"].min()) - padding)
    y_min = max(0, int(valid["v"].min()) - padding)

    x_max = min(width, int(valid["u"].max()) + padding + 1)
    y_max = min(height, int(valid["v"].max()) + padding + 1)

    if x_max <= x_min or y_max <= y_min:
        return None

    return x_min, y_min, x_max, y_max


def calculate_blur_score(frame, bbox):

    if bbox is None:
        return np.nan

    x_min, y_min, x_max, y_max = bbox

    crop = frame[y_min:y_max, x_min:x_max]

    if crop.size == 0:
        return np.nan

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    return float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )


def classify_blur(scores):

    scores = np.asarray(scores, dtype=float)

    valid = np.isfinite(scores)

    if not valid.any():
        return np.full(len(scores), "unknown", dtype=object), np.nan

    cutoff = float(np.percentile(scores[valid], 25))

    categories = np.full(len(scores), "unknown", dtype=object)

    categories[valid & (scores < cutoff)] = "blurry"
    categories[valid & (scores >= cutoff)] = "sharp"

    return categories, cutoff
