import numpy as np
import pandas as pd

from .blur import get_hand_bbox


def calculate_iou(box_a, box_b):

    if box_a is None or box_b is None:
        return np.nan

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)

    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    intersection = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    )

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def build_overlap_features(df, width, height, overlap_threshold=0.1):

    records = []

    for (clip_id, frame_idx), group in df.groupby(
        ["clip_id", "frame_idx"]
    ):

        left = group[group["hand"] == "left"]
        right = group[group["hand"] == "right"]

        left_bbox = get_hand_bbox(left, width, height)
        right_bbox = get_hand_bbox(right, width, height)

        iou = calculate_iou(left_bbox, right_bbox)

        records.append({
            "clip_id": clip_id,
            "frame_idx": frame_idx,
            "left_hand_bbox": left_bbox,
            "right_hand_bbox": right_bbox,
            "hand_bbox_iou": iou,
            "hands_overlap": (
                bool(iou > overlap_threshold)
                if np.isfinite(iou)
                else None
            )
        })

    return pd.DataFrame(records)
