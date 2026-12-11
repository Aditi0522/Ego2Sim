import numpy as np
import pandas as pd

STRIDE = 3
MAX_FRAMES_PER_CLIP = 90


def sample_frames(num_frames, stride=STRIDE, max_frames=MAX_FRAMES_PER_CLIP):
    indices = np.arange(0, num_frames, stride)

    if len(indices) > max_frames:
        selected = np.linspace(
            0,
            len(indices) - 1,
            max_frames,
            dtype=int
        )
        indices = indices[selected]

    return indices.tolist()


def sample_reference(reference_df):
    sampled = []

    for clip_id, group in reference_df.groupby("clip_id"):
        num_frames = group["frame_idx"].nunique()

        indices = sample_frames(num_frames)

        selected = group[group["frame_idx"].isin(indices)]

        sampled.append(selected)

    return pd.concat(sampled, ignore_index=True)
