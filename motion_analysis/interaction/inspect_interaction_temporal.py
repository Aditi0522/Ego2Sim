from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SIGNALS = Path(
    "motion_analysis/output/interaction/interaction_signals.parquet"
)

OUTPUT = Path("motion_analysis/output/interaction/temporal_inspection")

CLIPS = [
    "basic_pick_place/15",
    "arrange_topple_dominoes/0",
    "basic_fold/19",
]

CONFIDENCE_THRESHOLD = 0.3
MIN_VALID_FINGERS = 2

FINGERS = ["index", "middle", "ring", "little"]

HAND_COLORS = {
    "left": "tab:blue",
    "right": "tab:orange",
}


def recompute_aperture(group):
    """Recompute confidence-aware aperture for one clip/hand."""

    thumb_ok = (
        group["thumb_confidence"].to_numpy(dtype=float)
        >= CONFIDENCE_THRESHOLD
    )

    masked = {}

    for finger in FINGERS:
        distance = group[
            f"thumb_{finger}_distance_norm"
        ].to_numpy(dtype=float)

        fingertip_ok = (
            group[f"{finger}_tip_confidence"].to_numpy(dtype=float)
            >= CONFIDENCE_THRESHOLD
        )

        valid = (
            np.isfinite(distance)
            & thumb_ok
            & fingertip_ok
        )

        masked[finger] = np.where(valid, distance, np.nan)

    masked = pd.DataFrame(masked, index=group.index)

    n_valid = masked.notna().sum(axis=1)
    enough = n_valid >= MIN_VALID_FINGERS

    aperture_conf = masked.mean(axis=1).where(enough)

    # Normalize each finger by its own median within this clip/hand.
    finger_reference = masked.median(axis=0)

    relative = masked.divide(finger_reference, axis=1)
    relative = relative.replace([np.inf, -np.inf], np.nan)

    aperture_rel = relative.mean(axis=1).where(enough)

    return pd.DataFrame(
        {
            "n_valid_fingers": n_valid,
            "aperture_conf": aperture_conf,
            "aperture_rel": aperture_rel,
        },
        index=group.index,
    )


def inspect_clip(df, clip_id):
    sample = (
        df[df["clip_id"] == clip_id]
        .copy()
        .sort_values(["hand", "timestamp_s"])
        .reset_index(drop=True)
    )

    if sample.empty:
        print(f"WARNING: clip not found: {clip_id}")
        return

    # Recompute independently for each hand.
    results = []

    for hand, group in sample.groupby("hand", sort=False):
        rec = recompute_aperture(group)
        results.append(rec)

    rec = pd.concat(results).sort_index()

    sample = sample.join(rec)

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(15, 14),
        sharex=True,
    )

    for hand, group in sample.groupby("hand", sort=False):
        group = group.sort_values("timestamp_s")

        t = group["timestamp_s"].to_numpy()
        color = HAND_COLORS.get(hand)

        axes[0].plot(
            t,
            group["finger_aperture_norm"],
            color=color,
            lw=1.0,
            label=hand,
        )

        axes[1].plot(
            t,
            group["aperture_conf"],
            color=color,
            lw=0.9,
            marker=".",
            markersize=3,
            label=hand,
        )

        axes[2].plot(
            t,
            group["aperture_rel"],
            color=color,
            lw=0.9,
            marker=".",
            markersize=3,
            label=hand,
        )

        axes[3].plot(
            t,
            group["hand_root_speed_smooth_m_s"],
            color=color,
            lw=1.0,
            label=hand,
        )

        axes[4].step(
            t,
            group["n_valid_fingers"],
            where="post",
            color=color,
            lw=1.0,
            label=hand,
        )

    axes[0].set_ylabel("Raw aperture\n(normalized)")
    axes[1].set_ylabel("Conf-aware aperture\n(threshold 0.3)")
    axes[2].set_ylabel("Relative aperture\n(per-finger median = 1)")
    axes[3].set_ylabel("Smoothed wrist speed\n(m/s)")
    axes[4].set_ylabel("Valid fingers")
    axes[4].set_yticks(range(5))
    axes[4].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    fig.suptitle(
        f"Temporal interaction signals: {clip_id}\n"
        f"Confidence threshold = {CONFIDENCE_THRESHOLD}, "
        f"minimum valid fingers = {MIN_VALID_FINGERS}"
    )

    fig.tight_layout()

    safe_name = clip_id.replace("/", "_")
    output_path = OUTPUT / f"temporal_{safe_name}.png"

    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    print(f"\n{clip_id}")
    print("-" * len(clip_id))
    print("Rows:", len(sample))

    for hand, group in sample.groupby("hand"):
        print(
            f"{hand}: "
            f"aperture coverage="
            f"{group['aperture_conf'].notna().mean():.3f}, "
            f"relative coverage="
            f"{group['aperture_rel'].notna().mean():.3f}, "
            f"median speed="
            f"{group['hand_root_speed_smooth_m_s'].median():.4f} m/s"
        )

    print("Saved:", output_path)


def main():
    df = pd.read_parquet(SIGNALS)

    required = [
        "clip_id",
        "timestamp_s",
        "hand",
        "finger_aperture_norm",
        "thumb_confidence",
        "hand_root_speed_smooth_m_s",
    ]

    required += [
        f"{finger}_tip_confidence"
        for finger in FINGERS
    ]

    required += [
        f"thumb_{finger}_distance_norm"
        for finger in FINGERS
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("TEMPORAL INTERACTION SIGNAL INSPECTION")
    print("=====================================")
    print("Confidence threshold:", CONFIDENCE_THRESHOLD)
    print("Minimum valid fingers:", MIN_VALID_FINGERS)

    for clip_id in CLIPS:
        inspect_clip(df, clip_id)


if __name__ == "__main__":
    main()

