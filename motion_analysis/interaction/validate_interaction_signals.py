from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SIGNALS = Path(
    "motion_analysis/output/interaction/interaction_signals.parquet"
)

OUTPUT = Path("motion_analysis/output/interaction/validation")

CLIP_ID = "basic_pick_place/15"

# Must mirror the extractor's rules (thumb tip + fingertip confidence only; palm joints not gated).
FINGERS = ["index", "middle", "ring", "little"]
THRESHOLDS = [0.3, 0.5, 0.7]
MIN_VALID_FINGERS = 2
EXTRACTOR_THRESHOLD = 0.5          # threshold used when the parquet was written

# Reference-median support check
REF_THRESHOLDS = [0.3, 0.5]
MIN_REF_OBS = 10                   # fewer valid observations than this -> unstable per-finger median

HAND_COLORS = {"left": "tab:blue", "right": "tab:orange"}


def masked_distances(df, threshold):
    """Per-finger normalised thumb-fingertip distance, NaN where the finger is not confidence-qualified.

    A finger qualifies if its distance is finite and both thumb-tip and that fingertip confidence
    are >= threshold (NaN confidence -> invalid). Mirrors the extractor.
    """
    thumb_ok = df["thumb_confidence"].to_numpy(dtype=float) >= threshold

    masked = {}
    for finger in FINGERS:
        dist = df[f"thumb_{finger}_distance_norm"].to_numpy(dtype=float)
        tip_ok = df[f"{finger}_tip_confidence"].to_numpy(dtype=float) >= threshold
        ok = np.isfinite(dist) & thumb_ok & tip_ok
        masked[finger] = np.where(ok, dist, np.nan)

    return pd.DataFrame(masked, index=df.index)


def recompute_aperture(df, threshold):
    """Recompute confidence-aware aperture signals from preserved columns.

    Returns a DataFrame aligned to df.index with:
      n_valid, aperture_conf, aperture_rel, thumb_index
    """
    masked = masked_distances(df, threshold)
    n_valid = masked.notna().sum(axis=1).to_numpy()
    enough = n_valid >= MIN_VALID_FINGERS

    # Absolute mean over confident fingers (composition-biased; kept for comparison).
    aperture_conf = masked.mean(axis=1).where(enough)

    # Relative: each finger divided by its own median over confident frames per clip/hand.
    ref = masked.groupby([df["clip_id"], df["hand"]]).transform("median")
    relative = (masked / ref).replace([np.inf, -np.inf], np.nan)
    aperture_rel = relative.mean(axis=1).where(enough)

    return pd.DataFrame(
        {
            "n_valid": n_valid,
            "aperture_conf": aperture_conf,
            "aperture_rel": aperture_rel,
            "thumb_index": masked["index"],
        },
        index=df.index,
    )


def coverage_table(df, rec):
    """Fraction of rows with a valid value, overall and per hand."""
    rows = {}
    groups = {"overall": np.ones(len(df), dtype=bool)}
    for hand in sorted(df["hand"].unique()):
        groups[hand] = (df["hand"] == hand).to_numpy()

    for name, mask in groups.items():
        sub = rec[mask]
        rows[name] = {
            "aperture_conf": sub["aperture_conf"].notna().mean(),
            "finger_aperture_rel": sub["aperture_rel"].notna().mean(),
            "thumb_index_aperture": sub["thumb_index"].notna().mean(),
        }
    return pd.DataFrame(rows).T


def n_valid_distribution(df, rec):
    """Distribution of n_valid_aperture_fingers, overall and per hand."""
    out = {"overall": rec["n_valid"].value_counts(normalize=True)}
    for hand in sorted(df["hand"].unique()):
        out[hand] = rec.loc[df["hand"] == hand, "n_valid"].value_counts(normalize=True)
    table = pd.DataFrame(out).T.reindex(columns=range(len(FINGERS) + 1)).fillna(0.0)
    table.columns = [f"n={c}" for c in table.columns]
    return table


def per_clip_coverage(df, rec):
    """Median and spread of per-clip coverage, so long clips do not dominate the picture."""
    flags = pd.DataFrame(
        {
            "clip_id": df["clip_id"].to_numpy(),
            "aperture_conf": rec["aperture_conf"].notna().to_numpy(),
            "finger_aperture_rel": rec["aperture_rel"].notna().to_numpy(),
            "thumb_index_aperture": rec["thumb_index"].notna().to_numpy(),
        }
    )
    per_clip = flags.groupby("clip_id").mean()
    return per_clip.describe(percentiles=[0.25, 0.5, 0.75]).loc[
        ["min", "25%", "50%", "75%", "max"]
    ]


def check_against_stored(df, rec):
    """At the extractor's threshold, the recomputation should reproduce the stored columns."""
    needed = ["n_valid_aperture_fingers", "finger_aperture_conf_norm",
              "finger_aperture_rel", "thumb_index_aperture_conf_norm"]
    if not all(c in df.columns for c in needed):
        print("  (stored confidence-aware columns not found; skipping consistency check)")
        return

    def same(a, b):
        return bool(np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True, atol=1e-9))

    print(f"  n_valid matches stored:        {bool((rec['n_valid'] == df['n_valid_aperture_fingers']).all())}")
    print(f"  aperture_conf matches stored:  {same(rec['aperture_conf'], df['finger_aperture_conf_norm'])}")
    print(f"  aperture_rel matches stored:   {same(rec['aperture_rel'], df['finger_aperture_rel'])}")
    print(f"  thumb_index matches stored:    {same(rec['thumb_index'], df['thumb_index_aperture_conf_norm'])}")


# ----------------------------------------------------------------------
# Reference-median support
# ----------------------------------------------------------------------
def reference_support(df, threshold, min_obs=MIN_REF_OBS):
    """Confidence-qualified observation count per clip x hand x finger.

    These counts are exactly what each finger's reference median (the divisor in
    finger_aperture_rel) is computed from. Fewer than `min_obs` -> flagged as unstable.
    A finger with zero observations gets no reference and simply drops out of the
    relative aperture for that clip/hand.
    """
    masked = masked_distances(df, threshold)
    counts = masked.notna().groupby([df["clip_id"], df["hand"]]).sum()
    long = (
        counts.stack()
        .rename("n_valid_obs")
        .reset_index()
        .rename(columns={"level_2": "finger"})
    )
    long["threshold"] = threshold
    long["flagged"] = long["n_valid_obs"] < min_obs
    long["zero_obs"] = long["n_valid_obs"] == 0
    return long


def reference_support_summary(support):
    """Per hand x finger: how many clip/hand reference medians are under-supported."""
    grouped = support.groupby(["hand", "finger"])
    out = pd.DataFrame(
        {
            "clip_hands": grouped.size(),
            "flagged_<min": grouped["flagged"].sum(),
            "zero_obs": grouped["zero_obs"].sum(),
            "min_obs": grouped["n_valid_obs"].min(),
            "median_obs": grouped["n_valid_obs"].median(),
        }
    )
    out["flagged_frac"] = out["flagged_<min"] / out["clip_hands"]
    # keep the table in anatomical order rather than alphabetical
    order = [(h, f) for h in sorted(support["hand"].unique()) for f in FINGERS]
    return out.reindex(order)


def relative_aperture_exposure(df, threshold, min_obs=MIN_REF_OBS):
    """Fraction of frames with a finger_aperture_rel value that use >= 1 under-supported reference."""
    masked = masked_distances(df, threshold)
    valid = masked.notna()
    group_counts = valid.groupby([df["clip_id"], df["hand"]]).transform("sum")
    under = group_counts < min_obs

    n_valid = valid.sum(axis=1).to_numpy()
    has_rel = n_valid >= MIN_VALID_FINGERS
    uses_weak = (valid & under).any(axis=1).to_numpy()

    rows = {}
    groups = {"overall": np.ones(len(df), dtype=bool)}
    for hand in sorted(df["hand"].unique()):
        groups[hand] = (df["hand"] == hand).to_numpy()
    for name, mask in groups.items():
        denom = (has_rel & mask).sum()
        rows[name] = {
            "frames_with_rel": int(denom),
            "frames_using_weak_ref": int((has_rel & mask & uses_weak).sum()),
            "frac_using_weak_ref": (has_rel & mask & uses_weak).sum() / denom if denom else np.nan,
        }
    return pd.DataFrame(rows).T


def plot_aperture_validation(sample, rec_sample, threshold, path):
    """Raw, confidence-aware, relative, thumb-index aperture and valid-finger count for one clip."""
    fig, axes = plt.subplots(5, 1, figsize=(14, 13), sharex=True)

    for hand in sorted(sample["hand"].unique()):
        mask = (sample["hand"] == hand).to_numpy()
        t = sample.loc[mask, "timestamp_s"].to_numpy()
        order = np.argsort(t)
        t = t[order]
        rec = rec_sample[mask].iloc[order]
        raw = sample.loc[mask, "finger_aperture_norm"].to_numpy()[order]
        color = HAND_COLORS.get(hand)

        axes[0].plot(t, raw, color=color, lw=1.0, label=hand)
        # Markers as well as lines: sparse coverage would otherwise be invisible.
        axes[1].plot(t, rec["aperture_conf"], color=color, lw=0.8, marker=".", ms=3, label=hand)
        axes[2].plot(t, rec["aperture_rel"], color=color, lw=0.8, marker=".", ms=3, label=hand)
        axes[3].plot(t, rec["thumb_index"], color=color, lw=0.8, marker=".", ms=3, label=hand)
        axes[4].step(t, rec["n_valid"], where="post", color=color, lw=1.0, label=hand)

    axes[0].set_ylabel("Raw aperture\n(unweighted, norm.)")
    axes[1].set_ylabel("Conf-aware aperture\n(absolute)")
    axes[2].set_ylabel("Relative aperture\n(per-finger median = 1)")
    axes[3].set_ylabel("Thumb-index\naperture (norm.)")
    axes[4].set_ylabel("Valid fingers")
    axes[4].set_yticks(range(len(FINGERS) + 1))
    axes[4].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    fig.suptitle(
        f"Aperture validation: {CLIP_ID}   (confidence threshold = {threshold}, "
        f"min valid fingers = {MIN_VALID_FINGERS})"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    df = pd.read_parquet(SIGNALS).reset_index(drop=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("GLOBAL DISTRIBUTIONS")
    print("====================")

    columns = [
        "palm_width_m",
        "finger_aperture_norm",
        "hand_root_speed_m_s",
        "hand_root_acceleration_m_s2",
    ]

    print(df[columns].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]))

    print("\nPER-CLIP SPEED OUTLIERS")
    print("======================")

    print(
        df.groupby("clip_id")["hand_root_speed_m_s"]
        .agg(
            median="median",
            p95=lambda x: x.quantile(0.95),
            maximum="max",
        )
        .sort_values("maximum", ascending=False)
        .head(10)
    )

    # ------------------------------------------------------------------
    # Threshold sensitivity: recomputed from preserved confidence columns.
    # ------------------------------------------------------------------
    required = (
        ["thumb_confidence", "clip_id", "hand", "finger_aperture_norm", "timestamp_s"]
        + [f"{f}_tip_confidence" for f in FINGERS]
        + [f"thumb_{f}_distance_norm" for f in FINGERS]
    )
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for threshold validation: {missing}")

    sample = df[df["clip_id"] == CLIP_ID].copy()
    if sample.empty:
        raise ValueError(f"Clip not found: {CLIP_ID}")

    print("\n\nAPERTURE THRESHOLD SENSITIVITY")
    print("==============================")
    print(f"Rows: {len(df)} | clips: {df['clip_id'].nunique()} | "
          f"min valid fingers: {MIN_VALID_FINGERS}")

    summary_rows = []

    for threshold in THRESHOLDS:
        rec = recompute_aperture(df, threshold)

        print(f"\n--- threshold = {threshold} ---")

        print("\n1/3. Valid coverage (fraction of frames with a value), overall and per hand")
        cov = coverage_table(df, rec)
        print(cov.round(3).to_string())

        print("\n2. Distribution of n_valid_aperture_fingers")
        print(n_valid_distribution(df, rec).round(3).to_string())

        print("\nPer-clip coverage spread (each clip weighted equally)")
        print(per_clip_coverage(df, rec).round(3).to_string())

        if np.isclose(threshold, EXTRACTOR_THRESHOLD):
            print(f"\nConsistency check vs stored columns (extractor threshold {EXTRACTOR_THRESHOLD}):")
            check_against_stored(df, rec)

        for scope, row in cov.iterrows():
            summary_rows.append({"threshold": threshold, "scope": scope, **row.to_dict()})

        plot_path = OUTPUT / f"interaction_aperture_thr{threshold}.png"
        plot_aperture_validation(sample, rec.loc[sample.index], threshold, plot_path)
        print("\nSaved:", plot_path)

    summary = pd.DataFrame(summary_rows)
    print("\n\nCOVERAGE SUMMARY ACROSS THRESHOLDS")
    print("==================================")
    print(
        summary.pivot(index="scope", columns="threshold",
                      values=["aperture_conf", "finger_aperture_rel", "thumb_index_aperture"])
        .round(3)
        .to_string()
    )
    summary.to_csv(OUTPUT / "aperture_threshold_coverage.csv", index=False)

    # ------------------------------------------------------------------
    # Reference-median support for finger_aperture_rel.
    # ------------------------------------------------------------------
    print("\n\nREFERENCE-MEDIAN SUPPORT (finger_aperture_rel)")
    print("==============================================")
    print(f"Observation = confidence-qualified thumb-fingertip distance used for a finger's "
          f"per-clip/hand median. Flag: fewer than {MIN_REF_OBS} observations.")

    support_frames = []

    for threshold in REF_THRESHOLDS:
        support = reference_support(df, threshold)
        support_frames.append(support)

        print(f"\n--- threshold = {threshold} ---")

        print("\nPer hand x finger (clip/hand reference medians)")
        print(reference_support_summary(support).round(3).to_string())

        flagged_by_clip = (
            support.groupby(["clip_id", "hand"])["flagged"].sum()
            .rename("n_fingers_flagged")
            .reset_index()
        )
        print("\nClip/hand combinations by number of under-supported fingers (of 4)")
        print(
            flagged_by_clip.groupby(["hand", "n_fingers_flagged"]).size()
            .unstack(fill_value=0)
            .to_string()
        )

        worst = flagged_by_clip.sort_values("n_fingers_flagged", ascending=False).head(10)
        print("\nClip/hand combinations with the most under-supported fingers")
        print(worst.to_string(index=False))

        print("\nFrames with a relative-aperture value that depend on >= 1 under-supported reference")
        print(relative_aperture_exposure(df, threshold).round(3).to_string())

    pd.concat(support_frames, ignore_index=True).to_csv(
        OUTPUT / "aperture_reference_support.csv", index=False
    )
    print("\nSaved:", OUTPUT / "aperture_reference_support.csv")

    # ------------------------------------------------------------------
    # Existing sample plot: raw aperture, speed, acceleration.
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    for hand, group in sample.groupby("hand"):
        group = group.sort_values("timestamp_s")

        axes[0].plot(
            group["timestamp_s"],
            group["finger_aperture_norm"],
            label=hand,
        )

        axes[1].plot(
            group["timestamp_s"],
            group["hand_root_speed_m_s"],
            label=hand,
        )

        axes[2].plot(
            group["timestamp_s"],
            group["hand_root_acceleration_m_s2"],
            label=hand,
        )

    axes[0].set_ylabel("Normalized aperture")
    axes[1].set_ylabel("Hand-root speed (m/s)")
    axes[2].set_ylabel("Hand-root acceleration (m/s²)")
    axes[2].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle(f"Interaction signal validation: {CLIP_ID}")
    fig.tight_layout()

    path = OUTPUT / "interaction_signals_sample.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)

    print("\nSaved:", path)


if __name__ == "__main__":
    main()
