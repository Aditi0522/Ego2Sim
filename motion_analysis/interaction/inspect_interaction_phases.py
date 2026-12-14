"""Per-demo phase table, consistency checks and timeline plots.

Run segment_interaction_phases.py first. Usage:
    python motion_analysis/interaction/inspect_interaction_phases.py CLIP_ID [CLIP_ID ...]
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from segment_interaction_phases import APPROACH_MAX_S, MAX_STATE_HOLD_FRAMES, OUTPUT

DEFAULT_CLIPS = ["arrange_topple_dominoes/0", "basic_pick_place/15"]
COLORS = {
    "approach_candidate": "#4C9BE8",
    "grasp_candidate": "#E8833A",
    "transfer_candidate": "#3BA55D",
    "release_candidate": "#B455B6",
    "motion_unclassified": "#9A9A9A",
    "unknown": "#E4E4E4",
}
PHASES = list(COLORS)[:4]
NOTE = "Phase candidates only, not ground truth. Proximity is not proof of contact."


def runs(group):
    """Yield consecutive same-phase pieces; a frame gap starts a new one."""
    new = group["phase"].ne(group["phase"].shift()) | group["frame_idx"].diff().ne(1)
    for _, part in group.groupby(new.cumsum()):
        yield part


def per_demo_table(frames):
    rows = []
    for (clip_id, hand), group in frames.groupby(["clip_id", "hand"], sort=False):
        group = group.sort_values("frame_idx")
        found = [p for p in runs(group) if p["phase"].iloc[0] in PHASES]
        names = [p["phase"].iloc[0] for p in found]
        rows.append({
            "clip_id": clip_id,
            "hand": hand,
            "aperture_frame_share": round(float(group["aperture_valid"].mean()), 3),
            **{f"{p}_segments": names.count(p) for p in PHASES},
            "sequence": " > ".join(
                f"{p['phase'].iloc[0].replace('_candidate', '')} "
                f"[{p['timestamp_s'].iloc[0]:.2f}-{p['timestamp_s'].iloc[-1]:.2f}s]"
                for p in found
            ) or "no phase candidates",
            "note": NOTE,
        })
    return pd.DataFrame(rows)


def consistency_checks(frames):
    """Count rule violations. These test the state machine, NOT accuracy."""
    bridged = frames["phase_evidence"].eq("bridged_short_evidence_gap")
    phase = frames["phase"]
    result = {
        "grasp frames without sustained closed+slow": int(
            (phase.eq("grasp_candidate") & ~bridged & ~frames["grasp_sustained"]).sum()),
        "transfer frames without sustained motion": int(
            (phase.eq("transfer_candidate") & ~bridged & ~frames["motion_sustained"]).sum()),
        "release frames without sustained open hand": int(
            (phase.eq("release_candidate") & ~frames["open_sustained"]).sum()),
        "grasp/transfer/release without usable aperture": int(
            (phase.isin(PHASES[1:]) & ~frames["aperture_valid"]).sum()),
    }
    orphan_release = orphan_approach = 0
    for _, group in frames.groupby(["clip_id", "hand"], sort=False):
        group = group.sort_values("frame_idx")
        idx = group["frame_idx"].to_numpy()
        t = group["timestamp_s"].to_numpy()
        p = group["phase"].to_numpy()
        held = idx[np.isin(p, ["grasp_candidate", "transfer_candidate"])]
        grasp_t = t[p == "grasp_candidate"]
        for part in runs(group):
            name = part["phase"].iloc[0]
            if name == "release_candidate":
                start = part["frame_idx"].iloc[0]
                orphan_release += not np.any(
                    (held < start) & (held >= start - MAX_STATE_HOLD_FRAMES))
            elif name == "approach_candidate":
                gap = grasp_t - part["timestamp_s"].iloc[0]
                orphan_approach += not np.any((gap > 0) & (gap <= APPROACH_MAX_S))
    result["release segments with no recent grasp/transfer"] = int(orphan_release)
    result["approach segments with no upcoming grasp"] = int(orphan_approach)
    return result


def plot_clip(frames, clip_id, path):
    clip = frames[frames["clip_id"] == clip_id]
    hands = sorted(clip["hand"].unique())
    fig, axes = plt.subplots(
        3 * len(hands), 1, figsize=(14, 4.6 * len(hands)), sharex=True,
        gridspec_kw={"height_ratios": [2, 2, 0.7] * len(hands)}, squeeze=False,
    )
    axes = axes[:, 0]

    for k, hand in enumerate(hands):
        group = clip[clip["hand"] == hand].sort_values("frame_idx")
        ax_a, ax_s, ax_p = axes[3 * k:3 * k + 3]
        # Reindex on the true frame grid so missing frames show as breaks in the lines.
        grid = group.set_index("frame_idx").reindex(
            range(group["frame_idx"].min(), group["frame_idx"].max() + 1))
        dt = float(group["timestamp_s"].diff().median())
        t = grid["timestamp_s"].interpolate()

        for ax, column, prefix, label in (
            (ax_a, "aperture_rel_smooth", "aperture", "aperture (rel)"),
            (ax_s, "hand_root_speed_smooth_m_s", "speed", "wrist m/s"),
        ):
            ax.plot(t, grid[column], color="black", lw=0.9)
            for side, style in (("low", "--"), ("high", ":")):
                value = group[f"threshold_{prefix}_{side}"].iloc[0]
                if np.isfinite(value):
                    ax.axhline(value, color="crimson", ls=style, lw=0.8, label=f"{side} threshold")
            ax.set_ylabel(f"{hand}\n{label}")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="upper right", fontsize=7)

        if not group["aperture_valid"].any():
            ax_a.text(0.5, 0.5, "no usable aperture: grasp/release not inferred",
                      transform=ax_a.transAxes, ha="center", va="center", color="crimson")

        for part in runs(group):
            start = part["timestamp_s"].iloc[0]
            width = part["timestamp_s"].iloc[-1] - start + dt
            ax_p.broken_barh([(start, width)], (0, 1), facecolors=COLORS[part["phase"].iloc[0]])
        ax_p.set_yticks([])
        ax_p.set_ylabel(f"{hand}\nphase")

    axes[-1].set_xlabel("time (s)")
    fig.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()],
        labels=list(COLORS), loc="lower center", ncol=6, fontsize=8,
    )
    fig.suptitle(f"{clip_id}\n{NOTE}")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    frames = pd.read_parquet(OUTPUT / "phase_frames.parquet")

    table_path = OUTPUT / "phase_per_demo.csv"
    per_demo_table(frames).to_csv(table_path, index=False)

    print("CONSISTENCY CHECKS (violations; all should be 0)")
    for name, count in consistency_checks(frames).items():
        print(f"  {count:6d}  {name}")

    plot_dir = OUTPUT / "timelines"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for clip_id in sys.argv[1:] or DEFAULT_CLIPS:
        if not (frames["clip_id"] == clip_id).any():
            print(f"Clip not found: {clip_id}")
            continue
        path = plot_dir / f"{clip_id.replace('/', '__')}.png"
        plot_clip(frames, clip_id, path)
        print("Saved:", path)

    print("Saved:", table_path)
    print(NOTE)


if __name__ == "__main__":
    main()
