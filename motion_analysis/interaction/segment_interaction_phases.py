"""Interaction phase-candidate segmentation (exploratory baseline).

Per clip and hand, labels each frame as one of:
    approach_candidate   movement before a detected grasp candidate (within APPROACH_MAX_S)
    grasp_candidate      sustained closed hand with slow wrist
    transfer_candidate   sustained wrist movement after a grasp candidate
    release_candidate    sustained open hand after a grasp/transfer candidate
    motion_unclassified  the wrist moves, but the evidence does not support a phase
    unknown              insufficient evidence for any defensible phase

These are PHASE CANDIDATES, not ground-truth phases. The only inputs are hand-shape
(thumb-to-fingertip distances) and wrist speed from the ARKit reference. There are no
object positions, so a closed hand near an object is NOT proof of contact, and wrist
movement while the hand is closed is NOT proof that an object is being carried.

Missing measurements stay explicit: no aperture -> no grasp/release inference,
only 'motion_unclassified' or 'unknown'. Thresholds are exploratory and unvalidated.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


SIGNALS = Path(
    "motion_analysis/output/interaction/interaction_signals.parquet"
)

OUTPUT = Path("motion_analysis/output/interaction/segmentation")

CLIPS = None  # None = process all clips; or provide a list of clip IDs.

# --- aperture construction (mirrors the extractor / validation script) ----
CONFIDENCE_THRESHOLD = 0.3
MIN_VALID_FINGERS = 2
MIN_REF_OBS = 10            # fingers with fewer qualified observations are dropped from the
                            # relative aperture (their per-clip median is not trustworthy)
FINGERS = ["index", "middle", "ring", "little"]

# --- smoothing -------------------------------------------------------------
APERTURE_SMOOTH_WINDOW = 5          # frames, centered rolling median on the true frame grid
APERTURE_SMOOTH_MIN_PERIODS = 3     # never fills frames that had no measurement

# --- thresholds (EXPLORATORY, not calibrated) ----------------------------------
APERTURE_LOW_QUANTILE = 0.30
APERTURE_HIGH_QUANTILE = 0.70
SPEED_LOW_QUANTILE = 0.35
SPEED_HIGH_QUANTILE = 0.65

# Quantiles alone always label ~30% of any clip "closed", even if the hand never moves.
# These absolute guards stop that. All four are guesses to be calibrated.
MIN_APERTURE_SEPARATION = 0.15      # min (q70 - q30) of relative aperture to trust a closed/open split
SLOW_SPEED_CEILING = 0.05           # m/s: "slow" never exceeds this
MOVING_SPEED_FLOOR = 0.10           # m/s: "moving" is never below this

MIN_APERTURE_OBSERVATIONS = 30      # frames needed to estimate aperture thresholds
MIN_SPEED_OBSERVATIONS = 30

# --- temporal logic -------------------------------------------------------------
MIN_SUSTAINED_FRAMES = 5            # consecutive frames (no frame gaps); 5 because smoothing
                                    # correlates neighbouring frames
MAX_STATE_HOLD_FRAMES = 30          # a grasp/transfer context is forgotten this many frames after its
                                    # last supporting frame, whatever the reason (~1 s at 30 fps)
MAX_EVIDENCE_GAP_FRAMES = 15        # ...or after more than this many frames that HAD aperture but
                                    # supported neither grasp nor transfer
MAX_BRIDGE_GAP_FRAMES = 5           # same-phase flicker this short is filled in; longer gaps are not
APPROACH_MAX_S = 3.0                # movement more than this long before the next grasp
                                    # candidate is not called "approach"

LIMITATIONS = [
    "Outputs are phase CANDIDATES, not ground-truth phases.",
    "Proximity is not proof of contact. No object positions are used, so neither proximity nor contact "
    "is measured here.",
    "Wrist motion while the hand is closed is not proof that an object is being carried.",
    "Aperture is thumb-to-fingertip distance from ARKit hand tracking; fingertip confidence is low for "
    "middle/ring/little fingers, so coverage varies by clip and hand.",
    "Thresholds are exploratory per-clip/hand quantiles with absolute guards, not calibrated.",
    "Wrist speed is in ARKit world coordinates.",
    "Evidence flags use look-ahead within a sequence (offline analysis only, not causal).",
]


# ---------------------------------------------------------------------------
# Signal construction
# ---------------------------------------------------------------------------
def smooth_median(frame_idx, values, window=APERTURE_SMOOTH_WINDOW,
                  min_periods=APERTURE_SMOOTH_MIN_PERIODS):
    """Centered rolling median on the true frame grid; never creates values where none were measured."""
    series = pd.Series(values, index=frame_idx)
    full = np.arange(frame_idx.min(), frame_idx.max() + 1)
    smoothed = (
    series.reindex(full)
    .rolling(window, center=True, min_periods=min_periods)
    .median()
    .reindex(frame_idx)
    .to_numpy(copy=True)
    )
    smoothed[~np.isfinite(values)] = np.nan
    return smoothed


def recompute_aperture(group):
    """Recompute confidence-aware aperture signals for one clip and hand."""
    thumb_ok = (
        group["thumb_confidence"].to_numpy(dtype=float)
        >= CONFIDENCE_THRESHOLD
    )

    masked = {}

    for finger in FINGERS:
        distance = group[f"thumb_{finger}_distance_norm"].to_numpy(dtype=float)
        tip_ok = (
            group[f"{finger}_tip_confidence"].to_numpy(dtype=float)
            >= CONFIDENCE_THRESHOLD
        )
        valid = np.isfinite(distance) & thumb_ok & tip_ok
        masked[finger] = np.where(valid, distance, np.nan)

    masked = pd.DataFrame(masked, index=group.index)

    # Drop fingers whose reference median would rest on too few observations.
    support = masked.notna().sum(axis=0)
    for finger in FINGERS:
        if support[finger] < MIN_REF_OBS:
            masked[finger] = np.nan

    n_valid = masked.notna().sum(axis=1)
    enough = n_valid >= MIN_VALID_FINGERS

    reference = masked.median(axis=0)
    relative = masked.divide(reference, axis=1)
    relative = relative.replace([np.inf, -np.inf], np.nan)

    aperture_rel = relative.mean(axis=1).where(enough)

    return pd.DataFrame(
        {
            "n_valid_fingers": n_valid,
            "aperture_rel": aperture_rel,
        },
        index=group.index,
    ), int((support >= MIN_REF_OBS).sum())


def sustained_runs(mask, frame_idx, min_len=MIN_SUSTAINED_FRAMES):
    """Mark every frame belonging to a run of >= min_len consecutive frames where mask is True.

    Runs never bridge frame gaps or missing values. The whole run is marked (including its
    first frames), so phase onsets are not delayed.
    """
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(len(mask), dtype=bool)
    n = len(mask)
    i = 0

    while i < n:
        if not mask[i]:
            i += 1
            continue

        j = i
        while j + 1 < n and mask[j + 1] and frame_idx[j + 1] - frame_idx[j] == 1:
            j += 1

        if j - i + 1 >= min_len:
            out[i:j + 1] = True

        i = j + 1

    return out


def get_thresholds(aperture, speed):
    """Exploratory per-clip/hand thresholds, with an explicit reason when unavailable."""
    result = {
        "aperture_obs": 0,
        "aperture_available": False,
        "aperture_reason": "",
        "aperture_low": np.nan,
        "aperture_high": np.nan,
        "aperture_separation": np.nan,
        "speed_obs": 0,
        "speed_available": False,
        "speed_reason": "",
        "speed_low": np.nan,
        "speed_high": np.nan,
    }

    a = aperture[np.isfinite(aperture)]
    result["aperture_obs"] = int(len(a))

    if len(a) < MIN_APERTURE_OBSERVATIONS:
        result["aperture_reason"] = "too_few_observations"
    else:
        low = float(np.quantile(a, APERTURE_LOW_QUANTILE))
        high = float(np.quantile(a, APERTURE_HIGH_QUANTILE))
        result["aperture_low"], result["aperture_high"] = low, high
        result["aperture_separation"] = high - low

        if not (np.isfinite(low) and np.isfinite(high)) or high - low < MIN_APERTURE_SEPARATION:
            result["aperture_reason"] = "insufficient_dynamic_range"
        else:
            result["aperture_available"] = True
            result["aperture_reason"] = "ok"

    s = speed[np.isfinite(speed)]
    result["speed_obs"] = int(len(s))

    if len(s) < MIN_SPEED_OBSERVATIONS:
        result["speed_reason"] = "too_few_observations"
    else:
        result["speed_low"] = float(min(np.quantile(s, SPEED_LOW_QUANTILE), SLOW_SPEED_CEILING))
        result["speed_high"] = float(max(np.quantile(s, SPEED_HIGH_QUANTILE), MOVING_SPEED_FLOOR))
        result["speed_available"] = True
        result["speed_reason"] = "ok"

    return result


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------
def segment_hand(group):
    """Assign conservative phase candidates to one clip/hand. Returns (frames, status)."""
    group = (
        group.sort_values("frame_idx")
        .drop_duplicates("frame_idx")
        .copy()
        .reset_index(drop=True)
    )

    rec, n_supported_fingers = recompute_aperture(group)
    group = group.join(rec)

    frame_idx = group["frame_idx"].to_numpy()
    timestamps = group["timestamp_s"].to_numpy(dtype=float)

    aperture_raw = group["aperture_rel"].to_numpy(dtype=float)
    aperture = smooth_median(frame_idx, aperture_raw)
    group["aperture_rel_smooth"] = aperture

    speed = group["hand_root_speed_smooth_m_s"].to_numpy(dtype=float)

    thresholds = get_thresholds(aperture, speed)

    ap_finite = np.isfinite(aperture)
    ap_usable = ap_finite & thresholds["aperture_available"]
    speed_valid = np.isfinite(speed)

    n = len(group)

    if thresholds["aperture_available"]:
        closed = ap_usable & (aperture <= thresholds["aperture_low"])
        opened = ap_usable & (aperture >= thresholds["aperture_high"])
    else:
        closed = np.zeros(n, dtype=bool)
        opened = np.zeros(n, dtype=bool)

    if thresholds["speed_available"]:
        slow = speed_valid & (speed <= thresholds["speed_low"])
        moving = speed_valid & (speed >= thresholds["speed_high"])
    else:
        slow = np.zeros(n, dtype=bool)
        moving = np.zeros(n, dtype=bool)

    G = sustained_runs(closed & slow, frame_idx)    # grasp evidence
    M = sustained_runs(moving, frame_idx)           # transfer / movement evidence
    O = sustained_runs(opened, frame_idx)           # release evidence

    phases, evidence = [], []
    state = "start"
    last_support = 0        # frame_idx of the latest frame that supported grasp/transfer
    unsupported = 0         # frames with aperture but no support since then
    release_evidence = "release_state_continues"

    for i in range(n):
        # A frame gap breaks continuity: drop the state.
        if i > 0 and frame_idx[i] - frame_idx[i - 1] != 1:
            state = "start"

        # Forget an old grasp/transfer so that much later evidence is not linked to it.
        if state in ("grasp", "transfer") and (
            frame_idx[i] - last_support > MAX_STATE_HOLD_FRAMES
            or unsupported > MAX_EVIDENCE_GAP_FRAMES
        ):
            state = "start"

        if not ap_usable[i]:
            # No usable aperture: never infer grasp or release.
            if state == "release":
                state = "start"     # release cannot be resumed without open-hand evidence
            if M[i]:
                phases.append("motion_unclassified")
                evidence.append("speed_only_no_aperture")
            else:
                phases.append("unknown")
                evidence.append(
                    "aperture_missing" if not ap_finite[i]
                    else f"aperture_unusable_{thresholds['aperture_reason']}"
                )
            continue

        # Release only lasts while open-hand evidence holds.
        if state == "release" and not O[i]:
            state = "start"

        in_context = state in ("grasp", "transfer")

        if state == "release":
            phases.append("release_candidate")
            evidence.append(release_evidence)

        elif in_context and O[i]:
            release_evidence = (
                "aperture_expansion_after_transfer" if state == "transfer"
                else "aperture_expansion_without_transfer"
            )
            state = "release"
            phases.append("release_candidate")
            evidence.append(release_evidence)

        elif in_context and M[i]:
            state, last_support, unsupported = "transfer", frame_idx[i], 0
            phases.append("transfer_candidate")
            evidence.append("sustained_wrist_motion_after_grasp")

        elif G[i]:
            state, last_support, unsupported = "grasp", frame_idx[i], 0
            phases.append("grasp_candidate")
            evidence.append("sustained_closed_hand_and_slow_wrist")

        elif in_context:
            # Remember the context, but do NOT label this frame as a phase.
            unsupported += 1
            phases.append("unknown")
            evidence.append(f"no_current_evidence_after_{state}")

        elif M[i] and not closed[i]:
            phases.append("approach_candidate")
            evidence.append("movement_with_non_closed_hand")

        elif M[i]:
            phases.append("motion_unclassified")
            evidence.append("moving_with_closed_hand_no_grasp_evidence")

        else:
            phases.append("unknown")
            evidence.append("no_sustained_phase_evidence")

    phases = np.array(phases, dtype=object)
    evidence = np.array(evidence, dtype=object)

    # Fill very short flicker inside one grasp/transfer. Never bridges missing
    # aperture or frame gaps, and never extends the END of a phase.
    i = 1
    while i < n:
        before = phases[i - 1]
        if before not in ("grasp_candidate", "transfer_candidate") or phases[i] == before:
            i += 1
            continue
        j = i
        while j < n and phases[j] == "unknown":
            j += 1
        if (
            i < j < n
            and phases[j] == before
            and j - i <= MAX_BRIDGE_GAP_FRAMES
            and ap_usable[i:j].all()
            and np.all(np.diff(frame_idx[i - 1:j + 1]) == 1)
        ):
            phases[i:j] = before
            evidence[i:j] = "bridged_short_evidence_gap"
        i = max(j, i + 1)

    # "Approach" means movement BEFORE a grasp candidate, so it can only be assigned retrospectively.
    is_grasp = phases == "grasp_candidate"
    onset_idx = np.flatnonzero(is_grasp & ~np.r_[False, is_grasp[:-1]])
    onset_t = timestamps[onset_idx]

    for i in np.flatnonzero(phases == "approach_candidate"):
        k = np.searchsorted(onset_t, timestamps[i], side="right")
        if k >= len(onset_t) or onset_t[k] - timestamps[i] > APPROACH_MAX_S:
            phases[i] = "motion_unclassified"
            evidence[i] = "movement_without_grasp_candidate_within_window"
        else:
            evidence[i] = "movement_before_grasp_candidate"

    group["phase"] = phases
    group["phase_evidence"] = evidence

    group["aperture_valid"] = ap_usable
    group["speed_valid"] = speed_valid
    group["closed_evidence"] = closed
    group["open_evidence"] = opened
    group["moving_evidence"] = moving
    group["slow_evidence"] = slow
    group["grasp_sustained"] = G
    group["motion_sustained"] = M
    group["open_sustained"] = O

    status = {
        "clip_id": group["clip_id"].iloc[0],
        "task": group["task"].iloc[0],
        "hand": group["hand"].iloc[0],
        "frames": n,
        "supported_fingers": n_supported_fingers,
        "aperture_frame_share": float(ap_usable.mean()),
        **thresholds,
    }

    for name in ("aperture_low", "aperture_high", "speed_low", "speed_high"):
        group[f"threshold_{name}"] = thresholds[name]

    return group, status


def make_segments(frame_results):
    """Collapse consecutive same-phase frames into segment records."""
    records = []

    for (clip_id, hand), group in frame_results.groupby(
        ["clip_id", "hand"],
        sort=False,
    ):
        group = group.sort_values("frame_idx").reset_index(drop=True)

        # A frame gap always starts a new segment.
        new_segment = (
            group["phase"].ne(group["phase"].shift())
            | group["frame_idx"].diff().ne(1)
        )

        group["segment_id"] = new_segment.cumsum()

        for segment_id, part in group.groupby("segment_id"):
            records.append(
                {
                    "clip_id": clip_id,
                    "task": part["task"].iloc[0],
                    "hand": hand,
                    "segment_id": int(segment_id),
                    "phase": part["phase"].iloc[0],
                    "evidence": ";".join(sorted(part["phase_evidence"].unique())),
                    "start_frame": int(part["frame_idx"].iloc[0]),
                    "end_frame": int(part["frame_idx"].iloc[-1]),
                    "start_time_s": float(part["timestamp_s"].iloc[0]),
                    "end_time_s": float(part["timestamp_s"].iloc[-1]),
                    "duration_s": float(
                        part["timestamp_s"].iloc[-1]
                        - part["timestamp_s"].iloc[0]
                    ),
                    "num_frames": len(part),
                    "aperture_valid_frac": float(part["aperture_valid"].mean()),
                    "mean_aperture_rel": part["aperture_rel_smooth"].mean(),
                    "mean_speed_m_s": part["hand_root_speed_smooth_m_s"].mean(),
                    "mean_valid_fingers": part["n_valid_fingers"].mean(),
                }
            )

    return pd.DataFrame(records)


def run_config():
    return {
        "inputs": str(SIGNALS),
        "parameters": {
            "CONFIDENCE_THRESHOLD": CONFIDENCE_THRESHOLD,
            "MIN_VALID_FINGERS": MIN_VALID_FINGERS,
            "MIN_REF_OBS": MIN_REF_OBS,
            "APERTURE_SMOOTH_WINDOW": APERTURE_SMOOTH_WINDOW,
            "APERTURE_LOW_QUANTILE": APERTURE_LOW_QUANTILE,
            "APERTURE_HIGH_QUANTILE": APERTURE_HIGH_QUANTILE,
            "SPEED_LOW_QUANTILE": SPEED_LOW_QUANTILE,
            "SPEED_HIGH_QUANTILE": SPEED_HIGH_QUANTILE,
            "MIN_APERTURE_SEPARATION": MIN_APERTURE_SEPARATION,
            "SLOW_SPEED_CEILING": SLOW_SPEED_CEILING,
            "MOVING_SPEED_FLOOR": MOVING_SPEED_FLOOR,
            "MIN_APERTURE_OBSERVATIONS": MIN_APERTURE_OBSERVATIONS,
            "MIN_SPEED_OBSERVATIONS": MIN_SPEED_OBSERVATIONS,
            "MIN_SUSTAINED_FRAMES": MIN_SUSTAINED_FRAMES,
            "MAX_STATE_HOLD_FRAMES": MAX_STATE_HOLD_FRAMES,
            "MAX_EVIDENCE_GAP_FRAMES": MAX_EVIDENCE_GAP_FRAMES,
            "MAX_BRIDGE_GAP_FRAMES": MAX_BRIDGE_GAP_FRAMES,
            "APPROACH_MAX_S": APPROACH_MAX_S,
        },
        "limitations": LIMITATIONS,
    }


def main():
    df = pd.read_parquet(SIGNALS)

    if CLIPS is not None:
        df = df[df["clip_id"].isin(CLIPS)].copy()

    required = [
        "clip_id",
        "task",
        "hand",
        "frame_idx",
        "timestamp_s",
        "thumb_confidence",
        "hand_root_speed_smooth_m_s",
    ]
    required += [f"{finger}_tip_confidence" for finger in FINGERS]
    required += [f"thumb_{finger}_distance_norm" for finger in FINGERS]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    results, statuses = [], []

    for (clip_id, task, hand), group in df.groupby(
        ["clip_id", "task", "hand"],
        sort=False,
    ):
        frames_one, status = segment_hand(group)
        results.append(frames_one)
        statuses.append(status)

    frames = pd.concat(results, ignore_index=True)
    segments = make_segments(frames)
    status = pd.DataFrame(statuses)

    # Per clip/hand: how many candidate segments were found.
    counts = (
        segments.groupby(["clip_id", "hand", "phase"]).size()
        .unstack(fill_value=0)
        .reindex(
            columns=["approach_candidate", "grasp_candidate", "transfer_candidate", "release_candidate"],
            fill_value=0,
        )
        .add_suffix("_segments")
        .reset_index()
    )
    status = status.merge(counts, on=["clip_id", "hand"], how="left").fillna(
        {c: 0 for c in counts.columns if c.endswith("_segments")}
    )

    frames["clip_hand"] = frames["clip_id"] + "|" + frames["hand"]

    frames_path = OUTPUT / "phase_frames.parquet"
    segments_path = OUTPUT / "phase_segments.parquet"
    summary_path = OUTPUT / "phase_summary.csv"
    status_path = OUTPUT / "phase_clip_hand_status.csv"
    by_clip_path = OUTPUT / "phase_by_clip.csv"
    config_path = OUTPUT / "phase_run_config.json"

    frames.to_parquet(frames_path, index=False)
    segments.to_parquet(segments_path, index=False)
    status.to_csv(status_path, index=False)

    summary = (
        frames.groupby("phase")
        .agg(
            frames=("phase", "size"),
            clip_hand_sequences=("clip_hand", "nunique"),
        )
        .sort_values("frames", ascending=False)
    )
    summary["frame_share"] = summary["frames"] / len(frames)
    summary.to_csv(summary_path)

    pd.crosstab(frames["clip_id"], frames["phase"], normalize="index").round(4).to_csv(by_clip_path)
    config_path.write_text(json.dumps(run_config(), indent=2))

    print("INTERACTION PHASE-CANDIDATE SEGMENTATION")
    print("========================================")
    print("Clips:", frames["clip_id"].nunique())
    print("Clip-hand sequences:", frames["clip_hand"].nunique())

    print("\nAPERTURE AVAILABILITY (clip/hand sequences)")
    print(
        status.groupby(["hand", "aperture_reason"]).size().unstack(fill_value=0).to_string()
    )
    print("\nShare of frames with usable aperture, by hand")
    print(
        frames.groupby("hand")["aperture_valid"].mean().round(3).to_string()
    )

    print("\nAPERTURE DYNAMIC RANGE (q70 - q30 of relative aperture; guard = "
          f"{MIN_APERTURE_SEPARATION})")
    print(status["aperture_separation"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_string())

    print("\nFRAME-LEVEL PHASE DISTRIBUTION")
    print(summary.round(3).to_string())

    print("\nPHASE DISTRIBUTION BY HAND (share of frames)")
    print(pd.crosstab(frames["hand"], frames["phase"], normalize="index").round(3).to_string())

    print("\nSEGMENTS BY PHASE")
    print(
        segments.groupby("phase")
        .agg(
            segments=("phase", "size"),
            median_frames=("num_frames", "median"),
            median_duration_s=("duration_s", "median"),
        )
        .sort_values("segments", ascending=False)
        .round(3)
        .to_string()
    )

    capable = status[status["aperture_available"]]
    no_grasp = capable[capable["grasp_candidate_segments"] == 0]
    print(f"\nAperture-capable clip/hand sequences: {len(capable)} of {len(status)}")
    print(f"  ...with no grasp candidate found: {len(no_grasp)}")

    print("\nLIMITATIONS")
    for line in LIMITATIONS:
        print(" -", line)

    print("\nSaved:")
    for path in (frames_path, segments_path, summary_path, status_path, by_clip_path, config_path):
        print(" ", path)


if __name__ == "__main__":
    main()
