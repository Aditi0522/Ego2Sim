"""Manual temporal validation of phase candidates against the RGB video.

    python motion_analysis/interaction/validate_phases_manually.py --videos /path/to/egodex
    python motion_analysis/interaction/validate_phases_manually.py --summary

Progress is saved after every keypress; rerun the same command to resume.
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from segment_interaction_phases import OUTPUT

REVIEW = OUTPUT / "validation" / "manual_review.csv"
PHASES = ["approach_candidate", "grasp_candidate", "transfer_candidate", "release_candidate"]
PER_CELL = 5            # segments per (phase, hand)
PER_HAND_MISSING = 5    # segments per hand from sequences without usable aperture
CONTEXT_S = 1.0         # video shown before and after the segment
SEED = 0

CANDIDATE_KEYS = {"p": "plausible", "e": "early", "l": "late",
                  "u": "unsupported", "c": "cannot_judge"}
ABSTAIN_KEYS = {"n": "nothing_missed", "m": "missed_grasp_or_release", "c": "cannot_judge"}


def spread_sample(pool, n):
    """Random sample that takes one segment per clip before repeating a clip."""
    pool = pool.sample(frac=1, random_state=SEED)
    order = pool.groupby("clip_id").cumcount().sort_values(kind="stable").index
    return pool.loc[order].head(n)


def build_sample():
    segments = pd.read_parquet(OUTPUT / "phase_segments.parquet")
    status = pd.read_csv(OUTPUT / "phase_clip_hand_status.csv")
    no_aperture = status.loc[~status["aperture_available"].astype(bool), ["clip_id", "hand"]]

    picks = []
    for hand in ("left", "right"):
        for phase in PHASES:
            pool = segments[(segments["hand"] == hand) & (segments["phase"] == phase)]
            picks.append(spread_sample(pool, PER_CELL).assign(group="candidate"))

        pool = segments.merge(no_aperture, on=["clip_id", "hand"])
        pool = pool[(pool["hand"] == hand) & (pool["phase"] == "motion_unclassified")]
        picks.append(spread_sample(pool, PER_HAND_MISSING).assign(group="missing_aperture"))

    sample = pd.concat(picks, ignore_index=True)
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample = sample[["group", "clip_id", "hand", "phase", "start_frame", "end_frame",
                     "start_time_s", "end_time_s", "evidence"]]
    sample["verdict"] = ""
    sample["notes"] = ""
    return sample


def find_video(root, clip_id):
    matches = sorted(Path(root).rglob(f"{clip_id}.mp4"))
    if len(matches) > 1:
        raise SystemExit(f"Several videos match {clip_id}; point --videos at one split: {matches}")
    return matches[0] if matches else None


def load_frames(path, first, last):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    context = int(round(CONTEXT_S * fps))
    start = max(first - context, 0)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for index in range(start, last + context + 1):
        ok, image = capture.read()
        if not ok:
            break
        if image.shape[1] > 1280:
            scale = 1280 / image.shape[1]
            image = cv2.resize(image, None, fx=scale, fy=scale)
        frames.append((index, image))
    capture.release()
    return frames, fps


def annotate(image, row, index, keys, progress):
    image = image.copy()
    height, width = image.shape[:2]
    inside = row["start_frame"] <= index <= row["end_frame"]
    where = "IN SEGMENT" if inside else ("BEFORE" if index < row["start_frame"] else "AFTER")
    if inside:
        cv2.rectangle(image, (0, 0), (width - 1, height - 1), (0, 165, 255), 10)
    lines = [
        f"{progress}  {row['clip_id']}  {row['hand'].upper()} hand",
        f"{row['phase']}  [{where}]  frame {index} "
        f"(segment {row['start_frame']}-{row['end_frame']})",
        "  ".join(f"{k}={v}" for k, v in keys.items()),
        "space=pause  s=slow  b=back  q=quit",
    ]
    for number, text in enumerate(lines):
        origin = (20, 35 + 30 * number)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return image


def play(frames, fps, row, keys, progress):
    """Loop the window until a verdict, 'b' or 'q' is pressed."""
    slow, paused, position = False, False, 0
    while True:
        index, image = frames[position]
        cv2.imshow("phase validation", annotate(image, row, index, keys, progress))
        code = cv2.waitKey(int(1000 / fps * (3 if slow else 1))) & 0xFF
        key = chr(code).lower() if code != 255 else ""
        if key in keys or key in ("b", "q"):
            return key
        if key == "s":
            slow = not slow
        if key == " ":
            paused = not paused
        if not paused:
            position = (position + 1) % len(frames)


def review(video_root):
    if REVIEW.exists():
        sample = pd.read_csv(REVIEW, keep_default_na=False)
        print("Resuming", REVIEW)
    else:
        REVIEW.parent.mkdir(parents=True, exist_ok=True)
        sample = build_sample()
        sample.to_csv(REVIEW, index=False)
        print(f"Created {REVIEW} with {len(sample)} segments")

    pending = [i for i in sample.index if not sample.at[i, "verdict"]]
    position = 0
    while position < len(pending):
        i = pending[position]
        row = sample.loc[i]
        video = find_video(video_root, row["clip_id"])
        frames, fps = load_frames(video, row["start_frame"], row["end_frame"]) if video else ([], 0)
        if not frames:
            print("No readable video for", row["clip_id"], "- left unreviewed")
            position += 1
            continue

        keys = CANDIDATE_KEYS if row["group"] == "candidate" else ABSTAIN_KEYS
        done = int((sample["verdict"] != "").sum())
        key = play(frames, fps, row, keys, f"{done + 1}/{len(sample)}")

        if key == "q":
            break
        if key == "b":
            position = max(position - 1, 0)
            sample.at[pending[position], "verdict"] = ""
        else:
            sample.at[i, "verdict"] = keys[key]
            position += 1
        sample.to_csv(REVIEW, index=False)

    cv2.destroyAllWindows()
    summarize()


def summarize():
    sample = pd.read_csv(REVIEW, keep_default_na=False)
    done = sample[sample["verdict"] != ""]
    print(f"\nReviewed {len(done)} of {len(sample)} segments")
    for group, title in (("candidate", "PHASE CANDIDATES"),
                         ("missing_aperture", "MISSING APERTURE (abstentions)")):
        part = done[done["group"] == group]
        if len(part):
            print(f"\n{title} - counts")
            print(pd.crosstab([part["phase"], part["hand"]], part["verdict"],
                              margins=True).to_string())
    print("\nSmall, single-reviewer sample: report counts, not accuracy percentages.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", help="folder containing <task>/<n>.mp4")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    if args.summary:
        summarize()
    elif args.videos:
        review(args.videos)
    else:
        parser.error("give --videos DIR or --summary")


if __name__ == "__main__":
    main()
