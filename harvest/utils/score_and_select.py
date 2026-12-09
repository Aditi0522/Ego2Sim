"""transparent scoring + per-task diverse selection.

Place at harvest/score_and_select.py (same depth as hard_filters.py).
Reads:  metadata.parquet, hard_filter_decisions.parquet
Writes: harvest/output/selection_scores.parquet / .csv / score_config.json

Output columns reuse names already known to build_provenance's classify_column
(quality_score, interaction_score, novelty_score, annotation_suitability_score,
final_score, selection_status, cluster_id), so the registry accepts them.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "harvest" / "output"
METADATA_PATH = ROOT / "data_audit" / "egodex" / "selection" / "metadata.parquet"
DECISIONS_PATH = OUTPUT_DIR / "hard_filter_decisions.parquet"

SCORE_CONFIG = {
    "version": "score-0.1",
    "note": "Weights are tunable heuristics for the hand_trajectory_supervision "
            "profile, not universal values.",
    "weights": {
        "quality": 0.30,
        "interaction": 0.30,
        "novelty": 0.15,
        "annotation_suitability": 0.25,
    },
    # Selection budget: clips per task (kept clips only), best-first.
    "per_task_quota": 3,
    "global_budget": None,          # e.g. 20 to cap total; None = no cap
    "ideal_brightness": 128.0,
    # Optional columns used only if present in metadata.
    "optional_interaction_cols": {
        "cv_motion_magnitude_mean": +1,   # more motion = more interaction
        "cv_idle_fraction": -1,           # more idle = less interaction
    },
}


def pct(s: pd.Series, higher_better: bool = True) -> pd.Series:
    """Percentile rank in [0,1]; NaN stays NaN (handled in combine)."""
    s = pd.to_numeric(s, errors="coerce")
    r = s.rank(pct=True, method="average")
    return r if higher_better else (1 - r) + (1 / max(s.notna().sum(), 1))


def combine(parts: dict[str, pd.Series]) -> pd.Series:
    """Mean of available parts per row; NaN only if every part is missing.
    Missing inputs are not rewarded or punished beyond being skipped."""
    df = pd.DataFrame(parts).clip(0, 1)
    return df.mean(axis=1, skipna=True)


def build_scores(meta: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    m = meta.copy()

    # ---- quality (measured pixels + decode validity) ----
    brightness_dev = (
        pd.to_numeric(m["cv_brightness_mean"], errors="coerce")
        - cfg["ideal_brightness"]
    ).abs()
    clipped = (
        pd.to_numeric(m["cv_dark_fraction_mean"], errors="coerce").fillna(0)
        + pd.to_numeric(m["cv_bright_fraction_mean"], errors="coerce").fillna(0)
    )
    quality = combine({
        "sharp": pct(m["cv_blur_median"]),
        "exposure": pct(brightness_dev, higher_better=False),
        "clipping": pct(clipped, higher_better=False),
        "stability": pct(m["cv_motion_valid_fraction"]),
    })

    # ---- interaction density ----
    inter_parts = {"hand_visible": pct(m["mp_hand_visible_fraction"])}
    for col, sign in cfg["optional_interaction_cols"].items():
        if col in m.columns:
            inter_parts[col] = pct(m[col], higher_better=sign > 0)
    interaction = combine(inter_parts)

    # ---- annotation suitability ----
    finger_cols = [c for c in m.columns if c.startswith("ref_finger_mean_confidence_")]
    hand_cols = [c for c in m.columns if c.startswith("ref_hand_mean_confidence_")]
    ann_parts = {"mp_visible": pct(m["mp_hand_visible_fraction"])}
    if finger_cols:
        ann_parts["finger_conf"] = pct(
            m[finger_cols].apply(pd.to_numeric, errors="coerce").min(axis=1)
        )
    if hand_cols:
        ann_parts["hand_conf"] = pct(
            m[hand_cols].apply(pd.to_numeric, errors="coerce").min(axis=1)
        )
    if "attr_hand_label_conflict" in m.columns:
        conflict = m["attr_hand_label_conflict"].fillna(False).astype(bool)
        ann_parts["no_label_conflict"] = (~conflict).astype(float)
    annotation = combine(ann_parts)

    # ---- novelty: distance from the task's other clips in metric space ----
    feat_cols = [c for c in [
        "cv_blur_median", "cv_brightness_mean", "cv_motion_valid_fraction",
        "mp_hand_visible_fraction", "filter_duration_s",
    ] if c in m.columns]
    X = m[feat_cols].apply(pd.to_numeric, errors="coerce")
    X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    X = X.fillna(0)
    novelty = pd.Series(np.nan, index=m.index)
    for _, idx in m.groupby("task").groups.items():
        idx = list(idx)
        if len(idx) < 2:
            novelty.loc[idx] = 0.5   # nothing to compare against
            continue
        v = X.loc[idx].to_numpy()
        d = np.linalg.norm(v[:, None, :] - v[None, :, :], axis=2)
        novelty.loc[idx] = d.sum(axis=1) / (len(idx) - 1)
    novelty = pct(novelty)

    out = m[["clip_id", "task"]].copy()
    out["quality_score"] = quality
    out["interaction_score"] = interaction
    out["novelty_score"] = novelty
    out["annotation_suitability_score"] = annotation

    w = cfg["weights"]
    comps = {
        "quality": out["quality_score"],
        "interaction": out["interaction_score"],
        "novelty": out["novelty_score"],
        "annotation_suitability": out["annotation_suitability_score"],
    }
    num = sum(comps[k].fillna(0) * w[k] for k in w)
    den = sum(comps[k].notna() * w[k] for k in w)
    out["final_score"] = (num / den.replace(0, np.nan)).round(4)
    return out


def select(out: pd.DataFrame, decisions: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    out = out.merge(decisions[["clip_id", "decision"]], on="clip_id",
                    how="left", validate="one_to_one")

    # Label-based group, NOT an embedding cluster. Swap in real cluster ids
    # here if you later add DINOv2.
    out["cluster_id"] = out["task"]

    out["selection_status"] = np.where(
        out["decision"].eq("reject"), "rejected", "not_selected"
    )

    kept = out[out["decision"].eq("keep")].sort_values(
        "final_score", ascending=False
    )
    # Round-robin across tasks so no task dominates the budget.
    per_task = {
        t: g["clip_id"].tolist()[: cfg["per_task_quota"]]
        for t, g in kept.groupby("cluster_id")
    }
    chosen, rnd = [], 0
    budget = cfg["global_budget"]
    while any(rnd < len(v) for v in per_task.values()):
        layer = [(t, v[rnd]) for t, v in per_task.items() if rnd < len(v)]
        layer.sort(key=lambda tv: -out.loc[out.clip_id == tv[1], "final_score"].iat[0])
        for _, cid in layer:
            if budget is not None and len(chosen) >= budget:
                break
            chosen.append(cid)
        rnd += 1
        if budget is not None and len(chosen) >= budget:
            break
    out.loc[out["clip_id"].isin(chosen), "selection_status"] = "selected"
    return out


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(METADATA_PATH)
    decisions = pd.read_parquet(DECISIONS_PATH)

    # filter_duration_s lives in decisions, not metadata
    meta = meta.merge(decisions[["clip_id", "filter_duration_s"]],
                      on="clip_id", how="left", validate="one_to_one")

    scores = build_scores(meta, SCORE_CONFIG)
    scores = select(scores, decisions, SCORE_CONFIG)
    scores = scores[["clip_id", "task", "decision", "quality_score",
                     "interaction_score", "novelty_score",
                     "annotation_suitability_score", "final_score",
                     "cluster_id", "selection_status"]]

    scores.to_parquet(OUTPUT_DIR / "selection_scores.parquet", index=False)
    scores.to_csv(OUTPUT_DIR / "selection_scores.csv", index=False)
    (OUTPUT_DIR / "score_config.json").write_text(
        json.dumps({**SCORE_CONFIG,
                    "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                   indent=2),
        encoding="utf-8",
    )

    print(scores["selection_status"].value_counts().to_string())
    print("\nSelected per task:")
    print(scores[scores.selection_status == "selected"]
          .groupby("task").size().to_string())

    if "manual_usability_1to5" in meta.columns:
        chk = scores.merge(meta[["clip_id", "manual_usability_1to5"]], on="clip_id")
        print("\nSpearman(final_score, manual_usability) [validation only]:",
              round(chk["final_score"].corr(
                  pd.to_numeric(chk["manual_usability_1to5"], errors="coerce"),
                  method="spearman"), 3))


if __name__ == "__main__":
    main()
