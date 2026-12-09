"""Selection report, subset comparison, final merged metadata.

Place at harvest/report_and_compare.py. Run after score_and_select.py.
Writes to harvest/output/:
  metadata_final.parquet     metadata + decisions + scores, one row per clip
  selection_report.md        kept / rejected / why, per-task breakdown
  selection_comparison.csv   random vs quality-filtered vs quality+diversity
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "harvest" / "output"
META = ROOT / "data_audit" / "egodex" / "selection" / "metadata.parquet"

N_RANDOM_DRAWS = 500
SEED = 0


def build_final() -> pd.DataFrame:
    meta = pd.read_parquet(META)
    dec = pd.read_parquet(OUT / "hard_filter_decisions.parquet")
    sc = pd.read_parquet(OUT / "selection_scores.parquet")

    dec_cols = ["clip_id", "decision", "primary_reason", "reject_reasons",
                "flags", "reject_depends_on_model", "filter_duration_s",
                "cv_blur_frac_below", "cv_blur_frames_evaluated",
                "filter_version", "profile"]
    dec_cols = [c for c in dec_cols if c in dec.columns and
                (c == "clip_id" or c not in meta.columns)]
    sc_cols = ["clip_id", "quality_score", "interaction_score", "novelty_score",
               "annotation_suitability_score", "final_score",
               "cluster_id", "selection_status"]

    final = (meta.merge(dec[dec_cols], on="clip_id", validate="one_to_one")
                 .merge(sc[sc_cols], on="clip_id", validate="one_to_one"))
    assert len(final) == len(meta)
    final.to_parquet(OUT / "metadata_final.parquet", index=False)
    return final


# ------------------------------------------------------------------ report

def write_report(f: pd.DataFrame) -> None:
    n = len(f)
    lines = ["# Selection report", "",
             f"Clips evaluated: **{n}**", "",
             "## Outcome", ""]
    counts = f["selection_status"].value_counts()
    for k in ["selected", "not_selected", "rejected"]:
        lines.append(f"- {k}: {int(counts.get(k, 0))}")

    lines += ["", "## Rejections by reason", ""]
    rej = f[f["decision"] == "reject"]
    if rej.empty:
        lines.append("No clips rejected.")
    else:
        lines.append("| reason | clips |\n|---|---|")
        reasons = rej["reject_reasons"].str.split(";").explode().value_counts()
        for r, c in reasons.items():
            lines.append(f"| {r} | {c} |")
        dep = int(rej["reject_depends_on_model"].sum())
        lines += ["", f"{dep} rejection(s) depend on a MediaPipe prediction "
                      "(`no_hands`); a detector miss is not proof of no hands."]

    lines += ["", "## Soft flags on kept clips", ""]
    kept = f[f["decision"] == "keep"]
    flags = kept["flags"].fillna("").str.split(";").explode()
    flags = flags[flags != ""].value_counts()
    if flags.empty:
        lines.append("None.")
    else:
        lines.append("| flag | clips |\n|---|---|")
        lines += [f"| {k} | {v} |" for k, v in flags.items()]

    lines += ["", "## Per task", "", "| task | total | rejected | selected |",
              "|---|---|---|---|"]
    g = f.groupby("task").agg(
        total=("clip_id", "size"),
        rejected=("decision", lambda s: (s == "reject").sum()),
        selected=("selection_status", lambda s: (s == "selected").sum()))
    lines += [f"| {t} | {r.total} | {r.rejected} | {r.selected} |"
              for t, r in g.iterrows()]

    lines += ["", "Scores and thresholds are tunable heuristics, not ground "
                  "truth. See `score_config.json` and `filter_config.json`."]
    (OUT / "selection_report.md").write_text("\n".join(lines), encoding="utf-8")


# -------------------------------------------------------------- comparison

METRICS = {  # column -> higher is better?
    "cv_blur_median": True,
    "mp_hand_visible_fraction": True,
    "cv_motion_valid_fraction": True,
}
FEATURES = ["cv_blur_median", "cv_brightness_mean", "cv_motion_valid_fraction",
            "mp_hand_visible_fraction", "filter_duration_s"]


def subset_stats(pool: pd.DataFrame, ids, Z: pd.DataFrame) -> dict:
    s = pool[pool["clip_id"].isin(ids)]
    out = {"n_clips": len(s), "n_tasks": s["task"].nunique()}
    p = s["task"].value_counts(normalize=True)
    out["task_entropy"] = float(-(p * np.log(p)).sum()) if len(p) else np.nan
    for col in METRICS:
        if col in s.columns:
            out[f"mean_{col}"] = pd.to_numeric(s[col], errors="coerce").mean()
    out["mean_flagged_fraction"] = (s["flags"].fillna("") != "").mean()
    v = Z.loc[s.index].to_numpy()
    if len(v) > 1:
        d = np.linalg.norm(v[:, None] - v[None, :], axis=2)
        out["mean_pairwise_dist"] = d.sum() / (len(v) * (len(v) - 1))
    else:
        out["mean_pairwise_dist"] = np.nan
    if "manual_usability_1to5" in s.columns:
        out["mean_manual_usability"] = pd.to_numeric(
            s["manual_usability_1to5"], errors="coerce").mean()
    return out


def compare(f: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    all_clips = f.reset_index(drop=True)
    kept = all_clips[all_clips["decision"] == "keep"]
    k = int((all_clips["selection_status"] == "selected").sum())
    if k == 0:
        raise ValueError("No clips selected; nothing to compare.")

    feat = [c for c in FEATURES if c in all_clips.columns]
    X = all_clips[feat].apply(pd.to_numeric, errors="coerce")
    Z = ((X - X.mean()) / X.std(ddof=0).replace(0, 1)).fillna(0)

    # 1) random from ALL clips (no filtering): averaged over many draws
    draws = []
    for _ in range(N_RANDOM_DRAWS):
        ids = rng.choice(all_clips["clip_id"], size=k, replace=False)
        draws.append(subset_stats(all_clips, ids, Z))
    rand = pd.DataFrame(draws)
    rand_row = rand.mean(numeric_only=True).to_dict()
    rand_row["subset"] = f"random (mean of {N_RANDOM_DRAWS} draws)"

    # 2) top-k by quality among kept clips, ignoring task balance
    q_ids = kept.nlargest(k, "quality_score")["clip_id"]
    q_row = subset_stats(all_clips, q_ids, Z)
    q_row["subset"] = "quality-filtered (top-k quality)"

    # 3) quality + diversity = the per-task round-robin selection
    d_ids = all_clips.loc[all_clips["selection_status"] == "selected", "clip_id"]
    d_row = subset_stats(all_clips, d_ids, Z)
    d_row["subset"] = "quality + diversity (selected)"

    res = pd.DataFrame([rand_row, q_row, d_row])
    res = res[["subset"] + [c for c in res.columns if c != "subset"]]
    res.round(4).to_csv(OUT / "selection_comparison.csv", index=False)
    return res


def main():
    final = build_final()
    write_report(final)
    res = compare(final)
    print((OUT / "selection_report.md").read_text(encoding="utf-8"))
    print("\n=== SUBSET COMPARISON ===")
    print(res.round(3).T.to_string(header=False))
    print("\nCaveat: quality_score uses some of these metrics, so the "
          "quality-selected subsets are favoured on them by construction. "
          "mean_manual_usability is the only independent column; with so few "
          "clips treat differences as indicative, not significant.")


if __name__ == "__main__":
    main()
