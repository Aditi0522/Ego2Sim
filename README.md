# Ego2Sim

From egocentric human video to bimanual simulation: decide which first-person video is worth using, measure where open-weight hand models fail on it, and evaluate learned bimanual policies in simulation with enough rigor to separate "works in a demo" from "deployment-ready".

> **Status: work in progress.** Stages 1 and 2 are implemented. Stages 3 to 6 are planned and not started. Nothing in this repo reports model-benchmark or simulation results yet.

| Stage | Topic | Status |
|---|---|---|
| 1 | Egocentric vision: data audit | Implemented |
| 2 | Data harvesting: selection and queryable metadata | Implemented |
| 3 | Open-weight hand-model benchmark (MediaPipe, HaMeR) | Planned |
| 4 | Hand-object interaction and world-frame stability | Planned |
| 5 / 5b | Bimanual simulation harness and perturbation gap analysis | Planned |
| 6 | Report, screen recording, packaging | Planned |

## Project objective

Take egocentric human video, decide which of it is worth using, measure where existing hand models fail on it (in camera and world frames), and evaluate learned bimanual policies in simulation.

**Honesty statement.** The ego-video pipeline does not train the ACT policy. It contributes the data-quality methodology, the phase structure used for evaluation, and the world-frame analysis. Human-hand-to-robot-gripper retargeting (as in EgoMimic) is the open gap and future work.

## Dataset

[EgoDex](https://github.com/apple-aiml-research/ml-egodex) (Apple), licensed **CC BY-NC-ND 4.0**. A 50-clip slice is used. Data files are not redistributed here; download them from the source under its licence.

## Repository layout

```
data_audit/egodex/
  audits/        Stage 1 outputs: per-clip and per-frame audit tables
  selection/     metadata.parquet, column_provenance.json
harvest/
  output/        Stage 2 outputs (see below)
scripts/         Stage 1 and metadata-assembly scripts
docs/
AUDIT.md         Stage 1 write-up
requirements.txt
```

## Stage 1: Data audit

Per-clip automatic metrics, computed at 5 fps:

- **Blur:** variance of the Laplacian
- **Exposure:** brightness, dark and bright (clipped) pixel fractions
- **Camera stability:** frame-to-frame global-motion validity
- **Hand visibility:** fraction of sampled frames with a MediaPipe Hands detection
- **Decode validity:** file, open and first/middle/last frame decode checks (ffprobe/OpenCV)
- **Reference confidence:** EgoDex device tracking confidence per hand and finger, read from the HDF5 files
- **Manual review:** clip-level usability rating (1 to 5) and failure-mode tags

See `AUDIT.md` for the failure-mode tally and yield discussion. The yield metric, `usable_seconds / total_seconds`, is a **proposed** metric and "usable" is defined relative to a task (here: hand-trajectory supervision).

## Stage 2: Data harvesting

Pipeline, in run order:

1. **`build_metadata.py`** merges all Stage 1 tables into one row per clip (`metadata.parquet`). Column prefixes record origin: `ref_` (EgoDex device annotation), `attr_` (dataset labels / label-alignment check), `cv_` (computed from pixels), `mp_` (MediaPipe prediction), `manual_` (human review). Merges are one-to-one and asserted.
2. **`hard_filters.py`** rejects clips that fail minimum quality: decode or metadata errors, too short, too few sampled frames, extreme blur, no hands. Other conditions (dim footage, clipped pixels, low finger confidence, unreliable motion tracking, hand-label conflict) are **soft flags** and never cause rejection. Missing inputs are recorded as flags, not silently treated as passes. `no_hands` depends on a model prediction, so rejections for it are marked `reject_depends_on_model`.
3. **Provenance script** classifies every column into a registry (`column_registry.parquet/csv/json`) and fails on any unclassified column.
4. **`score_and_select.py`** computes a transparent per-clip score from four components, then selects clips round-robin across tasks.
5. **`report_and_compare.py`** writes the final merged table, a selection report, and a subset comparison.
6. **`query_duckdb.py`** queries the Parquet files with DuckDB.

### Scoring

`final_score` is a weighted mean of percentile-ranked components:

| Component | Default weight | Built from |
|---|---|---|
| quality | 0.30 | sharpness, exposure, clipping, motion validity |
| interaction | 0.30 | MediaPipe hand visibility (plus motion/idle columns if present) |
| annotation suitability | 0.25 | device finger/hand confidence, hand visibility, no label conflict |
| novelty | 0.15 | distance from the task's other clips in metric space |

**The weights and thresholds are tunable heuristics for the `hand_trajectory_supervision` profile, not universal values.** The blur threshold (3.365) is roughly the 5th percentile of the observed frame-level distribution and has not been manually validated. Manual ratings are used only as a sanity check, never as a scoring input.

### Diversity

Clips are grouped by their EgoDex task label (`cluster_id` = task) and selection takes the best clips per task in round-robin order, so no task dominates. Within-task near-duplicates are only handled by the metric-space novelty score. Embedding-based clustering (CLIP or DINOv2) was deliberately skipped at this scale and can replace `cluster_id` later without changing the selection code.

### Provenance

Every column carries a status, producer, version and note in the column registry. Statuses: `ground_truth`, `reference_annotation`, `human_annotation`, `model_prediction`, `measured`, `derived`, `dataset_metadata`, `pipeline_metadata`, `unverified_origin`.

Model-generated values (MediaPipe output, LLM-written descriptions) are kept separate from dataset annotations and are never labelled ground truth. EgoDex device tracking confidence is tagged `reference_annotation`, not verified ground truth.

### Outputs (`harvest/output/`)

| File | Contents |
|---|---|
| `hard_filter_decisions.parquet/csv` | keep/reject, reasons, soft flags, per-clip measurements |
| `filter_config.json` | filter thresholds and input paths |
| `selection_scores.parquet/csv`, `score_config.json` | component scores, final score, selection status, weights |
| `metadata_final.parquet` | metadata, decisions and scores merged, one row per clip |
| `column_registry.parquet/csv`, `column_provenance.json` | provenance of every column |
| `selection_report.md` | kept, rejected, why, per task |
| `selection_comparison.csv` | random vs quality-filtered vs quality-plus-diversity subsets |

The comparison is by metrics only (no retraining). Quality-selected subsets are favoured on quality metrics by construction, so `mean_manual_usability` is the only independent column, and with about 50 clips differences are indicative rather than significant.

### Example query

```python
import duckdb

con = duckdb.connect()
con.execute("CREATE VIEW final AS SELECT * FROM read_parquet('harvest/output/metadata_final.parquet')")

# Right hand visible > 80%, few blurry frames, stable camera
con.execute("""
    SELECT clip_id, task, final_score
    FROM final
    WHERE decision = 'keep'
      AND mp_hand_visible_fraction > 0.80
      AND cv_blur_frac_below < 0.10
      AND cv_motion_valid_fraction >= 0.80
    ORDER BY final_score DESC
""").df()
```

`query_duckdb.py` contains the full set of queries. Use a per-hand visibility column for a strict right-hand query if your MediaPipe table has one. `cv_motion_valid_fraction` is a proxy for camera stability, not a direct measure.

## Setup and reproduction

```bash
pip install -r requirements.txt     # pandas, pyarrow, numpy, opencv, h5py, mediapipe, duckdb
# Place EgoDex clips and the Stage 1 audit tables under data_audit/egodex/
python scripts/build_metadata.py
python harvest/<subdir>/hard_filters.py
# then: provenance script, score_and_select.py, report_and_compare.py, query_duckdb.py
```

A single reproduction command is planned for Stage 6. ffmpeg must be on `PATH` for version stamping in the registry.

## Planned stages

- **Stage 3:** MediaPipe Hand Landmarker and HaMeR on a ground-truth frame subset. Detection rate, MPJPE, PA-MPJPE, jitter, latency, each sliced by occlusion, blur, contact, distance and hand overlap, plus a failure gallery.
- **Stage 4:** World-frame stability using `P_w = T_wc * P_c`, a synthetic sanity test, drift analysis with estimated camera poses, and heuristic grasp/contact phase segmentation (approach, grasp, transfer, release). Proximity is not proof of contact.
- **Stage 5 / 5b:** Policy-agnostic ALOHA simulation harness (gym-aloha, LeRobot, TransferCube) with scripted oracle and pretrained ACT adapters. 100+ paired-seed rollouts with Wilson confidence intervals, phase-wise failure breakdown, and success-vs-perturbation sweeps. Sim success does not guarantee real-world success.
- **Stage 6:** 2 to 3 page report, README with one-command reproduction, 2-minute screen recording.

## Limitations

- 50-clip slice from one dataset; scores and thresholds are heuristics.
- MediaPipe detections are model predictions; a miss does not prove a hand is absent.
- Participant/session metadata and idle fraction are not yet in the schema.
- Stages 3 to 6 are not implemented.

## Licence

Code: add your own licence. EgoDex data is CC BY-NC-ND 4.0 and is not redistributed here.
