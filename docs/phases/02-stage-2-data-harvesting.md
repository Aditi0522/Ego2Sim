# Stage 2 — Data Harvesting, Selection, and Provenance

## 1. Objective

Stage 2 converted Stage 1 audit outputs into a queryable, reproducible clip-selection dataset. The goal was to move beyond manually browsing clips and instead support explicit filtering, transparent scoring, task diversity, and traceable decisions.

The unit of selection was one clip. The design retained rejected clips and their reasons rather than exporting only a curated subset.

## 2. Metadata assembly

The metadata builder merged Stage 1 outputs into a single row per clip. The main implementation was:

```text
scripts/build_metadata.py
```

The resulting selection metadata was stored at:

```text
data_audit/egodex/selection/metadata.parquet
```

The working metadata table contained 50 rows and 69 columns. The schema included identifiers and paths such as `task`, `video_path`, `hdf5_path`, `clip_id`, `video_full_path`, and `hdf5_full_path`.

Merges were asserted to be one-to-one on clip identity. Prefixes distinguished evidence origin:

- `ref_`: EgoDex device/reference annotations.
- `attr_`: dataset attributes and label-alignment checks.
- `cv_`: computer-vision measurements from pixels.
- `mp_`: MediaPipe model predictions.
- `manual_`: human review.

This naming convention was designed to prevent model outputs from being mistaken for dataset annotations.

## 3. Filtering and selection

The pipeline separated **hard rejection criteria** from **soft warning flags**.

Hard filters addressed minimum technical/quality requirements such as decode or metadata errors, insufficient duration or sampled frames, extreme blur, and absence of detected hands. Soft flags recorded issues such as dim footage, clipped pixels, low reference confidence, unreliable motion tracking, and label conflicts.

Missing inputs were explicitly recorded as missing/flagged rather than treated as successful checks. The `no_hands` condition depends on a model prediction and was therefore marked as model-dependent.

The recorded hard-filter run retained 43 clips and rejected 7. The rejected clips were:

- `basic_pick_place/109`
- `basic_pick_place/15`
- `insert_remove_airpods/29`
- `stack_unstack_plates/20`
- `stack_unstack_plates/71`
- `use_rubiks_cube/13`
- `vertical_pick_place/17`

The recorded empirical thresholds included:

- `blur_min = 3.3654`
- `activity_min = 1.2205`
- `motion_max = 0.0946`
- `exposure_max = 0.05`

These thresholds are specific to the observed sample and the configured selection profile.

## 4. Transparent scoring and diversity

The selection design used a weighted combination of percentile-ranked components:

| Component | Default weight | Evidence |
|---|---:|---|
| Quality | 0.30 | Sharpness, exposure, clipping, motion validity |
| Interaction suitability | 0.30 | Hand visibility and motion/idle indicators where available |
| Annotation suitability | 0.25 | Device confidence, hand visibility, label consistency |
| Novelty | 0.15 | Distance from other clips in task-specific metric space |

Selection was performed round-robin across task labels so that a single task category would not dominate the selected subset. At this scale, task labels served as the diversity grouping. Embedding-based clustering (for example, CLIP or DINOv2) was deliberately not introduced as a dependency.

The scoring weights are tunable heuristics, not learned parameters and not universal measures of clip quality.

## 5. Provenance registry and queryability

A column registry classified fields using statuses such as:

- `ground_truth`
- `reference_annotation`
- `human_annotation`
- `model_prediction`
- `measured`
- `derived`
- `dataset_metadata`
- `pipeline_metadata`
- `unverified_origin`

The registry recorded producer, version, status, and explanatory notes. The provenance workflow was designed to fail if a column could not be classified.

Parquet outputs were made queryable through DuckDB. This supports filtering and cohort construction without loading every video or HDF5 file into memory.

## 6. Outputs

The Stage 2 output set included:

- `hard_filter_decisions.parquet/csv`
- `filter_config.json`
- `selection_scores.parquet/csv`
- `score_config.json`
- `metadata_final.parquet`
- `column_registry.parquet/csv`
- `column_provenance.json`
- `selection_report.md`
- `selection_comparison.csv`

The comparison considered random, quality-filtered, and quality-plus-diversity subsets using metrics. Because selection is explicitly optimized for quality metrics, those metrics are not independent evidence that selection improved downstream learning. Manual usability is a more independent sanity-check field, but the sample is small.

## 7. Caveats

1. The 50-clip sample is too small to justify universal thresholds or strong statistical claims.
2. The hard filter includes a model-dependent hand-visibility condition; this dependency must remain visible in reports.
3. The novelty component is metric-space based and does not guarantee semantic or visual diversity.
4. Round-robin task balancing mitigates task imbalance but does not ensure balanced manipulation difficulty.
5. A comparison based on the same metrics used for selection is partly circular.
6. The data licence is CC BY-NC-ND 4.0; the dataset itself is not redistributed by the project.

## 8. Research contribution

Stage 2 provides a traceable bridge between raw video and downstream evaluation. It makes clip inclusion/exclusion inspectable, allows cohort definitions to be queried, and preserves the provenance needed to interpret later benchmark results responsibly.
