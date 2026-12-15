# Stage 3 — Hand-Model Benchmarking

## 1. Objective

Stage 3 investigates how open-weight hand-estimation systems behave on the selected egocentric clips. The work focuses on MediaPipe and HaMeR and is intended to quantify not only whether a hand is detected, but also how estimates behave under occlusion, motion, blur, hand overlap, and manipulation contact.

The benchmark consumes the selected clips and reference data established in earlier phases. It is separate from Stage 4's `motion_analysis/` modules: Stage 3 evaluates hand-model outputs; Stage 4 analyzes coordinate-frame stability and interaction signals.

## 2. Reference data and evaluation schema

The EgoDex HDF5 data provides ARKit/device-derived hand and camera transforms and confidence values. These are useful reference annotations, but they are not independent motion-capture ground truth.

The shared benchmark output schema was designed around:

```text
clip_id
frame_index
timestamp_s
hand
joint_name
x_2d
y_2d
z_3d
confidence
detection_status
inference_latency_ms
```

This schema supports consistent downstream analysis across models while retaining per-frame/per-joint detection status and latency.

The project also extracted a reference table:

```text
harvest/output/reference/arkit_reference.parquet
harvest/output/reference/arkit_reference_audit.parquet
harvest/output/reference/active_hand_classification.parquet
```

The recorded reference extraction contained 1,159,850 rows across 50 clips and 50 joints, with 25 joints per hand. The confidence-state summary recorded 1,089,900 rows with confidence available and 69,950 with no confidence. The unit plausibility audit flagged 52 clips/units as `plausible_metres` and 48 as `check_units_or_anatomy` at the audited grouping level. Active/inactive/undetermined classifications were reported as 30/30/40 at the corresponding clip-hand grouping level.

Active-hand identification used motion and confidence rather than relying only on dataset text labels. The recorded heuristic parameters included a minimum wrist path of 0.02 m and an active-hand margin of 1.25. These are heuristic classification settings and require sensitivity analysis.

## 3. Model execution

### MediaPipe

The Stage 1 audit used MediaPipe Tasks API 0.10.30 with `hand_landmarker_full`, detection confidence 0.5, presence confidence 0.5, and `input_is_mirrored=False`. Stage 3's shared output schema supports model-specific detections and latency measurements.

### HaMeR

HaMeR inference was run in sharded batches. A recorded partial run covered:

- 6 shards.
- 1,770 of 4,660 frames (approximately 38%).
- 25 of 50 clips represented in the partial run.
- Left hand: 1,651 detections and 119 misses.
- Right hand: 1,670 detections and 100 misses.

A later merge/debugging step concerned the expected shard directory names and the actual location of the shard outputs. The lesson is to discover and validate the actual output directory structure rather than assuming a manifest naming convention.

**Important:** these counts describe the recorded partial run. They must not be presented as a complete 50-clip HaMeR benchmark. Before reporting final detection rates, merge all expected shards, verify shard completeness, check for duplicate/missing frame keys, and record the exact model/configuration and run provenance.

## 4. Metrics and intended analysis

The benchmark design includes:

- Detection/missing rate, per hand and per clip.
- 2D/3D joint error where a valid reference correspondence and coordinate convention exist.
- MPJPE and Procrustes-aligned error only when units, joint definitions, and coordinate frames are compatible.
- Temporal jitter and trajectory consistency.
- Inference latency.
- Stratification by blur, occlusion, contact-like intervals, hand distance, and hand overlap.

The metric definitions must specify whether coordinates are image-space, camera-space, hand-centred, or world-space. MediaPipe `hand_world_landmarks` are hand-centred model coordinates; they must not be interpreted as absolute metric camera-space wrist positions.

## 5. Caveats

1. **Reference quality:** ARKit device tracking is a reference annotation, not independent mocap ground truth.
2. **Coordinate compatibility:** direct 3D error is invalid if model and reference coordinate frames or scales differ.
3. **Handedness:** image mirroring and handedness conventions require explicit tests; a left/right swap can invalidate otherwise plausible metrics.
4. **Partial inference:** sharded results must carry coverage metadata. A partial run cannot support full-dataset claims.
5. **Missing confidence:** no-confidence rows should remain distinct from low-confidence rows.
6. **Active-hand labels:** text labels may be inconsistent with actual motion. Motion/confidence heuristics are more defensible for active-hand analysis but remain heuristic.
7. **Metric interpretation:** MPJPE-like metrics are meaningful only after joint mapping, scale, frame, and timestamp alignment have been verified.

## 6. How the phase proceeded

The work proceeded by defining a common output schema, extracting and auditing reference annotations, running model inference, and preserving shard-level outputs so that interrupted or partial jobs could be resumed and merged. A key implementation principle was to keep Stage 4 analysis in its own module and consume benchmark outputs rather than duplicate datasets.

## 7. Completion checklist

Before treating Stage 3 as a completed comparative benchmark:

- [ ] Confirm all expected HaMeR shards exist and are complete.
- [ ] Merge shards and validate unique `(clip_id, frame_index, hand)` keys.
- [ ] Confirm all 50 clips and the expected frame set are covered.
- [ ] Verify left/right handedness and image-mirroring behavior.
- [ ] Verify coordinate conventions and units before computing 3D errors.
- [ ] Produce per-hand/per-clip detection, error, jitter, and latency summaries.
- [ ] Report uncertainty and coverage alongside every aggregate metric.

## 8. Research contribution

Stage 3 establishes a common evaluation interface for hand-estimation systems and makes coverage, coordinate conventions, and reference quality explicit. Its strongest contribution is methodological: it prevents model predictions, device tracking, and metric-space assumptions from being silently mixed.
