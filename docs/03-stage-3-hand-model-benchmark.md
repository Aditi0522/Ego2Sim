
# Stage 3 — Hand-Model Benchmarking

## 1. Objective

Stage 3 investigates how open-weight hand-estimation systems behave on selected egocentric clips. The work focuses on MediaPipe and HaMeR and aims to quantify not only whether a hand is detected, but also how estimates behave under occlusion, motion, blur, hand overlap, and manipulation contact.

The benchmark consumes the selected clips and reference data established in earlier phases. It is separate from Stage 4's `motion_analysis/` modules: Stage 3 evaluates hand-model outputs, while Stage 4 analyzes coordinate-frame stability and interaction signals.

## 2. Reference Data and Evaluation Schema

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

This schema supports consistent downstream analysis across models while retaining per-frame, per-joint detection status and inference latency.

The project also extracted the following reference tables:

```text
harvest/output/reference/arkit_reference.parquet
harvest/output/reference/arkit_reference_audit.parquet
harvest/output/reference/active_hand_classification.parquet
```

The recorded reference extraction contained 1,159,850 rows across 50 clips and 50 joints, with 25 joints per hand. The confidence-state summary recorded:

- 1,089,900 rows with confidence available.
- 69,950 rows without confidence.

The unit-plausibility audit classified 52 audited clip/hand groups as `plausible_metres` and 48 as `check_units_or_anatomy`. Active/inactive/undetermined classifications were reported as 30/30/40 at the corresponding clip-hand grouping level.

Active-hand identification used motion and confidence rather than relying exclusively on dataset text labels. The recorded heuristic parameters included:

- Minimum wrist path: `0.02 m`.
- Active-hand margin: `1.25`.

These are heuristic classification settings and require sensitivity analysis.

## 3. Model Execution

### 3.1 MediaPipe

The Stage 1 audit used the MediaPipe Tasks API version 0.10.30 with:

- Model: `hand_landmarker_full`
- Detection confidence: `0.5`
- Presence confidence: `0.5`
- `input_is_mirrored=False`

The Stage 3 benchmark uses a shared output schema to support model-specific detections, confidence values, and latency measurements.

Handedness and image-mirroring conventions must be validated before comparing MediaPipe outputs with HaMeR or the ARKit-derived reference.

### 3.2 HaMeR

HaMeR inference was organized into sharded batches to support long-running execution, recovery from interrupted jobs, and incremental result aggregation.

**Current execution status:**

- Total expected shards: **16**
- Completed and merged shards: **13**
- Remaining shards: **3**
- Overall shard completion: **81.25%**

The current state represents substantial progress beyond the earlier partial inference snapshot.

An earlier execution snapshot recorded:

- 6 shards.
- 1,770 of 4,660 frames processed (approximately 38%).
- 25 of 50 clips represented.
- Left hand: 1,651 detections and 119 misses.
- Right hand: 1,670 detections and 100 misses.

These figures describe that earlier execution snapshot only. They must not be interpreted as the current aggregate results of the 13 completed and merged shards.

A subsequent debugging step addressed a mismatch between expected shard directory names and the actual location of the generated shard outputs. The workflow therefore emphasizes inspecting the actual output structure and validating shard completeness rather than assuming a manifest naming convention.

**Remaining work:** complete the final three shards, incorporate their outputs, and perform final dataset-level validation before reporting full-benchmark detection rates.

## 4. Metrics and Intended Analysis

The benchmark design includes the following evaluation dimensions:

- **Detection and missing rate:** measured separately for each hand and clip.
- **2D joint error:** calculated where valid image-space reference correspondences exist.
- **3D joint error:** calculated only after confirming compatible coordinate frames, joint definitions, and units.
- **MPJPE:** used only when model and reference coordinates are directly comparable.
- **Procrustes-aligned error:** used where alignment is methodologically justified and clearly reported.
- **Temporal jitter:** measures frame-to-frame instability in predicted trajectories.
- **Trajectory consistency:** evaluates continuity and plausibility over time.
- **Inference latency:** records computational cost per frame or inference unit.
- **Condition-specific performance:** stratifies results by blur, occlusion, contact-like intervals, hand distance, and hand overlap.

Metric definitions must explicitly state whether coordinates are image-space, camera-space, hand-centred, or world-space.

In particular, MediaPipe `hand_world_landmarks` represent hand-centred model coordinates. They must not be interpreted as absolute metric camera-space wrist positions.

## 5. Caveats and Methodological Constraints

1. **Reference quality:** ARKit device tracking is a reference annotation, not independent motion-capture ground truth.

2. **Coordinate compatibility:** Direct 3D error is invalid when model and reference coordinate frames or scales differ.

3. **Handedness:** Image mirroring and handedness conventions require explicit tests. A left/right swap can invalidate otherwise plausible metrics.

4. **Partial inference:** Sharded results must retain coverage metadata. Results from incomplete inference cannot support full-dataset claims.

5. **Missing confidence:** Rows without confidence must remain distinct from detections with low confidence.

6. **Active-hand labels:** Dataset text labels may be inconsistent with actual motion. Motion/confidence heuristics provide a more defensible basis for active-hand analysis but remain heuristic.

7. **Metric interpretation:** MPJPE-like metrics are meaningful only after joint mapping, scale, coordinate frame, and timestamp alignment have been verified.

8. **Shard integrity:** Merged inference outputs must be checked for missing shards, duplicate frame keys, unexpected records, and inconsistent schemas.

9. **Coverage versus accuracy:** A high detection rate does not necessarily imply accurate 3D reconstruction or temporally stable estimates. These properties must be evaluated separately.

## 6. How the Phase Proceeded

The phase proceeded through the following workflow:

1. Define a common output schema for model predictions.
2. Extract ARKit-derived reference annotations from the EgoDex HDF5 files.
3. Audit reference confidence, units, and active-hand classifications.
4. Prepare model-specific inference pipelines for MediaPipe and HaMeR.
5. Execute HaMeR inference in independent shards to support incremental processing.
6. Preserve shard-level outputs to enable recovery and merging.
7. Validate the merged outputs and prepare the final comparative evaluation.

A key architectural decision was to keep Stage 4 analysis in its own `motion_analysis/` module. Stage 3 produces benchmark outputs, while Stage 4 consumes those outputs and the reference data for separate motion and interaction analyses.

The sharded execution strategy also makes inference progress observable and reduces the risk of losing all progress when a long-running job is interrupted.

## 7. Current Completion Status

| Component | Status |
|---|---|
| Shared benchmark output schema | Implemented |
| ARKit reference extraction | Completed |
| Reference confidence and unit audit | Completed |
| Active-hand classification | Implemented; heuristic |
| MediaPipe audit configuration | Established |
| HaMeR sharded inference | In progress |
| HaMeR shards completed and merged | 13/16 |
| HaMeR shards remaining | 3 |
| Final full-dataset merge validation | Pending |
| Final detection and missing-rate summaries | Pending |
| Final comparative model evaluation | Pending |
| Coordinate-compatible 3D error evaluation | Requires final validation |

### Remaining Completion Checklist

- [ ] Complete the remaining three HaMeR shards.
- [ ] Merge all 16 expected shards.
- [ ] Validate shard completeness and output schema consistency.
- [ ] Check for duplicate and missing `(clip_id, frame_index, hand)` keys.
- [ ] Confirm coverage across all 50 clips and the expected frame set.
- [ ] Verify left/right handedness and image-mirroring behavior.
- [ ] Verify coordinate conventions and units before computing 3D errors.
- [ ] Produce per-hand and per-clip detection, error, jitter, and latency summaries.
- [ ] Report uncertainty and coverage alongside aggregate metrics.
- [ ] Preserve model configuration, software versions, and inference provenance.

## 8. Research Contribution

Stage 3 establishes a common evaluation interface for hand-estimation systems and makes coverage, coordinate conventions, reference quality, and inference provenance explicit.

Its methodological contribution is to prevent model predictions, device-derived reference annotations, and metric-space assumptions from being silently mixed.

The use of sharded inference provides a reproducible and recoverable execution strategy for evaluating computationally expensive hand-estimation models over a multi-clip dataset.

The phase is currently in the final inference stage, with 13 of 16 HaMeR shards completed and merged. Final comparative conclusions should be drawn only after the remaining shards are processed and the complete merged dataset has passed integrity and coverage validation.
