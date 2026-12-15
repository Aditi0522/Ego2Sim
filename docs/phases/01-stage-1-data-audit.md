# Stage 1 — Egocentric Data Audit

## 1. Objective

Stage 1 established a reproducible quality audit for a 50-clip subset of Apple EgoDex. The objective was not to declare clips universally good or bad; it was to determine whether each clip was suitable for downstream hand-trajectory analysis and to preserve evidence supporting that decision.

The audit combined video-level technical checks, sampled-frame visual measurements, hand visibility estimates, device-reference confidence, and manual review.

## 2. Inputs and sampling

The working dataset was located under:

```text
data_audit/egodex/dataset/test
```

The selection manifest was maintained separately under:

```text
data_audit/egodex/selection/metadata.parquet
```

A path issue occurred during development because an earlier assumed path (`data_audit/selection/selected_clips.parquet`) did not match the actual directory layout. The correct manifest was under `data_audit/egodex/selection/`.

The audit covered 50 clips and sampled approximately 5 frames per second (nominal 0.2-second spacing), producing 3,885 sampled frames. The video audit used OpenCV 4.14.0. The recorded visual audit implementation was identified as `step6_visual_v2`.

## 3. Measurements and checks

The audit covered the following evidence classes:

- **Decode validity:** file availability, video opening, and representative frame decoding.
- **Image quality:** Laplacian-variance blur/sharpness, brightness, dark-pixel fraction, and clipped/overexposed-pixel fraction.
- **Camera stability:** frame-to-frame global-motion validity as a proxy for stable visual tracking.
- **Hand visibility:** MediaPipe-based detection on sampled frames.
- **Reference confidence:** per-hand/per-finger confidence fields from EgoDex HDF5.
- **Manual review:** usability assessment and failure-mode notes.

The MediaPipe audit environment used version 0.10.30 and the Tasks API `hand_landmarker_full`, with detection and presence confidence thresholds of 0.5. `input_is_mirrored=False` was used. A Python 3.13 environment did not expose the legacy `mp.solutions` interface, so the implementation used the Tasks API rather than assuming the legacy API was present.

The HDF5 confidence audit covered 92 rows across 50 clips. Eight clips did not expose a confidence group. The audit found no video/HDF5 frame-count mismatches and one hand-label conflict.

## 4. Findings

The Stage 1 audit produced evidence that hand-trajectory supervision and action segmentation have different data requirements. The earlier audit summary reported:

- Hand-trajectory yield: 72.39%, with a reported interval of 63.64–78.21%.
- Action-segmentation yield: 93.48%, with a reported interval of 88.64–97.83%.
- Coverage was approximately 98% for the reported checks.

The yield metric was defined relative to the task: usable duration divided by total duration. It should not be interpreted as a universal dataset-quality score.

Manual review included five examples marked as good and five examples with failure tags. Manual labels were used as a sanity check rather than as an input to the automated score.

## 5. Caveats and interpretation

1. **MediaPipe detections are model predictions.** A missing detection does not prove that a hand is absent.
2. **EgoDex device tracking is a reference annotation.** It is not independent optical motion capture and should not automatically be called ground truth.
3. **Confidence availability is incomplete.** Missing confidence groups must be represented as missing, not silently interpreted as low confidence or a pass.
4. **Sampling is sparse relative to manipulation dynamics.** A 5-fps audit is appropriate for clip screening but cannot characterize all fast contact events.
5. **Blur thresholds are empirical.** A threshold derived from this 50-clip distribution is not a universal camera-quality boundary.
6. **Manual review is small.** A small manually reviewed subset can expose obvious failure modes but cannot establish broad annotator agreement.

## 6. How the phase proceeded

The implementation proceeded from file/decode verification to sampled-frame metrics, then to reference-confidence inspection and manual review. The work emphasized preserving per-clip and per-frame evidence so that Stage 2 could use it without rerunning the entire audit.

The output artifacts were organized under:

```text
data_audit/egodex/audits/
```

They included per-clip/per-frame audit tables and supporting summaries.

## 7. Research contribution

Stage 1 established a task-specific, evidence-based screening protocol. Its main contribution is the separation of technical validity, visual usability, hand visibility, reference confidence, and manual judgement into distinct measurable fields. This separation makes later selection decisions inspectable and allows thresholds to be revised without losing the original evidence.
