EgoDex Phase 1 - Egocentric Vision Data Audit
==============================================

OVERVIEW
--------
This package contains a 50-clip pilot audit of EgoDex
egocentric video and HDF5 annotation data.

DATASET
-------
50 selected video clips.

Each clip has:
- MP4 video
- HDF5 annotation file

The dataset is organized under:
dataset/test/<task>/

AUDIT OUTPUTS
-------------

1. MANIFEST
   - manifest_50.csv
   - manifest_50.parquet

2. VIDEO AUDIT
   - video_metadata_audit.csv
   - video_metadata_audit.parquet

3. HDF5 AUDIT
   - hdf5_summary.csv
   - hdf5_summary.parquet
   - hdf5_structural_audit.csv
   - hdf5_structural_audit.parquet

4. VISUAL QUALITY METRICS
   - frame_visual_metrics_5fps.parquet
   - clip_visual_metrics_5fps.csv
   - clip_visual_metrics_5fps.parquet

   Includes sampled-frame visual diagnostics such as:
   - Blur
   - Brightness
   - Clipped-pixel fractions
   - Frame-to-frame differences
   - Camera motion/stability metrics

5. MEDIAPIPE HAND DETECTION
   - frame_mediapipe_hands_5fps.parquet
   - clip_mediapipe_hands_5fps.parquet
   - clip_mediapipe_hands_5fps.csv

   Includes:
   - Hand detection predictions
   - Number of detected hands
   - Left/right handedness predictions
   - Hand-visible frame fractions
   - Handedness confidence estimates
   - Model and tool provenance

6. HDF5 CONFIDENCE AUDIT
   - hand_confidence_audit.csv
   - hand_confidence_audit.parquet
   - confidence_threshold_audit.csv
   - confidence_threshold_audit.parquet

7. LABEL ALIGNMENT
   - label_alignment_checks.csv
   - label_alignment_checks.parquet

IMPORTANT INTERPRETATION NOTES
------------------------------

- HDF5 confidence values are annotation/tracking confidence
  estimates, not ground-truth accuracy measurements.

- MediaPipe hand detections and handedness are model predictions,
  not ground-truth hand visibility or hand identity labels.

- Handedness interpretation depends on image orientation and
  mirroring conventions. The input mirroring assumption is
  recorded in the MediaPipe outputs.

- Visual metrics are diagnostic signals, not validated predictors
  of downstream model performance.

- Camera motion estimates are approximate visual motion signals.

- Hand-label metadata conflicts should be manually reviewed.

- A missing HDF5 confidence group means the corresponding
  confidence annotation was unavailable, not that the hand
  was absent.

- The confidence threshold audit covers only clips with
  usable confidence annotations.

DATASET LIMITATIONS
-------------------

This is a 50-clip pilot sample across multiple tasks.

It should not be treated as a representative estimate of the
full EgoDex dataset without further sampling.

The audit outputs describe data quality and annotation
characteristics; they do not establish downstream model accuracy.
