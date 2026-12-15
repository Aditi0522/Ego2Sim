# Stage 4B — Hand-Object Interaction Signals and Phase Heuristics

## 1. Objective

Stage 4B derives interpretable hand-motion signals from 3D hand trajectories and investigates whether these signals can support coarse manipulation-phase segmentation. The target phase vocabulary is:

- Approach
- Grasp
- Transfer
- Release
- Unknown / uncertain

The implementation is located under:

```text
motion_analysis/interaction/
```

It consumes existing reference/model outputs rather than duplicating upstream datasets.

## 2. Available data

The ARKit-derived reference table contained 1,159,850 rows across 50 clips, with 25 joints per hand and fields for 3D coordinates, timestamps, confidence, and reference state.

A key data limitation was that no object annotations or object geometry were found in the inspected data. Therefore, object-relative distance and physical contact could not be directly established from the available hand-joint table alone.

## 3. Extracted signals

The extractor generated per-frame/per-hand interaction features, including:

- `palm_width_m`
- `finger_aperture_norm`
- `hand_root_speed_m_s`
- `hand_root_acceleration_m_s2`

Finger aperture was computed from thumb-to-fingertip distances (index, middle, ring, little), averaged and normalized by palm width, with palm width estimated from the index-to-little metacarpal span.

Hand-root speed was computed from consecutive 3D root positions and timestamps. Acceleration was the signed temporal change in speed; negative values indicate deceleration. Invalid frame gaps were not treated as consecutive motion observations.

The resulting table was written to:

```text
motion_analysis/output/interaction/interaction_signals.parquet
```

The recorded extraction contained 46,394 rows, corresponding to 50 clips × 2 hands across the available per-hand frame records.

## 4. Calibration and threshold exploration

The recorded palm-width estimate was approximately 0.0410442 m and was constant across the extracted rows in the inspected run. This constancy is a diagnostic worth retaining: it may reflect a stable reference geometry or a limitation of the chosen representation and should not be interpreted as evidence that all hands have identical anatomy.

The global hand-root speed distribution in the inspected run had:

- Median: approximately 0.0272 m/s.
- 95th percentile: approximately 0.3792 m/s.
- Maximum: approximately 1.9742 m/s.

Speed thresholds of 0.3, 0.5, and 0.7 m/s were explored. A threshold of 0.5 was stored for consistency in the validation configuration. These are exploratory heuristics, not calibrated physical contact thresholds.

## 5. Phase interpretation

The intended heuristic logic combines multiple cues:

- **Approach:** hand/root motion toward the manipulation region, where such a region can be estimated.
- **Grasp-like interval:** aperture closing and/or a reduction in hand speed.
- **Transfer:** sustained movement while the object is presumed to be carried or handed over.
- **Release-like interval:** aperture opening and/or a transition in motion.
- **Unknown:** insufficient or contradictory evidence.

Because object geometry/annotations were unavailable, the system cannot robustly calculate hand-object proximity. Even when proximity is available from another source, proximity is not proof of contact.

## 6. Caveats

1. **No object ground truth:** the inspected EgoDex data did not provide object geometry/annotations sufficient for direct hand-object distance or contact labels.
2. **Heuristics are not contact sensors:** aperture closure and wrist deceleration are suggestive signals, not proof that the hand physically grasped an object.
3. **ARKit reference limitations:** the extracted trajectories inherit device tracking errors and confidence gaps.
4. **Scale assumptions:** speed in metres per second is meaningful only when coordinate scale and timestamps are valid.
5. **Anatomical normalization:** a constant palm-width estimate should be investigated before interpreting normalized aperture as a cross-subject anatomical measure.
6. **Temporal gaps:** finite differences across missing frames can create misleading speed/acceleration; invalid gaps must be marked rather than bridged silently.
7. **Phase boundaries are ambiguous:** manipulation phases overlap and may not have a single objectively correct transition frame.

Reliable contact labels would require stronger evidence such as object geometry, depth, tactile sensing, or carefully annotated video.

## 7. How the phase proceeded

The work began by inspecting the available reference table and confirming the absence of object annotations/geometry. It then implemented normalized aperture and hand-root kinematics, preserved frame-gap validity, wrote Parquet outputs, and explored speed thresholds. A validation output directory was created for subsequent inspection of heuristic phase labels.

## 8. Research contribution

Stage 4B provides a compact set of interpretable kinematic signals for studying manipulation structure. Its contribution is not a definitive contact detector; it is a reproducible feature layer and a clearly bounded heuristic framework that can later be validated against richer object/contact annotations.
