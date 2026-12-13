# Coordinate Systems and Scale

**Project:** Ego2Sim — EgoDex Hand Benchmark
**Stage:** 4A.3 — Scale Ambiguity
**Status:** Initial documentation. Several conventions still require empirical validation (see Section 9).
**Last updated:** 2026-12-13

---

## 1. Purpose

This document records what each 3D representation in Ego2Sim actually means: its origin, units, reference frame and scale. It is a documentation and coordinate-system audit, not an implementation task.

The representations covered are:

1. EgoDex ARKit reference transforms and joints
2. MediaPipe hand landmarks (normalized and world)
3. HaMeR / MANO hand joints and camera translation
4. Monocular visual odometry (VO)

**Key principle.**

- Having 3D coordinates does not mean having *metric* 3D coordinates.
- Having metric scale does not mean sharing the *same coordinate frame*.

Direct numerical comparison between representations is not valid until their frames and scales have been reconciled.

---

## 2. Evidence levels

Every claim in this document carries one of three tags.

| Tag | Level | Meaning |
|---|---|---|
| **E** | Established | Supported by the representation's documentation, the paper, or this project's own code and metadata |
| **O** | Observed | Checked on our EgoDex samples, but not independently validated as physical truth |
| **P** | Pending validation | Depends on the exact inference configuration, output conversion, or an experiment not yet run |

---

## 3. Summary

| Representation | Origin | Units / scale | Reference frame | What translation means | Evidence |
|---|---|---|---|---|---|
| EgoDex ARKit (world transforms) | ARKit session origin | Intended metric; metre-like in inspected samples, units not independently verified | Session-specific world and camera frames | Session-relative position | E (intent), O (magnitudes), P (units) |
| MediaPipe normalized landmarks | Image origin (X, Y); wrist (Z) | X, Y normalized by image size; Z on roughly the same scale as X | Image-relative | None (no 3D translation) | E |
| MediaPipe world landmarks | Approximate geometric centre of the hand | Metres (model-estimated) | Hand-centred local frame | None (no camera or world translation) | E (API), P (accuracy) |
| HaMeR MANO joints (as exported by our script) | MANO model frame | MANO model space, nominally metre-scale; physical accuracy unvalidated | Hand-model-local; left-hand X mirrored | None in the exported joints | E (export), P (scale) |
| HaMeR camera translation | HaMeR's assumed camera | Depends on HaMeR's assumed focal length | Camera-relative estimate | Placement used for projection; **not exported** by our script | E |
| Monocular VO | Initial or chosen reference camera pose | Arbitrary global scale | Relative camera trajectory | Relative translation, scale unresolved | E |

---

## 4. EgoDex ARKit reference

### 4.1 Frames and transforms

EgoDex stores ARKit tracking transforms in HDF5 files. The inspected files contain:

- `transforms/camera`
- `transforms/leftHand`
- `transforms/rightHand`

**Working convention (O, independent validation S03 retained):**

- Camera transforms are camera-to-world poses.
- Hand transforms are hand-to-world poses.
- The world frame belongs to the ARKit session.
- Different sessions must not be assumed to share an origin or orientation.

Let $T_{wc}$ be the world-from-camera transform and $T_{wh}$ the world-from-hand transform, both $4 \times 4$ homogeneous matrices. A hand position in world coordinates is the translation column:

$$
\mathbf{p}_w = T_{wh}[0{:}3,\,3]
$$

With homogeneous points $\tilde{\mathbf{p}} = [\mathbf{p};\,1]$, conversion between frames is:

$$
\tilde{\mathbf{p}}_c = T_{wc}^{-1}\,\tilde{\mathbf{p}}_w
\qquad
\tilde{\mathbf{p}}_w = T_{wc}\,\tilde{\mathbf{p}}_c
$$

The hand pose in the camera frame is:

$$
T_{ch} = T_{wc}^{-1}\,T_{wh}
$$

The axes of the camera frame $c$ (which direction is "forward" and "up") have **not yet been confirmed**. See Section 4.5 before projecting camera-frame points into the image.

### 4.2 Units and metric interpretation

- ARKit tracking is intended to give metric-scale estimates. **(E)**
- Inspected translation magnitudes look metre-like. **(O)**
- Transforms passed rigid-transform checks, and camera intrinsics are present in the HDF5 data. **(O)**
- Physical units have **not** been checked against a known distance. **(P)**

ARKit is therefore treated as:

> An intended metric reference, subject to unit and tracking-accuracy validation.

The EgoDex paper describes the poses as on-device Apple Vision Pro tracking data. **(E)** They are an estimate from a production tracking system, **not** independent motion-capture ground truth.

### 4.3 Scope of the world frame

- Within one session, camera and hand motion share the ARKit world frame, so within-session trajectories can be analysed directly. **(E)**
- Across sessions, world origins and orientations may differ, so absolute coordinates must not be compared. **(E)**
- Cross-session comparison is limited to relative displacement and trajectory shape after suitable alignment.

### 4.4 Confidence and validity

ARKit reference data includes per-joint confidence. Zero-confidence or invalid observations are not valid 3D measurements. All analyses must preserve confidence masks and report the number of valid observations. **(E)**

### 4.5 Camera axis convention (P)

**Status: pending empirical verification through the reprojection experiments.**

The camera axis convention must be confirmed before camera-frame 3D points are projected with the EgoDex intrinsics. Two common conventions exist:

| Convention | +X | +Y | +Z | Camera looks along | Points in front of the camera have |
|---|---|---|---|---|---|
| OpenCV-style | Right | Down | Forward | +Z | Z > 0 |
| ARKit-style camera | Right | Up | Backward (out of the back of the camera) | −Z | Z < 0 |

**Camera intrinsics (O).** The intrinsic matrix observed in the EgoDex HDF5 data of the inspected samples is:

$$
K =
\begin{bmatrix}
736.6339 & 0 & 960 \\
0 & 736.6339 & 540 \\
0 & 0 & 1
\end{bmatrix}
$$

The principal point $(960, 540)$ corresponds to a $1920 \times 1080$ image. Projection with this $K$ is only valid on frames at that resolution (see S15). Confirm that $K$ is the same across clips.

**Projection (OpenCV-style camera frame).** For a point $(X, Y, Z)$ with $Z > 0$:

$$
u = f_x\,\frac{X}{Z} + c_x
$$

$$
v = f_y\,\frac{Y}{Z} + c_y
$$

**Axis conversion (ARKit-style to OpenCV-style).** If the camera-frame points follow the ARKit-style convention, convert them before using the equations above:

$$
\mathbf{P}_{\text{CV}} =
\begin{bmatrix}
1 & 0 & 0 \\
0 & -1 & 0 \\
0 & 0 & -1
\end{bmatrix}
\mathbf{P}_{\text{ARKit}}
$$

Apply this conversion **only** if the points are confirmed to be in the ARKit-style camera frame, and apply it **exactly once**. A point that has already been converted must not be flipped again.

**Depth-sign test.** Take hand joints that are visible in the frame and look at the sign of Z in the camera frame:

- Mostly **Z > 0**: the points are in an OpenCV-like (forward-positive) frame, or a conversion was already applied.
- Mostly **Z < 0**: the points are in an ARKit-style frame and need the conversion above.

**Verification procedure:**

1. Extract camera-frame 3D reference points from the HDF5 transforms, noting whether any axis conversion was applied in the code.
2. Run the depth-sign test above.
3. Project the points with the EgoDex intrinsics, once without and once with the conversion.
4. Overlay both projections on the corresponding RGB frames.
5. Compare the projected hand joints with the visible hands, checking image-axis orientation and reprojection consistency.
6. Record the convention that matches, and the conversion (if any), in the box at the end of this subsection.

**Decision rule:**

| Result | Conclusion |
|---|---|
| Overlay matches **without** the conversion | The points are already forward-positive; no conversion is needed |
| Overlay matches **only with** the conversion | The points are ARKit-style; the conversion is required |
| Neither matches | The transform direction, units, timestamps or intrinsics are wrong; investigate before using any camera-frame values |

**Current evidence (O).** Earlier camera-space diagnostics showed predominantly **positive Z** values, and preliminary overlays looked plausible. Under the table above, positive Z suggests the points are already forward-positive, or that a flip was already applied somewhere in the pipeline. This does not yet establish the full convention: it does not distinguish between these two cases, and does not confirm the X and Y directions.

**Confirmed convention (fill in after S16):**

> Camera frame: ______  |  Conversion applied: ______  |  Verified on: ______

---

## 5. MediaPipe

### 5.1 Normalized image landmarks (E)

- 21 landmarks per hand.
- X and Y are normalized by image width and height.
- Z is depth relative to the wrist landmark, on roughly the same scale as X.

This representation supports image-space localization and relative landmark geometry. It is **not** a metric camera-space coordinate system, and normalized Z must not be read as depth in metres.

### 5.2 World landmarks (E)

- 21 3D landmarks per hand.
- Reported in metres.
- Origin at the approximate geometric centre of the hand, so the wrist is generally **not** at the origin.

### 5.3 Metric interpretation (P)

World landmarks are inferred by a learned model. They are not measured absolute positions.

- They support intra-hand distance and shape analysis, subject to accuracy checks.
- The hand-centred origin gives no absolute translation, so they cannot be compared directly with ARKit world positions.
- Their scale and anatomical accuracy must be evaluated against a reference (S08).

### 5.4 Translation

World landmarks give no global hand translation in the camera or ARKit frame. Comparing them with ARKit requires a pose alignment. A rigid alignment is enough only if the scales agree; otherwise a similarity transformation is needed (Section 8).

---

## 6. HaMeR and MANO

### 6.1 Model (E)

HaMeR reconstructs a 3D hand with the MANO parametric model. It estimates pose parameters, shape parameters, a 3D mesh, 3D joints, and camera parameters used to project the hand into the image. The MANO joints describe geometry in the model's own coordinate system and do not locate the hand in the camera or ARKit world frame.

### 6.2 What our inference export contains (E)

From `benchmark/inference/hamer_inference.py`:

| Field | Meaning |
|---|---|
| `x_2d`, `y_2d` | Joints projected into the pixel coordinates of the shared JPEG frame, using HaMeR's `cam_crop_to_full` and `perspective_projection`, with the principal point at the image centre |
| `x_3d`, `y_3d`, `z_3d` | HaMeR `pred_keypoints_3d` in MANO/HaMeR model coordinates, with X negated for left hands (left-hand convention) |
| `confidence` | NaN, because there is no calibrated per-joint confidence |
| Camera translation (`pred_cam_t_full`) | **Not exported** |

Consequences:

- The exported 3D joints are model-local. They are not EgoDex camera-space coordinates, which the run metadata also states.
- The full-frame camera translation is computed inside the script but is not saved. **Global HaMeR hand position cannot be recovered from the current output files.**
- The projection uses HaMeR's assumed focal length, which is a model-config constant scaled by image size. It is **not** the calibrated EgoDex intrinsics ($f \approx 736.63$ px, Section 4.5). Even an exported translation would need to be re-expressed under the real camera.
- Pixel coordinates refer to the exported JPEG. If the JPEGs were resized from the original video, rescale before comparing with ARKit reprojections (S15).

### 6.3 Units and scale (P)

MANO is nominally metre-scale, but hand size comes from the predicted shape parameters, and the existence of 3D joints does not make them comparable to ARKit. Before reporting metric errors, check:

1. The model's coordinate conventions and units in the exact MANO implementation used.
2. Whether the root joint is at the origin (this affects any root-relative metric).
3. The joint order and our mapping in `benchmark/mapping/joint_mapping.py`.
4. Hand size against known anatomical dimensions or the ARKit reference.

Until then, HaMeR 3D joints are model-local coordinates with unvalidated scale.

### 6.4 Camera translation (P)

The paper describes projection as:

$$
\mathbf{x} = \Pi_K(\mathbf{X} + \mathbf{t})
$$

where $\mathbf{X}$ is a reconstructed 3D joint, $\mathbf{t}$ the estimated camera translation, $K$ the intrinsics, and $\Pi_K$ the perspective projection.

Treat $\mathbf{t}$ as belonging to HaMeR's camera and crop convention, not as an ARKit camera-space position. If a global HaMeR position is needed, two options exist:

1. Re-run inference exporting `pred_cam_t_full`. On a free-tier T4 our full run took about 5 GPU-hours.
2. Estimate the translation afterwards from the exported 3D joints and 2D pixels with a perspective-n-point solve using the EgoDex intrinsics. This is not yet tested, and depends on the chirality and axis conventions being right (Section 4.5).

Adding translation to MANO joints is meaningful only when both use compatible conventions and units.

---

## 7. Monocular visual odometry

### 7.1 Frame (E)

Monocular VO estimates relative camera rotation and translation from RGB images. The trajectory is expressed relative to an initial or chosen reference pose.

### 7.2 Scale ambiguity (E)

A single camera cannot recover absolute translation scale from images alone. A trajectory can have the correct direction and relative geometry with an arbitrary global scale: a recovered translation of 2.0 units does not mean 2 metres.

### 7.3 Possible metric scale sources

- ARKit camera translation
- Known camera motion
- Known physical distances
- Additional depth or sensor data

ARKit camera trajectories can be tested as a scale reference, but the alignment must handle different origins and initial orientations, timestamp correspondence, tracking failures and drift, and ARKit's own uncertainty.

### 7.4 Scale alignment

A similarity transformation maps VO positions to the reference:

$$
\mathbf{p}_{\text{ref}} = s\,R\,\mathbf{p}_{\text{VO}} + \mathbf{t}
$$

with scale $s$, rotation $R$ and translation $\mathbf{t}$. Estimate it from corresponding timestamps and valid segments. Evaluate a single global scale before considering time-varying corrections, and report the aligned result separately from the raw VO estimate.

---

## 8. Cross-representation comparison and alignment

### 8.1 What can be compared

| Comparison | Directly valid? | Required operation |
|---|---|---|
| ARKit left hand vs ARKit right hand (same session) | Yes, with valid confidence | Shared world frame |
| ARKit camera vs ARKit hand (same session) | Yes | Transform into a common frame |
| HaMeR 2D pixels vs ARKit joints projected into the image | Yes, in pixel space | Project ARKit joints with EgoDex intrinsics; confirm the camera axis convention (Section 4.5) and JPEG resolution |
| MediaPipe world landmarks vs ARKit joints | No | Pose alignment; verify scale |
| HaMeR MANO joints vs ARKit joints | No | Verify MANO scale, joint mapping, orientation and translation |
| MediaPipe world landmarks vs HaMeR joints | No | Align local frames; check scale compatibility |
| Monocular VO vs ARKit camera trajectory | No | Align origin, orientation, timestamps and scale |
| MediaPipe normalized landmarks vs metric 3D joints | No | Camera calibration and a validated reconstruction relationship |

### 8.2 Alignments

**Rigid** (compatible metric scales, different origin and orientation). It preserves distances:

$$
\mathbf{p}_B = R\,\mathbf{p}_A + \mathbf{t}
$$

**Similarity** (scale differs). It accounts for scale, rotation and translation:

$$
\mathbf{p}_B = s\,R\,\mathbf{p}_A + \mathbf{t}
$$

The estimated scale $s$ must always be reported. Similarity alignment must not be used to hide systematic model errors.

### 8.3 Which alignment answers which question

| Question | Alignment | Notes |
|---|---|---|
| Global hand position / trajectory error | Rigid or session-level similarity only | One transformation per clip, never per frame |
| Local pose error independent of position | Root (translation) alignment | Needs a validated root joint |
| Articulation / hand shape only | Per-frame Procrustes (PA-MPJPE) | Report as a **separate, clearly labelled** shape-only metric |

### 8.4 Alignment policy

1. Keep original model predictions unchanged.
2. Keep original ARKit reference coordinates unchanged.
3. Do alignment in a separate evaluation step.
4. Store every estimated scale and transformation.
5. Report aligned and unaligned metrics separately.
6. Never rescale each frame independently in trajectory or global-position evaluation. Per-frame scaling removes the very errors being measured, and is acceptable only in the labelled shape-only metric above.

---

## 9. Validation checklist

| ID | Validation | Level | Status |
|---|---|---|---|
| S01 | Inspect ARKit camera and hand transform shapes | O | Completed on inspected samples |
| S02 | Validate homogeneous transform structure | O | Completed on inspected samples |
| S03 | Confirm camera-to-world convention | O | Working convention; independent validation retained |
| S04 | Confirm ARKit translation units against a known physical distance | P | Pending |
| S05 | Confirm session-specific world-frame behaviour | P | Required for cross-session analysis |
| S06 | Document MediaPipe normalized landmark semantics | E | Documented |
| S07 | Document MediaPipe world landmark origin and units | E | Documented from the official API |
| S08 | Measure MediaPipe hand-scale consistency against ARKit | P | Pending |
| S09 | Verify HaMeR MANO output convention, units and root joint | P | Pending |
| S10 | Verify HaMeR camera translation and crop convention | P | Pending (translation not exported, see 6.2) |
| S11 | Evaluate HaMeR scale against ARKit | P | Pending |
| S12 | Implement monocular VO and estimate scale against ARKit | P | Pending |
| S13 | Validate joint correspondence before cross-model metrics | P | Required |
| S14 | Decide: re-export `pred_cam_t_full`, or estimate translation by PnP | P | Open |
| S15 | Confirm JPEG resolution is 1920×1080 and matches the intrinsics; confirm $K$ is constant across clips | P | Required |
| S16 | Confirm the ARKit camera axis convention using the depth-sign test and overlays (Section 4.5), and record it | P | Required; positive-Z diagnostics suggest forward-positive points, not yet confirmed |

---

## 10. Rules for subsequent evaluation

1. Do not treat MediaPipe world landmarks as absolute camera-space coordinates.
2. Do not treat HaMeR MANO joints as absolute camera-space coordinates.
3. Do not assume HaMeR camera translation is metric without validation.
4. Do not assume monocular VO translation has metric scale.
5. Do not compare absolute ARKit world coordinates across sessions.
6. Do not describe ARKit tracking as independent motion-capture ground truth.
7. Preserve confidence and validity masks for ARKit reference joints.
8. Preserve original predictions before any coordinate or scale alignment.
9. Report every estimated scale factor and alignment transformation.
10. Keep local hand-shape evaluation and global hand-trajectory evaluation separate.
11. Apply the camera axis conversion (Section 4.5) at most once, and only after S16 is confirmed.

---

## 11. Decisions for the next stage

1. **Camera axis convention:** close S16 first. Every later projection and every 2D comparison depends on it.
2. **MediaPipe vs ARKit:** evaluate local hand shape separately from global position. World landmarks alone cannot supply global position.
3. **HaMeR vs ARKit:** validate MANO units and root joint (S09) before computing metric MPJPE. For global position, resolve S14 first.
4. **Monocular VO vs ARKit:** estimate a global scale factor and align trajectories before measuring translation error.
5. **2D comparisons** (HaMeR pixels vs reprojected ARKit) are the one cross-representation comparison that does not depend on scale. Settle S15 and S16 first.

---

## 12. References

1. MediaPipe Hand Landmarker: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker
2. MediaPipe hand landmark definitions: https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/hand_landmark/hand_landmark_tracking_cpu.pbtxt
3. HaMeR project page: https://geopavlakos.github.io/hamer/
4. HaMeR code: https://github.com/geopavlakos/hamer
5. HaMeR paper (CVPR 2024): https://openaccess.thecvf.com/content/CVPR2024/papers/Pavlakos_Reconstructing_Hands_in_3D_with_Transformers_CVPR_2024_paper.pdf
6. EgoDex paper: https://arxiv.org/abs/2505.11709
7. EgoDex code and data: https://github.com/apple/ml-egodex

---

## 13. Conclusion

The four representations carry different kinds of 3D information:

- **EgoDex ARKit:** session-relative spatial tracking, intended to be metric.
- **MediaPipe:** hand-centred local geometry, with nominal metre units for world landmarks.
- **HaMeR:** MANO model-local hand geometry; the camera translation is not exported.
- **Monocular VO:** relative camera motion with unresolved global scale.

They are not interchangeable. The project must distinguish local hand geometry, camera-relative position and session-relative world position. Frame alignment and scale alignment are separate operations, and both must be validated before cross-representation 3D metrics are reported.

---

## Revision history

| Date | Change |
|---|---|
| 2026-12-13 | Initial version. Added evidence tags, HaMeR export audit, alignment policy and validation checklist. |
| 2026-12-13 | Added Section 4.5 (camera axis convention) with intrinsics, depth-sign test and decision rule; updated S15, S16 and rule 11. |
