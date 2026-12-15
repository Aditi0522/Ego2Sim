# Stage 4A — World-Frame Stability and Camera Motion

## 1. Objective

Stage 4A studies whether hand trajectories remain interpretable when the egocentric camera moves. It separates apparent motion in the image/camera frame from motion expressed in a world frame and investigates the additional error introduced when camera motion must be estimated rather than read from device tracking.

This work lives under `motion_analysis/`, separate from the Stage 3 hand-model benchmark.

## 2. Coordinate convention

The central transform convention is:

- \(T_{wc}\): camera-to-world transform.
- \(T_{cw}=T_{wc}^{-1}\): world-to-camera transform.
- \(P_w=T_{wc}P_c\): camera-frame point transformed into world coordinates.

All transforms must be treated as rigid transforms with a clearly stated direction. Inversion and round-trip tests are required because a reversed transform can produce plausible-looking but incorrect trajectories.

## 3. Synthetic validation

A synthetic fixed-world-point test was implemented to validate the transform chain. A point fixed in the world is transformed into camera coordinates and reconstructed. The test checks that the recovered world point remains invariant and that the transform round trip is numerically consistent.

The real HDF5 data exposed a floating-point round-trip residual around \(6.67\times10^{-8}\) in one test. Consequently, a strict assertion at \(10^{-8}\) was too tight for that path; the tolerance was adjusted to accommodate floating-point numerical error while remaining small relative to the physical scale.

## 4. ARKit camera/world wrist trajectories

The real-data analysis reads the camera and hand transforms from EgoDex HDF5, including:

```text
transforms/camera
transforms/leftHand
transforms/rightHand
camera/intrinsic
```

The camera intrinsics recorded for a representative clip were:

\[
K =
\begin{bmatrix}
736.6339 & 0 & 960\\
0 & 736.6339 & 540\\
0 & 0 & 1
\end{bmatrix}
\]

with typical video resolution 1920×1080.

The pipeline compares camera-frame and world-frame wrist trajectories and writes tabular/visual outputs. A representative clip, `basic_pick_place/109`, contained 77 frames at 30 fps, with camera and both hand transform sequences of shape 77×4×4.

## 5. Axis and unit diagnostics

The HDF5 transform axes and unit conventions were checked rather than assumed. In a representative `basic_fold/19` axis test, the `as_stored` convention yielded an in-front fraction of 0.9286 and an in-image fraction of 0.6573, while `flip_yz` yielded 0.0714 and 0.0. This supported retaining the stored convention for that diagnostic.

The unit audit found mixed plausibility: 52 audited units/groups were classified as plausible metres and 48 required checking for units or anatomy. ARKit coordinates may be metric, but this must be verified per sequence and transform semantics.

## 6. Camera-motion estimation / visual odometry

A visual-odometry pipeline was developed under:

```text
motion_analysis/camera_motion/
```

The implementation included feature tracking, essential-matrix pose recovery, PnP-related tracking, segmentation after tracking loss, segment-wise scale/alignment diagnostics, held-out evaluation, and trajectory error measures such as ATE/RPE and rotation/direction comparisons.

A representative run on `basic_fold/19` (342 frames) tracked 256 frames, a tracking rate of approximately 0.7485, and split the trajectory into five segments. The held-out valid-translation fraction was approximately 0.3626. Segment scale estimates were inconsistent: one segment had a negative fitted scale, and reversing its translation direction improved directional agreement. A mask-radius ablation at 0.10 performed worse, with 236 tracked frames, three segments, and held-out valid-translation fraction around 0.1023.

The results show that tracking success is not equivalent to accurate metric camera motion. Segment fragmentation, sign ambiguity, scale uncertainty, and drift remain important.

## 7. Caveats

1. **ARKit is not independent ground truth.** It is a device tracking reference and may itself drift or fail.
2. **Transform semantics must be verified.** Dataset key names alone do not prove whether a matrix maps camera-to-world or world-to-camera.
3. **Metric scale is not guaranteed for monocular VO.** Scale alignment may be segment-specific and unstable.
4. **Tracking loss creates discontinuities.** Segment-wise estimates should not be stitched into a globally consistent trajectory without a justified alignment method.
5. **Camera-motion removal is not object-motion estimation.** A stationary world point and a moving wrist must be distinguished.
6. **Axis conventions matter.** A coordinate flip should be justified by projection/geometry tests, not selected because a plot looks visually convenient.
7. **No bundle adjustment was present in the described ORB/KLT baseline.** Drift and local inconsistency should therefore be expected.

## 8. How the phase proceeded

The work began with a synthetic invariant-point test, then moved to real HDF5 camera/hand trajectories, followed by axis and scale checks. Only after establishing the reference transform path did the work proceed to estimated camera motion and VO diagnostics. A code-level naming mismatch (`validate_rigid_transform` versus the existing `validate_transform`) was corrected during integration; this was an API/import issue, not evidence that transform semantics were validated automatically.

## 9. Research contribution

Stage 4A provides a controlled way to discuss camera-motion effects and exposes the gap between device-tracked reference trajectories and monocular estimated camera motion. The results support cautious use of world-frame trajectories and motivate explicit scale, drift, and tracking-coverage reporting.
