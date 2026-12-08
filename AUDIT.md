# Dataset Comparison: EgoDex vs Ego4D vs HOT3D

The key distinction is that these datasets serve different purposes:

- **EgoDex:** Large-scale, first-person dexterous manipulation, with paired 3D hand/body tracking.
- **Ego4D:** Large-scale, diverse first-person daily-life video, with rich activity and language annotations but no native articulated 3D hand-pose ground truth.
- **HOT3D:** Smaller, controlled first-person hand-object tracking benchmark, with motion-capture-derived 3D annotations.

The comparison below uses dataset papers and official project pages as primary sources. Where a property varies by camera or has not been confirmed, it is marked accordingly.

## 1. Comparison Table

| Property | **EgoDex** | **Ego4D** | **HOT3D** |
|---|---|---|---|
| **Perspective** | Truly egocentric; Apple Vision Pro head-mounted capture | Truly egocentric; multiple head-mounted cameras | Truly egocentric; Project Aria glasses and Quest 3 headset |
| **Hours** | **829 hours** | **3,670 hours** (commonly rounded to 3,600+) | **833 minutes ≈ 13.9 hours** |
| **Resolution** | 1920 × 1080 (1080p) | Native resolution varies by capture device; standardized video also available. Exact single resolution: **not applicable** | Aria: 1408 × 1408 RGB + two 640 × 480 monochrome streams; Quest 3: two 1280 × 1024 monochrome streams |
| **FPS** | **30 Hz** | Native frame rates vary; standardized version at **30 FPS** | **30 FPS** |
| **Hand annotation** | Per-frame 3D hand and finger joint poses; head and upper-body poses too. ARKit-estimated, with optional confidence values | No native articulated 3D hand-pose ground truth. Task-specific hand/object annotations may be available, but not equivalent to EgoDex/HOT3D hand tracking | 3D hand pose and shape, with **UmeTrack and MANO** representations; motion-capture-derived ground truth |
| **Camera poses** | Per-frame camera extrinsics in the ARKit origin/world frame; camera intrinsics included | No general per-frame camera-pose ground truth across the dataset; some recordings have additional modalities such as stereo, IMU and 3D scans | 3D camera poses/tracking are provided alongside hand and object tracking; Aria also includes SLAM-derived scene point clouds |
| **Object / language labels** | Natural-language task descriptions; 194 tabletop manipulation tasks. Descriptions are automatically generated and can contain errors. No general scanned object-mesh inventory comparable to HOT3D | Dense timestamped natural-language narrations and task-specific annotations; broad everyday activities and objects. Not a consistently annotated 3D object-instance dataset | 33 rigid objects with scanned 3D models, object poses and tracking annotations; four everyday scenarios. No equivalent large-scale natural-language task narration corpus |
| **License** | **CC BY-NC-ND** dataset terms; non-commercial and no-derivatives restrictions | Dataset-specific license agreement; access requires accepting terms. Do not assume a standard permissive open-data license | Different terms by data type: sequence data **CC BY-SA**, hand data **CC BY-NC-SA**, object models **CC BY-SA**, with additional restrictions on selling/incorporating models into products for sale |
| **How to access** | Official Apple GitHub repository and direct Apple CDN ZIP downloads | Lab22 account, license agreement approval, then AWS credentials and Ego4D CLI | Official HOT3D website, Project Aria download system, HOT3D Toolkit; curated HOT3D-Clips also available via Hugging Face |

## 2. Official Sources and Access Links

### EgoDex
- [Official paper and research overview](https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation)
- [Official GitHub repository](https://github.com/apple-aiml-research/ml-egodex)
- [Test archive](https://ml-site.cdn-apple.com/datasets/egodex/test.zip)

### Ego4D
- [Official project website](https://ego4d-data.org/)
- [Access and licensing portal](https://www.lab22.ai/ego4d)
- [Official GitHub repository](https://github.com/facebookresearch/Ego4d)
- [Dataset documentation](https://ego4d-data.org/docs/)

### HOT3D
- [Official dataset website](https://facebookresearch.github.io/hot3d/)
- [HOT3D Toolkit and documentation](https://github.com/facebookresearch/hot3d)
- [HOT3D-Clips on Hugging Face](https://huggingface.co/datasets/bop-benchmark/hot3d)
- [Dataset license agreement](https://huggingface.co/api/resolve-cache/datasets/bop-benchmark/hot3d/30fe9674782f32e1e5edba98476b6ff4300132c5/hot3d_dataset_license_agreement.pdf?download=true)

## 3. Important Qualifications

1. **EgoDex camera and hand poses are ARKit estimates, not independent motion-capture ground truth.** Its HDF5 files contain per-frame transforms for the camera, hands and other joints, expressed in a session-specific ARKit world frame. Coordinate frames are session-specific, not necessarily consistent between episodes. Language descriptions are automatically generated and may contain errors.

2. **HOT3D is the strongest independent 3D validation dataset of these three.** Its hand and object poses are motion-capture-derived, and the dataset provides 3D hand, object and camera tracking. Its scanned object models make it particularly useful for evaluating hand-object tracking.

3. **Ego4D's scale comes with a different kind of supervision.** Its major strength is dense natural-language narration across thousands of hours of naturalistic activity. Its native capture resolution varies by device, and its standardized video is 30 FPS. It is not a substitute for a dataset with calibrated per-frame 3D hand annotations.

## 4. Dataset Selection for Ego2Sim

| Project stage | Preferred dataset | Reason |
|---|---|---|
| Stage 1: Data quality audit | EgoDex | Large manipulation-focused collection with paired videos and pose annotations |
| Stage 2: Data harvesting | EgoDex | 194 tasks, language metadata and measurable hand visibility/confidence |
| Stage 3: Hand-model benchmark | HOT3D | Independent 3D reference annotations for hands and objects |
| Stage 4: World-frame analysis | HOT3D + EgoDex | HOT3D for stronger validation; EgoDex for scale and ARKit-provided camera/world transforms |
