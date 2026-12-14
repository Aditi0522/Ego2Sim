
"""Stage 4A.4, steps 1-2: validate the relative-pose convention and inspect correspondences.

Run:  python stage4a4_diagnostics.py --video basic_fold/19.mp4 --hdf5 basic_fold/19.hdf5 --out diag_fold19
Needs: opencv-python, numpy, h5py, pandas
"""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd

GAPS = (1, 2, 3, 5, 10, 15, 30)
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenGL/ARKit camera axes <-> OpenCV camera axes
STATIC_PX = 2.0  # Sampson distance under the reference pose to call a match "consistent"


# ---------------------------------------------------------------- loading
def load_hdf5(path):
    with h5py.File(path, "r") as f:
        K = f["camera/intrinsic"][()].astype(np.float64)
        T_wc = f["transforms/camera"][()].astype(np.float64)
        joints = {
            name: f["transforms"][name][()][:, :3, 3].astype(np.float64)
            for name in f["transforms"]
            if name.startswith(("left", "right"))
        }
    return K, T_wc, joints


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        raise IOError(f"No frames read from {path}")
    return frames


# ---------------------------------------------------------------- hands
def project_joints(K, T_wc, joints, i):
    """Return {name: (u, v, z)} for every joint of frame i."""
    if not joints:
        return {}
    T_cw = np.linalg.inv(T_wc[i])
    out = {}
    for name, p in joints.items():
        pc = T_cw[:3, :3] @ p[i] + T_cw[:3, 3]
        z = pc[2]
        uvw = K @ pc
        u, v = (uvw[:2] / z) if abs(z) > 1e-9 else (np.nan, np.nan)
        out[name] = (u, v, z)
    return out


def check_axis_convention(K, T_wc, joints, shape):
    """Which camera axis convention puts the hands in front of the camera and in the image?"""
    h, w = shape
    result = {}
    for label, poses in (("as_stored", T_wc), ("flip_yz", T_wc @ FLIP)):
        total = front = inside = 0
        for i in range(0, len(T_wc), 5):
            for u, v, z in project_joints(K, poses, joints, i).values():
                total += 1
                front += z > 0
                inside += z > 0 and 0 <= u < w and 0 <= v < h
        result[label] = {"in_front": front / max(total, 1), "in_image": inside / max(total, 1)}
    return result


def hand_mask(K, T_wc, joints, i, shape, radius_m=0.04):
    """255 = usable, 0 = near a hand joint."""
    mask = np.full(shape, 255, np.uint8)
    for u, v, z in project_joints(K, T_wc, joints, i).values():
        if z > 0.05 and -w_margin(shape) < u < shape[1] + w_margin(shape) and -w_margin(shape) < v < shape[0] + w_margin(shape):
            r = int(np.clip(K[0, 0] * radius_m / z, 10, 150))
            cv2.circle(mask, (int(u), int(v)), r, 0, -1)
    return mask


def w_margin(shape):
    return 0.25 * shape[1]


# ---------------------------------------------------------------- geometry
def skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def relative_reference(T_wc, i, j):
    """T_c2_c1: maps points from camera i into camera j."""
    return np.linalg.inv(T_wc[j]) @ T_wc[i]


def rot_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def vec_angle(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return np.nan
    return np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1)))


def sampson_px(E, x1, x2, f):
    h1 = np.c_[x1, np.ones(len(x1))]
    h2 = np.c_[x2, np.ones(len(x2))]
    Ex1 = h1 @ E.T
    Etx2 = h2 @ E
    num = np.sum(h2 * Ex1, axis=1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return np.sqrt(num / np.maximum(den, 1e-18)) * f


def normalize(pts, K):
    return cv2.undistortPoints(pts.reshape(-1, 1, 2), K, None).reshape(-1, 2)


# ---------------------------------------------------------------- matching
def extract(frames, K, T_wc, joints, use_mask):
    orb = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
    feats = []
    for i, img in enumerate(frames):
        mask = hand_mask(K, T_wc, joints, i, img.shape) if use_mask else None
        kp, des = orb.detectAndCompute(img, mask)
        pts = np.float64([k.pt for k in kp]).reshape(-1, 2)
        feats.append((pts, des))
    return feats


def match(f1, f2, ratio=0.75):
    (p1, d1), (p2, d2) = f1, f2
    if d1 is None or d2 is None or len(d1) < 8 or len(d2) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    return (
        np.float64([p1[m.queryIdx] for m in good]).reshape(-1, 2),
        np.float64([p2[m.trainIdx] for m in good]).reshape(-1, 2),
    )


def evaluate_pair(pts1, pts2, K, T_wc, i, j):
    if len(pts1) < 8:
        return None

    f = K[0, 0]

    # Remove non-finite correspondences.
    finite = np.isfinite(pts1).all(axis=1) & np.isfinite(pts2).all(axis=1)
    pts1, pts2 = pts1[finite], pts2[finite]

    if len(pts1) < 8:
        return None

    # Remove duplicate correspondence pairs.
    pair_xy = np.round(np.hstack((pts1, pts2)), decimals=4)
    _, unique_idx = np.unique(pair_xy, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)

    pts1, pts2 = pts1[unique_idx], pts2[unique_idx]

    if len(pts1) < 8:
        return None

    # Reject negligible image displacement.
    displacement = np.linalg.norm(pts2 - pts1, axis=1)

    if np.median(displacement) < 0.1:
        return None

    # Reject spatially degenerate correspondences.
    hull1 = cv2.convexHull(pts1.astype(np.float32))
    hull2 = cv2.convexHull(pts2.astype(np.float32))

    if cv2.contourArea(hull1) < 25 or cv2.contourArea(hull2) < 25:
        return None

    # Normalize coordinates using the camera intrinsics.
    x1, x2 = normalize(pts1, K), normalize(pts2, K)

    if not np.isfinite(x1).all() or not np.isfinite(x2).all():
        return None

    # Estimate essential matrix.
    try:
        cv2.setRNGSeed(0)

        E, inl = cv2.findEssentialMat(
            x1,
            x2,
            np.eye(3),
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0 / f
        )

    except cv2.error:
        return None

    if E is None or inl is None:
        return None

    keep = inl.ravel() > 0

    if keep.sum() < 8:
        return None

    a, b = x1[keep], x2[keep]

    # Handle multiple essential-matrix candidates.
    if E.shape == (3, 3):
        candidates = [E]
    elif E.shape[1] == 3 and E.shape[0] % 3 == 0:
        candidates = [
            E[k:k + 3, :]
            for k in range(0, E.shape[0], 3)
        ]
    elif E.shape[0] == 3 and E.shape[1] % 3 == 0:
        candidates = [
            E[:, k:k + 3]
            for k in range(0, E.shape[1], 3)
        ]
    else:
        return None

    # Recover pose for each candidate; retain the best cheirality result.
    best = None

    for candidate in candidates:
        try:
            result = cv2.recoverPose(
                candidate,
                a,
                b,
                np.eye(3),
                distanceThresh=1e6
            )
            n_far, R, t = result[:3]
            pose_mask = result[-1]
        except cv2.error:
            continue

        if best is None or n_far > best[0]:
            best = (n_far, R, t, candidate)

    if best is None:
        return None

    n_far, R, t, E_best = best
    t = t.ravel()

    # Compare with ARKit relative camera transform.
    T = relative_reference(T_wc, i, j)
    Rr, tr = T[:3, :3], T[:3, 3]

    # Alternative axis-convention diagnostic.
    Tf = FLIP @ T @ FLIP

    # Plain recoverPose() comparison.
    try:
        result50 = cv2.recoverPose(
            E_best, a, b, np.eye(3), distanceThresh=50.0
        )
        n50 = result50[0]

        result_default = cv2.recoverPose(
            E_best, a, b, np.eye(3)
        )
        t_default = result_default[2].ravel()

        default_error = vec_angle(t_default, tr)

    except cv2.error:
        n50 = np.nan
        default_error = np.nan

    # Parallax after removing reference rotation.
    rays1 = np.c_[a, np.ones(len(a))] @ Rr.T
    rays2 = np.c_[b, np.ones(len(b))]

    cosang = (
        np.sum(rays1 * rays2, axis=1)
        / (
            np.linalg.norm(rays1, axis=1)
            * np.linalg.norm(rays2, axis=1)
        )
    )

    parallax = np.degrees(
        np.arccos(np.clip(cosang, -1, 1))
    )

    # Correspondences consistent with reference epipolar geometry.
    consistent = (
        sampson_px(skew(tr) @ Rr, a, b, f) < STATIC_PX
    )

    return {
        "frame_i": i,
        "frame_j": j,
        "matches": len(pts1),
        "inliers": int(keep.sum()),

        "ref_baseline_mm": 1000 * np.linalg.norm(tr),
        "ref_rot_deg": rot_angle(Rr),

        "rot_err_deg": rot_angle(R @ Rr.T),
        "rot_err_flip_deg": rot_angle(R @ Tf[:3, :3].T),

        "tdir_err_deg": vec_angle(t, tr),
        "tdir_err_flip_deg": vec_angle(t, Tf[:3, 3]),
        "tdir_err_default_deg": default_error,

        "cheirality_50": (
            n50 / keep.sum() if np.isfinite(n50) else np.nan
        ),
        "cheirality_far": n_far / keep.sum(),

        "parallax_deg": float(np.median(parallax)),
        "ref_consistent_frac": float(consistent.mean()),
    }


def draw_pair(frames, feats, K, T_wc, joints, i, j, path):
    """Arrows = matches. Green agrees with the reference pose, red does not. Blue = hand mask."""
    p1, p2 = match(feats[i], feats[j])
    img = cv2.cvtColor(frames[i], cv2.COLOR_GRAY2BGR)
    mask = hand_mask(K, T_wc, joints, i, frames[i].shape)
    img[mask == 0] = (0.5 * img[mask == 0] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    if len(p1):
        T = relative_reference(T_wc, i, j)
        d = sampson_px(skew(T[:3, 3]) @ T[:3, :3], normalize(p1, K), normalize(p2, K), K[0, 0])
        for a, b, err in zip(p1, p2, d):
            color = (0, 220, 0) if err < STATIC_PX else (0, 0, 255)
            cv2.arrowedLine(img, tuple(map(int, a)), tuple(map(int, b)), color, 2, tipLength=0.3)
    base = 1000 * np.linalg.norm(relative_reference(T_wc, i, j)[:3, 3])
    cv2.putText(img, f"frames {i}->{j}  ref baseline {base:.1f} mm", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------- main
def run(video, hdf5, out, gaps=GAPS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    K, T_wc, joints = load_hdf5(hdf5)
    frames = read_frames(video)
    n = min(len(frames), len(T_wc))
    summary = {"video_frames": len(frames), "pose_frames": len(T_wc)}
    if len(frames) != len(T_wc):
        print(f"WARNING: {len(frames)} video frames vs {len(T_wc)} poses; check alignment")
    frames, T_wc = frames[:n], T_wc[:n]
    joints = {k: v[:n] for k, v in joints.items()}

    summary["axis_check"] = check_axis_convention(K, T_wc, joints, frames[0].shape)
    print("Axis check:", json.dumps(summary["axis_check"], indent=2))
    ax = summary["axis_check"]
    if ax["flip_yz"]["in_image"] > ax["as_stored"]["in_image"]:
        print("NOTE: flipped axes fit the hands better; applying the flip to all poses")
        T_wc = T_wc @ FLIP

    rows = []
    for use_mask in (False, True):
        feats = extract(frames, K, T_wc, joints, use_mask)
        for g in gaps:
            for i in range(0, n - g, max(1, g // 2)):
                r = evaluate_pair(*match(feats[i], feats[i + g]), K, T_wc, i, i + g)
                if r:
                    rows.append({"hand_mask": use_mask, "gap": g, **r})
        if use_mask:
            g = 10 if n > 10 else 1
            picks = sorted(set(np.linspace(0, n - g - 1, 6).astype(int).tolist()))
            for i in picks:
                draw_pair(frames, feats, K, T_wc, joints, i, i + g, out / f"matches_{i:04d}_{i + g:04d}.png")

    df = pd.DataFrame(rows)
    df.to_csv(out / "pairs.csv", index=False)
    cols = ["ref_baseline_mm", "ref_rot_deg", "rot_err_deg", "rot_err_flip_deg", "tdir_err_deg",
            "tdir_err_flip_deg", "tdir_err_default_deg", "cheirality_50", "cheirality_far", "parallax_deg", "ref_consistent_frac"]

    if not df.empty:
        by_gap = df.groupby(["hand_mask", "gap"])[cols].median()
        df["baseline_bin_mm"] = pd.cut(df.ref_baseline_mm, [0, 5, 10, 20, 40, 80, np.inf])
        by_base = df.groupby(["hand_mask", "baseline_bin_mm"], observed=True)[
            ["tdir_err_deg", "rot_err_deg", "parallax_deg", "ref_consistent_frac"]].median()
        by_base["pairs"] = df.groupby(["hand_mask", "baseline_bin_mm"], observed=True).size()

        pd.set_option("display.width", 250)
        print("\nMedians by frame gap\n", by_gap.round(2).to_string())
        print("\nMedians by reference baseline\n", by_base.round(2).to_string())
        summary["by_gap"] = by_gap.reset_index().to_dict("records")
        by_base_json = by_base.reset_index()
        by_base_json["baseline_bin_mm"] = by_base_json["baseline_bin_mm"].astype(str)
        summary["by_baseline"] = by_base_json.to_dict("records")
    else:
        print("\nNo valid frame pairs were evaluated.")
        summary["by_gap"] = []
        summary["by_baseline"] = []

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return df, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--out", default="diagnostics")
    a = ap.parse_args()
    run(a.video, a.hdf5, a.out)

