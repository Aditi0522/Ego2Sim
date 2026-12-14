"""Stage 4A.4, steps 4-7: sparse monocular VO, held-out evaluation, wrist sensitivity.

Run:  python vo_pipeline.py --video basic_fold/19.mp4 --hdf5 basic_fold/19.hdf5 --out output/camera_motion
Needs: opencv-python, numpy, h5py, pandas, pyarrow, matplotlib; stage4a4_diagnostics.py alongside.

No bundle adjustment. After a tracking loss a new segment starts, with its own unknown scale.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from diagnostic import (FLIP, check_axis_convention, hand_mask, load_hdf5,
                                  normalize, read_frames, rot_angle)

INIT_PARALLAX = 1.5   # deg, needed before the map is initialised
KF_PARALLAX = 1.5     # deg, triggers a new keyframe
NEW_POINT_PARALLAX = 1.0
REPROJ_PX = 2.0
MIN_PNP = 20
N_FEATURES = 2000


# ---------------------------------------------------------------- tracking
def detect(img, mask, existing):
    m = np.full(img.shape, 255, np.uint8) if mask is None else mask.copy()
    for x, y in existing:
        cv2.circle(m, (int(x), int(y)), 10, 0, -1)
    kp = cv2.ORB_create(nfeatures=N_FEATURES, fastThreshold=10).detect(img, m)
    return np.float32([k.pt for k in kp]).reshape(-1, 2)


def klt(prev, cur, pts):
    """Forward-backward checked optical flow."""
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    args = dict(winSize=(31, 31), maxLevel=4)
    p1, s1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts.reshape(-1, 1, 2), None, **args)
    p0, s0, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **args)
    p1, p0 = p1.reshape(-1, 2), p0.reshape(-1, 2)
    h, w = cur.shape
    ok = ((s1.ravel() == 1) & (s0.ravel() == 1) & (np.linalg.norm(p0 - pts, axis=1) < 1.0)
          & (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h))
    return p1, ok


def parallax_deg(x1, x2, R21):
    r1 = np.c_[x1, np.ones(len(x1))] @ R21.T
    r2 = np.c_[x2, np.ones(len(x2))]
    c = np.sum(r1 * r2, axis=1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def triangulate(K, T1_cw, T2_cw, p1, p2):
    """World points plus a validity mask (depth, reprojection, parallax)."""
    x1, x2 = normalize(np.float64(p1), K), normalize(np.float64(p2), K)
    X = cv2.triangulatePoints(T1_cw[:3], T2_cw[:3], x1.T, x2.T)
    X = (X[:3] / np.where(np.abs(X[3]) < 1e-12, 1e-12, X[3])).T
    ok = np.isfinite(X).all(axis=1)
    for T, p in ((T1_cw, p1), (T2_cw, p2)):
        pc = X @ T[:3, :3].T + T[:3, 3]
        z = np.where(np.abs(pc[:, 2]) < 1e-12, 1e-12, pc[:, 2])
        uv = (pc / z[:, None]) @ K.T
        ok &= (pc[:, 2] > 0) & (np.linalg.norm(uv[:, :2] - p, axis=1) < REPROJ_PX)
    R21 = T2_cw[:3, :3] @ T1_cw[:3, :3].T
    ok &= parallax_deg(x1, x2, R21) > NEW_POINT_PARALLAX
    return X, ok


def to_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


# ---------------------------------------------------------------- odometry
def run_segment(frames, K, masks, start):
    """Return ({frame: T_wc}, stats rows, first frame that was not tracked)."""
    n = len(frames)
    ref = detect(frames[start], masks(start), [])
    cur = ref.copy()
    alive = np.ones(len(ref), bool)

    # --- initialisation: follow the start features until there is enough parallax
    init = None
    for i in range(start + 1, n):
        nxt, ok = klt(frames[i - 1], frames[i], cur[alive])
        idx = np.flatnonzero(alive)
        cur[idx] = nxt
        alive[idx] = ok
        if alive.sum() < 100:
            break
        a, b = normalize(np.float64(ref[alive]), K), normalize(np.float64(cur[alive]), K)
        cv2.setRNGSeed(0)
        E, inl = cv2.findEssentialMat(a, b, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.0 / K[0, 0])
        if E is None:
            continue
        keep = inl.ravel() > 0
        R, t = cv2.recoverPose(E[:3], a[keep], b[keep], np.eye(3), distanceThresh=1e6)[1:3]
        if np.median(parallax_deg(a[keep], b[keep], R)) < INIT_PARALLAX:
            continue
        T2 = to_T(R, t)
        X, good = triangulate(K, np.eye(4), T2, ref[alive], cur[alive])
        good &= keep
        if good.sum() >= 60:
            init = (i, T2, X, good)
            break
    if init is None:
        return {}, [], start + 1

    i0, T_cw, X, good = init
    pts = cur[alive].copy()
    lm = np.full((len(pts), 3), np.nan)
    lm[good] = X[good]
    kf_pts, kf_T = pts.copy(), [T_cw] * len(pts)   # where each track was first seen (or last keyframe)
    kf_R = T_cw[:3, :3]
    poses = {start: np.eye(4), i0: np.linalg.inv(T_cw)}
    stats = [{"frame": i0, "landmarks": int(good.sum()), "pnp_inliers": int(good.sum()), "keyframe": True}]

    def pnp(p, X3, guess):
        if len(p) < MIN_PNP:
            return None
        rvec, tvec = cv2.Rodrigues(guess[:3, :3])[0], guess[:3, 3:].copy()
        cv2.setRNGSeed(0)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            X3, np.float64(p), K, None, rvec, tvec, useExtrinsicGuess=True, iterationsCount=200,
            reprojectionError=REPROJ_PX, confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inl is None or len(inl) < MIN_PNP:
            return None
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(X3[inl], np.float64(p)[inl], K, None, rvec, tvec)
        return to_T(cv2.Rodrigues(rvec)[0], tvec), inl

    # frames between start and i0: localise them against the initial map
    back_pts, back_lm, T_back = ref[alive][good], lm[good], np.eye(4)
    tmp = back_pts.copy()
    ok_all = np.ones(len(tmp), bool)
    for i in range(start + 1, i0):
        tmp2, ok = klt(frames[i - 1], frames[i], tmp)
        tmp, ok_all = tmp2, ok_all & ok
        res = pnp(tmp[ok_all], back_lm[ok_all], T_back)
        if res:
            T_back = res[0]
            poses[i] = np.linalg.inv(T_back)
            stats.append({"frame": i, "landmarks": int(ok_all.sum()), "pnp_inliers": len(res[1]), "keyframe": False})

    # --- tracking
    for i in range(i0 + 1, n):
        nxt, ok = klt(frames[i - 1], frames[i], pts)
        pts, lm, kf_pts = nxt[ok], lm[ok], kf_pts[ok]
        kf_T = [T for T, k in zip(kf_T, ok) if k]
        has = np.flatnonzero(~np.isnan(lm[:, 0]))
        res = pnp(pts[has], lm[has], T_cw)
        if res is None:
            return poses, stats, i
        T_cw, inl = res
        poses[i] = np.linalg.inv(T_cw)
        lm[np.setdiff1d(has, has[inl])] = np.nan   # drop outliers (moving hands, objects)

        has = np.flatnonzero(~np.isnan(lm[:, 0]))
        R21 = T_cw[:3, :3] @ kf_R.T
        par = np.median(parallax_deg(normalize(np.float64(kf_pts[has]), K),
                                     normalize(np.float64(pts[has]), K), R21))
        is_kf = bool(par > KF_PARALLAX or len(has) < 150)
        if is_kf:
            for T1 in {id(T): T for T in kf_T}.values():
                cand = np.array([k for k in range(len(pts)) if kf_T[k] is T1 and np.isnan(lm[k, 0])], int)
                if len(cand) == 0:
                    continue
                X, good = triangulate(K, T1, T_cw, kf_pts[cand], pts[cand])
                lm[cand[good]] = X[good]
            # tracks that now have landmarks restart here; young unmapped tracks keep their origin
            for k in np.flatnonzero(~np.isnan(lm[:, 0])):
                kf_pts[k], kf_T[k] = pts[k], T_cw
            new = detect(frames[i], masks(i), pts)
            new = new[: max(0, N_FEATURES - len(pts))]
            pts = np.vstack([pts, new]).astype(np.float32)
            lm = np.vstack([lm, np.full((len(new), 3), np.nan)])
            kf_pts = np.vstack([kf_pts, new]).astype(np.float32)
            kf_T += [T_cw] * len(new)
            kf_R = T_cw[:3, :3]
        stats.append({"frame": i, "landmarks": int((~np.isnan(lm[:, 0])).sum()),
                      "pnp_inliers": len(inl), "keyframe": is_kf})
    return poses, stats, n


def run_vo(frames, K, masks):
    segments, start = [], 0
    while start < len(frames) - 5:
        poses, stats, nxt = run_segment(frames, K, masks, start)
        if len(poses) > 10:
            segments.append((poses, stats))
        start = max(nxt, start + 1)
    return segments


# ---------------------------------------------------------------- evaluation
def align(est, ref, calib):
    """Sim(3) from calibration frames only. Rotation from orientations, which stays
    well defined even when the calibration camera path is nearly a straight line."""
    U, _, Vt = np.linalg.svd(sum(ref[i][:3, :3] @ est[i][:3, :3].T for i in calib))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    P = np.array([est[i][:3, 3] for i in calib]) @ R.T
    Q = np.array([ref[i][:3, 3] for i in calib])
    P0, Q0 = P - P.mean(0), Q - Q.mean(0)
    s = float((P0 * Q0).sum() / (P0 ** 2).sum())
    t = Q.mean(0) - s * P.mean(0)
    return s, R, t


def evaluate(segments, T_ref, joints, calib_frac=0.3, rpe_delta=30, calib_min=30):
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(T_ref[:, :3, 3], axis=0), axis=1))]
    errors, wrists, seg_summary = [], [], []
    for sid, (poses, _) in enumerate(segments):
        ids = sorted(poses)
        nc = max(calib_min, int(calib_frac * len(ids)))
        if len(ids) < nc + 10:
            continue
        s, R, t = align(poses, T_ref, ids[:nc])
        al = {i: to_T(R @ poses[i][:3, :3], s * R @ poses[i][:3, 3] + t) for i in ids}
        for k, i in enumerate(ids):
            row = {"segment": sid, "frame": i, "split": "calib" if k < nc else "heldout",
                   "time_s": i / 30, "ref_distance_m": path[i],
                   "trans_err_m": np.linalg.norm(al[i][:3, 3] - T_ref[i][:3, 3]),
                   "rot_err_deg": rot_angle(al[i][:3, :3] @ T_ref[i][:3, :3].T),
                   **{f"vo_{a}": al[i][m, 3] for m, a in enumerate("xyz")}}
            j = i + rpe_delta
            if j in al:
                D = np.linalg.inv(np.linalg.inv(T_ref[i]) @ T_ref[j]) @ (np.linalg.inv(al[i]) @ al[j])
                row["rpe_trans_m"] = np.linalg.norm(D[:3, 3])
                row["rpe_rot_deg"] = rot_angle(D[:3, :3])
            errors.append(row)
            T_cw_ref = np.linalg.inv(T_ref[i])
            for hand in ("leftHand", "rightHand"):
                if hand not in joints:
                    continue
                p_ref = joints[hand][i]
                p_cam = T_cw_ref[:3, :3] @ p_ref + T_cw_ref[:3, 3]   # identical observation for both
                p_vo = al[i][:3, :3] @ p_cam + al[i][:3, 3]
                wrists.append({"segment": sid, "frame": i, "split": row["split"], "hand": hand,
                               **{f"ref_{a}": p_ref[m] for m, a in enumerate("xyz")},
                               **{f"vo_{a}": p_vo[m] for m, a in enumerate("xyz")},
                               "diff_m": np.linalg.norm(p_vo - p_ref)})
        E = pd.DataFrame([e for e in errors if e["segment"] == sid and e["split"] == "heldout"])
        seg_summary.append({
            "segment": sid, "frames": len(ids), "calib_frames": nc, "scale": s,
            "heldout_ate_rmse_m": float(np.sqrt((E.trans_err_m ** 2).mean())),
            "heldout_rot_err_median_deg": float(E.rot_err_deg.median()),
            "rpe_trans_rmse_m": float(np.sqrt((E.rpe_trans_m ** 2).mean())) if "rpe_trans_m" in E else None,
            "rpe_rot_median_deg": float(E.rpe_rot_deg.median()) if "rpe_rot_deg" in E else None,
            # if this is tiny, the scale estimate (and so ATE) is unreliable
            "calib_ref_extent_m": float(np.ptp(T_ref[ids[:nc], :3, 3], axis=0).max()),
        })
    return pd.DataFrame(errors), pd.DataFrame(wrists), seg_summary


def plots(err, wr, T_ref, out):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(T_ref[:, 0, 3], T_ref[:, 2, 3], "k", label="ARKit reference")
    for sid, e in err.groupby("segment"):
        ax.plot(e.vo_x, e.vo_z, label=f"VO segment {sid}")
    ax.set(xlabel="x (m)", ylabel="z (m)", title="Camera path, top view")
    ax.axis("equal"); ax.legend(); fig.savefig(out / "trajectory_comparison.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for sid, e in err.groupby("segment"):
        axes[0].plot(e.time_s, 100 * e.trans_err_m, label=f"segment {sid}")
        axes[1].plot(e.time_s, e.rot_err_deg)
        cut = e[e.split == "heldout"].time_s.min()
        for a in axes:
            a.axvline(cut, ls="--", c="gray")
    axes[0].set_ylabel("position error (cm)"); axes[1].set_ylabel("rotation error (deg)")
    axes[1].set_xlabel("time (s); dashed line = end of calibration"); axes[0].legend()
    fig.savefig(out / "drift_over_time.png", dpi=150); plt.close(fig)

    if wr.empty:
        return
    hands = sorted(wr.hand.unique())
    fig, axes = plt.subplots(len(hands), 1, figsize=(9, 3 * len(hands)), sharex=True, squeeze=False)
    for a, h in zip(axes[:, 0], hands):
        for sid, g in wr[wr.hand == h].groupby("segment"):
            a.plot(g.frame / 30, 100 * g.diff_m, label=f"segment {sid}")
        a.set(ylabel="difference (cm)", title=h)
    axes[-1, 0].set_xlabel("time (s)"); axes[0, 0].legend()
    fig.savefig(out / "wrist_trajectory_comparison.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--out", default="output/camera_motion")
    ap.add_argument("--no-hand-mask", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    K, T_wc, joints = load_hdf5(a.hdf5)
    frames = read_frames(a.video)
    n = min(len(frames), len(T_wc))
    frames, T_wc = frames[:n], T_wc[:n]
    joints = {k: v[:n] for k, v in joints.items()}
    ax = check_axis_convention(K, T_wc, joints, frames[0].shape)
    if ax["flip_yz"]["in_image"] > ax["as_stored"]["in_image"]:
        T_wc = T_wc @ FLIP
    # The mask uses camera-frame joint positions only, never camera motion.
    masks = (lambda i: None) if a.no_hand_mask else (lambda i: hand_mask(K, T_wc, joints, i, frames[i].shape))

    segments = run_vo(frames, K, masks)
    if not segments:
        raise SystemExit("VO never initialised: not enough parallax or features.")
    pd.DataFrame([{"segment": s, "frame": i, **{f"T{r}{c}": T[r, c] for r in range(4) for c in range(4)}}
                  for s, (p, _) in enumerate(segments) for i, T in sorted(p.items())]
                 ).to_parquet(out / "estimated_poses.parquet")   # raw, unaligned, arbitrary scale
    pd.DataFrame([{"segment": s, **r} for s, (_, st) in enumerate(segments) for r in st]
                 ).to_parquet(out / "tracking_statistics.parquet")

    err, wr, seg = evaluate(segments, T_wc, joints)
    tracked = len({i for p, _ in segments for i in p})
    summary = {"reference": "ARKit camera-pose reference (not independent ground truth)",
               "frames": n, "tracked_frames": tracked, "tracking_rate": tracked / n,
               "lost_frames": n - tracked, "segments": seg}
    if len(err):
        err.to_parquet(out / "pose_errors.parquet")
        wr.to_parquet(out / "wrist_comparison.parquet")
        held = wr[wr.split == "heldout"] if len(wr) else wr
        summary["wrist_heldout_diff_m"] = {h: {"median": float(g.diff_m.median()), "max": float(g.diff_m.max())}
                                           for h, g in (held.groupby("hand") if len(held) else [])}
        plots(err, wr, T_wc, out)
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
