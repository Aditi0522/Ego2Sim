"""Stage 4A.4 (steps 1-6): sparse monocular VO, frame-convention audit, held-out evaluation, wrist sensitivity.

Run:   python vo_pipeline.py --video basic_fold/19.mp4 --hdf5 basic_fold/19.hdf5 --out output/camera_motion
Needs: opencv-python, numpy, h5py, pandas, pyarrow, matplotlib, and stage4a4_diagnostics.py alongside
       (the file your v1 imported as `diagnostic`; both names are accepted).

Conventions (everything below is OpenCV camera axes: x right, y down, z forward):
  T_cw  world->camera      X_c = R X_w + t
  T_wc  camera->world      camera centre = T_wc[:3, 3]
  recoverPose(E, a, b)     returns (R, t) with x2 = R x1 + t, i.e. T_c2<-c1 = T_cw of camera 2
                           when camera 1 is the world frame. |t| = 1 (scale is arbitrary).
  VO world frame           camera of the first frame of each segment. Each segment has its own scale:
                           scale == metric baseline between the segment's start frame and init frame.

No bundle adjustment. After a tracking loss a new segment starts with its own unknown scale.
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

INIT_PARALLAX = 1.5   # deg (median, after removing estimated rotation) needed to initialise the map
KF_PARALLAX = 1.5     # deg, triggers a new keyframe
NEW_POINT_PARALLAX = 1.0
REPROJ_PX = 2.0
MIN_PNP = 20
N_FEATURES = 2000
FPS = 30.0


# ---------------------------------------------------------------- small helpers
def normalize(pts, K):
    return cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), K, None).reshape(-1, 2)


def rot_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def vec_angle(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1))))


def to_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.ravel(t)
    return T


def inv_T(T):
    R = T[:3, :3]
    return to_T(R.T, -R.T @ T[:3, 3])


# ---------------------------------------------------------------- geometry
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
    """Angle between ray 1 rotated into camera 2 and ray 2 (normalised coords): translation-induced parallax."""
    r1 = np.c_[x1, np.ones(len(x1))] @ R21.T
    r2 = np.c_[x2, np.ones(len(x2))]
    c = np.sum(r1 * r2, axis=1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def triangulate(K, T1_cw, T2_cw, p1, p2):
    """World points (frame in which T1_cw/T2_cw are defined) plus a validity mask.
    Projection matrices act on *normalised* coordinates, hence no K in P."""
    x1, x2 = normalize(p1, K), normalize(p2, K)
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


def two_view_init(p_ref, p_cur, K, init_parallax=None):
    """Essential matrix -> recoverPose -> triangulate. Returns dict (T2 = T_cw of cur camera,
    world = ref camera) or None. Factored out of run_segment so it can be unit-tested."""
    init_parallax = INIT_PARALLAX if init_parallax is None else init_parallax
    a, b = normalize(p_ref, K), normalize(p_cur, K)
    cv2.setRNGSeed(0)
    E, inl = cv2.findEssentialMat(a, b, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=1.0 / K[0, 0])
    if E is None or inl is None or E.shape[0] < 3:
        return None
    keep = inl.ravel() > 0
    if keep.sum() < 20:
        return None
    R, t = cv2.recoverPose(E[:3], a[keep], b[keep], np.eye(3), distanceThresh=1e6)[1:3]
    par = float(np.median(parallax_deg(a[keep], b[keep], R)))
    if par < init_parallax:
        return None
    T2 = to_T(R, t)
    X, good = triangulate(K, np.eye(4), T2, p_ref, p_cur)
    good &= keep
    if good.sum() < 60:
        return None
    # recorded, NOT used as a gate: planar table scenes legitimately have a high H/E ratio
    H, hm = cv2.findHomography(p_ref[keep], p_cur[keep], cv2.RANSAC, 1.0)
    h_ratio = float(hm.sum() / keep.sum()) if hm is not None else float("nan")
    return {"T2": T2, "X": X, "good": good, "parallax_deg": par, "h_ratio": h_ratio, "n_inliers": int(keep.sum())}


def pnp_pose(K, p, X3, guess):
    """PnP-RANSAC + LM refinement. Returns (T_cw, inlier indices) or None. T_cw is world->camera."""
    if len(p) < MIN_PNP:
        return None
    rvec, tvec = cv2.Rodrigues(guess[:3, :3])[0], guess[:3, 3:].copy()
    cv2.setRNGSeed(0)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        np.ascontiguousarray(X3, np.float64), np.ascontiguousarray(p, np.float64), K, None, rvec, tvec,
        useExtrinsicGuess=True, iterationsCount=200, reprojectionError=REPROJ_PX, confidence=0.999,
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inl is None or len(inl) < MIN_PNP:
        return None
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(np.ascontiguousarray(X3[inl], np.float64),
                                      np.ascontiguousarray(np.float64(p)[inl]), K, None, rvec, tvec)
    T = to_T(cv2.Rodrigues(rvec)[0], tvec)
    if np.median((X3[inl] @ T[:3, :3].T + T[:3, 3])[:, 2]) <= 0:   # landmarks behind the camera: reject
        return None
    return T, inl


# ---------------------------------------------------------------- odometry
def run_segment(frames, K, masks, start, init_parallax=None):
    """Return ({frame: T_wc}, stats rows, first untracked frame, info).
    info: 'init' (audit data about the initial pair) and 'end' (why the segment stopped)."""
    n = len(frames)
    ref = detect(frames[start], masks(start), [])
    cur = ref.copy()
    alive = np.ones(len(ref), bool)
    info = {"start": start}

    init = None
    for i in range(start + 1, n):
        nxt, ok = klt(frames[i - 1], frames[i], cur[alive])
        idx = np.flatnonzero(alive)
        cur[idx] = nxt
        alive[idx] = ok
        if alive.sum() < 100:
            info["end"] = {"frame": i, "reason": "init_features_lost", "alive": int(alive.sum())}
            return {}, [], i, info          # features died: restart where they died, not at start+1
        res = two_view_init(ref[alive], cur[alive], K, init_parallax)
        if res is not None:
            init = (i, res)
            break
    if init is None:
        info["end"] = {"frame": n, "reason": "init_no_parallax"}
        return {}, [], start + 1, info

    i0, res = init
    T_cw, X, good = res["T2"], res["X"], res["good"]
    info["init"] = {"start": start, "frame": i0, "parallax_deg": res["parallax_deg"], "h_ratio": res["h_ratio"],
                    "n_inliers": res["n_inliers"], "n_landmarks": int(good.sum()),
                    "t_unit": T_cw[:3, 3].tolist()}
    pts = cur[alive].copy()
    lm = np.full((len(pts), 3), np.nan)
    lm[good] = X[good]
    kf_pts, kf_T = pts.copy(), [T_cw] * len(pts)
    kf_R = T_cw[:3, :3]
    poses = {start: np.eye(4), i0: inv_T(T_cw)}       # T_wc; world = camera of `start`
    stats = [{"frame": i0, "landmarks": int(good.sum()), "pnp_inliers": int(good.sum()), "keyframe": True}]

    # frames between start and i0: localise against the initial map
    back_pts, back_lm, T_back = ref[alive][good], lm[good], np.eye(4)
    tmp, ok_all = back_pts.copy(), np.ones(len(back_pts), bool)
    for i in range(start + 1, i0):
        tmp, ok = klt(frames[i - 1], frames[i], tmp)
        ok_all &= ok
        r = pnp_pose(K, tmp[ok_all], back_lm[ok_all], T_back)
        if r:
            T_back = r[0]
            poses[i] = inv_T(T_back)
            stats.append({"frame": i, "landmarks": int(ok_all.sum()), "pnp_inliers": len(r[1]), "keyframe": False})

    for i in range(i0 + 1, n):
        nxt, ok = klt(frames[i - 1], frames[i], pts)
        pts, lm, kf_pts = nxt[ok], lm[ok], kf_pts[ok]
        kf_T = [T for T, k in zip(kf_T, ok) if k]
        has = np.flatnonzero(~np.isnan(lm[:, 0]))
        r = pnp_pose(K, pts[has], lm[has], T_cw)
        if r is None:
            info["end"] = {"frame": i, "reason": "pnp_failed", "tracked_pts": int(len(pts)),
                           "with_landmarks": int(len(has))}
            return poses, stats, i, info
        T_cw, inl = r
        poses[i] = inv_T(T_cw)                        # PnP gives world->camera; store camera->world
        lm[np.setdiff1d(has, has[inl])] = np.nan

        has = np.flatnonzero(~np.isnan(lm[:, 0]))
        R21 = T_cw[:3, :3] @ kf_R.T
        par = np.median(parallax_deg(normalize(kf_pts[has], K), normalize(pts[has], K), R21))
        is_kf = bool(par > KF_PARALLAX or len(has) < 150)
        if is_kf:
            for T1 in {id(T): T for T in kf_T}.values():
                cand = np.array([k for k in range(len(pts)) if kf_T[k] is T1 and np.isnan(lm[k, 0])], int)
                if len(cand) == 0:
                    continue
                Xn, g = triangulate(K, T1, T_cw, kf_pts[cand], pts[cand])
                lm[cand[g]] = Xn[g]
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
    info["end"] = {"frame": n, "reason": "end_of_video"}
    return poses, stats, n, info


def run_vo(frames, K, masks, init_parallax=None):
    segments, start = [], 0
    while start < len(frames) - 5:
        poses, stats, nxt, info = run_segment(frames, K, masks, start, init_parallax)
        if len(poses) > 10:
            segments.append({"poses": poses, "stats": stats, "info": info})
        start = max(nxt, start + 1)
    return segments


# ---------------------------------------------------------------- step 1: alignment-free frame audit
def audit_segment(poses, T_ref):
    """Frame-convention test with NO fitted alignment.
    Both trajectories are expressed relative to the segment's first camera, which they share by construction:
        est_rel[i] = poses[i]               (VO world == first camera)
        ref_rel[i] = inv(T_ref[start]) @ T_ref[i]
    If every frame/sign convention in VO is right, then
        rotations agree directly (no rotation alignment needed), and
        translations are positively proportional: s_free = <t_est, t_ref> / <t_est, t_est> > 0.
    A negative s_free here means a genuine VO/reference disagreement, not an alignment artefact."""
    ids = sorted(poses)
    s0 = ids[0]
    Tinv0 = inv_T(T_ref[s0])
    rot_err, te, tr = [], [], []
    for i in ids[1:]:
        ref_rel = Tinv0 @ T_ref[i]
        rot_err.append(rot_angle(poses[i][:3, :3] @ ref_rel[:3, :3].T))
        te.append(poses[i][:3, 3]); tr.append(ref_rel[:3, 3])
    te, tr = np.array(te), np.array(tr)
    dot = (te * tr).sum()
    s_free = float(dot / max((te ** 2).sum(), 1e-18))
    cos = (te * tr).sum(1) / np.maximum(np.linalg.norm(te, axis=1) * np.linalg.norm(tr, axis=1), 1e-18)
    # same test with the sign flipped and with the Y/Z-flip convention, to say *which* alternative fits better
    flip = np.diag([1.0, -1.0, -1.0])
    return {"frames": len(ids), "rot_err_median_deg": float(np.median(rot_err)),
            "rot_err_p90_deg": float(np.percentile(rot_err, 90)),
            "s_free": s_free, "frac_positive_dot": float((cos > 0).mean()),
            "median_cos": float(np.median(cos)),
            "ref_path_extent_m": float(np.ptp(tr, axis=0).max()),
            "s_free_if_t_flipped_yz": float((te @ flip * tr).sum() / max((te ** 2).sum(), 1e-18))}


def audit_init(seg, T_ref):
    """Compare the initial pair (start -> i0) with the reference relative pose."""
    d = seg["info"].get("init")
    if not d:
        return None
    ref_rel = inv_T(T_ref[d["start"]]) @ T_ref[d["frame"]]          # camera i0 -> camera start
    est_rel = seg["poses"][d["frame"]]
    out = {"start": d["start"], "i0": d["frame"],
           "ref_baseline_m": float(np.linalg.norm(ref_rel[:3, 3])),
           "rot_err_deg": rot_angle(est_rel[:3, :3] @ ref_rel[:3, :3].T),
           "t_dir_err_deg": vec_angle(est_rel[:3, 3], ref_rel[:3, 3]),
           "parallax_deg": d["parallax_deg"], "h_ratio": d["h_ratio"], "n_landmarks": d["n_landmarks"]}
    # implied scene depth = baseline / tan(parallax): a sanity check on whether "1.5 deg" is believable
    out["implied_depth_m"] = out["ref_baseline_m"] / max(np.tan(np.radians(d["parallax_deg"])), 1e-9)
    return out


# ---------------------------------------------------------------- evaluation
def align(est, ref, calib):
    """Sim(3) from calibration frames only. Rotation from orientations (well defined for near-straight paths).
    Returns dict; s <= 0 means the translation alignment is INVALID and must not be used or clamped."""
    U, _, Vt = np.linalg.svd(sum(ref[i][:3, :3] @ est[i][:3, :3].T for i in calib))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    P = np.array([est[i][:3, 3] for i in calib]) @ R.T
    Q = np.array([ref[i][:3, 3] for i in calib])
    P0, Q0 = P - P.mean(0), Q - Q.mean(0)
    s = float((P0 * Q0).sum() / (P0 ** 2).sum())
    t = Q.mean(0) - s * P.mean(0)
    sv = np.linalg.svd(P0, compute_uv=False)
    h = len(calib) // 2
    half = [float((P0[sl] * Q0[sl]).sum() / max((P0[sl] ** 2).sum(), 1e-18)) for sl in (slice(0, h), slice(h, None))]
    corr = float(np.corrcoef(P0.ravel(), Q0.ravel())[0, 1])
    return {"s": s, "R": R, "t": t, "valid": s > 0, "corr": corr, "scale_halves": half,
            "path_linearity": float(sv[1] / sv[0]) if sv[0] > 0 else float("nan")}


def window_scales(poses, T_ref, ids, R, win=15):
    """Diagnostic only (uses reference over the whole segment): scale in sliding windows, rotation held fixed."""
    out = []
    for k in range(0, len(ids) - win + 1, max(1, win // 3)):
        w = ids[k:k + win]
        P = np.array([poses[i][:3, 3] for i in w]) @ R.T
        Q = np.array([T_ref[i][:3, 3] for i in w])
        P0, Q0 = P - P.mean(0), Q - Q.mean(0)
        out.append(float((P0 * Q0).sum() / max((P0 ** 2).sum(), 1e-18)))
    return out


def _rmse(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.sqrt((x ** 2).mean())) if len(x) else None


def _med(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else None


def evaluate(segments, T_ref, joints, calib_frac=0.3, calib_min=20, min_heldout=10, rpe_deltas=(5, 10, 15, 30)):
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(T_ref[:, :3, 3], axis=0), axis=1))]
    errs, rpes, wrs, summ = [], [], [], []
    for sid, seg in enumerate(segments):
        poses = seg["poses"]; ids = sorted(poses); n = len(ids)
        nc = max(calib_min, int(calib_frac * n))
        base = {"segment": sid, "frames": n, "first_frame": ids[0], "last_frame": ids[-1],
                "audit": audit_segment(poses, T_ref), "init_audit": audit_init(seg, T_ref),
                "end": seg["info"].get("end")}
        if n < nc + min_heldout:
            summ.append({**base, "status": "too_short_for_heldout", "calib_frames": min(nc, n)})
            continue
        a = align(poses, T_ref, ids[:nc])
        s, R, t, valid = a["s"], a["R"], a["t"], a["valid"]
        T0 = T_ref[ids[nc - 1]]
        al = {i: to_T(R @ poses[i][:3, :3], (s * R @ poses[i][:3, 3] + t) if valid else np.full(3, np.nan))
              for i in ids}
        for k, i in enumerate(ids):
            split = "calib" if k < nc else "heldout"
            Tr = T_ref[i]
            row = {"segment": sid, "frame": i, "split": split, "time_s": i / FPS, "ref_distance_m": path[i],
                   "since_calib_s": (i - ids[nc - 1]) / FPS,
                   "trans_err_m": np.linalg.norm(al[i][:3, 3] - Tr[:3, 3]) if valid else np.nan,
                   "rot_err_deg": rot_angle(al[i][:3, :3] @ Tr[:3, :3].T),
                   # null baseline: camera never moves after calibration (oracle: uses last calib reference pose)
                   "null_trans_m": np.linalg.norm(Tr[:3, 3] - T0[:3, 3]),
                   "null_rot_deg": rot_angle(T0[:3, :3] @ Tr[:3, :3].T),
                   **{f"vo_{c}": al[i][m, 3] for m, c in enumerate("xyz")}}
            errs.append(row)
            Tcw = inv_T(Tr)
            for hand in ("leftHand", "rightHand"):
                if hand not in joints:
                    continue
                p_ref = joints[hand][i]
                p_cam = Tcw[:3, :3] @ p_ref + Tcw[:3, 3]          # identical camera-space observation for all variants
                var = {"full": al[i][:3, :3] @ p_cam + al[i][:3, 3],
                       "rot_only": al[i][:3, :3] @ p_cam + Tr[:3, 3],     # VO rotation, reference translation
                       "trans_only": Tr[:3, :3] @ p_cam + al[i][:3, 3],   # reference rotation, VO translation
                       "static": T0[:3, :3] @ p_cam + T0[:3, 3]}
                wrs.append({"segment": sid, "frame": i, "split": split, "hand": hand,
                            "cam_to_wrist_m": float(np.linalg.norm(p_cam)),
                            **{f"diff_{k_}_m": float(np.linalg.norm(v - p_ref)) for k_, v in var.items()}})
            for d in rpe_deltas:                                 # only pairs that exist; no silent skipping
                j = i + d
                if j in al and split == "heldout":
                    Dr = inv_T(inv_T(Tr) @ T_ref[j]) @ (inv_T(al[i]) @ al[j]) if valid else None
                    Rrel = (al[i][:3, :3].T @ al[j][:3, :3]) @ (Tr[:3, :3].T @ T_ref[j][:3, :3]).T
                    rpes.append({"segment": sid, "frame_i": i, "frame_j": j, "delta": d,
                                 "rpe_trans_m": np.linalg.norm(Dr[:3, 3]) if valid else np.nan,
                                 "rpe_rot_deg": rot_angle(Rrel)})
        E = pd.DataFrame([e for e in errs if e["segment"] == sid and e["split"] == "heldout"])
        W = pd.DataFrame([w for w in wrs if w["segment"] == sid and w["split"] == "heldout"])
        summ.append({**base, "status": "ok" if valid else "invalid_scale_translation_metrics_withheld",
                     "calib_frames": nc, "heldout_frames": len(E), "scale": s, "scale_valid": valid,
                     "scale_halves": a["scale_halves"], "translation_corr": a["corr"],
                     "path_linearity": a["path_linearity"],
                     "window_scales": window_scales(poses, T_ref, ids, R),
                     "heldout_ate_rmse_m": _rmse(E.trans_err_m), "null_ate_rmse_m": _rmse(E.null_trans_m),
                     "heldout_rot_err_median_deg": _med(E.rot_err_deg), "null_rot_err_median_deg": _med(E.null_rot_deg),
                     "wrist_heldout_median_m": {h: {k_: _med(g[f"diff_{k_}_m"]) for k_ in ("full", "rot_only", "trans_only", "static")}
                                                for h, g in W.groupby("hand")} if len(W) else {},
                     "calib_ref_extent_m": float(np.ptp(T_ref[ids[:nc], :3, 3], axis=0).max())})
    return pd.DataFrame(errs), pd.DataFrame(rpes), pd.DataFrame(wrs), summ


def frame_table(frames, segments, masks, n):
    seg_of = {}
    for sid, s in enumerate(segments):
        for i in s["poses"]:
            seg_of[i] = sid
    rows = []
    for i in range(n):
        m = masks(i)
        rows.append({"frame": i, "segment": seg_of.get(i, -1), "tracked": i in seg_of,
                     "blur_lapvar": float(cv2.Laplacian(frames[i], cv2.CV_64F).var()),
                     "hand_mask_frac": float((m == 0).mean()) if m is not None else 0.0})
    return pd.DataFrame(rows)


def plots(err, wr, T_ref, ft, out):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(T_ref[:, 0, 3], T_ref[:, 2, 3], "k", label="ARKit reference")
    for sid, e in err.groupby("segment"):
        ax.plot(e.vo_x, e.vo_z, label=f"VO segment {sid}")
    ax.set(xlabel="x (m)", ylabel="z (m)", title="Camera path, top view (aligned segments only)")
    ax.axis("equal"); ax.legend(); fig.savefig(out / "trajectory_comparison.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for sid, e in err.groupby("segment"):
        axes[0].plot(e.time_s, 100 * e.trans_err_m, label=f"segment {sid}")
        axes[0].plot(e.time_s, 100 * e.null_trans_m, ":", c="gray")
        axes[1].plot(e.time_s, e.rot_err_deg); axes[1].plot(e.time_s, e.null_rot_deg, ":", c="gray")
        cut = e[e.split == "heldout"].time_s.min()
        for a in axes:
            a.axvline(cut, ls="--", c="gray")
    axes[0].set_ylabel("position error (cm)"); axes[1].set_ylabel("rotation error (deg)")
    axes[1].set_xlabel("time (s); dashed = end of calibration; dotted = static-camera null"); axes[0].legend()
    fig.savefig(out / "drift_over_time.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.scatter(ft.frame / FPS, ft.segment.where(ft.tracked, -1), s=6, c=np.where(ft.tracked, "tab:blue", "tab:red"))
    ax.set(xlabel="time (s)", ylabel="segment (-1 = lost)", title="Tracking coverage")
    fig.savefig(out / "tracking_coverage.png", dpi=150); plt.close(fig)

    if wr.empty:
        return
    hands = sorted(wr.hand.unique())
    fig, axes = plt.subplots(len(hands), 1, figsize=(9, 3 * len(hands)), sharex=True, squeeze=False)
    for a, h in zip(axes[:, 0], hands):
        g = wr[wr.hand == h]
        a.plot(g.frame / FPS, 100 * g.diff_full_m, ".", ms=3, label="full")
        a.plot(g.frame / FPS, 100 * g.diff_rot_only_m, ".", ms=3, label="rotation only")
        a.plot(g.frame / FPS, 100 * g.diff_trans_only_m, ".", ms=3, label="translation only")
        a.plot(g.frame / FPS, 100 * g.diff_static_m, ",", c="gray", label="static camera")
        a.set(ylabel="difference (cm)", title=h)
    axes[-1, 0].set_xlabel("time (s)"); axes[0, 0].legend()
    fig.savefig(out / "wrist_trajectory_comparison.png", dpi=150); plt.close(fig)


def main():
    try:
        from stage4a4_diagnostics import FLIP, check_axis_convention, hand_mask, load_hdf5, read_frames
    except ImportError:
        from diagnostic import FLIP, check_axis_convention, hand_mask, load_hdf5, read_frames
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--out", default="output/camera_motion")
    ap.add_argument("--no-hand-mask", action="store_true")
    ap.add_argument("--init-parallax", type=float, default=INIT_PARALLAX)
    ap.add_argument("--calib-min", type=int, default=20)
    ap.add_argument("--mask-radius", type=float, default=0.04, help="metres around each hand joint (cloth/objects are NOT masked)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "failure_gallery").mkdir(exist_ok=True)

    K, T_wc, joints = load_hdf5(a.hdf5)
    frames = read_frames(a.video)
    n = min(len(frames), len(T_wc))
    frames, T_wc = frames[:n], T_wc[:n]
    joints = {k: v[:n] for k, v in joints.items()}
    ax = check_axis_convention(K, T_wc, joints, frames[0].shape)
    if ax["flip_yz"]["in_image"] > ax["as_stored"]["in_image"]:
        T_wc = T_wc @ FLIP
    masks = (lambda i: None) if a.no_hand_mask else (lambda i: hand_mask(K, T_wc, joints, i, frames[i].shape, radius_m=a.mask_radius))

    segments = run_vo(frames, K, masks, a.init_parallax)
    if not segments:
        raise SystemExit("VO never initialised: not enough parallax or features.")

    pd.DataFrame([{"segment": s, "frame": i, **{f"T{r}{c}": T[r, c] for r in range(4) for c in range(4)}}
                  for s, g in enumerate(segments) for i, T in sorted(g["poses"].items())]
                 ).to_parquet(out / "estimated_poses.parquet")      # raw: camera->world, unaligned, arbitrary scale
    ft = frame_table(frames, segments, masks, n)
    st = pd.DataFrame([{"segment": s, **r} for s, g in enumerate(segments) for r in g["stats"]])
    ft.merge(st.drop(columns="segment"), on="frame", how="left").to_parquet(out / "tracking_diagnostics.parquet")
    for s, g in enumerate(segments):                                # failure gallery: last good frame before each loss
        e = g["info"].get("end", {})
        if e.get("reason") in ("pnp_failed", "init_features_lost"):
            f = max(e["frame"] - 1, 0)
            img = cv2.cvtColor(frames[f], cv2.COLOR_GRAY2BGR)
            cv2.putText(img, f"seg {s} lost at {e['frame']}: {e['reason']}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
            cv2.imwrite(str(out / "failure_gallery" / f"loss_seg{s}_f{e['frame']:04d}.png"), img)

    err, rpe, wr, seg = evaluate(segments, T_wc, joints, calib_min=a.calib_min)
    covered = {i for g in segments for i in g["poses"]}
    held = {int(f) for f in err[err.split == "heldout"].frame} if len(err) else set()
    valid_held = {int(f) for f in err[(err.split == "heldout") & err.trans_err_m.notna()].frame} if len(err) else set()
    summary = {"reference": "ARKit camera-pose reference (not independent ground truth)",
               "frames": n, "tracked_frames": len(covered), "tracking_rate": len(covered) / n,
               "lost_frames": n - len(covered), "n_segments": len(segments),
               "coverage": {"in_any_segment": len(covered) / n, "heldout_evaluated": len(held) / n,
                            "heldout_with_valid_translation": len(valid_held) / n},
               "segments": seg}
    (out / "segment_summary.json").write_text(json.dumps(seg, indent=2, default=float))
    if len(err):
        err.to_parquet(out / "trajectory_errors.parquet")
        wr.to_parquet(out / "wrist_pose_errors.parquet")
        rpe.to_parquet(out / "relative_pose_errors.parquet")
        h = err[err.split == "heldout"]
        slope = lambda g, c: float(np.polyfit(g.since_calib_s, g[c], 1)[0]) if g[c].notna().sum() > 3 else None
        summary["drift"] = {int(sid): {"trans_err_slope_m_per_s": slope(g, "trans_err_m"),
                                       "rot_err_slope_deg_per_s": slope(g, "rot_err_deg")} for sid, g in h.groupby("segment")}
        if len(rpe):
            summary["rpe_by_delta"] = {int(d): {"n": len(g), "trans_median_m": _med(g.rpe_trans_m), "rot_median_deg": _med(g.rpe_rot_deg)}
                                       for d, g in rpe.groupby("delta")}
        plots(err, wr, T_wc, ft, out)
    (out / "drift_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("frames", "tracked_frames", "coverage", "n_segments")}, indent=2))
    print("\nFRAME-CONVENTION AUDIT (alignment-free; s_free must be > 0 and frac_positive_dot near 1):")
    for s in seg:
        print(f" seg {s['segment']}: {json.dumps(s['audit'])}\n        init: {json.dumps(s['init_audit'])}")


if __name__ == "__main__":
    main()

