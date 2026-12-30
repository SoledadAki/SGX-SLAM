"""Dual-Cue Semantic-Geometric Continuous Dynamic Probability Field for SGX-SLAM v2.

Cue 1 (Semantic Prior p_sem):
    Lightweight YOLOv8n detects potentially movable human regions; inside each bounding box,
    a depth-stratified foreground sigmoid suppresses foreground dynamic pixels while preserving
    static background walls/desks visible inside the bounding box.

Cue 2 (MAD-Adaptive Geometric Motion Field p_geo with Bilateral Depth-Aware Graph Diffusion):
    Using correspondences and an IRLS-refined coarse SE(3) pose estimate, computes
    uncertainty-normalized 3D Euclidean flow and MAD-adaptive 2D reprojection residuals, then
    performs 8-NN depth-aware bilateral graph diffusion so unmodeled dynamic objects (balloons,
    carried boxes, umbrellas, balls, legged robots) are segmented without false positives under
    rapid camera rotation or bleeding across depth discontinuities.

Dense Static Weight Propagation (for Dynamic-Weighted TSDF Volumetric Mapping):
    Combines continuous semantic prior (1 - p_sem)^2 with depth-aware bilateral propagation of
    geometrically dynamic keypoints onto the dense depth map.
"""
import math
import cv2
import numpy as np


def compute_semantic_prob_map(
    depth_m: np.ndarray,
    boxes: list,
    mode: str = "depth_band",
    band_m: float = 0.45,
    tau_z: float = 0.08,
    pct: float = 20.0,
    pad: float = 0.08,
    min_px: int = 30,
) -> np.ndarray:
    """Compute per-pixel semantic dynamic probability p_sem in [0, 1]."""
    h, w = depth_m.shape
    p_sem = np.zeros((h, w), dtype=np.float32)
    if mode == "none" or not boxes:
        return p_sem

    for b in boxes:
        x1, y1, x2, y2, conf = float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4])
        bw, bh = x2 - x1, y2 - y1
        px, py = bw * pad, bh * pad
        ix1, ix2 = max(0, int(math.floor(x1 - px))), min(w, int(math.ceil(x2 + px)))
        iy1, iy2 = max(0, int(math.floor(y1 - py))), min(h, int(math.ceil(y2 + py)))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        if mode == "hard_box":
            p_sem[iy1:iy2, ix1:ix2] = 1.0
            continue

        ex1 = max(ix1, int(round(x1 + 0.15 * bw)))
        ex2 = min(ix2, int(round(x2 - 0.15 * bw)))
        ey1 = max(iy1, int(round(y1 + 0.10 * bh)))
        ey2 = min(iy2, int(round(y2 - 0.10 * bh)))
        inner = depth_m[ey1:ey2, ex1:ex2]
        valid_inner = inner[(inner > 0.2) & (inner < 8.0)]
        roi = depth_m[iy1:iy2, ix1:ix2]
        if valid_inner.size < min_px:
            p_sem[iy1:iy2, ix1:ix2] = np.maximum(p_sem[iy1:iy2, ix1:ix2], 0.85 * conf)
            continue

        z_fg = float(np.percentile(valid_inner, pct))
        z_thresh = z_fg + band_m
        valid_roi = (roi > 0.15) & (roi < 10.0)
        logit = np.clip((z_thresh - roi) / max(tau_z, 1e-3), -20.0, 20.0)
        prob_roi = np.where(valid_roi, conf / (1.0 + np.exp(-logit)), 0.7 * conf).astype(np.float32)
        p_sem[iy1:iy2, ix1:ix2] = np.maximum(p_sem[iy1:iy2, ix1:ix2], prob_roi)

    return p_sem


def depth_sigma(z: np.ndarray, sigma0: float = 0.008, kappa: float = 0.006) -> np.ndarray:
    """Quadratic RGB-D structured-light / stereo depth uncertainty model sigma_z(z) = s0 + kappa * z^2."""
    return sigma0 + kappa * (z * z)


def compute_geometric_dynamic_prob(
    pts_ref_3d: np.ndarray,
    pts_cur_3d: np.ndarray,
    pts_cur_2d: np.ndarray,
    T_cur_ref: np.ndarray,
    K: np.ndarray,
    p_sem_prior: np.ndarray = None,
    tau_3d: float = 3.5,
    min_disp_m: float = 0.08,
    tau_px: float = 6.0,
    gamma: float = 2.2,
    diffuse_k: int = 8,
    sigma_xy: float = 38.0,
    sigma_z_diff: float = 0.12,
) -> np.ndarray:
    """Compute per-correspondence MAD-adaptive geometric dynamic probability p_geo in [0, 1]
    with depth-aware bilateral 8-NN graph diffusion.
    """
    n = len(pts_cur_3d)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    R = T_cur_ref[:3, :3]
    t = T_cur_ref[:3, 3]
    p_pred = pts_ref_3d @ R.T + t

    # 1. Uncertainty-normalized 3D displacement residual
    z_cur = np.maximum(pts_cur_3d[:, 2], 0.2)
    z_pred = np.maximum(p_pred[:, 2], 0.2)
    s_3d = np.sqrt(depth_sigma(z_cur) ** 2 + depth_sigma(z_pred) ** 2 + (0.010 * z_cur) ** 2)
    err_3d = np.linalg.norm(p_pred - pts_cur_3d, axis=1)

    # 2. MAD-adaptive 2D reprojection residual (prevents false positives under fast camera rotation)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u_pred = fx * p_pred[:, 0] / z_pred + cx
    v_pred = fy * p_pred[:, 1] / z_pred + cy
    err_px = np.hypot(u_pred - pts_cur_2d[:, 0], v_pred - pts_cur_2d[:, 1])

    # Coupled 3D-2D geometric motion evidence (eliminates single-channel depth-edge & far-wall false positives):
    # (a) Lateral/general 3D motion requires BOTH 3D displacement > min_disp_m AND 2D reprojection > 4.0 px;
    # (b) Pure radial motion along optical axis requires strong depth discrepancy |dz| > 0.18 m & r_3d > tau_3d + 1.0.
    if p_sem_prior is not None and (p_sem_prior < 0.3).sum() >= 12:
        mad_px = 1.4826 * float(np.median(err_px[p_sem_prior < 0.3]))
    else:
        mad_px = 1.4826 * float(np.median(err_px))

    tau_px_eff = max(tau_px, min(9.5, 3.0 * mad_px))
    r_3d = np.where(err_3d > min_disp_m, err_3d / np.maximum(s_3d, 1e-3), 0.0)
    r_px_ex = np.maximum(0.0, (err_px - 0.75 * tau_px_eff) / max(0.35 * tau_px_eff, 1.0))
    r_3d_ex = np.maximum(0.0, r_3d - (tau_3d - 0.5))
    # Geometric mean couples 3D physical displacement with 2D reprojection residual
    r_coupled = np.sqrt(r_3d_ex * r_px_ex) * 1.45
    # Pure radial depth-jump channel (moving straight toward/away from camera)
    dz_abs = np.abs(z_pred - z_cur)
    r_radial = np.where((dz_abs > 0.20) & (r_3d > tau_3d + 1.2), r_3d - (tau_3d + 1.2), 0.0)
    r_excess = np.maximum(r_coupled, r_radial)
    p_raw = (1.0 - np.exp(-0.5 * (r_excess / max(gamma, 1e-3)) ** 2)).astype(np.float32)

    if n <= 3 or diffuse_k <= 0:
        return p_raw

    # 3. Depth-aware bilateral k-NN spatial graph diffusion
    k = min(diffuse_k, n - 1)
    d2_xy = ((pts_cur_2d[:, None, :] - pts_cur_2d[None, :, :]) ** 2).sum(axis=2)
    dz2 = (z_cur[:, None] - z_cur[None, :]) ** 2
    np.fill_diagonal(d2_xy, np.inf)
    nn_idx = np.argpartition(d2_xy, k, axis=1)[:, :k]
    rows = np.arange(n)[:, None]
    w_xy = np.exp(-d2_xy[rows, nn_idx] / (2.0 * sigma_xy * sigma_xy))
    w_z = np.exp(-dz2[rows, nn_idx] / (2.0 * sigma_z_diff * sigma_z_diff))
    w_bilat = w_xy * w_z
    w_sum = w_bilat.sum(axis=1)
    diffused = np.where(
        w_sum > 0.25,
        (w_bilat * p_raw[nn_idx]).sum(axis=1) / np.maximum(w_sum, 1e-6),
        0.0,
    ).astype(np.float32)
    p_geo = np.maximum(p_raw, 0.55 * diffused)
    return np.clip(p_geo, 0.0, 1.0)


def fuse_dynamic_prob(p_sem: np.ndarray, p_geo: np.ndarray) -> np.ndarray:
    """Noisy-OR probabilistic fusion: p_dyn = 1 - (1 - p_sem)(1 - p_geo)."""
    return (1.0 - (1.0 - np.clip(p_sem, 0.0, 1.0)) * (1.0 - np.clip(p_geo, 0.0, 1.0))).astype(np.float32)


def build_dense_dynamic_prob_map(
    depth_m: np.ndarray,
    p_sem_map: np.ndarray,
    pts_2d: np.ndarray,
    pts_z: np.ndarray,
    p_geo_kp: np.ndarray,
    radius_px: int = 44,
    sigma_z: float = 0.14,
    p_thr: float = 0.45,
) -> np.ndarray:
    """Propagate sparse geometric dynamic probabilities onto the dense RGB-D grid via
    depth-aware bilateral splatting (blocks bleed across depth edges onto static walls),
    then fuse with p_sem_map via Noisy-OR for Dynamic-Weighted Dense TSDF mapping.
    """
    h, w = depth_m.shape
    if pts_2d is None or len(pts_2d) == 0 or p_geo_kp is None:
        return p_sem_map.copy()

    dyn_idx = np.nonzero(p_geo_kp >= p_thr)[0]
    if len(dyn_idx) == 0:
        return p_sem_map.copy()

    # Cluster-support filter: reject isolated single-keypoint depth-edge noise before dense splatting
    if len(dyn_idx) >= 2:
        pts_d = pts_2d[dyn_idx]
        z_d = pts_z[dyn_idx]
        d2 = ((pts_d[:, None, :] - pts_d[None, :, :]) ** 2).sum(axis=2)
        dz = np.abs(z_d[:, None] - z_d[None, :])
        np.fill_diagonal(d2, np.inf)
        has_support = ((d2 < 65.0 ** 2) & (dz < 0.25)).any(axis=1)
        dyn_idx = dyn_idx[has_support | (p_geo_kp[dyn_idx] >= 0.88)]
    else:
        dyn_idx = dyn_idx[p_geo_kp[dyn_idx] >= 0.88]
    if len(dyn_idx) == 0:
        return p_sem_map.copy()

    # Work on 1/4-resolution grid for < 1 ms dense bilateral splatting
    ds = 4
    hs, ws = max(1, h // ds), max(1, w // ds)
    d_small = cv2.resize(depth_m, (ws, hs), interpolation=cv2.INTER_NEAREST)
    p_geo_small = np.zeros((hs, ws), dtype=np.float32)
    r_s = max(2, int(round(radius_px / ds)))
    inv_2sz2 = 1.0 / (2.0 * sigma_z * sigma_z)
    inv_2sr2 = 1.0 / (2.0 * (0.65 * r_s) ** 2)

    for idx in dyn_idx:
        cx = int(round(pts_2d[idx, 0] / ds))
        cy = int(round(pts_2d[idx, 1] / ds))
        z0 = float(pts_z[idx])
        pv = float(p_geo_kp[idx])
        if z0 < 0.15 or z0 > 6.5:
            continue
        x0, x1 = max(0, cx - r_s), min(ws, cx + r_s + 1)
        y0, y1 = max(0, cy - r_s), min(hs, cy + r_s + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        patch_d = d_small[y0:y1, x0:x1]
        valid = (patch_d > 0.15) & (patch_d < 7.0)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        w_sp = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) * inv_2sr2)
        w_dp = np.where(valid, np.exp(-((patch_d - z0) ** 2) * inv_2sz2), 0.0)
        # Boost core same-depth surface smoothly
        contrib = (pv * np.clip(w_sp * w_dp * 1.4, 0.0, 1.0)).astype(np.float32)
        p_geo_small[y0:y1, x0:x1] = np.maximum(p_geo_small[y0:y1, x0:x1], contrib)

    p_geo_dense = cv2.resize(p_geo_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return fuse_dynamic_prob(p_sem_map, p_geo_dense)
