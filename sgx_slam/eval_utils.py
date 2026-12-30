"""Unified dataset loader & standard TUM/Bonn/Wild-SLAM Mocap ATE/RPE evaluation metrics."""
import json
import math
import pathlib
import numpy as np

INTRINSICS = {
    "tum_fr3": np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]], dtype=np.float64),
    "tum_fr1": np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]], dtype=np.float64),
    "bonn": np.array([[542.822841, 0.0, 315.593520], [0.0, 542.576870, 237.756098], [0.0, 0.0, 1.0]], dtype=np.float64),
}

DEPTH_SCALE = {
    "tum_fr3": 5000.0,
    "tum_fr1": 5000.0,
    "bonn": 5000.0,
    "wild_mocap": 1000.0,  # RealSense D455 millimeter 16-bit PNG (auto-verified against intrinsics.json)
}


def load_sequence_calibration(seq_dir: pathlib.Path, dataset_kind: str):
    """Return (K_3x3, depth_scale) for TUM, Bonn, or Wild-SLAM Mocap (reads intrinsics.json)."""
    if dataset_kind in INTRINSICS:
        return INTRINSICS[dataset_kind].copy(), DEPTH_SCALE[dataset_kind]
    intr_path = seq_dir / "intrinsics.json"
    if intr_path.exists():
        meta = json.loads(intr_path.read_text(encoding="utf-8"))
        # Support both flat dict {fx, fy, cx, cy} and nested {"K": ...} / {"camera": ...}
        if "color" in meta and isinstance(meta["color"], dict):
            c = meta["color"]
            fx, fy = float(c["fx"]), float(c["fy"])
            cx, cy = float(c.get("cx", c["ppx"])), float(c.get("cy", c["ppy"]))
        elif "fx" in meta:
            fx, fy, cx, cy = float(meta["fx"]), float(meta["fy"]), float(meta["cx"]), float(meta["cy"])
        elif "K" in meta:
            K_raw = np.array(meta["K"], dtype=np.float64).reshape(3, 3)
            fx, fy, cx, cy = K_raw[0, 0], K_raw[1, 1], K_raw[0, 2], K_raw[1, 2]
        elif "intrinsic_matrix" in meta:
            K_raw = np.array(meta["intrinsic_matrix"], dtype=np.float64).reshape(3, 3)
            if K_raw[0, 2] == 0.0 and K_raw[2, 0] != 0.0:
                K_raw = K_raw.T
            fx, fy, cx, cy = K_raw[0, 0], K_raw[1, 1], K_raw[0, 2], K_raw[1, 2]
        else:
            raise ValueError(f"Unrecognized intrinsics.json schema in {intr_path}: {list(meta.keys())}")
        raw_ds = float(meta.get("depth_scale", meta.get("png_depth_scale", 1000.0)))
        # Convert multiplicative depth_scale (e.g., 0.001 m/unit) to divisor (1000.0)
        dscale = (1.0 / raw_ds) if raw_ds < 1.0 else raw_ds
        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        return K, dscale
    raise FileNotFoundError(f"Unknown calibration for {dataset_kind} in {seq_dir}")


def read_file_list(path: pathlib.Path):
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 2:
                entries.append((float(parts[0]), parts[1]))
    return entries


def associate_rgb_depth(seq_dir: pathlib.Path, max_diff: float = 0.02):
    rgb_list = read_file_list(seq_dir / "rgb.txt")
    dep_list = read_file_list(seq_dir / "depth.txt")
    dep_ts = np.array([t for t, _ in dep_list], dtype=np.float64)
    pairs = []
    for t_rgb, rgb_rel in rgb_list:
        idx = int(np.argmin(np.abs(dep_ts - t_rgb)))
        if abs(dep_ts[idx] - t_rgb) <= max_diff:
            pairs.append((t_rgb, str(seq_dir / rgb_rel), str(seq_dir / dep_list[idx][1])))
    return pairs


def load_groundtruth(seq_dir: pathlib.Path):
    rows = []
    with open(seq_dir / "groundtruth.txt", "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            vals = [float(x) for x in s.split()[:8]]
            if len(vals) == 8:
                rows.append(vals)
    return np.array(rows, dtype=np.float64)


def quat_to_rot(qx, qy, qz, qw):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(3)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def umeyama_se3(src: np.ndarray, dst: np.ndarray):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    cs, cd = src - mu_s, dst - mu_d
    U, _, Vt = np.linalg.svd(cs.T @ cd)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_d - R @ mu_s
    return R, t


def evaluate_trajectory(est_stamps, est_poses_4x4, gt_arr, max_diff=0.025, rpe_delta=30, include_series=True):
    """Evaluate SE(3)-aligned ATE RMSE and standard 1.0 s (delta=30 @ 30 Hz) RPE against groundtruth."""
    gt_ts = gt_arr[:, 0]
    matched = []
    for st, T in zip(est_stamps, est_poses_4x4):
        idx = int(np.argmin(np.abs(gt_ts - st)))
        if abs(gt_ts[idx] - st) <= max_diff:
            T_gt = np.eye(4, dtype=np.float64)
            T_gt[:3, :3] = quat_to_rot(*gt_arr[idx, 4:8])
            T_gt[:3, 3] = gt_arr[idx, 1:4]
            matched.append((st, T, T_gt))
    if len(matched) < 5:
        return {"n_matched": len(matched), "ate_rmse": float("inf")}

    p_est = np.array([m[1][:3, 3] for m in matched])
    p_gt = np.array([m[2][:3, 3] for m in matched])
    R_al, t_al = umeyama_se3(p_est, p_gt)
    p_aligned = p_est @ R_al.T + t_al
    ate = np.linalg.norm(p_aligned - p_gt, axis=1)

    eff_delta = min(rpe_delta, max(1, len(matched) // 3))
    rpe_t, rpe_r = [], []
    for i in range(len(matched) - eff_delta):
        Ta0, Ta1 = matched[i][1], matched[i + eff_delta][1]
        Tb0, Tb1 = matched[i][2], matched[i + eff_delta][2]
        dTa = np.linalg.inv(Ta0) @ Ta1
        dTb = np.linalg.inv(Tb0) @ Tb1
        E = np.linalg.inv(dTb) @ dTa
        rpe_t.append(float(np.linalg.norm(E[:3, 3])))
        tr = np.clip((np.trace(E[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
        rpe_r.append(float(math.degrees(math.acos(tr))))

    res = {
        "n_matched": len(matched),
        "rpe_delta": eff_delta,
        "ate_rmse": round(float(np.sqrt(np.mean(ate ** 2))), 5),
        "ate_mean": round(float(np.mean(ate)), 5),
        "ate_median": round(float(np.median(ate)), 5),
        "ate_std": round(float(np.std(ate)), 5),
        "ate_max": round(float(np.max(ate)), 5),
        "rpe_trans_rmse": round(float(np.sqrt(np.mean(np.array(rpe_t) ** 2))), 5),
        "rpe_rot_rmse_deg": round(float(np.sqrt(np.mean(np.array(rpe_r) ** 2))), 4),
    }
    if include_series:
        stride = max(1, len(p_gt) // 250)
        res["gt_xyz"] = p_gt[::stride].round(4).tolist()
        res["aligned_xyz"] = p_aligned[::stride].round(4).tolist()
        res["stamps"] = [round(m[0] - matched[0][0], 3) for m in matched[::stride]]
        res["ate_series"] = ate[::stride].round(4).tolist()
    return res
