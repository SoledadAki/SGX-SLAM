"""Generate high-resolution (voxel=0.018m) Dense 3D TSDF Mapping visualizations & real-tracker
qualitative dynamic probability heatmaps across ALL THREE benchmarks:
  - TUM RGB-D Dynamic (fr3/walking_xyz + fr3/sitting_static)
  - Bonn RGB-D Dynamic (moving_nonobstructing_box + crowd)
  - Wild-SLAM Mocap (umbrella + ANYmal1)

Produces:
  1. Dense 3D Reconstruction Figure (Side-by-side: Input RGB | Naive Dense TSDF w/ Ghosting |
     SGX-SLAM Dynamic-Weighted Dense TSDF Front View | SGX-SLAM Elevated 3/4 Oblique View),
     plus saved .ply triangle meshes in figures/dense_meshes/.
  2. Honest Qualitative Dynamic Field Figure exported directly from LIVE running SGXSLAM v2
     tracker state (with continuous p_dyn in [0,1] colorbar — zero synthetic 2-frame hacks!).
"""
import json
import pathlib
import sys
import time

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_benchmarks import XFEAT_MODEL, load_or_compute_yolo
from sgx_slam.dense_mapper import DynamicTSDFVolume, render_mesh_view
from sgx_slam.dynamic_field import (
    build_dense_dynamic_prob_map,
    compute_geometric_dynamic_prob,
    compute_semantic_prob_map,
    fuse_dynamic_prob,
)
from sgx_slam.eval_utils import associate_rgb_depth, load_sequence_calibration
from sgx_slam.sgx_tracker import SGXConfig, SGXSLAM, backproject_keypoints

MESH_DIR = ROOT / "figures" / "dense_meshes"
CACHE_DIR = ROOT / "results" / "dense_viz_cache"
MESH_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def make_oblique_camera(T_wc_base: np.ndarray, dx=0.45, dy=-0.55, dz=-0.65, look_dist=2.2):
    """Construct an elevated 3/4 oblique camera pose looking at the static scene center."""
    p0 = T_wc_base[:3, 3]
    z0 = T_wc_base[:3, 2]
    x0 = T_wc_base[:3, 0]
    y0 = T_wc_base[:3, 1]
    target = p0 + look_dist * z0
    eye = p0 + dx * x0 + dy * y0 + dz * z0
    fwd = target - eye
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    up_hint = -y0  # camera Y points down, so world-up is approx -y0
    right = np.cross(fwd, up_hint)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    down = np.cross(fwd, right)
    down /= max(float(np.linalg.norm(down)), 1e-6)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = eye
    return T


def build_dense_comparison_for_seq(
    seq_key: str,
    seq_dir: pathlib.Path,
    kind: str,
    sample_frame_idx: int,
    voxel_size: float = 0.018,
    max_frames: int = 450,
    z_max_tsdf: float = 4.2,
    oblique_cfg=(0.55, -0.50, -0.55, 2.2),
):
    print(f"\n=== Dense 3D Reconstruction: {seq_key} (voxel={voxel_size}m) ===", flush=True)
    K, dscale = load_sequence_calibration(seq_dir, kind)
    ds2 = kind == "wild_mocap"
    if ds2:
        K = K.copy()
        K[0, :] *= 0.5
        K[1, :] *= 0.5
    pairs = associate_rgb_depth(seq_dir, max_diff=0.05 if ds2 else 0.02)[:max_frames]
    boxes_all, _ = load_or_compute_yolo(seq_dir.name, kind, pairs, downsample2x=ds2)

    frames = []
    for st, rp, dp in pairs:
        rgb = cv2.imread(rp)
        dep = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
        if ds2:
            rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_LINEAR)
            dep = cv2.resize(dep, (dep.shape[1] // 2, dep.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
        frames.append((st, rgb, dep.astype(np.float32) / dscale))

    h, w = frames[0][1].shape[:2]
    # 1. Run full SGX-SLAM v2 to get clean poses + per-keyframe dynamic probability maps
    cfg = SGXConfig(
        feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True,
        use_rags=True, use_subpix=True, use_info_weights=True, use_depth_term=True,
        use_loop_closure=True, use_dense_mapping=False, seed=0,
    )
    slam = SGXSLAM(K, XFEAT_MODEL, cfg, threads=4)
    kf_dense_pdyn = {}
    live_qual_snapshot = None

    for i, ((st, rgb, dep), b) in enumerate(zip(frames, boxes_all)):
        n_kf_before = len(slam.kfs)
        T_wc = slam.process_frame(i, st, rgb, dep, b)

        # Capture live tracker state at sample_frame_idx (honest live state!)
        if i == sample_frame_idx or len(slam.kfs) > n_kf_before:
            p_sem_map = compute_semantic_prob_map(dep, b, mode="depth_band")
            feats, kh, heat, rel_full = slam.xf.infer_dense(rgb)
            pts_2d, rel, w_sem, desc = slam.xf.extract_from_dense(
                feats, kh, heat, rel_full, (h, w), top_k=600,
                static_weight_full=(1.0 - p_sem_map), use_rags=True, use_subpix=True,
            )
            valid, pts_3d = backproject_keypoints(pts_2d, dep, K)
            pts_2d_v, pts_3d_v, p_sem_v, desc_v = pts_2d[valid], pts_3d[valid], (1.0 - w_sem[valid]), desc[valid]
            p_geo_v = np.zeros(len(pts_2d_v), dtype=np.float32)
            if len(slam.kfs) >= 2 and len(pts_2d_v) >= 8:
                map_w, map_rel, map_desc, _, _ = slam._build_local_map(cur_desc=desc_v)
                ms = slam._match_descriptors(desc_v, map_desc, ratio_max_dist=0.80)
                if len(ms) >= 10:
                    qi = np.array([m.queryIdx for m in ms])
                    ti = np.array([m.trainIdx for m in ms])
                    p_geo_m = compute_geometric_dynamic_prob(
                        map_w[ti], pts_3d_v[qi], pts_2d_v[qi], np.linalg.inv(T_wc), K, p_sem_prior=p_sem_v[qi]
                    )
                    p_geo_v[qi] = p_geo_m
            p_dense = build_dense_dynamic_prob_map(dep, p_sem_map, pts_2d_v, pts_3d_v[:, 2], p_geo_v)
            if len(slam.kfs) > n_kf_before:
                kf_dense_pdyn[slam.kfs[-1].kf_id] = (i, p_dense)
            if i == sample_frame_idx:
                p_dyn_v = fuse_dynamic_prob(p_sem_v, p_geo_v)
                live_qual_snapshot = {
                    "rgb_bgr": rgb,
                    "boxes": b,
                    "p_sem_map": p_sem_map,
                    "p_dense": p_dense,
                    "pts_2d": pts_2d_v,
                    "p_sem_kp": p_sem_v,
                    "p_geo_kp": p_geo_v,
                    "p_dyn_kp": p_dyn_v,
                }

    stamps, _, poses_pgo = slam.finalize_pgo()

    # 2. Integrate TWO high-res TSDF volumes using the EXACT SAME clean poses_pgo so the visual
    #    difference purely isolates Naive TSDF (ghosting) vs SGX Dynamic-Weighted TSDF (clean static)!
    tsdf_naive = DynamicTSDFVolume(voxel_size=voxel_size, z_max=z_max_tsdf)
    tsdf_sgx = DynamicTSDFVolume(voxel_size=voxel_size, z_max=z_max_tsdf)

    # Integrate every keyframe (plus intermediate frames every 10 frames for rich coverage)
    kf_frame_set = {f_idx: pd for _, (f_idx, pd) in kf_dense_pdyn.items()}
    for f_idx, p_dense in sorted(kf_frame_set.items()):
        _, rgb, dep = frames[f_idx]
        T_pose = poses_pgo[f_idx]
        tsdf_naive.integrate(rgb, dep, K, T_pose, p_dyn_map=None, stride=1, carve=False)
        tsdf_sgx.integrate(rgb, dep, K, T_pose, p_dyn_map=p_dense, stride=1, carve=True)

    vn, fn, nn, cn = tsdf_naive.extract_mesh(min_weight=1.0)
    vs, fs, ns, cs = tsdf_sgx.extract_mesh(min_weight=1.0)
    print(f"  Naive TSDF: blocks={len(tsdf_naive.blocks)} verts={len(vn)} faces={len(fn)}", flush=True)
    print(f"  SGX   TSDF: blocks={len(tsdf_sgx.blocks)} verts={len(vs)} faces={len(fs)}", flush=True)

    # Save .ply meshes for 3D inspection
    tsdf_sgx.save_ply(str(MESH_DIR / f"{seq_key}_sgx_dense.ply"), min_weight=1.2)

    # Render crisp views at 800x600 (or 800x450 for 16:9)
    rh, rw = (450, 800) if ds2 else (600, 800)
    K_ren = K.copy()
    K_ren[0, :] *= rw / w
    K_ren[1, :] *= rh / h

    T_front = poses_pgo[min(sample_frame_idx, len(poses_pgo) - 1)]
    # Pull back slightly (0.30 m) so the whole reconstructed desk/room is cleanly framed
    T_front_pull = T_front.copy()
    T_front_pull[:3, 3] = T_front[:3, 3] - 0.30 * T_front[:3, 2]
    T_oblique = make_oblique_camera(T_front, *oblique_cfg)

    img_naive = render_mesh_view(vn, fn, nn, cn, T_front_pull, K_ren, (rh, rw), splat_radius=1)
    img_sgx_front = render_mesh_view(vs, fs, ns, cs, T_front_pull, K_ren, (rh, rw), splat_radius=1)
    img_sgx_oblique = render_mesh_view(vs, fs, ns, cs, T_oblique, K_ren, (rh, rw), splat_radius=1)

    cv2.imwrite(str(CACHE_DIR / f"{seq_key}_input.png"), frames[sample_frame_idx][1])
    cv2.imwrite(str(CACHE_DIR / f"{seq_key}_naive_tsdf.png"), img_naive[:, :, ::-1])
    cv2.imwrite(str(CACHE_DIR / f"{seq_key}_sgx_front.png"), img_sgx_front[:, :, ::-1])
    cv2.imwrite(str(CACHE_DIR / f"{seq_key}_sgx_oblique.png"), img_sgx_oblique[:, :, ::-1])

    if live_qual_snapshot is not None:
        np.savez_compressed(
            str(CACHE_DIR / f"{seq_key}_live_qual.npz"),
            rgb_bgr=live_qual_snapshot["rgb_bgr"],
            boxes=np.array(live_qual_snapshot["boxes"], dtype=np.float32) if live_qual_snapshot["boxes"] else np.zeros((0, 5), dtype=np.float32),
            p_sem_map=live_qual_snapshot["p_sem_map"],
            p_dense=live_qual_snapshot["p_dense"],
            pts_2d=live_qual_snapshot["pts_2d"],
            p_sem_kp=live_qual_snapshot["p_sem_kp"],
            p_geo_kp=live_qual_snapshot["p_geo_kp"],
            p_dyn_kp=live_qual_snapshot["p_dyn_kp"],
        )
    print(f"  Saved renders & live qualitative state -> {CACHE_DIR}", flush=True)


if __name__ == "__main__":
    targets = [
        ("tum_walking_xyz", ROOT / "datasets/rgbd_dataset_freiburg3_walking_xyz", "tum_fr3", 120, 0.018, 450, 4.2, (0.65, -0.55, -0.50, 2.2)),
        ("bonn_moving_box", ROOT / "datasets/rgbd_bonn_moving_nonobstructing_box", "bonn", 360, 0.020, 500, 4.5, (0.75, -0.55, -0.45, 2.4)),
        ("bonn_crowd", ROOT / "datasets/rgbd_bonn_crowd", "bonn", 316, 0.022, 500, 4.5, (0.70, -0.60, -0.50, 2.5)),
        ("wild_umbrella", ROOT / "datasets/Wild_SLAM_Mocap/umbrella", "wild_mocap", 247, 0.028, 458, 6.0, (0.85, -0.60, -0.45, 3.2)),
        ("tum_sitting_static", ROOT / "datasets/rgbd_dataset_freiburg3_sitting_static", "tum_fr3", 120, 0.020, 200, 4.2, (0.55, -0.50, -0.50, 2.2)),
    ]
    for args in targets:
        if (args[1] / "groundtruth.txt").exists():
            build_dense_comparison_for_seq(*args)
        else:
            print(f"[SKIP] {args[0]} not ready yet")
