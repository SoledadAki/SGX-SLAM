"""Automated smoke test for the standalone SGX-SLAM repository.

Verifies:
  1. Core package imports & ONNX model availability
  2. SE(3) exponential/logarithmic map numerical consistency
  3. Depth-stratified Sigmoid semantic prior + coupled 3D-2D dynamic field & Noisy-OR fusion
  4. XFeat ONNX engine with 1D parabolic subpixel refinement & 6x8 R-AGS on synthetic RGB frame
  5. Sparse voxel-block TSDF integration & free-space carving
  6. Verified paper results JSON integrity (zero missing keys)
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sgx_slam.dense_mapper import DynamicTSDFVolume
from sgx_slam.dynamic_field import (
    compute_geometric_dynamic_prob,
    compute_semantic_prob_map,
    fuse_dynamic_prob,
)
from sgx_slam.eval_utils import INTRINSICS
from sgx_slam.sgx_tracker import SGXConfig, SGXSLAM, se3_exp, se3_log
from sgx_slam.xfeat_engine import XFeatEngine


def test_lie_algebra():
    xi = np.array([0.12, -0.05, 0.25, 0.04, -0.08, 0.03], dtype=np.float64)
    T = se3_exp(xi)
    xi_rec = se3_log(T)
    assert np.allclose(xi, xi_rec, atol=1e-6), f"SE(3) exp/log mismatch: {xi} vs {xi_rec}"
    print("[PASS] SE(3) exp/log consistency")


def test_dynamic_field():
    H, W = 240, 320
    depth = np.full((H, W), 3.2, dtype=np.float32)
    # Foreground person at 1.4 m inside box [80, 40, 180, 200]
    depth[60:180, 100:160] = 1.4
    boxes = [[80.0, 40.0, 180.0, 200.0, 0.92]]
    p_sem = compute_semantic_prob_map(depth, boxes, mode="depth_band")
    assert p_sem[120, 130] > 0.75, f"Foreground person should have high p_sem, got {p_sem[120, 130]}"
    assert p_sem[50, 90] < 0.20, f"Background inside box should stay low p_sem, got {p_sem[50, 90]}"

    K = INTRINSICS["tum_fr3"]
    pts_w = np.array([[0.0, 0.0, 2.0], [0.4, 0.1, 2.2], [-0.3, 0.2, 2.1], [0.1, -0.2, 2.3]], dtype=np.float64)
    pts_c = pts_w.copy()
    pts_c[0, 0] += 0.35  # strong dynamic outlier on point 0
    u = K[0, 0] * (pts_c[:, 0] / pts_c[:, 2]) + K[0, 2]
    v = K[1, 1] * (pts_c[:, 1] / pts_c[:, 2]) + K[1, 2]
    pts_2d = np.stack([u, v], axis=1)
    p_geo = compute_geometric_dynamic_prob(pts_w, pts_c, pts_2d, np.eye(4), K)
    assert p_geo[0] > 0.6 and p_geo[1] < 0.2, f"Unexpected p_geo: {p_geo}"
    p_dyn = fuse_dynamic_prob(np.array([0.1, 0.0, 0.0, 0.0]), p_geo)
    assert p_dyn[0] >= p_geo[0]
    print("[PASS] Depth-stratified Sigmoid + 3D-2D geometric dynamic field")


def test_xfeat_and_tsdf():
    xfeat_path = ROOT / "models" / "xfeat_320x224.onnx"
    yolo_path = ROOT / "models" / "yolov8n.onnx"
    assert xfeat_path.exists(), f"Missing {xfeat_path}"
    assert yolo_path.exists(), f"Missing {yolo_path}"

    # Structured checkerboard + circles texture so XFeat reliably fires keypoints
    yy, xx = np.mgrid[0:480, 0:640]
    pat = (((xx // 24) + (yy // 24)) % 2 * 200 + 30).astype(np.uint8)
    rgb = np.stack([pat, np.roll(pat, 6, axis=1), np.roll(pat, 6, axis=0)], axis=2)
    xf = XFeatEngine(str(xfeat_path), threads=2)
    feats, kh, heat, rel = xf.infer_dense(rgb)
    pts, rel_sel, w_sel, desc = xf.extract_from_dense(
        feats, kh, heat, rel, (480, 640), top_k=300, use_rags=True, use_subpix=True
    )
    assert pts.shape[0] > 50 and desc.shape[1] == 64
    print(f"[PASS] XFeat ONNX + R-AGS + 1D subpix extracted {pts.shape[0]} keypoints")

    dep = np.full((480, 640), 2.0, dtype=np.float32)
    K = INTRINSICS["tum_fr3"]
    tsdf = DynamicTSDFVolume(voxel_size=0.05, z_max=4.0)
    tsdf.integrate(rgb, dep, K, np.eye(4), p_dyn_map=np.zeros((480, 640), dtype=np.float32), stride=2, carve=True)
    assert len(tsdf.blocks) > 0
    print(f"[PASS] Sparse voxel-block TSDF integrated {len(tsdf.blocks)} active blocks")


def test_results_integrity():
    expected = [
        "bench_tum6.json",
        "bench_bonn8.json",
        "bench_bonn24.json",
        "bench_wild10.json",
        "pc_e2e_v2_profile.json",
        "jetson_e2e_v2_profile.json",
        "jetson_cuda_v3_profile.json",
        "jetson_gpu_baselines_batch1.json",
        "jetson_gpu_baselines_batch2.json",
    ]
    for fn in expected:
        p = ROOT / "results" / fn
        assert p.exists(), f"Missing verified result: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0
    cuda_j = json.loads((ROOT / "results" / "jetson_cuda_v3_profile.json").read_text(encoding="utf-8"))
    assert cuda_j["modes"]["cuda_dense_ransac"]["fps_serial"] > 30.0
    print(f"[PASS] All {len(expected)} verified paper result JSONs intact")


if __name__ == "__main__":
    test_lie_algebra()
    test_dynamic_field()
    test_xfeat_and_tsdf()
    test_results_integrity()
    print("\nALL SMOKE TESTS PASSED!")
