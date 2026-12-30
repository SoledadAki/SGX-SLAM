
import argparse, json, os, pathlib, sys, time
import cv2
import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

ap = argparse.ArgumentParser(description="SGX-SLAM Native CUDA + TensorRT FP16 400-frame benchmark on Jetson")
ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "datasets" / "rgbd_dataset_freiburg3_walking_xyz",
                help="Sequence folder (either TUM sequence with rgb.txt/depth.txt or pre-staged frames_meta.json)")
ap.add_argument("--models-dir", type=pathlib.Path, default=REPO_ROOT / "models", help="Directory containing .onnx and .engine files")
ap.add_argument("--so-path", type=pathlib.Path, default=REPO_ROOT / "sgx_slam" / "cuda" / "libsgx_cuda.so")
ap.add_argument("--n-frames", type=int, default=400)
ap.add_argument("--out", type=pathlib.Path, default=None, help="Optional JSON output path")
ARGS = ap.parse_args()

from sgx_slam.cuda_backend import SGXSLAMCuda
from sgx_slam.eval_utils import INTRINSICS, associate_rgb_depth, evaluate_trajectory, load_groundtruth
from sgx_slam.sgx_tracker import SGXConfig, SGXSLAM

BASE = str(ARGS.data_dir)
meta_p = ARGS.data_dir / "frames_meta.json"
frames = []
if meta_p.exists():
    meta = json.loads(meta_p.read_text(encoding="utf-8"))[: ARGS.n_frames]
    for item in meta:
        rgb = cv2.imread(os.path.join(BASE, item["rgb"]))
        dep = cv2.imread(os.path.join(BASE, item["dep"]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
        frames.append((item["stamp"], rgb, dep, item.get("boxes", [])))
else:
    for st, rp, dp in associate_rgb_depth(ARGS.data_dir)[: ARGS.n_frames]:
        rgb = cv2.imread(rp)
        dep = cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0
        frames.append((st, rgb, dep, []))

K = INTRINSICS["tum_fr3"]
gt = load_groundtruth(ARGS.data_dir)
so_path = str(ARGS.so_path)
xfeat_eng = str(ARGS.models_dir / "xfeat_320x224_fp16.engine")
yolo_eng = str(ARGS.models_dir / "yolov8n_fp16.engine")
xfeat_onnx = str(ARGS.models_dir / "xfeat_320x224.onnx")

def run_cuda_mode(name, use_dense=True, use_cuda_ransac=True, live_yolo=True):
    cfg = SGXConfig(
        feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True,
        use_rags=True, use_subpix=True, use_info_weights=True, use_depth_term=True,
        use_loop_closure=True, use_dense_mapping=use_dense, tsdf_voxel_size=0.03, seed=0,
    )
    torch.cuda.reset_peak_memory_stats()
    slam = SGXSLAMCuda(
        K, so_path, xfeat_eng, (yolo_eng if live_yolo else None),
        cfg, img_hw=(480, 640), use_cuda_ransac=use_cuda_ransac,
    )
    # Warmup 10 frames on a disposable pass to warm CUDA/TRT clocks & caches
    for i in range(10):
        st, rgb, dep, boxes = frames[i]
        slam.process_frame(i, st, rgb, dep, precomputed_boxes=(None if live_yolo else boxes))
    slam.close()

    # Clean measured 400-frame full run
    torch.cuda.reset_peak_memory_stats()
    slam = SGXSLAMCuda(
        K, so_path, xfeat_eng, (yolo_eng if live_yolo else None),
        cfg, img_hw=(480, 640), use_cuda_ransac=use_cuda_ransac,
    )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i, (st, rgb, dep, boxes) in enumerate(frames):
        slam.process_frame(i, st, rgb, dep, precomputed_boxes=(None if live_yolo else boxes))
    stamps, p_on, p_pg = slam.finalize_pgo()
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    wall_ms = wall_s * 1000.0 / len(frames)

    ev_on = evaluate_trajectory(stamps, p_on, gt, max_diff=0.025, rpe_delta=30, include_series=False)
    ev_pg = evaluate_trajectory(stamps, p_pg, gt, max_diff=0.025, rpe_delta=30, include_series=False)
    peak_gpu_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    t_up = float(np.mean(slam.stats["t_upload_ms"]))
    t_yo = float(np.mean(slam.stats["t_yolo_ms"]))
    t_xf = float(np.mean(slam.stats["t_xfeat_ms"]))
    t_ps = float(np.mean(slam.stats["t_post_sem_ms"]))
    t_dm = float(np.mean(slam.stats["t_dyn_match_ms"]))
    t_tr = float(np.mean(slam.stats["t_track_ms"]))
    t_mp = float(np.mean(slam.stats["t_map_ms"]))
    t_lp = float(np.mean(slam.stats["t_loop_pgo_ms"]))
    t_fpgo = float(slam.stats.get("t_final_pgo_ms", 0.0)) / len(frames)
    kf_map_vals = [x for x in slam.stats["t_map_ms"] if x > 0]
    t_map_kf = float(np.mean(kf_map_vals)) if kf_map_vals else 0.0

    # Non-detector pure CUDA-SLAM time (theoretical upper bound if detector is offloaded to DLA)
    slam_no_yolo = wall_ms - t_yo
    pipe_ms = max(t_yo, slam_no_yolo)

    res = {
        "name": name,
        "n_frames": len(frames),
        "use_dense": use_dense,
        "use_cuda_ransac": use_cuda_ransac,
        "live_yolo": live_yolo,
        "wall_ms_per_frame": round(wall_ms, 2),
        "fps_serial": round(1000.0 / wall_ms, 2),
        "slam_no_yolo_ms": round(slam_no_yolo, 2),
        "fps_pipelined": round(1000.0 / pipe_ms, 2),
        "t_upload_ms": round(t_up, 2),
        "t_yolo_ms": round(t_yo, 2),
        "t_xfeat_ms": round(t_xf, 2),
        "t_post_sem_ms": round(t_ps, 2),
        "t_dyn_match_ms": round(t_dm, 2),
        "t_track_ms": round(t_tr, 2),
        "t_map_ms": round(t_mp, 2),
        "t_map_per_kf_ms": round(t_map_kf, 2),
        "t_loop_pgo_ms": round(t_lp, 2),
        "t_final_pgo_amort_ms": round(t_fpgo, 2),
        "kfs": slam.stats["kfs"],
        "loops": slam.stats["loops"],
        "tsdf_blocks": slam.stats["tsdf_blocks"],
        "tracked_pct": round(100.0 * slam.stats["tracked_frames"] / len(frames), 2),
        "inliers_mean": round(float(np.mean(slam.stats["inliers"])), 1),
        "ate_online_m": round(float(ev_on["ate_rmse"]), 4),
        "ate_pgo_m": round(float(ev_pg["ate_rmse"]), 4),
        "rpe_trans_m": round(float(ev_pg["rpe_trans_rmse"]), 4),
        "rpe_rot_deg": round(float(ev_pg["rpe_rot_rmse_deg"]), 2),
        "peak_gpu_torch_mb": peak_gpu_mb,
    }
    slam.close()
    print(f"[{name}] wall={res['wall_ms_per_frame']} ms ({res['fps_serial']} FPS) | pipe={res['fps_pipelined']} FPS "
          f"| yolo={res['t_yolo_ms']} xf={res['t_xfeat_ms']} post={res['t_post_sem_ms']} dyn={res['t_dyn_match_ms']} "
          f"trk={res['t_track_ms']} map={res['t_map_ms']} ({res['t_map_per_kf_ms']}/KF) lp={res['t_loop_pgo_ms']} "
          f"| ATE={res['ate_pgo_m']}m (Onl {res['ate_online_m']}m) | kfs={res['kfs']} loops={res['loops']} blks={res['tsdf_blocks']}", flush=True)
    return res

# Also compute CPU reference ATE on the exact same 400 frames for strict accuracy parity check
cfg_cpu = SGXConfig(
    feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True,
    use_rags=True, use_subpix=True, use_info_weights=True, use_depth_term=True,
    use_loop_closure=True, use_dense_mapping=False, seed=0,
)
slam_cpu = SGXSLAM(K, xfeat_onnx, cfg_cpu, threads=4)
for i, (st, rgb, dep, boxes) in enumerate(frames):
    slam_cpu.process_frame(i, st, rgb, dep, boxes)
st_c, pon_c, ppg_c = slam_cpu.finalize_pgo()
ev_cpu = evaluate_trajectory(st_c, ppg_c, gt, max_diff=0.025, rpe_delta=30, include_series=False)
print(f"[CPU Reference 400f] ATE={ev_cpu['ate_rmse']:.4f} m | kfs={slam_cpu.stats['kfs']} loops={slam_cpu.stats['loops']}", flush=True)

out = {
    "device": "Jetson Orin NX 16GB (CUDA 11.4, TensorRT 8.5.2 FP16, sm_87, 25W)",
    "resolution": "640x480",
    "sequence": "TUM fr3/walking_xyz (first 400 frames)",
    "cpu_ref_ate_pgo_m": round(float(ev_cpu["ate_rmse"]), 4),
    "cpu_ref_kfs": slam_cpu.stats["kfs"],
    "cpu_ref_loops": slam_cpu.stats["loops"],
    "modes": {
        "cuda_sparse_ransac": run_cuda_mode("CUDA Sparse (CUDA-RANSAC)", use_dense=False, use_cuda_ransac=True, live_yolo=True),
        "cuda_dense_ransac": run_cuda_mode("CUDA Dense TSDF (CUDA-RANSAC)", use_dense=True, use_cuda_ransac=True, live_yolo=True),
        "cuda_dense_epnp": run_cuda_mode("CUDA Dense TSDF (OpenCV-EPnP)", use_dense=True, use_cuda_ransac=False, live_yolo=True),
    },
}
if ARGS.out is not None:
    ARGS.out.parent.mkdir(parents=True, exist_ok=True)
    ARGS.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("JSON_RESULT_BEGIN")
print(json.dumps(out, indent=2))
print("JSON_RESULT_END")
