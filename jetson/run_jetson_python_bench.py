
import argparse, json, os, pathlib, sys, time
import cv2
import numpy as np
import onnxruntime as ort

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from sgx_slam.sgx_tracker import SGXConfig, SGXSLAM
from sgx_slam.eval_utils import INTRINSICS, associate_rgb_depth

ap = argparse.ArgumentParser(description="SGX-SLAM Python prototype 400-frame benchmark on Jetson")
ap.add_argument("--data-dir", type=pathlib.Path, default=REPO_ROOT / "datasets" / "rgbd_dataset_freiburg3_walking_xyz")
ap.add_argument("--models-dir", type=pathlib.Path, default=REPO_ROOT / "models")
ap.add_argument("--n-frames", type=int, default=400)
ARGS = ap.parse_args()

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
xfeat_model = str(ARGS.models_dir / "xfeat_320x224.onnx")
yolo_model = str(ARGS.models_dir / "yolov8n.onnx")

def bench_yolo_cpu(threads=4, n=40):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(yolo_model, sess_options=so, providers=["CPUExecutionProvider"])
    ts = []
    for _, rgb, _, _ in frames[:n]:
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        r = min(640.0 / h, 640.0 / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (640 - nw) // 2, (640 - nh) // 2
        res = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        can = np.full((640, 640, 3), 114, dtype=np.uint8)
        can[dh:dh+nh, dw:dw+nw] = res
        blob = np.ascontiguousarray((can[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
        _ = sess.run(None, {"images": blob})
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(ts[5:])), 2), round(float(np.percentile(ts[5:], 95)), 2)

def bench_yolo_cuda_torch(n=40):
    """Measure real Jetson Orin NX CUDA GPU YOLOv8n inference if ultralytics/torch weights available, or check host service."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        # Check if host yolov8n.pt exists on Jetson
        pt_cands = [
            str(ARGS.models_dir / "yolov8n.pt"),
            str(pathlib.Path.home() / "yolov8n.pt"),
        ]
        for pt in pt_cands:
            if os.path.exists(pt):
                from ultralytics import YOLO
                model = YOLO(pt)
                # Warmup
                for _, rgb, _, _ in frames[:5]:
                    model.predict(rgb, imgsz=640, classes=[0], conf=0.35, device=0, half=True, verbose=False)
                torch.cuda.synchronize()
                ts = []
                for _, rgb, _, _ in frames[:n]:
                    t0 = time.perf_counter()
                    model.predict(rgb, imgsz=640, classes=[0], conf=0.35, device=0, half=True, verbose=False)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000.0)
                return {"model": os.path.basename(pt), "mean_ms": round(float(np.mean(ts)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2)}
    except Exception as e:
        return {"error": str(e)}
    return None

def bench_full_slam(threads, use_dense):
    cfg = SGXConfig(
        feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True,
        use_rags=True, use_subpix=True, use_info_weights=True, use_depth_term=True,
        use_loop_closure=True, use_dense_mapping=use_dense, tsdf_voxel_size=0.03, seed=0
    )
    slam = SGXSLAM(K, xfeat_model, cfg, threads=threads)
    # Warmup 5 frames then profile full 120-frame sequence
    t0 = time.perf_counter()
    for i, (st, rgb, dep, boxes) in enumerate(frames):
        slam.process_frame(i, st, rgb, dep, boxes)
    slam.finalize_pgo()
    wall_ms_per_frame = (time.perf_counter() - t0) * 1000.0 / len(frames)
    # Also isolate raw XFeat forward vs postprocessing (Subpix + R-AGS) on 30 frames
    t_dnn, t_post_rags, t_post_naive = [], [], []
    for _, rgb, dep, boxes in frames[10:40]:
        ta = time.perf_counter()
        feats, kh, heat, rel_full = slam.xf.infer_dense(rgb)
        tb = time.perf_counter()
        _ = slam.xf.extract_from_dense(feats, kh, heat, rel_full, (480, 640), top_k=600, use_rags=True, use_subpix=True)
        tc = time.perf_counter()
        _ = slam.xf.extract_from_dense(feats, kh, heat, rel_full, (480, 640), top_k=600, use_rags=False, use_subpix=False)
        td = time.perf_counter()
        t_dnn.append((tb - ta) * 1000.0)
        t_post_rags.append((tc - tb) * 1000.0)
        t_post_naive.append((td - tc) * 1000.0)

    return {
        "threads": threads,
        "use_dense_mapping": use_dense,
        "n_frames": len(frames),
        "img_hw": [480, 640],
        "kfs": slam.stats["kfs"],
        "loops": slam.stats["loops"],
        "tsdf_blocks": len(slam.tsdf.blocks) if slam.tsdf is not None else 0,
        "xfeat_dnn_ms": round(float(np.mean(t_dnn)), 2),
        "xfeat_post_rags_subpix_ms": round(float(np.mean(t_post_rags)), 2),
        "xfeat_post_naive_ms": round(float(np.mean(t_post_naive)), 2),
        "rags_subpix_delta_ms": round(float(np.mean(t_post_rags) - np.mean(t_post_naive)), 2),
        "t_feat_ms": round(float(np.mean(slam.stats["t_feat_ms"])), 2),
        "t_dyn_match_pnp_ms": round(float(np.mean(slam.stats["t_dyn_ms"])), 2),
        "t_track_irls_ms": round(float(np.mean(slam.stats["t_track_ms"])), 2),
        "t_map_amortized_ms": round(float(np.mean(slam.stats["t_map_ms"])), 2),
        "t_map_per_kf_ms": round(float(np.mean([x for x in slam.stats["t_map_ms"] if x > 0])), 2) if any(x > 0 for x in slam.stats["t_map_ms"]) else 0.0,
        "t_loop_pgo_amortized_ms": round(float(np.mean(slam.stats["t_loop_pgo_ms"])), 2),
        "t_final_pgo_total_ms": round(float(slam.stats.get("t_final_pgo_ms", 0.0)), 2),
        "slam_total_no_yolo_ms": round(wall_ms_per_frame, 2),
        "slam_fps_no_yolo": round(1000.0 / wall_ms_per_frame, 2),
    }

res = {
    "device": "NVIDIA Jetson Orin NX 16GB (8-core ARMv8 Cortex-A78AE + 1024-core Ampere GPU)",
    "resolution": "640x480",
    "n_frames": len(frames),
    "yolo_cpu_4t_ms": bench_yolo_cpu(4, 30),
    "yolo_cpu_6t_ms": bench_yolo_cpu(6, 30),
    "yolo_cuda_gpu": bench_yolo_cuda_torch(40),
    "slam_cpu_4t_sparse": bench_full_slam(4, False),
    "slam_cpu_4t_dense": bench_full_slam(4, True),
    "slam_cpu_6t_dense": bench_full_slam(6, True),
}
print(json.dumps(res, indent=2))
