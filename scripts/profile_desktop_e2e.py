"""Desktop 4-thread CPU 400-frame complete end-to-end profiling (Table 8 desktop rows).

Measures real YOLOv8n ONNX CPU inference, XFeat forward/R-AGS/Subpix split, dynamic field,
Huber-IRLS tracking, sparse voxel-block TSDF mapping, and online/final loop PGO at 640x480.
"""
import argparse
import json
import pathlib
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_demo import detect_person_yolov8_onnx
from sgx_slam.eval_utils import INTRINSICS, associate_rgb_depth
from sgx_slam.sgx_tracker import SGXConfig, SGXSLAM


def bench_desktop(seq_dir: pathlib.Path, out_path: pathlib.Path, n_frames: int = 400, threads: int = 4):
    xfeat_model = str(ROOT / "models" / "xfeat_320x224.onnx")
    yolo_onnx = str(ROOT / "models" / "yolov8n.onnx")

    pairs = associate_rgb_depth(seq_dir)[:n_frames]
    frames = [
        (st, cv2.imread(rp), cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0)
        for st, rp, dp in pairs
    ]
    K = INTRINSICS["tum_fr3"]

    def profile_yolo(n_threads: int):
        so = ort.SessionOptions()
        so.intra_op_num_threads = n_threads
        sess = ort.InferenceSession(yolo_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        ts = []
        boxes_all = []
        for idx, (_, rgb, _) in enumerate(frames):
            t0 = time.perf_counter()
            b = detect_person_yolov8_onnx(sess, rgb)
            dt = (time.perf_counter() - t0) * 1000.0
            if 5 <= idx < 60:
                ts.append(dt)
            boxes_all.append(b)
        return (round(float(np.mean(ts)), 2), round(float(np.percentile(ts, 95)), 2)), boxes_all

    y4, boxes_all = profile_yolo(threads)

    res = {
        "device": f"Desktop CPU ({threads} threads, ONNXRuntime CPUExecutionProvider)",
        "resolution": "640x480",
        "n_frames": len(frames),
        "yolo_cpu_4t_ms": list(y4),
    }
    for mode, dense in [("sparse", False), ("dense", True)]:
        cfg = SGXConfig(
            feature_type="xfeat",
            semantic_mode="depth_band",
            use_geo_field=True,
            use_rags=True,
            use_subpix=True,
            use_info_weights=True,
            use_depth_term=True,
            use_loop_closure=True,
            use_dense_mapping=dense,
            tsdf_voxel_size=0.03,
            seed=0,
        )
        slam = SGXSLAM(K, xfeat_model, cfg, threads=threads)
        t0 = time.perf_counter()
        for i, ((st, rgb, dep), b) in enumerate(zip(frames, boxes_all)):
            slam.process_frame(i, st, rgb, dep, b)
        slam.finalize_pgo()
        wall_ms = (time.perf_counter() - t0) * 1000.0 / len(frames)

        td, tp_r, tp_n = [], [], []
        for _, rgb, _ in frames[10:60]:
            ta = time.perf_counter()
            f, kh, hmap, rel = slam.xf.infer_dense(rgb)
            tb = time.perf_counter()
            slam.xf.extract_from_dense(f, kh, hmap, rel, (480, 640), top_k=600, use_rags=True, use_subpix=True)
            tc = time.perf_counter()
            slam.xf.extract_from_dense(f, kh, hmap, rel, (480, 640), top_k=600, use_rags=False, use_subpix=False)
            td.append((tb - ta) * 1000.0)
            tp_r.append((tc - tb) * 1000.0)
            tp_n.append((time.perf_counter() - tc) * 1000.0)

        kf_map_vals = [x for x in slam.stats["t_map_ms"] if x > 0]
        res[f"slam_4t_{mode}"] = {
            "kfs": slam.stats["kfs"],
            "loops": slam.stats["loops"],
            "tsdf_blocks": len(slam.tsdf.blocks) if slam.tsdf is not None else 0,
            "xfeat_dnn_ms": round(float(np.mean(td)), 2),
            "xfeat_post_rags_subpix_ms": round(float(np.mean(tp_r)), 2),
            "xfeat_post_naive_ms": round(float(np.mean(tp_n)), 2),
            "rags_subpix_delta_ms": round(float(np.mean(tp_r) - np.mean(tp_n)), 2),
            "t_feat_ms": round(float(np.mean(slam.stats["t_feat_ms"])), 2),
            "t_dyn_match_pnp_ms": round(float(np.mean(slam.stats["t_dyn_ms"])), 2),
            "t_track_irls_ms": round(float(np.mean(slam.stats["t_track_ms"])), 2),
            "t_map_amortized_ms": round(float(np.mean(slam.stats["t_map_ms"])), 2),
            "t_map_per_kf_ms": round(float(np.mean(kf_map_vals)), 2) if kf_map_vals else 0.0,
            "t_loop_pgo_amortized_ms": round(float(np.mean(slam.stats["t_loop_pgo_ms"])), 2),
            "t_final_pgo_total_ms": round(float(slam.stats.get("t_final_pgo_ms", 0.0)), 2),
            "slam_total_no_yolo_ms": round(wall_ms, 2),
            "slam_fps_no_yolo": round(1000.0 / wall_ms, 2),
            "full_e2e_serial_cpu_ms": round(wall_ms + y4[0], 2),
            "full_e2e_serial_cpu_fps": round(1000.0 / (wall_ms + y4[0]), 2),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=pathlib.Path, default=ROOT / "datasets" / "rgbd_dataset_freiburg3_walking_xyz")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results" / "pc_e2e_v2_profile.json")
    ap.add_argument("--n-frames", type=int, default=400)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    bench_desktop(args.seq, args.out, n_frames=args.n_frames, threads=args.threads)
