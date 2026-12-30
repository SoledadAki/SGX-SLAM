"""Run SGX-SLAM on a single RGB-D sequence (TUM, Bonn, or Wild-SLAM Mocap).

Examples:
  # CPU backend (works on any Linux/Windows/macOS workstation)
  python scripts/run_demo.py --seq datasets/rgbd_dataset_freiburg3_walking_xyz --calib tum_fr3 --dense --save-ply output/walking_xyz.ply

  # Native CUDA + TensorRT FP16 backend (Jetson Orin NX / NVIDIA GPU)
  python scripts/run_demo.py --seq datasets/rgbd_dataset_freiburg3_walking_xyz --calib tum_fr3 --backend cuda --dense
"""
import argparse
import pathlib
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sgx_slam.eval_utils import (
    associate_rgb_depth,
    evaluate_trajectory,
    load_groundtruth,
    load_sequence_calibration,
)
from sgx_slam.sgx_tracker import SGXConfig, SGXSLAM


def detect_person_yolov8_onnx(sess: ort.InferenceSession, img_bgr: np.ndarray, conf_thr: float = 0.35):
    """Run lightweight YOLOv8n ONNX person detection (COCO class 0) on a single BGR frame."""
    h, w = img_bgr.shape[:2]
    r = min(640.0 / h, 640.0 / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (640 - nw) // 2, (640 - nh) // 2
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[dh : dh + nh, dw : dw + nw] = resized
    blob = np.ascontiguousarray((canvas[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None])
    pred = sess.run(None, {"images": blob})[0][0].T  # (8400, 84)
    scores = pred[:, 4]  # class 0: person
    keep = scores >= conf_thr
    if not np.any(keep):
        return []
    cx, cy, bw, bh = pred[keep, 0], pred[keep, 1], pred[keep, 2], pred[keep, 3]
    sc = scores[keep]
    x1 = np.clip((cx - bw / 2.0 - dw) / r, 0, w - 1)
    y1 = np.clip((cy - bh / 2.0 - dh) / r, 0, h - 1)
    x2 = np.clip((cx + bw / 2.0 - dw) / r, 0, w - 1)
    y2 = np.clip((cy + bh / 2.0 - dh) / r, 0, h - 1)
    boxes_xywh = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, sc.tolist(), conf_thr, 0.45)
    if len(idxs) == 0:
        return []
    out = []
    for i in np.asarray(idxs).flatten():
        out.append([float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(sc[i])])
    return out


def main():
    ap = argparse.ArgumentParser(description="SGX-SLAM single-sequence RGB-D runner")
    ap.add_argument("--seq", type=pathlib.Path, required=True, help="Path to RGB-D sequence folder")
    ap.add_argument("--calib", choices=["tum_fr3", "bonn", "wild_mocap"], default="tum_fr3")
    ap.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--cuda-ransac", action="store_true", default=True, help="Use GPU 300-hyp Kabsch RANSAC (CUDA backend)")
    ap.add_argument("--cuda-epnp", action="store_true", help="Use OpenCV EPnP hybrid mode (CUDA backend)")
    ap.add_argument("--dense", action="store_true", help="Enable dynamic-weighted sparse voxel-block TSDF mapping")
    ap.add_argument("--voxel", type=float, default=0.03, help="TSDF voxel size in meters (default: 0.03)")
    ap.add_argument("--max-frames", type=int, default=0, help="Optional frame cap (0 = full sequence)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for ONNXRuntime")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-ply", type=pathlib.Path, default=None, help="Export static TSDF mesh as .ply (CPU dense mode)")
    args = ap.parse_args()

    seq_dir = args.seq.resolve()
    pairs = associate_rgb_depth(seq_dir)
    if args.max_frames > 0:
        pairs = pairs[: args.max_frames]
    if not pairs:
        raise RuntimeError(f"No associated RGB-D pairs found in {seq_dir}")

    ds2 = args.calib == "wild_mocap"
    K, depth_scale = load_sequence_calibration(seq_dir, args.calib, downsample_2x=ds2)

    cfg = SGXConfig(
        feature_type="xfeat",
        semantic_mode="depth_band",
        use_geo_field=True,
        use_rags=True,
        use_subpix=True,
        use_info_weights=True,
        use_depth_term=True,
        use_loop_closure=True,
        use_dense_mapping=args.dense,
        tsdf_voxel_size=args.voxel,
        seed=args.seed,
    )

    xfeat_onnx = str(ROOT / "models" / "xfeat_320x224.onnx")
    yolo_onnx = str(ROOT / "models" / "yolov8n.onnx")

    t_start = time.perf_counter()
    if args.backend == "cuda":
        from sgx_slam.cuda_backend import SGXSLAMCuda

        so_path = str(ROOT / "sgx_slam" / "cuda" / "libsgx_cuda.so")
        xfeat_eng = str(ROOT / "models" / "xfeat_320x224_fp16.engine")
        yolo_eng = str(ROOT / "models" / "yolov8n_fp16.engine")
        first_rgb = cv2.imread(pairs[0][1])
        if ds2:
            first_rgb = cv2.resize(first_rgb, (first_rgb.shape[1] // 2, first_rgb.shape[0] // 2))
        slam = SGXSLAMCuda(
            K,
            so_path,
            xfeat_eng,
            yolo_eng,
            cfg,
            img_hw=first_rgb.shape[:2],
            use_cuda_ransac=(not args.cuda_epnp),
        )
        for idx, (st, rp, dp) in enumerate(pairs):
            rgb = cv2.imread(rp)
            dep = cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / depth_scale
            if ds2:
                rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
                dep = cv2.resize(dep, (dep.shape[1] // 2, dep.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
            slam.process_frame(idx, st, rgb, dep)
        stamps, poses_online, poses_pgo = slam.finalize_pgo()
        slam.close()
    else:
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        yolo_sess = ort.InferenceSession(yolo_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        slam = SGXSLAM(K, xfeat_onnx, cfg, threads=args.threads)
        for idx, (st, rp, dp) in enumerate(pairs):
            rgb = cv2.imread(rp)
            dep = cv2.imread(dp, cv2.IMREAD_UNCHANGED).astype(np.float32) / depth_scale
            if ds2:
                rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
                dep = cv2.resize(dep, (dep.shape[1] // 2, dep.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
            boxes = detect_person_yolov8_onnx(yolo_sess, rgb)
            slam.process_frame(idx, st, rgb, dep, boxes)
        stamps, poses_online, poses_pgo = slam.finalize_pgo()
        if args.save_ply is not None and slam.tsdf is not None:
            args.save_ply.parent.mkdir(parents=True, exist_ok=True)
            slam.tsdf.save_ply(str(args.save_ply), min_weight=1.2)
            print(f"[MESH] Saved static TSDF mesh -> {args.save_ply}")

    elapsed = time.perf_counter() - t_start
    ms_per_frame = 1000.0 * elapsed / len(pairs)
    print(f"\n[DONE] {seq_dir.name} ({len(pairs)} frames, backend={args.backend}, dense={args.dense})")
    print(f"       Wall time: {ms_per_frame:.2f} ms/frame ({1000.0 / ms_per_frame:.2f} FPS)")
    print(f"       Keyframes: {slam.stats['kfs']} | Loops: {slam.stats['loops']}")

    gt_path = seq_dir / "groundtruth.txt"
    if gt_path.exists():
        gt = load_groundtruth(seq_dir)
        ev_on = evaluate_trajectory(stamps, poses_online, gt, max_diff=0.025, rpe_delta=30, include_series=False)
        ev_pg = evaluate_trajectory(stamps, poses_pgo, gt, max_diff=0.025, rpe_delta=30, include_series=False)
        print(f"       ATE RMSE (Online): {ev_on['ate_rmse']:.4f} m ({ev_on['ate_rmse']*100:.2f} cm)")
        print(f"       ATE RMSE (PGO):    {ev_pg['ate_rmse']:.4f} m ({ev_pg['ate_rmse']*100:.2f} cm)")
        print(f"       RPE (1.0 s):       {ev_pg['rpe_trans_rmse']:.4f} m / {ev_pg['rpe_rot_rmse_deg']:.2f} deg")


if __name__ == "__main__":
    main()
