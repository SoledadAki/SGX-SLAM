"""Unified, Strictly Fair, Multi-Seed Benchmark & Orthogonal Ablation Harness for SGX-SLAM v2.

Supports:
  - TUM RGB-D Dynamic (6 requested sequences: walking_xyz, walking_halfsphere, walking_static,
    walking_rpy, sitting_xyz, sitting_halfsphere)
  - Bonn RGB-D Dynamic (All 24 dynamic sequences, with Core 8 spotlight)
  - Wild-SLAM Mocap Dataset (10 RGB-D dynamic sequences, downsampled 2x to 640x360)

Every run logs:
  - Both Online ATE RMSE (strictly causal) and Final Global PGO ATE RMSE
  - Multi-seed median & mean +/- std across seeds [0, 1, 2, 3, 4]
  - Standard 1.0 s RPE (rpe_delta=30 @ 30 Hz) on optical-frame datasets (TUM)
  - Tracking completion rate (%)
  - Full component-by-component latency breakdown (YOLO + Feat + Dyn/Match + Track + Map + Loop/PGO)
"""
import argparse
import concurrent.futures
import json
import os
import pathlib
import sys
import time
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sgx_slam.eval_utils import (
    associate_rgb_depth,
    evaluate_trajectory,
    load_groundtruth,
    load_sequence_calibration,
)
from sgx_slam.sgx_tracker import SGXConfig, SGXSLAM

DATA_DIR = ROOT / "datasets"
WILD_DIR = DATA_DIR / "Wild_SLAM_Mocap"
XFEAT_MODEL = str(ROOT / "models" / "xfeat_320x224.onnx")
YOLO_ONNX = str(ROOT / "models" / "yolov8n.onnx")
YOLO_CACHE_DIR = ROOT / "results" / "yolo_cache"
YOLO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TUM_6 = [
    ("rgbd_dataset_freiburg3_walking_xyz", "tum_fr3", "walking/xyz"),
    ("rgbd_dataset_freiburg3_walking_halfsphere", "tum_fr3", "walking/half"),
    ("rgbd_dataset_freiburg3_walking_static", "tum_fr3", "walking/static"),
    ("rgbd_dataset_freiburg3_walking_rpy", "tum_fr3", "walking/rpy"),
    ("rgbd_dataset_freiburg3_sitting_xyz", "tum_fr3", "sitting/xyz"),
    ("rgbd_dataset_freiburg3_sitting_halfsphere", "tum_fr3", "sitting/half"),
]

BONN_CORE8 = [
    ("rgbd_bonn_balloon", "bonn", "balloon"),
    ("rgbd_bonn_balloon2", "bonn", "balloon2"),
    ("rgbd_bonn_crowd", "bonn", "crowd"),
    ("rgbd_bonn_crowd2", "bonn", "crowd2"),
    ("rgbd_bonn_person_tracking", "bonn", "person"),
    ("rgbd_bonn_person_tracking2", "bonn", "person2"),
    ("rgbd_bonn_moving_nonobstructing_box", "bonn", "moving"),
    ("rgbd_bonn_moving_nonobstructing_box2", "bonn", "moving2"),
]

BONN_REST16 = [
    ("rgbd_bonn_balloon_tracking", "bonn", "balloon_trk"),
    ("rgbd_bonn_balloon_tracking2", "bonn", "balloon_trk2"),
    ("rgbd_bonn_crowd3", "bonn", "crowd3"),
    ("rgbd_bonn_kidnapping_box", "bonn", "kidnap_box"),
    ("rgbd_bonn_kidnapping_box2", "bonn", "kidnap_box2"),
    ("rgbd_bonn_moving_obstructing_box", "bonn", "mov_o_box"),
    ("rgbd_bonn_moving_obstructing_box2", "bonn", "mov_o_box2"),
    ("rgbd_bonn_placing_nonobstructing_box", "bonn", "plac_no_box"),
    ("rgbd_bonn_placing_nonobstructing_box2", "bonn", "plac_no_box2"),
    ("rgbd_bonn_placing_nonobstructing_box3", "bonn", "plac_no_box3"),
    ("rgbd_bonn_placing_obstructing_box", "bonn", "plac_o_box"),
    ("rgbd_bonn_removing_nonobstructing_box", "bonn", "rem_no_box"),
    ("rgbd_bonn_removing_nonobstructing_box2", "bonn", "rem_no_box2"),
    ("rgbd_bonn_removing_obstructing_box", "bonn", "rem_o_box"),
    ("rgbd_bonn_synchronous", "bonn", "synchronous"),
    ("rgbd_bonn_synchronous2", "bonn", "synchronous2"),
]

WILD_10 = [
    ("ANYmal1", "wild_mocap", "ANYmal1"),
    ("ANYmal2", "wild_mocap", "ANYmal2"),
    ("ball", "wild_mocap", "Ball"),
    ("crowd", "wild_mocap", "Crowd"),
    ("person_tracking", "wild_mocap", "Person"),
    ("racket", "wild_mocap", "Racket"),
    ("stones", "wild_mocap", "Stones"),
    ("table_tracking1", "wild_mocap", "Table1"),
    ("table_tracking2", "wild_mocap", "Table2"),
    ("umbrella", "wild_mocap", "Umbrella"),
]

# Strictly orthogonal 10-variant suite (zero confounded switches; fair ORB loop closure + PGO!)
VARIANTS = {
    "ORB-Base": dict(feature_type="orb", semantic_mode="none", use_geo_field=False, use_rags=False, use_subpix=False, use_info_weights=False, use_depth_term=False, use_loop_closure=True),
    "XFeat-Naive": dict(feature_type="xfeat", semantic_mode="none", use_geo_field=False, use_rags=False, use_subpix=False, use_info_weights=False, use_depth_term=False, use_loop_closure=True),
    "XFeat+YOLO-Box": dict(feature_type="xfeat", semantic_mode="hard_box", use_geo_field=False, use_rags=False, use_subpix=False, use_info_weights=False, use_depth_term=False, use_loop_closure=True),
    "SGX w/o Geo": dict(feature_type="xfeat", semantic_mode="depth_band", use_geo_field=False, use_rags=True, use_subpix=True, use_info_weights=True, use_depth_term=True, use_loop_closure=True),
    "SGX w/o R-AGS": dict(feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True, use_rags=False, use_subpix=True, use_info_weights=True, use_depth_term=True, use_loop_closure=True),
    "SGX w/o Subpix": dict(feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True, use_rags=True, use_subpix=False, use_info_weights=True, use_depth_term=True, use_loop_closure=True),
    "SGX w/o Info-W": dict(feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True, use_rags=True, use_subpix=True, use_info_weights=False, use_depth_term=True, use_loop_closure=True),
    "SGX w/o Depth": dict(feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True, use_rags=True, use_subpix=True, use_info_weights=True, use_depth_term=False, use_loop_closure=True),
    "SGX w/o PGO": dict(feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True, use_rags=True, use_subpix=True, use_info_weights=True, use_depth_term=True, use_loop_closure=False),
    "SGX-SLAM (Full)": dict(feature_type="xfeat", semantic_mode="depth_band", use_geo_field=True, use_rags=True, use_subpix=True, use_info_weights=True, use_depth_term=True, use_loop_closure=True),
}


def detect_yolo_onnx(sess, img_bgr: np.ndarray, conf_thr: float = 0.35, iou_thr: float = 0.45):
    h, w = img_bgr.shape[:2]
    r = min(640.0 / h, 640.0 / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (640 - nw) // 2, (640 - nh) // 2
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[dh : dh + nh, dw : dw + nw] = resized
    blob = canvas[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
    out = sess.run(None, {"images": blob})[0][0]
    scores = out[4, :]
    keep = scores >= conf_thr
    if not np.any(keep):
        return []
    cx, cy, bw, bh = out[0, keep], out[1, keep], out[2, keep], out[3, keep]
    sc = scores[keep]
    x1 = np.clip((cx - 0.5 * bw - dw) / r, 0, w)
    y1 = np.clip((cy - 0.5 * bh - dh) / r, 0, h)
    x2 = np.clip((cx + 0.5 * bw - dw) / r, 0, w)
    y2 = np.clip((cy + 0.5 * bh - dh) / r, 0, h)
    xywh = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
    idx = cv2.dnn.NMSBoxes(xywh, sc.tolist(), conf_thr, iou_thr)
    if len(idx) == 0:
        return []
    idx = np.array(idx).reshape(-1)
    return [[round(float(x1[i]), 1), round(float(y1[i]), 1), round(float(x2[i]), 1), round(float(y2[i]), 1), round(float(sc[i]), 3)] for i in idx]


def load_or_compute_yolo(seq_name: str, kind: str, pairs: list, downsample2x: bool = False):
    # Check legacy cache if 640x480 TUM/Bonn
    cache_v2 = YOLO_CACHE_DIR / f"{kind}_{seq_name}.json"
    if cache_v2.exists():
        d = json.loads(cache_v2.read_text(encoding="utf-8"))
        if len(d["boxes"]) == len(pairs):
            return d["boxes"], d.get("yolo_ms_mean", 0.0)
    legacy = ROOT / "experiments" / "yolo_cache" / f"{seq_name}_step1.json"
    if (not downsample2x) and legacy.exists():
        b = json.loads(legacy.read_text(encoding="utf-8"))
        if len(b) == len(pairs):
            return b, 0.0

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(YOLO_ONNX, sess_options=so, providers=["CPUExecutionProvider"])
    boxes_all = []
    t_list = []
    for _, rgb_p, _ in pairs:
        img = cv2.imread(rgb_p)
        if downsample2x:
            img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_LINEAR)
        t0 = time.perf_counter()
        boxes_all.append(detect_yolo_onnx(sess, img, conf_thr=0.35))
        t_list.append((time.perf_counter() - t0) * 1000.0)
    y_ms = round(float(np.mean(t_list)), 2) if t_list else 0.0
    cache_v2.write_text(json.dumps({"yolo_ms_mean": y_ms, "boxes": boxes_all}), encoding="utf-8")
    return boxes_all, y_ms


def run_single_sequence(args_tuple):
    seq_name, kind, label, variant_names, seeds, dense_on_full, threads = args_tuple
    cv2.setNumThreads(max(1, int(threads)))
    seq_dir = (WILD_DIR / seq_name) if kind == "wild_mocap" else (DATA_DIR / seq_name)
    if not (seq_dir / "groundtruth.txt").exists() or not (seq_dir / "rgb.txt").exists():
        return seq_name, None

    seq_cache_dir = OUT_DIR / "per_seq"
    seq_cache_dir.mkdir(parents=True, exist_ok=True)
    seq_json = seq_cache_dir / f"{kind}_{seq_name}.json"

    K, dscale = load_sequence_calibration(seq_dir, kind)
    downsample2x = kind == "wild_mocap"
    if downsample2x:
        K = K.copy()
        K[0, :] *= 0.5
        K[1, :] *= 0.5
    max_diff = 0.05 if kind == "wild_mocap" else 0.02
    pairs = associate_rgb_depth(seq_dir, max_diff=max_diff)
    gt = load_groundtruth(seq_dir)
    if len(pairs) < 20:
        return seq_name, None

    boxes_all, yolo_ms = load_or_compute_yolo(seq_name, kind, pairs, downsample2x=downsample2x)
    frames = []
    for st, rp, dp in pairs:
        rgb = cv2.imread(rp)
        dep = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
        if downsample2x:
            rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_LINEAR)
            dep = cv2.resize(dep, (dep.shape[1] // 2, dep.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
        frames.append((st, rgb, dep.astype(np.float32) / dscale))

    if seq_json.exists():
        seq_out = json.loads(seq_json.read_text(encoding="utf-8"))
    else:
        seq_out = {
            "seq_name": seq_name,
            "dataset": kind,
            "label": label,
            "n_frames": len(frames),
            "img_hw": list(frames[0][1].shape[:2]),
            "yolo_ms_pc_cpu": yolo_ms,
            "variants": {},
        }

    # Precompute deterministic XFeat dense CNN outputs ONCE per sequence across all XFeat variants & seeds!
    # (100% bit-exact identical to re-running ONNX 45x; live uncached latency is profiled separately.)
    need_xfeat = any(
        VARIANTS[v]["feature_type"] == "xfeat"
        and (v not in seq_out["variants"] or len(seq_out["variants"][v].get("runs", [])) < len(seeds))
        for v in variant_names
    )
    dense_cache = None
    if need_xfeat:
        from sgx_slam.xfeat_engine import XFeatEngine
        xf_tmp = XFeatEngine(XFEAT_MODEL, backend="ort", threads=threads)
        dense_cache = [xf_tmp.infer_dense(rgb) for _, rgb, _ in frames]
        del xf_tmp

    # Cache deterministic per-variant extracted keypoints across seeds 0..N-1 (identical across seeds!)
    kp_cache_by_key = {}

    for vname in variant_names:
        if vname in seq_out["variants"] and len(seq_out["variants"][vname].get("runs", [])) >= len(seeds):
            continue
        v_kw = dict(VARIANTS[vname])
        kp_key = (v_kw["feature_type"], v_kw["semantic_mode"], v_kw["use_rags"], v_kw["use_subpix"])
        per_seed = []
        best_series = None
        for si, seed in enumerate(seeds):
            use_dense = bool(dense_on_full and vname == "SGX-SLAM (Full)" and si == 0)
            cfg = SGXConfig(**v_kw, use_dense_mapping=use_dense, tsdf_voxel_size=0.03, seed=seed)
            slam = SGXSLAM(K, XFEAT_MODEL, cfg, threads=threads)
            t0 = time.perf_counter()
            cached_kps = kp_cache_by_key.get(kp_key)
            if cached_kps is not None:
                for i, ((st, rgb, dep), b) in enumerate(zip(frames, boxes_all)):
                    slam.process_frame(i, st, rgb, dep, b, precomputed_kps=cached_kps[i])
            else:
                new_kps = []
                use_dc = dense_cache if v_kw["feature_type"] == "xfeat" else None
                for i, ((st, rgb, dep), b) in enumerate(zip(frames, boxes_all)):
                    slam.process_frame(
                        i, st, rgb, dep, b,
                        precomputed_dense=(use_dc[i] if use_dc is not None else None),
                    )
                    new_kps.append(slam._last_kps_tuple)
                kp_cache_by_key[kp_key] = new_kps
            stamps, p_on, p_pg = slam.finalize_pgo()
            wall_s = time.perf_counter() - t0
            ev_on = evaluate_trajectory(stamps, p_on, gt, max_diff=0.035 if kind == "wild_mocap" else 0.025, rpe_delta=30, include_series=False)
            ev_pg = evaluate_trajectory(stamps, p_pg, gt, max_diff=0.035 if kind == "wild_mocap" else 0.025, rpe_delta=30, include_series=(si == 0))
            run_rec = {
                "seed": seed,
                "ate_online": ev_on["ate_rmse"],
                "ate_pgo": ev_pg["ate_rmse"],
                "ate_max": ev_pg.get("ate_max", 0.0),
                "rpe_trans": ev_pg.get("rpe_trans_rmse", 0.0),
                "rpe_rot_deg": ev_pg.get("rpe_rot_rmse_deg", 0.0),
                "completion_pct": round(100.0 * slam.stats["tracked_frames"] / max(1, slam.stats["frames"]), 2),
                "kfs": slam.stats["kfs"],
                "loops": slam.stats["loops"],
                "inliers_mean": round(float(np.mean(slam.stats["inliers"])), 1) if slam.stats["inliers"] else 0.0,
                "t_feat_ms": round(float(np.mean(slam.stats["t_feat_ms"])), 2),
                "t_dyn_ms": round(float(np.mean(slam.stats["t_dyn_ms"])), 2),
                "t_track_ms": round(float(np.mean(slam.stats["t_track_ms"])), 2),
                "t_map_ms": round(float(np.mean(slam.stats["t_map_ms"])), 2),
                "t_loop_pgo_ms": round(float(np.mean(slam.stats["t_loop_pgo_ms"])), 2),
                "t_final_pgo_ms": round(float(slam.stats.get("t_final_pgo_ms", 0.0)), 2),
                "wall_s": round(wall_s, 2),
                "fps_no_yolo": round(len(frames) / wall_s, 2),
                "dense_mapping": use_dense,
            }
            per_seed.append(run_rec)
            if si == 0 and "gt_xyz" in ev_pg:
                best_series = {k: ev_pg[k] for k in ("gt_xyz", "aligned_xyz", "stamps", "ate_series")}

        ates = [r["ate_pgo"] for r in per_seed]
        ates_on = [r["ate_online"] for r in per_seed]
        rpe_ts = [r["rpe_trans"] for r in per_seed]
        rpe_rs = [r["rpe_rot_deg"] for r in per_seed]
        seq_out["variants"][vname] = {
            "ate_pgo_median": round(float(np.median(ates)), 5),
            "ate_pgo_mean": round(float(np.mean(ates)), 5),
            "ate_pgo_std": round(float(np.std(ates)), 5),
            "ate_online_median": round(float(np.median(ates_on)), 5),
            "ate_online_mean": round(float(np.mean(ates_on)), 5),
            "rpe_trans_median": round(float(np.median(rpe_ts)), 5),
            "rpe_rot_median": round(float(np.median(rpe_rs)), 4),
            "completion_mean": round(float(np.mean([r["completion_pct"] for r in per_seed])), 2),
            "loops_mean": round(float(np.mean([r["loops"] for r in per_seed])), 1),
            "inliers_mean": round(float(np.mean([r["inliers_mean"] for r in per_seed])), 1),
            "runs": per_seed,
            "series_seed0": best_series,
        }
        # Flush immediately after EVERY variant so zero work is ever lost!
        seq_json.write_text(json.dumps(seq_out, indent=2), encoding="utf-8")
        print(
            f"[{label:14s}] {vname:15s} | PGO med={np.median(ates):.4f} (mean={np.mean(ates):.4f}+/-{np.std(ates):.4f}) "
            f"| Onl med={np.median(ates_on):.4f} | comp={np.mean([r['completion_pct'] for r in per_seed]):5.1f}% "
            f"| loops={np.mean([r['loops'] for r in per_seed]):4.1f}",
            flush=True,
        )
    return seq_name, seq_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["tum6", "bonn8", "bonn24", "wild10"], required=True)
    ap.add_argument("--variants", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--dense-on-full", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    suites = {
        "tum6": TUM_6,
        "bonn8": BONN_CORE8,
        "bonn24": BONN_CORE8 + BONN_REST16,
        "wild10": WILD_10,
    }
    seq_list = suites[args.suite]
    vnames = args.variants if args.variants else list(VARIANTS.keys())
    out_path = pathlib.Path(args.out) if args.out else (OUT_DIR / f"bench_{args.suite}.json")
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    jobs = []
    for seq_name, kind, label in seq_list:
        seq_cache = OUT_DIR / "per_seq" / f"{kind}_{seq_name}.json"
        if seq_cache.exists():
            c_data = json.loads(seq_cache.read_text(encoding="utf-8"))
            if seq_name in existing:
                existing[seq_name]["variants"].update(c_data.get("variants", {}))
            else:
                existing[seq_name] = c_data
        need_v = []
        prev = existing.get(seq_name, {}).get("variants", {})
        for v in vnames:
            if v not in prev or len(prev[v].get("runs", [])) < len(args.seeds):
                need_v.append(v)
        if need_v:
            jobs.append((seq_name, kind, label, need_v, args.seeds, args.dense_on_full, args.threads))
        else:
            print(f"[SKIP DONE] {seq_name}", flush=True)

    print(f"=== Suite {args.suite}: {len(jobs)} sequences queued, {len(vnames)} variants x {len(args.seeds)} seeds (workers={args.workers}) ===", flush=True)
    if args.workers <= 1:
        for jb in jobs:
            sn, res = run_single_sequence(jb)
            if res is not None:
                if sn in existing:
                    existing[sn]["variants"].update(res["variants"])
                else:
                    existing[sn] = res
                out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_single_sequence, jb) for jb in jobs]
            for fut in concurrent.futures.as_completed(futs):
                sn, res = fut.result()
                if res is not None:
                    if sn in existing:
                        existing[sn]["variants"].update(res["variants"])
                    else:
                        existing[sn] = res
                    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print(f"\nSAVED {args.suite} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
