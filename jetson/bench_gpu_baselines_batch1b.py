
import argparse, json, os, pathlib, sys, time, types
import cv2
import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description="Jetson Official NICE-SLAM PyTorch CUDA benchmark")
ap.add_argument("--data-dir", type=str, default=os.environ.get("SGX_DATA_DIR", str(REPO_ROOT / "datasets" / "rgbd_dataset_freiburg3_walking_xyz")))
ap.add_argument("--baselines-dir", type=str, default=os.environ.get("SGX_BASELINES_DIR", str(pathlib.Path.home() / "gpu_baselines_bench")))
ARGS = ap.parse_args()

SGX_DATA = ARGS.data_dir
BASE = ARGS.baselines_dir
meta = json.loads(open(os.path.join(SGX_DATA, "frames_meta.json")).read())
results = {}

# =========================================================================
# 1. Official NICE-SLAM (cvg/nice-slam, TUM_RGBD/freiburg3_office.yaml)
# =========================================================================
print("=== [1/2] Running Official NICE-SLAM (PyTorch CUDA, TUM fr3 config) ===", flush=True)
try:
    # Stub skimage, trimesh, matplotlib & mathutils.Matrix (for quaternion extraction) BEFORE importing NICE-SLAM
    from scipy.spatial.transform import Rotation as _ScipyRot
    class _QuatWrap:
        def __init__(self, q_wxyz):
            self._q = q_wxyz
        def __iter__(self): return iter(self._q)
        def __len__(self): return 4
        def __getitem__(self, i): return self._q[i]
    class _MatWrap:
        def __init__(self, arr):
            self._m = np.asarray(arr, dtype=np.float64)
        def to_quaternion(self):
            q_xyzw = _ScipyRot.from_matrix(self._m[:3, :3]).as_quat()
            return _QuatWrap([float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])])
    try:
        import mathutils
    except ImportError:
        mu = types.ModuleType("mathutils")
        mu.Matrix = _MatWrap
        sys.modules["mathutils"] = mu

    for _mod_name in ("skimage", "skimage.measure", "trimesh", "matplotlib", "matplotlib.pyplot"):
        try:
            __import__(_mod_name)
        except ImportError:
            _m = types.ModuleType(_mod_name)
            sys.modules[_mod_name] = _m
            if "." in _mod_name:
                _par, _ch = _mod_name.rsplit(".", 1)
                setattr(sys.modules[_par], _ch, _m)

    nice_dir = os.path.join(BASE, "nice-slam")
    os.chdir(nice_dir)
    sys.path.insert(0, nice_dir)
    from src import config as nice_cfg_mod
    from src.NICE_SLAM import NICE_SLAM
    from src.Tracker import Tracker as NiceTracker
    from src.Mapper import Mapper as NiceMapper
    from src.common import get_camera_from_tensor, get_tensor_from_camera

    cfg = nice_cfg_mod.load_config(
        os.path.join(nice_dir, "configs/TUM_RGBD/freiburg3_office.yaml"),
        os.path.join(nice_dir, "configs/nice_slam.yaml"),
    )
    cfg["data"]["input_folder"] = SGX_DATA
    cfg["data"]["output"] = os.path.join(BASE, "nice_out")
    cfg["pretrained_decoders"]["coarse"] = os.path.join(nice_dir, "pretrained/coarse.pt")
    cfg["pretrained_decoders"]["middle_fine"] = os.path.join(nice_dir, "pretrained/middle_fine.pt")
    cfg["tracking"]["vis_freq"] = 99999
    cfg["tracking"]["vis_inside_freq"] = 99999
    cfg["mapping"]["vis_freq"] = 99999
    cfg["mapping"]["vis_inside_freq"] = 99999
    cfg["mapping"]["mesh_freq"] = 99999
    cfg["mapping"]["ckpt_freq"] = 99999
    cfg["verbose"] = False
    os.makedirs(cfg["data"]["output"], exist_ok=True)

    class _Args:
        input_folder = SGX_DATA
        output = os.path.join(BASE, "nice_out")
        nice = True

    torch.cuda.reset_peak_memory_stats()
    slam_n = NICE_SLAM(cfg, _Args())
    tracker = NiceTracker(cfg, _Args(), slam_n)
    mapper = NiceMapper(cfg, _Args(), slam_n, coarse_mapper=False)

    idx0, gt_color0, gt_depth0, gt_c2w0 = slam_n.frame_reader[0]
    slam_n.estimate_c2w_list[0] = gt_c2w0.cpu()
    lr_fac = float(cfg["mapping"]["lr_factor"])
    torch.cuda.synchronize()
    t_init0 = time.perf_counter()
    mapper.optimize_map(
        20, lr_fac, 0,
        gt_color0.to(mapper.device), gt_depth0.to(mapper.device), gt_c2w0.to(mapper.device),
        [], [], cur_c2w=gt_c2w0.to(mapper.device),
    )
    torch.cuda.synchronize()
    t_init20_ms = (time.perf_counter() - t_init0) * 1000.0
    print(f"  NICE-SLAM warmup map (20 iters): {t_init20_ms:.1f} ms", flush=True)

    # Measure exact official steady-state per-frame Tracking (200 iters, 5000 px) & Mapping (60 iters, 5000 px, every_frame=1)
    # over 3 frames (each frame takes ~1-2 min on Jetson Orin NX!)
    trk_times, map_times = [], []
    kf_dict = [{"gt_c2w": gt_c2w0.cpu(), "idx": 0, "color": gt_color0.cpu(), "depth": gt_depth0.cpu(), "est_c2w": gt_c2w0.clone()}]
    kf_list = [0]
    prev_c2w = gt_c2w0.clone()
    tracker.decoders = slam_n.shared_decoders.to(tracker.device)
    for f_i in range(1, 3):
        _, col_i, dep_i, gt_i = slam_n.frame_reader[f_i]
        col_g = col_i.to(tracker.device)
        dep_g = dep_i.to(tracker.device)
        tracker.c = {k: v.clone().to(tracker.device) for k, v in mapper.c.items()}
        torch.cuda.synchronize()
        tt0 = time.perf_counter()
        cam_tensor = get_tensor_from_camera(prev_c2w).to(tracker.device).detach()
        cam_tensor.requires_grad_(True)
        opt = torch.optim.Adam([cam_tensor], lr=cfg["tracking"]["lr"])
        for _ in range(cfg["tracking"]["iters"]):
            _ = tracker.optimize_cam_in_batch(cam_tensor, col_g, dep_g, cfg["tracking"]["pixels"], opt)
        torch.cuda.synchronize()
        trk_times.append((time.perf_counter() - tt0) * 1000.0)
        est_3x4 = get_camera_from_tensor(cam_tensor.detach()).cpu()
        est_c2w = torch.eye(4, dtype=est_3x4.dtype)
        est_c2w[:3, :4] = est_3x4[:3, :4]
        slam_n.estimate_c2w_list[f_i] = est_c2w
        prev_c2w = est_c2w

        torch.cuda.synchronize()
        tm0 = time.perf_counter()
        mapper.optimize_map(
            cfg["mapping"]["iters"], lr_fac, f_i,
            col_g, dep_g, gt_i.to(mapper.device),
            kf_dict, kf_list, cur_c2w=est_c2w.to(mapper.device),
        )
        torch.cuda.synchronize()
        map_times.append((time.perf_counter() - tm0) * 1000.0)
        print(f"  NICE-SLAM f={f_i:02d}: track={trk_times[-1]:.1f} ms | map={map_times[-1]:.1f} ms | total={trk_times[-1]+map_times[-1]:.1f} ms", flush=True)

    tr_m = float(np.mean(trk_times))
    mp_m = float(np.mean(map_times))
    tot_m = tr_m + mp_m
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    results["nice_slam_cuda"] = {
        "config": "TUM_RGBD/freiburg3_office.yaml (track 200it/5000px, map 60it/5000px, every_frame=1)",
        "track_ms": round(tr_m, 1),
        "map_ms": round(mp_m, 1),
        "total_ms": round(tot_m, 1),
        "fps": round(1000.0 / tot_m, 3),
        "peak_gpu_mb": peak_mb,
    }
    print(f"  NICE-SLAM SUMMARY: track={tr_m:.1f} ms, map={mp_m:.1f} ms, total={tot_m:.1f} ms ({1000.0/tot_m:.3f} FPS), vram={peak_mb} MB", flush=True)
    del slam_n, tracker, mapper
    torch.cuda.empty_cache()
except Exception as e:
    import traceback
    traceback.print_exc()
    results["nice_slam_cuda"] = {"error": str(e)}

# Skip Mask R-CNN re-run since already saved in batch1.json
print("\n=== [2/2] Mask R-CNN already benchmarked (skipping) ===", flush=True)

print("JSON_RESULT_BEGIN")
print(json.dumps(results, indent=2))
print("JSON_RESULT_END")
