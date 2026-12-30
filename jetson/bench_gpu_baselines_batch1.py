
import argparse, json, os, pathlib, subprocess, sys, time
import cv2
import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

ap = argparse.ArgumentParser(description="Jetson same-hardware GPU baselines Batch 1 (ReFusion, NICE-SLAM, DynaSLAM Mask R-CNN)")
ap.add_argument("--data-dir", type=str, default=os.environ.get("SGX_DATA_DIR", str(REPO_ROOT / "datasets" / "rgbd_dataset_freiburg3_walking_xyz")))
ap.add_argument("--baselines-dir", type=str, default=os.environ.get("SGX_BASELINES_DIR", str(pathlib.Path.home() / "gpu_baselines_bench")))
ARGS = ap.parse_args()

SGX_DATA = ARGS.data_dir
BASE = ARGS.baselines_dir
from sgx_slam.eval_utils import evaluate_trajectory, load_groundtruth

meta = json.loads(open(os.path.join(SGX_DATA, "frames_meta.json")).read())

# Prepare standard TUM rgb.txt, depth.txt, associated.txt inside SGX_DATA (pointing to the exact 400 frames!)
with open(os.path.join(SGX_DATA, "rgb.txt"), "w") as fr, \
     open(os.path.join(SGX_DATA, "depth.txt"), "w") as fd, \
     open(os.path.join(SGX_DATA, "associated.txt"), "w") as fa:
    fr.write("# timestamp filename\n")
    fd.write("# timestamp filename\n")
    for it in meta:
        ts = f"{it['stamp']:.6f}"
        fr.write(f"{ts} {it['rgb']}\n")
        fd.write(f"{ts} {it['dep']}\n")
        fa.write(f"{ts} {it['dep']} {ts} {it['rgb']}\n")

gt = load_groundtruth(pathlib.Path(SGX_DATA))
results = {
    "device": "Jetson Orin NX 16GB (CUDA 11.4, sm_87, 25W)",
    "resolution": "640x480",
    "sequence": "TUM fr3/walking_xyz (400 frames)",
}

# =========================================================================
# 1. ReFusion (Official PRBonn/refusion C++/CUDA sm_87)
# =========================================================================
print("\n=== [1/3] Running Official ReFusion (C++/CUDA sm_87) ===", flush=True)
ref_bin = os.path.join(BASE, "refusion", "build", "refusion_bench")
ref_res = {}
for vox in [0.01, 0.03]:
    traj_p = os.path.join(BASE, f"refusion_traj_{vox:.2f}.txt")
    r = subprocess.run([ref_bin, SGX_DATA, f"{vox:.2f}", traj_p], capture_output=True, text=True, timeout=420)
    print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print("ReFusion stderr:", r.stderr[-500:], flush=True)
        continue
    # Parse summary line & compute exact ATE RMSE on the 400 frames
    parsed = {}
    for tok in r.stdout.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try: parsed[k] = float(v)
            except: parsed[k] = v
    # Load trajectory
    stamps, poses = [], []
    if os.path.exists(traj_p):
        from scipy.spatial.transform import Rotation
        for ln in open(traj_p):
            sp = ln.strip().split()
            if len(sp) == 8:
                stamps.append(float(sp[0]))
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = [float(sp[1]), float(sp[2]), float(sp[3])]
                T[:3, :3] = Rotation.from_quat([float(sp[4]), float(sp[5]), float(sp[6]), float(sp[7])]).as_matrix()
                poses.append(T)
    if len(stamps) >= 10:
        ev = evaluate_trajectory(stamps, poses, gt, max_diff=0.025, rpe_delta=30, include_series=False)
        parsed["ate_rmse_m"] = round(float(ev["ate_rmse"]), 4)
        parsed["rpe_trans_m"] = round(float(ev["rpe_trans_rmse"]), 4)
    ref_res[f"voxel_{vox:.2f}m"] = parsed
results["refusion_cuda"] = ref_res

# =========================================================================
# 2. NICE-SLAM (Official cvg/nice-slam PyTorch CUDA, TUM fr3 config)
# =========================================================================
print("\n=== [2/3] Running Official NICE-SLAM (PyTorch CUDA, TUM fr3 config) ===", flush=True)
try:
    nice_dir = os.path.join(BASE, "nice-slam")
    sys.path.insert(0, nice_dir)
    import yaml
    from src import config as nice_cfg_mod
    from src.NICE_SLAM import NICE_SLAM

    cfg = nice_cfg_mod.load_config(
        os.path.join(nice_dir, "configs/TUM_RGBD/freiburg3_office.yaml"),
        os.path.join(nice_dir, "configs/nice_slam.yaml"),
    )
    cfg["data"]["input_folder"] = SGX_DATA
    cfg["data"]["output"] = os.path.join(BASE, "nice_out")
    cfg["pretrained_decoders"]["coarse"] = os.path.join(nice_dir, "pretrained/coarse.pt")
    cfg["pretrained_decoders"]["middle_fine"] = os.path.join(nice_dir, "pretrained/middle_fine.pt")
    # Disable visualization & mesh disk dump overhead during pure speed profiling
    cfg["tracking"]["vis_freq"] = 99999
    cfg["tracking"]["vis_inside_freq"] = 99999
    cfg["mapping"]["vis_freq"] = 99999
    cfg["mapping"]["vis_inside_freq"] = 99999
    cfg["mapping"]["mesh_freq"] = 99999
    cfg["mapping"]["ckpt_freq"] = 99999
    cfg["verbose"] = False

    class _Args:
        input_folder = SGX_DATA
        output = os.path.join(BASE, "nice_out")
        nice = True

    # NICE-SLAM imports skimage only for marching-cubes mesh export (disabled during speed bench)
    try:
        import skimage
    except ImportError:
        import types
        sk = types.ModuleType("skimage")
        sk.measure = types.ModuleType("skimage.measure")
        sys.modules["skimage"] = sk
        sys.modules["skimage.measure"] = sk.measure

    os.makedirs(cfg["data"]["output"], exist_ok=True)
    # Run NICE-SLAM Tracker & Mapper sequentially in-process for exact per-frame timing over 25 frames!
    from src.Tracker import Tracker as NiceTracker
    from src.Mapper import Mapper as NiceMapper
    torch.cuda.reset_peak_memory_stats()
    slam_n = NICE_SLAM(cfg, _Args())
    tracker = NiceTracker(cfg, _Args(), slam_n)
    mapper = NiceMapper(cfg, _Args(), slam_n, coarse_mapper=False)

    # First frame init mapping (iters_first)
    idx0, gt_color0, gt_depth0, gt_c2w0 = slam_n.frame_reader[0]
    slam_n.estimate_c2w_list[0] = gt_c2w0.cpu()
    torch.cuda.synchronize()
    t_init0 = time.perf_counter()
    mapper.optimize_map(
        cfg["mapping"]["iters_first"], mapper.lr_factor, 0,
        gt_color0.to(mapper.device), gt_depth0.to(mapper.device), gt_c2w0.to(mapper.device),
        [], [], [], [], [],
    )
    torch.cuda.synchronize()
    t_init_ms = (time.perf_counter() - t_init0) * 1000.0
    print(f"  NICE-SLAM frame-0 init mapping ({cfg['mapping']['iters_first']} iters): {t_init_ms:.1f} ms", flush=True)

    # Measure steady-state per-frame Tracking (200 iters, 5000 px) + Mapping (60 iters, 5000 px, every_frame=1)
    # directly using NICE-SLAM's exact optimize_cam_in_batch & optimize_map routines over 15 frames!
    trk_times, map_times = [], []
    kf_dict = [{"gt_c2w": gt_c2w0.cpu(), "idx": 0, "color": gt_color0.cpu(), "depth": gt_depth0.cpu(), "est_c2w": gt_c2w0.clone()}]
    kf_list = [0]
    from src.common import get_camera_from_tensor, get_tensor_from_camera
    prev_c2w = gt_c2w0.clone()
    for f_i in range(1, 16):
        _, col_i, dep_i, gt_i = slam_n.frame_reader[f_i]
        col_g = col_i.to(tracker.device)
        dep_g = dep_i.to(tracker.device)
        # Tracking step (exact NICE-SLAM TUM config: 200 iters, 5000 pixels)
        torch.cuda.synchronize()
        tt0 = time.perf_counter()
        cam_tensor = get_tensor_from_camera(prev_c2w).to(tracker.device).detach()
        cam_tensor.requires_grad_(True)
        opt = torch.optim.Adam([cam_tensor], lr=cfg["tracking"]["lr"])
        for _ in range(cfg["tracking"]["iters"]):
            opt.zero_grad()
            loss = tracker.optimize_cam_in_batch(cam_tensor, col_g, dep_g, cfg["tracking"]["pixels"], opt)
        torch.cuda.synchronize()
        trk_times.append((time.perf_counter() - tt0) * 1000.0)
        est_c2w = get_camera_from_tensor(cam_tensor.detach()).cpu()
        slam_n.estimate_c2w_list[f_i] = est_c2w
        prev_c2w = est_c2w

        # Mapping step (exact NICE-SLAM TUM config: every_frame=1, 60 iters, 5000 pixels)
        torch.cuda.synchronize()
        tm0 = time.perf_counter()
        mapper.optimize_map(
            cfg["mapping"]["iters"], mapper.lr_factor, f_i,
            col_g, dep_g, gt_i.to(mapper.device),
            kf_dict, kf_list, [], [], [],
        )
        torch.cuda.synchronize()
        map_times.append((time.perf_counter() - tm0) * 1000.0)
        print(f"  NICE-SLAM f={f_i:02d}: track={trk_times[-1]:.1f} ms | map={map_times[-1]:.1f} ms | total={trk_times[-1]+map_times[-1]:.1f} ms", flush=True)

    tr_m = float(np.mean(trk_times[2:]))
    mp_m = float(np.mean(map_times[2:]))
    tot_m = tr_m + mp_m
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    results["nice_slam_cuda"] = {
        "config": "TUM_RGBD/freiburg3_office.yaml (track 200it/5000px, map 60it/5000px, every_frame=1)",
        "init_frame0_ms": round(t_init_ms, 1),
        "track_ms": round(tr_m, 1),
        "map_ms": round(mp_m, 1),
        "total_ms": round(tot_m, 1),
        "fps": round(1000.0 / tot_m, 3),
        "peak_gpu_mb": peak_mb,
    }
    print(f"  NICE-SLAM SUMMARY: track={tr_m:.1f} ms, map={mp_m:.1f} ms, total={tot_m:.1f} ms ({1000.0/tot_m:.3f} FPS), peak_vram={peak_mb} MB", flush=True)
    del slam_n, tracker, mapper
    torch.cuda.empty_cache()
except Exception as e:
    import traceback
    traceback.print_exc()
    results["nice_slam_cuda"] = {"error": str(e)}

# =========================================================================
# 3. DynaSLAM GPU Semantic Segmentation Stage (Mask R-CNN ResNet-50-FPN CUDA)
# =========================================================================
print("\n=== [3/3] Running DynaSLAM Mask R-CNN (ResNet-50-FPN CUDA FP32 & FP16) ===", flush=True)
try:
    import torchvision
    import torchvision.ops.boxes as tv_boxes
    import torchvision.ops.roi_align as tv_roi
    import torch.nn.functional as F
    from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights

    # Pure-PyTorch CUDA fallback for nms & roi_align if JetPack torch/torchvision C++ ABI mismatches
    def _pt_nms(boxes, scores, iou_threshold):
        if boxes.numel() == 0:
            return torch.empty((0,), dtype=torch.int64, device=boxes.device)
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        order = scores.argsort(descending=True)
        keep = []
        while order.numel() > 0:
            i = int(order[0].item())
            keep.append(i)
            if order.numel() == 1:
                break
            rest = order[1:]
            xx1 = torch.maximum(x1[i], x1[rest])
            yy1 = torch.maximum(y1[i], y1[rest])
            xx2 = torch.minimum(x2[i], x2[rest])
            yy2 = torch.minimum(y2[i], y2[rest])
            inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
            iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
            order = rest[iou <= iou_threshold]
        return torch.tensor(keep, dtype=torch.int64, device=boxes.device)

    def _pt_roi_align(inp, boxes, output_size, spatial_scale=1.0, sampling_ratio=-1, aligned=False):
        if isinstance(output_size, int):
            oh = ow = output_size
        else:
            oh, ow = output_size
        if isinstance(boxes, (list, tuple)):
            cat_b = []
            for bi, b in enumerate(boxes):
                idx_col = torch.full((b.shape[0], 1), float(bi), device=b.device, dtype=b.dtype)
                cat_b.append(torch.cat([idx_col, b], dim=1))
            rois = torch.cat(cat_b, dim=0) if cat_b else torch.zeros((0, 5), device=inp.device, dtype=inp.dtype)
        else:
            rois = boxes
        n_rois = rois.shape[0]
        if n_rois == 0:
            return torch.zeros((0, inp.shape[1], oh, ow), device=inp.device, dtype=inp.dtype)
        B, C, H, W = inp.shape
        # Vectorized F.grid_sample across all ROIs for batch B=1
        x1 = rois[:, 1] * spatial_scale
        y1 = rois[:, 2] * spatial_scale
        x2 = rois[:, 3] * spatial_scale
        y2 = rois[:, 4] * spatial_scale
        gy = torch.linspace(0.5 / oh, 1.0 - 0.5 / oh, oh, device=inp.device, dtype=inp.dtype)
        gx = torch.linspace(0.5 / ow, 1.0 - 0.5 / ow, ow, device=inp.device, dtype=inp.dtype)
        xs = (x1[:, None] + (x2 - x1)[:, None] * gx[None, :]) / max(W - 1, 1) * 2.0 - 1.0
        ys = (y1[:, None] + (y2 - y1)[:, None] * gy[None, :]) / max(H - 1, 1) * 2.0 - 1.0
        grid = torch.stack([xs[:, None, :].expand(n_rois, oh, ow), ys[:, :, None].expand(n_rois, oh, ow)], dim=-1)
        feat_exp = inp[0:1].expand(n_rois, C, H, W)
        return F.grid_sample(feat_exp, grid, mode="bilinear", align_corners=True)

    try:
        _ = tv_boxes.nms(torch.tensor([[0.,0.,1.,1.]], device="cuda"), torch.tensor([0.9], device="cuda"), 0.5)
    except RuntimeError:
        tv_boxes.nms = _pt_nms
        tv_roi.roi_align = _pt_roi_align
        import torchvision.ops as tv_ops
        tv_ops.nms = _pt_nms
        tv_ops.roi_align = _pt_roi_align
        import torchvision.ops.poolers as tv_pool
        tv_pool.roi_align = _pt_roi_align

    model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT).cuda().eval()
    imgs = [cv2.imread(os.path.join(SGX_DATA, it["rgb"])) for it in meta[:35]]
    mrcnn_res = {}
    for mode_name, use_amp in [("fp32", False), ("fp16_amp", True)]:
        torch.cuda.reset_peak_memory_stats()
        ts, ts_bb = [], []
        with torch.no_grad():
            for idx, bgr in enumerate(imgs):
                t0 = time.perf_counter()
                rgb_t = torch.from_numpy(bgr[:, :, ::-1].copy()).cuda().permute(2, 0, 1).float().div_(255.0)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    # Also isolate pure ResNet-50-FPN backbone forward (100% native cuDNN, zero Python NMS!)
                    inp_img, _ = model.transform([rgb_t], None)
                    t_b0 = time.perf_counter()
                    _ = model.backbone(inp_img.tensors)
                    torch.cuda.synchronize()
                    t_b1 = time.perf_counter()
                    # Full Mask R-CNN end-to-end forward
                    t_f0 = time.perf_counter()
                    out_m = model([rgb_t])
                    torch.cuda.synchronize()
                    t_f1 = time.perf_counter()
                if idx >= 5:
                    ts_bb.append((t_b1 - t_b0) * 1000.0)
                    ts.append((t_f1 - t_f0) * 1000.0)
        mrcnn_res[mode_name] = {
            "backbone_r50_fpn_ms": round(float(np.mean(ts_bb)), 2),
            "full_maskrcnn_mean_ms": round(float(np.mean(ts)), 2),
            "full_maskrcnn_p95_ms": round(float(np.percentile(ts, 95)), 2),
            "fps_seg_only": round(1000.0 / float(np.mean(ts)), 2),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        }
        print(f"  Mask R-CNN R50-FPN ({mode_name}): backbone={mrcnn_res[mode_name]['backbone_r50_fpn_ms']} ms | full={mrcnn_res[mode_name]['full_maskrcnn_mean_ms']} ms (P95 {mrcnn_res[mode_name]['full_maskrcnn_p95_ms']} ms, {mrcnn_res[mode_name]['fps_seg_only']} FPS), vram={mrcnn_res[mode_name]['peak_gpu_mb']} MB", flush=True)
    results["dynaslam_maskrcnn_cuda"] = mrcnn_res
    del model
    torch.cuda.empty_cache()
except Exception as e:
    import traceback
    traceback.print_exc()
    results["dynaslam_maskrcnn_cuda"] = {"error": str(e)}

print("JSON_RESULT_BEGIN")
print(json.dumps(results, indent=2))
print("JSON_RESULT_END")
