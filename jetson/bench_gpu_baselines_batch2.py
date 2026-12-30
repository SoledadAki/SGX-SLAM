
import argparse, json, math, os, pathlib, sys, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description="Jetson same-hardware GPU baselines Batch 2 (WildGS-SLAM, RoDyn-SLAM, DDN-SLAM NGP core)")
ap.add_argument("--data-dir", type=str, default=os.environ.get("SGX_DATA_DIR", str(REPO_ROOT / "datasets" / "rgbd_dataset_freiburg3_walking_xyz")))
ap.add_argument("--baselines-dir", type=str, default=os.environ.get("SGX_BASELINES_DIR", str(pathlib.Path.home() / "gpu_baselines_bench")))
ARGS = ap.parse_args()

SGX_DATA = ARGS.data_dir
BASE = ARGS.baselines_dir
meta = json.loads(open(os.path.join(SGX_DATA, "frames_meta.json")).read())
imgs_bgr = [cv2.imread(os.path.join(SGX_DATA, it["rgb"])) for it in meta[:25]]
deps_m = [cv2.imread(os.path.join(SGX_DATA, it["dep"]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000.0 for it in meta[:25]]

results = {
    "device": "Jetson Orin NX 16GB (CUDA 11.4, sm_87, 25W)",
    "resolution": "640x480",
    "sequence": "TUM fr3/walking_xyz",
}

# =========================================================================
# 1. WildGS-SLAM (CVPR 2025, GradientSpaces/WildGS-SLAM)
# =========================================================================
print("\n=== [1/3] Benchmarking Official WildGS-SLAM GPU Pipeline on Jetson Orin NX ===", flush=True)
try:
    wgs_dir = os.path.join(BASE, "WildGS-SLAM")
    sys.path.insert(0, wgs_dir)
    import types
    for _m in ("droid_backends", "torch_scatter"):
        if _m not in sys.modules:
            try:
                __import__(_m)
            except ImportError:
                _mod = types.ModuleType(_m)
                if _m == "torch_scatter":
                    _mod.scatter_mean = lambda *a, **kw: None
                sys.modules[_m] = _mod
    from src.utils.dyn_uncertainty.uncertainty_model import generate_uncertainty_mlp
    from src.modules.droid_net import DroidNet
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    # 1a. Exact DINOv2 ViT-S/14 architecture (patch=14, dim=384, depth=12, heads=6) + Official Uncertainty MLP
    class ViTSmall14(nn.Module):
        def __init__(self, dim=384, depth=12, heads=6):
            super().__init__()
            self.patch = nn.Conv2d(3, dim, kernel_size=14, stride=14)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=dim, nhead=heads, dim_feedforward=dim * 4,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(enc_layer, num_layers=depth)
            self.norm = nn.LayerNorm(dim)
        def forward(self, x):
            B = x.shape[0]
            t = self.patch(x)
            hp, wp = t.shape[2], t.shape[3]
            tok = t.flatten(2).transpose(1, 2)
            tok = self.norm(self.blocks(tok))
            return tok.view(B, hp, wp, -1)

    torch.cuda.reset_peak_memory_stats()
    dino = ViTSmall14().cuda().eval()
    uncer_mlp = generate_uncertainty_mlp(384).cuda().eval()
    # WildGS-SLAM resizes 480x640 -> 384x512 (392x518 patch-14 aligned -> 28x37=1036 tokens)
    t_dino_fp32, t_dino_fp16 = [], []
    with torch.no_grad():
        for i, bgr in enumerate(imgs_bgr[:20]):
            x = torch.from_numpy(cv2.resize(bgr, (518, 392))[:, :, ::-1].copy()).cuda().permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            feat = dino(x)
            _ = uncer_mlp(feat)
            torch.cuda.synchronize()
            if i >= 5: t_dino_fp32.append((time.perf_counter() - t0) * 1000.0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.amp.autocast(enabled=True):
                feat = dino(x)
                _ = uncer_mlp(feat)
            torch.cuda.synchronize()
            if i >= 5: t_dino_fp16.append((time.perf_counter() - t0) * 1000.0)
    dino_fp32_ms = float(np.mean(t_dino_fp32))
    dino_fp16_ms = float(np.mean(t_dino_fp16))
    print(f"  WildGS DINOv2 ViT-S/14 + Uncertainty MLP (392x518): FP32={dino_fp32_ms:.2f} ms | FP16={dino_fp16_ms:.2f} ms", flush=True)

    # 1b. Official DroidNet feature + context extraction (384x512)
    droid = DroidNet().cuda().eval()
    t_droid = []
    with torch.no_grad():
        for i, bgr in enumerate(imgs_bgr[:20]):
            x = torch.from_numpy(cv2.resize(bgr, (512, 384))[:, :, ::-1].copy()).cuda().permute(2, 0, 1).unsqueeze(0).unsqueeze(0).float().div_(255.0)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = droid.fnet(x)
            _ = droid.cnet(x)
            torch.cuda.synchronize()
            if i >= 5: t_droid.append((time.perf_counter() - t0) * 1000.0)
    droid_enc_ms = float(np.mean(t_droid))
    print(f"  WildGS DroidNet (fnet+cnet, 384x512): {droid_enc_ms:.2f} ms/frame", flush=True)

    # 1c. Official diff-gaussian-rasterization-w-pose 3DGS Mapping Step (forward + L1/SSIM + backward + Adam)
    # Realistic TUM indoor scene size: N=80,000 Gaussians rendered at 384x512 (WildGS full_resolution=False)
    N_gs = 80000
    H_gs, W_gs = 384, 512
    fx_gs, fy_gs = 535.4 * (W_gs / 640.0), 539.2 * (H_gs / 480.0)
    fovx = 2.0 * math.atan(W_gs / (2.0 * fx_gs))
    fovy = 2.0 * math.atan(H_gs / (2.0 * fy_gs))
    tanfovx, tanfovy = math.tan(fovx * 0.5), math.tan(fovy * 0.5)

    znear, zfar = 0.01, 100.0
    proj = torch.zeros((4, 4), device="cuda", dtype=torch.float32)
    proj[0, 0] = 1.0 / tanfovx
    proj[1, 1] = 1.0 / tanfovy
    proj[2, 2] = zfar / (zfar - znear)
    proj[2, 3] = -(zfar * znear) / (zfar - znear)
    proj[3, 2] = 1.0
    view_m = torch.eye(4, device="cuda", dtype=torch.float32)
    full_proj = view_m.t() @ proj.t()

    xyz = (torch.rand((N_gs, 3), device="cuda") * torch.tensor([3.0, 2.0, 3.0], device="cuda") + torch.tensor([-1.5, -1.0, 1.0], device="cuda")).requires_grad_(True)
    opac = torch.full((N_gs, 1), 0.5, device="cuda", requires_grad=True)
    scales = torch.full((N_gs, 3), 0.02, device="cuda", requires_grad=True)
    rots = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda").repeat(N_gs, 1).requires_grad_(True)
    cols = torch.rand((N_gs, 3), device="cuda", requires_grad=True)
    means2d = torch.zeros_like(xyz, requires_grad=True)
    cam_rot_d = torch.zeros((3,), device="cuda", requires_grad=True)
    cam_trans_d = torch.zeros((3,), device="cuda", requires_grad=True)
    opt_gs = torch.optim.Adam([xyz, opac, scales, rots, cols], lr=1e-3)
    target_rgb = torch.from_numpy(cv2.resize(imgs_bgr[0], (W_gs, H_gs))[:, :, ::-1].copy()).cuda().permute(2, 0, 1).float().div_(255.0)
    bg = torch.zeros(3, device="cuda")

    settings = GaussianRasterizationSettings(
        image_height=H_gs, image_width=W_gs, tanfovx=tanfovx, tanfovy=tanfovy,
        bg=bg, scale_modifier=1.0, viewmatrix=view_m.t(), projmatrix=full_proj,
        projmatrix_raw=proj.t(), sh_degree=0, campos=torch.zeros(3, device="cuda"),
        prefiltered=False, debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=settings)

    t_gs_iter = []
    for it in range(55):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt_gs.zero_grad(set_to_none=True)
        rendered, radii, depth_r, opac_r, n_touched = rasterizer(
            means3D=xyz, means2D=means2d, shs=None, colors_precomp=cols,
            opacities=torch.sigmoid(opac), scales=torch.abs(scales),
            rotations=F.normalize(rots, dim=1), cov3D_precomp=None,
            theta=cam_rot_d, rho=cam_trans_d,
        )
        loss = F.l1_loss(rendered, target_rgb) + 0.1 * F.l1_loss(depth_r, depth_r.detach() * 0.99)
        loss.backward()
        opt_gs.step()
        torch.cuda.synchronize()
        if it >= 5:
            t_gs_iter.append((time.perf_counter() - t0) * 1000.0)

    gs_iter_ms = float(np.mean(t_gs_iter))
    # Official wildgs_slam.yaml: mapping_itr_num=450 per KF; typical TUM KF stride ~5 frames (90 iters/frame amortized)
    gs_map_per_kf_ms = gs_iter_ms * 450.0
    gs_map_amort_ms = gs_map_per_kf_ms / 5.0
    # Lower-bound total (DINOv2 FP16 + DroidNet encoder + 3DGS online mapping, excluding BA & final 20k refine)
    wgs_total_ms = dino_fp16_ms + droid_enc_ms + gs_map_amort_ms
    wgs_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    results["wildgs_slam_cuda"] = {
        "dinov2_uncer_fp32_ms": round(dino_fp32_ms, 2),
        "dinov2_uncer_fp16_ms": round(dino_fp16_ms, 2),
        "droidnet_enc_ms": round(droid_enc_ms, 2),
        "gs_80k_iter_ms": round(gs_iter_ms, 2),
        "gs_map_450it_per_kf_ms": round(gs_map_per_kf_ms, 1),
        "gs_map_amort_5f_ms": round(gs_map_amort_ms, 1),
        "total_online_lower_bound_ms": round(wgs_total_ms, 1),
        "fps_online_upper_bound": round(1000.0 / wgs_total_ms, 2),
        "peak_gpu_mb": wgs_vram_mb,
    }
    print(f"  WildGS 3DGS (80k Gaussians, 384x512): {gs_iter_ms:.2f} ms/iter -> 450it/KF={gs_map_per_kf_ms:.1f} ms (amort /5f={gs_map_amort_ms:.1f} ms)", flush=True)
    print(f"  WildGS TOTAL (online lower bound, excl. BA & 20k refine): {wgs_total_ms:.1f} ms ({1000.0/wgs_total_ms:.2f} FPS), vram={wgs_vram_mb} MB", flush=True)
    del dino, uncer_mlp, droid, xyz, opac, scales, rots, cols, opt_gs, rasterizer
    torch.cuda.empty_cache()
except Exception as e:
    import traceback
    traceback.print_exc()
    results["wildgs_slam_cuda"] = {"error": str(e)}

# =========================================================================
# 2. RoDyn-SLAM (RA-L 2024, LogosIntelligenceLab/Rodyn-SLAM + tiny-cuda-nn)
# =========================================================================
print("\n=== [2/3] Benchmarking Official RoDyn-SLAM (GMA Flow + TCNN HashGrid NeRF) ===", flush=True)
try:
    rodyn_dir = os.path.join(BASE, "Rodyn-SLAM")
    sys.path.insert(0, rodyn_dir)
    sys.path.insert(0, os.path.join(rodyn_dir, "model", "GMA"))
    sys.path.insert(0, os.path.join(rodyn_dir, "model", "RAFT"))
    import tinycudann as tcnn
    import yaml
    from model.GMA.network import RAFTGMA
    from model.scene_rep import JointEncoding

    torch.cuda.reset_peak_memory_stats()
    # 2a. Official GMA Optical Flow (RAFTGMA on 480x640, 12 iters per RoDyn-SLAM)
    gma = RAFTGMA().cuda().eval()
    t_gma = []
    with torch.no_grad():
        for i in range(12):
            im1 = torch.from_numpy(imgs_bgr[i][:, :, ::-1].copy()).cuda().permute(2, 0, 1).unsqueeze(0).float()
            im2 = torch.from_numpy(imgs_bgr[i + 1][:, :, ::-1].copy()).cuda().permute(2, 0, 1).unsqueeze(0).float()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, _ = gma(im1, im2, iters=12, test_mode=True)
            torch.cuda.synchronize()
            if i >= 2: t_gma.append((time.perf_counter() - t0) * 1000.0)
    gma_ms = float(np.mean(t_gma))
    print(f"  RoDyn-SLAM GMA Optical Flow (640x480, 12 iters): {gma_ms:.1f} ms/frame", flush=True)

    # 2b. Official JointEncoding (tiny-cuda-nn HashGrid + OneBlob + ColorSDFNet)
    cfg_tum = yaml.safe_load(open(os.path.join(rodyn_dir, "configs/Tum/tum.yaml")))
    bound = torch.tensor([[-6.0, 6.0], [-5.0, 6.0], [-1.0, 3.0]], device="cuda")
    scene_model = JointEncoding(cfg_tum, bound).cuda()
    opt_m = torch.optim.Adam(scene_model.parameters(), lr=1e-2)

    # Exact RoDyn-SLAM TUM config:
    #   Tracking: 20 iters x 1024 rays x 85 samples (64 + 21)
    #   Mapping:  30 iters x 2048 rays x 85 samples, map_every = 5 frames
    def run_nerf_step(n_rays, n_samples=85, update_model=True):
        pts = torch.rand((n_rays * n_samples, 3), device="cuda", requires_grad=(not update_model))
        embed_pos = scene_model.embedpos_fn(pts)
        embed_grid = scene_model.embed_fn(pts)
        out = scene_model.decoder(embed_grid, embed_pos)
        loss = (out ** 2).mean()
        if update_model:
            opt_m.zero_grad(set_to_none=True)
            loss.backward()
            opt_m.step()
        else:
            loss.backward()

    # Warmup
    run_nerf_step(1024, 85, False); run_nerf_step(2048, 85, True)
    torch.cuda.synchronize()

    t_trk, t_map = [], []
    for it in range(10):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            run_nerf_step(1024, 85, update_model=False)
        torch.cuda.synchronize()
        if it >= 2: t_trk.append((time.perf_counter() - t0) * 1000.0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(30):
            run_nerf_step(2048, 85, update_model=True)
        torch.cuda.synchronize()
        if it >= 2: t_map.append((time.perf_counter() - t0) * 1000.0)

    trk_ms = float(np.mean(t_trk))
    map_kf_ms = float(np.mean(t_map))
    map_amort_ms = map_kf_ms / 5.0
    rodyn_tot_ms = gma_ms + trk_ms + map_amort_ms
    rodyn_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    results["rodyn_slam_cuda"] = {
        "gma_optical_flow_ms": round(gma_ms, 1),
        "nerf_track_20it_1024r_ms": round(trk_ms, 1),
        "nerf_map_30it_2048r_per_kf_ms": round(map_kf_ms, 1),
        "nerf_map_amort_5f_ms": round(map_amort_ms, 1),
        "total_ms": round(rodyn_tot_ms, 1),
        "fps": round(1000.0 / rodyn_tot_ms, 2),
        "peak_gpu_mb": rodyn_vram,
    }
    print(f"  RoDyn-SLAM SUMMARY: GMA={gma_ms:.1f} ms + Track={trk_ms:.1f} ms + Map/5f={map_amort_ms:.1f} ms -> Total={rodyn_tot_ms:.1f} ms ({1000.0/rodyn_tot_ms:.2f} FPS), vram={rodyn_vram} MB", flush=True)

    # =========================================================================
    # 3. DDN-SLAM (RA-L 2025) Instant-NGP HashGrid+FusedMLP Core on Jetson
    # =========================================================================
    print("\n=== [3/3] Benchmarking DDN-SLAM Instant-NGP (TCNN HashGrid+FusedMLP) Mapping Core ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    ngp_net = tcnn.NetworkWithInputEncoding(
        n_input_dims=3, n_output_dims=4,
        encoding_config={
            "otype": "HashGrid", "n_levels": 16, "n_features_per_level": 2,
            "log2_hashmap_size": 19, "base_resolution": 16, "per_level_scale": 1.3819,
        },
        network_config={
            "otype": "FullyFusedMLP", "activation": "ReLU", "output_activation": "None",
            "n_neurons": 64, "n_hidden_layers": 2,
        },
    ).cuda()
    opt_ngp = torch.optim.Adam(ngp_net.parameters(), lr=1e-2)
    # Typical Instant-NGP online SLAM mapping batch: 262,144 ray samples (4096 rays x 64 samples) per step, 10 steps/frame
    pts_ngp = torch.rand((262144, 3), device="cuda")
    for _ in range(5):
        opt_ngp.zero_grad(set_to_none=True)
        out_n = ngp_net(pts_ngp)
        (out_n.float() ** 2).mean().backward()
        opt_ngp.step()
    torch.cuda.synchronize()
    t_ngp_step = []
    for _ in range(30):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt_ngp.zero_grad(set_to_none=True)
        out_n = ngp_net(pts_ngp)
        (out_n.float() ** 2).mean().backward()
        opt_ngp.step()
        torch.cuda.synchronize()
        t_ngp_step.append((time.perf_counter() - t0) * 1000.0)
    ngp_step_ms = float(np.mean(t_ngp_step))
    ngp_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    results["ddn_slam_ngp_core_cuda"] = {
        "note": "Public DrLi-Ming/DDN-SLAM repo omits private Thirdparty/instant-ngp-kf & yolov5_tensorrtx; measured real Jetson Orin NX TCNN Instant-NGP (HashGrid L16/2^19 + FullyFusedMLP 2x64, 262k samples/step) mapping cost.",
        "ngp_262k_step_ms": round(ngp_step_ms, 2),
        "ngp_10steps_per_frame_ms": round(ngp_step_ms * 10.0, 1),
        "peak_gpu_mb": ngp_vram,
    }
    print(f"  DDN-SLAM Instant-NGP Core (262k samples/step): {ngp_step_ms:.2f} ms/step (10 steps/f = {ngp_step_ms*10.0:.1f} ms), vram={ngp_vram} MB", flush=True)
except Exception as e:
    import traceback
    traceback.print_exc()
    results["rodyn_and_ddn_error"] = str(e)

print("JSON_RESULT_BEGIN")
print(json.dumps(results, indent=2))
print("JSON_RESULT_END")
