"""Native CUDA + TensorRT 8.5 Accelerated SGX-SLAM Backend (Jetson Orin NX / NVIDIA GPU).

Combines:
  1. TensorRT FP16 inference engines for YOLOv8n (640x640) and XFeat (320x224) using
     PyTorch CUDA zero-copy device pointers (zero pycuda dependency, zero redundant host copies).
  2. Native CUDA C++ operator shared library (libsgx_cuda.so compiled from sgx_cuda_kernels.cu):
     - GPU letterbox + BGR->RGB + NCHW preprocess for YOLOv8n
     - GPU bilinear grayscale + norm + space_to_depth8 for XFeat
     - GPU depth-stratified foreground Sigmoid semantic prior p_sem(u,v) + INTER_AREA downsample
     - GPU XFeat softmax heatmap + L2 feats + 5x5 NMS + 6x8 R-AGS + 1D parabolic subpixel +
       4x4 Catmull-Rom bicubic 64-D descriptors + 3x3 median depth backprojection
     - GPU cuBLAS / tiled 64-D L2 cross-check brute-force descriptor matcher
     - GPU parallel 300-hypothesis 3-point Kabsch RANSAC with 2D reprojection consensus
     - GPU coupled 3D-2D geometric dynamic field + 8-NN bilateral graph diffusion + Noisy-OR
     - GPU mixed-precision (FP32 reduction + FP64 6x6 solve) analytic SE(3) Levenberg-Marquardt Huber-IRLS pose optimizer
     - GPU cluster-support dense bilateral splatting + resident GPU sparse 8x8x8 voxel-block TSDF
       volumetric integration & free-space carving.
"""
import ctypes
import math
import pathlib
import time
from typing import List, Optional

import cv2
import numpy as np
import torch

try:
    import tensorrt as trt
except ImportError:
    trt = None

from sgx_slam.sgx_tracker import (
    Keyframe,
    SGXConfig,
    optimize_pose_graph_se3,
    se3_exp,
    se3_log,
)
from sgx_slam.xfeat_engine import compute_global_descriptor


class TRTModule:
    """Zero-copy TensorRT 8.5 execution wrapper backed by PyTorch CUDA tensors."""

    def __init__(self, engine_path: str):
        assert trt is not None, "tensorrt Python package is required"
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        assert self.engine is not None, f"Failed to deserialize TRT engine: {engine_path}"
        self.context = self.engine.create_execution_context()
        self.bindings = [0] * self.engine.num_bindings
        self.tensors = {}
        self.input_names = []
        self.output_names = []
        for idx in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(idx)
            shape = tuple(self.engine.get_binding_shape(idx))
            dtype_trt = self.engine.get_binding_dtype(idx)
            dtype_t = torch.float16 if dtype_trt == trt.DataType.HALF else torch.float32
            buf = torch.empty(shape, dtype=dtype_t, device="cuda")
            self.tensors[name] = buf
            self.bindings[idx] = int(buf.data_ptr())
            if self.engine.binding_is_input(idx):
                self.input_names.append(name)
            else:
                self.output_names.append(name)

    def execute(self, stream_ptr: int = 0):
        ok = self.context.execute_async_v2(self.bindings, stream_ptr)
        assert ok, "TensorRT execute_async_v2 failed"
        return self.tensors


class SGXCudaLib:
    """Typed ctypes bindings for libsgx_cuda.so."""

    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(str(so_path))
        L = self.lib

        L.sgx_ctx_create.argtypes = []
        L.sgx_ctx_create.restype = ctypes.c_void_p
        L.sgx_ctx_destroy.argtypes = [ctypes.c_void_p]

        L.sgx_cuda_yolo_preprocess.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
        ]
        L.sgx_cuda_xfeat_preprocess.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        L.sgx_cuda_semantic_prior.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        L.sgx_cuda_xfeat_extract_backproj.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.sgx_cuda_xfeat_extract_backproj.restype = ctypes.c_int

        L.sgx_cuda_bf_crosscheck.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.sgx_cuda_bf_crosscheck.restype = ctypes.c_int

        L.sgx_cuda_ransac_se3.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_float, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.sgx_cuda_ransac_se3.restype = ctypes.c_int

        L.sgx_cuda_geo_dynamic_8nn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        L.sgx_cuda_huber_irls_se3.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]

        L.sgx_tsdf_create.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float]
        L.sgx_tsdf_create.restype = ctypes.c_void_p
        L.sgx_tsdf_destroy.argtypes = [ctypes.c_void_p]
        L.sgx_tsdf_integrate_gpu.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        L.sgx_tsdf_integrate_gpu.restype = ctypes.c_int
        L.sgx_tsdf_num_blocks.argtypes = [ctypes.c_void_p]
        L.sgx_tsdf_num_blocks.restype = ctypes.c_int
        L.sgx_tsdf_download.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]


def decode_yolov8_person_boxes(out_gpu: torch.Tensor, H0: int, W0: int, S: int = 640, conf_thr: float = 0.35, iou_thr: float = 0.45):
    """Fast GPU pre-filter + NMS decode of YOLOv8n (1, 84, 8400) person class (cls 0)."""
    # out_gpu shape: (1, 84, 8400) -> row 4 is person class score!
    scores = out_gpu[0, 4, :]
    keep = scores >= conf_thr
    if not bool(keep.any()):
        return []
    sub = out_gpu[0, :5, keep].float().cpu().numpy()  # (5, M), tiny transfer (<1 KB)!
    cx, cy, bw, bh, sc = sub[0], sub[1], sub[2], sub[3], sub[4]
    r = min(float(S) / H0, float(S) / W0)
    nw, nh = int(round(W0 * r)), int(round(H0 * r))
    dw, dh = (S - nw) // 2, (S - nh) // 2
    x1 = np.clip((cx - 0.5 * bw - dw) / r, 0, W0)
    y1 = np.clip((cy - 0.5 * bh - dh) / r, 0, H0)
    x2 = np.clip((cx + 0.5 * bw - dw) / r, 0, W0)
    y2 = np.clip((cy + 0.5 * bh - dh) / r, 0, H0)
    xywh = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in zip(x1, y1, x2, y2)]
    idx = cv2.dnn.NMSBoxes(xywh, sc.tolist(), conf_thr, iou_thr)
    if len(idx) == 0:
        return []
    idx = np.array(idx).reshape(-1)
    return [[float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(sc[i])] for i in idx]


class SGXSLAMCuda:
    """Full End-to-End CUDA + TensorRT SGX-SLAM Pipeline on Jetson Orin NX / NVIDIA GPU."""

    def __init__(
        self,
        K: np.ndarray,
        so_path: str,
        xfeat_engine_path: str,
        yolo_engine_path: Optional[str],
        cfg: SGXConfig,
        img_hw=(480, 640),
        use_cuda_ransac: bool = True,
    ):
        self.K = K.astype(np.float64)
        self.fx, self.fy, self.cx, self.cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        self.cfg = cfg
        self.H0, self.W0 = int(img_hw[0]), int(img_hw[1])
        self.Hn, self.Wn = 224, 320
        self.use_cuda_ransac = bool(use_cuda_ransac)

        self.cuda = SGXCudaLib(so_path)
        self.ctx = self.cuda.lib.sgx_ctx_create()
        self.xfeat_trt = TRTModule(xfeat_engine_path)
        self.yolo_trt = TRTModule(yolo_engine_path) if yolo_engine_path else None

        # Pre-allocated persistent GPU frame & work buffers (zero per-frame cudaMalloc!)
        self.d_bgr = torch.empty((self.H0, self.W0, 3), dtype=torch.uint8, device="cuda")
        self.d_depth = torch.empty((self.H0, self.W0), dtype=torch.float32, device="cuda")
        self.d_p_sem = torch.empty((self.H0, self.W0), dtype=torch.float32, device="cuda")
        self.d_w_stat_full = torch.empty((self.H0, self.W0), dtype=torch.float32, device="cuda")
        self.d_w_stat_tsdf = torch.empty((self.H0, self.W0), dtype=torch.float32, device="cuda")
        self.d_w_net = torch.empty((self.Hn, self.Wn), dtype=torch.float32, device="cuda")
        self.d_kh = torch.empty((self.Hn, self.Wn), dtype=torch.float32, device="cuda")
        self.d_pts2d = torch.empty((cfg.top_k, 2), dtype=torch.float32, device="cuda")
        self.d_desc = torch.empty((cfg.top_k, 64), dtype=torch.float32, device="cuda")
        self.d_pts3d = torch.empty((cfg.top_k, 3), dtype=torch.float64, device="cuda")
        self.d_valid = torch.empty((cfg.top_k,), dtype=torch.uint8, device="cuda")
        self.d_map_desc = torch.empty((3072, 64), dtype=torch.float32, device="cuda")

        # Reusable host scratch buffers
        self.h_rel = np.empty(cfg.top_k, dtype=np.float32)
        self.h_wsem = np.empty(cfg.top_k, dtype=np.float32)
        self.h_qi = np.empty(1024, dtype=np.int32)
        self.h_ti = np.empty(1024, dtype=np.int32)
        self.h_mdist = np.empty(1024, dtype=np.float32)

        self.tsdf_ptr = (
            self.cuda.lib.sgx_tsdf_create(cfg.tsdf_voxel_size, 4.0, 0.30, 4.20, 64.0)
            if cfg.use_dense_mapping
            else None
        )

        self.match_dist_thr = 0.80
        self.loop_match_thr = 0.72
        self.loop_sim_thr = 0.85
        self._rng_step = 0
        self._rng = np.random.default_rng(int(cfg.seed))

        self.kfs: List[Keyframe] = []
        self.pgo_edges = []
        self.poses_wc: List[np.ndarray] = []
        self.poses_online_wc: List[np.ndarray] = []
        self.stamps: List[float] = []
        self.frame_kf_ref = []
        self.last_T_wc = np.eye(4, dtype=np.float64)
        self.last_vel = np.eye(4, dtype=np.float64)
        self._lost_streak = 0

        self.stats = {
            "frames": 0,
            "tracked_frames": 0,
            "kfs": 0,
            "loops": 0,
            "tsdf_blocks": 0,
            "t_upload_ms": [],
            "t_yolo_ms": [],
            "t_xfeat_ms": [],
            "t_post_sem_ms": [],
            "t_dyn_match_ms": [],
            "t_track_ms": [],
            "t_map_ms": [],
            "t_loop_pgo_ms": [],
            "inliers": [],
        }

    def close(self):
        if self.tsdf_ptr:
            self.cuda.lib.sgx_tsdf_destroy(self.tsdf_ptr)
            self.tsdf_ptr = None
        if self.ctx:
            self.cuda.lib.sgx_ctx_destroy(self.ctx)
            self.ctx = None

    def _cuda_bf_match(self, d_q: torch.Tensor, d_m: torch.Tensor, max_dist: float):
        """Exact L2 cross-check matching via cuBLAS SGEMM (||q-m||^2 = 2 - 2 q.m for unit vectors)."""
        nq, nm = int(d_q.shape[0]), int(d_m.shape[0])
        if nq < 6 or nm < 6:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        sim = torch.mm(d_q, d_m.t())
        best_val, best_m = sim.max(dim=1)
        best_q = sim.argmax(dim=0)
        q_idx = torch.arange(nq, device="cuda")
        min_cos = 1.0 - 0.5 * (max_dist * max_dist)
        ok = (best_q[best_m] == q_idx) & (best_val >= min_cos)
        if not bool(ok.any()):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        pairs = torch.stack([q_idx[ok], best_m[ok]], dim=0).cpu().numpy()
        return pairs[0].astype(np.int32), pairs[1].astype(np.int32)

    def _cuda_irls(self, P_map, uv, z_obs, weights, T_init, max_iters=12):
        n = len(P_map)
        P_c = np.ascontiguousarray(P_map, dtype=np.float64)
        uv_c = np.ascontiguousarray(uv, dtype=np.float32)
        z_c = np.ascontiguousarray(z_obs, dtype=np.float64)
        w_c = np.ascontiguousarray(weights, dtype=np.float64)
        T_c = np.ascontiguousarray(T_init, dtype=np.float64)
        T_out = np.empty((4, 4), dtype=np.float64)
        inl = np.empty(n, dtype=np.uint8)
        self.cuda.lib.sgx_cuda_huber_irls_se3(
            self.ctx, P_c.ctypes.data, uv_c.ctypes.data, z_c.ctypes.data, w_c.ctypes.data, n,
            self.fx, self.fy, self.cx, self.cy, T_c.ctypes.data,
            1 if self.cfg.use_depth_term else 0, 0.45, 2.5, 2.5, int(max_iters),
            T_out.ctypes.data, inl.ctypes.data,
        )
        return T_out, inl.astype(bool)

    def _coarse_ransac(self, P_map, P_cur, uv, weights, T_guess_cw):
        n = len(P_map)
        if n < 6:
            return T_guess_cw, np.zeros(n, dtype=bool)
        self._rng_step += 1
        if self.use_cuda_ransac:
            P_m = np.ascontiguousarray(P_map, dtype=np.float64)
            P_c = np.ascontiguousarray(P_cur, dtype=np.float64)
            uv_c = np.ascontiguousarray(uv, dtype=np.float32)
            w_c = np.ascontiguousarray(weights, dtype=np.float32) if weights is not None else None
            T_out = np.empty((4, 4), dtype=np.float64)
            mask = np.empty(n, dtype=np.uint8)
            seed_u32 = (int(self.cfg.seed) * 100003 + self._rng_step * 7919 + 1) & 0xFFFFFFFF
            inl = self.cuda.lib.sgx_cuda_ransac_se3(
                self.ctx, P_m.ctypes.data, P_c.ctypes.data, uv_c.ctypes.data,
                (w_c.ctypes.data if w_c is not None else 0), n,
                self.fx, self.fy, self.cx, self.cy, 4.0, seed_u32,
                T_out.ctypes.data, mask.ctypes.data,
            )
            if inl < 6:
                return T_guess_cw, np.zeros(n, dtype=bool)
            return T_out, mask.astype(bool)
        else:
            sel = np.nonzero(weights > 0.5)[0] if (weights is not None and (weights > 0.5).sum() >= 15) else np.arange(n)
            cv2.setRNGSeed(int(self.cfg.seed) * 100003 + self._rng_step)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                P_map[sel].astype(np.float64), uv[sel].astype(np.float64), self.K, None,
                iterationsCount=300, reprojectionError=4.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inl is None or len(inl) < 6:
                return T_guess_cw, np.zeros(n, dtype=bool)
            R, _ = cv2.Rodrigues(rvec)
            T_cw = np.eye(4, dtype=np.float64)
            T_cw[:3, :3], T_cw[:3, 3] = R, tvec.ravel()
            mask = np.zeros(n, dtype=bool)
            mask[sel[inl.ravel()]] = True
            return T_cw, mask

    def _build_local_map(self, cur_g_np):
        chosen = list(range(max(0, len(self.kfs) - 4), len(self.kfs)))
        chosen_set = set(chosen)
        if len(self.kfs) > 4:
            cur_pos = self.last_T_wc[:3, 3]
            cur_z = self.last_T_wc[:3, 2]
            cur_g = cur_g_np
            scored = []
            reloc_mode = self._lost_streak >= 3
            for idx, kf in enumerate(self.kfs[:-4]):
                dist = float(np.linalg.norm(cur_pos - kf.T_wc[:3, 3]))
                view_cos = float(np.dot(cur_z, kf.T_wc[:3, 2]))
                sim = float(np.dot(cur_g, kf.global_desc)) if cur_g is not None else 0.5
                if reloc_mode:
                    scored.append((sim, idx))
                elif dist < 2.2 and view_cos > 0.35:
                    scored.append((sim + 0.5 * view_cos - 0.25 * dist, idx))
            scored.sort(reverse=True)
            for _, idx in scored[: self.cfg.local_kfs]:
                if idx not in chosen_set:
                    chosen.append(idx)
                    chosen_set.add(idx)
        active = [self.kfs[i] for i in chosen]
        pts_w = np.concatenate([kf.pts_w for kf in active], axis=0)
        rel = np.concatenate([kf.rel for kf in active], axis=0)
        desc_gpu = torch.cat([kf.gray for kf in active], dim=0)
        if len(pts_w) > 3000:
            idx = np.linspace(0, len(pts_w) - 1, 3000, dtype=np.int64)
            pts_w, rel = pts_w[idx], rel[idx]
            desc_gpu = desc_gpu[torch.from_numpy(idx).to("cuda")].contiguous()
        return pts_w, rel, desc_gpu

    def _verify_kf_edge(self, cand: Keyframe, kf: Keyframe, max_d_err: float = 0.28, min_inl: int = 34):
        qi, ti = self._cuda_bf_match(kf.gray, cand.gray, self.loop_match_thr)
        if len(qi) < min_inl:
            return None
        T_cc, mask = self._coarse_ransac(cand.pts_c[ti], kf.pts_c[qi], kf.uv[qi], None, np.eye(4))
        if mask.sum() < 20:
            return None
        T_cc, inl = self._cuda_irls(
            cand.pts_c[ti[mask]], kf.uv[qi[mask]], kf.pts_c[qi[mask], 2], kf.rel[qi[mask]], T_cc, max_iters=8,
        )
        if inl.sum() < min_inl:
            return None
        T_ij = np.linalg.inv(T_cc)
        T_odom_ij = np.linalg.inv(cand.T_wc) @ kf.T_wc
        d_err = float(np.linalg.norm(T_ij[:3, 3] - T_odom_ij[:3, 3]))
        R_diff = T_ij[:3, :3].T @ T_odom_ij[:3, :3]
        rot_err = math.degrees(math.acos(np.clip((np.trace(R_diff) - 1.0) / 2.0, -1.0, 1.0)))
        if d_err >= max_d_err or rot_err >= 15.0:
            return None
        return T_ij

    def _add_keyframe(self, frame_idx, stamp, T_wc, pts_c, uv, rel, desc_gpu, p_dyn, p_geo_all):
        t_m0 = time.perf_counter()
        stat = p_dyn < 0.30
        if stat.sum() < 15:
            stat = np.argsort(p_dyn)[: min(40, len(p_dyn))]
        pc = pts_c[stat]
        pw = pc @ T_wc[:3, :3].T + T_wc[:3, 3]
        sel_idx = np.nonzero(stat)[0] if stat.dtype == bool else stat
        dc_gpu = desc_gpu[torch.from_numpy(sel_idx).to("cuda")].contiguous()
        g_vec = dc_gpu.mean(dim=0)
        gdesc = (g_vec / torch.clamp(torch.norm(g_vec), min=1e-8)).cpu().numpy().astype(np.float32)
        kf = Keyframe(
            kf_id=len(self.kfs), frame_idx=frame_idx, stamp=stamp, T_wc=T_wc.copy(),
            pts_w=pw, pts_c=pc, uv=uv[stat], rel=rel[stat], desc=None, global_desc=gdesc,
            gray=dc_gpu,  # keep GPU descriptor tensor resident for zero-copy GPU matching!
        )
        if self.kfs:
            prev = self.kfs[-1]
            self.pgo_edges.append((prev.kf_id, kf.kf_id, np.linalg.inv(prev.T_wc) @ kf.T_wc, 10.0))
        self.kfs.append(kf)
        self.stats["kfs"] = len(self.kfs)

        # Resident GPU Dynamic-Weighted Sparse Voxel-Block TSDF Fusion + Carving
        if self.tsdf_ptr is not None:
            # Cluster-support filter over sparse p_geo >= 0.45
            dyn_uvzp = np.zeros((0, 4), dtype=np.float32)
            if p_geo_all is not None and len(uv) > 0:
                d_idx = np.nonzero(p_geo_all >= 0.45)[0]
                if len(d_idx) >= 2:
                    pd = uv[d_idx]
                    zd = pts_c[d_idx, 2]
                    d2 = ((pd[:, None, :] - pd[None, :, :]) ** 2).sum(2)
                    dz = np.abs(zd[:, None] - zd[None, :])
                    np.fill_diagonal(d2, np.inf)
                    sup = ((d2 < 65.0 ** 2) & (dz < 0.25)).any(axis=1)
                    d_idx = d_idx[sup | (p_geo_all[d_idx] >= 0.88)]
                elif len(d_idx) == 1:
                    d_idx = d_idx[p_geo_all[d_idx] >= 0.88]
                if len(d_idx) > 0:
                    dyn_uvzp = np.ascontiguousarray(
                        np.column_stack([uv[d_idx, 0], uv[d_idx, 1], pts_c[d_idx, 2], p_geo_all[d_idx]]),
                        dtype=np.float32,
                    )
            T_wc_f = np.ascontiguousarray(T_wc, dtype=np.float32)
            T_cw_f = np.ascontiguousarray(np.linalg.inv(T_wc), dtype=np.float32)
            nb = self.cuda.lib.sgx_tsdf_integrate_gpu(
                self.ctx, self.tsdf_ptr,
                self.d_bgr.data_ptr(), self.d_depth.data_ptr(), self.d_p_sem.data_ptr(),
                self.d_w_stat_tsdf.data_ptr(),
                (dyn_uvzp.ctypes.data if len(dyn_uvzp) > 0 else 0), len(dyn_uvzp),
                self.H0, self.W0, self.fx, self.fy, self.cx, self.cy,
                T_wc_f.ctypes.data, T_cw_f.ctypes.data, 2, 1,
            )
            self.stats["tsdf_blocks"] = int(nb)

        t_m1 = time.perf_counter()
        self.stats["t_map_ms"].append((t_m1 - t_m0) * 1000.0)

        # Loop Closure + Online PGO
        t_l0 = time.perf_counter()
        if self.cfg.use_loop_closure and len(self.kfs) > 18:
            cands = self.kfs[:-15]
            sims = np.array([float(np.dot(kf.global_desc, c.global_desc)) for c in cands])
            best_i = int(np.argmax(sims))
            if sims[best_i] > self.loop_sim_thr:
                T_ij = self._verify_kf_edge(cands[best_i], kf)
                if T_ij is not None:
                    self.pgo_edges.append((cands[best_i].kf_id, kf.kf_id, T_ij, 10.0))
                    self.stats["loops"] += 1
                    if self.stats["loops"] % 15 == 0:
                        kf_poses = [k.T_wc for k in self.kfs]
                        opt_kfs = optimize_pose_graph_se3(kf_poses, self.pgo_edges, iters=6)
                        for k, T_opt in zip(self.kfs, opt_kfs):
                            k.T_wc = T_opt
                            k.pts_w = k.pts_c @ T_opt[:3, :3].T + T_opt[:3, 3]
                        self.last_T_wc = self.kfs[-1].T_wc.copy()
        self.stats["t_loop_pgo_ms"].append((time.perf_counter() - t_l0) * 1000.0)

    def process_frame(self, frame_idx: int, stamp: float, rgb_bgr: np.ndarray, depth_m: np.ndarray, precomputed_boxes=None):
        # 0. Upload BGR + Depth once to GPU (zero redundant uploads for YOLO, XFeat, Semantic, Backproj, TSDF!)
        t0 = time.perf_counter()
        self.d_bgr.copy_(torch.from_numpy(rgb_bgr), non_blocking=False)
        self.d_depth.copy_(torch.from_numpy(depth_m), non_blocking=False)
        torch.cuda.synchronize()
        t_up = time.perf_counter()
        self.stats["t_upload_ms"].append((t_up - t0) * 1000.0)

        # 1. YOLOv8n TensorRT FP16 (with GPU letterbox preprocess!)
        t_y0 = time.perf_counter()
        if precomputed_boxes is not None:
            boxes = precomputed_boxes
        elif self.yolo_trt is not None:
            in_name = self.yolo_trt.input_names[0]
            out_name = self.yolo_trt.output_names[0]
            self.cuda.lib.sgx_cuda_yolo_preprocess(
                self.d_bgr.data_ptr(), self.H0, self.W0,
                self.yolo_trt.tensors[in_name].data_ptr(), 640,
            )
            self.yolo_trt.execute(0)
            torch.cuda.synchronize()
            boxes = decode_yolov8_person_boxes(self.yolo_trt.tensors[out_name], self.H0, self.W0)
        else:
            boxes = []
        t_y1 = time.perf_counter()
        self.stats["t_yolo_ms"].append((t_y1 - t_y0) * 1000.0)

        # 2. XFeat TensorRT FP16 (with GPU grayscale norm + space_to_depth8 preprocess!)
        t_x0 = time.perf_counter()
        self.cuda.lib.sgx_cuda_xfeat_preprocess(
            self.ctx, self.d_bgr.data_ptr(), self.H0, self.W0,
            self.xfeat_trt.tensors["x"].data_ptr(),
            self.xfeat_trt.tensors["u"].data_ptr(),
            self.Hn, self.Wn,
        )
        self.xfeat_trt.execute(0)
        torch.cuda.synchronize()
        t_x1 = time.perf_counter()
        self.stats["t_xfeat_ms"].append((t_x1 - t_x0) * 1000.0)

        # 3. GPU Semantic Depth-Stratified Sigmoid + XFeat Decode + 5x5 NMS + R-AGS + 1D Subpix + Bicubic + 3x3 Backproj
        t_p0 = time.perf_counter()
        h_boxes = np.ascontiguousarray(boxes, dtype=np.float32) if boxes else np.zeros((0, 5), dtype=np.float32)
        self.cuda.lib.sgx_cuda_semantic_prior(
            self.ctx, self.d_depth.data_ptr(), self.H0, self.W0,
            (h_boxes.ctypes.data if len(h_boxes) > 0 else 0), len(h_boxes),
            0.45, 0.08, 30,
            self.d_p_sem.data_ptr(), self.d_w_stat_full.data_ptr(),
            self.d_w_net.data_ptr(), self.Hn, self.Wn,
        )
        k_sel = self.cuda.lib.sgx_cuda_xfeat_extract_backproj(
            self.ctx,
            self.xfeat_trt.tensors["feats"].data_ptr(),
            self.xfeat_trt.tensors["kpts"].data_ptr(),
            self.xfeat_trt.tensors["heat"].data_ptr(),
            self.d_w_net.data_ptr(), self.d_depth.data_ptr(), self.d_kh.data_ptr(),
            self.Hn, self.Wn, self.H0, self.W0,
            self.fx, self.fy, self.cx, self.cy,
            self.cfg.top_k, 1 if self.cfg.use_rags else 0, 1 if self.cfg.use_subpix else 0, 0.65,
            self.d_pts2d.data_ptr(), self.d_desc.data_ptr(), self.d_pts3d.data_ptr(), self.d_valid.data_ptr(),
            self.h_rel.ctypes.data, self.h_wsem.ctypes.data,
        )
        valid_t = self.d_valid[:k_sel].bool()
        pts_2d = self.d_pts2d[:k_sel][valid_t].cpu().numpy()
        pts_3d = self.d_pts3d[:k_sel][valid_t].cpu().numpy()
        desc_gpu = self.d_desc[:k_sel][valid_t].contiguous()
        valid_np = valid_t.cpu().numpy()
        rel = self.h_rel[:k_sel][valid_np].copy()
        p_sem_kp = (1.0 - self.h_wsem[:k_sel][valid_np]).astype(np.float32)
        if len(desc_gpu) > 5:
            gv = desc_gpu.mean(dim=0)
            cur_g_np = (gv / torch.clamp(torch.norm(gv), min=1e-8)).cpu().numpy().astype(np.float32)
        else:
            cur_g_np = None
        t_p1 = time.perf_counter()
        self.stats["t_post_sem_ms"].append((t_p1 - t_p0) * 1000.0)

        # First frame
        if not self.kfs:
            T_wc = np.eye(4, dtype=np.float64)
            self.stats["t_dyn_match_ms"].append(0.0)
            self.stats["t_track_ms"].append(0.0)
            self._add_keyframe(frame_idx, stamp, T_wc, pts_3d, pts_2d, rel, desc_gpu, p_sem_kp, None)
            self.poses_wc.append(T_wc.copy())
            self.poses_online_wc.append(T_wc.copy())
            self.stamps.append(stamp)
            self.frame_kf_ref.append((0, np.eye(4, dtype=np.float64)))
            self.stats["frames"] += 1
            self.stats["tracked_frames"] += 1
            return T_wc

        # 4. GPU BF Cross-Check Matching + Parallel RANSAC + Coarse IRLS + Coupled Geo 8-NN Dynamic Field
        t_d0 = time.perf_counter()
        map_w, map_rel, map_desc_gpu = self._build_local_map(cur_g_np)
        qi, ti = self._cuda_bf_match(desc_gpu, map_desc_gpu, self.match_dist_thr)
        T_pred_wc = self.last_T_wc @ self.last_vel
        T_pred_cw = np.linalg.inv(T_pred_wc)

        if len(qi) < 8:
            self.stats["t_dyn_match_ms"].append((time.perf_counter() - t_d0) * 1000.0)
            self.stats["t_track_ms"].append(0.0)
            self.stats["t_map_ms"].append(0.0)
            self.stats["t_loop_pgo_ms"].append(0.0)
            self._lost_streak += 1
            self.last_vel = np.eye(4, dtype=np.float64)
            T_wc = self.last_T_wc.copy()
            self.poses_wc.append(T_wc.copy())
            self.poses_online_wc.append(T_wc.copy())
            self.stamps.append(stamp)
            self.frame_kf_ref.append((len(self.kfs) - 1, np.linalg.inv(self.kfs[-1].T_wc) @ T_wc))
            self.stats["frames"] += 1
            self.stats["inliers"].append(0)
            return T_wc

        P_map_m = map_w[ti]
        uv_m = pts_2d[qi]
        P_cur_m = pts_3d[qi]
        rel_m = np.sqrt(rel[qi] * map_rel[ti])
        p_sem_m = p_sem_kp[qi]

        T_coarse_cw, mask_ransac = self._coarse_ransac(P_map_m, P_cur_m, uv_m, (1.0 - p_sem_m), T_pred_cw)
        T_coarse_wc = np.linalg.inv(T_coarse_cw)
        d_coarse = float(np.linalg.norm(T_coarse_wc[:3, 3] - self.last_T_wc[:3, 3]))
        R_dc = T_coarse_wc[:3, :3].T @ self.last_T_wc[:3, :3]
        ang_coarse = math.degrees(math.acos(np.clip((np.trace(R_dc) - 1.0) / 2.0, -1.0, 1.0)))

        Pc_pr = P_map_m @ T_pred_cw[:3, :3].T + T_pred_cw[:3, 3]
        Zp = np.maximum(Pc_pr[:, 2], 0.15)
        ep_pr = np.hypot(self.fx * Pc_pr[:, 0] / Zp + self.cx - uv_m[:, 0],
                         self.fy * Pc_pr[:, 1] / Zp + self.cy - uv_m[:, 1])
        mask_pr = (Pc_pr[:, 2] > 0.15) & (ep_pr < 8.0)

        w_stat_m = np.square(1.0 - p_sem_m)
        if self._lost_streak == 0 and (
            d_coarse > 0.25 or ang_coarse > 20.0 or mask_ransac.sum() < 12 or
            (float(w_stat_m[mask_pr].sum()) > 1.05 * float(w_stat_m[mask_ransac].sum()) and mask_pr.sum() >= 15)
        ):
            if mask_pr.sum() >= 10:
                T_coarse_cw = T_pred_cw.copy()
                mask_ransac = mask_pr

        T_geo_cw = T_coarse_cw
        if self.cfg.use_geo_field and mask_ransac.sum() >= 10:
            w_pre = (1.0 - p_sem_m[mask_ransac]) * rel_m[mask_ransac]
            T_geo_cw, _ = self._cuda_irls(
                P_map_m[mask_ransac], uv_m[mask_ransac], P_cur_m[mask_ransac, 2], w_pre, T_coarse_cw, max_iters=4,
            )

        if self.cfg.use_geo_field:
            p_geo_m = np.empty(len(P_map_m), dtype=np.float32)
            p_dyn_m = np.empty(len(P_map_m), dtype=np.float32)
            P_ref_c = np.ascontiguousarray(P_map_m, dtype=np.float64)
            P_cur_c = np.ascontiguousarray(P_cur_m, dtype=np.float64)
            uv_c = np.ascontiguousarray(uv_m, dtype=np.float32)
            ps_c = np.ascontiguousarray(p_sem_m, dtype=np.float32)
            Tg_c = np.ascontiguousarray(T_geo_cw, dtype=np.float64)
            self.cuda.lib.sgx_cuda_geo_dynamic_8nn(
                self.ctx, P_ref_c.ctypes.data, P_cur_c.ctypes.data, uv_c.ctypes.data, ps_c.ctypes.data,
                len(P_map_m), Tg_c.ctypes.data, self.fx, self.fy, self.cx, self.cy,
                p_geo_m.ctypes.data, p_dyn_m.ctypes.data,
            )
        else:
            p_geo_m = np.zeros(len(P_map_m), dtype=np.float32)
            p_dyn_m = p_sem_m.copy()
        self.stats["t_dyn_match_ms"].append((time.perf_counter() - t_d0) * 1000.0)

        keep = mask_ransac & (p_dyn_m < 0.90)
        if keep.sum() < 18:
            keep = mask_ransac

        # 5. GPU Double-Precision Analytic SE(3) Huber-IRLS Tracking
        t_tr0 = time.perf_counter()
        if keep.sum() >= 6:
            z_m = P_cur_m[keep, 2]
            if self.cfg.use_info_weights:
                info_w = (rel_m[keep] * ((1.0 - p_dyn_m[keep]) ** 2)) / (1.0 + 0.06 * z_m * z_m)
            else:
                info_w = np.ones(int(keep.sum()), dtype=np.float64)
            T_cw, inl = self._cuda_irls(P_map_m[keep], uv_m[keep], z_m, info_w, T_coarse_cw, max_iters=12)
            n_inl = int(inl.sum())
        else:
            T_cw, n_inl = T_coarse_cw, int(mask_ransac.sum())

        T_wc = np.linalg.inv(T_cw)
        step_d = float(np.linalg.norm(T_wc[:3, 3] - self.last_T_wc[:3, 3]))
        R_st = T_wc[:3, :3].T @ self.last_T_wc[:3, :3]
        step_ang = math.degrees(math.acos(np.clip((np.trace(R_st) - 1.0) / 2.0, -1.0, 1.0)))
        reloc_ok = (self._lost_streak >= 1) and (n_inl >= 20)
        tracking_ok = reloc_ok or ((step_d <= 0.25 + 0.18 * self._lost_streak) and (step_ang <= 22.0 + 12.0 * self._lost_streak) and (n_inl >= 8))
        if not tracking_ok:
            self._lost_streak += 1
            T_wc = T_pred_wc
            self.last_vel = se3_exp(se3_log(self.last_vel) * 0.35)
        else:
            if self._lost_streak > 0:
                self.last_vel = np.eye(4, dtype=np.float64)
            else:
                self.last_vel = np.linalg.inv(self.last_T_wc) @ T_wc
                self.last_vel[:3, 3] *= 0.5
            self._lost_streak = 0
            self.stats["tracked_frames"] += 1
        self.last_T_wc = T_wc
        self.stats["t_track_ms"].append((time.perf_counter() - t_tr0) * 1000.0)
        self.stats["inliers"].append(n_inl)

        # Propagate dynamic probability to unmatched keypoints
        p_geo_all = np.zeros(len(pts_2d), dtype=np.float32)
        p_geo_all[qi] = np.maximum(p_geo_all[qi], p_geo_m)
        p_dyn_all = p_sem_kp.copy()
        p_dyn_all[qi] = np.maximum(p_dyn_all[qi], p_dyn_m)
        if self.cfg.use_geo_field and len(qi) > 0:
            dyn_sel = qi[p_geo_m > 0.60]
            if len(dyn_sel) > 0:
                d2 = ((pts_2d[:, None, :] - pts_2d[dyn_sel][None, :, :]) ** 2).sum(2)
                dz = np.abs(pts_3d[:, 2:3] - pts_3d[dyn_sel, 2][None, :])
                near_dyn = ((d2 < 32.0 ** 2) & (dz < 0.12)).any(axis=1)
                p_dyn_all[near_dyn] = np.maximum(p_dyn_all[near_dyn], 0.72)
                p_geo_all[near_dyn] = np.maximum(p_geo_all[near_dyn], 0.72)

        # Keyframe insertion + GPU Dense TSDF + Loop Closure
        last_kf = self.kfs[-1]
        rel_kf = np.linalg.inv(last_kf.T_wc) @ T_wc
        trans_kf = float(np.linalg.norm(rel_kf[:3, 3]))
        rot_kf = math.degrees(math.acos(np.clip((np.trace(rel_kf[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
        static_frac = float((p_dyn_all < 0.45).mean()) if len(p_dyn_all) > 0 else 0.0
        dyn_gate_ok = (static_frac >= 0.35) or (trans_kf >= 0.14) or (rot_kf >= 12.0)

        if (
            tracking_ok and n_inl >= 18 and dyn_gate_ok and
            (trans_kf >= self.cfg.kf_trans_m or rot_kf >= self.cfg.kf_rot_deg or (frame_idx - last_kf.frame_idx) >= self.cfg.kf_max_gap)
        ):
            self._add_keyframe(frame_idx, stamp, T_wc, pts_3d, pts_2d, rel, desc_gpu, p_dyn_all, p_geo_all)
            self.frame_kf_ref.append((len(self.kfs) - 1, np.eye(4, dtype=np.float64)))
        else:
            self.stats["t_map_ms"].append(0.0)
            self.stats["t_loop_pgo_ms"].append(0.0)
            self.frame_kf_ref.append((last_kf.kf_id, rel_kf))

        self.poses_wc.append(T_wc.copy())
        self.poses_online_wc.append(T_wc.copy())
        self.stamps.append(stamp)
        self.stats["frames"] += 1
        return T_wc

    def finalize_pgo(self):
        t0 = time.perf_counter()
        if self.cfg.use_loop_closure and self.stats["loops"] > 0:
            orig_kfs = [kf.T_wc.copy() for kf in self.kfs]
            opt_kfs = optimize_pose_graph_se3(orig_kfs, self.pgo_edges, iters=10)
            for kf, T_opt in zip(self.kfs, opt_kfs):
                kf.T_wc = T_opt
            deltas = [opt @ np.linalg.inv(orig) for opt, orig in zip(opt_kfs, orig_kfs)]
            n_kf = len(self.kfs)
            for i, (kf_id, T_rel) in enumerate(self.frame_kf_ref):
                T_raw = orig_kfs[kf_id] @ T_rel
                if kf_id + 1 < n_kf:
                    f0, f1 = self.kfs[kf_id].frame_idx, self.kfs[kf_id + 1].frame_idx
                    alpha = np.clip((i - f0) / max(1, f1 - f0), 0.0, 1.0)
                    d01 = se3_log(deltas[kf_id + 1] @ np.linalg.inv(deltas[kf_id]))
                    self.poses_wc[i] = se3_exp(alpha * d01) @ deltas[kf_id] @ T_raw
                else:
                    self.poses_wc[i] = deltas[kf_id] @ T_raw
        self.stats["t_final_pgo_ms"] = (time.perf_counter() - t0) * 1000.0
        return self.stamps, self.poses_online_wc, self.poses_wc
