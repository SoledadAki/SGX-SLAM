"""Dynamic-Probability-Weighted Sparse Voxel-Block Dense TSDF Volumetric Mapper for SGX-SLAM.

Maintains a hashed grid of 8x8x8 voxel blocks storing (tsdf, weight, r, g, b):
  - Integrates RGB-D keyframes weighted by continuous static confidence W_stat(u,v) = (1 - p_dyn(u,v))^2
    multiplied by quadratic RGB-D depth reliability 1 / (1 + 0.06 z^2).
  - Performs free-space carving on previously occupied voxels whenever a static observation
    sees cleanly beyond them, removing transient ghosting from moving objects.
  - Extracts watertight colored 3D meshes via Marching Cubes (skimage.measure.marching_cubes)
    and renders shaded 3D visualizations with vectorized depth-buffered Phong lighting.
"""
import math
from typing import Dict, Tuple

import cv2
import numpy as np


class DynamicTSDFVolume:
    """Sparse 8x8x8 voxel-block TSDF integrator with dynamic probability weighting & free-space carving."""

    def __init__(
        self,
        voxel_size: float = 0.03,
        trunc_factor: float = 4.0,
        block_dim: int = 8,
        z_min: float = 0.30,
        z_max: float = 4.20,
        max_weight: float = 64.0,
    ):
        self.v = float(voxel_size)
        self.trunc = float(voxel_size * trunc_factor)
        self.B = int(block_dim)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.max_weight = float(max_weight)
        # Dict[(bx, by, bz)] -> [tsdf(B^3,), weight(B^3,), rgb(B^3, 3)]
        self.blocks: Dict[Tuple[int, int, int], list] = {}
        # Precompute local voxel center offsets inside an 8x8x8 block
        g = np.arange(self.B, dtype=np.float32) + 0.5
        gx, gy, gz = np.meshgrid(g, g, g, indexing="ij")
        self._local_ijk = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (512, 3)
        self._block_span = self.B * self.v
        self.n_integrated = 0

    def _alloc_block(self, key):
        n = self.B ** 3
        blk = [
            np.ones(n, dtype=np.float32),           # tsdf initialized to +1.0 (free)
            np.zeros(n, dtype=np.float32),          # weight
            np.zeros((n, 3), dtype=np.float32),     # RGB in [0, 255]
        ]
        self.blocks[key] = blk
        return blk

    def integrate(
        self,
        rgb_bgr: np.ndarray,
        depth_m: np.ndarray,
        K: np.ndarray,
        T_wc: np.ndarray,
        p_dyn_map: np.ndarray = None,
        stride: int = 2,
        carve: bool = True,
    ):
        """Integrate one RGB-D keyframe into the sparse TSDF volume."""
        h, w = depth_m.shape
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        R_wc = T_wc[:3, :3].astype(np.float32)
        t_wc = T_wc[:3, 3].astype(np.float32)
        T_cw = np.linalg.inv(T_wc)
        R_cw = T_cw[:3, :3].astype(np.float32)
        t_cw = T_cw[:3, 3].astype(np.float32)

        # Static confidence map W_stat = (1 - p_dyn)^2
        if p_dyn_map is not None:
            w_stat_full = np.square(1.0 - np.clip(p_dyn_map.astype(np.float32), 0.0, 1.0))
        else:
            w_stat_full = np.ones((h, w), dtype=np.float32)

        # 1. Discover surface blocks to allocate from strided valid static pixels
        ds_d = depth_m[::stride, ::stride]
        ds_w = w_stat_full[::stride, ::stride]
        valid = (ds_d >= self.z_min) & (ds_d <= self.z_max) & (ds_w > 0.20)
        vy, vx = np.nonzero(valid)
        if len(vx) == 0:
            return

        u_s = (vx * stride).astype(np.float32)
        v_s = (vy * stride).astype(np.float32)
        z_s = ds_d[vy, vx].astype(np.float32)
        # Allocate surface band [-0.6*trunc, 0, +0.6*trunc] along rays
        active_keys = set()
        ray_x = (u_s - cx) / fx
        ray_y = (v_s - cy) / fy
        inv_bs = 1.0 / self._block_span
        for dz in (-0.5 * self.trunc, 0.0, 0.5 * self.trunc):
            zz = z_s + dz
            pc = np.stack([ray_x * zz, ray_y * zz, zz], axis=1)
            pw = pc @ R_wc.T + t_wc
            bijk = np.floor(pw * inv_bs).astype(np.int32)
            uniq = np.unique(bijk, axis=0)
            for row in uniq:
                k = (int(row[0]), int(row[1]), int(row[2]))
                active_keys.add(k)
                if k not in self.blocks:
                    self._alloc_block(k)

        # Also check already-allocated blocks inside camera frustum for free-space carving
        if carve and len(self.blocks) > len(active_keys):
            existing_keys = list(self.blocks.keys())
            centers = (np.array(existing_keys, dtype=np.float32) + 0.5) * self._block_span
            cc = centers @ R_cw.T + t_cw
            in_z = (cc[:, 2] > self.z_min - self._block_span) & (cc[:, 2] < self.z_max + self._block_span)
            if np.any(in_z):
                idx_z = np.nonzero(in_z)[0]
                cz = np.maximum(cc[idx_z, 2], 0.1)
                cu = fx * cc[idx_z, 0] / cz + cx
                cv = fy * cc[idx_z, 1] / cz + cy
                pad_px = fx * self._block_span / cz + 16.0
                in_frustum = (cu >= -pad_px) & (cu < w + pad_px) & (cv >= -pad_px) & (cv < h + pad_px)
                for ii in idx_z[in_frustum]:
                    active_keys.add(existing_keys[ii])

        if not active_keys:
            return

        # 2. Vectorized TSDF update over all voxels in active_keys
        keys_list = list(active_keys)
        n_blk = len(keys_list)
        b_arr = np.array(keys_list, dtype=np.float32)  # (M, 3)
        # World coordinates of every voxel: (M, 512, 3) -> (M*512, 3)
        origins = b_arr[:, None, :] * self._block_span
        pts_w = (origins + self._local_ijk[None, :, :] * self.v).reshape(-1, 3)
        pts_c = pts_w @ R_cw.T + t_cw
        vz = pts_c[:, 2]
        in_z = (vz >= self.z_min * 0.8) & (vz <= self.z_max + self.trunc)
        if not np.any(in_z):
            return

        idx_valid_z = np.nonzero(in_z)[0]
        vz_v = vz[idx_valid_z]
        vu = np.rint(fx * pts_c[idx_valid_z, 0] / vz_v + cx).astype(np.int32)
        vv = np.rint(fy * pts_c[idx_valid_z, 1] / vz_v + cy).astype(np.int32)
        in_img = (vu >= 0) & (vu < w) & (vv >= 0) & (vv < h)
        if not np.any(in_img):
            return

        sel = idx_valid_z[in_img]
        vu = vu[in_img]
        vv = vv[in_img]
        vz_v = vz_v[in_img]

        d_obs = depth_m[vv, vu]
        w_stat = w_stat_full[vv, vu]
        good_d = (d_obs >= self.z_min) & (d_obs <= self.z_max) & (w_stat > 0.15)
        if not np.any(good_d):
            return

        sel = sel[good_d]
        vu = vu[good_d]
        vv = vv[good_d]
        vz_v = vz_v[good_d]
        d_obs = d_obs[good_d]
        w_stat = w_stat[good_d]

        sdf = d_obs - vz_v
        # Surface band update (|sdf| <= trunc) + free-space carving (sdf > trunc & strong static confidence)
        in_band = (sdf >= -self.trunc) & (sdf <= self.trunc)
        in_carve = (sdf > self.trunc) & (w_stat > 0.55) if carve else np.zeros_like(in_band)
        upd = in_band | in_carve
        if not np.any(upd):
            return

        sel = sel[upd]
        vu = vu[upd]
        vv = vv[upd]
        d_obs = d_obs[upd]
        w_stat = w_stat[upd]
        sdf = sdf[upd]
        is_band = in_band[upd]

        tsdf_obs = np.clip(sdf / self.trunc, -1.0, 1.0).astype(np.float32)
        depth_rel = 1.0 / (1.0 + 0.06 * d_obs * d_obs)
        w_obs = (w_stat * depth_rel * np.where(is_band, 1.0, 0.35)).astype(np.float32)
        rgb_obs = rgb_bgr[vv, vu, ::-1].astype(np.float32)  # BGR -> RGB

        # Scatter updates back into per-block arrays
        B3 = self.B ** 3
        blk_ids = sel // B3
        loc_ids = sel % B3

        # Sort by block id so each block slice is contiguous
        order = np.argsort(blk_ids)
        blk_ids = blk_ids[order]
        loc_ids = loc_ids[order]
        tsdf_obs = tsdf_obs[order]
        w_obs = w_obs[order]
        rgb_obs = rgb_obs[order]
        is_band = is_band[order]

        splits = np.flatnonzero(np.diff(blk_ids)) + 1
        starts = np.concatenate([[0], splits])
        ends = np.concatenate([splits, [len(blk_ids)]])

        for s0, s1 in zip(starts, ends):
            bi = int(blk_ids[s0])
            blk = self.blocks[keys_list[bi]]
            loc = loc_ids[s0:s1]
            wo = w_obs[s0:s1]
            to = tsdf_obs[s0:s1]
            ro = rgb_obs[s0:s1]
            ib = is_band[s0:s1]

            w_old = blk[1][loc]
            # For carving voxels that were never occupied (w_old == 0), skip to avoid useless weight inflation
            keep_mask = ib | (w_old > 0.0)
            if not np.any(keep_mask):
                continue
            loc = loc[keep_mask]
            wo = wo[keep_mask]
            to = to[keep_mask]
            ro = ro[keep_mask]
            ib = ib[keep_mask]
            w_old = w_old[keep_mask]

            w_new = np.minimum(w_old + wo, self.max_weight)
            inv_wn = 1.0 / np.maximum(w_new, 1e-6)
            blk[0][loc] = (blk[0][loc] * w_old + to * wo) * inv_wn
            # Update color only inside surface band so carving doesn't overwrite wall colors
            if np.any(ib):
                loc_b = loc[ib]
                wo_b = wo[ib][:, None]
                w_old_b = w_old[ib][:, None]
                w_new_b = np.maximum(w_old_b + wo_b, 1e-6)
                blk[2][loc_b] = (blk[2][loc_b] * w_old_b + ro[ib] * wo_b) / w_new_b
            blk[1][loc] = w_new

        self.n_integrated += 1

    def extract_mesh(self, min_weight: float = 1.2):
        """Extract colored triangle mesh (verts, faces, normals, colors_rgb_u8) via Marching Cubes."""
        if not self.blocks:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

        # Keep only blocks containing at least one voxel with weight >= min_weight
        valid_keys = [k for k, blk in self.blocks.items() if float(blk[1].max()) >= min_weight]
        if not valid_keys:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

        k_arr = np.array(valid_keys, dtype=np.int32)
        bmin = k_arr.min(axis=0)
        bmax = k_arr.max(axis=0)
        dims = (bmax - bmin + 1) * self.B
        # Guard against huge sparse outlier blocks
        if int(dims[0]) * int(dims[1]) * int(dims[2]) > 90_000_000:
            # Crop to 98% core bounding box of occupied blocks
            lo = np.floor(np.percentile(k_arr, 1, axis=0)).astype(np.int32)
            hi = np.ceil(np.percentile(k_arr, 99, axis=0)).astype(np.int32)
            bmin, bmax = lo, hi
            dims = (bmax - bmin + 1) * self.B
            valid_keys = [k for k in valid_keys if all(bmin[d] <= k[d] <= bmax[d] for d in range(3))]

        tsdf_grid = np.ones(dims, dtype=np.float32)
        w_grid = np.zeros(dims, dtype=np.float32)
        rgb_grid = np.zeros((*dims, 3), dtype=np.float32)

        B = self.B
        for k in valid_keys:
            blk = self.blocks[k]
            ox, oy, oz = (k[0] - bmin[0]) * B, (k[1] - bmin[1]) * B, (k[2] - bmin[2]) * B
            tsdf_grid[ox : ox + B, oy : oy + B, oz : oz + B] = blk[0].reshape(B, B, B)
            w_grid[ox : ox + B, oy : oy + B, oz : oz + B] = blk[1].reshape(B, B, B)
            rgb_grid[ox : ox + B, oy : oy + B, oz : oz + B] = blk[2].reshape(B, B, B, 3)

        # Mask out low-weight/unobserved boundary transitions to avoid fake back-wall sheets
        mask_obs = w_grid >= min_weight
        try:
            from skimage.measure import marching_cubes
            verts_ijk, faces, normals, _ = marching_cubes(
                tsdf_grid, level=0.0, spacing=(1.0, 1.0, 1.0), mask=mask_obs
            )
        except Exception:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)

        # Sample vertex RGB colors from nearest valid voxel
        vi = np.clip(np.rint(verts_ijk[:, 0]).astype(np.int32), 0, dims[0] - 1)
        vj = np.clip(np.rint(verts_ijk[:, 1]).astype(np.int32), 0, dims[1] - 1)
        vk = np.clip(np.rint(verts_ijk[:, 2]).astype(np.int32), 0, dims[2] - 1)
        # Filter out vertices sitting on unobserved zero-weight faces
        vw = w_grid[vi, vj, vk]
        colors = np.clip(rgb_grid[vi, vj, vk], 0, 255).astype(np.uint8)

        origin_w = bmin.astype(np.float32) * self._block_span
        verts_w = origin_w[None, :] + (verts_ijk + 0.5) * self.v

        # Keep faces where all 3 vertices have observed support
        good_f = (vw[faces[:, 0]] >= min_weight * 0.5) & (vw[faces[:, 1]] >= min_weight * 0.5) & (vw[faces[:, 2]] >= min_weight * 0.5)
        faces = faces[good_f]
        return verts_w, faces, normals, colors

    def save_ply(self, path: str, min_weight: float = 1.2):
        verts, faces, normals, colors = self.extract_mesh(min_weight=min_weight)
        with open(path, "w", encoding="utf-8") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(verts)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property float nx\nproperty float ny\nproperty float nz\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\nend_header\n")
            for v, n, c in zip(verts, normals, colors):
                f.write(f"{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {n[0]:.3f} {n[1]:.3f} {n[2]:.3f} {c[0]} {c[1]} {c[2]}\n")
            for fa in faces:
                f.write(f"3 {fa[0]} {fa[1]} {fa[2]}\n")
        return len(verts), len(faces)


def render_mesh_view(
    verts: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    T_wc_cam: np.ndarray,
    K: np.ndarray,
    img_hw: tuple = (480, 640),
    bg_rgb=(248, 250, 252),
    splat_radius: int = 2,
) -> np.ndarray:
    """Fast, crisp, headless Z-buffered shaded 3D mesh/surface renderer (zero OpenGL dependency).

    Projects face centroids + vertices with two-sided Phong shading and multi-pass Z-buffer splatting
    for sharp, hole-free publication visualizations of dense 3D reconstructions.
    """
    h, w = img_hw
    if len(verts) == 0 or len(faces) == 0:
        return np.full((h, w, 3), bg_rgb, dtype=np.uint8)

    # Combine vertices + face centroids for dense gap-free rasterization
    fc = verts[faces].mean(axis=1)
    fn = normals[faces].mean(axis=1)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-6)
    fcol = colors[faces].astype(np.float32).mean(axis=1)

    pts = np.concatenate([verts, fc], axis=0)
    nrms = np.concatenate([normals, fn], axis=0)
    cols = np.concatenate([colors.astype(np.float32), fcol], axis=0)

    T_cw = np.linalg.inv(T_wc_cam)
    R_cw = T_cw[:3, :3].astype(np.float32)
    t_cw = T_cw[:3, 3].astype(np.float32)
    pc = pts @ R_cw.T + t_cw
    nc = nrms @ R_cw.T
    z = pc[:, 2]
    ok = z > 0.25
    pc, nc, cols, z = pc[ok], nc[ok], cols[ok], z[ok]
    if len(pc) == 0:
        return np.full((h, w, 3), bg_rgb, dtype=np.uint8)

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u = np.rint(fx * pc[:, 0] / z + cx).astype(np.int32)
    v = np.rint(fy * pc[:, 1] / z + cy).astype(np.int32)
    in_img = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, nc, cols = u[in_img], v[in_img], z[in_img], nc[in_img], cols[in_img]
    if len(u) == 0:
        return np.full((h, w, 3), bg_rgb, dtype=np.uint8)

    # Soft directional headlight + overhead fill Phong shading (preserves true RGB albedo + 3D relief)
    l1 = np.array([0.2, -0.35, -0.91], dtype=np.float32)
    l2 = np.array([-0.4, -0.6, -0.69], dtype=np.float32)
    nd1 = np.abs((nc * l1).sum(axis=1))
    nd2 = np.abs((nc * l2).sum(axis=1))
    shade = np.clip(0.58 + 0.30 * nd1 + 0.14 * nd2, 0.45, 1.08)[:, None]
    shaded = np.clip(cols * shade, 0, 255).astype(np.uint8)

    # Painter's algorithm (far-to-near sort) with small splat kernel -> clean Z-buffered render
    order = np.argsort(-z)
    u, v, shaded = u[order], v[order], shaded[order]
    canvas = np.full((h, w, 3), bg_rgb, dtype=np.uint8)
    if splat_radius <= 1:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if abs(dx) + abs(dy) > 1:
                    continue
                yy = np.clip(v + dy, 0, h - 1)
                xx = np.clip(u + dx, 0, w - 1)
                canvas[yy, xx] = shaded
    else:
        for dy in range(-splat_radius, splat_radius + 1):
            for dx in range(-splat_radius, splat_radius + 1):
                if dx * dx + dy * dy > splat_radius * splat_radius + 1:
                    continue
                yy = np.clip(v + dy, 0, h - 1)
                xx = np.clip(u + dx, 0, w - 1)
                canvas[yy, xx] = shaded
    return canvas
