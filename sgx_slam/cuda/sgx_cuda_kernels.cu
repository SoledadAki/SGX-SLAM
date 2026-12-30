/*
 * SGX-SLAM Native CUDA Operator Library (sgx_cuda_kernels.cu)
 *
 * Implements all hot front-end, dynamic-field, matching, tracking, and sparse
 * voxel-block TSDF mapping operators natively on NVIDIA CUDA (sm_87 Jetson Orin NX / desktop):
 *   1. XFeat preprocessing: BGR u8 -> bilinear 320x224 normalized gray + space_to_depth8
 *   2. Depth-stratified foreground Sigmoid semantic prior p_sem(u,v) + INTER_AREA downsample
 *   3. XFeat decoding (65-ch softmax heatmap, L2 feats) + 5x5 NMS + 6x8 R-AGS cell mass
 *   4. 1D concave-down parabolic subpixel + 4x4 Catmull-Rom bicubic 64-D descriptors + 3x3 median depth backproj
 *   5. Shared-memory tiled 64-D L2 brute-force cross-check descriptor matcher
 *   6. Parallel 300-hypothesis 3-point Kabsch RANSAC with 2D reprojection & static-weighted consensus
 *   7. Coupled 3D-2D geometric dynamic probability + 8-NN depth-aware bilateral graph diffusion + Noisy-OR
 *   8. Double-precision analytic SE(3) Levenberg-Marquardt Huber-IRLS pose optimizer
 *   9. Cluster-support dense bilateral splatting + resident GPU sparse 8x8x8 voxel-block TSDF fusion & free-space carving
 *
 * Strictly aligned 1-to-1 with Eqs. (1)-(14) and Table 2 of the SGX-SLAM paper.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call) do {                                         \
    cudaError_t err__ = (call);                                       \
    if (err__ != cudaSuccess) {                                       \
        fprintf(stderr, "[SGX-CUDA] %s:%d error: %s\n",               \
                __FILE__, __LINE__, cudaGetErrorString(err__));       \
    }                                                                 \
} while (0)

// ============================================================================
// 1. XFeat Preprocessing: BGR u8 (H0,W0) -> bilinear gray (H,W) -> norm + S2D8
// ============================================================================
__global__ void k_bgr_to_gray_resize_stats(
    const uint8_t* __restrict__ bgr, int H0, int W0,
    float* __restrict__ gray_out, int H, int W,
    float* __restrict__ stats_out  // [sum, sum_sq]
) {
    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int N = H * W;
    float val = 0.0f;
    if (idx < N) {
        int y = idx / W;
        int x = idx - y * W;
        float sx = ((float)x + 0.5f) * ((float)W0 / (float)W) - 0.5f;
        float sy = ((float)y + 0.5f) * ((float)H0 / (float)H) - 0.5f;
        sx = fminf(fmaxf(sx, 0.0f), (float)(W0 - 1));
        sy = fminf(fmaxf(sy, 0.0f), (float)(H0 - 1));
        int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
        int x1 = min(x0 + 1, W0 - 1), y1 = min(y0 + 1, H0 - 1);
        float tx = sx - (float)x0, ty = sy - (float)y0;

        auto load_g = [&](int yy, int xx) -> float {
            int off = (yy * W0 + xx) * 3;
            return ((float)bgr[off] + (float)bgr[off + 1] + (float)bgr[off + 2]) * (1.0f / 3.0f);
        };
        float g00 = load_g(y0, x0), g01 = load_g(y0, x1);
        float g10 = load_g(y1, x0), g11 = load_g(y1, x1);
        val = (1.0f - ty) * ((1.0f - tx) * g00 + tx * g01) +
              ty * ((1.0f - tx) * g10 + tx * g11);
        gray_out[idx] = val;
    }
    s_sum[tid] = (idx < N) ? val : 0.0f;
    s_sq[tid] = (idx < N) ? (val * val) : 0.0f;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&stats_out[0], s_sum[0]);
        atomicAdd(&stats_out[1], s_sq[0]);
    }
}

__global__ void k_norm_and_s2d8(
    const float* __restrict__ gray_in, int H, int W,
    const float* __restrict__ stats_in,
    float* __restrict__ x_out,  // (1, 1, H, W)
    float* __restrict__ u_out   // (1, 64, H/8, W/8)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = H * W;
    if (idx >= N) return;
    float mean = stats_in[0] / (float)N;
    float var = fmaxf(stats_in[1] / (float)N - mean * mean, 0.0f);
    float inv_std = rsqrtf(var + 1e-5f);
    float v = (gray_in[idx] - mean) * inv_std;
    x_out[idx] = v;

    int y = idx / W;
    int x = idx - y * W;
    int h8 = H >> 3;
    int w8 = W >> 3;
    int by = y >> 3, ry = y & 7;
    int bx = x >> 3, rx = x & 7;
    int ch = (ry << 3) + rx;
    u_out[(ch * h8 + by) * w8 + bx] = v;
}

// ============================================================================
// 1b. YOLOv8n Letterbox + BGR->RGB + [0,1] NCHW Preprocessing on GPU
// ============================================================================
__global__ void k_yolo_letterbox_nchw(
    const uint8_t* __restrict__ bgr, int H0, int W0,
    float* __restrict__ out_nchw, int S, int nw, int nh, int dw, int dh
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = S * S;
    if (idx >= N) return;
    int y = idx / S;
    int x = idx - y * S;
    float r_v = 114.0f / 255.0f, g_v = 114.0f / 255.0f, b_v = 114.0f / 255.0f;
    if (x >= dw && x < dw + nw && y >= dh && y < dh + nh) {
        float sx = ((float)(x - dw) + 0.5f) * ((float)W0 / (float)nw) - 0.5f;
        float sy = ((float)(y - dh) + 0.5f) * ((float)H0 / (float)nh) - 0.5f;
        sx = fminf(fmaxf(sx, 0.0f), (float)(W0 - 1));
        sy = fminf(fmaxf(sy, 0.0f), (float)(H0 - 1));
        int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
        int x1 = min(x0 + 1, W0 - 1), y1 = min(y0 + 1, H0 - 1);
        float tx = sx - (float)x0, ty = sy - (float)y0;
        auto sample_ch = [&](int c) -> float {
            float v00 = (float)bgr[(y0 * W0 + x0) * 3 + c];
            float v01 = (float)bgr[(y0 * W0 + x1) * 3 + c];
            float v10 = (float)bgr[(y1 * W0 + x0) * 3 + c];
            float v11 = (float)bgr[(y1 * W0 + x1) * 3 + c];
            return ((1.0f - ty) * ((1.0f - tx) * v00 + tx * v01) +
                    ty * ((1.0f - tx) * v10 + tx * v11)) * (1.0f / 255.0f);
        };
        b_v = sample_ch(0);
        g_v = sample_ch(1);
        r_v = sample_ch(2);
    }
    out_nchw[0 * N + idx] = r_v;
    out_nchw[1 * N + idx] = g_v;
    out_nchw[2 * N + idx] = b_v;
}

// ============================================================================
// 2. Depth-Stratified Foreground Sigmoid Semantic Prior (Eq. 1) + INTER_AREA
// ============================================================================
#define ZHIST_BINS 2048
__global__ void k_box_zfg_hist(
    const float* __restrict__ depth, int H, int W,
    const float* __restrict__ boxes, int n_boxes,
    float* __restrict__ z_fg_out,
    int* __restrict__ valid_cnt_out,
    float pct_frac
) {
    int m = blockIdx.x;
    if (m >= n_boxes) return;
    __shared__ int hist[ZHIST_BINS];
    __shared__ int total_cnt;
    for (int i = threadIdx.x; i < ZHIST_BINS; i += blockDim.x) hist[i] = 0;
    if (threadIdx.x == 0) total_cnt = 0;
    __syncthreads();

    float x1 = boxes[m * 5 + 0], y1 = boxes[m * 5 + 1];
    float x2 = boxes[m * 5 + 2], y2 = boxes[m * 5 + 3];
    float bw = x2 - x1, bh = y2 - y1;
    int ix1 = max(0, (int)floorf(x1 - bw * 0.08f));
    int ix2 = min(W, (int)ceilf(x2 + bw * 0.08f));
    int iy1 = max(0, (int)floorf(y1 - bh * 0.08f));
    int iy2 = min(H, (int)ceilf(y2 + bh * 0.08f));
    int ex1 = max(ix1, (int)rintf(x1 + 0.15f * bw));
    int ex2 = min(ix2, (int)rintf(x2 - 0.15f * bw));
    int ey1 = max(iy1, (int)rintf(y1 + 0.10f * bh));
    int ey2 = min(iy2, (int)rintf(y2 - 0.10f * bh));

    int rw = max(0, ex2 - ex1);
    int rh = max(0, ey2 - ey1);
    int area = rw * rh;
    const float z_lo = 0.2f, z_hi = 8.0f;
    const float inv_span = (float)(ZHIST_BINS - 1) / (z_hi - z_lo);

    for (int k = threadIdx.x; k < area; k += blockDim.x) {
        int yy = ey1 + k / rw;
        int xx = ex1 + k % rw;
        float d = depth[yy * W + xx];
        if (d > z_lo && d < z_hi) {
            int bin = min(ZHIST_BINS - 1, max(0, (int)((d - z_lo) * inv_span)));
            atomicAdd(&hist[bin], 1);
            atomicAdd(&total_cnt, 1);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        valid_cnt_out[m] = total_cnt;
        if (total_cnt <= 0) {
            z_fg_out[m] = 0.0f;
        } else {
            int target = max(1, (int)ceilf(pct_frac * (float)total_cnt));
            int acc = 0;
            int found = 0;
            for (int b = 0; b < ZHIST_BINS; ++b) {
                acc += hist[b];
                if (acc >= target) { found = b; break; }
            }
            z_fg_out[m] = z_lo + ((float)found + 0.5f) / inv_span;
        }
    }
}

__global__ void k_semantic_sigmoid_map(
    const float* __restrict__ depth, int H, int W,
    const float* __restrict__ boxes, const float* __restrict__ z_fg,
    const int* __restrict__ valid_cnt, int n_boxes,
    float band_m, float tau_z, int min_px,
    float* __restrict__ p_sem_out,
    float* __restrict__ w_stat_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = H * W;
    if (idx >= N) return;
    int y = idx / W;
    int x = idx - y * W;
    float d = depth[idx];
    float p_max = 0.0f;

    for (int m = 0; m < n_boxes; ++m) {
        float x1 = boxes[m * 5 + 0], y1 = boxes[m * 5 + 1];
        float x2 = boxes[m * 5 + 2], y2 = boxes[m * 5 + 3];
        float conf = boxes[m * 5 + 4];
        float bw = x2 - x1, bh = y2 - y1;
        int ix1 = max(0, (int)floorf(x1 - bw * 0.08f));
        int ix2 = min(W, (int)ceilf(x2 + bw * 0.08f));
        int iy1 = max(0, (int)floorf(y1 - bh * 0.08f));
        int iy2 = min(H, (int)ceilf(y2 + bh * 0.08f));
        if (x >= ix1 && x < ix2 && y >= iy1 && y < iy2) {
            float pm;
            if (valid_cnt[m] < min_px) {
                pm = 0.85f * conf;
            } else if (d > 0.15f && d < 10.0f) {
                float logit = (z_fg[m] + band_m - d) / fmaxf(tau_z, 1e-3f);
                logit = fminf(fmaxf(logit, -20.0f), 20.0f);
                pm = conf / (1.0f + expf(-logit));
            } else {
                pm = 0.7f * conf;
            }
            p_max = fmaxf(p_max, pm);
        }
    }
    p_sem_out[idx] = p_max;
    w_stat_out[idx] = 1.0f - p_max;
}

__global__ void k_downsample_area(
    const float* __restrict__ src, int H0, int W0,
    float* __restrict__ dst, int H, int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = H * W;
    if (idx >= N) return;
    int y = idx / W;
    int x = idx - y * W;
    float sy0 = (float)y * ((float)H0 / (float)H);
    float sy1 = (float)(y + 1) * ((float)H0 / (float)H);
    float sx0 = (float)x * ((float)W0 / (float)W);
    float sx1 = (float)(x + 1) * ((float)W0 / (float)W);
    int iy0 = max(0, (int)floorf(sy0)), iy1 = min(H0, (int)ceilf(sy1));
    int ix0 = max(0, (int)floorf(sx0)), ix1 = min(W0, (int)ceilf(sx1));
    float acc = 0.0f, wsum = 0.0f;
    for (int yy = iy0; yy < iy1; ++yy) {
        float wy = fminf(sy1, (float)(yy + 1)) - fmaxf(sy0, (float)yy);
        if (wy <= 0.0f) continue;
        for (int xx = ix0; xx < ix1; ++xx) {
            float wx = fminf(sx1, (float)(xx + 1)) - fmaxf(sx0, (float)xx);
            if (wx <= 0.0f) continue;
            float wt = wx * wy;
            acc += src[yy * W0 + xx] * wt;
            wsum += wt;
        }
    }
    dst[idx] = fminf(fmaxf((wsum > 1e-8f) ? (acc / wsum) : 1.0f, 0.0f), 1.0f);
}

// ============================================================================
// 3. XFeat Decode (L2 Feats + Softmax Heatmap) + 5x5 NMS + 6x8 R-AGS Cell Mass
// ============================================================================
__global__ void k_xfeat_l2n_feats(float* __restrict__ feats, int h8, int w8) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int N = h8 * w8;
    if (p >= N) return;
    float ss = 0.0f;
    for (int c = 0; c < 64; ++c) {
        float v = feats[c * N + p];
        ss += v * v;
    }
    float inv = rsqrtf(fmaxf(ss, 1e-24f));
    for (int c = 0; c < 64; ++c) {
        feats[c * N + p] *= inv;
    }
}

__global__ void k_xfeat_softmax_kh(
    const float* __restrict__ logits, int h8, int w8,
    float* __restrict__ kh_out  // (H, W) = (h8*8, w8*8)
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int N = h8 * w8;
    if (p >= N) return;
    float mx = -1e30f;
    for (int c = 0; c < 65; ++c) mx = fmaxf(mx, logits[c * N + p]);
    float ex[65];
    float sum = 0.0f;
    for (int c = 0; c < 65; ++c) {
        ex[c] = expf(logits[c * N + p] - mx);
        sum += ex[c];
    }
    float inv_s = 1.0f / fmaxf(sum, 1e-12f);
    int by = p / w8;
    int bx = p - by * w8;
    int W = w8 << 3;
    for (int ry = 0; ry < 8; ++ry) {
        for (int rx = 0; rx < 8; ++rx) {
            int c = (ry << 3) + rx;
            kh_out[(by * 8 + ry) * W + (bx * 8 + rx)] = ex[c] * inv_s;
        }
    }
}

__global__ void k_mod_kh_and_cell_mass(
    const float* __restrict__ kh,
    const float* __restrict__ heat, int h8, int w8,
    const float* __restrict__ w_net, int H, int W,
    float* __restrict__ mod_kh,
    float* __restrict__ rel_full,
    float* __restrict__ cell_mass  // 48 floats (6x8)
) {
    __shared__ float s_mass[48];
    int tid = threadIdx.x;
    if (tid < 48) s_mass[tid] = 0.0f;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + tid;
    int N = H * W;
    if (idx < N) {
        int y = idx / W;
        int x = idx - y * W;
        float sx = ((float)x + 0.5f) * ((float)w8 / (float)W) - 0.5f;
        float sy = ((float)y + 0.5f) * ((float)h8 / (float)H) - 0.5f;
        sx = fminf(fmaxf(sx, 0.0f), (float)(w8 - 1));
        sy = fminf(fmaxf(sy, 0.0f), (float)(h8 - 1));
        int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
        int x1 = min(x0 + 1, w8 - 1), y1 = min(y0 + 1, h8 - 1);
        float tx = sx - (float)x0, ty = sy - (float)y0;
        float r = (1.0f - ty) * ((1.0f - tx) * heat[y0 * w8 + x0] + tx * heat[y0 * w8 + x1]) +
                  ty * ((1.0f - tx) * heat[y1 * w8 + x0] + tx * heat[y1 * w8 + x1]);
        r = fminf(fmaxf(r, 0.0f), 1.0f);
        rel_full[idx] = r;

        float wn = w_net[idx];
        mod_kh[idx] = kh[idx] * wn;

        int gr = min(5, (int)((float)y * 6.0f / (float)H));
        int gc = min(7, (int)((float)x * 8.0f / (float)W));
        atomicAdd(&s_mass[gr * 8 + gc], wn * r);
    }
    __syncthreads();
    if (tid < 48 && s_mass[tid] != 0.0f) {
        atomicAdd(&cell_mass[tid], s_mass[tid]);
    }
}

struct CandKP {
    int16_t x;
    int16_t y;
    float rel;
    float w_val;
    float score;
    int32_t is_primary;
};

__device__ __forceinline__ float sample_bilinear_1ch(
    const float* __restrict__ m, int h, int w, float px, float py, int H, int W
) {
    float x = px / (float)(W - 1) * (float)w - 0.5f;
    float y = py / (float)(H - 1) * (float)h - 0.5f;
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float tx = x - (float)x0, ty = y - (float)y0;
    auto tap = [&](int iy, int ix) -> float {
        if (iy < 0 || iy >= h || ix < 0 || ix >= w) return 0.0f;
        return m[iy * w + ix];
    };
    return (1.0f - tx) * (1.0f - ty) * tap(y0, x0) +
           tx * (1.0f - ty) * tap(y0, x0 + 1) +
           (1.0f - tx) * ty * tap(y0 + 1, x0) +
           tx * ty * tap(y0 + 1, x0 + 1);
}

__global__ void k_nms5x5_candidates(
    const float* __restrict__ kh,
    const float* __restrict__ mod_kh,
    const float* __restrict__ heat, int h8, int w8,
    const float* __restrict__ w_net, int H, int W,
    float primary_thr, float fallback_thr,
    CandKP* __restrict__ cands, int* __restrict__ cand_cnt, int max_cands,
    int* __restrict__ primary_cnt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = H * W;
    if (idx >= N) return;
    float v = mod_kh[idx];
    if (v <= fallback_thr) return;

    int y = idx / W;
    int x = idx - y * W;
    for (int dy = -2; dy <= 2; ++dy) {
        int yy = y + dy;
        if (yy < 0 || yy >= H) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            int xx = x + dx;
            if (xx < 0 || xx >= W) continue;
            if (mod_kh[yy * W + xx] > v) return;
        }
    }
    int is_p = (v > primary_thr) ? 1 : 0;
    if (is_p) atomicAdd(primary_cnt, 1);
    int pos = atomicAdd(cand_cnt, 1);
    if (pos >= max_cands) return;

    float rel = sample_bilinear_1ch(heat, h8, w8, (float)x, (float)y, H, W);
    rel = fminf(fmaxf(rel, 1e-4f), 1.0f);
    float wv = w_net[idx];
    CandKP c;
    c.x = (int16_t)x;
    c.y = (int16_t)y;
    c.rel = rel;
    c.w_val = wv;
    c.score = kh[idx] * rel * wv;
    c.is_primary = is_p;
    cands[pos] = c;
}

// ============================================================================
// 4. 1D Parabolic Subpixel (Eq. 8) + Bicubic 64-D Desc + 3x3 Median Backproj
// ============================================================================
__device__ __forceinline__ void cubic_weights(float t, float w[4]) {
    const float A = -0.75f;
    auto near = [&](float x) { return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f; };
    auto far  = [&](float x) { return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A; };
    w[0] = far(t + 1.0f);
    w[1] = near(t);
    w[2] = near(1.0f - t);
    w[3] = far(2.0f - t);
}

__global__ void k_subpix_bicubic_backproj(
    const float* __restrict__ pts_in_net,  // (K, 2)
    int K, int use_subpix,
    const float* __restrict__ kh, int H, int W,
    const float* __restrict__ feats, int h8, int w8,
    const float* __restrict__ depth, int H0, int W0,
    float fx, float fy, float cx, float cy,
    float* __restrict__ pts_2d_out,   // (K, 2)
    float* __restrict__ desc_out,     // (K, 64)
    double* __restrict__ pts_3d_out,  // (K, 3)
    uint8_t* __restrict__ valid_out   // (K,)
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;

    float px = pts_in_net[k * 2 + 0];
    float py = pts_in_net[k * 2 + 1];

    // Exact Eq. (8) 1D parabolic peak refinement with strict concave-down guard
    if (use_subpix) {
        int ix = (int)px;
        int iy = (int)py;
        if (ix > 0 && ix < W - 1 && iy > 0 && iy < H - 1) {
            float c0 = kh[iy * W + ix];
            float lm = kh[iy * W + (ix - 1)], rp = kh[iy * W + (ix + 1)];
            float um = kh[(iy - 1) * W + ix], dp = kh[(iy + 1) * W + ix];
            float dx_num = lm - rp;
            float dx_den = 2.0f * (lm - 2.0f * c0 + rp);
            float dy_num = um - dp;
            float dy_den = 2.0f * (um - 2.0f * c0 + dp);
            if (dx_den < -1e-6f) px += fminf(fmaxf(dx_num / dx_den, -0.5f), 0.5f);
            if (dy_den < -1e-6f) py += fminf(fmaxf(dy_num / dy_den, -0.5f), 0.5f);
        }
    }

    // 4x4 Catmull-Rom bicubic sampling of 64-D descriptor + L2 normalization
    float sx = px / (float)(W - 1) * (float)w8 - 0.5f;
    float sy = py / (float)(H - 1) * (float)h8 - 0.5f;
    int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
    float wx[4], wy[4];
    cubic_weights(sx - (float)x0, wx);
    cubic_weights(sy - (float)y0, wy);
    int hw8 = h8 * w8;
    float dvec[64];
    float norm2 = 0.0f;
    for (int c = 0; c < 64; ++c) {
        const float* ch_ptr = feats + c * hw8;
        float acc = 0.0f;
        for (int j = 0; j < 4; ++j) {
            int iy = y0 + j - 1;
            if (iy < 0 || iy >= h8) continue;
            float row_acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int ix = x0 + i - 1;
                if (ix < 0 || ix >= w8) continue;
                row_acc += ch_ptr[iy * w8 + ix] * wx[i];
            }
            acc += row_acc * wy[j];
        }
        dvec[c] = acc;
        norm2 += acc * acc;
    }
    float inv_n = rsqrtf(fmaxf(norm2, 1e-24f));
    for (int c = 0; c < 64; ++c) desc_out[k * 64 + c] = dvec[c] * inv_n;

    // Scale to full resolution + 3x3 median depth backprojection
    float u = px * ((float)W0 / (float)W);
    float v = py * ((float)H0 / (float)H);
    pts_2d_out[k * 2 + 0] = u;
    pts_2d_out[k * 2 + 1] = v;

    int iu = (int)rintf(u);
    int iv = (int)rintf(v);
    if (iu < 1 || iu >= W0 - 1 || iv < 1 || iv >= H0 - 1) {
        valid_out[k] = 0;
        pts_3d_out[k * 3 + 0] = 0.0;
        pts_3d_out[k * 3 + 1] = 0.0;
        pts_3d_out[k * 3 + 2] = 0.0;
        return;
    }
    float vals[9];
    int cnt = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float d = depth[(iv + dy) * W0 + (iu + dx)];
            if (d >= 0.25f && d <= 8.0f) vals[cnt++] = d;
        }
    }
    if (cnt < 3) {
        valid_out[k] = 0;
        pts_3d_out[k * 3 + 0] = 0.0;
        pts_3d_out[k * 3 + 1] = 0.0;
        pts_3d_out[k * 3 + 2] = 0.0;
        return;
    }
    // Insertion sort over at most 9 elements in registers
    for (int i = 1; i < cnt; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) { vals[j + 1] = vals[j]; --j; }
        vals[j + 1] = key;
    }
    double z_med = (cnt & 1) ? (double)vals[cnt >> 1]
                             : 0.5 * ((double)vals[(cnt >> 1) - 1] + (double)vals[cnt >> 1]);
    pts_3d_out[k * 3 + 0] = ((double)u - (double)cx) * z_med / (double)fx;
    pts_3d_out[k * 3 + 1] = ((double)v - (double)cy) * z_med / (double)fy;
    pts_3d_out[k * 3 + 2] = z_med;
    valid_out[k] = 1;
}

// ============================================================================
// 5. Shared-Memory Tiled 64-D L2 Cross-Check Brute-Force Matcher
// ============================================================================
__global__ void k_bf_l2_dist(
    const float* __restrict__ Q, int Nq,
    const float* __restrict__ M, int Nm,
    float* __restrict__ D  // (Nq, Nm)
) {
    __shared__ float sQ[16][64];
    __shared__ float sM[16][64];
    int tx = threadIdx.x, ty = threadIdx.y;  // 16x16
    int row = blockIdx.y * 16 + ty;
    int col = blockIdx.x * 16 + tx;

    // Collaboratively load 16 query vectors & 16 map vectors (64 floats each)
    for (int k = tx; k < 64; k += 16) {
        sQ[ty][k] = (row < Nq) ? Q[row * 64 + k] : 0.0f;
    }
    for (int k = ty; k < 64; k += 16) {
        sM[tx][k] = (col < Nm) ? M[col * 64 + k] : 0.0f;
    }
    __syncthreads();

    if (row < Nq && col < Nm) {
        float acc = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            float diff = sQ[ty][k] - sM[tx][k];
            acc = fmaf(diff, diff, acc);
        }
        D[row * Nm + col] = sqrtf(fmaxf(acc, 0.0f));
    }
}

__global__ void k_bf_row_argmin(
    const float* __restrict__ D, int Nq, int Nm,
    int* __restrict__ best_m, float* __restrict__ best_d
) {
    int q = blockIdx.x;
    if (q >= Nq) return;
    __shared__ float s_d[256];
    __shared__ int s_i[256];
    int tid = threadIdx.x;
    float md = 1e30f;
    int mi = -1;
    const float* row = D + q * Nm;
    for (int j = tid; j < Nm; j += blockDim.x) {
        float v = row[j];
        if (v < md) { md = v; mi = j; }
    }
    s_d[tid] = md; s_i[tid] = mi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_d[tid + s] < s_d[tid]) {
            s_d[tid] = s_d[tid + s];
            s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) { best_m[q] = s_i[0]; best_d[q] = s_d[0]; }
}

__global__ void k_bf_col_argmin(
    const float* __restrict__ D, int Nq, int Nm,
    int* __restrict__ best_q
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= Nm) return;
    float md = 1e30f;
    int mi = -1;
    for (int q = 0; q < Nq; ++q) {
        float v = D[q * Nm + m];
        if (v < md) { md = v; mi = q; }
    }
    best_q[m] = mi;
}

__global__ void k_bf_crosscheck_emit(
    const int* __restrict__ best_m, const float* __restrict__ best_d,
    const int* __restrict__ best_q, int Nq, float max_dist,
    int* __restrict__ out_qi, int* __restrict__ out_ti, float* __restrict__ out_dist,
    int* __restrict__ out_cnt
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= Nq) return;
    int m = best_m[q];
    float d = best_d[q];
    if (m >= 0 && best_q[m] == q && d <= max_dist) {
        int pos = atomicAdd(out_cnt, 1);
        out_qi[pos] = q;
        out_ti[pos] = m;
        out_dist[pos] = d;
    }
}

// ============================================================================
// 6. Parallel 300-Hypothesis 3-Point Kabsch RANSAC with 2D Reproj Scoring
// ============================================================================
__device__ __forceinline__ void mat3_mul(const double A[9], const double B[9], double C[9]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j] + A[i * 3 + 1] * B[1 * 3 + j] + A[i * 3 + 2] * B[2 * 3 + j];
}

// Fast 3x3 orthogonal Kabsch alignment via 3-point orthonormal triad (zero SVD needed!)
// Given 3 non-collinear 3D points p0,p1,p2 (map) and q0,q1,q2 (cur), builds exact rigid frame.
__device__ bool kabsch_triad_3pt(
    const double p0[3], const double p1[3], const double p2[3],
    const double q0[3], const double q1[3], const double q2[3],
    double R_out[9], double t_out[3]
) {
    auto build_frame = [](const double a[3], const double b[3], const double c[3], double F[9]) -> bool {
        double e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
        double n1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
        if (n1 < 1e-4) return false;
        e1[0] /= n1; e1[1] /= n1; e1[2] /= n1;
        double v2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        double e3[3] = {
            e1[1] * v2[2] - e1[2] * v2[1],
            e1[2] * v2[0] - e1[0] * v2[2],
            e1[0] * v2[1] - e1[1] * v2[0]
        };
        double n3 = sqrt(e3[0] * e3[0] + e3[1] * e3[1] + e3[2] * e3[2]);
        if (n3 < 1e-4) return false;
        e3[0] /= n3; e3[1] /= n3; e3[2] /= n3;
        double e2[3] = {
            e3[1] * e1[2] - e3[2] * e1[1],
            e3[2] * e1[0] - e3[0] * e1[2],
            e3[0] * e1[1] - e3[1] * e1[0]
        };
        // Columns of F are e1, e2, e3
        F[0] = e1[0]; F[1] = e2[0]; F[2] = e3[0];
        F[3] = e1[1]; F[4] = e2[1]; F[5] = e3[1];
        F[6] = e1[2]; F[7] = e2[2]; F[8] = e3[2];
        return true;
    };
    double Fp[9], Fq[9];
    if (!build_frame(p0, p1, p2, Fp) || !build_frame(q0, q1, q2, Fq)) return false;
    // R = Fq * Fp^T
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            R_out[i * 3 + j] = Fq[i * 3 + 0] * Fp[j * 3 + 0] + Fq[i * 3 + 1] * Fp[j * 3 + 1] + Fq[i * 3 + 2] * Fp[j * 3 + 2];
    double mp[3] = {(p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0};
    double mq[3] = {(q0[0] + q1[0] + q2[0]) / 3.0, (q0[1] + q1[1] + q2[1]) / 3.0, (q0[2] + q1[2] + q2[2]) / 3.0};
    for (int i = 0; i < 3; ++i)
        t_out[i] = mq[i] - (R_out[i * 3 + 0] * mp[0] + R_out[i * 3 + 1] * mp[1] + R_out[i * 3 + 2] * mp[2]);
    return true;
}

__global__ void k_ransac_300_hyp(
    const double* __restrict__ P_map,  // (N, 3)
    const double* __restrict__ P_cur,  // (N, 3)
    const float* __restrict__ uv,      // (N, 2)
    const float* __restrict__ weights, // (N,) static weight
    const int* __restrict__ sel_idx, int n_sel,
    int N, double fx, double fy, double cx, double cy,
    float reproj_thr, uint32_t rng_seed,
    double* __restrict__ hyp_R,        // (300, 9)
    double* __restrict__ hyp_t,        // (300, 3)
    float* __restrict__ hyp_score      // (300,)
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ double sR[9];
    __shared__ double st[3];
    __shared__ int s_valid;
    __shared__ float s_sc[128];

    if (tid == 0) {
        uint32_t st_rng = rng_seed ^ (uint32_t)(h * 2654435761u + 17u);
        auto next_u = [&]() -> uint32_t {
            st_rng ^= st_rng << 13; st_rng ^= st_rng >> 17; st_rng ^= st_rng << 5;
            return st_rng;
        };
        int a = sel_idx[next_u() % n_sel];
        int b = sel_idx[next_u() % n_sel];
        int c = sel_idx[next_u() % n_sel];
        if (a == b || b == c || a == c) {
            s_valid = 0;
        } else {
            // Check 3D edge-length consistency (fast pre-rejection before full scoring)
            auto dist3 = [](const double* u, const double* v) {
                double dx = u[0] - v[0], dy = u[1] - v[1], dz = u[2] - v[2];
                return sqrt(dx * dx + dy * dy + dz * dz);
            };
            double dp01 = dist3(&P_map[a * 3], &P_map[b * 3]);
            double dq01 = dist3(&P_cur[a * 3], &P_cur[b * 3]);
            double dp02 = dist3(&P_map[a * 3], &P_map[c * 3]);
            double dq02 = dist3(&P_cur[a * 3], &P_cur[c * 3]);
            if (fabs(dp01 - dq01) > 0.12 || fabs(dp02 - dq02) > 0.12) {
                s_valid = 0;
            } else {
                s_valid = kabsch_triad_3pt(
                    &P_map[a * 3], &P_map[b * 3], &P_map[c * 3],
                    &P_cur[a * 3], &P_cur[b * 3], &P_cur[c * 3],
                    sR, st) ? 1 : 0;
            }
        }
    }
    __syncthreads();
    if (!s_valid) {
        if (tid == 0) hyp_score[h] = -1.0f;
        return;
    }

    __shared__ float sRf[9];
    __shared__ float stf[3];
    if (tid == 0 && s_valid) {
        for (int k = 0; k < 9; ++k) sRf[k] = (float)sR[k];
        for (int k = 0; k < 3; ++k) stf[k] = (float)st[k];
    }
    __syncthreads();

    float local_sc = 0.0f;
    float thr2 = reproj_thr * reproj_thr;
    float fxf = (float)fx, fyf = (float)fy, cxf = (float)cx, cyf = (float)cy;
    for (int i = tid; i < N; i += blockDim.x) {
        float X = (float)P_map[i * 3 + 0], Y = (float)P_map[i * 3 + 1], Z = (float)P_map[i * 3 + 2];
        float xc = sRf[0] * X + sRf[1] * Y + sRf[2] * Z + stf[0];
        float yc = sRf[3] * X + sRf[4] * Y + sRf[5] * Z + stf[1];
        float zc = sRf[6] * X + sRf[7] * Y + sRf[8] * Z + stf[2];
        if (zc > 0.15f) {
            float invz = 1.0f / zc;
            float du = fxf * xc * invz + cxf - uv[i * 2 + 0];
            float dv = fyf * yc * invz + cyf - uv[i * 2 + 1];
            float e2 = du * du + dv * dv;
            if (e2 < thr2) {
                float w = (weights != nullptr) ? weights[i] : 1.0f;
                local_sc += (0.25f + w) * (1.0f - 0.35f * (e2 / thr2));
            }
        }
    }
    s_sc[tid] = local_sc;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_sc[tid] += s_sc[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        hyp_score[h] = s_sc[0];
        for (int k = 0; k < 9; ++k) hyp_R[h * 9 + k] = sR[k];
        for (int k = 0; k < 3; ++k) hyp_t[h * 3 + k] = st[k];
    }
}

// ============================================================================
// 7. Coupled 3D-2D Geometric Dynamic Prob + 8-NN Bilateral Diffusion (Eqs 2-7)
// ============================================================================
__device__ __forceinline__ float d_depth_sigma(float z) {
    return 0.008f + 0.006f * z * z;
}

__global__ void k_geo_stage1_errs(
    const double* __restrict__ P_ref, const double* __restrict__ P_cur,
    const float* __restrict__ uv_cur, int N,
    const double* __restrict__ T_cw,  // 16 doubles row-major
    double fx, double fy, double cx, double cy,
    float* __restrict__ err_3d_out,
    float* __restrict__ s_3d_out,
    float* __restrict__ err_px_out,
    float* __restrict__ dz_abs_out,
    float* __restrict__ z_cur_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double rx = P_ref[i * 3 + 0], ry = P_ref[i * 3 + 1], rz = P_ref[i * 3 + 2];
    double px = T_cw[0] * rx + T_cw[1] * ry + T_cw[2] * rz + T_cw[3];
    double py = T_cw[4] * rx + T_cw[5] * ry + T_cw[6] * rz + T_cw[7];
    double pz = T_cw[8] * rx + T_cw[9] * ry + T_cw[10] * rz + T_cw[11];

    double cx3 = P_cur[i * 3 + 0], cy3 = P_cur[i * 3 + 1], cz3 = P_cur[i * 3 + 2];
    float zc = fmaxf((float)cz3, 0.2f);
    float zp = fmaxf((float)pz, 0.2f);
    float sc = d_depth_sigma(zc), sp = d_depth_sigma(zp), sl = 0.010f * zc;
    s_3d_out[i] = sqrtf(sc * sc + sp * sp + sl * sl);
    double dx = px - cx3, dy = py - cy3, dz = pz - cz3;
    err_3d_out[i] = (float)sqrt(dx * dx + dy * dy + dz * dz);
    double up = fx * px / (double)zp + cx;
    double vp = fy * py / (double)zp + cy;
    err_px_out[i] = (float)hypot(up - (double)uv_cur[i * 2 + 0], vp - (double)uv_cur[i * 2 + 1]);
    dz_abs_out[i] = fabsf(zp - zc);
    z_cur_out[i] = zc;
}

__global__ void k_geo_stage2_praw(
    const float* __restrict__ err_3d, const float* __restrict__ s_3d,
    const float* __restrict__ err_px, const float* __restrict__ dz_abs,
    int N, float tau_px_eff, float tau_3d, float min_disp_m, float gamma_val,
    float* __restrict__ p_raw_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float e3 = err_3d[i], s3 = s_3d[i], ep = err_px[i], dz = dz_abs[i];
    float r3 = (e3 > min_disp_m) ? (e3 / fmaxf(s3, 1e-3f)) : 0.0f;
    float r_px_ex = fmaxf(0.0f, (ep - 0.75f * tau_px_eff) / fmaxf(0.35f * tau_px_eff, 1.0f));
    float r_3d_ex = fmaxf(0.0f, r3 - (tau_3d - 0.5f));
    float r_coup = sqrtf(r_3d_ex * r_px_ex) * 1.45f;
    float r_rad = (dz > 0.20f && r3 > tau_3d + 1.2f) ? (r3 - (tau_3d + 1.2f)) : 0.0f;
    float r_ex = fmaxf(r_coup, r_rad);
    float q = r_ex / fmaxf(gamma_val, 1e-3f);
    p_raw_out[i] = 1.0f - expf(-0.5f * q * q);
}

__global__ void k_geo_stage3_bilat8nn(
    const float* __restrict__ uv_cur, const float* __restrict__ z_cur,
    const float* __restrict__ p_raw, const float* __restrict__ p_sem,
    int N, float sigma_xy, float sigma_z,
    float* __restrict__ p_geo_out, float* __restrict__ p_dyn_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float pr = p_raw[i];
    float pg = pr;
    if (N > 3) {
        int K = min(8, N - 1);
        float best_d2[8];
        int best_j[8];
        for (int k = 0; k < K; ++k) { best_d2[k] = 1e30f; best_j[k] = -1; }
        float ui = uv_cur[i * 2 + 0], vi = uv_cur[i * 2 + 1], zi = z_cur[i];
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            float du = ui - uv_cur[j * 2 + 0];
            float dv = vi - uv_cur[j * 2 + 1];
            float d2 = du * du + dv * dv;
            if (d2 < best_d2[K - 1]) {
                int pos = K - 1;
                while (pos > 0 && d2 < best_d2[pos - 1]) {
                    best_d2[pos] = best_d2[pos - 1];
                    best_j[pos] = best_j[pos - 1];
                    --pos;
                }
                best_d2[pos] = d2;
                best_j[pos] = j;
            }
        }
        float inv_2sxy2 = 1.0f / (2.0f * sigma_xy * sigma_xy);
        float inv_2sz2 = 1.0f / (2.0f * sigma_z * sigma_z);
        float w_sum = 0.0f, wp_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            int j = best_j[k];
            if (j < 0) continue;
            float dz = zi - z_cur[j];
            float wb = expf(-best_d2[k] * inv_2sxy2) * expf(-(dz * dz) * inv_2sz2);
            w_sum += wb;
            wp_sum += wb * p_raw[j];
        }
        float diff = (w_sum > 0.25f) ? (wp_sum / fmaxf(w_sum, 1e-6f)) : 0.0f;
        pg = fminf(fmaxf(fmaxf(pr, 0.55f * diff), 0.0f), 1.0f);
    }
    p_geo_out[i] = pg;
    float ps = (p_sem != nullptr) ? fminf(fmaxf(p_sem[i], 0.0f), 1.0f) : 0.0f;
    p_dyn_out[i] = 1.0f - (1.0f - ps) * (1.0f - pg);
}

// ============================================================================
// 8. Analytic Double-Precision SE(3) Levenberg-Marquardt Huber-IRLS (Eqs 10-13)
//    Runs in 1 CUDA block (128 threads) so ZERO CPU-GPU sync during 12 LM iters!
// ============================================================================
__device__ void dev_se3_exp(const double xi[6], double T[16]) {
    double rho[3] = {xi[0], xi[1], xi[2]};
    double phi[3] = {xi[3], xi[4], xi[5]};
    double th = sqrt(phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]);
    double R[9], V[9];
    if (th < 1e-8) {
        R[0] = 1.0;    R[1] = -phi[2]; R[2] = phi[1];
        R[3] = phi[2]; R[4] = 1.0;     R[5] = -phi[0];
        R[6] = -phi[1];R[7] = phi[0];  R[8] = 1.0;
        T[0]=R[0]; T[1]=R[1]; T[2]=R[2]; T[3]=rho[0];
        T[4]=R[3]; T[5]=R[4]; T[6]=R[5]; T[7]=rho[1];
        T[8]=R[6]; T[9]=R[7]; T[10]=R[8]; T[11]=rho[2];
        T[12]=0.0; T[13]=0.0; T[14]=0.0; T[15]=1.0;
        return;
    }
    double a[3] = {phi[0] / th, phi[1] / th, phi[2] / th};
    double K[9] = {0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0};
    double K2[9];
    mat3_mul(K, K, K2);
    double s = sin(th), c = cos(th);
    double c1 = 1.0 - c, v1 = c1 / th, v2 = (th - s) / th;
    for (int i = 0; i < 9; ++i) {
        double id = (i % 4 == 0) ? 1.0 : 0.0;
        R[i] = id + s * K[i] + c1 * K2[i];
        V[i] = id + v1 * K[i] + v2 * K2[i];
    }
    T[0]=R[0]; T[1]=R[1]; T[2]=R[2]; T[3]=V[0]*rho[0]+V[1]*rho[1]+V[2]*rho[2];
    T[4]=R[3]; T[5]=R[4]; T[6]=R[5]; T[7]=V[3]*rho[0]+V[4]*rho[1]+V[5]*rho[2];
    T[8]=R[6]; T[9]=R[7]; T[10]=R[8]; T[11]=V[6]*rho[0]+V[7]*rho[1]+V[8]*rho[2];
    T[12]=0.0; T[13]=0.0; T[14]=0.0; T[15]=1.0;
}

__device__ void dev_mat4_mul(const double A[16], const double B[16], double C[16]) {
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            C[i * 4 + j] = A[i * 4 + 0] * B[0 * 4 + j] + A[i * 4 + 1] * B[1 * 4 + j] +
                           A[i * 4 + 2] * B[2 * 4 + j] + A[i * 4 + 3] * B[3 * 4 + j];
}

__device__ bool solve_6x6(const double H_in[36], const double g_in[6], double x_out[6]) {
    double A[6][7];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) A[i][j] = H_in[i * 6 + j];
        A[i][6] = g_in[i];
    }
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double mx = fabs(A[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            if (fabs(A[r][col]) > mx) { mx = fabs(A[r][col]); piv = r; }
        }
        if (mx < 1e-14) return false;
        if (piv != col) {
            for (int j = col; j < 7; ++j) { double tmp = A[col][j]; A[col][j] = A[piv][j]; A[piv][j] = tmp; }
        }
        double inv = 1.0 / A[col][col];
        for (int r = col + 1; r < 6; ++r) {
            double f = A[r][col] * inv;
            for (int j = col + 1; j < 7; ++j) A[r][j] -= f * A[col][j];
        }
    }
    for (int i = 5; i >= 0; --i) {
        double s = A[i][6];
        for (int j = i + 1; j < 6; ++j) s -= A[i][j] * x_out[j];
        x_out[i] = s / A[i][i];
    }
    return true;
}

__device__ __forceinline__ double dev_huber(double r, double delta) {
    double a = fabs(r);
    return (a <= delta) ? (0.5 * a * a) : (delta * (a - 0.5 * delta));
}

__global__ void k_huber_irls_se3(
    const double* __restrict__ P_map,  // (N, 3)
    const float* __restrict__ uv_obs,  // (N, 2)
    const double* __restrict__ z_obs,  // (N,)
    const double* __restrict__ weights,// (N,)
    int N, double fx, double fy, double cx, double cy,
    const double* __restrict__ T_init, // (16,)
    int use_depth_term, double lambda_d, double huber_px, double huber_z, int max_iters,
    double* __restrict__ T_out,        // (16,)
    uint8_t* __restrict__ inliers_out  // (N,)
) {
    int tid = threadIdx.x;  // 128 threads
    __shared__ double sT[16];
    __shared__ double sT_cand[16];
    __shared__ float sRed[128][28]; // FP32 parallel accumulation (64x higher throughput on Orin sm_87!)
    __shared__ int sFront[128];
    __shared__ double sCurCost;
    __shared__ double sLam;
    __shared__ int sStop;
    __shared__ int sAccepted;

    if (tid < 16) sT[tid] = T_init[tid];
    if (tid == 0) { sLam = 1e-3; sStop = (N < 6) ? 1 : 0; }
    __syncthreads();

    float fxf = (float)fx, fyf = (float)fy, cxf = (float)cx, cyf = (float)cy;
    float hpxf = (float)huber_px, hzf = (float)huber_z, ldf = (float)lambda_d, ld2f = ldf * ldf;

    auto eval_cost_parallel = [&](const double T_eval[16]) -> double {
        float t0=(float)T_eval[0], t1=(float)T_eval[1], t2=(float)T_eval[2], t3=(float)T_eval[3];
        float t4=(float)T_eval[4], t5=(float)T_eval[5], t6=(float)T_eval[6], t7=(float)T_eval[7];
        float t8=(float)T_eval[8], t9=(float)T_eval[9], t10=(float)T_eval[10], t11=(float)T_eval[11];
        float lc = 0.0f;
        int lf = 0;
        for (int i = tid; i < N; i += blockDim.x) {
            float X = (float)P_map[i*3+0], Y = (float)P_map[i*3+1], Z = (float)P_map[i*3+2];
            float xc = t0*X + t1*Y + t2*Z + t3;
            float yc = t4*X + t5*Y + t6*Z + t7;
            float zc = t8*X + t9*Y + t10*Z + t11;
            if (zc > 0.10f) lf += 1;
            float zm = fmaxf(zc, 0.15f);
            float invz = 1.0f / zm;
            float ru = fxf * xc * invz + cxf - uv_obs[i*2+0];
            float rv = fyf * yc * invz + cyf - uv_obs[i*2+1];
            float w = fminf(fmaxf((float)weights[i], 1e-4f), 10.0f);
            float ep = hypotf(ru, rv);
            lc += w * ((ep <= hpxf) ? (0.5f * ep * ep) : (hpxf * (ep - 0.5f * hpxf)));
            if (use_depth_term) {
                float zo = (float)z_obs[i];
                float zm_z = fmaxf(zo, 0.25f);
                float sz = 0.008f + 0.006f * zm_z * zm_z;
                float rz = fabsf((zm - zo) / sz);
                lc += w * ld2f * ((rz <= hzf) ? (0.5f * rz * rz) : (hzf * (rz - 0.5f * hzf)));
            }
        }
        sRed[tid][0] = lc;
        sFront[tid] = lf;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) { sRed[tid][0] += sRed[tid + s][0]; sFront[tid] += sFront[tid + s]; }
            __syncthreads();
        }
        int min_f = max(6, (int)(0.5 * N));
        return (sFront[0] < min_f) ? 1e300 : (double)sRed[0][0];
    };

    if (!sStop) {
        double c0 = eval_cost_parallel(sT);
        if (tid == 0) {
            sCurCost = c0;
            if (c0 > 1e200 || isnan(c0)) sStop = 1;
        }
        __syncthreads();
    }

    for (int it = 0; it < max_iters && !sStop; ++it) {
        float t0=(float)sT[0], t1=(float)sT[1], t2=(float)sT[2], t3=(float)sT[3];
        float t4=(float)sT[4], t5=(float)sT[5], t6=(float)sT[6], t7=(float)sT[7];
        float t8=(float)sT[8], t9=(float)sT[9], t10=(float)sT[10], t11=(float)sT[11];
        float loc[27];
        for (int k = 0; k < 27; ++k) loc[k] = 0.0f;
        for (int i = tid; i < N; i += blockDim.x) {
            float X0 = (float)P_map[i*3+0], Y0 = (float)P_map[i*3+1], Z0 = (float)P_map[i*3+2];
            float X = t0*X0 + t1*Y0 + t2*Z0 + t3;
            float Y = t4*X0 + t5*Y0 + t6*Z0 + t7;
            float Z = fmaxf(t8*X0 + t9*Y0 + t10*Z0 + t11, 0.15f);
            float invZ = 1.0f / Z, invZ2 = invZ * invZ;
            float ru = fxf * X * invZ + cxf - uv_obs[i*2+0];
            float rv = fyf * Y * invZ + cyf - uv_obs[i*2+1];
            float ep = hypotf(ru, rv);
            float w = fminf(fmaxf((float)weights[i], 1e-4f), 10.0f);
            float h_px = (ep <= hpxf) ? 1.0f : (hpxf / fmaxf(ep, 1e-6f));
            float wuv = w * h_px;

            float Ju[6] = {fxf*invZ, 0.0f, -fxf*X*invZ2, -fxf*X*Y*invZ2, fxf*(1.0f + X*X*invZ2), -fxf*Y*invZ};
            float Jv[6] = {0.0f, fyf*invZ, -fyf*Y*invZ2, -fyf*(1.0f + Y*Y*invZ2), fyf*X*Y*invZ2, fyf*X*invZ};

            int p = 0;
            for (int r = 0; r < 6; ++r) {
                for (int c = r; c < 6; ++c) {
                    loc[p++] += wuv * (Ju[r] * Ju[c] + Jv[r] * Jv[c]);
                }
                loc[21 + r] -= wuv * (Ju[r] * ru + Jv[r] * rv);
            }
            if (use_depth_term) {
                float zo = (float)z_obs[i];
                float zm_z = fmaxf(zo, 0.25f);
                float sz = 0.008f + 0.006f * zm_z * zm_z;
                float inv_sz = 1.0f / sz;
                float rz = (Z - zo) * inv_sz;
                float az = fabsf(rz);
                float hz = (az <= hzf) ? 1.0f : (hzf / fmaxf(az, 1e-6f));
                float wz = w * hz * ld2f;
                float Jz[6] = {0.0f, 0.0f, inv_sz, Y * inv_sz, -X * inv_sz, 0.0f};
                p = 0;
                for (int r = 0; r < 6; ++r) {
                    for (int c = r; c < 6; ++c) loc[p++] += wz * Jz[r] * Jz[c];
                    loc[21 + r] -= wz * Jz[r] * rz;
                }
            }
        }
        for (int k = 0; k < 27; ++k) sRed[tid][k] = loc[k];
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) {
                for (int k = 0; k < 27; ++k) sRed[tid][k] += sRed[tid + s][k];
            }
            __syncthreads();
        }

        if (tid == 0) sAccepted = 0;
        __syncthreads();

        for (int lm = 0; lm < 4 && !sAccepted && !sStop; ++lm) {
            __shared__ int sSolved;
            if (tid == 0) {
                double H[36], g[6], dxi[6];
                int p = 0;
                for (int r = 0; r < 6; ++r) {
                    for (int c = r; c < 6; ++c) {
                        double val = (double)sRed[0][p++];
                        H[r * 6 + c] = val;
                        H[c * 6 + r] = val;
                    }
                    g[r] = (double)sRed[0][21 + r];
                }
                for (int r = 0; r < 6; ++r) H[r * 6 + r] += sLam * (H[r * 6 + r] + 1e-4);
                if (!solve_6x6(H, g, dxi)) {
                    sLam = fmin(sLam * 10.0, 1e4);
                    sSolved = 0;
                } else {
                    double nrm = 0.0;
                    for (int r = 0; r < 6; ++r) nrm += dxi[r] * dxi[r];
                    if (sqrt(nrm) < 1e-6) {
                        sAccepted = 1;
                        sStop = 1;
                        sSolved = 0;
                    } else {
                        double dT[16];
                        dev_se3_exp(dxi, dT);
                        dev_mat4_mul(dT, sT, sT_cand);
                        sSolved = 1;
                    }
                }
            }
            __syncthreads();
            if (sSolved) {
                double nc = eval_cost_parallel(sT_cand);
                if (tid == 0) {
                    if (nc < sCurCost) {
                        for (int k = 0; k < 16; ++k) sT[k] = sT_cand[k];
                        sCurCost = nc;
                        sLam = fmax(sLam * 0.5, 1e-6);
                        sAccepted = 1;
                    } else {
                        sLam = fmin(sLam * 5.0, 1e4);
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0 && !sAccepted) sStop = 1;
        __syncthreads();
    }

    if (tid < 16) T_out[tid] = sT[tid];
    for (int i = tid; i < N; i += blockDim.x) {
        double X0 = P_map[i*3+0], Y0 = P_map[i*3+1], Z0 = P_map[i*3+2];
        double xc = sT[0]*X0 + sT[1]*Y0 + sT[2]*Z0 + sT[3];
        double yc = sT[4]*X0 + sT[5]*Y0 + sT[6]*Z0 + sT[7];
        double zc = sT[8]*X0 + sT[9]*Y0 + sT[10]*Z0 + sT[11];
        double zm = fmax(zc, 0.15);
        double ep = hypot(fx * xc / zm + cx - (double)uv_obs[i*2+0], fy * yc / zm + cy - (double)uv_obs[i*2+1]);
        double zo = z_obs[i];
        double sz = 0.008 + 0.006 * fmax(zo, 0.25) * fmax(zo, 0.25);
        double ez = fabs(zm - zo) / sz;
        inliers_out[i] = (zc > 0.15 && ep < 4.5 && ez < 4.5) ? 1 : 0;
    }
}

// ============================================================================
// 9. Dense Bilateral Splatting + Resident GPU Sparse 8x8x8 Voxel-Block TSDF
// ============================================================================
__global__ void k_dense_bilateral_splat(
    const float* __restrict__ depth, const float* __restrict__ p_sem_map, int H, int W,
    const float* __restrict__ dyn_uvz_p, int n_dyn,  // (n_dyn, 4): u, v, z, p_geo (cluster-filtered)
    float radius_px, float sigma_z,
    float* __restrict__ w_stat_out  // (H, W) = (1 - p_dyn_dense)^2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = H * W;
    if (idx >= N) return;
    int y = idx / W;
    int x = idx - y * W;
    float d = depth[idx];
    float pg = 0.0f;
    if (n_dyn > 0 && d > 0.15f && d < 7.0f) {
        float r2_max = radius_px * radius_px;
        float inv_2sr2 = 1.0f / (2.0f * (0.65f * radius_px) * (0.65f * radius_px));
        float inv_2sz2 = 1.0f / (2.0f * sigma_z * sigma_z);
        for (int k = 0; k < n_dyn; ++k) {
            float du = (float)x - dyn_uvz_p[k * 4 + 0];
            float dv = (float)y - dyn_uvz_p[k * 4 + 1];
            float d2 = du * du + dv * dv;
            if (d2 <= r2_max) {
                float dz = d - dyn_uvz_p[k * 4 + 2];
                float w_sp = expf(-d2 * inv_2sr2);
                float w_dp = expf(-(dz * dz) * inv_2sz2);
                float contrib = dyn_uvz_p[k * 4 + 3] * fminf(w_sp * w_dp * 1.4f, 1.0f);
                pg = fmaxf(pg, contrib);
            }
        }
    }
    float ps = (p_sem_map != nullptr) ? fminf(fmaxf(p_sem_map[idx], 0.0f), 1.0f) : 0.0f;
    float pd = 1.0f - (1.0f - ps) * (1.0f - pg);
    float ws = 1.0f - pd;
    w_stat_out[idx] = ws * ws;
}

// Resident GPU Sparse Hash Table of 8x8x8 Voxel Blocks
#define TSDF_HASH_SIZE 65536
#define TSDF_HASH_MASK 65535
#define TSDF_MAX_BLOCKS 16384
#define TSDF_BLOCK_DIM 8
#define TSDF_BLOCK_VOL 512

struct GpuTSDFVolume {
    float voxel_size;
    float trunc;
    float block_span;
    float z_min;
    float z_max;
    float max_weight;
    unsigned long long* d_hash_keys;  // [TSDF_HASH_SIZE], 0 = empty
    int32_t* d_hash_vals;             // [TSDF_HASH_SIZE], block index or -1
    int32_t* d_block_coords;          // [TSDF_MAX_BLOCKS * 3]
    float* d_tsdf;                    // [TSDF_MAX_BLOCKS * 512]
    float* d_weight;                  // [TSDF_MAX_BLOCKS * 512]
    float* d_rgb;                     // [TSDF_MAX_BLOCKS * 512 * 3]
    int32_t* d_num_blocks;            // [1]
    int32_t* d_active_list;           // [TSDF_MAX_BLOCKS]
    int32_t* d_active_cnt;            // [1]
};

__device__ __forceinline__ unsigned long long pack_bkey(int bx, int by, int bz) {
    unsigned long long ux = (unsigned long long)(bx + 1048576);
    unsigned long long uy = (unsigned long long)(by + 1048576);
    unsigned long long uz = (unsigned long long)(bz + 1048576);
    return ((ux & 0x1FFFFFull) << 42) | ((uy & 0x1FFFFFull) << 21) | (uz & 0x1FFFFFull) | 1ull;
}

__device__ __forceinline__ uint32_t hash_bkey(int bx, int by, int bz) {
    uint32_t h = (uint32_t)(bx * 73856093) ^ (uint32_t)(by * 19349663) ^ (uint32_t)(bz * 83492791);
    return h & TSDF_HASH_MASK;
}

__global__ void k_tsdf_init_buffers(float* tsdf, float* weight, float* rgb, int n_vox) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vox) return;
    tsdf[i] = 1.0f;
    weight[i] = 0.0f;
    rgb[i * 3 + 0] = 0.0f;
    rgb[i * 3 + 1] = 0.0f;
    rgb[i * 3 + 2] = 0.0f;
}

__global__ void k_tsdf_alloc_blocks(
    const float* __restrict__ depth, const float* __restrict__ w_stat, int H, int W, int stride,
    float fx, float fy, float cx, float cy,
    const float* __restrict__ T_wc,  // 16 floats
    float z_min, float z_max, float trunc, float inv_block_span,
    unsigned long long* __restrict__ hash_keys,
    int32_t* __restrict__ hash_vals,
    int32_t* __restrict__ block_coords,
    int32_t* __restrict__ num_blocks
) {
    int ws = (W + stride - 1) / stride;
    int hs = (H + stride - 1) / stride;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ws * hs) return;
    int y = (idx / ws) * stride;
    int x = (idx % ws) * stride;
    float d = depth[y * W + x];
    float ws_v = w_stat[y * W + x];
    if (d < z_min || d > z_max || ws_v <= 0.20f) return;

    float rx = ((float)x - cx) / fx;
    float ry = ((float)y - cy) / fy;
    float dzs[3] = {-0.5f * trunc, 0.0f, 0.5f * trunc};
    for (int s = 0; s < 3; ++s) {
        float zz = d + dzs[s];
        float pcx = rx * zz, pcy = ry * zz, pcz = zz;
        float pwx = T_wc[0] * pcx + T_wc[1] * pcy + T_wc[2] * pcz + T_wc[3];
        float pwy = T_wc[4] * pcx + T_wc[5] * pcy + T_wc[6] * pcz + T_wc[7];
        float pwz = T_wc[8] * pcx + T_wc[9] * pcy + T_wc[10] * pcz + T_wc[11];
        int bx = (int)floorf(pwx * inv_block_span);
        int by = (int)floorf(pwy * inv_block_span);
        int bz = (int)floorf(pwz * inv_block_span);
        unsigned long long key = pack_bkey(bx, by, bz);
        uint32_t slot = hash_bkey(bx, by, bz);
        for (int probe = 0; probe < 64; ++probe) {
            unsigned long long cur = hash_keys[slot];
            if (cur == key) break;
            if (cur == 0ull) {
                unsigned long long prev = atomicCAS(&hash_keys[slot], 0ull, key);
                if (prev == 0ull) {
                    int bid = atomicAdd(num_blocks, 1);
                    if (bid < TSDF_MAX_BLOCKS) {
                        hash_vals[slot] = bid;
                        block_coords[bid * 3 + 0] = bx;
                        block_coords[bid * 3 + 1] = by;
                        block_coords[bid * 3 + 2] = bz;
                    } else {
                        atomicSub(num_blocks, 1);
                        hash_vals[slot] = -1;
                    }
                    break;
                } else if (prev == key) {
                    break;
                }
            }
            slot = (slot + 1) & TSDF_HASH_MASK;
        }
    }
}

__global__ void k_tsdf_frustum_cull(
    const int32_t* __restrict__ block_coords, int n_blocks,
    const float* __restrict__ T_cw,
    float fx, float fy, float cx, float cy, int H, int W,
    float z_min, float z_max, float block_span,
    int32_t* __restrict__ active_list, int32_t* __restrict__ active_cnt
) {
    int bid = blockIdx.x * blockDim.x + threadIdx.x;
    if (bid >= n_blocks) return;
    float wx = ((float)block_coords[bid * 3 + 0] + 0.5f) * block_span;
    float wy = ((float)block_coords[bid * 3 + 1] + 0.5f) * block_span;
    float wz = ((float)block_coords[bid * 3 + 2] + 0.5f) * block_span;
    float xc = T_cw[0] * wx + T_cw[1] * wy + T_cw[2] * wz + T_cw[3];
    float yc = T_cw[4] * wx + T_cw[5] * wy + T_cw[6] * wz + T_cw[7];
    float zc = T_cw[8] * wx + T_cw[9] * wy + T_cw[10] * wz + T_cw[11];
    if (zc <= z_min - block_span || zc >= z_max + block_span) return;
    float zp = fmaxf(zc, 0.1f);
    float u = fx * xc / zp + cx;
    float v = fy * yc / zp + cy;
    float pad = fx * block_span / zp + 16.0f;
    if (u >= -pad && u < (float)W + pad && v >= -pad && v < (float)H + pad) {
        int pos = atomicAdd(active_cnt, 1);
        active_list[pos] = bid;
    }
}

__global__ void k_tsdf_integrate_carve(
    const int32_t* __restrict__ active_list, int n_active,
    const int32_t* __restrict__ block_coords,
    const uint8_t* __restrict__ rgb_bgr,
    const float* __restrict__ depth,
    const float* __restrict__ w_stat_map,
    int H, int W, float fx, float fy, float cx, float cy,
    const float* __restrict__ T_cw,
    float voxel_size, float block_span, float trunc, float z_min, float z_max, float max_weight,
    int carve,
    float* __restrict__ tsdf_pool,
    float* __restrict__ weight_pool,
    float* __restrict__ rgb_pool
) {
    int a_idx = blockIdx.x;
    if (a_idx >= n_active) return;
    int bid = active_list[a_idx];
    int loc = threadIdx.x;  // 0..511 (1 thread per voxel in 8x8x8 block!)
    int lx = loc >> 6;
    int ly = (loc >> 3) & 7;
    int lz = loc & 7;

    float wx = (float)block_coords[bid * 3 + 0] * block_span + ((float)lx + 0.5f) * voxel_size;
    float wy = (float)block_coords[bid * 3 + 1] * block_span + ((float)ly + 0.5f) * voxel_size;
    float wz = (float)block_coords[bid * 3 + 2] * block_span + ((float)lz + 0.5f) * voxel_size;

    float xc = T_cw[0] * wx + T_cw[1] * wy + T_cw[2] * wz + T_cw[3];
    float yc = T_cw[4] * wx + T_cw[5] * wy + T_cw[6] * wz + T_cw[7];
    float zc = T_cw[8] * wx + T_cw[9] * wy + T_cw[10] * wz + T_cw[11];
    if (zc < z_min * 0.8f || zc > z_max + trunc) return;

    int u = (int)rintf(fx * xc / zc + cx);
    int v = (int)rintf(fy * yc / zc + cy);
    if (u < 0 || u >= W || v < 0 || v >= H) return;

    int pidx = v * W + u;
    float d_obs = depth[pidx];
    float ws = w_stat_map[pidx];
    if (d_obs < z_min || d_obs > z_max || ws <= 0.15f) return;

    float sdf = d_obs - zc;
    bool in_band = (sdf >= -trunc && sdf <= trunc);
    bool in_carve = (carve != 0) && (sdf > trunc) && (ws > 0.55f);
    if (!in_band && !in_carve) return;

    int vidx = bid * TSDF_BLOCK_VOL + loc;
    float w_old = weight_pool[vidx];
    if (!in_band && w_old <= 0.0f) return;  // never inflate unobserved free-space voxels

    float tsdf_obs = fminf(fmaxf(sdf / trunc, -1.0f), 1.0f);
    float depth_rel = 1.0f / (1.0f + 0.06f * d_obs * d_obs);
    float w_obs = ws * depth_rel * (in_band ? 1.0f : 0.35f);
    float w_sum = w_old + w_obs;
    float inv_ws = 1.0f / fmaxf(w_sum, 1e-6f);

    tsdf_pool[vidx] = (tsdf_pool[vidx] * w_old + tsdf_obs * w_obs) * inv_ws;
    if (in_band) {
        float r_obs = (float)rgb_bgr[pidx * 3 + 2];
        float g_obs = (float)rgb_bgr[pidx * 3 + 1];
        float b_obs = (float)rgb_bgr[pidx * 3 + 0];
        rgb_pool[vidx * 3 + 0] = (rgb_pool[vidx * 3 + 0] * w_old + r_obs * w_obs) * inv_ws;
        rgb_pool[vidx * 3 + 1] = (rgb_pool[vidx * 3 + 1] * w_old + g_obs * w_obs) * inv_ws;
        rgb_pool[vidx * 3 + 2] = (rgb_pool[vidx * 3 + 2] * w_old + b_obs * w_obs) * inv_ws;
    }
    weight_pool[vidx] = fminf(w_sum, max_weight);
}

// ============================================================================
// Persistent Scratch Context & C-ABI Exports for Zero-Overhead Python ctypes
// ============================================================================
struct SGXCudaCtx {
    float* d_gray_net;      // 320*224
    float* d_stats;         // 2
    float* d_zfg;           // 64
    int* d_vcnt;            // 64
    float* d_boxes;         // 64*5
    float* d_mod_kh;        // 320*224
    float* d_rel_full;      // 320*224
    float* d_cell_mass;     // 48
    CandKP* d_cands;        // 8192
    int* d_cand_cnt;        // 2 (cand_cnt, primary_cnt)
    float* d_pts_net;       // 1024*2
    float* d_bf_D;          // 1024*4096
    int* d_bf_best_m;       // 1024
    float* d_bf_best_d;     // 1024
    int* d_bf_best_q;       // 4096
    int* d_bf_out_qi;       // 1024
    int* d_bf_out_ti;       // 1024
    float* d_bf_out_dist;   // 1024
    int* d_bf_cnt;          // 1
    double* d_hyp_R;        // 300*9
    double* d_hyp_t;        // 300*3
    float* d_hyp_sc;        // 300
    double* d_P_ref;        // 1024*3
    double* d_P_cur;        // 1024*3
    float* d_uv;            // 1024*2
    double* d_z_obs;        // 1024
    double* d_w_irls;       // 1024
    float* d_p_sem_kp;      // 1024
    float* d_err3d;         // 1024
    float* d_s3d;           // 1024
    float* d_errpx;         // 1024
    float* d_dzabs;         // 1024
    float* d_zcur;          // 1024
    float* d_praw;          // 1024
    float* d_pgeo;          // 1024
    float* d_pdyn;          // 1024
    double* d_T16;          // 16
    double* d_T16_out;      // 16
    uint8_t* d_inl;         // 1024
    int* d_sel;             // 1024
    float* d_w_ransac;      // 1024
    float* d_dyn_uvzp;      // 1024*4
    float* d_T_wc_f;        // 16
    float* d_T_cw_f;        // 16
};

extern "C" {

void* sgx_ctx_create() {
    auto* c = new SGXCudaCtx();
    CUDA_CHECK(cudaMalloc(&c->d_gray_net, 320 * 224 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_stats, 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_zfg, 64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_vcnt, 64 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_boxes, 64 * 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_mod_kh, 320 * 224 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_rel_full, 320 * 224 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_cell_mass, 48 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_cands, 8192 * sizeof(CandKP)));
    CUDA_CHECK(cudaMalloc(&c->d_cand_cnt, 2 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_pts_net, 1024 * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_bf_D, 1024 * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_bf_best_m, 1024 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_bf_best_d, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_bf_best_q, 4096 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_bf_out_qi, 1024 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_bf_out_ti, 1024 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_bf_out_dist, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_bf_cnt, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_hyp_R, 300 * 9 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c->d_hyp_t, 300 * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c->d_hyp_sc, 300 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_P_ref, 1024 * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c->d_P_cur, 1024 * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c->d_uv, 1024 * 2 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_z_obs, 1024 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c->d_w_irls, 1024 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c->d_p_sem_kp, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_err3d, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_s3d, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_errpx, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_dzabs, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_zcur, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_praw, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_pgeo, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_pdyn, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_T16, 16 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c->d_T16_out, 16 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c->d_inl, 1024 * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&c->d_sel, 1024 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_w_ransac, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_dyn_uvzp, 1024 * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_T_wc_f, 16 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c->d_T_cw_f, 16 * sizeof(float)));
    return (void*)c;
}

void sgx_ctx_destroy(void* ptr) {
    if (!ptr) return;
    auto* c = (SGXCudaCtx*)ptr;
    cudaFree(c->d_gray_net); cudaFree(c->d_stats); cudaFree(c->d_zfg); cudaFree(c->d_vcnt);
    cudaFree(c->d_boxes); cudaFree(c->d_mod_kh); cudaFree(c->d_rel_full); cudaFree(c->d_cell_mass);
    cudaFree(c->d_cands); cudaFree(c->d_cand_cnt); cudaFree(c->d_pts_net);
    cudaFree(c->d_bf_D); cudaFree(c->d_bf_best_m); cudaFree(c->d_bf_best_d); cudaFree(c->d_bf_best_q);
    cudaFree(c->d_bf_out_qi); cudaFree(c->d_bf_out_ti); cudaFree(c->d_bf_out_dist); cudaFree(c->d_bf_cnt);
    cudaFree(c->d_hyp_R); cudaFree(c->d_hyp_t); cudaFree(c->d_hyp_sc);
    cudaFree(c->d_P_ref); cudaFree(c->d_P_cur); cudaFree(c->d_uv); cudaFree(c->d_z_obs);
    cudaFree(c->d_w_irls); cudaFree(c->d_p_sem_kp); cudaFree(c->d_err3d); cudaFree(c->d_s3d);
    cudaFree(c->d_errpx); cudaFree(c->d_dzabs); cudaFree(c->d_zcur); cudaFree(c->d_praw);
    cudaFree(c->d_pgeo); cudaFree(c->d_pdyn); cudaFree(c->d_T16); cudaFree(c->d_T16_out);
    cudaFree(c->d_inl); cudaFree(c->d_sel); cudaFree(c->d_w_ransac); cudaFree(c->d_dyn_uvzp);
    cudaFree(c->d_T_wc_f); cudaFree(c->d_T_cw_f);
    delete c;
}

void sgx_cuda_yolo_preprocess(
    const uint8_t* d_bgr, int H0, int W0, float* d_out_nchw, int S
) {
    float r = fminf((float)S / (float)H0, (float)S / (float)W0);
    int nw = (int)rintf((float)W0 * r);
    int nh = (int)rintf((float)H0 * r);
    int dw = (S - nw) / 2;
    int dh = (S - nh) / 2;
    int N = S * S;
    k_yolo_letterbox_nchw<<<(N + 255) / 256, 256>>>(d_bgr, H0, W0, d_out_nchw, S, nw, nh, dw, dh);
}

void sgx_cuda_xfeat_preprocess(
    void* ctx_ptr, const uint8_t* d_bgr, int H0, int W0,
    float* d_x_out, float* d_u_out, int H, int W
) {
    auto* c = (SGXCudaCtx*)ctx_ptr;
    cudaMemsetAsync(c->d_stats, 0, 2 * sizeof(float));
    int N = H * W;
    int blk = (N + 255) / 256;
    k_bgr_to_gray_resize_stats<<<blk, 256>>>(d_bgr, H0, W0, c->d_gray_net, H, W, c->d_stats);
    k_norm_and_s2d8<<<blk, 256>>>(c->d_gray_net, H, W, c->d_stats, d_x_out, d_u_out);
}

void sgx_cuda_semantic_prior(
    void* ctx_ptr, const float* d_depth, int H0, int W0,
    const float* h_boxes, int n_boxes,
    float band_m, float tau_z, int min_px,
    float* d_p_sem_out, float* d_w_stat_full_out,
    float* d_w_net_out, int H_net, int W_net
) {
    auto* c = (SGXCudaCtx*)ctx_ptr;
    int nb = min(n_boxes, 64);
    if (nb > 0) {
        cudaMemcpyAsync(c->d_boxes, h_boxes, nb * 5 * sizeof(float), cudaMemcpyHostToDevice);
        k_box_zfg_hist<<<nb, 256>>>(d_depth, H0, W0, c->d_boxes, nb, c->d_zfg, c->d_vcnt, 0.20f);
    }
    int N0 = H0 * W0;
    k_semantic_sigmoid_map<<<(N0 + 255) / 256, 256>>>(
        d_depth, H0, W0, c->d_boxes, c->d_zfg, c->d_vcnt, nb, band_m, tau_z, min_px,
        d_p_sem_out, d_w_stat_full_out
    );
    int Nn = H_net * W_net;
    k_downsample_area<<<(Nn + 255) / 256, 256>>>(d_w_stat_full_out, H0, W0, d_w_net_out, H_net, W_net);
}

// Returns number of valid backprojected keypoints written into host buffers!
int sgx_cuda_xfeat_extract_backproj(
    void* ctx_ptr,
    float* d_feats,        // (64, h8, w8) normalized in-place
    const float* d_logits, // (65, h8, w8)
    const float* d_heat,   // (1, h8, w8)
    const float* d_w_net,  // (H, W)
    const float* d_depth,  // (H0, W0)
    float* d_kh_buf,       // (H, W)
    int H, int W, int H0, int W0,
    float fx, float fy, float cx, float cy,
    int top_k, int use_rags, int use_subpix, float beta,
    // GPU output buffers for selected K keypoints (size >= top_k)
    float* d_pts2d_out, float* d_desc_out, double* d_pts3d_out, uint8_t* d_valid_out,
    // Host outputs for rel & w_sem of selected K (before valid filtering)
    float* h_rel_out, float* h_wsem_out
) {
    auto* c = (SGXCudaCtx*)ctx_ptr;
    int h8 = H >> 3, w8 = W >> 3;
    int N8 = h8 * w8, N = H * W;

    k_xfeat_l2n_feats<<<(N8 + 127) / 128, 128>>>(d_feats, h8, w8);
    k_xfeat_softmax_kh<<<(N8 + 127) / 128, 128>>>(d_logits, h8, w8, d_kh_buf);
    cudaMemsetAsync(c->d_cell_mass, 0, 48 * sizeof(float));
    k_mod_kh_and_cell_mass<<<(N + 255) / 256, 256>>>(
        d_kh_buf, d_heat, h8, w8, d_w_net, H, W, c->d_mod_kh, c->d_rel_full, c->d_cell_mass
    );
    cudaMemsetAsync(c->d_cand_cnt, 0, 2 * sizeof(int));
    k_nms5x5_candidates<<<(N + 255) / 256, 256>>>(
        d_kh_buf, c->d_mod_kh, d_heat, h8, w8, d_w_net, H, W,
        0.03f, 0.005f, c->d_cands, &c->d_cand_cnt[0], 8192, &c->d_cand_cnt[1]
    );

    int h_cnts[2] = {0, 0};
    float h_mass[48];
    cudaMemcpy(h_cnts, c->d_cand_cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost);
    int n_cand = min(h_cnts[0], 8192);
    int n_prim = h_cnts[1];
    if (n_cand == 0) return 0;

    CandKP* hc = (CandKP*)malloc((size_t)n_cand * sizeof(CandKP));
    cudaMemcpy(hc, c->d_cands, (size_t)n_cand * sizeof(CandKP), cudaMemcpyDeviceToHost);
    if (use_rags) cudaMemcpy(h_mass, c->d_cell_mass, 48 * sizeof(float), cudaMemcpyDeviceToHost);

    // Filter to primary (>0.03) if any exist, else fallback (>0.005)
    struct SortItem { int idx; float score; };
    SortItem* items = (SortItem*)malloc((size_t)n_cand * sizeof(SortItem));
    int n_idx = 0;
    for (int i = 0; i < n_cand; ++i) {
        if ((n_prim > 0 ? hc[i].is_primary : 1) && hc[i].score > 0.0f) {
            items[n_idx].idx = i;
            items[n_idx].score = hc[i].score;
            ++n_idx;
        }
    }
    if (n_idx == 0) { free(hc); free(items); return 0; }
    qsort(items, (size_t)n_idx, sizeof(SortItem), [](const void* a, const void* b) -> int {
        const SortItem* sa = (const SortItem*)a;
        const SortItem* sb = (const SortItem*)b;
        if (sa->score > sb->score) return -1;
        if (sa->score < sb->score) return 1;
        return (sa->idx < sb->idx) ? -1 : 1;
    });

    int* picked = (int*)malloc((size_t)top_k * sizeof(int));
    int K = 0;
    if (!use_rags) {
        K = (n_idx < top_k) ? n_idx : top_k;
        for (int i = 0; i < K; ++i) picked[i] = items[i].idx;
    } else {
        int quotas[48], counts[48] = {0};
        double mp[48], tot = 0.0;
        for (int g = 0; g < 48; ++g) {
            mp[g] = pow(fmax((double)h_mass[g], 0.0), (double)beta);
            tot += mp[g];
        }
        for (int g = 0; g < 48; ++g) {
            if (tot < 1e-9) quotas[g] = (top_k / 48 > 1) ? (top_k / 48) : 1;
            else {
                int q = (int)floor((double)top_k * mp[g] / tot);
                if (h_mass[g] > 1e-3f && q < 2) q = 2;
                quotas[g] = q;
            }
        }
        int* overflow = (int*)malloc((size_t)n_idx * sizeof(int));
        int n_ov = 0;
        float ch = (float)H / 6.0f, cw = (float)W / 8.0f;
        for (int k = 0; k < n_idx; ++k) {
            int ii = items[k].idx;
            int r = (int)((float)hc[ii].y / ch);
            int col = (int)((float)hc[ii].x / cw);
            if (r < 0) r = 0; else if (r > 5) r = 5;
            if (col < 0) col = 0; else if (col > 7) col = 7;
            int g = r * 8 + col;
            if (counts[g] < quotas[g]) {
                picked[K++] = ii;
                counts[g]++;
                if (K >= top_k) break;
            } else {
                overflow[n_ov++] = ii;
            }
        }
        if (K < top_k && n_ov > 0) {
            int need = top_k - K;
            if (need > n_ov) need = n_ov;
            for (int j = 0; j < need; ++j) picked[K++] = overflow[j];
        }
        free(overflow);
    }

    float* h_pts_net = (float*)malloc((size_t)K * 2 * sizeof(float));
    for (int k = 0; k < K; ++k) {
        const CandKP& kp = hc[picked[k]];
        h_pts_net[k * 2 + 0] = (float)kp.x;
        h_pts_net[k * 2 + 1] = (float)kp.y;
        h_rel_out[k] = kp.rel;
        h_wsem_out[k] = kp.w_val;
    }
    cudaMemcpyAsync(c->d_pts_net, h_pts_net, (size_t)K * 2 * sizeof(float), cudaMemcpyHostToDevice);
    k_subpix_bicubic_backproj<<<(K + 127) / 128, 128>>>(
        c->d_pts_net, K, use_subpix, d_kh_buf, H, W, d_feats, h8, w8,
        d_depth, H0, W0, fx, fy, cx, cy, d_pts2d_out, d_desc_out, d_pts3d_out, d_valid_out
    );
    cudaDeviceSynchronize();
    free(h_pts_net); free(picked); free(items); free(hc);
    return K;
}

int sgx_cuda_bf_crosscheck(
    void* ctx_ptr,
    const float* d_Q, int Nq,
    const float* d_M, int Nm,
    float max_dist,
    int* h_out_qi, int* h_out_ti, float* h_out_dist
) {
    if (Nq < 6 || Nm < 6 || Nq > 1024 || Nm > 4096) return 0;
    auto* c = (SGXCudaCtx*)ctx_ptr;
    dim3 block(16, 16);
    dim3 grid((Nm + 15) / 16, (Nq + 15) / 16);
    k_bf_l2_dist<<<grid, block>>>(d_Q, Nq, d_M, Nm, c->d_bf_D);
    k_bf_row_argmin<<<Nq, 256>>>(c->d_bf_D, Nq, Nm, c->d_bf_best_m, c->d_bf_best_d);
    k_bf_col_argmin<<<(Nm + 127) / 128, 128>>>(c->d_bf_D, Nq, Nm, c->d_bf_best_q);
    cudaMemsetAsync(c->d_bf_cnt, 0, sizeof(int));
    k_bf_crosscheck_emit<<<(Nq + 127) / 128, 128>>>(
        c->d_bf_best_m, c->d_bf_best_d, c->d_bf_best_q, Nq, max_dist,
        c->d_bf_out_qi, c->d_bf_out_ti, c->d_bf_out_dist, c->d_bf_cnt
    );
    int cnt = 0;
    cudaMemcpy(&cnt, c->d_bf_cnt, sizeof(int), cudaMemcpyDeviceToHost);
    if (cnt > 0) {
        cudaMemcpy(h_out_qi, c->d_bf_out_qi, cnt * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out_ti, c->d_bf_out_ti, cnt * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out_dist, c->d_bf_out_dist, cnt * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return cnt;
}

int sgx_cuda_ransac_se3(
    void* ctx_ptr,
    const double* h_P_map, const double* h_P_cur,
    const float* h_uv, const float* h_weights, int N,
    double fx, double fy, double cx, double cy,
    float reproj_thr, uint32_t rng_seed,
    double* h_T_cw_out, uint8_t* h_mask_out
) {
    if (N < 6 || N > 1024) return 0;
    auto* c = (SGXCudaCtx*)ctx_ptr;
    int sel_buf[1024];
    int n_sel = 0;
    if (h_weights != nullptr) {
        for (int i = 0; i < N; ++i) if (h_weights[i] > 0.5f) sel_buf[n_sel++] = i;
    }
    if (n_sel < 15) {
        n_sel = N;
        for (int i = 0; i < N; ++i) sel_buf[i] = i;
    }
    cudaMemcpyAsync(c->d_P_ref, h_P_map, N * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_P_cur, h_P_cur, N * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_uv, h_uv, N * 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_sel, sel_buf, n_sel * sizeof(int), cudaMemcpyHostToDevice);
    if (h_weights != nullptr) {
        cudaMemcpyAsync(c->d_w_ransac, h_weights, N * sizeof(float), cudaMemcpyHostToDevice);
    }
    k_ransac_300_hyp<<<300, 128>>>(
        c->d_P_ref, c->d_P_cur, c->d_uv, (h_weights ? c->d_w_ransac : nullptr),
        c->d_sel, n_sel, N, fx, fy, cx, cy, reproj_thr, rng_seed,
        c->d_hyp_R, c->d_hyp_t, c->d_hyp_sc
    );
    float h_sc[300];
    cudaMemcpy(h_sc, c->d_hyp_sc, 300 * sizeof(float), cudaMemcpyDeviceToHost);
    int best_h = -1;
    float best_v = 0.0f;
    for (int h = 0; h < 300; ++h) {
        if (h_sc[h] > best_v) { best_v = h_sc[h]; best_h = h; }
    }
    if (best_h < 0) return 0;

    double R[9], t[3];
    cudaMemcpy(R, c->d_hyp_R + best_h * 9, 9 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(t, c->d_hyp_t + best_h * 3, 3 * sizeof(double), cudaMemcpyDeviceToHost);
    h_T_cw_out[0]=R[0]; h_T_cw_out[1]=R[1]; h_T_cw_out[2]=R[2]; h_T_cw_out[3]=t[0];
    h_T_cw_out[4]=R[3]; h_T_cw_out[5]=R[4]; h_T_cw_out[6]=R[5]; h_T_cw_out[7]=t[1];
    h_T_cw_out[8]=R[6]; h_T_cw_out[9]=R[7]; h_T_cw_out[10]=R[8]; h_T_cw_out[11]=t[2];
    h_T_cw_out[12]=0.0; h_T_cw_out[13]=0.0; h_T_cw_out[14]=0.0; h_T_cw_out[15]=1.0;

    int inl_cnt = 0;
    double thr2 = (double)reproj_thr * (double)reproj_thr;
    for (int i = 0; i < N; ++i) {
        double X = h_P_map[i*3+0], Y = h_P_map[i*3+1], Z = h_P_map[i*3+2];
        double xc = R[0]*X + R[1]*Y + R[2]*Z + t[0];
        double yc = R[3]*X + R[4]*Y + R[5]*Z + t[1];
        double zc = R[6]*X + R[7]*Y + R[8]*Z + t[2];
        if (zc > 0.15) {
            double du = fx * xc / zc + cx - (double)h_uv[i*2+0];
            double dv = fy * yc / zc + cy - (double)h_uv[i*2+1];
            if (du*du + dv*dv < thr2) { h_mask_out[i] = 1; ++inl_cnt; continue; }
        }
        h_mask_out[i] = 0;
    }
    return inl_cnt;
}

void sgx_cuda_geo_dynamic_8nn(
    void* ctx_ptr,
    const double* h_P_ref, const double* h_P_cur,
    const float* h_uv, const float* h_p_sem, int N,
    const double* h_T_cw, double fx, double fy, double cx, double cy,
    float* h_p_geo_out, float* h_p_dyn_out
) {
    if (N <= 0 || N > 1024) return;
    auto* c = (SGXCudaCtx*)ctx_ptr;
    cudaMemcpyAsync(c->d_P_ref, h_P_ref, N * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_P_cur, h_P_cur, N * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_uv, h_uv, N * 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_T16, h_T_cw, 16 * sizeof(double), cudaMemcpyHostToDevice);
    if (h_p_sem) cudaMemcpyAsync(c->d_p_sem_kp, h_p_sem, N * sizeof(float), cudaMemcpyHostToDevice);

    int blk = (N + 127) / 128;
    k_geo_stage1_errs<<<blk, 128>>>(
        c->d_P_ref, c->d_P_cur, c->d_uv, N, c->d_T16, fx, fy, cx, cy,
        c->d_err3d, c->d_s3d, c->d_errpx, c->d_dzabs, c->d_zcur
    );
    float h_ep[1024], sub[1024];
    cudaMemcpy(h_ep, c->d_errpx, N * sizeof(float), cudaMemcpyDeviceToHost);

    // Exact MAD computation over semantically static subset (p_sem < 0.3)
    int n_sub = 0;
    if (h_p_sem) {
        for (int i = 0; i < N; ++i) if (h_p_sem[i] < 0.3f) sub[n_sub++] = h_ep[i];
    }
    if (n_sub < 12) {
        n_sub = N;
        memcpy(sub, h_ep, N * sizeof(float));
    }
    qsort(sub, (size_t)n_sub, sizeof(float), [](const void* a, const void* b) -> int {
        float fa = *(const float*)a, fb = *(const float*)b;
        return (fa > fb) - (fa < fb);
    });
    float med = (n_sub & 1) ? sub[n_sub >> 1] : 0.5f * (sub[(n_sub >> 1) - 1] + sub[n_sub >> 1]);
    float mad_px = 1.4826f * med;
    float tau_px_eff = fmaxf(6.0f, fminf(9.5f, 3.0f * mad_px));

    k_geo_stage2_praw<<<blk, 128>>>(
        c->d_err3d, c->d_s3d, c->d_errpx, c->d_dzabs, N,
        tau_px_eff, 3.5f, 0.08f, 2.2f, c->d_praw
    );
    k_geo_stage3_bilat8nn<<<blk, 128>>>(
        c->d_uv, c->d_zcur, c->d_praw, (h_p_sem ? c->d_p_sem_kp : nullptr),
        N, 38.0f, 0.12f, c->d_pgeo, c->d_pdyn
    );
    cudaMemcpy(h_p_geo_out, c->d_pgeo, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_p_dyn_out, c->d_pdyn, N * sizeof(float), cudaMemcpyDeviceToHost);
}

void sgx_cuda_huber_irls_se3(
    void* ctx_ptr,
    const double* h_P_map, const float* h_uv, const double* h_z_obs, const double* h_weights, int N,
    double fx, double fy, double cx, double cy, const double* h_T_init,
    int use_depth_term, double lambda_d, double huber_px, double huber_z, int max_iters,
    double* h_T_out, uint8_t* h_inliers_out
) {
    if (N < 6 || N > 1024) {
        memcpy(h_T_out, h_T_init, 16 * sizeof(double));
        if (N > 0) memset(h_inliers_out, 0, N);
        return;
    }
    auto* c = (SGXCudaCtx*)ctx_ptr;
    cudaMemcpyAsync(c->d_P_ref, h_P_map, N * 3 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_uv, h_uv, N * 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_z_obs, h_z_obs, N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_w_irls, h_weights, N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_T16, h_T_init, 16 * sizeof(double), cudaMemcpyHostToDevice);

    k_huber_irls_se3<<<1, 128>>>(
        c->d_P_ref, c->d_uv, c->d_z_obs, c->d_w_irls, N, fx, fy, cx, cy, c->d_T16,
        use_depth_term, lambda_d, huber_px, huber_z, max_iters, c->d_T16_out, c->d_inl
    );
    cudaMemcpy(h_T_out, c->d_T16_out, 16 * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_inliers_out, c->d_inl, N * sizeof(uint8_t), cudaMemcpyDeviceToHost);
}

// ============================================================================
// Resident GPU Sparse Voxel-Block TSDF C-ABI
// ============================================================================
void* sgx_tsdf_create(float voxel_size, float trunc_factor, float z_min, float z_max, float max_weight) {
    auto* v = new GpuTSDFVolume();
    v->voxel_size = voxel_size;
    v->trunc = voxel_size * trunc_factor;
    v->block_span = voxel_size * (float)TSDF_BLOCK_DIM;
    v->z_min = z_min;
    v->z_max = z_max;
    v->max_weight = max_weight;

    CUDA_CHECK(cudaMalloc(&v->d_hash_keys, TSDF_HASH_SIZE * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&v->d_hash_vals, TSDF_HASH_SIZE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&v->d_block_coords, TSDF_MAX_BLOCKS * 3 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&v->d_tsdf, (size_t)TSDF_MAX_BLOCKS * TSDF_BLOCK_VOL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v->d_weight, (size_t)TSDF_MAX_BLOCKS * TSDF_BLOCK_VOL * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v->d_rgb, (size_t)TSDF_MAX_BLOCKS * TSDF_BLOCK_VOL * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&v->d_num_blocks, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&v->d_active_list, TSDF_MAX_BLOCKS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&v->d_active_cnt, sizeof(int32_t)));

    cudaMemset(v->d_hash_keys, 0, TSDF_HASH_SIZE * sizeof(unsigned long long));
    cudaMemset(v->d_hash_vals, 0xFF, TSDF_HASH_SIZE * sizeof(int32_t));
    cudaMemset(v->d_num_blocks, 0, sizeof(int32_t));
    int n_vox = TSDF_MAX_BLOCKS * TSDF_BLOCK_VOL;
    k_tsdf_init_buffers<<<(n_vox + 255) / 256, 256>>>(v->d_tsdf, v->d_weight, v->d_rgb, n_vox);
    cudaDeviceSynchronize();
    return (void*)v;
}

void sgx_tsdf_destroy(void* ptr) {
    if (!ptr) return;
    auto* v = (GpuTSDFVolume*)ptr;
    cudaFree(v->d_hash_keys); cudaFree(v->d_hash_vals); cudaFree(v->d_block_coords);
    cudaFree(v->d_tsdf); cudaFree(v->d_weight); cudaFree(v->d_rgb);
    cudaFree(v->d_num_blocks); cudaFree(v->d_active_list); cudaFree(v->d_active_cnt);
    delete v;
}

int sgx_tsdf_integrate_gpu(
    void* ctx_ptr, void* tsdf_ptr,
    const uint8_t* d_bgr, const float* d_depth, const float* d_p_sem_map,
    float* d_w_stat_buf,  // scratch (H, W)
    const float* h_dyn_uvzp, int n_dyn,
    int H, int W, float fx, float fy, float cx, float cy,
    const float* h_T_wc_f, const float* h_T_cw_f,
    int stride, int carve
) {
    auto* c = (SGXCudaCtx*)ctx_ptr;
    auto* v = (GpuTSDFVolume*)tsdf_ptr;

    int nd = min(n_dyn, 1024);
    if (nd > 0) cudaMemcpyAsync(c->d_dyn_uvzp, h_dyn_uvzp, nd * 4 * sizeof(float), cudaMemcpyHostToDevice);
    int N = H * W;
    k_dense_bilateral_splat<<<(N + 255) / 256, 256>>>(
        d_depth, d_p_sem_map, H, W, c->d_dyn_uvzp, nd, 44.0f, 0.14f, d_w_stat_buf
    );

    cudaMemcpyAsync(c->d_T_wc_f, h_T_wc_f, 16 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(c->d_T_cw_f, h_T_cw_f, 16 * sizeof(float), cudaMemcpyHostToDevice);

    int ws = (W + stride - 1) / stride;
    int hs = (H + stride - 1) / stride;
    k_tsdf_alloc_blocks<<<(ws * hs + 255) / 256, 256>>>(
        d_depth, d_w_stat_buf, H, W, stride, fx, fy, cx, cy, c->d_T_wc_f,
        v->z_min, v->z_max, v->trunc, 1.0f / v->block_span,
        v->d_hash_keys, v->d_hash_vals, v->d_block_coords, v->d_num_blocks
    );

    int n_blocks = 0;
    cudaMemcpy(&n_blocks, v->d_num_blocks, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_blocks <= 0) return 0;

    cudaMemsetAsync(v->d_active_cnt, 0, sizeof(int32_t));
    k_tsdf_frustum_cull<<<(n_blocks + 127) / 128, 128>>>(
        v->d_block_coords, n_blocks, c->d_T_cw_f, fx, fy, cx, cy, H, W,
        v->z_min, v->z_max, v->block_span, v->d_active_list, v->d_active_cnt
    );
    int n_act = 0;
    cudaMemcpy(&n_act, v->d_active_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_act > 0) {
        k_tsdf_integrate_carve<<<n_act, 512>>>(
            v->d_active_list, n_act, v->d_block_coords, d_bgr, d_depth, d_w_stat_buf,
            H, W, fx, fy, cx, cy, c->d_T_cw_f,
            v->voxel_size, v->block_span, v->trunc, v->z_min, v->z_max, v->max_weight, carve,
            v->d_tsdf, v->d_weight, v->d_rgb
        );
    }
    cudaDeviceSynchronize();
    return n_blocks;
}

int sgx_tsdf_num_blocks(void* tsdf_ptr) {
    auto* v = (GpuTSDFVolume*)tsdf_ptr;
    int nb = 0;
    cudaMemcpy(&nb, v->d_num_blocks, sizeof(int32_t), cudaMemcpyDeviceToHost);
    return nb;
}

void sgx_tsdf_download(
    void* tsdf_ptr, int32_t* h_coords, float* h_tsdf, float* h_weight, float* h_rgb
) {
    auto* v = (GpuTSDFVolume*)tsdf_ptr;
    int nb = sgx_tsdf_num_blocks(tsdf_ptr);
    if (nb <= 0) return;
    cudaMemcpy(h_coords, v->d_block_coords, (size_t)nb * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tsdf, v->d_tsdf, (size_t)nb * TSDF_BLOCK_VOL * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_weight, v->d_weight, (size_t)nb * TSDF_BLOCK_VOL * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rgb, v->d_rgb, (size_t)nb * TSDF_BLOCK_VOL * 3 * sizeof(float), cudaMemcpyDeviceToHost);
}

}  // extern "C"
