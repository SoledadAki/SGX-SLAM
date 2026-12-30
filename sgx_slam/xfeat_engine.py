"""Lightweight XFeat ONNX engine with 1D parabolic subpixel refinement and R-AGS,
plus a strictly fair ORB baseline with global binary-unpacked image descriptor for loop closure.
"""
import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None


def space_to_depth8(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    return g.reshape(h // 8, 8, w // 8, 8).transpose(1, 3, 0, 2).reshape(64, h // 8, w // 8)


def kpts_heatmap(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max(0, keepdims=True))
    s = (e / e.sum(0, keepdims=True))[:64]
    _, h, w = s.shape
    return s.reshape(8, 8, h, w).transpose(2, 0, 3, 1).reshape(h * 8, w * 8)


def _src(p, size, n):
    return p / (size - 1) * n - 0.5


def _taps(m, iy, ix):
    _, h, w = m.shape
    ok = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    v = m[:, np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
    return v * ok


def sample_bilinear(m, pts, H, W):
    _, h, w = m.shape
    x, y = _src(pts[:, 0], W, w), _src(pts[:, 1], H, h)
    x0, y0 = np.floor(x), np.floor(y)
    tx, ty = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.astype(np.int64)[:, None], y0.astype(np.int64)[:, None]
    iy = np.concatenate([y0, y0, y0 + 1, y0 + 1], 1)
    ix = np.concatenate([x0, x0 + 1, x0, x0 + 1], 1)
    wt = np.concatenate([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
    return (_taps(m, iy, ix) * wt).sum(-1).T


def _cubic(t, A=-0.75):
    def near(x):
        return ((A + 2) * x - (A + 3)) * x * x + 1

    def far(x):
        return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A

    return np.stack([far(t + 1), near(t), near(1 - t), far(2 - t)], 1)


def sample_bicubic(m, pts, H, W):
    _, h, w = m.shape
    x, y = _src(pts[:, 0], W, w), _src(pts[:, 1], H, h)
    x0, y0 = np.floor(x), np.floor(y)
    wx, wy = _cubic(x - x0), _cubic(y - y0)
    off = np.arange(-1, 3)
    ix = (x0.astype(np.int64)[:, None] + off)[:, None, :]
    iy = (y0.astype(np.int64)[:, None] + off)[:, :, None]
    n = len(pts)
    v = _taps(
        m,
        np.broadcast_to(iy, (n, 4, 4)).reshape(n, 16),
        np.broadcast_to(ix, (n, 4, 4)).reshape(n, 16),
    )
    wt = (wy[:, :, None] * wx[:, None, :]).reshape(n, 16)
    return (v * wt).sum(-1).T


def l2n(a, axis):
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-12)


def preprocess_gray(bgr: np.ndarray, W: int, H: int) -> np.ndarray:
    g = bgr.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(2)
    if g.shape != (H, W):
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    return ((g - g.mean()) / np.sqrt(g.var() + 1e-5)).astype(np.float32)


class XFeatEngine:
    """Runs XFeat ONNX backbone with independently toggleable R-AGS and 1D parabolic subpixel refinement."""

    def __init__(self, model_path: str, backend: str = "ort", threads: int = 4):
        w, h = model_path.rsplit("_", 1)[1].split(".")[0].split("x")
        self.W, self.H = int(w), int(h)
        self.backend = backend if (backend == "ort" and ort is not None) else "cv2"
        if self.backend == "ort":
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
            self.out_names = ["feats", "kpts", "heat"]
        else:
            self.net = cv2.dnn.readNetFromONNX(model_path)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            if threads > 0:
                cv2.setNumThreads(threads)

    def infer_dense(self, img_bgr: np.ndarray):
        """Return L2-normalized dense feats (64, h, w), keypoint heatmap (H, W), raw heat, reliability (H, W)."""
        g = preprocess_gray(img_bgr, self.W, self.H)
        x_in = np.ascontiguousarray(g[None, None], dtype=np.float32)
        u_in = np.ascontiguousarray(space_to_depth8(g)[None], dtype=np.float32)
        if self.backend == "ort":
            feats, logits, heat = self.sess.run(self.out_names, {"x": x_in, "u": u_in})
            feats, logits, heat = feats[0], logits[0], heat[0]
        else:
            self.net.setInput(x_in, "x")
            self.net.setInput(u_in, "u")
            f, k, h = self.net.forward(["feats", "kpts", "heat"])
            feats, logits, heat = f[0], k[0], h[0]

        feats = l2n(feats, 0)
        kh = kpts_heatmap(logits)
        rel_full = cv2.resize(heat[0], (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        rel_full = np.clip(rel_full, 0.0, 1.0)
        return feats, kh, heat, rel_full

    def extract_from_dense(
        self,
        feats: np.ndarray,
        kh: np.ndarray,
        heat: np.ndarray,
        rel_full: np.ndarray,
        orig_hw: tuple,
        top_k: int = 600,
        threshold: float = 0.03,
        static_weight_full: np.ndarray = None,
        use_rags: bool = True,
        use_subpix: bool = True,
        grid_rc: tuple = (6, 8),
        beta: float = 0.65,
        nms_k: int = 5,
    ):
        """Extract keypoints, reliability, semantic-static weights, and 64-D L2 descriptors.

        Both `use_rags` and `use_subpix` are strictly orthogonal switches for clean ablations.
        """
        orig_h, orig_w = orig_hw
        if static_weight_full is not None:
            w_net = cv2.resize(
                static_weight_full.astype(np.float32),
                (self.W, self.H),
                interpolation=cv2.INTER_AREA,
            )
            w_net = np.clip(w_net, 0.0, 1.0)
        else:
            w_net = np.ones((self.H, self.W), dtype=np.float32)

        # Modulated keypoint response map
        mod_kh = kh * w_net
        dil = cv2.dilate(mod_kh, np.ones((nms_k, nms_k), np.uint8))
        ys, xs = np.nonzero((mod_kh == dil) & (mod_kh > threshold))
        if len(xs) == 0:
            ys, xs = np.nonzero((mod_kh == dil) & (mod_kh > 0.005))
        if len(xs) == 0:
            return (
                np.zeros((0, 2), np.float32),
                np.zeros(0, np.float32),
                np.zeros(0, np.float32),
                np.zeros((0, 64), np.float32),
            )

        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        rel_vals = sample_bilinear(heat, pts, self.H, self.W)[:, 0]
        rel_vals = np.clip(rel_vals, 1e-4, 1.0)
        w_vals = w_net[ys, xs]
        scores = kh[ys, xs] * rel_vals * w_vals

        if not use_rags:
            order = np.argsort(-scores, kind="stable")[:top_k]
            sel = order[scores[order] > 0]
        else:
            # R-AGS: allocate budget across (gr, gc) grid cells proportional to static reliability mass^beta
            gr, gc = grid_rc
            ch, cw = self.H / gr, self.W / gc
            cell_mass = np.zeros((gr, gc), dtype=np.float64)
            stat_rel = w_net * rel_full
            for r in range(gr):
                r0, r1 = int(round(r * ch)), int(round((r + 1) * ch))
                for c in range(gc):
                    c0, c1 = int(round(c * cw)), int(round((c + 1) * cw))
                    cell_mass[r, c] = float(stat_rel[r0:r1, c0:c1].sum())
            mass_pow = np.power(np.maximum(cell_mass, 0.0), beta)
            total_m = mass_pow.sum()
            if total_m < 1e-9:
                quotas = np.full((gr, gc), max(1, top_k // (gr * gc)), dtype=np.int32)
            else:
                quotas = np.floor(top_k * mass_pow / total_m).astype(np.int32)
                quotas = np.where((cell_mass > 1e-3) & (quotas < 2), 2, quotas)

            cell_r = np.clip((ys / ch).astype(np.int32), 0, gr - 1)
            cell_c = np.clip((xs / cw).astype(np.int32), 0, gc - 1)
            order = np.argsort(-scores, kind="stable")
            picked = []
            counts = np.zeros((gr, gc), dtype=np.int32)
            overflow = []
            for idx in order:
                if scores[idx] <= 0:
                    break
                r, c = cell_r[idx], cell_c[idx]
                if counts[r, c] < quotas[r, c]:
                    picked.append(idx)
                    counts[r, c] += 1
                    if len(picked) >= top_k:
                        break
                else:
                    overflow.append(idx)
            if len(picked) < top_k and overflow:
                picked.extend(overflow[: top_k - len(picked)])
            sel = np.array(picked, dtype=np.int64)

        pts_sel = pts[sel]
        rel_sel = rel_vals[sel].astype(np.float32)
        w_sel = w_vals[sel].astype(np.float32)

        # Independently toggleable 1D quadratic parabolic peak refinement (strict concave-down peak check!)
        if use_subpix and len(pts_sel) > 0:
            ix = pts_sel[:, 0].astype(np.int64)
            iy = pts_sel[:, 1].astype(np.int64)
            interior = (ix > 0) & (ix < self.W - 1) & (iy > 0) & (iy < self.H - 1)
            if np.any(interior):
                ii = np.nonzero(interior)[0]
                x_i, y_i = ix[ii], iy[ii]
                c0 = kh[y_i, x_i]
                dx_num = kh[y_i, x_i - 1] - kh[y_i, x_i + 1]
                dx_den = 2.0 * (kh[y_i, x_i - 1] - 2.0 * c0 + kh[y_i, x_i + 1])
                dy_num = kh[y_i - 1, x_i] - kh[y_i + 1, x_i]
                dy_den = 2.0 * (kh[y_i - 1, x_i] - 2.0 * c0 + kh[y_i + 1, x_i])
                # Strict concave-down condition (den < -1e-6) prevents shifting toward local minima at mask edges
                valid_x = dx_den < -1e-6
                valid_y = dy_den < -1e-6
                dx = np.where(valid_x, np.clip(dx_num / np.where(valid_x, dx_den, -1.0), -0.5, 0.5), 0.0)
                dy = np.where(valid_y, np.clip(dy_num / np.where(valid_y, dy_den, -1.0), -0.5, 0.5), 0.0)
                pts_sel = pts_sel.copy()
                pts_sel[ii, 0] += dx.astype(np.float32)
                pts_sel[ii, 1] += dy.astype(np.float32)

        desc = l2n(sample_bicubic(feats, pts_sel, self.H, self.W), 1).astype(np.float32)
        pts_orig = pts_sel * np.array([orig_w / self.W, orig_h / self.H], dtype=np.float32)
        return pts_orig, rel_sel, w_sel, desc


def compute_global_descriptor(desc: np.ndarray, feature_type: str) -> np.ndarray:
    """Compute a normalized global keyframe descriptor for BOTH XFeat (64-D) and ORB (256-D unpacked)."""
    if desc is None or len(desc) == 0:
        dim = 64 if feature_type == "xfeat" else 256
        return np.zeros(dim, dtype=np.float32)
    if feature_type == "xfeat":
        g = desc.mean(axis=0).astype(np.float32)
    else:
        # Unpack 32-byte (256-bit) ORB descriptors into centered [-1, +1] float vectors and average
        bits = np.unpackbits(desc, axis=1).astype(np.float32) * 2.0 - 1.0
        g = bits.mean(axis=0)
    nrm = float(np.linalg.norm(g))
    return g / max(nrm, 1e-8)


class ORBEngine:
    """Classical OpenCV ORB baseline with identical top_k budget and global descriptor support."""

    def __init__(self, nfeatures: int = 600):
        self.orb = cv2.ORB_create(nfeatures=nfeatures)

    def detect(self, img_bgr: np.ndarray, mask: np.ndarray = None):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        kps, desc = self.orb.detectAndCompute(gray, mask)
        if not kps or desc is None:
            return (
                np.zeros((0, 2), np.float32),
                np.zeros(0, np.float32),
                np.zeros(0, np.float32),
                None,
            )
        pts = np.array([k.pt for k in kps], dtype=np.float32)
        rel = np.ones(len(kps), dtype=np.float32)
        w_stat = np.ones(len(kps), dtype=np.float32)
        return pts, rel, w_stat, desc
