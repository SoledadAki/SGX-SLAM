"""Generate all 6 publication-grade 300-DPI figures (PNG + PDF) for the SGX-SLAM paper.

Reads verified measured JSONs from results/ and published SOTA baselines from
configs/sota_baselines_verified.json.
"""
import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
VIZ_CACHE = RES_DIR / "dense_viz_cache"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SOTA_PATH = ROOT / "configs" / "sota_baselines_verified.json"

# Configure clean Chinese + Times academic typography
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "font.family": "sans-serif",
    "axes.unicode_minus": False,
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42,
})

COLORS = {
    "navy": "#1B3B6F",
    "teal": "#0F766E",
    "blue": "#2563EB",
    "orange": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
    "green": "#15803D",
    "pink": "#BE185D",
    "cyan": "#0891B2",
    "light_blue": "#EFF6FF",
    "light_teal": "#F0FDFA",
    "light_amber": "#FFFBEB",
    "light_purple": "#F5F3FF",
}


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[FIG SAVED] {FIG_DIR / stem}.png & .pdf", flush=True)


# =============================================================================
# FIG 1: SGX-SLAM v2 Complete Vector Architecture Pipeline (Zero crossing arrows!)
# =============================================================================
def plot_fig1_architecture():
    fig, ax = plt.subplots(figsize=(14.2, 6.2))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def draw_group(x, y, w, h, title, fc, ec):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.4, linestyle="--", zorder=1
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=ec, zorder=3)

    def draw_node(x, y, w, h, title, subtitle="", fc="white", ec="#334155", tc="#0F172A", lw=1.2):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=8.6, fontweight="bold", color=tc, zorder=3)
            ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                    fontsize=7.6, color="#334155", zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=8.6, fontweight="bold", color=tc, zorder=3)

    def arrow(p1, p2, color="#334155", rad=0.0, ls="-", label="", lpos=(0, 0), lha="center"):
        a = FancyArrowPatch(
            p1, p2, arrowstyle="-|>,head_length=5.5,head_width=3.2",
            connectionstyle=f"arc3,rad={rad}", color=color, linewidth=1.25, linestyle=ls, zorder=4
        )
        ax.add_patch(a)
        if label:
            ax.text(lpos[0], lpos[1], label, ha=lha, va="center", fontsize=7.6,
                    color=color, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=5)

    # Input Column (x=0.12..1.65)
    draw_node(0.12, 4.10, 1.50, 0.95, "RGB-D 输入帧", r"$I_t,\; D_t$ ($640{\times}480$)", fc="#F8FAFC", ec=COLORS["navy"])
    draw_node(0.12, 2.35, 1.50, 0.95, "YOLOv8n 检测", "人像候选框 $\\{B_m, c_m\\}$", fc="#FEF2F2", ec=COLORS["red"], tc="#991B1B")

    # Stage I: Modulated Feature Front-End (x=2.20..5.25)
    draw_group(2.20, 1.45, 3.05, 4.50, "模块 I：语义调制学习型特征前端", COLORS["light_blue"], COLORS["blue"])
    draw_node(2.36, 4.45, 2.73, 0.92, "深度分层 Sigmoid 语义场", r"$p_{\mathrm{sem}} = c_m\,\sigma((z_{\mathrm{fg}}+\Delta z - D)/\tau_z)$", ec=COLORS["blue"])
    draw_node(2.36, 3.15, 2.73, 0.92, "XFeat 轻量化主干推理", r"特征图 $F_t$、热力图 $H_t$、可靠性 $R_t$", ec=COLORS["blue"])
    draw_node(2.36, 1.75, 2.73, 1.02, "1D 抛物线亚像素 + $6{\\times}8$ R-AGS", r"配额 $K_g \propto M_g^\beta$，保留背景抑制聚团", ec=COLORS["blue"])

    # Stage II: Geometric Dynamic Field & Tracking (x=6.05..9.80)
    draw_group(6.05, 1.45, 3.75, 4.50, "模块 II：双线索动态场与解析 $\\mathrm{SE}(3)$ 跟踪", COLORS["light_amber"], COLORS["orange"])
    draw_node(6.22, 4.45, 3.41, 0.92, "局部静态地图匹配与双假设初值", r"EPnP-RANSAC vs 恒速先验 + 遮挡重定位", ec=COLORS["orange"])
    draw_node(6.22, 3.10, 3.41, 0.98, "耦合 3D-2D 几何场 + 8-NN 双边扩散", r"$p_{\mathrm{geo}}$ + Noisy-OR: $p_{\mathrm{dyn}} = 1{-}(1{-}p_{\mathrm{sem}})(1{-}p_{\mathrm{geo}})$", ec=COLORS["orange"])
    draw_node(6.22, 1.70, 3.41, 1.05, "不确定度加权解析 Huber-IRLS", r"$w_i = r_i(1{-}p_{\mathrm{dyn},i})^2/(1{+}0.06z_i^2)$" + "\n" + r"$\sum w_i[\rho_{\mathrm{H}}(\|\mathbf{r}_{uv}\|_2) + \lambda_d^2\rho_{\mathrm{H}}(r_z)]$", ec=COLORS["orange"])

    # Stage III: Dense TSDF Mapping + Global Loop PGO (x=10.35..14.08)
    draw_group(10.35, 1.45, 3.73, 4.50, "模块 III：稠密 TSDF 建图与全局闭环优化", COLORS["light_teal"], COLORS["teal"])
    draw_node(10.52, 4.45, 3.39, 0.92, "动态感知关键帧门控", r"静态点入图 ($p_{\mathrm{dyn}}<0.30$) + 双边致密传播", ec=COLORS["teal"])
    draw_node(10.52, 3.10, 3.39, 0.98, "动态加权稀疏体素块 TSDF 建图", r"$8^3$ 体素哈希 + 自由空间雕刻 $\rightarrow$ 静态三维网格", ec=COLORS["teal"])
    draw_node(10.52, 1.70, 3.39, 1.05, "全局外观闭环检测与 $\\mathrm{SE}(3)$ PGO", r"一阶伴随雅可比稀疏求解 + 关键帧间平滑插值", ec=COLORS["teal"])

    # Bottom Clean Feedback & Output Banner (y=0.22..0.98 — ZERO arrow crossing!)
    draw_node(6.05, 0.22, 3.75, 0.74, "滑动局部静态路标地图（最近 4 + 共视 8 关键帧）", "动态路标剔除与闭环后位姿同步更新", fc="#F0FDF4", ec=COLORS["green"], tc="#14532D")
    draw_node(10.35, 0.22, 3.73, 0.74, "系统输出：6-DoF 相机轨迹 + 无重影静态稠密网格", "兼容桌面 CPU 与 Jetson Orin NX 边缘平台", fc="#EEF2FF", ec=COLORS["navy"], tc=COLORS["navy"])

    # Clean orthogonal / smooth arrows (ZERO box crossing or label overlap!)
    arrow((0.87, 4.10), (0.87, 3.30), color=COLORS["red"])
    arrow((1.62, 4.82), (2.36, 4.82), color=COLORS["navy"], label=r"$D_t$", lpos=(1.92, 5.02))
    arrow((1.62, 4.42), (2.36, 3.65), color=COLORS["navy"], label=r"$I_t$", lpos=(1.88, 3.85))
    arrow((1.62, 2.82), (2.36, 4.55), color=COLORS["red"], rad=-0.10)

    arrow((3.72, 4.45), (3.72, 4.07), color=COLORS["blue"])
    arrow((3.72, 3.15), (3.72, 2.77), color=COLORS["blue"])
    # Module I -> Module II cleanly routed in the middle gap (x=5.25..6.05)
    arrow((5.09, 2.25), (6.22, 4.70), color=COLORS["blue"], rad=-0.06, label="600 亚像素点\n+$p_{\\mathrm{sem}}$", lpos=(5.65, 3.35))

    arrow((7.92, 4.45), (7.92, 4.08), color=COLORS["orange"])
    arrow((7.92, 3.10), (7.92, 2.75), color=COLORS["orange"])

    arrow((9.63, 2.25), (10.52, 4.82), color=COLORS["teal"], rad=-0.06, label=r"$\mathbf{T}_{wc}, p_{\mathrm{dyn}}$", lpos=(10.08, 3.75))
    arrow((12.21, 4.45), (12.21, 4.08), color=COLORS["teal"])
    arrow((12.21, 3.10), (12.21, 2.75), color=COLORS["teal"])

    # Clean bottom routing (strictly outside all module boxes!)
    arrow((12.21, 1.70), (12.21, 0.96), color=COLORS["navy"])
    arrow((10.52, 2.02), (9.80, 0.62), color=COLORS["green"], rad=0.14, ls="--", label="闭环修正", lpos=(10.08, 1.15))
    arrow((7.92, 0.96), (7.92, 1.45), color=COLORS["green"], ls="--")
    # Route local map feedback strictly along x=5.82 (clear of the blue arrow label at x=5.65!)
    ax.plot([6.05, 5.86, 5.86, 6.22], [0.59, 0.59, 5.10, 5.10], color=COLORS["green"], lw=1.2, ls="--", zorder=2)
    arrow((5.92, 5.10), (6.22, 5.10), color=COLORS["green"], ls="--")
    ax.text(5.78, 0.88, "静态路标反馈", fontsize=7.3, color=COLORS["green"], ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.9))

    save_fig(fig, "fig1_sgx_architecture")


# =============================================================================
# FIG 2: Honest Live-Tracker Continuous Dynamic Field Across All 3 Datasets
# =============================================================================
def plot_fig2_qualitative_dynamic_field():
    specs = [
        ("tum_walking_xyz", "TUM walking/xyz (第 120 帧：双人穿行)"),
        ("bonn_moving_box", "Bonn moving_no_box (第 360 帧：搬运非语义纸箱)"),
        ("wild_umbrella", "Wild-SLAM Mocap umbrella (第 247 帧：挥动展开雨伞)"),
    ]
    avail = [(k, lbl) for k, lbl in specs if (VIZ_CACHE / f"{k}_live_qual.npz").exists()]
    if not avail:
        print("[SKIP fig2] live_qual npz files not generated yet!", flush=True)
        return

    nrows = len(avail)
    fig = plt.figure(figsize=(13.6, 3.10 * nrows + 0.75))
    gs = GridSpec(nrows + 1, 3, figure=fig, height_ratios=[1.0] * nrows + [0.06], wspace=0.09, hspace=0.16)

    cmap_prob = plt.cm.inferno
    cmap_stat = plt.cm.RdYlGn
    sc_last = None

    for ri, (key, row_title) in enumerate(avail):
        d = np.load(VIZ_CACHE / f"{key}_live_qual.npz")
        rgb = d["rgb_bgr"][:, :, ::-1].copy()
        boxes = d["boxes"]
        p_dense = d["p_dense"]
        pts_2d = d["pts_2d"]
        p_dyn_kp = d["p_dyn_kp"]
        stat_w = np.clip((1.0 - p_dyn_kp) ** 2, 0.0, 1.0)

        # Col 0: Input RGB + YOLO boxes
        ax0 = fig.add_subplot(gs[ri, 0])
        ax0.imshow(rgb)
        for b in boxes:
            x1, y1, x2, y2, sc = b
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, lw=1.6, ec="#EF4444", fc="none")
            ax0.add_patch(rect)
            ax0.text(x1 + 3, max(12, y1 - 4), f"person {sc:.2f}", color="white", fontsize=6.8,
                     bbox=dict(fc="#DC2626", ec="none", pad=1.0, alpha=0.85))
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(row_title.split(" (")[0], fontsize=9.0, fontweight="bold", color=COLORS["navy"])
        if ri == 0:
            ax0.set_title("(a) 输入 RGB 与 YOLOv8n 检测框", fontsize=9.5, fontweight="bold")

        # Col 1: Continuous Dense Dynamic Field p_dyn(u, v) overlay
        ax1 = fig.add_subplot(gs[ri, 1])
        ax1.imshow(rgb)
        ax1.imshow(p_dense, cmap=cmap_prob, vmin=0.0, vmax=1.0, alpha=np.clip(p_dense * 0.78, 0.0, 0.78))
        ax1.set_xticks([]); ax1.set_yticks([])
        if ri == 0:
            ax1.set_title(r"(b) 融合连续动态概率场 $p_{\mathrm{dyn}}(u,v)\in[0,1]$", fontsize=9.5, fontweight="bold")

        # Col 2: Live R-AGS Keypoints colored by continuous static weight (1 - p_dyn)^2
        ax2 = fig.add_subplot(gs[ri, 2])
        ax2.imshow(rgb, alpha=0.82)
        order = np.argsort(-stat_w)
        sc_last = ax2.scatter(
            pts_2d[order, 0], pts_2d[order, 1], c=stat_w[order], cmap=cmap_stat,
            vmin=0.0, vmax=1.0, s=11, edgecolors="black", linewidths=0.25, alpha=0.92
        )
        n_stat = int((p_dyn_kp < 0.30).sum())
        n_dyn = int((p_dyn_kp >= 0.50).sum())
        ax2.text(
            0.02, 0.04, f"静态点:{n_stat}  降权点:{n_dyn}",
            transform=ax2.transAxes, fontsize=7.6, color="white", fontweight="bold",
            bbox=dict(fc="#0F172A", ec="none", alpha=0.78, pad=2.0),
        )
        ax2.set_xticks([]); ax2.set_yticks([])
        if ri == 0:
            ax2.set_title(r"(c) 在线跟踪点连续静态权重 $(1-p_{\mathrm{dyn}})^2$", fontsize=9.5, fontweight="bold")

    # Shared horizontal colorbars cleanly positioned beneath Columns (b) and (c)
    ax_blank = fig.add_subplot(gs[nrows, 0]); ax_blank.axis("off")
    cax_b = fig.add_subplot(gs[nrows, 1])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap_prob, norm=matplotlib.colors.Normalize(0, 1)), cax=cax_b, orientation="horizontal")
    cb1.set_label(r"像素级融合动态概率 $p_{\mathrm{dyn}}(u,v)$", fontsize=8.5)
    cb1.ax.tick_params(labelsize=7.5)

    cax_c = fig.add_subplot(gs[nrows, 2])
    cb2 = fig.colorbar(sc_last, cax=cax_c, orientation="horizontal")
    cb2.set_label(r"特征点连续静态置信权重 $(1-p_{\mathrm{dyn},i})^2$", fontsize=8.5)
    cb2.ax.tick_params(labelsize=7.5)

    save_fig(fig, "fig3_qualitative_dynamic_field")


# =============================================================================
# FIG 3: Dense 3D TSDF Static Mapping Showcase Across ALL 3 Benchmarks
# =============================================================================
def plot_fig3_dense_tsdf_mapping():
    specs = [
        ("tum_walking_xyz", "TUM\nwalking/xyz"),
        ("bonn_moving_box", "Bonn\nmoving_no_box"),
        ("bonn_crowd", "Bonn\ncrowd"),
        ("wild_umbrella", "Wild-SLAM\numbrella"),
    ]
    avail = [(k, lbl) for k, lbl in specs if (VIZ_CACHE / f"{k}_sgx_front.png").exists()]
    if not avail:
        print("[SKIP fig3] dense TSDF renders not generated yet!", flush=True)
        return

    nrows = len(avail)
    fig, axes = plt.subplots(nrows, 4, figsize=(14.4, 2.75 * nrows), gridspec_kw={"wspace": 0.04, "hspace": 0.14})
    if nrows == 1:
        axes = axes[None, :]

    col_titles = [
        "(a) 动态场景输入帧 (RGB)",
        "(b) 未加权稠密 TSDF（存在动态重影）",
        "(c) 本文动态加权稠密 TSDF（正视图）",
        "(d) 本文静态三维网格（斜 3/4 视角）",
    ]

    for ri, (key, lbl) in enumerate(avail):
        imgs = [
            plt.imread(str(VIZ_CACHE / f"{key}_input.png")),
            plt.imread(str(VIZ_CACHE / f"{key}_naive_tsdf.png")),
            plt.imread(str(VIZ_CACHE / f"{key}_sgx_front.png")),
            plt.imread(str(VIZ_CACHE / f"{key}_sgx_oblique.png")),
        ]
        for ci, im in enumerate(imgs):
            ax = axes[ri, ci]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.8)
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=9.2, fontweight="bold", pad=5)
            if ci == 0:
                ax.set_ylabel(lbl, fontsize=9.0, fontweight="bold", color=COLORS["navy"])

    save_fig(fig, "fig4_dense_tsdf_mapping")


# =============================================================================
# FIG 4: Equal-Aspect SE(3)-Aligned Trajectories Across ALL 3 Benchmarks
# =============================================================================
def plot_fig4_trajectories():
    tum = json.loads((RES_DIR / "bench_tum6.json").read_text(encoding="utf-8")) if (RES_DIR / "bench_tum6.json").exists() else {}
    bonn = json.loads((RES_DIR / "bench_bonn8.json").read_text(encoding="utf-8")) if (RES_DIR / "bench_bonn8.json").exists() else {}
    wild = json.loads((RES_DIR / "bench_wild10.json").read_text(encoding="utf-8")) if (RES_DIR / "bench_wild10.json").exists() else {}

    panels = [
        (tum, "rgbd_dataset_freiburg3_walking_xyz", "(a) TUM walking/xyz", (0, 1, "$X$ (m)", "$Y$ (m)")),
        (tum, "rgbd_dataset_freiburg3_walking_rpy", "(b) TUM walking/rpy", (0, 1, "$X$ (m)", "$Y$ (m)")),
        (bonn, "rgbd_bonn_crowd", "(c) Bonn crowd", (0, 1, "$X$ (m)", "$Y$ (m)")),
        (bonn, "rgbd_bonn_moving_nonobstructing_box2", "(d) Bonn moving_no_box2", (0, 1, "$X$ (m)", "$Y$ (m)")),
        (wild, "umbrella", "(e) Wild-SLAM umbrella", (0, 2, "$X$ (m)", "$Z$ (m)")),
        (wild, "table_tracking1", "(f) Wild-SLAM table_tracking1", (0, 2, "$X$ (m)", "$Z$ (m)")),
    ]
    panels = [(src, sk, title, ax_spec) for src, sk, title, ax_spec in panels if sk in src]
    if not panels:
        print("[SKIP fig4] benchmark JSONs not ready yet!", flush=True)
        return

    ncols = 3
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.6, 4.1 * nrows))
    axes = np.atleast_2d(axes)

    styles = [
        ("ORB-Base", COLORS["red"], ":", 1.35, "ORB-Base"),
        ("XFeat-Naive", COLORS["orange"], "--", 1.35, "XFeat-Naive"),
        ("SGX w/o Geo", COLORS["purple"], "-.", 1.45, "SGX w/o Geo"),
        ("SGX-SLAM (Full)", COLORS["teal"], "-", 2.1, "SGX-SLAM (Full)"),
    ]

    legend_handles = []
    for idx, (src, sk, title, (c0, c1, xl, yl)) in enumerate(panels):
        ax = axes[idx // ncols, idx % ncols]
        vdict = src[sk]["variants"]
        full_v = vdict.get("SGX-SLAM (Full)", {})
        gt_s = full_v.get("series_seed0")
        if gt_s and "gt_xyz" in gt_s:
            gt = np.array(gt_s["gt_xyz"])
            h_gt, = ax.plot(gt[:, c0], gt[:, c1], color="#111827", lw=2.0, ls="-", label="Ground Truth", zorder=5)
            if idx == 0:
                legend_handles.append(h_gt)
            x0, x1 = gt[:, c0].min(), gt[:, c0].max()
            y0, y1 = gt[:, c1].min(), gt[:, c1].max()
            span = max(x1 - x0, y1 - y0, 0.35)
            pad = 0.28 * span
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            half = 0.5 * span + pad

            for vkey, col, ls, lw, vlbl in styles:
                if vkey in vdict and vdict[vkey].get("series_seed0"):
                    xyz = np.array(vdict[vkey]["series_seed0"]["aligned_xyz"])
                    h, = ax.plot(xyz[:, c0], xyz[:, c1], color=col, ls=ls, lw=lw, label=vlbl, alpha=0.92, zorder=6 if vkey == "SGX-SLAM (Full)" else 3)
                    if idx == 0:
                        legend_handles.append(h)

            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(cx - half, cx + half)
            ax.set_ylim(cy - half, cy + half)
        ate_f = full_v.get("ate_pgo_median", 0.0) * 100.0
        ate_o = vdict.get("ORB-Base", {}).get("ate_pgo_median", 0.0) * 100.0
        ax.set_title(f"{title}\nFull: {ate_f:.2f} cm  |  ORB: {ate_o:.2f} cm", fontsize=9.2, fontweight="bold", pad=6)
        ax.set_xlabel(xl, fontsize=8.5)
        ax.set_ylabel(yl, fontsize=8.5)
        ax.grid(True, linestyle=":", alpha=0.45)

    for j in range(len(panels), nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")

    fig.legend(
        handles=legend_handles, loc="upper center", ncol=5, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, 1.01), fontsize=9.2
    )
    plt.subplots_adjust(hspace=0.40, wspace=0.28, top=0.90)
    save_fig(fig, "fig2_trajectories_3datasets")


# =============================================================================
# FIG 5: Strict 10-Variant Orthogonal Ablation + All 24 Bonn Dynamic Sequences
# =============================================================================
def plot_fig5_ablation_and_bonn24():
    tum = json.loads((RES_DIR / "bench_tum6.json").read_text(encoding="utf-8")) if (RES_DIR / "bench_tum6.json").exists() else {}
    bonn8 = json.loads((RES_DIR / "bench_bonn8.json").read_text(encoding="utf-8")) if (RES_DIR / "bench_bonn8.json").exists() else {}
    bonn24 = json.loads((RES_DIR / "bench_bonn24.json").read_text(encoding="utf-8")) if (RES_DIR / "bench_bonn24.json").exists() else {}
    sota = json.loads(SOTA_PATH.read_text(encoding="utf-8"))

    if not tum or not bonn8:
        print("[SKIP fig5] tum6 or bonn8 JSON missing!", flush=True)
        return

    fig = plt.figure(figsize=(14.0, 8.6))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.15], hspace=0.52)

    # Panel (a): Orthogonal 10-variant ablation across TUM-6 Mean & Bonn-8 Mean
    ax1 = fig.add_subplot(gs[0, 0])
    v_order = [
        "ORB-Base", "XFeat-Naive", "XFeat+YOLO-Box",
        "SGX w/o Geo", "SGX w/o R-AGS", "SGX w/o Subpix",
        "SGX w/o Info-W", "SGX w/o Depth", "SGX w/o PGO", "SGX-SLAM (Full)"
    ]
    v_short = [
        "ORB-\nBase", "XFeat-\nNaive", "YOLO-\nHardBox",
        "w/o\nGeo", "w/o\nR-AGS", "w/o\nSubpix",
        "w/o\nInfo-W", "w/o\nDepth", "w/o\nPGO", "SGX-SLAM\n(Full)"
    ]
    tum_means = [np.mean([tum[s]["variants"][v]["ate_pgo_median"] * 100.0 for s in tum if v in tum[s]["variants"]]) for v in v_order]
    bonn_means = [np.mean([bonn8[s]["variants"][v]["ate_pgo_median"] * 100.0 for s in bonn8 if v in bonn8[s]["variants"]]) for v in v_order]

    x = np.arange(len(v_order))
    w = 0.36
    b1 = ax1.bar(x - w / 2, tum_means, width=w, color=COLORS["blue"], alpha=0.88, label="TUM RGB-D 6 序列均值 ATE (cm)")
    b2 = ax1.bar(x + w / 2, bonn_means, width=w, color=COLORS["teal"], alpha=0.88, label="Bonn Core 8 序列均值 ATE (cm)")
    # Highlight SGX-SLAM (Full) with subtle gold border
    b1[-1].set_edgecolor("#111827"); b1[-1].set_linewidth(1.4)
    b2[-1].set_edgecolor("#111827"); b2[-1].set_linewidth(1.4)

    ymax1 = max(max(tum_means), max(bonn_means)) * 1.18
    ax1.set_ylim(0, ymax1)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + ymax1 * 0.015, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E293B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(v_short, fontsize=8.3)
    ax1.set_ylabel("均值 ATE RMSE (cm) $\\downarrow$")
    ax1.set_title("(a) 严格正交 10 变体消融实验：TUM-6 与 Bonn Core-8 多随机种子中位数均值对比", fontsize=10.0, fontweight="bold", pad=30)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel (b): All 24 Bonn Dynamic Sequences vs ReFusion & DynaSLAM (N+G)
    ax2 = fig.add_subplot(gs[1, 0])
    b24_ref = {k: v for k, v in sota["bonn24_m"].items() if not k.startswith("_")}
    seq_keys = list(b24_ref.keys())
    short_names = [
        s.replace("rgbd_bonn_", "")
         .replace("nonobstructing_box", "no_box")
         .replace("obstructing_box", "o_box")
         .replace("balloon_tracking", "bal_trk")
         .replace("person_tracking", "per_trk")
         .replace("kidnapping_box", "kidnap")
         .replace("synchronous", "sync")
        for s in seq_keys
    ]
    ref_vals = [b24_ref[s]["ReFusion"] * 100.0 for s in seq_keys]
    dyna_vals = [b24_ref[s]["DynaSLAM_NG"] * 100.0 for s in seq_keys]
    sgx_vals = []
    for s in seq_keys:
        if s in bonn24 and "SGX-SLAM (Full)" in bonn24[s]["variants"]:
            sgx_vals.append(bonn24[s]["variants"]["SGX-SLAM (Full)"]["ate_pgo_median"] * 100.0)
        elif s in bonn8 and "SGX-SLAM (Full)" in bonn8[s]["variants"]:
            sgx_vals.append(bonn8[s]["variants"]["SGX-SLAM (Full)"]["ate_pgo_median"] * 100.0)
        else:
            sgx_vals.append(np.nan)

    xb = np.arange(len(seq_keys))
    wb = 0.27
    ax2.bar(xb - wb, ref_vals, width=wb, color="#94A3B8", label="ReFusion (IROS 2019, GPU TSDF)")
    ax2.bar(xb, dyna_vals, width=wb, color=COLORS["orange"], alpha=0.88, label="DynaSLAM (N+G) (RA-L 2018, Mask R-CNN)")
    ax2.bar(xb + wb, np.nan_to_num(sgx_vals, nan=0.0), width=wb, color=COLORS["teal"], label="SGX-SLAM (Full, 本文轻量 CPU)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(short_names, rotation=38, ha="right", fontsize=7.6)
    ax2.set_ylabel("ATE RMSE (cm) $\\downarrow$")
    ax2.set_ylim(0, min(68.0, max(max(ref_vals), max(dyna_vals), np.nanmax(sgx_vals) if not np.all(np.isnan(sgx_vals)) else 40.0) * 1.12))
    ax2.set_title("(b) Bonn RGB-D Dynamic 全部 24 条动态序列全量定位误差对比", fontsize=10.0, fontweight="bold", pad=32)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.135), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    save_fig(fig, "fig5_ablation_and_bonn24")


# =============================================================================
# FIG 6: Complete End-to-End Runtime (CPU vs CUDA) + Same-Hardware Jetson Pareto
# =============================================================================
def plot_fig6_runtime_and_pareto():
    pc_p = RES_DIR / "pc_e2e_v2_profile.json"
    jt_p = RES_DIR / "jetson_e2e_v2_profile.json"
    jc_p = RES_DIR / "jetson_cuda_v3_profile.json"
    gb1_p = RES_DIR / "jetson_gpu_baselines_batch1.json"
    gb2_p = RES_DIR / "jetson_gpu_baselines_batch2.json"
    bonn8_p = RES_DIR / "bench_bonn8.json"
    if not (pc_p.exists() and jt_p.exists() and jc_p.exists() and gb1_p.exists() and gb2_p.exists() and bonn8_p.exists()):
        print("[SKIP fig6] required JSON missing!", flush=True)
        return

    pc = json.loads(pc_p.read_text(encoding="utf-8"))
    jt = json.loads(jt_p.read_text(encoding="utf-8"))
    jc = json.loads(jc_p.read_text(encoding="utf-8"))
    gb1 = json.loads(gb1_p.read_text(encoding="utf-8"))
    gb2 = json.loads(gb2_p.read_text(encoding="utf-8"))
    bonn8 = json.loads(bonn8_p.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={"width_ratios": [1.14, 1.06], "wspace": 0.25})

    # Panel (a): Honest Stacked Horizontal Bar of ALL 7 stages @ 640x480 (Python vs Native CUDA sm_87)
    def extract_py_stages(prof_obj, yolo_ms):
        x_dnn = prof_obj["xfeat_dnn_ms"]
        x_post = prof_obj["xfeat_post_rags_subpix_ms"]
        t_feat_extra = max(0.0, prof_obj["t_feat_ms"] - x_dnn - x_post)
        t_dyn = prof_obj["t_dyn_match_pnp_ms"]
        t_trk = prof_obj["t_track_irls_ms"]
        t_map = prof_obj["t_map_amortized_ms"]
        t_loop_all = max(prof_obj["t_loop_pgo_amortized_ms"], prof_obj["slam_total_no_yolo_ms"] - (x_dnn + x_post + t_feat_extra + t_dyn + t_trk + t_map))
        return [yolo_ms, x_dnn, x_post + t_feat_extra, t_dyn, t_trk, t_map, t_loop_all]

    def extract_cuda_stages(m_obj, hide_yolo=False):
        yo = 0.0 if hide_yolo else m_obj["t_yolo_ms"]
        xf = m_obj["t_xfeat_ms"]
        ps = m_obj["t_post_sem_ms"]
        dm = m_obj["t_dyn_match_ms"]
        tr = m_obj["t_track_ms"]
        mp = m_obj["t_map_ms"]
        tot_target = m_obj["slam_no_yolo_ms"] if hide_yolo else m_obj["wall_ms_per_frame"]
        lp_up = max(0.0, tot_target - (yo + xf + ps + dm + tr + mp))
        return [yo, xf, ps, dm, tr, mp, lp_up]

    m_epnp = jc["modes"]["cuda_dense_epnp"]
    m_ransac = jc["modes"]["cuda_dense_ransac"]

    configs = [
        ("桌面 CPU 4T\n(Python 稠密+闭环)", extract_py_stages(pc["slam_4t_dense"], pc["yolo_cpu_4t_ms"][0])),
        ("Jetson Orin NX\n(Python+GPU YOLO 稠密)", extract_py_stages(jt["slam_cpu_4t_dense"], jt["yolo_cuda_gpu"]["mean_ms"])),
        ("Jetson SGX-CUDA\n(EPnP 稠密+闭环, 串行)", extract_cuda_stages(m_epnp, hide_yolo=False)),
        ("Jetson SGX-CUDA\n(CUDA-RANSAC 稠密, 串行)", extract_cuda_stages(m_ransac, hide_yolo=False)),
        ("Jetson SGX-CUDA\n(不含检测纯 SLAM*)", extract_cuda_stages(m_ransac, hide_yolo=True)),
    ]
    stage_names = [
        "YOLOv8n 检测", "XFeat 推理", "R-AGS+亚像素+语义场",
        "动态场+匹配+RANSAC", "Huber-IRLS 跟踪", "稠密 TSDF 建图", "闭环+PGO+传输调度"
    ]
    stage_cols = ["#EF4444", "#2563EB", "#60A5FA", "#F59E0B", "#8B5CF6", "#0D9488", "#1E293B"]

    y_pos = np.arange(len(configs))[::-1]
    lefts = np.zeros(len(configs))
    for si, (sname, scol) in enumerate(zip(stage_names, stage_cols)):
        vals = np.array([c[1][si] for c in configs])
        bars = ax1.barh(y_pos, vals, left=lefts, height=0.56, color=scol, label=sname, edgecolor="white", linewidth=0.5)
        # Hatch the last bar (pure CUDA-SLAM w/o detector theoretical bound) to visually distinguish it
        bars[-1].set_hatch("///")
        bars[-1].set_alpha(0.75)
        lefts += vals

    max_ms = float(lefts.max())
    ax1.set_xlim(0, max_ms * 1.36)
    ax1.set_ylim(-0.62, len(configs) - 0.15)
    ax1.axvline(33.33, color="#16A34A", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax1.text(35.8, len(configs) - 0.30, "30 Hz 实时线 (33.3 ms)", fontsize=7.4, color="#15803D", fontweight="bold", va="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#86EFAC", lw=0.6, alpha=0.92))
    for idx_b, (yi, tot) in enumerate(zip(y_pos, lefts)):
        fps = 1000.0 / max(tot, 1e-3)
        is_serial_rt = (idx_b == 3)
        lbl = f"{tot:.1f} ms ({fps:.1f} FPS*)" if idx_b == 4 else f"{tot:.1f} ms ({fps:.1f} FPS)"
        tx = tot + max_ms * (0.025 if is_serial_rt else 0.015)
        ax1.text(tx, yi, lbl,
                 va="center", ha="left", fontsize=8.0,
                 fontweight="bold" if is_serial_rt else "normal",
                 color="#0F766E" if is_serial_rt else ("#475569" if idx_b == 4 else "#0F172A"),
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.86) if idx_b in (3, 4) else None,
                 zorder=6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([c[0] for c in configs], fontsize=8.0)
    ax1.set_xlabel("完整端到端单帧平均耗时 (ms, 640×480，含建图与闭环) $\\downarrow$")
    ax1.set_title("(a) Python 原型 vs 原生 CUDA+TRT 端到端耗时拆解（400 帧）", fontsize=9.6, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=4, fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax1.grid(axis="x", linestyle=":", alpha=0.45)

    # Panel (b): Same-Hardware Jetson Orin NX 16GB (25W) Measured Speed vs Bonn Core-8 ATE RMSE
    sgx_b8_cm = float(np.mean([bonn8[s]["variants"]["SGX-SLAM (Full)"]["ate_pgo_median"] * 100.0 for s in bonn8]))
    jt_py_fps = 1000.0 / (jt["slam_cpu_4t_dense"]["slam_total_no_yolo_ms"] + jt["yolo_cuda_gpu"]["mean_ms"])
    ref_1cm_fps = gb1["refusion_cuda"]["voxel_0.01m"]["fps"]
    ref_3cm_fps = gb1["refusion_cuda"]["voxel_0.03m"]["fps"]
    nice_fps = gb1["nice_slam_cuda"]["fps"]
    dyna_fps = gb1["dynaslam_maskrcnn_cuda"]["standard_800x1066_fp16_amp"]["fps_seg_only"]
    wgs_fps = gb2["wildgs_slam_cuda"]["fps_online_upper_bound"]
    rodyn_fps = gb2["rodyn_slam_cuda"]["fps"]
    # Conservative 5-frame KF amortization (10 steps / 5 frames = 2 steps/frame = 251.06 ms -> 3.98 FPS upper bound)
    ddn_fps = 1000.0 / (gb2["ddn_slam_ngp_core_cuda"]["ngp_262k_step_ms"] * 2.0)

    pts = [
        ("NICE-SLAM\n(0.004 FPS)", nice_fps, 25.48, "#64748B", "D", (14, -4)),
        ("WildGS-SLAM*\n(≤0.15 FPS)", wgs_fps, 2.31, COLORS["purple"], "s", (-88, 12)),
        ("RoDyn-SLAM*†\n(≤0.35 FPS)", rodyn_fps, 12.00, "#7C3AED", "s", (-88, 22)),
        ("DynaSLAM 分割核*\n(≤2.63 FPS)", dyna_fps, 6.45, COLORS["orange"], "^", (-96, 16)),
        ("DDN-SLAM 建图核*\n(≤3.98 FPS)", ddn_fps, 2.91, COLORS["blue"], "s", (-76, -24)),
        ("ReFusion 1cm / 3cm\n(2.43 / 4.90 FPS)", ref_3cm_fps, 22.38, "#475569", "o", (-68, -28)),
        ("SGX-SLAM Python\n(6.1 FPS 串行)", jt_py_fps, sgx_b8_cm, "#0284C7", "o", (-54, 48)),
        ("SGX-SLAM-CUDA EPnP\n(20.5 FPS 串行)", m_epnp["fps_serial"], sgx_b8_cm, "#0891B2", "P", (-28, -52)),
        ("SGX-SLAM-CUDA 全 CUDA\n(31.4 FPS 完整串行)", m_ransac["fps_serial"], sgx_b8_cm, COLORS["teal"], "*", (-86, 86)),
    ]

    # Also plot ReFusion 1cm dot linked cleanly to 3cm
    ax2.scatter([ref_1cm_fps], [22.38], s=55, color="#94A3B8", marker="o", edgecolors="#111827", linewidths=0.7, zorder=4)
    ax2.plot([ref_1cm_fps, ref_3cm_fps], [22.38, 22.38], color="#94A3B8", lw=1.2, ls="-", zorder=3)

    ax2.axvline(30.0, color="#16A34A", ls="--", lw=1.3, alpha=0.85, zorder=2)
    ax2.text(26.5, 28.0, "30 Hz 实时线", fontsize=7.6, color="#15803D", fontweight="bold", va="top", ha="right")

    for name, fps, ate, col, mk, offset in pts:
        sz = 200 if mk == "*" else (95 if mk == "P" else 75)
        ax2.scatter([fps], [ate], s=sz, color=col, marker=mk, edgecolors="#111827", linewidths=0.8, zorder=5)
        ax2.annotate(
            name, xy=(fps, ate), xytext=offset, textcoords="offset points",
            fontsize=7.1, fontweight="bold" if mk == "*" else "normal", color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.85, shrinkA=2, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col, lw=0.5, alpha=0.94),
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.002, 160.0)
    ax2.set_ylim(-0.6, 29.5)
    ax2.set_xlabel("同机 Jetson Orin NX 16G (25 W) 实测吞吐帧率 (FPS，对数坐标) $\\uparrow$")
    ax2.set_ylabel("Bonn Core-8 均值 ATE RMSE (cm) $\\downarrow$")
    ax2.set_title("(b) 同平台 25 W 边缘端精度-实测速度帕累托对比（*为速度上界）", fontsize=9.6, fontweight="bold", pad=10)
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)

    plt.subplots_adjust(bottom=0.22)
    save_fig(fig, "fig6_runtime_and_pareto")


if __name__ == "__main__":
    print("=== Generating SGX-SLAM v3 Publication Figures (300 DPI PNG + PDF) ===", flush=True)
    plot_fig1_architecture()
    plot_fig4_trajectories()
    plot_fig2_qualitative_dynamic_field()
    plot_fig3_dense_tsdf_mapping()
    plot_fig5_ablation_and_bonn24()
    plot_fig6_runtime_and_pareto()
    print("=== ALL FIGURES COMPLETE ===", flush=True)
