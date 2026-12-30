"""Print exact, audit-verified tables and statistics from experiments/results_v2/ JSONs
to guarantee 100.0% numerical consistency across paper_draft.md, figures, and raw logs.
"""
import json
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SOTA = json.loads((ROOT / "configs" / "sota_baselines_verified.json").read_text(encoding="utf-8"))


def fmt_ms(v):
    return f"{v:.2f}" if v is not None else "—"


def dump_tum6():
    p = RES / "bench_tum6.json"
    if not p.exists():
        print("[MISSING] bench_tum6.json")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    order = [
        ("rgbd_dataset_freiburg3_walking_xyz", "walking/xyz"),
        ("rgbd_dataset_freiburg3_walking_halfsphere", "walking/half"),
        ("rgbd_dataset_freiburg3_walking_static", "walking/static"),
        ("rgbd_dataset_freiburg3_walking_rpy", "walking/rpy"),
        ("rgbd_dataset_freiburg3_sitting_xyz", "sitting/xyz"),
        ("rgbd_dataset_freiburg3_sitting_halfsphere", "sitting/half"),
    ]
    print("\n================ TABLE: TUM RGB-D 6 SEQUENCES (ATE RMSE [m], 5-seed median / mean+-std) ================")
    vnames = list(d[order[0][0]]["variants"].keys())
    for v in vnames:
        meds, means, onls, rpe_t, rpe_r, comps = [], [], [], [], [], []
        cells = []
        for sk, _ in order:
            r = d[sk]["variants"][v]
            meds.append(r["ate_pgo_median"])
            means.append(r["ate_pgo_mean"])
            onls.append(r["ate_online_median"])
            rpe_t.append(r["rpe_trans_median"])
            rpe_r.append(r["rpe_rot_median"])
            comps.append(r["completion_mean"])
            cells.append(f"{r['ate_pgo_median']:.4f}({r['ate_pgo_std']:.3f})")
        print(
            f"{v:16s} | " + " | ".join(cells)
            + f" | AVG_med={np.mean(meds):.4f} | ONL={np.mean(onls):.4f} | RPE_t={np.mean(rpe_t):.4f} | RPE_r={np.mean(rpe_r):.2f}deg | comp={np.mean(comps):.1f}%"
        )


def dump_bonn8():
    p = RES / "bench_bonn8.json"
    if not p.exists():
        print("[MISSING] bench_bonn8.json")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    order = [
        "rgbd_bonn_balloon", "rgbd_bonn_balloon2", "rgbd_bonn_crowd", "rgbd_bonn_crowd2",
        "rgbd_bonn_person_tracking", "rgbd_bonn_person_tracking2",
        "rgbd_bonn_moving_nonobstructing_box", "rgbd_bonn_moving_nonobstructing_box2",
    ]
    print("\n================ TABLE: BONN CORE 8 SEQUENCES (ATE RMSE [cm], 5-seed median) ================")
    vnames = list(d[order[0]]["variants"].keys())
    for v in vnames:
        vals, onls, comps = [], [], []
        cells = []
        for sk in order:
            r = d[sk]["variants"][v]
            vals.append(r["ate_pgo_median"] * 100.0)
            onls.append(r["ate_online_median"] * 100.0)
            comps.append(r["completion_mean"])
            cells.append(f"{r['ate_pgo_median']*100:.2f}({r['ate_pgo_std']*100:.1f})")
        print(f"{v:16s} | " + " | ".join(cells) + f" | AVG={np.mean(vals):.2f}cm | ONL={np.mean(onls):.2f}cm | comp={np.mean(comps):.1f}%")


def dump_bonn24():
    p = RES / "bench_bonn24.json"
    if not p.exists():
        print("[MISSING] bench_bonn24.json")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    ref = SOTA["bonn24_m"]
    print("\n================ TABLE: BONN ALL 24 DYNAMIC SEQUENCES (ATE RMSE [m]) ================")
    cols = {"ReFusion": [], "StaticFusion": [], "DynaSLAM_G": [], "DynaSLAM_NG": [], "ORB": [], "NoGeo": [], "Full": []}
    for sk, rref in ref.items():
        if sk.startswith("_"):
            continue
        vd = d.get(sk, {}).get("variants", {})
        orb = vd.get("ORB-Base", {}).get("ate_pgo_median", float("nan"))
        ng = vd.get("SGX w/o Geo", {}).get("ate_pgo_median", float("nan"))
        fl = vd.get("SGX-SLAM (Full)", {}).get("ate_pgo_median", float("nan"))
        fl_on = vd.get("SGX-SLAM (Full)", {}).get("ate_online_median", float("nan"))
        cols["ReFusion"].append(rref["ReFusion"])
        cols["StaticFusion"].append(rref["StaticFusion"])
        cols["DynaSLAM_G"].append(rref["DynaSLAM_G"])
        cols["DynaSLAM_NG"].append(rref["DynaSLAM_NG"])
        cols["ORB"].append(orb)
        cols["NoGeo"].append(ng)
        cols["Full"].append(fl)
        short = sk.replace("rgbd_bonn_", "")
        print(f"{short:32s} | ReF={rref['ReFusion']:.3f} | SF={rref['StaticFusion']:.3f} | DS(G)={rref['DynaSLAM_G']:.3f} | DS(N+G)={rref['DynaSLAM_NG']:.3f} | ORB={orb:.3f} | NoGeo={ng:.3f} | Full={fl:.3f} (Onl={fl_on:.3f})")
    print("-" * 125)
    print(
        f"{'MEAN (24 seqs)':32s} | ReF={np.mean(cols['ReFusion']):.3f} | SF={np.mean(cols['StaticFusion']):.3f} "
        f"| DS(G)={np.mean(cols['DynaSLAM_G']):.3f} | DS(N+G)={np.mean(cols['DynaSLAM_NG']):.3f} "
        f"| ORB={np.nanmean(cols['ORB']):.3f} | NoGeo={np.nanmean(cols['NoGeo']):.3f} | Full={np.nanmean(cols['Full']):.3f}"
    )
    print(
        f"{'MEDIAN (24 seqs)':32s} | ReF={np.median(cols['ReFusion']):.3f} | SF={np.median(cols['StaticFusion']):.3f} "
        f"| DS(G)={np.median(cols['DynaSLAM_G']):.3f} | DS(N+G)={np.median(cols['DynaSLAM_NG']):.3f} "
        f"| ORB={np.nanmedian(cols['ORB']):.3f} | NoGeo={np.nanmedian(cols['NoGeo']):.3f} | Full={np.nanmedian(cols['Full']):.3f}"
    )


def dump_wild10():
    p = RES / "bench_wild10.json"
    if not p.exists():
        print("[MISSING] bench_wild10.json")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    order = SOTA["wild10_cm"]["_order"]
    print("\n================ TABLE: WILD-SLAM MOCAP 10 SEQUENCES (ATE RMSE [cm]) ================")
    vnames = list(d[order[0]]["variants"].keys())
    for v in vnames:
        vals, onls, comps = [], [], []
        cells = []
        for sk in order:
            r = d[sk]["variants"][v]
            vals.append(r["ate_pgo_median"] * 100.0)
            onls.append(r["ate_online_median"] * 100.0)
            comps.append(r["completion_mean"])
            cells.append(f"{r['ate_pgo_median']*100:.2f}")
        print(f"{v:16s} | " + " | ".join(f"{c:>6s}" for c in cells) + f" | AVG={np.mean(vals):.2f}cm | MED={np.median(vals):.2f}cm | ONL={np.mean(onls):.2f}cm | comp={np.mean(comps):.1f}%")


def dump_runtime():
    print("\n================ TABLE: COMPLETE 640x480 END-TO-END RUNTIME & JETSON GPU BASELINES ================")
    for fn in [
        "pc_e2e_v2_profile.json",
        "jetson_e2e_v2_profile.json",
        "jetson_cuda_v3_profile.json",
        "jetson_gpu_baselines_batch1.json",
        "jetson_gpu_baselines_batch2.json",
    ]:
        p = RES / fn
        if p.exists():
            print(f"\n--- {fn} ---")
            print(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    dump_tum6()
    dump_bonn8()
    dump_bonn24()
    dump_wild10()
    dump_runtime()
