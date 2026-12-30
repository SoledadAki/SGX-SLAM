"""Ultra-reliable Range-chunked (16 MB slices) parallel downloader for TUM, Bonn 24, and Wild-SLAM Mocap.

Using 16 MB Range requests avoids proxy per-connection stalls around ~50 MB and gives instant resume!
"""
import concurrent.futures
import os
import pathlib
import tarfile
import time
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"
WILD_DIR = DATA_DIR / "Wild_SLAM_Mocap"
DATA_DIR.mkdir(parents=True, exist_ok=True)
WILD_DIR.mkdir(parents=True, exist_ok=True)

TUM_6 = [
    "rgbd_dataset_freiburg3_walking_xyz",
    "rgbd_dataset_freiburg3_walking_halfsphere",
    "rgbd_dataset_freiburg3_walking_static",
    "rgbd_dataset_freiburg3_walking_rpy",
    "rgbd_dataset_freiburg3_sitting_xyz",
    "rgbd_dataset_freiburg3_sitting_halfsphere",
]

BONN_CORE8 = [
    "rgbd_bonn_balloon",
    "rgbd_bonn_balloon2",
    "rgbd_bonn_crowd",
    "rgbd_bonn_crowd2",
    "rgbd_bonn_person_tracking",
    "rgbd_bonn_person_tracking2",
    "rgbd_bonn_moving_nonobstructing_box",
    "rgbd_bonn_moving_nonobstructing_box2",
]

BONN_REST16 = [
    "rgbd_bonn_balloon_tracking",
    "rgbd_bonn_balloon_tracking2",
    "rgbd_bonn_crowd3",
    "rgbd_bonn_kidnapping_box",
    "rgbd_bonn_kidnapping_box2",
    "rgbd_bonn_moving_obstructing_box",
    "rgbd_bonn_moving_obstructing_box2",
    "rgbd_bonn_placing_nonobstructing_box",
    "rgbd_bonn_placing_nonobstructing_box2",
    "rgbd_bonn_placing_nonobstructing_box3",
    "rgbd_bonn_placing_obstructing_box",
    "rgbd_bonn_removing_nonobstructing_box",
    "rgbd_bonn_removing_nonobstructing_box2",
    "rgbd_bonn_removing_obstructing_box",
    "rgbd_bonn_synchronous",
    "rgbd_bonn_synchronous2",
]

WILD_MOCAP = [
    ("scene1", "umbrella"),
    ("scene1", "table_tracking1"),
    ("scene1", "person_tracking"),
    ("scene1", "ball"),
    ("scene1", "racket"),
    ("scene1", "stones"),
    ("scene1", "table_tracking2"),
    ("scene1", "crowd"),
    ("scene2", "ANYmal1"),
    ("scene2", "ANYmal2"),
]

CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB per Range request


def range_download(url: str, dst: pathlib.Path, label: str, max_retries: int = 5) -> bool:
    # Resolve final URL and total length via HEAD
    final_url, total = url, 0
    for _ in range(3):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                final_url = r.geturl()
                total = int(r.headers.get("Content-Length", 0))
            if total > 0:
                break
        except Exception:
            time.sleep(1)
    if total <= 0:
        print(f"  [HEAD FAIL] {label}", flush=True)
        return False

    pos = dst.stat().st_size if dst.exists() else 0
    if pos > total:
        dst.unlink(missing_ok=True)
        pos = 0
    t0 = time.time()
    start_pos = pos
    with open(dst, "ab" if pos > 0 else "wb") as f:
        while pos < total:
            end = min(pos + CHUNK_SIZE - 1, total - 1)
            ok = False
            for att in range(1, max_retries + 1):
                try:
                    req = urllib.request.Request(
                        final_url,
                        headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={pos}-{end}"},
                    )
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = bytearray()
                        need = end - pos + 1
                        while len(data) < need:
                            buf = resp.read(min(262144, need - len(data)))
                            if not buf:
                                break
                            data.extend(buf)
                        if len(data) == need:
                            f.write(data)
                            f.flush()
                            pos += len(data)
                            ok = True
                            break
                        else:
                            print(f"  [SHORT {att}] {label} got {len(data)}/{need}", flush=True)
                except Exception as e:
                    print(f"  [CHUNK ERR {att}] {label} @{pos/(1024*1024):.0f}MB: {type(e).__name__}", flush=True)
                    time.sleep(1.5)
            if not ok:
                return False
    dt = max(time.time() - t0, 0.1)
    spd = (pos - start_pos) / dt / (1024 * 1024)
    print(f"  [DL OK] {label}: {total/(1024*1024):.1f} MB ({spd:.1f} MB/s)", flush=True)
    return True


def fetch_item(item):
    kind = item[0]
    if kind == "tum":
        name = item[1]
        target = DATA_DIR / name
        if (target / "groundtruth.txt").exists() and (target / "rgb.txt").exists():
            return f"[EXISTS] {name}"
        arc = DATA_DIR / f"{name}.tgz"
        url = f"https://cvg.cit.tum.de/rgbd/dataset/freiburg3/{name}.tgz"
        if not range_download(url, arc, name):
            return f"[FAIL] {name}"
        with tarfile.open(arc, "r:gz") as tf:
            tf.extractall(DATA_DIR)
        if (target / "groundtruth.txt").exists():
            arc.unlink(missing_ok=True)
            return f"[READY] {name}"
        return f"[WARN] {name} missing gt"

    elif kind == "bonn":
        name = item[1]
        target = DATA_DIR / name
        if (target / "groundtruth.txt").exists() and (target / "rgb.txt").exists():
            return f"[EXISTS] {name}"
        arc = DATA_DIR / f"{name}.zip"
        url = f"https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/{name}.zip"
        if not range_download(url, arc, name):
            return f"[FAIL] {name}"
        with zipfile.ZipFile(arc, "r") as zf:
            zf.extractall(DATA_DIR)
        if (target / "groundtruth.txt").exists():
            arc.unlink(missing_ok=True)
            return f"[READY] {name}"
        return f"[WARN] {name} missing gt"

    elif kind == "wild":
        scene, name = item[1], item[2]
        target = WILD_DIR / name
        if (target / "groundtruth.txt").exists() and (target / "rgb.txt").exists():
            return f"[EXISTS] wild/{name}"
        arc = WILD_DIR / f"{name}.zip"
        url = f"https://huggingface.co/datasets/gradient-spaces/Wild-SLAM/resolve/main/Mocap/{scene}/{name}.zip"
        if not range_download(url, arc, f"wild/{name}"):
            return f"[FAIL] wild/{name}"
        with zipfile.ZipFile(arc, "r") as zf:
            zf.extractall(WILD_DIR)
        if (target / "groundtruth.txt").exists():
            arc.unlink(missing_ok=True)
            return f"[READY] wild/{name}"
        return f"[WARN] wild/{name} extracted check dir"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["phase1", "bonn_rest", "wild", "all"], default="all")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    queues = []
    if args.stage in ("phase1", "all"):
        queues.append(("Phase 1: TUM 6 + Bonn Core 8", [("tum", s) for s in TUM_6] + [("bonn", s) for s in BONN_CORE8]))
    if args.stage in ("bonn_rest", "all"):
        queues.append(("Phase 2: Bonn Remaining 16 Dynamic", [("bonn", s) for s in BONN_REST16]))
    if args.stage in ("wild", "all"):
        queues.append(("Phase 3: Wild-SLAM Mocap 10 RGB-D", [("wild", sc, nm) for sc, nm in WILD_MOCAP]))

    for title, items in queues:
        print(f"\n=== {title} ({len(items)} items) ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(fetch_item, items):
                print(res, flush=True)
    print("\nALL DOWNLOADS COMPLETE!", flush=True)
