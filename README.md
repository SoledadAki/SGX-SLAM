<div align="center">

# SGX-SLAM

### Semantic-Geometric Coupled Lightweight Learned-Feature Dense RGB-D SLAM for Dynamic and Low-Texture Environments

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB.svg)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-11.4%2B%20%7C%20TensorRT%208.5%2B-76B900.svg)](sgx_slam/cuda/sgx_cuda_kernels.cu)
[![CI](https://github.com/SoledadAki/SGX-SLAM/actions/workflows/ci.yml/badge.svg)](https://github.com/SoledadAki/SGX-SLAM/actions/workflows/ci.yml)

**English** | [简体中文](README_zh.md)

</div>

<p align="center">
  <img src="assets/architecture.png" width="96%" alt="SGX-SLAM Architecture"/>
</p>

## Overview

**SGX-SLAM** is a lightweight, real-time dense dynamic RGB-D SLAM system designed for indoor mobile robots operating amid pedestrians, unmodeled moving objects (carried boxes, balloons, balls, umbrellas, quadruped robots), and low-texture walls/floors. Built on compact **XFeat** learned features and **YOLOv8n** detection, SGX-SLAM propagates a continuous semantic-geometric dynamic probability field $p_{\mathrm{dyn}} \in [0, 1]$ consistently across keypoint allocation, analytical $\mathfrak{se}(3)$ Huber-IRLS pose tracking, global loop closure, and sparse voxel-block TSDF volumetric mapping.

### Key Highlights

- **Dual-Cue Continuous Dynamic Field (`sgx_slam/dynamic_field.py`)**: Combines a depth-stratified foreground Sigmoid prior inside YOLOv8n boxes (preserving visible static walls/desks) with coupled 3D-2D geometric flow residuals and 8-NN depth-aware bilateral graph diffusion via Noisy-OR fusion.
- **Modulated XFeat Front-End (`sgx_slam/xfeat_engine.py`)**: Adds 1D 3-point parabolic subpixel peak refinement and $6\times 8$ Reliability-Aware Adaptive Grid Sampling (R-AGS) to eliminate discretization drift and dynamic-occlusion clustering.
- **Unified Static-Weighted Back-End & Dense TSDF (`sgx_slam/sgx_tracker.py`, `sgx_slam/dense_mapper.py`)**: Analytical $\mathfrak{se}(3)$ Huber-IRLS tracking, dual-hypothesis occlusion relocalization, first-order adjoint $\mathrm{SE}(3)$ pose-graph optimization, and dynamic-weighted sparse $8\times 8\times 8$ voxel-block TSDF mapping with free-space carving.
- **True 30+ Hz Edge Deployment (`sgx_slam/cuda/`)**: 2,018 lines of native CUDA C++ kernels (`25` `__global__` kernels) + TensorRT 8.5 FP16 engines run complete serial dense dynamic SLAM (detection + tracking + dense TSDF + loop PGO) at **31.89 ms (31.35 FPS)** on a **25 W Jetson Orin NX 16GB** with only **40.2 MB** PyTorch peak tensor VRAM (**6.4×–7,487×** faster than same-device GPU baselines).
- **Comprehensive 40-Sequence Evaluation**: Multi-seed evaluation across **TUM RGB-D Dynamic (6)**, **Bonn RGB-D Dynamic (all 24)**, and **Wild-SLAM Mocap (all 10)**, plus strict 10-variant orthogonal ablations and same-hardware Jetson GPU baseline benchmarks.

---

## Table of Contents

- [1. Installation](#1-installation)
- [2. Dataset Preparation](#2-dataset-preparation)
- [3. Quick Start](#3-quick-start)
- [4. Reproducing Paper Results](#4-reproducing-paper-results)
- [5. Quantitative & Qualitative Results](#5-quantitative--qualitative-results)
- [6. Repository Structure](#6-repository-structure)
- [7. Citation & Acknowledgements](#7-citation--acknowledgements)

---

## 1. Installation

### 1.1 Desktop / Workstation (CPU & ONNXRuntime)

Tested on Ubuntu 20.04/22.04 and Windows 10/11 with Python 3.8–3.13:

```bash
git clone https://github.com/SoledadAki/SGX-SLAM.git
cd SGX-SLAM
pip install -r requirements.txt
```

Verify installation (runs automated tests on $\mathrm{SE}(3)$ Lie ops, dynamic field, XFeat ONNX + R-AGS + 1D subpixel, sparse TSDF carving, and verified result logs — no dataset download required):

```bash
python tests/test_smoke.py
```

### 1.2 NVIDIA Jetson Orin NX / CUDA GPU (Native CUDA + TensorRT FP16)

Tested on **Jetson Orin NX 16GB (25 W)** with JetPack 5.1.3 (L4T R35.5.0), CUDA 11.4, TensorRT 8.5.2, PyTorch 2.1 (JetPack wheel), and `g++-9` (required host compiler for CUDA 11.4):

```bash
pip3 install -r requirements_jetson.txt

# 1. Compile native CUDA C++ operator library -> sgx_slam/cuda/libsgx_cuda.so
#    Override ARCH for non-Orin GPUs (e.g., ARCH=sm_86 CXX_HOST=g++ for RTX 3090)
make -C sgx_slam/cuda

# 2. Build TensorRT FP16 engines for XFeat (320x224) and YOLOv8n (640x640) -> models/*.engine
bash sgx_slam/cuda/build_trt_engines.sh
```

> Lightweight ONNX weights (`models/xfeat_320x224.onnx`, 2.53 MiB; `models/yolov8n.onnx`, 12.2 MB) are bundled directly in `models/` for out-of-the-box reproduction.

---

## 2. Dataset Preparation

Download all 40 public dynamic RGB-D sequences (**TUM-6**, **Bonn-24**, **Wild-SLAM Mocap-10**) using the built-in resumable range downloader:

```bash
# Download all 40 sequences into datasets/
python scripts/download_datasets.py --stage all --workers 4

# Or download by stage: phase1 (TUM-6 + Bonn Core-8) | bonn_rest (Bonn 16) | wild (Wild-SLAM Mocap 10)
python scripts/download_datasets.py --stage phase1 --workers 4
```

Expected directory layout:

```text
datasets/
├── rgbd_dataset_freiburg3_walking_xyz/        # TUM RGB-D Dynamic (6 sequences)
├── rgbd_dataset_freiburg3_walking_halfsphere/
├── ...
├── rgbd_bonn_balloon/                         # Bonn RGB-D Dynamic (24 sequences)
├── rgbd_bonn_crowd/
├── ...
└── Wild_SLAM_Mocap/                           # Wild-SLAM Mocap (10 sequences)
    ├── ANYmal1/
    ├── umbrella/
    └── ...
```

---

## 3. Quick Start

Run SGX-SLAM on a single RGB-D sequence, report ATE/RPE against `groundtruth.txt`, and optionally export a ghost-free static dense `.ply` mesh:

```bash
# Desktop CPU mode (with dynamic-weighted dense TSDF mesh export)
python scripts/run_demo.py \
    --seq datasets/rgbd_dataset_freiburg3_walking_xyz \
    --calib tum_fr3 \
    --dense \
    --save-ply output/walking_xyz_sgx.ply

# Jetson Orin NX native CUDA + TensorRT FP16 real-time mode (31.4 FPS full serial)
python3 scripts/run_demo.py \
    --seq datasets/rgbd_dataset_freiburg3_walking_xyz \
    --calib tum_fr3 \
    --backend cuda \
    --dense
```

Default hyperparameters matching Paper Table 2 are documented in [`configs/default.yaml`](configs/default.yaml).

---

## 4. Reproducing Paper Results

All raw benchmark JSON logs reported in the paper are preserved in [`results/`](results/), allowing instant table verification or full re-execution:

```bash
# 1. Print all paper quantitative tables directly from verified results/*.json
python scripts/summarize_results.py

# 2. Re-run multi-seed benchmarks & strict 10-variant orthogonal ablations (Tables 3-7)
python scripts/run_benchmarks.py --suite tum6 --workers 4
python scripts/run_benchmarks.py --suite bonn8 --workers 4
python scripts/run_benchmarks.py --suite bonn24 --workers 4
python scripts/run_benchmarks.py --suite wild10 --workers 4

# 3. Generate live-tracker dynamic fields, dense TSDF .ply meshes, and Figures 1-6
python scripts/generate_dense_maps.py
python scripts/generate_figures.py

# 4. Desktop 4-thread CPU 400-frame complete end-to-end profiling (Table 8)
python scripts/profile_desktop_e2e.py

# 5. Jetson Orin NX 16GB (25 W) native CUDA+TRT & Python profiling (Table 8)
python3 jetson/run_jetson_cuda_bench.py \
    --data-dir datasets/rgbd_dataset_freiburg3_walking_xyz \
    --out results/jetson_cuda_v3_profile.json
python3 jetson/run_jetson_python_bench.py \
    --data-dir datasets/rgbd_dataset_freiburg3_walking_xyz
```

Same-hardware Jetson GPU baseline benchmark scripts (`ReFusion`, `NICE-SLAM`, `DynaSLAM` Mask R-CNN, `WildGS-SLAM`, `RoDyn-SLAM`, `DDN-SLAM` Instant-NGP core) are provided in [`jetson/`](jetson/).

---

## 5. Quantitative & Qualitative Results

### 5.1 Multi-Dataset Trajectory Accuracy (Tables 3–6)

| Benchmark | Sequences | Protocol | SGX-SLAM (Full) | Key Baseline Context |
| --- | :---: | --- | :---: | --- |
| **TUM RGB-D Dynamic** | 6 (`4 walking + 2 sitting`) | 5-seed median ATE RMSE | **0.0497 m** | ORB-SLAM2 `0.265 m`, NICE-SLAM `0.361 m`, StaticFusion `0.219 m` |
| **Bonn RGB-D Core-8** | 8 (`balloon/crowd/person/moving`) | 5-seed median ATE RMSE | **6.92 cm** | ORB-SLAM2 `22.74 cm`, ReFusion `22.38 cm`, RoDyn-SLAM `12.00 cm`† |
| **Bonn RGB-D Full-24** | All 24 dynamic sequences | 3–5 seed median ATE RMSE | **0.091 m** (med. `0.048 m`) | ReFusion `0.151 m`, StaticFusion `0.175 m`, DynaSLAM (N+G) `0.072 m` |
| **Wild-SLAM Mocap** | All 10 RGB-D sequences | 3-seed median ATE RMSE | **6.13 cm** | ReFusion `37.23 cm`, DROID-SLAM `16.17 cm`, DynaSLAM (N+G) `7.84 cm`, `w/o Geo` `15.77 cm` |

### 5.2 Complete 640×480 End-to-End Speed & Same-Hardware 25 W Jetson Orin NX Comparison (Tables 8–9)

Measured on TUM `fr3/walking_xyz` (400 frames, 640×480, including detection, tracking, dense TSDF mapping, and loop PGO):

| Method (Same 25 W Jetson Orin NX 16GB) | Execution Engine | Per-Frame Time (ms) | **Measured FPS** | Speedup vs. SGX-CUDA Serial |
| --- | --- | :---: | :---: | :---: |
| NICE-SLAM (official full) | PyTorch CUDA (TUM config) | 238,768.0 | 0.004 | 7,487× |
| WildGS-SLAM* (GPU core) | PyTorch + `diff-gs-rast` `sm_87` | ≥ 6,567.0* | ≤ 0.15* | ≥ 206× |
| RoDyn-SLAM* (GMA + NeRF core) | PyTorch + `tiny-cuda-nn` | ≥ 2,880.5* | ≤ 0.35* | ≥ 90.3× |
| DynaSLAM* (Mask R-CNN R50-FPN) | Native cuDNN FP16 (`800×1088`) | ≥ 380.5* | ≤ 2.63* | ≥ 11.9× |
| DDN-SLAM* (Instant-NGP core) | `tiny-cuda-nn` HashGrid+MLP | ≥ 251.1* | ≤ 3.98* | ≥ 7.9× |
| ReFusion (official 1 cm voxel, 400f) | Native C++/CUDA `sm_87` (ATE `0.1100 m`) | 411.24 | 2.43 | 12.9× |
| ReFusion (official 3 cm voxel, 400f) | Native C++/CUDA `sm_87` (ATE `0.1371 m`) | 203.88 | 4.90 | 6.4× |
| SGX-SLAM (Python prototype, serial) | 4T ARMv8 CPU + GPU YOLO | 164.86 | 6.07 | 5.17× |
| SGX-SLAM-CUDA (Hybrid EPnP, serial) | TRT FP16 + CUDA `sm_87` (ATE **0.0506 m**) | 48.90 | 20.45 | 1.53× |
| **SGX-SLAM-CUDA (Full CUDA, serial)** | **TRT FP16 + CUDA `sm_87` (ATE `0.0640 m`)** | **31.89** | **31.35** | **1.0× (Only >30 FPS)** |

> `*` Strict GPU core sub-stage lower bounds (upper bounds in FPS): WildGS-SLAM excludes BA and 20k final refinement; RoDyn-SLAM excludes semantic segmentation and volume rendering; DynaSLAM excludes ORB-SLAM2, MVG, and inpainting; DDN-SLAM measures its `tiny-cuda-nn` Instant-NGP core (`125.5 ms/step`, amortized conservatively at 10 steps per 5-frame keyframe). Removing the 13.06 ms YOLOv8n pass leaves **18.84 ms (53.09 FPS)** pure CUDA-SLAM (theoretical upper bound when offloading detection to Orin's hardware DLA core).

<p align="center">
  <img src="assets/jetson_speed_pareto.png" width="96%" alt="End-to-End Runtime Breakdown and Same-Hardware Jetson Pareto"/>
</p>

### 5.3 Ghost-Free Dense 3D TSDF Reconstruction & Live Dynamic Fields

<p align="center">
  <img src="assets/dense_tsdf_mapping.jpg" width="96%" alt="Dense Static 3D TSDF Reconstruction Comparison"/>
</p>

<p align="center">
  <img src="assets/dynamic_field.jpg" width="96%" alt="Live-Tracker Continuous Dynamic Probability Fields"/>
</p>

<details>
<summary><b>More Visual Results: Multi-Dataset Trajectories & 10-Variant Ablation + Bonn All-24</b></summary>
<br/>
<p align="center">
  <img src="assets/trajectories.png" width="94%" alt="SE(3)-Aligned Trajectories Across TUM, Bonn, and Wild-SLAM"/>
</p>
<p align="center">
  <img src="assets/ablation_bonn24.png" width="94%" alt="Orthogonal 10-Variant Ablation and Bonn Full 24 Sequences"/>
</p>
</details>

---

## 6. Repository Structure

```text
SGX-SLAM/
├── sgx_slam/                         # Core SLAM library (Python/CPU + Native CUDA/TRT)
│   ├── xfeat_engine.py               # XFeat ONNX + 1D parabolic subpixel + 6x8 R-AGS
│   ├── dynamic_field.py              # Depth-stratified Sigmoid + 3D-2D flow + 8-NN bilateral diffusion
│   ├── sgx_tracker.py                # Local static map + dual-hyp reloc + Huber-IRLS + SE(3) PGO
│   ├── dense_mapper.py               # Dynamic-weighted sparse 8x8x8 voxel-block TSDF + carving
│   ├── eval_utils.py                 # Dataset loaders & Umeyama SE(3) ATE/RPE evaluation
│   ├── cuda_backend.py               # TensorRT FP16 + zero-copy CUDA C++ backend
│   └── cuda/
│       ├── sgx_cuda_kernels.cu       # 2,018-line native CUDA kernels (25 __global__ kernels)
│       ├── Makefile                  # One-command libsgx_cuda.so compilation
│       └── build_trt_engines.sh      # One-command TensorRT FP16 engine builder
├── models/                           # Bundled lightweight ONNX weights (15.5 MB total)
├── configs/                          # Default YAML config & verified SOTA baseline table
├── scripts/                          # Demo CLI, dataset downloader, benchmarks, mapping & plotting
├── jetson/                           # Jetson Orin NX CUDA & GPU baseline benchmark runners
├── results/                          # Verified paper benchmark JSON logs
├── assets/                           # Figures embedded in README
├── tests/                            # Automated smoke tests (GitHub Actions CI)
└── .github/workflows/ci.yml          # Continuous integration workflow
```

---

## 7. Citation & Acknowledgements

If you find SGX-SLAM useful in your research or robotics deployment, please consider starring this repository and citing it:

```bibtex
@misc{sgxslam2026,
  title  = {SGX-SLAM: Semantic-Geometric Coupled Lightweight Learned-Feature Dense RGB-D SLAM for Dynamic and Low-Texture Environments},
  author = {SoledadAki},
  year   = {2026},
  howpublished = {\url{https://github.com/SoledadAki/SGX-SLAM}}
}
```

### Acknowledgements

This project builds upon and evaluates against outstanding open-source robotics and vision projects, including [XFeat](https://github.com/verlab/accelerated_features), [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), [Bonn RGB-D Dynamic / ReFusion](https://github.com/PRBonn/refusion), [WildGS-SLAM / Wild-SLAM Mocap](https://github.com/GradientSpaces/WildGS-SLAM), [DynaSLAM](https://github.com/BertaBescos/DynaSLAM), [DDN-SLAM](https://github.com/DrLi-Ming/DDN-SLAM), [RoDyn-SLAM](https://github.com/LogosIntelligenceLab/Rodyn-SLAM), and [NICE-SLAM](https://github.com/cvg/nice-slam).

### License

Released under the [MIT License](LICENSE).
