<div align="center">

# SGX-SLAM

### 面向动态弱纹理场景的语义-几何耦合轻量化学习型特征稠密 RGB-D SLAM

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB.svg)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-11.4%2B%20%7C%20TensorRT%208.5%2B-76B900.svg)](sgx_slam/cuda/sgx_cuda_kernels.cu)
[![CI](https://github.com/SoledadAki/SGX-SLAM/actions/workflows/ci.yml/badge.svg)](https://github.com/SoledadAki/SGX-SLAM/actions/workflows/ci.yml)

[English](README.md) | **简体中文**

</div>

<p align="center">
  <img src="assets/architecture.png" width="96%" alt="SGX-SLAM 整体架构"/>
</p>

## 项目简介

**SGX-SLAM** 是一套面向低功耗嵌入式移动机器人的实时稠密动态 RGB-D SLAM 系统，针对室内环境中**行人穿行、非预设运动物体（搬运纸箱、气球、运动球、挥动雨伞、四足机器人）与弱纹理白墙/地面并存**的挑战而设计。系统以轻量化学习型特征 **XFeat** 与 **YOLOv8n** 为前端基础，构建连续语义-几何耦合动态概率场 $p_{\mathrm{dyn}} \in [0, 1]$，并将其一致贯通至特征网格采样、解析 $\mathfrak{se}(3)$ Huber-IRLS 位姿跟踪、全局闭环位姿图优化与动态加权稀疏体素块 TSDF 稠密建图全链路。

### 核心特性

- **双线索连续动态概率场（`sgx_slam/dynamic_field.py`）**：在 YOLOv8n 检测框内构造前景深度分位数 Sigmoid 语义先验（保留遮挡区可见静态背景），并与耦合 3D-2D 几何流残差及 8 邻域深度感知双边图扩散经 Noisy-OR 融合，同步应对行人与未知类别动态目标。
- **语义调制 XFeat 前端（`sgx_slam/xfeat_engine.py`）**：引入 1D 三点抛物线亚像素峰值修正与 $6\times 8$ 可靠性自适应网格采样（R-AGS），显著抑制特征量化误差与动态遮挡下的局部聚团。
- **全链路静态置信度后端与稠密建图（`sgx_slam/sgx_tracker.py`、`sgx_slam/dense_mapper.py`）**：解析 $\mathfrak{se}(3)$ Huber-IRLS 跟踪、双假设遮挡重定位、一阶伴随 $\mathrm{SE}(3)$ 闭环位姿图优化，以及带自由空间雕刻的稀疏 $8\times 8\times 8$ 体素块 TSDF 无重影三维重建。
- **25 W 边缘端越过 30 Hz 实时线（`sgx_slam/cuda/`）**：包含 **2,018 行原生 CUDA C++ 核函数（25 个 `__global__` 核）** 与 TensorRT 8.5 FP16 引擎，在 **25 W Jetson Orin NX 16GB** 上实现 **31.89 ms（31.35 FPS）** 完整串行稠密动态 SLAM 吞吐（含检测+建图+闭环，PyTorch 峰值张量显存仅 **40.2 MB**），较同平台实测的 ReFusion、DynaSLAM 与神经/3DGS 方案提速 **6.4×–7,487×**。
- **三大基准 40 条序列完整复现**：覆盖 **TUM RGB-D Dynamic（6 序列）**、**Bonn RGB-D Dynamic（全 24 序列）** 与 **Wild-SLAM Mocap（全 10 序列）** 多随机种子评测、严格正交 10 变体消融及同机 Jetson GPU 基线实测。

---

## 一、环境安装

### 1. 桌面端（Windows / Linux / macOS）

```bash
git clone https://github.com/SoledadAki/SGX-SLAM.git
cd SGX-SLAM
pip install -r requirements.txt

# 运行自动化冒烟测试（无需先下载数据集，即可验证全部核心算子与 ONNX 权重）
python tests/test_smoke.py
```

### 2. Jetson Orin NX 16GB（原生 CUDA + TensorRT FP16）

实测环境：JetPack 5.1.3（L4T R35.5.0）、CUDA 11.4、TensorRT 8.5.2、PyTorch 2.1（NVIDIA JetPack wheel）、`g++-9`。

```bash
pip3 install -r requirements_jetson.txt

# 1. 编译原生 CUDA 算子库 -> sgx_slam/cuda/libsgx_cuda.so
#    非 Orin 显卡可覆盖架构参数，如：make -C sgx_slam/cuda ARCH=sm_86 CXX_HOST=g++
make -C sgx_slam/cuda

# 2. 构建 XFeat (320x224) 与 YOLOv8n (640x640) TensorRT FP16 引擎 -> models/*.engine
bash sgx_slam/cuda/build_trt_engines.sh
```

> 仓库已直接附带轻量化 ONNX 权重（`models/xfeat_320x224.onnx` 2.53 MiB、`models/yolov8n.onnx` 12.2 MB），克隆即可运行。

---

## 二、数据集下载与目录结构

使用内置的断点续传下载器一键获取全部 40 条公开动态 RGB-D 序列：

```bash
# 下载全部 TUM-6 + Bonn-24 + Wild-SLAM Mocap-10 到 datasets/
python scripts/download_datasets.py --stage all --workers 4
```

---

## 三、快速运行（Demo 与三维网格导出）

```bash
# 桌面 CPU 模式运行 TUM walking/xyz 并导出无重影静态 TSDF 网格 (.ply)
python scripts/run_demo.py \
    --seq datasets/rgbd_dataset_freiburg3_walking_xyz \
    --calib tum_fr3 \
    --dense \
    --save-ply output/walking_xyz_sgx.ply

# Jetson Orin NX 原生 CUDA + TensorRT FP16 实时模式（31.4 FPS 完整串行）
python3 scripts/run_demo.py \
    --seq datasets/rgbd_dataset_freiburg3_walking_xyz \
    --calib tum_fr3 \
    --backend cuda \
    --dense
```

完整默认超参数见 [`configs/default.yaml`](configs/default.yaml)（对应论文表 2）。

---

## 四、论文实验与图表复现

仓库 [`results/`](results/) 目录保留了论文全部实测原始 JSON 日志，可直接汇总表格或从头重跑：

```bash
# 一键汇总打印论文全部定量表格（表 3–9）
python scripts/summarize_results.py

# 重跑多随机种子基准评测与严格正交 10 变体消融（表 3–7）
python scripts/run_benchmarks.py --suite tum6 --workers 4
python scripts/run_benchmarks.py --suite bonn8 --workers 4
python scripts/run_benchmarks.py --suite bonn24 --workers 4
python scripts/run_benchmarks.py --suite wild10 --workers 4

# 生成实跑动态场快照、稠密三维 TSDF 网格及论文全部 6 幅 300 DPI 插图（图 1–6）
python scripts/generate_dense_maps.py
python scripts/generate_figures.py

# 桌面 4 线程 CPU 与 Jetson Orin NX 400 帧端到端耗时测试（表 8）
python scripts/profile_desktop_e2e.py
python3 jetson/run_jetson_cuda_bench.py --data-dir datasets/rgbd_dataset_freiburg3_walking_xyz
python3 jetson/run_jetson_python_bench.py --data-dir datasets/rgbd_dataset_freiburg3_walking_xyz
```

同平台 25 W Jetson GPU 基线实测脚本（ReFusion、NICE-SLAM、DynaSLAM Mask R-CNN、WildGS-SLAM、RoDyn-SLAM、DDN-SLAM Instant-NGP 核）位于 [`jetson/`](jetson/)。

---

## 五、核心实验结果一览

### 1. 三大动态基准定量定位精度（表 3–6）

| 评测基准 | 序列数 | 评测协议 | SGX-SLAM (Full) | 代表性对比基线 |
| --- | :---: | --- | :---: | --- |
| **TUM RGB-D Dynamic** | 6（4 高动态 + 2 低动态） | 5 种子中位数 ATE RMSE | **0.0497 m** | ORB-SLAM2 `0.265 m`、NICE-SLAM `0.361 m`、StaticFusion `0.219 m` |
| **Bonn RGB-D Core-8** | 8（核心动态序列） | 5 种子中位数 ATE RMSE | **6.92 cm** | ORB-SLAM2 `22.74 cm`、ReFusion `22.38 cm`、RoDyn-SLAM `12.00 cm`† |
| **Bonn RGB-D 全 24 序列** | 全部 24 条动态序列 | 多种子中位数 ATE RMSE | **0.091 m**（中位 `0.048 m`） | ReFusion `0.151 m`、StaticFusion `0.175 m`、DynaSLAM (N+G) `0.072 m` |
| **Wild-SLAM Mocap** | 全部 10 条 RGB-D 序列 | 3 种子中位数 ATE RMSE | **6.13 cm** | ReFusion `37.23 cm`、DROID-SLAM `16.17 cm`、DynaSLAM (N+G) `7.84 cm` |

### 2. 同平台 25 W Jetson Orin NX 16GB 端到端速度实测（表 8–9，$640\times 480$）

| 同机实测方法（Jetson Orin NX 16G） | 板端实测执行引擎 | 单帧耗时 (ms) | **实测 FPS** | 相对本文串行提速 |
| --- | --- | :---: | :---: | :---: |
| NICE-SLAM（官方全流程） | PyTorch CUDA（TUM 配置） | 238,768.0 | 0.004 | 7,487× |
| WildGS-SLAM*（GPU 核） | PyTorch + `diff-gs-rast` `sm_87` | ≥ 6,567.0* | ≤ 0.15* | ≥ 206× |
| RoDyn-SLAM*（GMA+NeRF） | PyTorch + `tiny-cuda-nn` | ≥ 2,880.5* | ≤ 0.35* | ≥ 90.3× |
| DynaSLAM*（Mask R-CNN） | 原生 cuDNN FP16（`800×1088`） | ≥ 380.5* | ≤ 2.63* | ≥ 11.9× |
| DDN-SLAM*（NGP 建图核） | `tiny-cuda-nn` HashGrid+MLP | ≥ 251.1* | ≤ 3.98* | ≥ 7.9× |
| ReFusion（官方 1 cm 体素，400 帧） | 原生 C++/CUDA `sm_87`（ATE `0.1100 m`） | 411.24 | 2.43 | 12.9× |
| ReFusion（官方 3 cm 对齐，400 帧） | 原生 C++/CUDA `sm_87`（ATE `0.1371 m`） | 203.88 | 4.90 | 6.4× |
| SGX-SLAM（Python 串行） | 4T ARMv8 CPU + GPU YOLO | 164.86 | 6.07 | 5.17× |
| SGX-SLAM-CUDA（EPnP 串行） | TRT FP16 + 原生 CUDA（ATE **0.0506 m**） | 48.90 | 20.45 | 1.53× |
| **SGX-SLAM-CUDA（全 CUDA 串行）** | **TRT FP16 + 原生 CUDA（ATE `0.0640 m`）** | **31.89** | **31.35** | **唯一越过 30 FPS** |

<p align="center">
  <img src="assets/jetson_speed_pareto.png" width="96%" alt="端到端耗时拆解与同机 Jetson 帕累托对比"/>
</p>

<p align="center">
  <img src="assets/dense_tsdf_mapping.jpg" width="96%" alt="无重影稠密三维 TSDF 重建效果对比"/>
</p>

---

## 六、引用与开源许可

如果本项目对您的研究或工程部署有所帮助，欢迎 Star 并引用：

```bibtex
@misc{sgxslam2026,
  title  = {SGX-SLAM: Semantic-Geometric Coupled Lightweight Learned-Feature Dense RGB-D SLAM for Dynamic and Low-Texture Environments},
  author = {SoledadAki},
  year   = {2026},
  howpublished = {\url{https://github.com/SoledadAki/SGX-SLAM}}
}
```

本项目基于 [MIT License](LICENSE) 开源发布。
