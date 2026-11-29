# Video Depth Anything 本机部署

本目录提供官方模型的运行与导出封装。模型代码在 `../Video-Depth-Anything`，不修改核心算法、不训练。

## 环境与来源

- Conda 环境：`video-depth-anything`
- 环境路径：`C:\Users\hongji\anaconda3\envs\video-depth-anything`
- GPU：NVIDIA GeForce GTX 1650，4096 MiB，驱动 581.57。
- 机器内存：约 31.84 GiB。
- 官方仓库：https://github.com/DepthAnything/Video-Depth-Anything
- 核对的官方 main 提交：`4f5ae23172ba60fd7bc11ef671cca678842c7072`。
- 模型：Metric-Video-Depth-Anything-Small，encoder=vits，features=64，out_channels=[48,96,192,384]，metric=True。
- 权重官方页面：https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/blob/main/metric_video_depth_anything_vits.pth
- HF 版本：`273d090f2ce17df50c2872d82c8322c45da5b4dd`。
- 权重：`../Video-Depth-Anything/checkpoints/metric_video_depth_anything_vits.pth`，116444063 bytes。
- SHA256：`3c28432b4e1f0d7bb31cad5151b6313b49457db5aa58d82e85bfb0f8b1311b33`。
- 官方 HF 站直连超时，实际通过 hf-mirror.com 跳转到 HF 文件存储下载；SHA256 已与官方页面核对一致。

## 运行

需要在另一台 Windows NVIDIA 机器重建时，可用 `conda env create -f deployment/environment-minimal.yml`。本次机器的完整环境快照在 `environment.yml`，实际 Python 包版本在 `pip-freeze.txt`。

在 Anaconda Prompt 中：

```bat
conda activate video-depth-anything
cd /d D:\毕设\调研阶段\test
python deployment\infer_metric.py --input Video-Depth-Anything\assets\example_videos\davis_rollercoaster.mp4 --output outputs\official_example --input-size 392 --fp32
python deployment\infer_metric.py --input D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001\video.mp4 --output outputs\real_rally_001 --input-size 392 --fp32
```

也可在 PowerShell 运行 `deployment/run_all.ps1`。

封装直接调用官方 `VideoDepthAnything.infer_video_depth`、`read_video_frames` 和 `save_video`。与官方 `run.py` 的区别仅为选择性输出和记录：不导出未请求的逐帧点云，新增 RGB/Depth 并排视频、元数据及计时。采用离线 32 帧窗口、10 帧重叠，保持官方时序算法。

## 输出解释

最终使用 FP32：本机在 FP16 试跑时产生 NaN，校验拦截后切换到官方支持的 `fp32=True`。网络输入 700×392，完整原始帧率，无抽帧、无截取；输出恢复原始视频尺寸。官方默认 input_size=518，因 4 GB 显存约束改用 392。

每个任务目录包含：

- `rgb_depth.mp4`：左 RGB、右深度；使用整个视频统一的 inferno 颜色范围，近处暗、远处亮。
- `rgb.mp4`、`depth.mp4`：分别的视频。
- `depths.npz`：模型原始 float32 深度预测，没有做可视化归一化或 8 位量化。官方推理会把低分辨率预测双线性插值到解码帧尺寸；输出尺寸恢复不代表恢复了细节。
- `run_metadata.json`：输入路径、输入/输出尺寸、帧数、FPS、模型配置、网络实际输入形状、版本、显存峰值、推理耗时和总耗时。
- `preview.png`：中间帧的并排预览。

```python
import numpy as np
with np.load('outputs/real_rally_001/depths.npz') as data:
    depths = data['depths']  # [T, H, W], float32，metric 模型的米制深度估计
    frame_indices = data['frame_indices']  # 从 0 开始，对应原视频帧
    timestamps = data['timestamps_seconds']
    fps = float(data['fps'])
```

该深度是模型估计值。没有真实深度标注时，流程通过只说明成功推理及输出有效，不代表已验证比赛场景中的米制精度，也不等同于羽毛球三维轨迹。

## 依赖差异

PyTorch 2.1.1、torchvision 0.16.1、CUDA runtime 12.1 通过官方 Conda pytorch/nvidia channel 安装。视频等依赖使用 `requirements-windows.txt`，锁定旧 NumPy 兼容的 OpenCV/Matplotlib 版本。NumPy 采用 1.24.3（官方 requirements 是 1.24.0）。decord 不安装，使用官方已有的 OpenCV 回退；不需要 EXR 时不安装 OpenEXR。最终实际版本以冻结文件和每次运行元数据为准。

`setuptools==70.3.0` 保留官方 imageio-ffmpeg 0.4.7 所需的 pkg_resources；`fsspec` 补齐 PyTorch 的依赖声明。xformers 0.0.23 已安装并使用 CUDA 内核。Windows 提示缺少 Triton 仅涉及可选优化，本次推理和验证均不依赖它。启动脚本直接调用 Conda 环境的 Python 并设置其 DLL 搜索路径，避免无关的 OpenCL 激活脚本警告。

此前临时创建的 `.venv-vda` 未用作最终环境；MonoTrack 的 Conda 环境保持独立。
