# Video Depth Anything 预训练模型部署与推理实验记录

实验日期：2026 年 10 月 16 日（北京时间，Asia/Shanghai）。

工作目录：`D:\毕设\调研阶段\test`

本记录整理本次实际执行的环境检查、部署、试跑、排错、正式推理与结果验证。数值以保存的运行元数据为准；未执行的配置不作为实验结果。

## 1. 实验目的与范围

基于当前 Video Depth Anything 官方仓库，在本机部署预训练的 **Metric-Video-Depth-Anything-Small**，先运行官方示例视频确认流程，再对已有 MonoTrack 测试视频预测逐帧深度。

要求输出 RGB/Depth 并排视频和原始浮点深度 NPZ，并记录模型配置、分辨率、FPS、耗时以及降采样情况。全程不训练模型、不修改官方核心算法，依赖与 MonoTrack 隔离。

最终完成两条完整视频的推理和导出，并完成 NPZ 读取与视频逐帧解码校验。

## 2. 输入视频的确认

开始时发现 `test_MonoTrack\data` 中存在大量 TrackNetV2 视频，随后由用户明确指定本次测试文件：

```text
D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001\video.mp4
```

读取已有 `manifest.json`、MonoTrack 输出说明和视频文件元数据，确认使用原始 `video.mp4`，而不是已有轨迹可视化结果。

| 输入 | 文件 | 分辨率（宽×高） | 帧数 | FPS | 时长 |
|---|---|---:|---:|---:|---:|
| 官方示例 | `Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4` | 960×540 | 70 | 24 | 2.917 秒 |
| MonoTrack 测试片段 | `real_rally_001/video.mp4` | 1280×720 | 517 | 30 | 17.233 秒 |

已有 manifest 记录该比赛片段来自 TrackNetV2 的 `Test/match1/video/1_05_02.mp4`。本次实际读取用户指定的 `real_rally_001/video.mp4`，没有重新裁剪或替换源视频。

## 3. 本机硬件与已有环境检查

通过 `nvidia-smi`、Conda 环境列表、Python 导入检查和视频解码检查，得到以下信息。

| 项目 | 检查结果 |
|---|---|
| GPU | NVIDIA GeForce GTX 1650 |
| 显存 | 4096 MiB，约 4 GB |
| NVIDIA 驱动 | 581.57 |
| `nvidia-smi` 显示的 CUDA 支持版本 | 13.0；这不是最终 PyTorch 使用的运行库版本 |
| 系统内存 | 约 31.84 GiB |
| 系统 Python | 3.13 系列 |
| Anaconda base | Python 3.13.5 |
| 原 `monotrack` Conda 环境 | Python 3.8.20；检查时没有安装 PyTorch |
| 原 `umsrp-vision` Conda 环境 | Python 3.10.20，PyTorch 2.11.0+cpu，CUDA 不可用 |

现有环境没有直接满足本次推理需求的 CUDA PyTorch，因此创建独立环境。

官方 README 给出的 Small 模型参考显存是在 A100、32×518×518 输入条件下测量的，FP16 约 6.8 GB。考虑本机只有 4 GB 显存，先采用较低网络输入尺寸测试。**本次没有实际运行默认 518 输入，未观察到该配置的 OOM，也没有把文档参考值当成本机测量值。**

## 4. 官方代码与模型权重

### 4.1 仓库版本核对

开始检查时，工作区中已经存在 `Video-Depth-Anything` 仓库。读取 README、requirements、官方推理入口、视频读写工具和模型推理代码，确认 Metric Small、FP32、NPZ 和 OpenCV 解码回退的用法。

- 官方仓库：[DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything)
- 本地路径：`D:\毕设\调研阶段\test\Video-Depth-Anything`
- 提交：`4f5ae23172ba60fd7bc11ef671cca678842c7072`
- Git 提交时间：2025-10-07 14:00:12 +08:00。
- Git 远程查询曾连接失败，后通过 GitHub API 核对 main，确认与本地提交一致。
- API 记录：[deployment/upstream_commit.json](deployment/upstream_commit.json)。

最后检查官方仓库的 Git diff，没有核心源码修改。

### 4.2 下载预训练权重

推理需要模型结构代码和训练好的参数文件。此次直接下载官方预训练参数，没有训练或微调。

| 项目 | 内容 |
|---|---|
| 模型 | Metric-Video-Depth-Anything-Small |
| 官方标注参数量 | 28.4M |
| Encoder | `vits` |
| 权重文件 | `metric_video_depth_anything_vits.pth` |
| 文件大小 | 116,444,063 bytes |
| Hugging Face 仓库版本 | `273d090f2ce17df50c2872d82c8322c45da5b4dd` |

官方权重页面：[Metric-Video-Depth-Anything-Small](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/blob/main/metric_video_depth_anything_vits.pth)。

Hugging Face 直连多次超时，改用 `hf-mirror.com` 访问同一官方模型文件，并跳转至 Hugging Face 文件存储完成下载。下载后计算 SHA256，与官方页面公布的值核对一致：

```text
3c28432b4e1f0d7bb31cad5151b6313b49457db5aa58d82e85bfb0f8b1311b33
```

权重保存位置：

```text
D:\毕设\调研阶段\test\Video-Depth-Anything\checkpoints\metric_video_depth_anything_vits.pth
```

下载元信息：[deployment/checkpoint_info.json](deployment/checkpoint_info.json)。

## 5. 独立 Conda 环境的建立

最初曾创建工作区内的 `.venv-vda`，并启动 PyTorch 安装。用户随后明确要求使用 Anaconda 中的独立 Conda 环境，于是停止该安装，改为创建 **`video-depth-anything`**。`.venv-vda` 未用于最终推理，仍作为此前的临时目录保留。

最终环境位置：

```text
C:\Users\hongji\anaconda3\envs\video-depth-anything
```

环境创建和 PyTorch 安装采用以下命令；执行时使用了本机 `conda.exe` 的绝对路径：

```bat
conda create -n video-depth-anything python=3.10 pip -y
conda install -n video-depth-anything pytorch==2.1.1 torchvision==0.16.1 pytorch-cuda=12.1 numpy=1.24.3 -c pytorch -c nvidia -y
```

PyTorch 与 CUDA 运行库来自官方 Conda `pytorch`/`nvidia` channel。图像、视频处理等 Python 依赖随后通过该 Conda 环境的 pip 安装；没有安装到 MonoTrack 环境。

| 主要组件 | 最终版本 |
|---|---|
| Python | 3.10.22 |
| PyTorch / torchvision | 2.1.1 / 0.16.1 |
| PyTorch CUDA runtime | 12.1 |
| xformers | 0.0.23 |
| NumPy | 1.24.3 |
| OpenCV | 4.8.1.78 |
| Matplotlib | 3.7.5 |
| Pillow | 10.4.0 |
| imageio / imageio-ffmpeg | 2.37.0 / 0.4.7 |
| FFmpeg 二进制 | 4.2.2，随 imageio-ffmpeg 提供 |
| einops / easydict | 0.4.1 / 1.13 |
| tqdm / fsspec | 4.67.1 / 2025.3.0 |
| setuptools | 70.3.0 |

与官方依赖列表的主要适配：NumPy 使用 1.24.3，固定 OpenCV/Matplotlib 等兼容版本；不安装 decord，走官方已有的 OpenCV 回退；此次不输出 EXR，不安装 OpenEXR。

完成后，`torch.cuda.is_available()` 为 `True`，设备名称为 GTX 1650；实际执行 GPU 矩阵运算成功，`pip check` 最终报告无损坏依赖。

环境记录文件：

- [environment-minimal.yml](deployment/environment-minimal.yml)：建议用于重建的精简 Conda 配置。
- [environment.yml](deployment/environment.yml)：本机完整环境导出。
- [pip-freeze.txt](deployment/pip-freeze.txt)：实际 Python 包快照。
- [requirements-windows.txt](deployment/requirements-windows.txt)：Windows 推理依赖约束。
- [conda-explicit.txt](deployment/conda-explicit.txt)：Conda 包显式列表，不能单独代表后续 pip 的所有安装与版本调整。

## 6. 推理封装与输出实现

在官方仓库外新增 [deployment/infer_metric.py](deployment/infer_metric.py)，负责参数传递、计时、结果导出和校验，直接调用官方：

```text
VideoDepthAnything
VideoDepthAnything.infer_video_depth
utils.dc_utils.read_video_frames
utils.dc_utils.save_video
```

模型用 `strict=True` 加载预训练参数。使用官方离线时序推理，窗口 32 帧、重叠 10 帧，保留关键帧和重叠区域处理；没有切换为实验性的 streaming 模式。

之所以增加封装，是因为官方 `run.py` 在 metric 模式下还会导出逐帧点云，而本次需要的是视频、NPZ 和实验记录。封装选择所需输出，并新增 RGB/Depth 横向拼接、原帧号、时间戳和 JSON 元数据，没有改动模型结构或时序算法。

另外新增：

| 文件 | 用途 |
|---|---|
| [run_all.ps1](deployment/run_all.ps1) | 使用独立 Conda Python，依次运行两条完整视频 |
| [verify_outputs.py](deployment/verify_outputs.py) | 读取 NPZ、检查数值与帧映射、完整解码三个视频 |
| [write_report.py](deployment/write_report.py) | 根据最终元数据生成简版结果报告 |
| [README.md](deployment/README.md) | 部署说明、复现命令与 NPZ 使用方法 |

## 7. 试跑与排错过程

以下按实际推进顺序记录主要问题，避免只留下成功结果而丢失配置选择依据。

| 阶段 | 现象 | 处理与结果 |
|---|---|---|
| 系统检查与联网 | 沙箱无法读取部分用户目录、进程信息或访问下载站 | 对必要的系统读取、联网下载及 Anaconda 目录写入申请权限后继续 |
| 仓库核对 | Git 远程访问失败或连接重置 | 通过 GitHub API 取得官方 main 提交并核对 |
| 权重下载 | Hugging Face 直连超时 | 使用镜像入口下载同一官方权重，并与官方 SHA256 核对 |
| 首次启动封装 | Git 在沙箱用户下提示仓库所有权不一致，导致版本记录失败 | 仅对读取该仓库提交的命令设置 `safe.directory`，未修改全局 Git 配置 |
| 依赖检查 | PyTorch 声明的 `fsspec` 缺失 | 在新 Conda 环境补装 2025.3.0，再次检查通过 |
| FP16 官方示例 | `input_size=252`，实际网络输入 448×252；70 帧推理后出现 NaN | 数值校验拒绝将其作为有效结果；改用官方 FP32 选项 |
| FP32 小规模探测 | `input_size=392`，实际网络输入 700×392；读取示例前 22 帧 | 深度有效，显存可容纳，确定正式推理配置 |
| 完整示例导出 | 深度预测有效，但 MP4 导出报找不到 FFmpeg 后端 | 定位到 imageio-ffmpeg 0.4.7 需要 `pkg_resources`，而新 setuptools 已移除该模块；固定 setuptools=70.3.0 后修复 |
| Windows 启动提示 | Conda OpenCL 激活脚本提示缺少临时文件；xformers 提示无 Triton | 启动脚本直接调用 Conda 环境 Python 并设置 DLL 路径；缺少 Triton 为可选优化提示，本次 CUDA/xformers 推理成功 |
| 环境快照 | 沙箱下 Conda 导出提示无法清理被 pip 替换版本的旧元数据 | 保留实际 pip 版本快照，并额外提供精简重建配置；运行验证以实际导入版本与 pip check 为准 |

FP16 失败记录见 [official_example_fp16_failed.log](deployment/official_example_fp16_failed.log)。本次观察到的是“该环境和配置下产生 NaN”，**没有进一步定位到具体算子，也不能据此断言所有 GTX 1650 上的 FP16 都不可用**。

FP32 探测信息见 [probe_fp32_392/run_metadata.json](outputs/probe_fp32_392/run_metadata.json)：

- 读取 22 帧，官方推理内部仍采用 32 帧窗口及其填充逻辑。
- 推理 3.796 秒，总计 5.592 秒。
- GPU 分配峰值 2,256,764,928 bytes，约 2.10 GiB。
- 深度均为有限值。
- 该探测仅用于确认配置可运行，不是最终完整视频结果。

本次同时调整了精度和输入尺寸，未进行控制变量的 FP16/FP32 性能对比。

## 8. 正式推理配置与执行顺序

```python
model_config = {
    'encoder': 'vits',
    'features': 64,
    'out_channels': [48, 96, 192, 384],
    'metric': True,
}

# 最终两条完整视频共用
input_size = 392
max_res = 1280
target_fps = -1  # 保留原 FPS
max_len = -1     # 不截断视频
fp32 = True
```

分辨率与降采样需要区分三个层次：

1. **视频解码尺寸**：官方示例 960×540，比赛视频 1280×720；本次均没有在解码时缩小。
2. **网络输入尺寸**：按官方保持比例、14 的倍数对齐规则，两者均变为 700×392，即存在空间降采样。张量形状为 `[1,32,3,392,700]`。
3. **深度保存尺寸**：官方推理函数把预测双线性插值回解码帧尺寸，分别保存为 960×540 和 1280×720；插值恢复尺寸不代表恢复全部原始细节。

两条正式运行均不抽帧、不截取，时间步长为原视频的一帧。

正式顺序及时间（元数据 UTC 已换算为北京时间）：

| 步骤 | 开始时间 | 说明 |
|---|---|---|
| 完整官方示例 | 2026-10-16 00:57:41 | 完成预测、导出与逐帧验证后，才进入比赛视频 |
| 完整比赛视频 | 2026-10-16 00:58:41 | 处理全部 517 帧，约 01:03:25 完成导出，随后读取回验 |

## 9. 最终结果与计时

| 项目 | 官方示例 | MonoTrack 比赛视频 |
|---|---:|---:|
| 输出帧数 | 70 | 517 |
| 输出视频 FPS | 24 | 30 |
| RGB / 深度单路尺寸 | 960×540 | 1280×720 |
| RGB/Depth 并排尺寸 | 1920×540 | 2560×720 |
| 网络输入尺寸 | 700×392 | 700×392 |
| 精度 | FP32 | FP32 |
| 官方推理函数耗时 | 14.626 秒 | 93.378 秒 |
| 含加载、解码和导出的总耗时 | 30.342 秒 | 284.061 秒 |
| 有效输出帧数 / 推理秒数 | 4.786 帧/秒 | 5.537 帧/秒 |
| GPU 分配峰值 | 2.26 GiB | 2.31 GiB |
| GPU 预留峰值 | 2.61 GiB | 2.61 GiB |
| 深度数组形状 `[T,H,W]` | `[70,540,960]` | `[517,720,1280]` |
| 深度数据类型 | float32 | float32 |
| 预测最小值 | 4.1935 m | 2.1585 m |
| 预测最大值 | 595.8578 m | 21.8007 m |
| NPZ 文件大小 | 127,343,462 bytes | 1,545,754,894 bytes |

这里的 24/30 FPS 是视频采样和播放速率，不是模型实时处理速度。模型处理速率约为 4.8/5.5 帧每秒，本次没有达到原视频实时推理速度。

计时定义：推理时间包围整个官方 `infer_video_depth` 调用，并在边界同步 CUDA，包含该函数内的预处理、GPU 计算、上采样及时间窗口拼接。总时间从封装主函数开始，包括模型加载、解码、NPZ 压缩和 MP4 编码，不包含依赖安装、权重下载或 Python 模块导入。

深度最大值是模型输出统计，不是测量到的真实距离。尤其官方示例含天空等远景，不应将该最大值当作精度证明。

## 10. 文件校验与视觉检查

使用 [verify_outputs.py](deployment/verify_outputs.py) 完成：

- 重新打开 NPZ，确认数组形状和 float32 类型。
- 检查所有深度值有限、非负，没有 NaN/Inf。
- 检查 `frame_indices` 从 0 连续排列，与原视频一一对应。
- 检查 `timestamps_seconds = frame_indices / fps`，以及 NPZ 的 FPS。
- 完整解码 `rgb.mp4`、`depth.mp4`、`rgb_depth.mp4`，确认所有帧可读取、尺寸正确、帧数无丢失。
- 导出阶段同时检查视频元数据 FPS 与目标 FPS 一致。
- 查看两个视频中间帧的并排预览：官方示例的过山车结构，以及比赛视频的球场和人物深度分布均可见。

两条视频均通过上述检查。验证记录：

- [官方示例 verification.json](outputs/official_example/verification.json)
- [比赛视频 verification.json](outputs/real_rally_001/verification.json)

本次视觉检查针对保存的预览帧，完整视频通过程序逐帧解码检查；没有声称人工逐帧评价了全部深度质量。

## 11. 输出文件与用途

两个输出目录分别为：

```text
D:\毕设\调研阶段\test\outputs\official_example
D:\毕设\调研阶段\test\outputs\real_rally_001
```

每个目录均有以下文件：

| 文件 | 用途 |
|---|---|
| `rgb_depth.mp4` | 左 RGB、右深度的并排视频 |
| `rgb.mp4` | 解码后重新编码的 RGB 视频 |
| `depth.mp4` | 深度颜色可视化视频 |
| `depths.npz` | 官方推理返回的 float32 深度以及帧号、FPS、时间戳 |
| `preview.png` | 中间帧的 RGB/Depth 并排预览 |
| `inference_metadata.json` | 深度预测完成时记录的配置和统计 |
| `run_metadata.json` | 包括导出结果和总耗时的完整记录 |
| `verification.json` | 文件读取回验结果 |

主要结果链接：

- [比赛并排视频](outputs/real_rally_001/rgb_depth.mp4)
- [比赛原始浮点深度 NPZ](outputs/real_rally_001/depths.npz)
- [比赛预览图](outputs/real_rally_001/preview.png)
- [比赛运行元数据](outputs/real_rally_001/run_metadata.json)
- [官方示例并排视频](outputs/official_example/rgb_depth.mp4)
- [官方示例原始浮点深度 NPZ](outputs/official_example/depths.npz)
- [简版结果报告 RESULTS.md](RESULTS.md)

深度可视化采用整个视频统一的 inferno 颜色范围，近处暗、远处亮。NPZ 不保存这套颜色归一化结果，而是保留官方函数返回的深度浮点值；其中已包含官方的时序处理和上采样，因此不是未经任何后处理的低分辨率网络张量。

## 12. 复现与读取数据

### 12.1 在现有环境重跑

打开 Anaconda Prompt：

```bat
conda activate video-depth-anything
cd /d D:\毕设\调研阶段\test

python deployment\infer_metric.py --input Video-Depth-Anything\assets\example_videos\davis_rollercoaster.mp4 --output outputs\official_example --input-size 392 --fp32

python deployment\infer_metric.py --input D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001\video.mp4 --output outputs\real_rally_001 --input-size 392 --fp32

python deployment\verify_outputs.py outputs\official_example outputs\real_rally_001
```

也可从工作目录在 PowerShell 执行：

```powershell
.\deployment\run_all.ps1
```

上面的命令会写入相同输出目录；若要保留当前实验结果，请把 `--output` 改为新的目录名。

### 12.2 重建环境

在工作目录执行：

```bat
conda env create -f deployment\environment-minimal.yml
```

该配置声明了同名环境，适合尚未存在此环境的机器。本次已建立的环境直接激活即可。换机器后需同时准备仓库、对应权重和输入视频。

### 12.3 读取 NPZ 并与 MonoTrack 帧号对照

```python
import numpy as np

path = r'D:\毕设\调研阶段\test\outputs\real_rally_001\depths.npz'
with np.load(path, allow_pickle=False) as data:
    depths = data['depths']                       # [517,720,1280], float32
    fps = float(data['fps'])                      # 30.0
    frame_indices = data['frame_indices']         # 0,1,...,516
    timestamps = data['timestamps_seconds']

frame = 100  # 从 0 开始的原视频帧号
x, y = 640, 360
depth_estimate_m = float(depths[frame, y, x])      # 注意顺序：frame,y,x
print(frame_indices[frame], timestamps[frame], depth_estimate_m)
```

比赛视频深度保持 1280×720，因此可按同一原视频帧的像素位置取值。若另一套数据采用从 1 开始的帧号或不同时间对齐方式，需要先转换。加载整个比赛 `depths` 数组约需 1.91 GB（十进制）的数组内存，压缩文件大小不等于解压后的内存占用。

## 13. 本次实验能够支持的结论

1. 在 GTX 1650 4 GB 的本机环境中，官方 Metric Small 的离线推理使用 **FP32、input_size=392** 可以完成这两条视频的完整处理。
2. 已建立与 MonoTrack 隔离的 CUDA Conda 环境，保存权重校验、依赖配置、运行脚本、日志和结果元数据，便于复现。
3. 输出保留原帧率与全部帧，可用于后续逐帧场景深度分析；空间细节受 700×392 网络输入及模型能力限制。
4. 本次完成的是部署、推理及输出完整性验证，没有真实深度标注，没有计算绝对深度误差、尺度误差或时序一致性指标。
5. Metric 模型输出为米制深度估计，尚未验证在该羽毛球比赛场景中的度量精度。羽毛球目标很小，场景深度图不能直接视为可靠的羽毛球三维轨迹或三维真值。

如果后续需要与 MonoTrack 融合，下一步应单独设计像素/帧号对齐、球场尺度验证和羽毛球位置深度取值实验；这些工作未包含在本次已经完成的实验中。

## 14. 后续补充：羽毛球局部深度诊断（2026-10-16）

本节为上述初始部署实验之后的新增实验。详细结果见 [羽毛球深度诊断报告](outputs/shuttle_diagnostic_20261016/DIAGNOSIS.md)。

- 对齐 `real_rally_001/trajectory.csv` 与既有 `depths.npz`，核对 0 起始帧号、30 FPS 和原始 1280×720 坐标；只读统计全视频 473 个有效点。
- 选择原视频 187–218 的 32 帧，另列 200–217 的 18 帧较清晰子集，保存 RGB 局部接触表、原始中心深度、不同半径背景环带统计与局部深度差异图。
- Metric Small、FP32、`input_size=518` 的短片推理一次成功，耗时 20.356 秒，未发生 OOM。
- 为排除截短视频引入的时间上下文变化，另对同一 32 帧做一次 392 / FP32 对照，耗时 7.379 秒。没有重新推理完整视频。
- 三组对照为：既有 392 全视频结果中的同帧、短片 392、短片 518。官方核心代码及既有输出未修改，新结果全部保存在 `outputs/shuttle_diagnostic_20261016`。
- 清晰 18 帧的局部二次背景拟合差绝对值中位数：既有 392 为 0.0657 m、同片段 392 为 0.0659 m、518 为 0.0762 m。这是局部预测对比度，不是误差或精度。
- 结论：球与背景数值并非完全相同；518 在部分帧增强局部响应，部分帧减弱，未稳定恢复独立球深度。分辨率损失与模型对极小目标的表达不足可能共同影响；没有真实球深度，不能定量区分两者贡献。

本次诊断数据与图见该报告的文件索引，完整逐帧数值保存在 `paired_frame_comparison.csv` 与 `stats_*.csv`。此前完整视频部署结果仍保留在原路径。

## 15. 后续补充：MonoTrack 与 VDA 深度差异（2026-10-16）

详细方法、条件性结论、图和 CSV 见 [MonoTrack–VDA 深度对照报告](outputs/monotrack_vda_comparison_20261016/ANALYSIS.md)。此次只读取已有轨迹、视频、相机六点标注和 VDA NPZ，没有运行模型或重建算法。

- 核对原视频、2D 标注、击球标注、VDA 为 0–516 帧/30 FPS；MonoTrack `baseline_aligned` 和 `time_aligned` 为显式帧号 29–452、各 424 行，按帧号连接，不按 CSV 行号连接。
- 用当前 `court.out` 与 MonoTrack 源码同样的六点公式恢复投影矩阵，重投影两套轨迹与已有 CSV 一致到 1e-10 像素量级。世界 XYZ 用该矩阵第三行归一化为相机光轴 Z 深度，保留相机标定缺乏独立验证的限制。
- 原算法基线与 VDA 在 396 个可见配对帧上的深度差绝对值中位数为 1.515 m；在描述性质量子集 196 帧上为 1.120 m。差值不是深度误差，MonoTrack 不是标准答案。
- 同击球段相邻帧的一阶深度变化方向相同占 40.6%（379 对）；部分击球边界有米级三维跳变，VDA 球点取值受背景和像素偏差影响。报告提供时间对齐变体、遮挡区间、关键帧和按击球段诊断。
- 新分析输出位于 `outputs/monotrack_vda_comparison_20261016`：`frame_depth_comparison.csv`、`shot_summary.csv`、`summary.json`、深度和差值曲线、重投影质量曲线、关键帧 RGB/深度对照图。

## 16. 后续补充：羽毛球与无球背景残差对照（2026-10-16）

详细选择协议、逐帧图、统计表和解释见 [无球背景对照报告](outputs/shuttle_background_control_20261016/CONTROL_ANALYSIS.md)。只复用已有 32 帧 392/FP32 与 518/FP32 原始深度，没有重新推理或改动模型。

- 每帧基于原始 RGB 匹配两个距球点至少 64 像素的无球候选点；人工查看接触表，排除 187 帧有白色不明物体的候选 1，选候选 2。主分析每帧取一个确认无球的对照点。
- 对球位和对照点用相同的半径 5–9 像素环带局部二次背景拟合，计算中心预测深度残差。另核对中心半径 2 像素圆盘、环带中位数和较远环带稳健平面。
- 清晰 18 帧中，392 球/无球对照的残差绝对值中位数为 0.0659/0.0717 m；518 为 0.0762/0.0564 m。球位绝对残差大于同帧主对照分别为 8/18、9/18。
- 球位负残差在 392 为 10/18、518 为 15/18，主对照分别为 5/18、8/18。这是球位相关的弱预测信号，但没有稳定超过无球背景残差；不能作为独立真实球深度的证据。18 帧时间相关，控制点也不保证相同的真实几何深度。
- 新输出位于 `outputs/shuttle_background_control_20261016`：RGB 接触表、残差分布图、关键帧残差图、逐帧 CSV、统计表和结构化汇总。

## 17. 后续补充：VDA 时间稳定性与视频上下文敏感性（2026-10-17）

详细方法、组会图和 CSV 见 [时间与上下文分析报告](outputs/vda_temporal_context_20261017/TEMPORAL_ANALYSIS.md)。只分析已有的 392 全视频、392 短片、518 短片三组结果，同帧号 187–218，共 32 帧；没有重新推理或修改官方代码。

- 同 392 分辨率时，短片相对全视频的球点深度差绝对值中位数为 0.127 m，邻近拟合背景为 0.126 m，球减背景残差差异仅 0.004 m；球和背景一起变化，局部球深度响应并无稳定改变的证据。
- 全图差值中位数的绝对值跨帧中位数仅 0.025 m；去掉该全图平移后球点仍相差 0.104 m，说明差异具有空间分布。204–207 帧的球点差突出，与全视频官方窗口的 200–207 帧融合区重合，但不能单独归因于融合。
- 固定且 RGB 近乎不变的像素相邻帧深度变化绝对值中位数在三组均约 0.011–0.012 m；运动球点对应数值变化较大。平滑性不是准确性，未用真值计算误差。
- 输出在 `outputs/vda_temporal_context_20261017`：四张展示图、逐帧/相邻帧/对应帧差异 CSV、`summary.json` 和分析报告；复现脚本为 `deployment/analyze_vda_temporal.py`。

## 18. 组会实验总结与图片汇编（2026-10-17）

已将当前 `real_rally_001` 的 MonoTrack 重建/几何诊断、VDA 部署与完整视频、羽毛球局部诊断、无球背景对照、双方法相机深度比较及时间/上下文分析整理为 [组会实验总结](outputs/group_meeting_summary_20261017/GROUP_MEETING_SUMMARY.md)。[PPT 图片目录](outputs/group_meeting_summary_20261017/ppt_images/README.md)保存 16 张已有图片的原样副本，并注明每图的来源和解释边界。此次仅核对现有报告、CSV、元数据和图片，没有运行模型或新增深度实验。前后口径核查见总报告末节。
