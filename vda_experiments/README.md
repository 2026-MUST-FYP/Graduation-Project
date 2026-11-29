# VDA 羽毛球深度诊断：小组复现包

整理日期：2026-11-29。模型为官方预训练 **Metric Video Depth Anything Small（官方标称 28.4M 参数）**。本项目部署模型并实现实验诊断，没有训练或修改官方网络。

本目录可整体作为小组 GitHub 仓库的 `vda_experiments/` 子目录。代码、模型权重、使用的原视频和标注、32 帧深度数据、CSV、图表及日志均在包内。**请用 Git LFS 拉取实际二进制文件**。依赖需要按下述步骤安装，环境不随仓库打包。

## 1. 拉取后先运行这一套（CPU 分析，无需 GPU）

在小组仓库根目录运行 `git lfs install`、`git lfs pull`，然后进入本目录：

```sh
cd vda_experiments
conda create -n vda-analysis python=3.10 pip -y
conda activate vda-analysis
python -m pip install -r requirements-analysis.txt
python tools/verify_package.py --numeric --report validation.local.json
python tools/reproduce_analysis.py --name first_run
```

最后一条命令用已有深度复现：392/518 对照、无球背景对照、时间上下文分析、392/518/714 对照。结果在 `reproductions/first_run/outputs/`，包括新生成的 PNG、CSV 和各脚本日志。脚本将新 CSV 与历史结果核对，结果写入 `reproduction_validation.json`；历史 `outputs/` 保留不动。同名运行目录存在时会停止，换一个 `--name` 即可。

该入口不会运行模型。32 帧推理输出和 full-video 392 在同一批帧上的切片缓存已包含，因而不依赖完整 517 帧 NPZ。普通笔记本建议保留约 4 GB 可用内存及 2 GB 以上可用磁盘空间用于分析；这不是 GPU 显存要求，也不是最低配置保证。

## 2. 文件导航

| 目录 | 内容 |
|---|---|
| `deployment/` | 可移植的推理、指标计算和绘图脚本；仅作路径/元数据适配 |
| `Video-Depth-Anything/` | 官方固定 commit 源码快照、许可证、示例视频及 Small checkpoint |
| `data/source/` | 使用的原视频片段和原始 TrackNetV2 球标注 |
| `data/real_rally_001/` | MonoTrack 使用的 517 帧视频、2D 标注、相机相关输入和既有三维估计 |
| `outputs/` | 原始实验产物：32 帧 NPZ、CSV、JSON、日志、图表和教学报告 |
| `evidence/original_deployment/` | 适配前脚本原文及环境/运行记录，含当时的机器绝对路径 |
| `provenance/` | 上游来源、文件清单、适配补丁、数据来源及许可说明 |
| `tools/` | 完整性验证、隔离复现入口 |

**有意不包含** `outputs/real_rally_001/depths.npz`（1,545,754,894 bytes）。全视频结果仍保留 [预览](outputs/real_rally_001/preview.png)、并排视频、运行日志、统计和验证记录。该省略不影响上面的短片分析入口。历史报告中指向完整 NPZ 的链接在本精简包中不可用；需要它时按第 4 节重新推理。未打包整个 TrackNetV2 数据集或 MonoTrack 完整工程，仅包含本组 VDA 实验用到的输入和对照结果。

## 3. 实验配置和解释边界

| 配置 | 输入帧（0 起始） | input_size / 实际宽×高 | 精度 | 推理耗时 |
|---|---|---|---|---|
| 392_existing | 全部 517 帧，比较时提取 187–218 | 392 / 700×392 | FP32 | 93.378 s |
| 392_clip | 187–218 | 392 / 700×392 | FP32 | 7.379 s |
| 518_clip | 187–218 | 518 / 924×518 | FP32 | 20.356 s |
| 714_clip | 187–218 | 714 / 1274×714 | FP32 | 73.723 s |

原视频为 1280×720、30 FPS，未抽帧。预测插值回原图；NPZ 的尺寸不是网络实际输入尺寸。清晰主分析子集为 frames 200–217，共 18 帧。

主残差为球坐标中心预测深度，减去用原图半径 5–9 像素环带拟合的二次背景在中心的值。拟合使用普通最小二乘六项基函数 `[1,u,v,u²,uv,v²]`。负值表示相对拟合背景的预测深度更小。残差单位是模型预测的 m，**不是 GT 深度误差**；背景拟合也来自同一个模型。

| 清晰 18 帧 | 392_clip | 518_clip | 714_clip |
|---|---:|---:|---:|
| 球位 median(abs(residual)) / m | 0.0659 | 0.0762 | 0.2316 |
| 对照 median(abs(residual)) / m | 0.0717 | 0.0564 | 0.0381 |
| 球位绝对残差大于同帧主对照 | 8/18 | 9/18 | 12/18 |

这些数据没有验证出逐帧可靠的独立羽毛球深度。714 的部分响应更强，不能说提高分辨率无效。小目标、模糊和时间采样限制是待验证解释。没有独立球深度真值，MonoTrack 也不是 GT；本项目没有证明 VDA 深度准确性，也没有把 VDA 融入 MonoTrack 优化并证明改善。

查看 [完整带无球对照的关键帧图](outputs/shuttle_near_native_20261020/keyframe_residual_maps.png)、[背景对照分布](outputs/shuttle_background_control_20261016/residual_distributions.png) 和 [期中报告建议英文及图注](docs/MIDTERM_REPORT_REVISION.md)。历史报告保留原文，解释以这里及修订说明中更谨慎的证据边界为准。

## 4. 需要重新运行模型时

这部分需要 NVIDIA GPU 和兼容驱动；FP32 的 714 推理资源消耗较高。整理交付包时未重新推理。CPU 分析通过不等于已在所有 GPU/操作系统上测试。

```sh
conda create -n vda-inference python=3.10 pip -y
conda activate vda-inference
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r deployment/requirements-linux-cloud.txt
python -m pip install xformers==0.0.23 --no-deps
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Linux 如果导入 OpenCV 提示缺少系统库，可按实例权限安装 `libgl1 libglib2.0-0`。Windows 也可用保留的 `deployment/environment-minimal.yml` 创建原 Conda 依赖组合。不要复制历史 `environment.yml` 的机器 prefix，也不要把 `.venv` 或 Anaconda 环境目录提交到 Git。

先在新目录测试官方示例：

```sh
python deployment/infer_metric.py --input Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 --output reproductions/demo392 --input-size 392 --fp32
```

若确实需要重新生成 517 帧深度（会占用内存和磁盘）：

```sh
python deployment/infer_metric.py --input data/real_rally_001/video.mp4 --output reproductions/full392 --input-size 392 --fp32
```

运行前确保输出目录是新目录；该历史包装器本身不会阻止覆盖。32 帧重推理命令及完整 MonoTrack 对照的依赖说明见 [复现进阶说明](docs/REPRODUCING_INFERENCE.md)。

## 5. 提交 GitHub

按 [上传指南](docs/GITHUB_UPLOAD.md) 操作。权重和 NPZ 已配置 Git LFS，先拉取/安装 LFS 再 `git add`。本包没有内嵌 `.git`、虚拟环境或整个数据集。未执行远程上传。

完整性清单为 `MANIFEST.json`。本机交付验收见 [验证记录](provenance/VALIDATION.md)。原始日志中保留历史绝对路径用于溯源；可运行脚本已不要求原作者的盘符和 Anaconda 用户路径。数据来源与转载范围见 [第三方说明](provenance/THIRD_PARTY_NOTICES.md)。

