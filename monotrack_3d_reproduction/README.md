# MonoTrack 三维轨迹重建复现（独立研究线）

本目录保存从最小合成测试到一条真实羽毛球 rally 的三维重建、诊断和隔离实验。它**不包含** TrackNet、C++ 球场检测、Faster R-CNN、HRNet、HitNet 的自动模块复现，也不包含 Video Depth Anything。原始 MonoTrack 重建核心保持原样；实验性改动只存在于独立脚本中。

## 目录

- `monotrack/python/ai-badminton/src/ai_badminton/`：本实验调用的原版 MonoTrack 三维重建核心及本地依赖。
- `monotrack/python/ai-badminton/*.py`：合成测试、真实输入准备、基线、诊断、消融和可视化脚本。
- `monotrack/diagnostics/`：逐项报告、日志、CSV、JSON、NPZ、补丁、关键图片及对照视频。实验变体与正式 A 基线分别存放。
- `data/TrackNetV2/raw/Shuttlecock-Trajectory-Dataset/Test/match1/`：**本次使用的一条**原始数据集 rally，`video/1_05_02.mp4` 和 `csv/1_05_02_ball.csv`。不包含完整 TrackNetV2 数据集。
- `data/TrackNetV2/real_rally_input_001/`：只含六类实际输入的原样副本，供输入检查器直接使用，避免它在含有大量结果 CSV 的工作目录里误选文件。
- `data/TrackNetV2/real_rally_work/real_rally_001/`：该 rally 的工作副本、人工 court/hit/foot 标注、517 帧输入、424 帧基线及诊断输出。
- `FILE_MANIFEST_SHA256.txt`：本目录中除清单自身外各文件的相对路径、字节数和 SHA-256，便于核对迁移完整性。

`real_rally_001/manifest.json` 是转换时产生的**历史记录**，其中绝对路径指向原计算机；迁移后以本目录结构为准。原始、输入副本和工作目录中的视频字节相同；保留各自路径是为了同时记录数据集来源、提供无歧义的输入检查目录，并保存当时实际运行的工作目录。Git 会按内容复用相同文件对象。

## 实验顺序与边界

1. `test_3d_reconstruction_minimal.py`：11 帧简易合成输入，验证原版优化和接口能运行；非物理精度实验。
2. `test_3d_reconstruction_physics.py`：按原动力学生成已知三维真值，投影成二维再反求三维。
3. `test_3d_reconstruction_ablation.py` 与 `test_3d_reconstruction_batch.py`：单轨迹及 100 条轨迹的时间采样、起点先验控制实验。厘米误差只适用于已知真值的合成数据。
4. `prepare_tracknetv2_rally.py`、`annotate_real_rally.py` 等：转换数据集已有二维球标注，人工补充 court、hit、foot，并检查格式；此处不运行自动检测模型。
5. `run_real_rally_reconstruction.py`：直接调用原版 `RallyReconstructor` 得到正式 A 基线。正确对齐的结果为 15 个 shot、视频帧 29–452、424 行，见 `reconstructed_3d_baseline_aligned.csv`。
6. `diagnose_baseline_jumps.py`、`run_real_rally_endpoint_ablation.py`、`run_real_rally_bounds_ablation.py`：分析击球边界跳变、将末端 hit 纳入拟合、隔离起点 bounds 的影响。原版源文件未被覆盖。
7. `run_real_rally_time_alignment_ablation.py`、`validate_calibration_and_time.py`：时间采样、接球 prior 时间和状态传播的对照；同时独立核验球场标定。真实数据没有三维真值，不能把像素残差写成三维厘米误差，也不能只凭一个指标宣布修复成功。

详细数字、逐段异常和限制见 `monotrack/diagnostics/` 下各实验的 `REPORT.md` 与 `结论与逐段分析.md`。原始 A、A+End、bounds、time-aligned 均分别保留，不能相互覆盖或混称正式基线。

## 环境与读取

原实验环境为 Windows、Conda `monotrack`、Python 3.8.20；实测核心依赖版本见 `requirements-core.txt`。原版 `setup.py` 的 `install_requires` 包含 TensorFlow，这是完整项目的历史依赖声明，**仅运行本目录三维重建实验不需要 TensorFlow**。若环境已具备 `requirements-core.txt` 所列依赖，可在 `monotrack/python/ai-badminton` 中用 `python -m pip install -e . --no-deps` 安装本地包；或将该目录的 `src` 加入 `PYTHONPATH`。

在本目录（`monotrack_3d_reproduction`）下，最小验证示例：

```powershell
python monotrack/python/ai-badminton/test_3d_reconstruction_minimal.py
python monotrack/python/ai-badminton/prepare_real_rally_input.py data/TrackNetV2/real_rally_input_001 --fps 30
```

现有真实 rally 的输入、基线和全部实验结果已经保存。无需为了看结果重新运行优化。若以后有意重跑基线，请为输出另建目录或备份，避免覆盖历史证据；相关脚本里个别默认路径仍是原计算机绝对路径，运行时应显式传入本目录中的 rally 路径。

## 来源与共享

MonoTrack 原版核心来自 [jhwang7628/monotrack](https://github.com/jhwang7628/monotrack)，本地基准提交为 `39e9227bd44fa2a579731b1cc97c7f529f391cd6`；保留原项目的 `monotrack/LICENSE`。TrackNetV2 的单条 rally 视频和球位置标注来自 [Shuttlecock Trajectory Dataset](https://hackmd.io/Nf8Rh1NrSrqNUzmO0sQKZw)，用于本组非商业研究。原数据集页面未明确列出再分发许可证；若将本仓库或分支公开，请先核实原视频和标注的公开再分发权限。
