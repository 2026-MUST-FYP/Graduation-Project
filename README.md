# 羽毛球落点与边界判定整合代码

本文件夹整合已有 TrackNetV3 推理、落点候选、白线外沿检测、IN / OUT / REVIEW 判定、弱监督微调和 ShuttleSet 数据整理代码。附带原始权重、实验权重、仓库示例视频，以及已经整理的 22 段 720p 比赛候选。解压后可以从本目录运行，不依赖原电脑的绝对路径。

## 先跑演示

建议 Python 3.10–3.13。macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py demo
```

Windows 的环境激活命令为 `.venv\Scripts\Activate.ps1`。其余 `python run.py ...` 命令相同。

如果只运行已知坐标判线、可控演示和单元测试，可以先安装较少的依赖：

```bash
python -m pip install -r requirements-judge.txt
python run.py demo
python run.py test
```

演示输出在 `runs/demo/`，包括视频、坐标 CSV、判线 JSON、白线预览和候选帧截图。预期结果为第 25 帧 IN、第 73 帧 OUT、第 121 帧 REVIEW。这里的球轨迹由程序生成，用来验证规则，不能作为真实比赛准确率。

## 分析一段视频

```bash
python run.py analyze --video examples/short.mp4 --config configs/short.json --output-dir runs/short --output-video
```

这是 TrackNet 推理加判线的主入口。输出在 `runs/short/track/` 和 `runs/short/judge/`。需要球员叠加和慢动作时，加上：

```bash
python run.py analyze --video examples/short.mp4 --config configs/short.json --output-dir runs/full --with-players --with-fx --player-device cpu --output-video
```

Apple Silicon 可以把 `--player-device cpu` 改为 `mps`。当前 TrackNet 推理保留 CPU / CUDA 路径，Mac 上自动使用 CPU；输出层微调另有 MPS 支持。CUDA 机器请先按本机驱动安装相应 PyTorch，再安装其他依赖。

自己的视频需要重新选择球场四角：

```bash
python scripts/tools/select_court.py /绝对路径/视频.mp4
python run.py analyze --video /绝对路径/视频.mp4 --court-points '左上x,左上y,右上x,右上y,右下x,右下y,左下x,左下y' --court-mode singles --output-dir runs/my_video
```

`--court-points` 填双打外角，使用原视频的像素坐标；程序根据 singles / doubles 选择有效边界。配置文件中的角点只适用于对应的视频机位。默认 `nonoverlap` 推理速度较快，需重叠窗口集成时使用 `--eval-mode weight`。`--roi` 可启用球场邻域约束，但它仍可能产生背景误检。

## 已有坐标时只重跑判线

```bash
python run.py judge --video data/candidates/videos/match01_set1_rally04.mp4 --ball-csv data/candidates/model_checks/r04_tracknet_roi.csv --config configs/fuzhou.json --output-dir runs/r04_review
```

该留存样本预期在第 199 帧得到 REVIEW。几何位置看似出界，但候选落在静态背景上。默认误差范围为球点 6 px 加白线外沿 2 px；这些是尚未用真实触地标注校准的假设值。可通过 `--ball-uncertainty-px` 和 `--line-uncertainty-px` 修改。

坐标 CSV 至少需要 `Frame,Visibility,X,Y` 四列。自动候选帧号从 0 开始。输出中的 `geometric_verdict` 记录纯几何判断，`verdict` 是经过画面检查后的结果，`review_reasons` 给出需复核的原因。白线属于界内，但接近误差范围的点会保留 REVIEW。没有候选不代表视频中没有落地。

## 输出层弱监督微调

先检查实验输入，不开始训练：

```bash
python run.py finetune --check-only
```

明确执行原来的实验配置：

```bash
python run.py finetune --epochs 2 --device auto --output-dir runs/finetune
```

默认训练 R01，留出 R04，仅更新 predictor，保持其他参数和 BatchNorm 状态不变。负样本框是这场比赛 1280 × 720 画面的固定图文区域；换视频时需要重新人工确认这些区域并修改脚本中的 `NEGATIVE_BOXES` 和 `VALIDATION_BOX`。这不是有逐帧球坐标真值的标准监督训练。

`weights/TrackNet_best.pt` 是原始权重；`weights/TrackNet_hard_negative_experimental.pt` 是已有实验权重，两者独立。使用实验权重推理时通过 `--weights` 显式指定。原记录显示记分牌坐标从 152 帧降到 0 帧，同时有 55 帧转移到另一背景点，尚未证明追踪改善。

## 数据整理与人工复核

```bash
python run.py screen --output-json runs/shuttleset_filtered.json
python run.py candidates --source-json runs/shuttleset_filtered.json --output-dir runs/candidates
python run.py audit --output-dir runs/data_review
python run.py review --output-dir runs/data_review
```

`screen` 使用包内的 ShuttleSet CSV，预期筛出 2,236 个事件级候选。`candidates` 默认只生成第 1 场第 1 局的 22 段清单；包内已有这些视频。需要下载其他片段时安装 `requirements-data.txt` 和 ffmpeg，再对 `candidates` 添加 `--download`。下载格式的可用性取决于视频平台。

`audit` 和 `review` 默认针对附带的同一场比赛片段：检查帧数、切镜，生成接近来源目标位置的逐帧审阅图。审阅图和来源标签都不等于精确触地真值。`data/candidates/manual_review.csv` 保留已有人工核对状态；生成候选清单不会把来源标签自动填成人工确认。

## 文件位置

| 路径 | 内容 |
| --- | --- |
| `run.py` | 统一命令入口 |
| `scripts/line_judge/auto_judge.py` | 三步判线实现 |
| `scripts/line_judge/make_synthetic_sample.py` | 可控三态样本 |
| `scripts/line_judge/make_real_court_sample.py` | 真实球场背景加合成轨迹的旧测试 |
| `scripts/tracknet_runtime/` | TrackNetV3 推理及运行依赖 |
| `scripts/training/` | 可迁移路径的输出层微调脚本 |
| `scripts/data/` | ShuttleSet 筛选、候选清单、切镜审核、审阅图 |
| `scripts/overlay/` 和 `scripts/fx/` | 原球员分析与慢动作代码 |
| `configs/` | 示例、福州比赛和可控球场的配置 |
| `weights/` | 原始模型、YOLO pose 和实验模型 |
| `data/` | ShuttleSet CSV、22 段视频、来源和人工复核记录 |
| `records/` | 已有微调及三步复测汇总 |
| `tests/` | 已有几何与候选规则单元测试 |
| `docs/upstream/` | 上游说明存档，含旧目录和历史命令 |

日常运行以本 README 和根目录 `requirements.txt` 为准。`requirements-tested-mac.txt` 记录本机验证时的依赖版本；旧的 `requirements_tracknet.txt` 是上游历史配置。`run_all_mac.sh` 和 `run_all.ps1` 保留原调用接口，统一入口 `run.py` 同时支持三种系统。

本包包含实际保存在当前工作区的代码。MonoTrack、Video Depth Anything 和 GVHMR 仅出现在团队报告中，其源码不在这个项目包里；这里也没有实现触网检测。数据和模型来源见 `THIRD_PARTY.md`。
