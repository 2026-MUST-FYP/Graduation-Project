# GVHMR 双人羽毛球实验交付副本（准备中）

交付内容尚未通过全新机器验证。官方基础版本：`ee960bb6e2ea2d381aa97f08e9b71ef320b624b1`。保留 `GVHMR/LICENSE`，上游 https://github.com/zju3dv/GVHMR 。

- `GVHMR/`：官方源码与本地适配，`inputs/checkpoints/` 为本机权重。
- `inputs/`：输入视频、K 与检测记录。K 是根据分辨率估算的测试值，并非真实标定。
- `results/clip64/`、`results/extension_128_f0336_0463_20261129/`、`results/sequence_length_control_64_128_20261129/`：64 帧、128 帧、受控实验的原始输出及分析。
- `audit/`：版本、权重哈希、依赖、命令与溯源。报告中的机器绝对路径仅用于历史记录，不可直接照抄。
- `run_staged.sh`：便携式两人分阶段入口；需要 WSL2 Ubuntu 22.04、NVIDIA GPU 和配置好的 Conda 环境，使用新的输出目录。

## 本机入口示例

在已配置完成的 `gvhmr` Conda 环境中，从本目录执行：

```bash
bash run_staged.sh inputs/clip_16_f0368_0383_fullscene_lossless.mp4 368 new_outputs/clip16
```

这个入口在每个阶段重新启动进程、batch size 为 1、静态相机，保留完整场景；先使用原始检测记录识别两人。已在现有 Conda 环境中从跟踪到双人 Mesh 导出验证 16 帧，执行前须先准备权重与环境。`audit/conda_explicit.txt` 和 `audit/pip_freeze.txt` 是已用环境快照，安装细节见 `GVHMR/docs/INSTALL.md`；尚未验证这两份清单能在另一台机器直接重建环境。

## 权重与数据

模型文件见 `audit/weights_manifest.json` 和 `audit/phase2/freeze/weights_sha256_recomputed.json`。SMPL、SMPL-X 须各自从 https://smpl.is.tue.mpg.de/ 和 https://smpl-x.is.tue.mpg.de/ 按授权获取，不能假定可向组员转发。其他权重及视频需核对各自许可和存储方式。原视频数据来源 https://hackmd.io/Nf8Rh1NrSrqNUzmO0sQKZw 。

**现状**：交付副本已在原有 Conda 环境中从跟踪开始完整运行 16 帧双人预测、Mesh 导出和双人合成；并非从零安装验证，也不是整个双人流程验证。
## 环境与资产准备参考

以下以 WSL2 Ubuntu 22.04、可用的 NVIDIA GPU 和已安装 Conda 为前提；这是根据原环境生成的步骤，尚未在全新机器验证。请在自己有写权限且空间足够的磁盘安装或配置 Conda，并将下载缓存置于该磁盘。

```bash
# 在本目录运行；conda_explicit.txt 是 linux-64 包的精确来源列表
conda create -n gvhmr --file audit/conda_explicit.txt
conda activate gvhmr
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r requirements_repro.txt
python -m pip install -e ./GVHMR
python -m pip install gdown
python fetch_official_weights.py
# 将自行获得的 SMPL_NEUTRAL.pkl 和 SMPLX_NEUTRAL.npz 放入
# GVHMR/inputs/checkpoints/body_models/smpl/ 和 body_models/smplx/
python verify_assets.py
```

`fetch_official_weights.py` 从官方 GVHMR 列出的地址获取四个网络权重，并依据冻结实验哈希检验；已有文件若哈希不符不会覆盖。官方权重和人体模型均不包含在 Git 中，需要额外下载；人体模型必须由组员自行获取。原始视频及大部分 Mesh、图像和可视化使用 Git LFS，克隆前请安装 Git LFS。初次克隆后可执行 `git lfs pull`，并检查 LFS 配额和文件完整性。

`requirements_repro.txt` 是现有 pip 环境清单，去除了指向上游源码的可编辑安装项；`audit/conda_explicit.txt` 为原环境 Conda 快照。新环境能否完全还原还需在组员机器验证。原始 A/B 分析脚本含历史绝对路径和覆盖风险，复现该实验前须改到新输出目录；请勿直接执行历史命令覆盖存档。