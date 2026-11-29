# AutoDL 重跑 Video Depth Anything：逐步操作手册

准备日期：2026-10-16。适用于本次已跑通的 Metric Depth Small 与 `real_rally_001/video.mp4`。

**执行顺序：选实例 → 上传迁移包 → 创建 Conda 环境 → 安装 CUDA PyTorch 与依赖 → 检查 GPU → 官方示例 → 比赛视频 → 校验 → 下载结果 → 关机。**

本手册按 **AutoDL 的 Ubuntu/Linux x86_64、root 用户、单张 NVIDIA GPU** 编写。AutoDL 步骤已查阅平台文档；远端实例尚未创建，因此下面是待执行方案，不是已经在 AutoDL 验证成功的记录。今天 Windows 本机的已完成记录见 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)。

## 0. 先弄清楚：哪里操作、需要什么

### 0.1 这次需要租什么

建议选择：

| 项目 | 本次建议 | 原因 |
|---|---|---|
| GPU 数量 | 1 张 | 当前官方封装只用一张卡，多卡不会自动加速 |
| GPU 型号 | 优先 RTX 4090 24 GB；有合适资源也可选 RTX 3090 24 GB | 给 Small 模型及较大输入留余量；具体价格以租用页面为准 |
| CPU 内存 | 至少 32 GB，能选 64 GB 更宽裕 | 官方离线流程会在内存中保留多帧 RGB 和深度 |
| 数据盘可用空间 | 至少 30 GB | 安装缓存、权重、代码和多组 NPZ 输出都占空间 |
| 镜像 | 官方基础镜像，优先 Ubuntu 22.04 / Python 3.10 / PyTorch 2.1.x / CUDA 12.1 附近的组合（以实际列表为准） | 减少环境差异；后续仍新建独立 Conda 环境 |

这是针对本实验的配置建议，不是显存占用或运行速度承诺。RTX 4090 的官方规格为 24 GB，见 [NVIDIA 产品页](https://www.nvidia.com/en-au/geforce/graphics-cards/40-series/rtx-4090/)。其他架构显卡需要重新检查这套旧版 PyTorch/xformers 的兼容性，不能只看显存大小。

在 AutoDL 控制台进入“我的实例 → 租用新实例”，选择地区、GPU、数量和官方基础镜像。首次跟随本手册时正常 GPU 模式开机。登录信息使用实例页面提供的内容，手册不会给你编造地址、端口或密码。[AutoDL 快速开始](https://www.autodl.com/docs/quick_start/)

### 0.2 每类东西在做什么

| 名称 | 作用 | 本次如何获得 |
|---|---|---|
| NVIDIA 驱动 | 让 Linux 能使用租到的 GPU | 平台宿主机提供，通常不用你安装 |
| Conda | 创建相互隔离的 Python 环境 | AutoDL 镜像自带；本次建立 `video-depth-anything` |
| Python 3.10 | 运行项目脚本 | Conda 安装 |
| CUDA 版 PyTorch 2.1.1 | 真正执行 GPU 神经网络运算 | 在新 Conda 环境内用 pip 安装 |
| torchvision 0.16.1 | 与 PyTorch 配套的图像工具 | 与 PyTorch 一起安装 |
| CUDA 运行库 | PyTorch 调用 GPU 所需的库 | 随匹配的二进制依赖安装，不要求手工装完整 CUDA Toolkit |
| xformers 0.0.23 | 官方代码使用的高效注意力算子 | 安装 Linux 预编译包 |
| OpenCV、NumPy、imageio 等 | 读视频、处理数组、写视频/NPZ | 安装固定版本依赖 |
| 官方代码 | 模型结构和视频时序推理逻辑 | 已放进迁移包，离线恢复 |
| `.pth` 权重 | 已经训练好的模型参数 | 已放进迁移包，校验后使用 |
| 输入视频 | 要预测深度的比赛画面 | 已放进迁移包 |

**Conda 负责隔离，pip 在这个 Conda 环境内安装包，两者可以配合使用。** 这里不是把包装到系统 Python，也不是把你本机的 Windows Conda 环境复制过去。AutoDL 官方同样给出了在镜像中创建 Conda 环境、再安装 Python 依赖的方式。[依赖安装](https://www.autodl.com/docs/deps/)

### 0.3 “同一个网络”不等于远端下载速度相同

本机网络决定浏览器/SSH 连接和文件上传速度；**在 AutoDL 终端执行下载命令，使用的是 AutoDL 服务器网络**。今天 Hugging Face 直连超时，不代表明天服务器一定超时；反过来也不能保证一定可用。

主流程直接上传今天已验证的代码和权重，减少海外下载。仍需在服务器下载 Linux 依赖，Windows 的 `.whl`、`.venv-vda` 和 Anaconda 目录不能直接拿去使用。

## 1. 本机已经准备好的迁移包

**操作位置：你的 Windows 电脑。**

准备上传这个文件：

```text
D:\毕设\调研阶段\test\VDA_AutoDL_Transfer.zip
```

迁移包包含：

```text
cloud_source.bundle             # 官方仓库 Git 离线包，含官方示例视频
weights/metric_video_depth_anything_vits.pth
inputs/real_rally_001.mp4        # 你指定的比赛视频副本
deployment/infer_metric.py
deployment/verify_outputs.py
deployment/requirements-linux-cloud.txt
reference/local_official_example_metadata.json
reference/local_real_rally_001_metadata.json
AUTODL_RUNBOOK.md
EXPERIMENT_LOG.md
TRANSFER_MANIFEST.json          # 包中文件 SHA256 清单
```

迁移包不包含 Windows 安装包、旧输出 NPZ 或整个 Conda 环境。旁边的 `VDA_AutoDL_Transfer.zip.sha256` 用于传输后的校验。

## 2. 上传到 AutoDL

### 2.1 推荐：JupyterLab 网页上传

**操作位置：AutoDL 网页。此步骤在上传本地文件，还没有运行模型。**

1. 打开实例的 **JupyterLab**。
2. 在文件浏览器进入 `autodl-tmp`，对应 `/root/autodl-tmp`。
3. 上传 `VDA_AutoDL_Transfer.zip` 和 `VDA_AutoDL_Transfer.zip.sha256`。
4. 打开一个 Terminal（终端）。

本手册统一把项目放在 `/root/autodl-tmp/vda_run`。AutoDL 数据盘适合存放输入和输出；平台提供 JupyterLab、SCP 等上传方式。[上传文档](https://www.autodl.com/docs/scp/)

### 2.2 备选：用 SCP 上传

**操作位置：本机 Windows PowerShell，不是在服务器终端。**

从 AutoDL 复制 SSH 登录命令。例如它的格式是 `ssh -p 端口 root@主机地址`。把真实端口和主机地址填到下面前两行；示例占位值不能原样运行：

```powershell
$AutoDLPort = 你的SSH端口数字
$AutoDLHost = '你的SSH主机地址'
scp -P $AutoDLPort 'D:\毕设\调研阶段\test\VDA_AutoDL_Transfer.zip' "root@${AutoDLHost}:/root/autodl-tmp/"
scp -P $AutoDLPort 'D:\毕设\调研阶段\test\VDA_AutoDL_Transfer.zip.sha256' "root@${AutoDLHost}:/root/autodl-tmp/"
```

`scp -P` 的 P 大写。若 PowerShell 找不到 `scp`，直接使用上面的 JupyterLab 上传方式即可。

## 3. 检查实例，安装少量系统工具

**以下未特别标注的代码全部在 AutoDL Linux 终端执行，不能粘贴到本机 PowerShell。**

先检查硬件和路径：

```bash
nvidia-smi
uname -m
free -h
df -h /root/autodl-tmp /
conda --version
ls -lh /root/autodl-tmp/VDA_AutoDL_Transfer.zip*
```

应看到租用的 NVIDIA GPU、`x86_64`、足够内存/磁盘空间和 Conda 版本。若 `nvidia-smi` 没有 GPU，先确认是否处在无卡模式或实例异常，不要继续模型推理。

CUDA 12.1 在 Linux 的最低驱动兼容要求为 525.60.13；选择满足要求的实例，驱动由平台维护。[NVIDIA CUDA 12.1 发布说明](https://docs.nvidia.com/cuda/archive/12.1.0/cuda-toolkit-release-notes/index.html)

安装 Git、下载/解压工具、持久终端和 OpenCV 所需系统库。这一步不安装模型，也不训练：

```bash
apt-get update
apt-get install -y git curl unzip tmux libgl1 libglib2.0-0
```

这组命令按 AutoDL 常见的 root 用户编写；若你使用非 root 账户，需要管理员权限。平台系统依赖安装方法见 [AutoDL 依赖安装](https://www.autodl.com/docs/deps/)。

## 4. 启动可断线保留的终端，恢复代码和权重

**这一步创建实验目录，解压你上传的东西，从本地 Git 包恢复官方代码。无需访问 GitHub/Hugging Face。**

先启动 tmux：

```bash
tmux new -s vda
```

进入 tmux 后执行：

```bash
export VDA_ROOT=/root/autodl-tmp/vda_run
mkdir -p "$VDA_ROOT"
cd /root/autodl-tmp
sha256sum -c VDA_AutoDL_Transfer.zip.sha256
unzip -q VDA_AutoDL_Transfer.zip -d "$VDA_ROOT"
cd "$VDA_ROOT"
```

预期校验显示 `VDA_AutoDL_Transfer.zip: OK`。若失败，重新上传，不要用损坏的包继续。

再校验包中每个文件，避免输入或权重传输错误：

```bash
python - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('TRANSFER_MANIFEST.json').read_text(encoding='utf-8'))
for item in manifest['files']:
    path = Path(item['path'])
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == item['sha256'], f'文件校验失败: {path}'
print('迁移包内所有文件校验通过')
PY
```

恢复官方仓库并固定到今天的版本：

```bash
git clone cloud_source.bundle Video-Depth-Anything
git -C Video-Depth-Anything checkout 4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C Video-Depth-Anything remote set-url origin https://github.com/DepthAnything/Video-Depth-Anything.git
mkdir -p Video-Depth-Anything/checkpoints outputs logs
cp weights/metric_video_depth_anything_vits.pth Video-Depth-Anything/checkpoints/
git -C Video-Depth-Anything rev-parse HEAD
sha256sum Video-Depth-Anything/checkpoints/metric_video_depth_anything_vits.pth
```

权重 SHA256 应为：

```text
3c28432b4e1f0d7bb31cad5151b6313b49457db5aa58d82e85bfb0f8b1311b33
```

`git checkout` 提示 detached HEAD 在这里正常，表示固定实验提交。若重连后目录已经恢复好，不必再次 clone 或重复解压。

**临时离开 tmux：按 Ctrl+B，松手，再按 D。返回：`tmux attach -t vda`。** 关闭 SSH/浏览器不会自动停止 tmux 中的进程；关闭 AutoDL 实例会停止进程。

## 5. 创建独立 Conda 环境

**这一步安装 Python 与 pip，不安装模型权重。环境与平台自带环境隔离。**

```bash
eval "$(conda shell.bash hook)"
conda create -n video-depth-anything python=3.10 pip -y
conda activate video-depth-anything
which python
python --version
```

`which python` 应指向 `.../envs/video-depth-anything/bin/python`。后续每次新开终端都需要激活它。环境已经存在时，跳过 create，直接 activate。

把下载缓存放到数据盘，减少系统盘占用：

```bash
export VDA_ROOT=/root/autodl-tmp/vda_run
cd "$VDA_ROOT"
export PIP_CACHE_DIR=/root/autodl-tmp/pip-cache-vda
export MPLCONFIGDIR="$VDA_ROOT/.mpl-cache"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$PIP_CACHE_DIR" "$MPLCONFIGDIR" logs outputs
```

不要在 Linux 上使用今天导出的 Windows `environment.yml`、Windows wheels 或带 `file:///C:/...` 的 pip freeze 来直接安装；它们是实验记录。本次 Linux 依赖使用专门的清单。

## 6. 安装 CUDA 版 PyTorch

**这一步是最大的依赖下载：安装 PyTorch 2.1.1、torchvision 0.16.1，以及它们需要的 GPU 运行库。可能下载数 GB。**

主路线使用国内 PyPI 镜像，包仍安装在刚激活的 Conda 环境中。固定旧 NumPy，避免被解析成 NumPy 2.x：

```bash
python -m pip install torch==2.1.1 torchvision==0.16.1 numpy==1.24.3 --index-url https://mirrors.aliyun.com/pypi/simple --timeout 120 --retries 3
```

该路线针对 Linux x86_64 的这组版本；安装完**必须检查实际 CUDA 版本和 GPU 运算**，不能只凭安装成功判断。AutoDL 建议根据网络情况使用国内源安装依赖。[软件源说明](https://backup.autodl.com/docs/source/)

先检查：

```bash
python - <<'PY'
import torch, torchvision
print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('CUDA runtime:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
assert torch.__version__.split('+')[0] == '2.1.1'
assert torchvision.__version__.split('+')[0] == '0.16.1'
assert torch.version.cuda == '12.1', 'CUDA 构建不符合本次配置，请使用下方官方 cu121 安装路线'
assert torch.cuda.is_available(), '未识别到 GPU，先检查实例模式和驱动'
print('GPU:', torch.cuda.get_device_name(0))
x = torch.ones((16, 16), device='cuda')
print('GPU matrix result:', float((x @ x).sum()))
PY
```

应输出 CUDA 12.1、`True`、实际显卡名称和矩阵结果 `4096.0`。

### 只有主路线失败或得到错误 CUDA 构建时，才用官方 cu121 源

```bash
python -m pip install --force-reinstall torch==2.1.1 torchvision==0.16.1 numpy==1.24.3 --index-url https://download.pytorch.org/whl/cu121 --timeout 120 --retries 3
```

这是 PyTorch 官方给出的 2.1.1 / CUDA 12.1 版本组合；本项目不需要 torchaudio，因而省略。[PyTorch 历史版本安装说明](https://pytorch.org/get-started/previous-versions/)

执行备用命令后，重新运行上面的 GPU 检查。如果仍为 `False`，不要继续后面的推理；`nvidia-smi`、环境路径和安装报错是排查依据。

## 7. 安装视频读写和模型其他依赖

**这一步安装处理图片、视频、数组和模型辅助操作的包；不是下载另一个深度模型。**

```bash
cd /root/autodl-tmp/vda_run
python -m pip install -r deployment/requirements-linux-cloud.txt --index-url https://mirrors.aliyun.com/pypi/simple --timeout 120 --retries 3
python -m pip install xformers==0.0.23 --no-deps --only-binary=:all: --index-url https://mirrors.aliyun.com/pypi/simple --timeout 120 --retries 3
python -m pip check
```

第二条把 xformers 固定为官方要求的版本；`--no-deps` 避免安装它时改动已经选好的 PyTorch，`--only-binary` 要求预编译包。若提示没有匹配包，先核对 Python 3.10、Linux x86_64 和镜像源，再重试同一命令并把源换成 `https://pypi.org/simple`，不要直接去掉版本号升级。

| 依赖 | 用途 / 为什么固定 |
|---|---|
| NumPy 1.24.3 | 保存浮点深度，避免旧 torch 与 NumPy 2 的兼容问题 |
| OpenCV 4.8.1.78 | 读取原视频；使用官方 OpenCV 回退 |
| Matplotlib 3.7.5 | 官方 inferno 深度配色 |
| Pillow 10.4.0 | 图片处理 |
| imageio 2.37.0 / imageio-ffmpeg 0.4.7 | 写 MP4，后者携带 FFmpeg 可执行文件 |
| einops 0.4.1 / easydict 1.13 | 官方网络使用的辅助工具 |
| tqdm 4.67.1 | 进度条 |
| fsspec 2025.3.0 | 补齐 torch 依赖 |
| setuptools 70.3.0 | 保留旧 imageio-ffmpeg 需要的 pkg_resources |
| xformers 0.0.23 | 官方高效注意力实现 |

暂不装 decord、OpenEXR、Open3D：当前脚本走官方 OpenCV 解码，只输出视频与 NPZ，不需要 EXR 或点云。不要再无差别运行官方 `pip install -r requirements.txt`，以免覆盖这里的兼容版本。

验证视频后端和 xformers：

```bash
python -m xformers.info | tee logs/xformers-info.txt
python - <<'PY'
import cv2, imageio_ffmpeg, numpy, torch, xformers
print('OpenCV:', cv2.__version__)
print('NumPy:', numpy.__version__)
print('FFmpeg path:', imageio_ffmpeg.get_ffmpeg_exe())
print('FFmpeg version:', imageio_ffmpeg.get_ffmpeg_version())
print('Torch / CUDA / xformers:', torch.__version__, torch.version.cuda, xformers.__version__)
PY
```

`pip check` 应报告无损坏依赖，FFmpeg 应返回路径与版本。模型小规模探测还会实际验证 xformers 能否在所租显卡上执行。

## 8. 保存服务器环境和输入记录

**这一步留证据，便于比较“本机跑”和“租卡跑”的区别。**

```bash
cd /root/autodl-tmp/vda_run
nvidia-smi > logs/nvidia-smi.txt
python --version > logs/python-version.txt
python -m pip freeze > logs/pip-freeze-linux.txt
conda env export > logs/environment-linux.yml
git -C Video-Depth-Anything rev-parse HEAD > logs/code-commit.txt
sha256sum inputs/real_rally_001.mp4 > logs/input-video.sha256
python - <<'PY'
import cv2
p = 'inputs/real_rally_001.mp4'
cap = cv2.VideoCapture(p)
assert cap.isOpened(), p
info = dict(width=int(cap.get(3)), height=int(cap.get(4)), fps=cap.get(5), frames=int(cap.get(7)))
cap.release()
print(info)
assert info == dict(width=1280, height=720, fps=30.0, frames=517)
PY
```

这里应确认比赛视频是 **1280×720、30 FPS、517 帧**。

## 9. 先跑官方示例：与今天相同的配置

**这一步才真正开始模型推理。先用 392 + FP32，确认租卡环境能复现今天的流程。**

```bash
cd /root/autodl-tmp/vda_run
set -o pipefail
python -u deployment/infer_metric.py \
  --input Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
  --output outputs/cloud_official_392_fp32 \
  --input-size 392 --fp32 \
  2>&1 | tee logs/cloud_official_392_fp32.log
```

反斜杠 `\` 表示命令接下一行；整段复制。这里 `--input-size` 使用连字符，是我们封装的参数名；不要混用官方 `run.py` 的 `--input_size`。

成功后应存在 `outputs/cloud_official_392_fp32/run_metadata.json`、三个 MP4 和 `depths.npz`。`set -o pipefail` 让 Python 报错不会被 `tee` 的成功状态掩盖；如果上一条报错，先按第 14 节处理，不要当成成功继续。

校验实际输出：

```bash
python deployment/verify_outputs.py outputs/cloud_official_392_fp32
```

应看到 70 帧、`finite: true`、三个视频均 `all_frames_readable: true`。先下载/打开这一条 `rgb_depth.mp4` 看效果。

## 10. 跑你的完整比赛视频：可比的复现实验

**这一步保持模型、精度、网络输入配置与今天一致，只换运行机器。无抽帧、无截断。**

```bash
python -u deployment/infer_metric.py \
  --input inputs/real_rally_001.mp4 \
  --output outputs/cloud_rally_392_fp32 \
  --input-size 392 --fp32 \
  2>&1 | tee logs/cloud_rally_392_fp32.log

python deployment/verify_outputs.py outputs/cloud_rally_392_fp32
```

不要在上一个推理还没结束时另起一份抢同一张卡。另开终端可以查看 GPU 状态：

```bash
nvidia-smi
```

本组预期结构：`depths.shape = [517,720,1280]`，视频 30 FPS，并排视频 2560×720。预测阶段结束后还要压缩约 1.9 GB 的浮点数组并编码视频，GPU 利用率降为 0 不代表整个任务结束；等命令返回并生成完整 `run_metadata.json`。

到这里，“在租用显卡上把今天实验再跑一遍”已经完成。

## 11. 可选：使用更高的 518 网络输入

**这一步是另一组实验，用更大的输入保留更多图像细节。它不再是与今天完全同配置的复现。** 官方默认输入参数是 518；宽高保持比例并对齐 14 后，这两条 16:9 视频的网络输入预计为 **924×518**。[官方用法](https://github.com/DepthAnything/Video-Depth-Anything/blob/main/README.md)

先做 44 帧 FP32 探测，覆盖多个时间窗口；`--probe` 只测推理和数值，不生成 MP4/NPZ：

```bash
python -u deployment/infer_metric.py \
  --input Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
  --output outputs/probe_518_fp32 \
  --input-size 518 --fp32 --max-len 44 --probe \
  2>&1 | tee logs/probe_518_fp32.log
```

只有探测通过、深度有效、显存有余量时，再按顺序运行完整示例与比赛：

```bash
python -u deployment/infer_metric.py \
  --input Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
  --output outputs/cloud_official_518_fp32 \
  --input-size 518 --fp32 \
  2>&1 | tee logs/cloud_official_518_fp32.log

python deployment/verify_outputs.py outputs/cloud_official_518_fp32

python -u deployment/infer_metric.py \
  --input inputs/real_rally_001.mp4 \
  --output outputs/cloud_rally_518_fp32 \
  --input-size 518 --fp32 \
  2>&1 | tee logs/cloud_rally_518_fp32.log

python deployment/verify_outputs.py outputs/cloud_rally_518_fp32
```

不把输出写回 `392_fp32` 目录，保留两组结果便于比较。24 GB 的建议留有余量，但真实显存峰值以本次元数据为准；探测成功也不能代替完整视频验证。

### 可选的 FP16 测试

今天 GTX 1650 的一次 FP16 测试出现 NaN，不说明租用卡上一定失败。若要测 FP16，**去掉 `--fp32` 就是使用官方默认自动混合精度**，先执行：

```bash
python -u deployment/infer_metric.py \
  --input Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4 \
  --output outputs/probe_518_fp16 \
  --input-size 518 --max-len 44 --probe \
  2>&1 | tee logs/probe_518_fp16.log
```

探测通过后仍需跑完整示例，才跑完整比赛；将第 11 节三处正式输出/日志路径中的 `518_fp32` 改为 `518_fp16`，并移除两条推理命令中的 `--fp32`。每个完整任务仍执行 `verify_outputs.py`。若出现 NaN/Inf，保留失败日志并回到已经通过的 FP32 配置，不把 NaN 替换成 0 来冒充有效预测。

## 12. 查看结果和对比数据

**此步骤读取已有输出，不会重新运行模型。**

打印今天的本地记录和云端完整运行数据：

```bash
python - <<'PY'
import json
from pathlib import Path
paths = list(Path('reference').glob('*.json')) + list(Path('outputs').glob('cloud_*/run_metadata.json'))
for p in sorted(paths):
    r = json.loads(p.read_text(encoding='utf-8'))
    print(p)
    print(' GPU:', r['gpu'], 'precision:', r['precision'], 'input_size:', r['input_size'])
    print(' frames:', r['depth_shape_thw'][0], 'video FPS:', r['output_fps'])
    print(' inference seconds:', round(r['inference_seconds'], 3), 'total seconds:', round(r['total_seconds'], 3))
    print(' peak allocated GiB:', round(r['peak_cuda_allocated_bytes']/2**30, 3))
PY
```

注意把“同 392/FP32 配置的速度比较”和“392 与 518 的分辨率比较”分开。视频 FPS 不是推理吞吐量。即使配置一致，Linux/Windows、CPU、磁盘和编码开销也会影响总时间；没有地面真值时不能仅凭画面宣称绝对深度更准。

每个完整输出目录中的文件：

| 文件 | 看什么 |
|---|---|
| `rgb_depth.mp4` | 最先观看，左 RGB、右深度 |
| `depths.npz` | float32 深度数值、帧号、时间戳 |
| `rgb.mp4` / `depth.mp4` | 两个独立视频 |
| `preview.png` | 中间帧截图 |
| `run_metadata.json` | 完整设置、显存、耗时和输出参数 |
| `verification.json` | 校验是否通过 |

## 13. 打包、下载结果，最后关机

**操作位置先在服务器。打包全部输出和日志，方便带回本地。** NPZ 已经压缩，因此这里用 tar，不再 gzip 压缩一次：

```bash
cd /root/autodl-tmp/vda_run
tar -cf /root/autodl-tmp/VDA_cloud_results.tar outputs logs reference deployment AUTODL_RUNBOOK.md
cd /root/autodl-tmp
sha256sum VDA_cloud_results.tar > VDA_cloud_results.tar.sha256
ls -lh VDA_cloud_results.tar*
```

可以从 JupyterLab 下载这两个文件。如果浏览器下载大文件不稳定，用下面的 SCP。

**以下代码回到本机 Windows PowerShell 执行：**

```powershell
$AutoDLPort = 你的SSH端口数字
$AutoDLHost = '你的SSH主机地址'
New-Item -ItemType Directory -Force 'D:\毕设\调研阶段\test\cloud_downloads' | Out-Null
scp -P $AutoDLPort "root@${AutoDLHost}:/root/autodl-tmp/VDA_cloud_results.tar" 'D:\毕设\调研阶段\test\cloud_downloads\'
scp -P $AutoDLPort "root@${AutoDLHost}:/root/autodl-tmp/VDA_cloud_results.tar.sha256" 'D:\毕设\调研阶段\test\cloud_downloads\'
Get-FileHash 'D:\毕设\调研阶段\test\cloud_downloads\VDA_cloud_results.tar' -Algorithm SHA256
Get-Content 'D:\毕设\调研阶段\test\cloud_downloads\VDA_cloud_results.tar.sha256'
```

核对两边 SHA256 一致后解压：

```powershell
tar -xf 'D:\毕设\调研阶段\test\cloud_downloads\VDA_cloud_results.tar' -C 'D:\毕设\调研阶段\test\cloud_downloads'
```

确认视频能打开、NPZ 和日志已经下载后，在 **AutoDL 控制台关机**。关闭网页、断开 SSH 或退出 tmux 不等于关机。实例运行中会计费；关机后的资源保留规则以平台页面为准，不要把关闭浏览器当成停止计费。[AutoDL 快速开始](https://www.autodl.com/docs/quick_start/)

本手册不自动关机，便于你先确认文件完整。今天生成的原始本地结果与云端下载结果分目录保存。

## 14. 常见问题：遇到哪个处理哪个

### A. 重连后找不到环境或脚本

先返回 tmux：

```bash
tmux attach -t vda
```

若没有会话，新开终端并恢复环境：

```bash
eval "$(conda shell.bash hook)"
conda activate video-depth-anything
export VDA_ROOT=/root/autodl-tmp/vda_run
cd "$VDA_ROOT"
export MPLCONFIGDIR="$VDA_ROOT/.mpl-cache"
export PIP_CACHE_DIR=/root/autodl-tmp/pip-cache-vda
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0
set -o pipefail
```

不需要重装所有依赖。若已经在跑，不要再重复启动同一任务。

### B. 下载很慢、超时

先区分是上传慢还是服务器下载慢。上传慢换 SCP；pip 镜像慢可把对应命令中的源临时换为 `https://pypi.tuna.tsinghua.edu.cn/simple`，只重试失败步骤。

AutoDL 对 GitHub/Hugging Face 提供学术资源加速，终端启用方式：

```bash
source /etc/network_turbo
```

使用完后，如果影响正常下载，可取消：

```bash
unset http_proxy https_proxy
```

该服务的可用域名和稳定性以平台说明为准；不要假设它会加速所有 Conda/PyTorch 下载。本手册主流程上传现成迁移包，不依赖它。[AutoDL 学术资源加速](https://www.autodl.com/docs/network_turbo/)

### C. 没用迁移包，需要重新下载代码或权重

**这是备用路线，已经用迁移包恢复成功就跳过。** 下列 clone 需要 `Video-Depth-Anything` 目录尚不存在；若已有仓库，不能再次 clone 到相同目录。

```bash
cd /root/autodl-tmp/vda_run
git clone https://github.com/DepthAnything/Video-Depth-Anything.git
git -C Video-Depth-Anything checkout 4f5ae23172ba60fd7bc11ef671cca678842c7072
mkdir -p Video-Depth-Anything/checkpoints
```

然后下载固定版本的 Small 权重（模型仓库名包含 `-Small`）：

```bash
curl -L --fail --retry 3 --connect-timeout 20 \
  -o Video-Depth-Anything/checkpoints/metric_video_depth_anything_vits.pth \
  https://hf-mirror.com/depth-anything/Metric-Video-Depth-Anything-Small/resolve/273d090f2ce17df50c2872d82c8322c45da5b4dd/metric_video_depth_anything_vits.pth
sha256sum Video-Depth-Anything/checkpoints/metric_video_depth_anything_vits.pth
```

应匹配第 4 节的 SHA256。若官方站可达，可以把域名换为 `huggingface.co`。官方权重地址与模型身份见 [官方模型页](https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/blob/main/metric_video_depth_anything_vits.pth)。

官方仓库不包含我们新增的 `deployment/infer_metric.py` 和验证脚本；不用迁移包时仍需手动上传这些脚本和输入视频。

### D. `ModuleNotFoundError: pkg_resources` / 找不到 FFmpeg 后端

```bash
python -m pip install setuptools==70.3.0 imageio==2.37.0 imageio-ffmpeg==0.4.7 --index-url https://mirrors.aliyun.com/pypi/simple
python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_version())"
```

这是今天遇到并修复的兼容问题。当前依赖清单已经固定对应版本。

### E. `ImportError: libGL.so.1` 或 `libgthread-2.0.so.0`

补装 OpenCV 的系统库：

```bash
apt-get update
apt-get install -y libgl1 libglib2.0-0
```

不要直接换成 `opencv-python-headless` 后继续：当前记录脚本会读取 `opencv-python` 的安装版本，改包名需要同步调整记录方式。

### F. CUDA out of memory

先 `nvidia-smi` 检查是否误启动多个推理。结束自己的重复任务后，优先退回已经验证的 `--input-size 392 --fp32`，换一个新输出目录保存。不要改官方 32 帧窗口、重叠数或核心算法来凑显存，也不要未经记录就抽帧。

### G. 深度 NaN / Inf / 全常数

封装会报 `Invalid depth output`，并写入失败元数据。这不是成功。FP16 失败就改 `--fp32`；FP32 也失败时保留日志，复查权重 SHA256、torch/xformers 版本以及 GPU 构建，不要做数值填零后当有效结果。

### H. 只有 `inference_metadata.json` 或 NPZ，缺少视频

说明可能还在导出，或导出阶段失败。看进程是否已退出与日志最后一屏：

```bash
tail -n 40 logs/cloud_rally_392_fp32.log
ls -lh outputs/cloud_rally_392_fp32
```

最终以完整 `run_metadata.json` 和 `verification.json` 为准。NPZ 压缩较慢时 GPU 空闲是正常现象。

### I. 误用了 Conda 的旧 PyTorch 安装方案，遇到 `iJIT_NotifyEvent`

这是旧 PyTorch 与某些新版 MKL 组合的已知问题。主流程使用环境内 pip 的 PyTorch 安装路线，以避免复用 Windows Conda 包配置。若你自行改成了 Conda PyTorch 且出现这一报错，可在那个环境中尝试 `conda install 'mkl<2024.1'`，再重新验证导入；不要把它当成所有报错的通用修复。[PyTorch 官方仓库问题记录](https://github.com/pytorch/pytorch/issues/123097)

## 15. 最后核对清单

- [ ] GPU、CPU 内存、磁盘满足本次实验需求。
- [ ] 迁移包和权重 SHA256 检查通过。
- [ ] 当前 Python 属于 `video-depth-anything` Conda 环境。
- [ ] torch 2.1.1、torchvision 0.16.1、CUDA 12.1，GPU 矩阵运算通过。
- [ ] xformers 0.0.23、FFmpeg、pip check 正常。
- [ ] 官方完整示例先验证通过。
- [ ] 比赛视频保持 517 帧、30 FPS，无抽帧或截断。
- [ ] 392/FP32 与可选 518 实验输出在不同目录。
- [ ] MP4、NPZ、运行元数据、验证记录和安装快照已保存。
- [ ] 结果已下载到本机并核对完整。
- [ ] 已在 AutoDL 控制台关机，而不是只关闭浏览器。
