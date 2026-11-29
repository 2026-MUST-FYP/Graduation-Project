import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
jobs = [('官方示例', 'official_example'), ('MonoTrack real_rally_001', 'real_rally_001')]
reports = [(label, name, json.loads((root/'outputs'/name/'run_metadata.json').read_text(encoding='utf-8')))
           for label,name in jobs]
lines = [
    '# Video Depth Anything 部署与推理结果', '',
    '完成日期：2026-10-16（Asia/Shanghai）。官方示例先通过后，再处理指定 MonoTrack 完整视频。', '',
    '## 环境', '',
    '- 独立 Conda 环境：`video-depth-anything`，位于 `C:\\Users\\hongji\\anaconda3\\envs\\video-depth-anything`。',
    '- GPU：NVIDIA GeForce GTX 1650，4 GB 显存，驱动 581.57；CPU 内存约 31.84 GiB。',
    '- Python 3.10.22；PyTorch 2.1.1；torchvision 0.16.1；CUDA runtime 12.1；xformers 0.0.23。CUDA 运算验证通过，pip check 通过。',
    '- 原 MonoTrack 环境 Python 3.8.20、未安装 PyTorch；另一个 umsrp-vision 环境的 PyTorch 2.11.0 为 CPU 版。最终使用新建 Conda 环境。',
    '- 系统 Python 为 3.13；Anaconda base 为 Python 3.13.5，均未用于本次推理。', '',
    '## 模型与配置', '',
    '- 官方仓库：https://github.com/DepthAnything/Video-Depth-Anything',
    '- 与官方 main 核对一致的提交：`4f5ae23172ba60fd7bc11ef671cca678842c7072`。官方源码保持原样。',
    '- Metric-Video-Depth-Anything-Small（28.4M 参数），`encoder=vits, features=64, out_channels=[48,96,192,384], metric=True`。',
    '- 使用官方 `infer_video_depth` 离线模式：窗口 32 帧，重叠 10 帧。未训练、未改核心算法。',
    '- 最终精度 FP32；`input_size=392, max_res=1280, target_fps=-1, max_len=-1`。',
    '- 两个视频网络实际输入均为 `[1,32,3,392,700]`（B,T,C,H,W）。空间降采样：**有**；时间降采样/抽帧：**无**；视频截取：**无**。',
    '- 解码和保存均保留原视频尺寸，官方函数把深度插值回原尺寸；原尺寸输出不等于原尺寸网络推理。',
    '- 权重：`Video-Depth-Anything/checkpoints/metric_video_depth_anything_vits.pth`，116444063 bytes。',
    '- 官方权重：https://huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/blob/main/metric_video_depth_anything_vits.pth',
    '- 经 HF 镜像下载，SHA256 与官方页面一致：`3c28432b4e1f0d7bb31cad5151b6313b49457db5aa58d82e85bfb0f8b1311b33`。', '',
    '## 实测结果', '',
    '| 视频 | 帧数 | FPS | 原视频/单路输出 | 网络输入 | 推理时间 | 含加载与导出总时间 | GPU 分配峰值 / 预留峰值 |',
    '|---|---:|---:|---|---|---:|---:|---|',
]
for label,name,r in reports:
    s = r['source']
    lines.append(f"| {label} | {r['depth_shape_thw'][0]} | {r['output_fps']:g} | {s['width']}×{s['height']} | 700×392 | {r['inference_seconds']:.2f} s | {r['total_seconds']:.2f} s | {r['peak_cuda_allocated_bytes']/2**30:.2f} / {r['peak_cuda_reserved_bytes']/2**30:.2f} GiB |")
lines += ['', '推理计时覆盖官方函数的预处理、GPU 推理、深度上采样与时序拼接，并在计时边界同步 CUDA；总时间从封装主函数开始，包含模型加载、视频解码、NPZ 压缩及 MP4 编码，不含环境安装/下载和 Python 模块导入。', '', '## 文件', '']
for label,name,r in reports:
    directory = root/'outputs'/name
    v = json.loads((directory/'verification.json').read_text(encoding='utf-8'))
    lines += [f'### {label}', '', f'输入：`{r["input"]}`', '', f'输出目录：`{directory}`', '',
              '- `rgb_depth.mp4`：RGB 左、深度右，并排宽度是原视频两倍。',
              '- `depths.npz`：原始 float32 深度，无颜色归一化、无 8 位量化，另含 fps、frame_indices、timestamps_seconds。',
              '- `rgb.mp4`、`depth.mp4`：独立 RGB 与深度视频。',
              '- `preview.png`：中间帧预览。',
              '- `run_metadata.json`：完整参数、版本、尺寸和计时。',
              '- `verification.json`：读取回验结果。', '',
              f'深度形状：`{r["depth_shape_thw"]}`，NPZ 大小 {r["npz_bytes"]/2**20:.2f} MiB。深度范围 {r["depth_min"]:.4f}–{r["depth_max"]:.4f} m，均为有限非负值。三个视频已完整解码校验，每个均为 {v["depth_shape"][0]} 帧，帧号与时间戳对齐。', '']
lines += ['## 适配记录与复现', '',
          '- 初始 FP16 / input_size=252 的官方示例产生 NaN，未作为有效结果；切换官方 FP32 选项后通过。失败日志：`deployment/official_example_fp16_failed.log`。',
          '- FP32 / input_size=392 的 22 帧探测通过，最终两条视频均运行完整长度。探测结果与最终输出分目录存放。',
          '- 官方旧 imageio-ffmpeg 0.4.7 依赖 pkg_resources，固定 setuptools=70.3.0 后 MP4 导出通过。',
          '- 使用官方 OpenCV 解码回退；未安装 decord、OpenEXR 和未请求的点云依赖。不导出点云。',
          '- Windows 缺少可选 Triton 的提示不影响本次 CUDA/xformers 推理。',
          '- `deployment/run_all.ps1`：重跑两条完整视频；`deployment/README.md`：命令和 NPZ 读取示例。',
          '- `deployment/environment-minimal.yml`：重建 Conda 环境；`deployment/environment.yml` 和 `deployment/pip-freeze.txt`：本机环境快照。',
          '- 原视频及 MonoTrack 环境未修改；所有结果位于当前 test 工作目录。', '',
          '## 结果解释', '',
          '深度是米制模型估计值；本次验证推理与文件完整性，未使用真实深度标注评估精度。比赛画面中极小的羽毛球可能缺乏足够像素，不能直接将该输出视为可靠的羽毛球三维真值。颜色映射仅用于观看，数值分析请读取 NPZ。', '']
(root/'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
print(root/'RESULTS.md')
