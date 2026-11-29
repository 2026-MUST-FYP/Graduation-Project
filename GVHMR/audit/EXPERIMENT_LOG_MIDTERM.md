# GVHMR 羽毛球双人重建实验记录

记录整理日期：2026-11-28（亚洲/上海）。本文依据已有实验日志、缓存与第二阶段审计汇总；并非逐次实验运行时实时写入的实验日记。原始记录和结果见文末索引。

## 1. 项目目标与本次范围

目标是利用单台固定摄像头的视频，恢复两名羽毛球运动员随时间变化的三维人体 Mesh，并在可靠标定后统一到球场坐标系。项目硬件尚未到位；当前采用公开视频验证软件流程，不能将未来项目相机的内参用于该视频。

当前状态：完成 GVHMR 自定义视频双人 16 帧及 64 帧重建、Mesh 导出和初步质量审计。64 帧实验为 **未标定实验**；未运行完整 517 帧，未完成球场坐标对齐。官方自带示例视频未单独运行。OnlineHMR 目前暂停。

## 2. 代码与环境

- 官方仓库：https://github.com/zju3dv/GVHMR ，分支 `main`，commit `ee960bb6e2ea2d381aa97f08e9b71ef320b624b1`；论文 https://arxiv.org/abs/2409.06662。
- WSL2 Ubuntu 22.04；独立 Conda 环境 `gvhmr`：Python 3.10.22、PyTorch 2.3.0+cu121、torchvision 0.18.0+cu121、PyTorch3D 0.7.6。
- NVIDIA GTX 1650，4 GB 显存。发行版虚拟磁盘、环境与项目数据存放在 D 盘。未修改 DMMR、MUC、MonoTrack 或 OnlineHMR 环境。
- 为双人跟踪、分阶段运行和完整 K 输入增加接口及配套流程，未修改网络结构和训练权重；源码差异及新增文件快照见 `phase2/freeze/`。
- 官方下载遇到配额限制，四个网络权重采用公开镜像，哈希与镜像 LFS 记录一致；官方未提供对应哈希，不能宣称已完成与官方权重的逐字节哈希验证。SMPL/SMPL-X 文件从已有本地模型复制；完整来源见 `weights_manifest.json` 和日志。

## 3. 视频与跟踪

源数据为 Shuttlecock Trajectory Dataset 的 `Test/match1/video/1_05_02.mp4`，517 帧、1280×720、30 FPS。主要测试片段为原视频零起始帧 368–431，共 64 帧；最小测试为 368–383，共 16 帧。输入保留完整场景和原分辨率，没有裁成两个人的独立视频。抽查原视频和片段对应帧的解码像素一致，详见 `phase2/camera/video_identity.json`。

采用官方 `Tracker.track()` 获取多个轨迹，结合已有运动员检测框的重叠和位置选人；既有 bbox 仅辅助选择，不代替官方检测。近端 ID 1、远端 ID 2：均 64/64 帧有检测，选中 ID 无变化。近端 bbox 高度中位数约 211 px（范围约 165–242），远端约 148 px（范围约 132–165）。单一 ID 不能单独证明身份绝无错误；记录仅覆盖该片段。详见 `../results/clip64/tracking_summary.json`。

## 4. 实际相机内参与来源

实际传入模型的 `K_fullimg` 为 float32，near/far 两人全部 64 帧一致，单位为像素：

```text
[[1468.604736328125, 0, 640],
 [0, 1468.604736328125, 360],
 [0, 0, 1]]
```

即 fx = fy = 1468.604736328125，cx = 640，cy = 360。实验准备脚本按官方 `estimate_K()` 的公式 `f = sqrt(width² + height²)`、主点为图像中心，针对 1280×720 生成 `../inputs/intrinsics_ESTIMATED_1280x720.json`。文件中计算值为 1468.6047800548656，加载为 float32 后得到上述模型值。实际预测命令通过 `--intrinsics` 显式读取此 JSON，再构造 `K_fullimg`；预测走文件输入分支，而不是该分支运行时直接调用 `estimate_K()`。

这是仅依据图像尺寸生成的默认估算 K，不是相机标定结果。实验未读取或使用 MonoTrack 相机参数文件；MonoTrack 场地拟合候选 K 缺少独立验证，不能冒充真实 K。依据运行命令及事后重建配置，`f_mm` 为 None；模型输入路径仅读取视频帧数和尺寸，没有使用视频焦距元数据，现存 ffprobe 记录亦未发现焦距字段。两份解析配置为事后依据命令和源码重建，并非当时实时转储。

完整视频 1280×720，`img_ds=1.0`，实际 `resize_transform` 为单位矩阵，K_input 与 K_fullimg 一致；网络内部依旧使用官方人体裁剪及输入尺寸。零畸变是软件测试假设，并无证据证明视频已经去畸变。输入记录见 `../results/clip64/near/intrinsics_used.json` 和 `../results/clip64/far/intrinsics_used.json`。

已实现完整 3×3 K 的接口，并支持经确认的纯全图缩放；一般非等焦或 skew 情况下学习网络的准确度仍未通过实验证实。

## 5. 实际运行与资源

按 tracker → ViTPose → HMR2 特征 → GVHMR → 导出分进程运行，各阶段保存缓存并退出以释放显存；near/far 分别处理。FP32、特征处理 batch size 1，ViTPose 保留翻转测试。

| 阶段 | 参数量 | PyTorch allocated 峰值 MiB | nvidia-smi 采样峰值 MiB |
|---|---:|---:|---:|
| YOLOv8x | 68,229,648 | 541.25 | 732 |
| ViTPose-H | 637,208,849 | 2550.20 | 2764 |
| HMR2.0 特征 | 670,459,037 | 2670.11 | 2890 |
| GVHMR | 40,852,256 | 208.21 | 366 |

64 帧双人成功阶段子进程合计 350.39 秒（含共享跟踪、加载、逐人导出），双人合成另约 59.73 秒。为单次测量，不代表实时性能；nvidia-smi 周期采样可能错过短时峰值，且与 PyTorch 分配口径不同。该配置未出现 OOM，不证明更长序列或默认批量可运行。详细采样见 `resource_summary.txt`、`resource_summary.json` 与 `../logs/`。

## 6. 输出与质量

两人各 64 帧 SMPL-X 参数、Camera-frame/Global-frame Mesh、逐帧 OBJ、参数和顶点 NPZ、重投影及合成视频已保存；每帧 10475 顶点、20908 面，已检查数值有限、帧号和拓扑。详细手指、面部运动未被此流程估计，使用模型默认值；球拍未重建。

| 指标 | 近端 | 远端 |
|---|---:|---:|
| shape beta 跨帧极差 | 0 | 0 |
| Camera-frame 根平移步长中位数（模型米） | 0.06818 | 0.06467 |
| 根平移最大步长（模型米） | 0.19538，375→376 | 0.27352，407→408 |
| 身体关节旋转变化最大值 | 27.40°/帧 | 20.10°/帧 |
| 相对预测 ViTPose 的平均投影残差 | 4.35 px | 2.45 px |
| 同上 P95 | 9.21 px | 6.59 px |

配置本身对序列 shape 求平均，beta 不变不等于体型估计准确。模型米未经过物理尺度验证，深度变化主要产生上述根步长尖峰；far 的二维变化较平滑但深度有较大变化，标为疑似深度抖动，不能单凭该值断言真实运动不可能。ViTPose 是预测而非人工真值，远端像素残差更小不证明三维更准。

近端快速过顶挥拍存在模糊，肩肘腕及头部轮廓局部偏差；远端跨步挥拍中手臂/脚部也有偏差。未见整体网格爆炸或缺肢，但未完成全面自交及解剖学认证。两人的 Camera-frame 逐帧包围盒均分离，排除了已保存两套网格间相交；不代表真实距离或球网/地面接触已验证。缺少可信场地外参和真值，不能报告真实跳高和物理加速度。时序连续不等于三维准确。

## 7. 坐标与场地标定

Camera-frame：相机原点，x 向图像右、y 向下、z 向前。两人使用同一帧号、图像域及 K，可在共同相机坐标约定下合成，但深度分别由模型预测。GVHMR Global-frame 使用各自的人体朝向、轨迹和落地处理，并非共同真实球场系；保存的 camera/global 两套结果也不满足整段单一固定刚体变换。静态相机模式跳过 DPVO，其静态假设不是球场外参。

已整理 18 条既有/候选场地点，均需人工复核；当前平面 Homography 仅用于诊断，非标定结果。后续应以对应视频的独立真实 K、畸变和精确图像点，结合米制场地交点、solvePnP/IPPE 或平面 Homography，使用保留点、正深度和离地控制点验证。若 `X_cam = R X_court + t`，则 `X_court = R^T (X_cam - t)`。当前 K/d 未确认，因此没有求出可信球场外参。

## 8. 已冻结材料与下一阶段

`phase2/freeze/` 保存 commit、官方基线、工作源码、diff、输入、结果、缓存、命令日志及环境配置。六个权重文件重新计算 SHA-256，权重本体保留在原 checkpoint 目录；迁移存档时须一并备份。489 个原始输入/结果/外部脚本保全检查通过。原始运行未完整记录随机种子和 CUDA 确定性状态，不能承诺跨硬件逐位复现。原运行脚本包含固定结果路径，不能直接重跑到原结果目录。

下一步：取得与视频匹配的独立 K/d，完善场线交点标注和外参验证；按相同视频、缓存、模型、权重与参数设计估算 K（A）/真实 K（B）对照。若需去畸变，两组必须在同一图像域，另建共同去畸变的成对实验。B 当前缺少独立真实标定，实验仅有方案、未执行。随后采用人工二维标注或独立三维信息验证动作，逐步扩展视频长度。

## 9. 记录索引

- [第一阶段实验报告](EXPERIMENT_REPORT_ZH.txt)、[运行命令](RUN_COMMANDS.txt)、[环境清单](conda_explicit.txt)、[显存与耗时](resource_summary.txt)
- [第二阶段总索引](phase2/00_README.txt)、[Mesh 质量](phase2/01_MESH_QUALITY_REPORT.txt)、[相机参数](phase2/02_CAMERA_ANALYSIS.txt)、[坐标转换](phase2/03_COORDINATE_TRANSFORMS.txt)、[A/B 方案](phase2/04_AB_EXPERIMENT_PLAN.txt)、[保全核验](phase2/VERIFICATION.json)
- [原图与双人 Mesh 对照视频](../results/clip64/original_vs_two_meshes.mp4)、[双人叠加](../results/clip64/two_players_camera_overlay.mp4)
- [近端关键帧](phase2/quality/near_keyframe_comparison.jpg)、[远端关键帧](phase2/quality/far_keyframe_comparison.jpg)、[跟踪统计](../results/clip64/tracking_summary.json)