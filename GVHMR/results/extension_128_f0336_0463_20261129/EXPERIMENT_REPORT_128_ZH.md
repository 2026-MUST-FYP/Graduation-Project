# GVHMR 羽毛球双人 128 帧扩展实验与时序评估

记录时间：2026-11-29（亚洲/上海）。本目录是独立新实验，未覆盖 `results/clip64`；无训练、微调或新增核心模型改动。128 帧成功，未触发 96 帧回退。实验使用**分辨率估算 K**，不是相机或球场标定；所有“模型单位”不应作为经测量的米制结果。

## 1. 实验输入、追踪和 Mesh

原视频 `D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\raw\Shuttlecock-Trajectory-Dataset\Test\match1\video\1_05_02.mp4`，517 帧、1280×720、30 FPS。新片段为零起始原帧 **336–463**，128 帧，完整画面、原分辨率；包括原 64 帧 368–431。旧新片段的重叠区 **64/64 帧**解码 BGR 像素完全一致。新片段 SHA-256：`917b12339924ab262d4b7d6256c09d6226d5d8b16af6e7c98b2984f98557a031`。

历史候选 bbox 表有两个 517 帧的逐帧检测记录，但并不是经验证的 517 帧 GVHMR 身份跟踪，不宣称全视频完成跟踪。本轮在 128 帧重新执行官方 Tracker.track()，根据已有 bbox 匹配人员：near ID1、far ID2；每人 128/128 帧有检测，没有插值补齐的缺失帧。与历史候选框逐帧 IoU 最低分别 0.851、0.826，均无低于 0.5 的帧。两人选中 ID 不变，逐帧候选匹配支持连续性；参考框同样来自检测而非人工真值，不能排除所有身份错误。ID 只在各次运行内部有意义。

| 数据 | near | far |
|---|---:|---:|
| 检测帧 | 128/128 | 128/128 |
| Camera-frame OBJ 数量 | 128 | 128 |
| Global-frame OBJ 数量 | 128 | 128 |
| 每帧顶点/三角面 | 10475 / 20908 | 10475 / 20908 |
| 相对预测 ViTPose 平均残差 | 4.11 px | 2.53 px |

四组共 512 个 OBJ 已逐个检查文件名、顶点数、面数，全部通过。ViTPose 本身是预测，不是 Ground Truth；两人像素尺度不同，不以较低残差证明更准。重建不估计详细手指、面部动作及球拍。

## 2. 相机 K 是否真正使用

输入为 `../../inputs/intrinsics_ESTIMATED_1280x720.json`（从项目根路径为 `inputs/intrinsics_ESTIMATED_1280x720.json`），实际 float32：

```text
[[1468.604736328125, 0, 640],
 [0, 1468.604736328125, 360],
 [0, 0, 1]]
```

其数值按 `sqrt(1280²+720²)` 与图像中心生成，随后由 `--intrinsics` 显式输入；f_mm=None，尺寸不变，未使用 MonoTrack 相机 K，零畸变仅是软件假设。代码路径：`staged_badminton.py::predict` → `demo.py::load_data_dict` → `DemoPL.predict` → `Pipeline.forward`。`compute_bbox_info_bedlam` 使用完整 K 的逆求 bbox 中心光线并以 fx 归一化框尺度，作为网络条件；`compute_transl_full_cam` 使用 fx、K 的逆、预测相机尺度和框中心计算 camera translation。它还影响随后相机空间 Mesh/投影及依赖相机结果的静态后处理；不保证未知畸变或任意 K 下的模型精度。完整推理使用 K；没有为本次扩展修改核心代码。

`max_len=120` 不是硬性长度上限：`relative_transformer.py` 对 L>120 创建局部注意力掩码。128 帧按现有实现直接预测，不额外分窗拼接；128 帧和 64 帧的上下文/注意力条件并不相同。

## 3. 时间连续性计算和量化表

统一 30 FPS。根步长为相邻相机系 SMPL-X `transl` 的欧氏距离；速度为一阶差分 ×30，加速度为中心二阶差分 ×900。它是数值差分，对抖动敏感；`transl` 不是精确的 pelvis 位置。身体局部指标以保存的 pelvis 为原点，对 21 个非根 SMPL-X 关节减 pelvis 后去掉根旋转；局部坐标本身随根旋转，故其加速度是非惯性坐标下的诊断量，不是真实生物力学加速度。关节位移/加速度与身体关节旋转表将全部帧和关节的值合并统计；网格表先对每一对帧的全部顶点求平均，再按时间汇总。所有三维单位均为模型坐标、尚未标定，不能当成真实世界单位或精度。

### 根平移步长（模型单位/帧）
| 序列 | 人员 | Mean | Median | P95 | Max |
|---|---|---:|---:|---:|---:|
| baseline64 | near | 0.0786 | 0.0682 | 0.1550 | 0.1954 |
| baseline64 | far | 0.0807 | 0.0647 | 0.1667 | 0.2735 |
| extension128 | near | 0.0688 | 0.0589 | 0.1512 | 0.2194 |
| extension128 | far | 0.0807 | 0.0648 | 0.1815 | 0.2685 |

### 根速度（模型单位/秒）
| 序列 | 人员 | Mean | Median | P95 | Max |
|---|---|---:|---:|---:|---:|
| baseline64 | near | 2.3593 | 2.0454 | 4.6500 | 5.8613 |
| baseline64 | far | 2.4220 | 1.9402 | 5.0009 | 8.2057 |
| extension128 | near | 2.0638 | 1.7665 | 4.5365 | 6.5818 |
| extension128 | far | 2.4209 | 1.9444 | 5.4446 | 8.0546 |

### 根加速度（模型单位/秒²）
| 序列 | 人员 | Mean | Median | P95 | Max |
|---|---|---:|---:|---:|---:|
| baseline64 | near | 47.0190 | 36.3430 | 126.0244 | 186.3224 |
| baseline64 | far | 58.8220 | 39.8741 | 135.0011 | 247.3913 |
| extension128 | near | 43.6251 | 29.0423 | 120.9147 | 176.9827 |
| extension128 | far | 55.2867 | 36.0178 | 132.1561 | 244.1813 |

### 局部关节位移（模型单位/帧，21 个非根关节与时间合并）
| 序列 | 人员 | Mean | Median | P95 | Max |
|---|---|---:|---:|---:|---:|
| baseline64 | near | 0.0265 | 0.0149 | 0.0911 | 0.2445 |
| baseline64 | far | 0.0160 | 0.0098 | 0.0541 | 0.1534 |
| extension128 | near | 0.0215 | 0.0125 | 0.0754 | 0.2202 |
| extension128 | far | 0.0191 | 0.0118 | 0.0645 | 0.1538 |

### 局部关节加速度（模型单位/秒²，21 个非根关节与时间合并）
| 序列 | 人员 | Mean | Median | P95 | Max |
|---|---|---:|---:|---:|---:|
| baseline64 | near | 10.4493 | 6.0052 | 35.7641 | 114.0330 |
| baseline64 | far | 6.2900 | 3.7200 | 21.6219 | 77.5074 |
| extension128 | near | 8.8662 | 4.9203 | 30.5822 | 106.5376 |
| extension128 | far | 7.5676 | 4.5371 | 26.4706 | 76.6682 |

### 身体关节旋转变化（度/帧，21 关节与时间合并）
| 序列 | 人员 | Mean | Median | P95 | Max |
|---|---|---:|---:|---:|---:|
| baseline64 | near | 3.2661 | 2.3493 | 9.5231 | 27.3965 |
| baseline64 | far | 1.8382 | 1.2599 | 5.6434 | 20.1043 |
| extension128 | near | 2.7983 | 1.9157 | 8.2104 | 29.9998 |
| extension128 | far | 2.1129 | 1.4098 | 6.6184 | 19.7717 |

### Camera-frame 平均顶点步长（模型单位/帧）
| 序列 | 人员 | Mean | Median | P95 | Max |
|---|---|---:|---:|---:|---:|
| baseline64 | near | 0.0825 | 0.0746 | 0.1657 | 0.1836 |
| baseline64 | far | 0.0847 | 0.0670 | 0.1727 | 0.2673 |
| extension128 | near | 0.0729 | 0.0620 | 0.1518 | 0.2102 |
| extension128 | far | 0.0836 | 0.0682 | 0.1873 | 0.2678 |

### 去除 pelvis 平移与根旋转后的平均顶点步长（模型单位/帧）
| 序列 | 人员 | Mean | Median | P95 | Max |
|---|---|---:|---:|---:|---:|
| baseline64 | near | 0.0263 | 0.0256 | 0.0440 | 0.0570 |
| baseline64 | far | 0.0158 | 0.0138 | 0.0304 | 0.0370 |
| extension128 | near | 0.0217 | 0.0205 | 0.0414 | 0.0576 |
| extension128 | far | 0.0189 | 0.0187 | 0.0308 | 0.0369 |

局部 Mesh 变化仍包含关节转动、蒙皮和 shape 的影响，不能全部叫作表面异常形变。逐帧、逐顶点和边长绝对变化统计见 `analysis/temporal_statistics.json` 和 `summary_metrics.csv`。最大局部关节加速度：128 near 的 right_wrist，中心帧 373；far 的 left_foot，中心帧 387。最大身体旋转变化 near right_elbow 371→372，30.00°；far left_knee 385→386，19.77°。它们处于快速动作，不可仅凭数值认定错误。

shape 在每个运行、每个人的时间内范围均为 0；源码 `avgbeta=true` 主动对序列求均值，说明固定形状来自配置，不是动态恢复体型。不同序列重叠帧的 shape beta 最大差 near=0.3382、far=0.3095（无单位），说明每段内恒定不等于跨段一致或准确。

## 4. 两处原有异常及扩展区间新问题

- **near 375→376**：旧 64 根步长 0.1954，新 128 为 0.2194；两帧均有检测、选中 ID1。旧运行 bbox 尺度仅变约 -1.03 px，但预测相机尺度变化 0.0230，相机深度变化 -0.1883 模型单位。可见关键点的平均位移约 3.92 px，最大约 21.18 px；画面存在快速挥拍，不能排除真实快速动作或 2D 误差。
- **far 407→408**：旧根步长 0.2735，新运行该帧对约 0.2612；两帧均被 ID2 检测，旧运行 bbox 尺度变化 -10.83 px、预测相机尺度变化 0.0667，可见关键点平均位移 3.91 px。代码深度 `z=2fx/(s*b)`；反事实固定旧框仅改变尺度得到 z 变化约 -1.027，固定旧尺度仅改变框得到约 0.811，共同变化约 -0.271 模型单位。两因素非线性交互，反事实不能直接相加，也不能单独判定任一因素错误。
- **far 452→453**：128 帧扩展中新的最大根步长 0.2685，已纳入关键帧供复核。

新旧异常帧均来自逐帧相同的原始像素；预测输出的相机平移与导出的参数逐元素一致（四组最大差为 0），故不支持“参数导出造成跳变”。Camera-frame 平移是在静态 Global-frame 后处理之前解码；这不排除其他前处理、模型、动作或真实深度变化的共同影响。保守 MAD 筛查（median+6×1.4826×MAD）无越阈根帧，不表示质量合格；已另列每段 top 5 和人工复核帧。未实施独立动作真值测量，不能断言根因。

## 5. 新旧重叠区对比

在 368–431 帧，新旧相机根平移差异中位数 near 0.0485、far 0.0289 模型单位；去除 pelvis 平移和根旋转后，逐帧平均顶点差异中位数 near 0.0093、far 0.0103。跟踪框和 ViTPose 特征也分别重算，重叠区 bbox 中心差异中位数 near 0.060 px、far 0.125 px。因此观察到的是整个流程与上下文改变后的差异，不能只归因于序列长度，也不能判断哪次更准确。静态 world 输出采用逐人独立处理，不应直接视为共同球场坐标。

## 6. 性能及失败情况

| 阶段 | near | far |
|---|---:|---:|
| ViTPose 子进程 | 106.86 s | 91.64 s |
| HMR2 特征子进程 | 92.15 s | 103.80 s |
| GVHMR 预测子进程（含加载） | 27.80 s | 29.60 s |
| 其中模型 predict 计时 | 3.68 s | 2.63 s |
| 导出子进程 | 88.77 s | 90.00 s |

以上八个子进程合计 630.62 s，不含共享跟踪；共享跟踪记录的 worker 时间 35.60 s（与子进程计时口径不同，勿直接当作同口径总耗时）。双人合成 worker 139.73 s，外层子进程 155.86 s。PyTorch allocated 峰值 2670.11 MiB（HMR2），nvidia-smi 周期采样峰值 2890 MiB；两者口径不同，采样会漏短峰。跟踪阶段本次只有 PyTorch 峰值，无 nvidia-smi 同步采样。全部阶段成功，无 OOM；单次计时不代表实时性。

## 7. 图像、视频与失败帧

`analysis/12_frame_comparison.png` 和 `analysis/keyframes/` 包含原图、双人叠加、近端及远端分别渲染的白底 Camera-frame 视角；白底不是自由旋转的其他视角。包含挥拍、跨步及原异常对、扩展最大值、458 检测框重叠候选等，图中保留缺陷。458 帧框重叠不等同于已确认身体相互遮挡；当前没有人工标注证实遮挡，因此未把它宣称为遮挡成功案例。

`original_vs_two_meshes.mp4` 为组会对照视频，`two_players_camera_overlay.mp4` 为双人叠加，`two_players_camera_meshes.mp4` 为白底双人结果。上述仅展示共同相机约定，不是可信球场坐标。

## 8. 复现与中期报告建议

- 实验 commit `ee960bb6e2ea2d381aa97f08e9b71ef320b624b1`；新增内容未改核心模型。参考 `reconstructed_near_resolved.yaml` / `reconstructed_far_resolved.yaml`：根据当时相同配置代码和命令事后重建，非实时配置转储。精确每阶段命令见对应日志首行；`run_extension.py` 与 `run_combine.py` 保存执行步骤。注意脚本写入本目录，重放前必须改为新目录，避免覆盖。
- 环境：WSL2 Ubuntu 22.04，独立 Conda gvhmr，Python 3.10.22、PyTorch 2.3.0+cu121、torchvision 0.18.0+cu121、PyTorch3D 0.7.6；FP32、batch=1、img_ds=1.0，静态相机。配置与网络权重沿用旧实验；权重哈希和源码保全见 `analysis/preservation_check.json`，原权重需另行备份。
- §4 Implementation Progress：官方方法、分阶段 4GB 推理、完整场景两人跟踪、128 帧 SMPL-X 参数/网格与共同 Camera-frame 可视化；明确 K 为估算。
- §5 Preliminary Verification and Evaluation：64/128 跟踪、拓扑、资源统计，根/局部时序、关键帧、两处深度诊断和重叠帧差异；二维参照非 GT，不能宣称 3D 精度。
- §6 Risks and Next Stage：真实 K/d 与球场外参缺失、深度跳变、快速动作误差、跨序列 shape 和轨迹差异、视觉遮挡未充分覆盖、完整 517 帧和身份连续性未验证、4GB 余量及单次耗时限制。下一步获取适配项目相机的真实标定视频，加入人工 2D/独立 3D 真值与长序列实验。
- 技术路线仍可采用 SMPL-X 和 GVHMR 作为候选基线；表述应明确固定相机假设、逐人重建及未标定深度，后接独立相机/球场标定与评估，不应把当前 World-frame 写成球场坐标，也不应声称已经完成准确三维运动捕捉。

## 9. 执行命令原文

- `track.log`：`wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 -u -m tools.demo.staged_badminton --stage track --video '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4' --run-dir '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129' --player near --prior '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv' --intrinsics '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json' --original-start 336 --batch-size 1`
- `near_pose.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.staged_badminton', '--stage', 'pose', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--player', 'near', '--prior', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv', '--intrinsics', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json', '--original-start', '336', '--batch-size', '1']`
- `near_features.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.staged_badminton', '--stage', 'features', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--player', 'near', '--prior', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv', '--intrinsics', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json', '--original-start', '336', '--batch-size', '1']`
- `near_predict.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.staged_badminton', '--stage', 'predict', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--player', 'near', '--prior', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv', '--intrinsics', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json', '--original-start', '336', '--batch-size', '1']`
- `near_export.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.staged_badminton', '--stage', 'export', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--player', 'near', '--prior', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv', '--intrinsics', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json', '--original-start', '336', '--batch-size', '1']`
- `far_pose.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.staged_badminton', '--stage', 'pose', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--player', 'far', '--prior', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv', '--intrinsics', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json', '--original-start', '336', '--batch-size', '1']`
- `far_features.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.staged_badminton', '--stage', 'features', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--player', 'far', '--prior', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv', '--intrinsics', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json', '--original-start', '336', '--batch-size', '1']`
- `far_predict.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.staged_badminton', '--stage', 'predict', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--player', 'far', '--prior', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv', '--intrinsics', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json', '--original-start', '336', '--batch-size', '1']`
- `far_export.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.staged_badminton', '--stage', 'export', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--player', 'far', '--prior', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/prior_bbox_and_blur.csv', '--intrinsics', '/mnt/d/毕设/调研阶段/splm/GVHMR/inputs/intrinsics_ESTIMATED_1280x720.json', '--original-start', '336', '--batch-size', '1']`
- `combine.log`：`COMMAND ['wsl', '-d', 'Ubuntu-22.04', '--cd', '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR', '--', '/home/zp/gvhmr-conda/envs/gvhmr/bin/python', '-B', '-X', 'utf8', '-u', '-m', 'tools.demo.combine_badminton', '--run-dir', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129', '--video', '/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129/clip_128_fullscene_lossless.mp4']`
