# 第一条真实 Rally 的图片与视频说明

输出目录：

`D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001`

本文按该目录当前已有的 PNG 和 MP4 文件说明用途。`video.mp4` 是输入原视频，其余文件是球场诊断、3D 重建或轨迹可视化结果。

## 轨迹与重投影诊断图

| 文件 | 内容与用途 |
|---|---|
| `reprojection_error_curve_baseline_aligned.png` | baseline aligned 结果逐帧重投影误差曲线。横轴是原视频 frame，纵轴是 3D 投影与有效 2D shuttle 检测之间的像素距离；竖线标出 hit frame，并显示均值和中位数。适合展示整体重投影吻合程度及误差较大的时间段。 |
| `reprojection_overlay_examples_baseline_aligned.png` | 从不同误差区间选取的原视频示例帧。黄色圆点是 TrackNetV2 2D 检测，洋红色十字是已保存 3D 点经过 Court3D 投影回图像的位置，白线连接二者；用于直观看投影偏差。 |
| `3d_hit_boundary_overview_baseline_aligned.png` | 15 个 shot 的 3D 轨迹总览。黑色 × 表示 hit frame 前一帧，黑色 ★ 表示 hit frame；两者之间的虚线表示跨 shot 的相邻帧位移。Y 轴仅在图上反向显示，使视频下半场位于近端，CSV 坐标没有改变。 |
| `3d_hit_boundary_local_trajectories_baseline_aligned.png` | 16 个 hit 周围各 ±5 帧的局部 3D 轨迹。蓝色为 hit 前（截至 h−1）的 shot，橙色为从 hit frame h 开始的下一段；适合观察两段轨迹在击球边界附近是否衔接。首尾 hit 因 reconstruction 覆盖范围限制，只有边界一侧的 3D 数据。 |
| `3d_hit_boundary_jump_distances_baseline_aligned.png` | 每个内部 hit 的 frame h−1 到 frame h 的 3D 距离柱状图。红色柱表示距离超过 1 m，绿色柱表示不超过 1 m；1 m 虚线仅作视觉参考，不是模型阈值。 |
| `reprojection_error_baseline.png` | 较早生成的初始 baseline 重投影误差图，生成时尚未采用后来确认的 frame 对齐方式。用于保留历史诊断，不作为当前最终 baseline 图。 |
| `reprojection_error_baseline_corrected_court.png` | 使用修正后 court calibration 生成的早期误差图；当时 3D rows 的 frame mapping 仍有偏移，保留作历史记录。 |
| `reprojection_error_baseline_aligned.png` | 原始 MonoTrack baseline 的 frame 对齐误差图。可与 `reprojection_error_curve_baseline_aligned.png` 对照；后者是后来独立误差可视化脚本生成的 PPT 版本。 |
| `reprojection_error_time_aligned.png` | synthetic 阶段提出的 time-alignment 实验 variant 误差图，不是原始公开 baseline 结果。 |

## 3D 轨迹图

| 文件 | 内容与用途 |
|---|---|
| `reconstructed_3d_baseline.png` | 最早保存的 baseline 3D 总览，生成时还包含源码自动加入的 frame-0 虚拟 shot；仅作历史记录。 |
| `reconstructed_3d_baseline_corrected_court.png` | 使用后来确认的 court calibration 生成的早期 3D 总览；当时输出 rows 仍按错误的截断映射方式写入，不能当作最终对齐结果。 |
| `reconstructed_3d_baseline_aligned.png` | 当前应引用的原始 MonoTrack baseline 3D 总览：真实 shot，输出与原视频 frame 对齐，覆盖 frame 29–452。 |
| `reconstructed_3d_time_aligned.png` | time-alignment ablation variant 的 3D 总览；算法行为不同于原始 baseline，适合做实验对比，不应标作 baseline。 |

## Court 几何诊断图

| 文件 | 内容与用途 |
|---|---|
| `court_geometry_diagnostic.png` | 早期 court 几何诊断 overlay。生成时使用的 court 点顺序后来发现存在问题；仅用于记录错误 calibration 阶段。 |
| `court_geometry_after_reannotation.png` | 按重新确认的顺序标注 court 后生成的球场投影 overlay，用于检查 Court/Court3D 投影线与视频球场线是否重合。 |
| `court_perm_rank1.png` | 穷举 24 种四角排列后排名第一的 court 点排列 overlay；这是定量诊断选出的推荐排列。 |
| `court_perm_rank2.png` | 排名第二的排列 overlay，用来与 rank1 比较。 |
| `court_perm_rank3.png` | 排名第三的排列 overlay，用来与 rank1 比较。 |

## 视频

| 文件 | 内容与用途 |
|---|---|
| `video.mp4` | TrackNetV2 rally 原始输入视频，517 帧、30 fps；其他可视化视频的左侧或背景来源。 |
| `visualization_baseline_aligned.mp4` | 左右分屏视频。左侧为原视频和 2D shuttle 检测；右侧为 baseline aligned 3D 球场、当前 3D 点和轨迹尾迹。无重建结果的 frame 显示 `no 3D reconstruction`。右侧 Y 轴做了显示方向调整，XYZ 数值保持原样。 |
| `visualization_3d_only_baseline_aligned.mp4` | 上一视频的纯 3D 右侧版本，便于单独播放 3D 球场和逐帧轨迹。 |
| `reprojection_overlay_baseline_aligned.mp4` | 原视频逐帧重投影叠加。黄色是有效 2D 检测，洋红色十字是 Court3D 对保存的 3D 点进行重投影的位置，白线表示两者像素差；画面显示 frame、hit 和误差。它只投影已有 3D 结果，不运行 reconstruction。 |

## 当前结果选择提示

查看原始公开实现的真实 rally 结果时，使用文件名带 `baseline_aligned` 的结果。误差视频和误差曲线基于 424 个 3D frame（29–452），其中 393 帧有有效 shuttle 检测；重投影误差 mean 34.018 px、median 17.978 px、max 202.469 px。真实数据没有 3D ground truth，因此这些是 2D 重投影一致性和 shot 边界连续性诊断，不是 3D 真值误差。

带 `time_aligned` 的结果是实验 variant。早期的无后缀、`baseline` 或 `corrected_court` 图保留了之前诊断阶段的输出，存在虚拟 shot、court 顺序或 frame mapping 的历史差异，做当前汇报时应优先使用最新的 aligned 图和视频。
