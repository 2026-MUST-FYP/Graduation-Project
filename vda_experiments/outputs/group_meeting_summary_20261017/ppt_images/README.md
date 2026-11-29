# 组会 PPT 图片目录

本目录的 16 张 PNG 是**已有实验图的原样副本**，方便直接插入 PPT；未重新绘制、裁剪或修改色标。数值和解释请以 [组会实验总结](../GROUP_MEETING_SUMMARY.md)及对应原报告为准。建议按下表顺序选图，不必全部放入主讲页。

| 建议页 | PPT 可插入文件 | 图上应注明的结论和限制 | 原始图 |
|---|---|---|---|
| 1 输入与环境 | [官方示例预览](vda_example_preview.png) | VDA 流程验证；伪彩色不是真值 | `outputs/official_example/preview.png` |
| 1 输入与环境 | [比赛视频预览](vda_rally_preview.png) | 392/FP32 完整视频输出；网络输入 700×392、保存回 1280×720 | `outputs/real_rally_001/preview.png` |
| 2 MonoTrack 球场 | [球场几何叠加](mono_court_geometry.png) | 使用当前重新标注的球场图；投影对齐不等于独立物理标定 | `real_rally_001/court_geometry_after_reannotation.png` |
| 3 MonoTrack 轨迹 | [正式基线 3D 轨迹](mono_3d_baseline_aligned.png) | `baseline_aligned`，原帧 29–452；非真实三维轨迹标注 | `real_rally_001/reconstructed_3d_baseline_aligned.png` |
| 3 MonoTrack 轨迹 | [重投影误差曲线](mono_reprojection_curve.png) | 393 个可计算帧，中位数 17.978 px；纵轴为像素误差 | `real_rally_001/reprojection_error_curve_baseline_aligned.png` |
| 3 MonoTrack 轨迹 | [重投影实例](mono_reprojection_examples.png) | 2D 点与三维重投影之间的偏差示例；看图例颜色 | `real_rally_001/reprojection_overlay_examples_baseline_aligned.png` |
| 3 MonoTrack 轨迹 | [击球边界跳变](mono_hit_boundary_jumps.png) | 内部击球帧前后 3D 位移；大跳变不能解释为真实瞬时运动 | `real_rally_001/3d_hit_boundary_jump_distances_baseline_aligned.png` |
| 4 羽毛球尺度 | [RGB 392/518 缩放](vda_rgb_resolution.png) | 亮斑缩放到几像素；不是精确球头分割 | `outputs/shuttle_diagnostic_20261016/rgb_resolution_comparison.png` |
| 4 羽毛球尺度 | [球位局部深度差](vda_local_residual.png) | 部分帧响应增强、部分减弱；每行色标须单独看 | `outputs/shuttle_diagnostic_20261016/local_residual_comparison.png` |
| 5 无球对照 | [残差分布](vda_control_distribution.png) | 球位与无球背景分布重叠；不能用非零残差宣称识别成功 | `outputs/shuttle_background_control_20261016/residual_distributions.png` |
| 5 无球对照 | [关键帧残差](vda_control_keyframes.png) | 同帧球/对照共用色标，不同行不能只凭颜色比较 | `outputs/shuttle_background_control_20261016/keyframe_residual_maps.png` |
| 6 双方法比较 | [MonoTrack 与 VDA 深度曲线](mono_vda_depth_curves.png) | 按帧号对齐，相机光轴 Z 对 VDA 球点像素；两者都不是真值 | `outputs/monotrack_vda_comparison_20261016/depth_and_difference_curves.png` |
| 7 时间与上下文 | [三组逐帧曲线](vda_temporal_curves.png) | 全视频 392 / 短片 392 / 短片 518；阴影为官方窗口融合区 | `outputs/vda_temporal_context_20261017/presentation_depth_curves.png` |
| 7 时间与上下文 | [同帧上下文差曲线](vda_context_differences.png) | 同 392 球点与局部背景一起变化；不是纯全图偏移 | `outputs/vda_temporal_context_20261017/presentation_context_differences.png` |
| 7 时间与上下文 | [空间差异图](vda_context_maps.png) | 同帧同分辨率的空间差异；红叉是球坐标代理点 | `outputs/vda_temporal_context_20261017/presentation_context_maps.png` |
| 7 时间与上下文 | [相邻帧变化](vda_adjacent_changes.png) | 固定 RGB 近乎不变位置的变化较小；平滑不等于准确 | `outputs/vda_temporal_context_20261017/presentation_adjacent_changes.png` |

MonoTrack 原始图均来自 `D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001`。展示时避免使用该目录中较早、未对齐的 `baseline` / `corrected_court` 图冒充当前正式基线。
