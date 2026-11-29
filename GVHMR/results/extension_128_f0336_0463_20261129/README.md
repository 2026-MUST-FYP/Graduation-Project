# 128 帧双人实验交付索引

当前是基于估算 K 的非标定实验；原视频帧 336–463（零起始），30 FPS、1280×720。

- [完整中文实验报告和中期报告建议](EXPERIMENT_REPORT_128_ZH.md)
- [指标汇总 CSV](analysis/summary_metrics.csv)；[全部统计与异常帧 JSON](analysis/temporal_statistics.json)
- [128 帧时序诊断图](analysis/temporal_comparison_128.png)；[新旧重叠帧对比图](analysis/overlap_difference.png)
- [12 帧对照图](analysis/12_frame_comparison.png)：每行依次为原图、近端叠加、远端叠加、双人叠加、独立近端白底、独立远端白底；单行高清图见 `analysis/keyframes/*_six_panel.png`。白底均为相机视角，不是额外自由视角。
- [原始视频与双人 Mesh 对照](original_vs_two_meshes.mp4)；[双人叠加视频](two_players_camera_overlay.mp4)；[白底双人视频](two_players_camera_meshes.mp4)
- [近端参数](near/smplx_params_incam.npz)、[远端参数](far/smplx_params_incam.npz)；逐帧 Mesh 在 `near/obj_incam`、`far/obj_incam` 等目录。
- [异常帧输入诊断](analysis/input_event_diagnostics.json)、[深度解码分析](analysis/depth_decode_counterfactual.json)、[轨迹一致性](analysis/track_prior_comparison.json)
- [OBJ 验证](analysis/obj_verification.json)、[视频验证](analysis/video_verification.json)、[K 验证](analysis/K_verification.json)、[旧实验保全](analysis/preservation_check.json)
- [近端重建配置](reconstructed_near_resolved.yaml)、[远端重建配置](reconstructed_far_resolved.yaml)、[跟踪命令](tracking_command.txt)、`*_pose.log` / `*_features.log` / `*_predict.log` / `*_export.log` 和 `combine.log` 的首行记录后续阶段命令。

全部保存的图表基于现有输出；ViTPose 是模型预测，并非 Ground Truth。128 帧只验证该区间，尚未验证完整 517 帧身份连续性和真实场地坐标。