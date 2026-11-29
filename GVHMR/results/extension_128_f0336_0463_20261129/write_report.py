from pathlib import Path
import os,json,csv,hashlib
O=Path(os.environ['GVHMR_EXT_OUT']);A=O/'analysis';R=O.parent.parent
D=json.loads((A/'temporal_statistics.json').read_text());E=json.loads((A/'input_event_diagnostics.json').read_text());Q=json.loads((A/'depth_decode_counterfactual.json').read_text());T=json.loads((A/'track_prior_comparison.json').read_text());S=json.loads((O/'stage_status.json').read_text());C=json.loads((O/'combined_coordinate_check.json').read_text());V=json.loads((A/'obj_verification.json').read_text());P=json.loads((A/'preservation_check.json').read_text())
metric_names=[('root_step_model_units_per_frame','根平移步长','模型单位/帧'),('root_speed_model_units_per_s','根速度','模型单位/秒'),('root_acceleration_model_units_per_s2','根加速度','模型单位/秒²'),('local_joint_step_model_units_per_frame','局部关节逐点步长','模型单位/帧'),('local_joint_accel_model_units_per_s2','局部关节逐点加速度','模型单位/秒²'),('body_rotation_step_deg','身体关节旋转变化','度/帧'),('mesh_camera_mean_vertex_step_model_units','相机系逐帧平均顶点步长','模型单位/帧'),('mesh_root_removed_mean_vertex_step_model_units','去根运动逐帧平均顶点步长','模型单位/帧'),('mesh_root_removed_individual_vertex_step_model_units','去根运动逐顶点步长','模型单位/帧'),('edge_absolute_change_model_units','网格边长绝对变化','模型单位/帧')]
with (A/'summary_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow(['run','player','metric','unit','mean','median','p95','maximum'])
 for run in ['baseline64','extension128']:
  for person in ['near','far']:
   x=D['runs'][run][person]
   for key,name,unit in metric_names:
    v=x[key];w.writerow([run,person,name,unit,*[v[k] for k in ['mean','median','p95','max']]])
def fmt(x):return f'{x:.4f}'
def table(key):
 lines=['| 序列 | 人员 | Mean | Median | P95 | Max |','|---|---|---:|---:|---:|---:|']
 for label in ['baseline64','extension128']:
  for who in ['near','far']:
   x=D['runs'][label][who][key];lines.append('| '+label+' | '+who+' | '+' | '.join(fmt(x[k]) for k in ['mean','median','p95','max'])+' |')
 return '\n'.join(lines)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
frames=E['video_overlap_frame_check'];same=sum(1 for x in frames.values() if x['ok'] and x['max_abs_bgr']==0);near=D['runs']['extension128']['near'];far=D['runs']['extension128']['far'];ov=D['overlap'];stage=sum(x['subprocess_seconds'] for x in S);metrics={}
for p in ['near','far']:
 for st in ['pose','features','predict','export']:
  metrics[p,st]=json.loads((O/f'metrics_{p}_{st}.json').read_text())
reproj={p:metrics[p,'export']['reprojection_vs_ViTPose_not_ground_truth'] for p in ['near','far']}
max_alloc=max(x.get('peak_allocated_bytes',0) for x in metrics.values())/1048576
cmds=[]
for fname in ['track.log','near_pose.log','near_features.log','near_predict.log','near_export.log','far_pose.log','far_features.log','far_predict.log','far_export.log','combine.log']:
 first=(O/'tracking_command.txt').read_text(encoding='utf-8') if fname=='track.log' else (O/fname).read_text(encoding='utf-8-sig',errors='replace').splitlines()[0];cmds.append(f'- `{fname}`：`{first}`')
report=f'''# GVHMR 羽毛球双人 128 帧扩展实验与时序评估

记录时间：2026-11-29（亚洲/上海）。本目录是独立新实验，未覆盖 `results/clip64`；无训练、微调或新增核心模型改动。128 帧成功，未触发 96 帧回退。实验使用**分辨率估算 K**，不是相机或球场标定；所有“模型单位”不应作为经测量的米制结果。

## 1. 实验输入、追踪和 Mesh

原视频 `D:\\毕设\\调研阶段\\test_MonoTrack\\data\\TrackNetV2\\raw\\Shuttlecock-Trajectory-Dataset\\Test\\match1\\video\\1_05_02.mp4`，517 帧、1280×720、30 FPS。新片段为零起始原帧 **336–463**，128 帧，完整画面、原分辨率；包括原 64 帧 368–431。旧新片段的重叠区 **{same}/{len(frames)} 帧**解码 BGR 像素完全一致。新片段 SHA-256：`{P['input_clip_sha256']}`。

历史候选 bbox 表有两个 517 帧的逐帧检测记录，但并不是经验证的 517 帧 GVHMR 身份跟踪，不宣称全视频完成跟踪。本轮在 128 帧重新执行官方 Tracker.track()，根据已有 bbox 匹配人员：near ID1、far ID2；每人 128/128 帧有检测，没有插值补齐的缺失帧。与历史候选框逐帧 IoU 最低分别 {T['near']['prior_iou_min']:.3f}、{T['far']['prior_iou_min']:.3f}，均无低于 0.5 的帧。两人选中 ID 不变，逐帧候选匹配支持连续性；参考框同样来自检测而非人工真值，不能排除所有身份错误。ID 只在各次运行内部有意义。

| 数据 | near | far |
|---|---:|---:|
| 检测帧 | 128/128 | 128/128 |
| Camera-frame OBJ 数量 | 128 | 128 |
| Global-frame OBJ 数量 | 128 | 128 |
| 每帧顶点/三角面 | 10475 / 20908 | 10475 / 20908 |
| 相对预测 ViTPose 平均残差 | {reproj['near']['mean_px']:.2f} px | {reproj['far']['mean_px']:.2f} px |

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
{table('root_step_model_units_per_frame')}

### 根速度（模型单位/秒）
{table('root_speed_model_units_per_s')}

### 根加速度（模型单位/秒²）
{table('root_acceleration_model_units_per_s2')}

### 局部关节位移（模型单位/帧，21 个非根关节与时间合并）
{table('local_joint_step_model_units_per_frame')}

### 局部关节加速度（模型单位/秒²，21 个非根关节与时间合并）
{table('local_joint_accel_model_units_per_s2')}

### 身体关节旋转变化（度/帧，21 关节与时间合并）
{table('body_rotation_step_deg')}

### Camera-frame 平均顶点步长（模型单位/帧）
{table('mesh_camera_mean_vertex_step_model_units')}

### 去除 pelvis 平移与根旋转后的平均顶点步长（模型单位/帧）
{table('mesh_root_removed_mean_vertex_step_model_units')}

局部 Mesh 变化仍包含关节转动、蒙皮和 shape 的影响，不能全部叫作表面异常形变。逐帧、逐顶点和边长绝对变化统计见 `analysis/temporal_statistics.json` 和 `summary_metrics.csv`。最大局部关节加速度：128 near 的 {near['local_joint_accel_max_event']['joint']}，中心帧 {near['local_joint_accel_max_event']['center_frame']}；far 的 {far['local_joint_accel_max_event']['joint']}，中心帧 {far['local_joint_accel_max_event']['center_frame']}。最大身体旋转变化 near {near['body_rotation_max_event']['joint']} {near['body_rotation_max_event']['frame_from']}→{near['body_rotation_max_event']['frame_to']}，{near['body_rotation_max_event']['degrees']:.2f}°；far {far['body_rotation_max_event']['joint']} {far['body_rotation_max_event']['frame_from']}→{far['body_rotation_max_event']['frame_to']}，{far['body_rotation_max_event']['degrees']:.2f}°。它们处于快速动作，不可仅凭数值认定错误。

shape 在每个运行、每个人的时间内范围均为 0；源码 `avgbeta=true` 主动对序列求均值，说明固定形状来自配置，不是动态恢复体型。不同序列重叠帧的 shape beta 最大差 near={ov['near']['same_frame_beta_difference_max']:.4f}、far={ov['far']['same_frame_beta_difference_max']:.4f}（无单位），说明每段内恒定不等于跨段一致或准确。

## 4. 两处原有异常及扩展区间新问题

- **near 375→376**：旧 64 根步长 {D['runs']['baseline64']['near']['root_step_max_event']['value']:.4f}，新 128 为 {near['root_step_max_event']['value']:.4f}；两帧均有检测、选中 ID1。旧运行 bbox 尺度仅变约 {E['events']['old64_near']['box_delta_xys'][2]:.2f} px，但预测相机尺度变化 {E['events']['old64_near']['pred_scale_delta']:.4f}，相机深度变化 {Q['old64_near']['actual_delta']:.4f} 模型单位。可见关键点的平均位移约 {E['events']['old64_near']['keypoint_motion_px_visible_mean']:.2f} px，最大约 {E['events']['old64_near']['keypoint_motion_px_visible_max']:.2f} px；画面存在快速挥拍，不能排除真实快速动作或 2D 误差。
- **far 407→408**：旧根步长 {D['runs']['baseline64']['far']['root_step_max_event']['value']:.4f}，新运行该帧对约 {next(z[2] for z in far['root_step_screening']['top5_pairs'] if z[0]==407):.4f}；两帧均被 ID2 检测，旧运行 bbox 尺度变化 {E['events']['old64_far']['box_delta_xys'][2]:.2f} px、预测相机尺度变化 {E['events']['old64_far']['pred_scale_delta']:.4f}，可见关键点平均位移 {E['events']['old64_far']['keypoint_motion_px_visible_mean']:.2f} px。代码深度 `z=2fx/(s*b)`；反事实固定旧框仅改变尺度得到 z 变化约 {Q['old64_far']['scale_only_holding_bbox_before']:.3f}，固定旧尺度仅改变框得到约 {Q['old64_far']['bbox_only_holding_scale_before']:.3f}，共同变化约 {Q['old64_far']['actual_delta']:.3f} 模型单位。两因素非线性交互，反事实不能直接相加，也不能单独判定任一因素错误。
- **far 452→453**：128 帧扩展中新的最大根步长 {far['root_step_max_event']['value']:.4f}，已纳入关键帧供复核。

新旧异常帧均来自逐帧相同的原始像素；预测输出的相机平移与导出的参数逐元素一致（四组最大差为 0），故不支持“参数导出造成跳变”。Camera-frame 平移是在静态 Global-frame 后处理之前解码；这不排除其他前处理、模型、动作或真实深度变化的共同影响。保守 MAD 筛查（median+6×1.4826×MAD）无越阈根帧，不表示质量合格；已另列每段 top 5 和人工复核帧。未实施独立动作真值测量，不能断言根因。

## 5. 新旧重叠区对比

在 368–431 帧，新旧相机根平移差异中位数 near {ov['near']['same_frame_camera_translation_difference']['median']:.4f}、far {ov['far']['same_frame_camera_translation_difference']['median']:.4f} 模型单位；去除 pelvis 平移和根旋转后，逐帧平均顶点差异中位数 near {ov['near']['per_frame_mean_vertex_difference_root_removed']['median']:.4f}、far {ov['far']['per_frame_mean_vertex_difference_root_removed']['median']:.4f}。跟踪框和 ViTPose 特征也分别重算，重叠区 bbox 中心差异中位数 near {E['overlap_input_comparison']['near']['bbox_center_difference_px_median_max'][0]:.3f} px、far {E['overlap_input_comparison']['far']['bbox_center_difference_px_median_max'][0]:.3f} px。因此观察到的是整个流程与上下文改变后的差异，不能只归因于序列长度，也不能判断哪次更准确。静态 world 输出采用逐人独立处理，不应直接视为共同球场坐标。

## 6. 性能及失败情况

| 阶段 | near | far |
|---|---:|---:|
| ViTPose 子进程 | {next(x['subprocess_seconds'] for x in S if x['player']=='near' and x['stage']=='pose'):.2f} s | {next(x['subprocess_seconds'] for x in S if x['player']=='far' and x['stage']=='pose'):.2f} s |
| HMR2 特征子进程 | {next(x['subprocess_seconds'] for x in S if x['player']=='near' and x['stage']=='features'):.2f} s | {next(x['subprocess_seconds'] for x in S if x['player']=='far' and x['stage']=='features'):.2f} s |
| GVHMR 预测子进程（含加载） | {next(x['subprocess_seconds'] for x in S if x['player']=='near' and x['stage']=='predict'):.2f} s | {next(x['subprocess_seconds'] for x in S if x['player']=='far' and x['stage']=='predict'):.2f} s |
| 其中模型 predict 计时 | {metrics['near','predict']['predict_seconds']:.2f} s | {metrics['far','predict']['predict_seconds']:.2f} s |
| 导出子进程 | {next(x['subprocess_seconds'] for x in S if x['player']=='near' and x['stage']=='export'):.2f} s | {next(x['subprocess_seconds'] for x in S if x['player']=='far' and x['stage']=='export'):.2f} s |

以上八个子进程合计 {stage:.2f} s，不含共享跟踪；共享跟踪记录的 worker 时间 35.60 s（与子进程计时口径不同，勿直接当作同口径总耗时）。双人合成 worker {C['elapsed_seconds']:.2f} s，外层子进程 {json.loads((O/'nvidia_smi_combine.json').read_text())['subprocess_seconds']:.2f} s。PyTorch allocated 峰值 {max_alloc:.2f} MiB（HMR2），nvidia-smi 周期采样峰值 2890 MiB；两者口径不同，采样会漏短峰。跟踪阶段本次只有 PyTorch 峰值，无 nvidia-smi 同步采样。全部阶段成功，无 OOM；单次计时不代表实时性。

## 7. 图像、视频与失败帧

`analysis/12_frame_comparison.png` 和 `analysis/keyframes/` 包含原图、双人叠加、近端及远端分别渲染的白底 Camera-frame 视角；白底不是自由旋转的其他视角。包含挥拍、跨步及原异常对、扩展最大值、458 检测框重叠候选等，图中保留缺陷。458 帧框重叠不等同于已确认身体相互遮挡；当前没有人工标注证实遮挡，因此未把它宣称为遮挡成功案例。

`original_vs_two_meshes.mp4` 为组会对照视频，`two_players_camera_overlay.mp4` 为双人叠加，`two_players_camera_meshes.mp4` 为白底双人结果。上述仅展示共同相机约定，不是可信球场坐标。

## 8. 复现与中期报告建议

- 实验 commit `{P['git_commit']}`；新增内容未改核心模型。参考 `reconstructed_near_resolved.yaml` / `reconstructed_far_resolved.yaml`：根据当时相同配置代码和命令事后重建，非实时配置转储。精确每阶段命令见对应日志首行；`run_extension.py` 与 `run_combine.py` 保存执行步骤。注意脚本写入本目录，重放前必须改为新目录，避免覆盖。
- 环境：WSL2 Ubuntu 22.04，独立 Conda gvhmr，Python 3.10.22、PyTorch 2.3.0+cu121、torchvision 0.18.0+cu121、PyTorch3D 0.7.6；FP32、batch=1、img_ds=1.0，静态相机。配置与网络权重沿用旧实验；权重哈希和源码保全见 `analysis/preservation_check.json`，原权重需另行备份。
- §4 Implementation Progress：官方方法、分阶段 4GB 推理、完整场景两人跟踪、128 帧 SMPL-X 参数/网格与共同 Camera-frame 可视化；明确 K 为估算。
- §5 Preliminary Verification and Evaluation：64/128 跟踪、拓扑、资源统计，根/局部时序、关键帧、两处深度诊断和重叠帧差异；二维参照非 GT，不能宣称 3D 精度。
- §6 Risks and Next Stage：真实 K/d 与球场外参缺失、深度跳变、快速动作误差、跨序列 shape 和轨迹差异、视觉遮挡未充分覆盖、完整 517 帧和身份连续性未验证、4GB 余量及单次耗时限制。下一步获取适配项目相机的真实标定视频，加入人工 2D/独立 3D 真值与长序列实验。
- 技术路线仍可采用 SMPL-X 和 GVHMR 作为候选基线；表述应明确固定相机假设、逐人重建及未标定深度，后接独立相机/球场标定与评估，不应把当前 World-frame 写成球场坐标，也不应声称已经完成准确三维运动捕捉。

## 9. 执行命令原文

'''+'\n'.join(cmds)+'\n'
(O/'EXPERIMENT_REPORT_128_ZH.md').write_text(report,encoding='utf-8');print('wrote report and CSV')