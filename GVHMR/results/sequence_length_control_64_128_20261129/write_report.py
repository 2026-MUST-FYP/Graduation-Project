from pathlib import Path
import os,json
O=Path(os.environ['GVHMR_CONTROL_OUT']);D=O/'analysis';X=json.loads((D/'comparison.json').read_text(encoding='utf-8'));I=json.loads((O/'input_preflight.json').read_text(encoding='utf-8'));V=json.loads((D/'control_verification.json').read_text(encoding='utf-8'));W=json.loads((D/'preservation_verification.json').read_text(encoding='utf-8'));Q=json.loads((D/'pre_ik_comparison.json').read_text(encoding='utf-8'));assert V['all_pass'] and W['status']=='PASS'
M={who:json.loads((O/who/'predict_metrics.json').read_text(encoding='utf-8')) for who in ['near','far']}
G={who:json.loads((O/who/'geometry_metrics.json').read_text(encoding='utf-8')) for who in ['near','far']}
assert all(M[who]['repeat_pass'] and M[who]['archive_replay_pass'] for who in M)
def f(x,n=4):return f'{x:.{n}f}'
def row(name,obj):return f"| {name} | {f(obj['mean'])} | {f(obj['median'])} | {f(obj['p95'])} | {f(obj['maximum'])} |"
def table(metric):
 lines=['| 运动员 | Mean | Median | P95 | Maximum |','|---|---:|---:|---:|---:|']
 for who in ['near','far']:lines.append(row(who,X['players'][who][metric]))
 return '\n'.join(lines)
def axis_table(kind):
 lines=['| 运动员 | 轴 | Mean | Median | P95 | Maximum | Minimum |','|---|---|---:|---:|---:|---:|---:|']
 for who in ['near','far']:
  for axis in 'xyz':
   v=X['players'][who][kind][axis];lines.append(f"| {who} | {axis.upper()} | "+' | '.join(f(v[k]) for k in ['mean','median','p95','maximum','minimum'])+' |')
 return '\n'.join(lines)
def pair_table(a,b):
 lines=['| 运动员 | 组 | Mean | Median | P95 | Maximum |','|---|---|---:|---:|---:|---:|']
 for who in ['near','far']:
  for label,key in [('A 64',a),('B 128',b)]:
   x=X['players'][who][key];lines.append(f'| {who} | {label} | '+' | '.join(f(x[k]) for k in ['mean','median','p95','maximum'])+' |')
 return '\n'.join(lines)
cmd=[]
for who in ['near','far']:
 for n in ['predict.log','geometry.log']:
  cmd.append(f"- {who}/{n}: `"+(O/who/n).read_text(encoding='utf-8').splitlines()[0]+'`')
def peak(who,name):
 z=json.loads((O/who/name).read_text(encoding='utf-8'));v=[]
 for e in z['samples']:
  try:v.append(float(e['raw'].split(',')[1]))
  except (ValueError,IndexError,KeyError):pass
 return max(v) if v else None
R=f'''# GVHMR 序列长度受控实验：64 帧与 128 帧

记录日期：2026-11-29。实验目录 `results/sequence_length_control_64_128_20261129`；零起始原视频帧号。**所有三维位置/顶点值为模型单位，尚未验证为真实米制值；K 为分辨率估算值，零畸变仅为假设。**

## 1. 结论与适用范围

在本段视频和两名运动员上，A、B 的共同 64 帧逐帧上游输入严格一致，B 的重复预测及与已归档 128 帧预测的 SMPL 参数逐元素一致，归档重放顶点及投影差也为 0。**改变序列范围后仍观察到可测、且远大于本次重复试验数值差的根深度、身体姿态、Mesh 和 shape 变化。** 其中 21 个身体关节在后处理前的旋转就已变化，说明差异不完全由 shape 平均或 IK 造成。

这里“可测变化”不是跨数据集统计显著性，也不是准确率变化：只有一个片段与两名运动员，64 帧高度时间相关，没有独立 3D 真值，未预注册实际意义阈值。不能得出 128 帧一定更准确、对所有比赛都成立，或已证明真实世界位移。序列长度同时改变上下文、注意力掩码、shape 平均和序列后处理，不能把全部变化只归于注意力。

## 2. 严格对照与审计

- A：原帧 368–431，共 64；B：原帧 336–463，共 128。A 全部逐帧输入由 B 的索引 `[32:96]` 直接复制，不使用旧 `results/clip64` 的跟踪或特征。
- 两组共同：相同 bbox、ViTPose、HMR2 特征、K、静态相机角速度、FP32、模型实例、权重、配置与 `static_cam=true`；静态角速度按官方单位旋转代码重建为 B 的 128 帧，再切片并与单独构造的 64 帧静态值逐元素核对。A/B 长度、位置、可见上下文、注意力掩码、shape 的序列平均与后处理作用域按设计不同。
- `input_preflight.json` 保存每个人、每个输入张量 A 与 B 重叠区的形状、dtype 和 SHA-256。bbox、kp2d、K、cam_angvel、f_imgseq 以及派生的归一化关键点和相机条件均逐元素相等；B 缓存的 ViTPose 与当时导出的 reprojection 缓存一致。原实验未单独保存完整输入字典；用旧 B 缓存及代码重建后，**新 B 与归档 B 参数、相同帧的 Mesh 顶点、投影均精确相同**，为重建输入提供了复核证据。
- 使用同一个加载后的模型实例，顺序 B → A → B 重复；每次相同 seed、eval/no_grad。重复与归档比较设 `atol=rtol=1e-5`，实际两人 SMPL 参数最大差均 0。此检查限当前软件/硬件，不保证其他系统位级一致。
- 六个模型/人体模型文件 SHA-256 均与冻结记录一致；源 B 缓存及旧 64 关键结果的事后哈希均未改变。参见 `input_preflight.json`、`analysis/control_verification.json` 和 `analysis/preservation_verification.json`。

## 3. 实际内参与配置

```text
K_fullimg = [[1468.604736328125, 0, 640],
             [0, 1468.604736328125, 360],
             [0, 0, 1]]
```

该 K 按图像尺寸估算，1280×720，未使用其他相机标定；两个组的每帧 K 相同，`f_mm=None`。静态模式不进行 DPVO，相机旋转输入为单位旋转。焦距和未知畸变均未独立标定。

commit `ee960bb6e2ea2d381aa97f08e9b71ef320b624b1`，工作代码为第一轮已冻结的官方仓库加既有接口适配；本实验未修改模型结构或权重。WSL2 Ubuntu 22.04，独立 Conda `gvhmr`；Python 3.10.22、PyTorch 2.3.0+cu121、torchvision 0.18.0+cu121、PyTorch3D 0.7.6，GPU GTX 1650 4 GB。两份 `reconstructed_config.yaml` 是根据同一代码与命令生成的配置，不是推理时实时转储；与归档配置比较时明确排除文件路径及 video_name 字段，其余一致。记录了 tf32/cuDNN 开关和 seed，详见每人 `predict_metrics.json`。

`max_len=120` 不是硬性上限。A64 不使用局部注意力掩码，B128 超过 120 后使用源码规定的局部注意力掩码，因此“长度对现有完整流程的影响”也包括该掩码差异，不是固定注意力结构下单一因素实验。

## 4. 指标定义

- 根位置：Camera-frame SMPL-X `transl`，`A−B` 分别统计 X/Y/Z 的有符号值和绝对值；它不是严格意义上的 pelvis 关节位置。
- 姿态：21 个身体关节的 SO(3) 测地角；按每帧对 21 关节求平均后统计 64 帧，同时保留各关节各帧 CSV。另从已保存网络头输出解码前 IK 姿态，对比于 shape 序列平均和后处理之前的身体旋转分量。
- Mesh：对应相同拓扑顶点在同一 Camera-frame 的欧氏距离，先每帧取顶点平均再跨帧统计；另提供减 pelvis 与根旋转的局部比较。A、B 不做逐人最优配准，以免掩盖深度差异。
- 帧间变化：仅统计共同区间内部的 63 个相邻帧对；逐帧平均顶点位移先求顶点均值。没有使用 367→368 或 431→432。
- 2D：将预测关节投影并与同一输入 ViTPose 置信度 >0.5 的关键点比较，先按帧平均再汇总；这是模型预测一致性，不是人工真值或三维精度。
- 下列 P95 和最大值均为所述逐帧统计的分布，不是置信区间；64 帧不是 64 个独立实验样本。未涉及真实相机标定。

## 5. Root Translation：A−B X/Y/Z

### 有符号差异（模型单位）

{axis_table('root_signed_difference_xyz')}

### 绝对差异（模型单位）

{axis_table('root_absolute_difference_xyz')}

Z 轴差异大于 X/Y 的典型值。源码相机深度解码为 z=2*fx/(s*b)：在重叠帧 fx 和框尺度 b 逐元素相同时，A/B 的直接深度差由网络预测相机尺度 s 的变化产生；beta 平均与 IK 不直接参与该深度公式。近端和远端 s 的逐帧绝对差均值分别为 {f(Q['near']['pred_cam_scale_absolute_difference']['mean'],6)} 和 {f(Q['far']['pred_cam_scale_absolute_difference']['mean'],6)}。这解释计算路径，不证明哪一组深度更真实。根位移差的三维范数按帧统计：

{table('root_difference_norm')}

## 6. 身体姿态变化

### 后处理后：每帧 21 关节平均 SO(3) 差异（度）

{table('body_rotation_difference_frame_mean_deg')}

后处理后逐关节旋转差（21×64 个值合并）最大：near {f(X['players']['near']['body_rotation_difference_pooled_deg']['maximum'],2)}°，far {f(X['players']['far']['body_rotation_difference_pooled_deg']['maximum'],2)}°；具体关节/帧见 `comparison.json`。完整 21 关节逐帧数据在 `near_per_joint_rotation.csv`、`far_per_joint_rotation.csv`。

### 逆运动学之前：每帧 21 关节平均差异（度）
| 运动员 | Mean | Median | P95 | Maximum |
|---|---:|---:|---:|---:|
{row('near',Q['near']['pre_IK_body_rotation_diff_per_frame_mean_degrees'])}
{row('far',Q['far']['pre_IK_body_rotation_diff_per_frame_mean_degrees'])}

这个结果由保存的网络输出中前 126 个身体旋转分量解码得到，不经过 IK 或 SMPL shape 重建。源码中 shape 平均只替换输出向量的 beta 区间，未回写身体旋转分量；因此该前 IK 差异支持时间上下文/长度及对应注意力掩码已影响身体姿态分量。它仍不说明哪组更接近真实动作。

## 7. Mesh 与 shape

### 相机坐标系：每帧平均顶点距离（模型单位）

{table('camera_mesh_frame_mean_vertex_distance')}

### 去除 pelvis 平移及各自根旋转：每帧平均顶点距离（模型单位）

{table('root_removed_mesh_frame_mean_vertex_distance')}

### A 的 pose/translation 不变，几何重建时换用 B shape 后，与 B 的相机系顶点距离

{table('fixed_Bshape_camera_mesh_distance')}

### A 的 pose/translation 不变，仅替换为 B shape 引起的每帧平均顶点变化

{table('A_shape_replacement_only_camera_mesh_change')}

shape beta 在各自序列内均恒定（`avgbeta=true`），但 A/B 的 10 维 beta 不同；beta 绝对差最大 near {f(X['players']['near']['shape_beta_abs_pooled_difference']['maximum'])}、far {f(X['players']['far']['shape_beta_abs_pooled_difference']['maximum'])}，beta 为无单位模型系数。固定相同 shape 无须改网络结构：本辅助实验只在预测完成后对 A 的 Mesh 前向几何使用 B 的 beta。此操作没有重新执行预测及 IK；A 的姿态仍可能包含原始 A shape 对后处理的影响。因此固定 shape 后的差异说明直接形状几何作用无法单独解释所有差异，**不能**宣称已从完整模型输出中严格剔除 shape 的所有间接影响，也不能将距离简单线性分解。

## 8. 二维重投影：相对同一预测 ViTPose（像素/帧）

{pair_table('A_reprojection_frame_mean_px','B_reprojection_frame_mean_px')}

这些是每帧可见预测关键点的平均残差再跨帧统计，可能与此前逐关节池化平均值不同。两组使用相同预测参照，不能据此断言三维准确度或真实 K 可靠。

## 9. 相邻帧 Root 和 Mesh 位移

### Root Translation 步长（模型单位/帧）

{pair_table('A_root_step','B_root_step')}

### Camera-frame 每帧平均顶点位移（模型单位/帧）

{pair_table('A_camera_mesh_mean_step','B_camera_mesh_mean_step')}

去根运动后的逐帧顶点步长、两组步长差异及各帧轨迹也保存在 `comparison.json` 和 CSV。局部运动仍包含身体关节转动与蒙皮，不能将其全部解释为表面异常形变。

## 10. 显存、运行时间与失败

| 运动员 | B128 首次 predict | A64 predict | B128 重复 predict | B PyTorch 峰值 | A PyTorch 峰值 |
|---|---:|---:|---:|---:|---:|
| near | {f(M['near']['runs']['B128']['predict_seconds'],3)} s | {f(M['near']['runs']['A64']['predict_seconds'],3)} s | {f(M['near']['runs']['B128_repeat']['predict_seconds'],3)} s | {f(M['near']['runs']['B128']['peak_allocated_bytes']/1048576,1)} MiB | {f(M['near']['runs']['A64']['peak_allocated_bytes']/1048576,1)} MiB |
| far | {f(M['far']['runs']['B128']['predict_seconds'],3)} s | {f(M['far']['runs']['A64']['predict_seconds'],3)} s | {f(M['far']['runs']['B128_repeat']['predict_seconds'],3)} s | {f(M['far']['runs']['B128']['peak_allocated_bytes']/1048576,1)} MiB | {f(M['far']['runs']['A64']['peak_allocated_bytes']/1048576,1)} MiB |

含 WSL 启动、模型加载和 B→A→B 三次预测的外层子进程：near {json.loads((O/'near/gpu_samples.json').read_text())['subprocess_seconds']:.2f} s、far {json.loads((O/'far/gpu_samples.json').read_text())['subprocess_seconds']:.2f} s。几何导出的外层子进程：near {json.loads((O/'near/geometry_gpu_samples.json').read_text())['subprocess_seconds']:.2f} s、far {json.loads((O/'far/geometry_gpu_samples.json').read_text())['subprocess_seconds']:.2f} s。预测阶段为加载模型后分别计时，B 首次可能包含预热；单次结果不能直接当作基准。nvidia-smi 周期采样的预测进程峰值 near {peak('near','gpu_samples.json'):.0f}、far {peak('far','gpu_samples.json'):.0f} MiB，包含设备其他用量且可能遗漏短峰；不与 PyTorch allocated 值相加。以上不含前期检测、ViTPose、HMR2 开销，也不同于原 128 帧全流程峰值。近端几何导出 worker {G['near']['elapsed_seconds']:.2f} s，远端 {G['far']['elapsed_seconds']:.2f} s；geometry 是额外分析，包含三种几何。全部阶段成功，无 OOM。

## 11. 图表、结果与复现文件

- `analysis/controlled_comparison.png` / `.svg`：逐帧根差、原始与固定 shape 几何差、姿态差。
- `analysis/reprojection_comparison.png` / `.svg`：相对相同预测关键点的二维残差。
- `analysis/near_per_frame.csv`、`far_per_frame.csv`：64 帧 xyz 差、姿态、Mesh、投影、根步长和 A/B 10 维 beta。
- `analysis/near_per_joint_rotation.csv`、`far_per_joint_rotation.csv`：21 身体关节逐帧差；`*_pre_ik_per_frame.csv` 为前 IK 结果。
- `analysis/summary_metrics.csv`、`comparison.json`、`pre_ik_comparison.json`：全量 Mean/Median/P95/Maximum，含根方向 signed、absolute、Mesh 对齐方式、shape 替换和步长。
- `near/`、`far/`：`input_A64.pt`、`input_B128.pt`、三次 prediction、重叠帧 `overlap_geometry.npz`、运行参数和日志。
- 严格对照命令依次为预检 `prepare_inputs.py`、两名运动员 `predict_control.py`、几何 `export_control_geometry.py`、`analyze_control.py`、`analyze_pre_ik.py`、`verify_control.py`；完整已执行命令见下方日志首行。脚本输出当前目录，复现需先调整到**新的空目录**，不要直接重跑覆盖本实验。

### 实际阶段命令
'''+'\n'.join(cmd)+'\n'
(O/'CONTROLLED_EXPERIMENT_REPORT_ZH.md').write_text(R,encoding='utf-8');print('report saved')