# MonoTrack 正式 baseline：7 个击球边界位置跳变的源码诊断

日期：2026-10-17。对象：`real_rally_001` 的 `reconstructed_3d_baseline_aligned.csv`。

## 结论

7 个大跳变可以分成两种直接机制，并且存在前后传播关系：

1. **实现不一致**：frame 112、224、373 继承了上一 shot 的终点 `s3d`，loss 使用该固定位置，但输出使用被 SLSQP bounds 裁剪后的 `res.x[:3]`。两套起点不同，导致整段输出发生恒定空间平移。
2. **算法设计允许断开**：frame 130、242、322、399 的上一段终点没有通过 40 px 重投影判断，`s3d` 被清空。下一段起点重新自由优化，没有跨段位置相等约束，也没有显式 hitting-player 距离损失，因此可以发生位置跳变。

其中 130、242、399 的重置直接跟随前三处输出平移：保持原有优化参数和时间采样不变，仅在诊断计算中消除起点平移，上一段端点的 40 px 判断就会从不通过变为通过。这是对局部因果链的验证，不是修复版 reconstruction，也不能据此宣称整条 rally 修复后的误差。

frame 322 是另一条链的起点：该 hit 的原始 shuttle detection 缺失，门限实际比较的是插值点；后续 shot 11 又包含长段插值观测，求得 `vy=0`、全段 Y 不变、末端 Z 为负的低可信解。可以证明重置和异常解发生了，但不能仅凭这些证据认定人工 hit 标签错误，或断言缺失检测是唯一原因。

## 1. 复现范围与可信度

本次没有修改 MonoTrack 源码、court/hit/pose/trajectory 标注、现有 baseline CSV，也没有使用 time-alignment variant。新增脚本：

[diagnose_baseline_jumps.py](../../python/ai-badminton/diagnose_baseline_jumps.py)

它复用正式 runner 的 `read_inputs()`，使用原始 `Trajectory(..., interp=True)`、`Court3D` 和 `read_player_poses()`。记录器仅包装原始 `scipy.optimize.minimize` 调用并原样转发参数；原始 `reconstruct()` 和 `reconstruct_one_hit()` 执行正常逻辑。优化结束后才读取原始 loss 闭包、输出轨迹、优化状态和参数。

环境：Python 3.8.20、NumPy 1.24.3、SciPy 1.10.1。

| 核对项目 | 实测结果 |
|---|---|
| 原始 reconstruct 返回 | `(453, 3)` |
| raw rows 0–28 | 全为 `[-1,-1,-1]` |
| 正式导出 frame | 29–452，共 424 帧 |
| 重放与已保存 baseline 最大逐帧 XYZ 距离 | `1.8444410139024814e-15 m` |
| 原始优化调用 | 16 次：虚拟段 1 次 + 真实 shot 15 次 |
| 优化器返回 success | 16/16，status 均为 0 |
| 输入与原始源码 SHA-256 前后核对 | 一致 |

所以这里分析的是**已经保存的正式 baseline 的实际计算过程**。不是另一个初始化的复现，更不是 time-alignment 实验结果。

### 最小可复现测试

先执行了单 shot 的原始函数闭包测试，尚未运行优化器。用已保存 frame 111 的 XYZ 作为示例 `s3d`，在原始 `reconstruct_one_hit()` 调用 minimize 前截获其真实 `f()` 与 `get_trajectory()`：

- `s3d = (4.584462, -3.991109, 0.907522)`。
- 参数起点 A 为裁剪后的 `(4.584462, 0, 0.907522)`；参数起点 B 为 bounds 中点 `(3.05, 3.35, 3.05)`。
- 保持初速度、C 相同，两个参数向量的原始 loss 均为 `186.40158984688293`，差为 0。
- 两次原始输出轨迹却整体相差 `4.262310 m`；验证“每帧差都等于初始位置差”的最大数值残差为 `7.99e-15`。

此最小测试的 seed 是 frame 111 的已保存采样点，**不冒充前一 shot 在 frame 112 的精确终点**。后续完整重放才取得真实的被丢弃终点，并逐一确认实际边界的机制。

证据文件：[minimal_probe.json](minimal_probe.json)、[baseline_replay_verification.json](baseline_replay_verification.json)、[provenance_replay.json](provenance_replay.json)。

## 2. 从输入到拼接的完整数据流

源码位置均以本次读取的版本为准：

- [rally_reconstructor.py](../../python/ai-badminton/src/ai_badminton/rally_reconstructor.py)
- [trajectory.py](../../python/ai-badminton/src/ai_badminton/trajectory.py)
- [pose.py](../../python/ai-badminton/src/ai_badminton/pose.py)
- [正式 baseline runner](../../python/ai-badminton/run_real_rally_reconstruction.py)

| 阶段 | 源码位置 | 实际行为与影响 |
|---|---|---|
| 文件读取 | runner L59–82；trajectory.py L9–18 | 2D X/Y 为 0 的整行变 NaN，然后线性插值、前后填充。优化器使用填充后的 X/Y，不保留检测置信度。 |
| 球员位置 | pose.py L77–88、L111–125；reconstructor L174–183 | bottom/top 分别是 poses[0]/poses[1]；脚踝中点通过 Court 映射并乘 `[6.1,13.4]` 得到米制 XY。 |
| hit 分段 | reconstructor L185–194 | 按 hits 行号 enumerate，hit>0 为边界；第一 hit 不在 0 时无条件补虚拟 `(0, opposite_player)`。 |
| 初始参数 | L81–101 | `p=[x0,y0,z0,vx0,vy0,vz0,C]`；无 seed 时初始位置取 hitting foot XY 和 z=1.7；有 seed 时初始化为 seed。速度初猜由两个 foot 和 N/fps 计算，C 初猜 0.2。 |
| bounds | L98–101 | X∈[0,6.1]，Z∈[0.1,6]；Y 限在击球方半场；vy 符号按击球方半场限定，其余速度分量为 ±150，C∈[0,0.4]。只约束初始参数，不约束整个轨迹。 |
| loss 起点 | L121–126 | 若 s3d 非空，`x=np.array(s3d)`，完全忽略 p 的前三个参数。 |
| 物理积分 | L106–119、L129–159 | 重力 `[0,0,-9.8]`，二次阻力 `-C*||v||*v`，30 substeps；速度先更新，再更新位置。详见下一节的采样顺序差异。 |
| 优化 | L164–167 | 原样调用 SLSQP、原始 bounds、默认 options。 |
| 输出 | L106–109、L168–169 | `get_trajectory(res.x)` 从 `res.x[:3]` 起步，不使用 loss 固定的 s3d。源码不检查 res.success/status。 |
| seed 传递 | L197–202 | 投影完整轨迹的最后一点，与下一 hit 的填充后 X/Y 比较；距离<40 px 才向下一段传递 seed，否则 None。 |
| 拼接 | L203–207 | 每段丢弃最后一点 `traj[:-1]` 后 vstack；recon_first=False 在全部优化后把 0–28 行覆盖为 -1，并非跳过虚拟段优化。 |
| 正式 frame mapping | runner L238–256 | 按 raw row 等于 video frame 取 raw[29:453]；本次没有再次发现 frame mapping 错误。 |

虚拟段虽然仍被优化，但 L199 在 `recon_first=False` 且 i=0 时强制不传递其 seed。因此它不解释真实 shot 中的 7 个跳变。3D 图的 Y 轴显示反向也只是视角设置，不参与 projection 或重建。

## 3. 连续性约束、时间索引和目标函数

### 条件式连续性并未始终实现

源码没有联合优化所有 shot，也没有跨段 `||x_next(0)-x_prev(end)||` 损失或等式约束。

- seed 非空时，loss 原本表达了固定上一段终点的意图；但输出的起点分叉破坏了这一意图。
- seed 为空时，没有任何跨 shot 位置连续性要求。hitting foot 只参与初猜与半场 bounds；起点不是固定在脚下，也没有对称 start prior。

本机 SciPy `_slsqp_py.py:261` 会执行 `x=np.clip(x,new_bounds[0],new_bounds[1])`，这是初始向量的正常 bounds 处理。因为 loss 对 p[:3] 不敏感，继承 seed 情况下，这三个参数保持在裁剪值附近，而实际 loss 仍使用未经裁剪的 s3d。

记录的 10 个继承 seed 的真实 shot 均满足：

`export_start ≈ clip(s3d, start_bounds)`，最大差约 `1.78e-12 m`。

其中 4 个发生了实际平移：shot 3、7、9、12。阻力和重力不依赖位置，所以在速度、C 相同的情况下，整段输出与 loss 起点下的帧网格轨迹相差一个恒定向量。这是本次测试验证的恒等关系。

### 采样顺序确有偏移，但不是本次新增修复

设 shot 起点为 a、长度 N=b−a。

- `get_trajectory()` 的 t=0 点就是参数初始位置；第 k 个输出点对应 `30k` 次位置更新后的状态。
- loss 在 t=1 开始，先更新速度；t=30 时、更新位置之前读取 x，与 observation[a] 比较。此时 x 已经历 29 次位置更新。
- 因而 observation[a+k] 对应的是第 `30k+29` 次位置更新后的状态。
- fps=30 时 dt=1/900 s，偏移为 `29/900 = 0.032222 s`，即约 0.967 帧。
- drift prior 评价在 b 前 1 个 substep 的状态；被拼接丢弃的完整 endpoint 是 frame b 的状态。

这个偏移会影响拟合和 40 px 判断，是已知的独立实现问题。但它不能单独解释 p[:3] 被裁剪后整段平移，也没有在本次诊断中被修改。

另有潜在 fps 问题：`fr_adjust=30/fps`，每输出帧实际推进 `30/fps²` 秒。当前 fps=30，所以恰好为 1/30 秒；非 30 fps 的行为应另做实验，不能用于解释本条数据。

### 原始 loss 的真实组成

目标值为：

`(Σ |u_pred-u_obs|⁶ + |v_pred-v_obs|⁶)^(1/6) + norm_scale^(1/6) * ||XY_terminal - receiver_foot_XY||₂`

这不是逐帧欧氏误差均值。`norm_scale≈122.019`，本条 rally 的接球方距离系数约为 2.23。没有 hitting-player 对称损失。

L147–157 计算了延伸到落地后的 `out_loss`，但 L162 的 return 完全没有使用它。源码中的落地越界惩罚事实上无效；初始位置 bounds 也不能阻止之后的状态越界或变成负 Z。例如 shot 2 的未使用 out_loss≈16286.912，shot 6≈1535.138。其数值是六次幂累计，不能解释成米或像素误差。

## 4. 逐个异常边界证据

此前的指标是相邻视频帧 `||p_next(h)-p_prev(h−1)||`，其中包含正常的 1 帧运动。为了严格判断接缝，本次额外取出被 `traj[:-1]` 丢弃的 endpoint，比较**同一时刻 h 的两个估计**。

| hit h | shot 前→后 | 已保存 h−1→h 位移 m | 同时刻 h 接缝 m | 上段自身最后一帧运动 m | 上段 endpoint 门限误差 px | seed | 直接机制 |
|---|---|---:|---:|---:|---:|---|---|
| 112 | 2→3 | 3.996 | 4.235 | 0.311 | 32.832 | 继承 | 输出起点 Y 被裁至 0 |
| 130 | 3→4 | 8.306 | 8.575 | 0.294 | 229.900 | 清空 | 无跨段约束，自由起点 |
| 224 | 6→7 | 2.969 | 3.141 | 0.273 | 16.762 | 继承 | 输出起点 X、Y 被裁至 0 |
| 242 | 7→8 | 5.318 | 5.715 | 0.409 | 168.995 | 清空 | 无跨段约束，自由起点 |
| 322 | 10→11 | 3.088 | 2.910 | 0.267 | 52.828 | 清空 | 与插值 hit 点比较未通过门限，重新自由拟合 |
| 373 | 11→12 | 5.728 | 5.792 | 0.290 | 19.760 | 继承 | 输出 Y、Z 被裁至下半场/高度下界 |
| 399 | 12→13 | 4.153 | 4.140 | 0.129 | 189.506 | 清空 | 无跨段约束，自由起点 |

欧氏距离的这几列不能直接相加相减；它们对应不同向量的模长。完整坐标见 [boundary_causal_evidence.csv](boundary_causal_evidence.csv)。

### frame 112：实现不一致，直接证实

- 上段 frame 112 endpoint / 传入 seed：`(4.578895,-4.234652,0.714027)`。
- 下一段实际输出起点：`(4.578895,0,0.714027)`。
- 下段 loss 起点仍为 Y=−4.234652；输出整段沿 Y 平移 +4.234652 m。
- endpoint 投影误差 32.832 px 满足传递条件，说明仅凭 2D 接近并不能保证 3D 合理。
- 当前 hit 的 foot 是 `(4.898527,0.478126)`，处于正确 top 半场，原始 2D 检测有效；脚位置输入没有出现贴边 0 的问题。
- 上一 shot 2 有 9 帧被插值，且没有生效的越界惩罚。它为什么得到场外 endpoint 不能仅归因于单一因素；但输出与 loss 分叉的直接触发链已经确定。

### frame 130：跟随上一段错误平移的重置

- 前段 endpoint=`(5.725606,15.182346,1.736461)`，下一段起点=`(5.439342,6.769914,0.1)`。
- 229.900 px 门限误差导致 seed=None。foot=`(4.118172,10.908584)`，仅作为初猜，不是固定起点。
- 不改变参数或时间采样，诊断性消除 shot 3 的恒定输出偏移后，端点门限误差为 11.041 px，可通过 40 px 判断。
- 因此 130 的重置与 112 处实现错误之间有直接数值证据，不能把它视为独立的人工标签错误。

### frame 224：实现不一致，两个坐标被裁剪

- endpoint / seed=`(-0.322556,-3.124853,0.317961)`。
- 输出起点≈`(0,0,0.317961)`；平移向量≈`(+0.322556,+3.124853,0)`。
- 同一时刻接缝 3.141457 m；上一段门限仅 16.762 px，所以源码接受了这个场外 seed。
- foot=`(2.007863,1.017994)`，位于正确 top 半场。上一 shot 6 的 38 帧原始观测全部有效，因此“必须由缺失检测触发”的解释不成立。

### frame 242：shot 7 平移后门限失败

- 前段 endpoint=`(1.944068,13.163664,2.046270)`，后段起点=`(0.571656,7.676751,1.226595)`。
- 168.995 px 导致 seed=None，起点自由优化形成 5.715033 m 的同时刻接缝。
- 诊断性消除上一段恒定输出偏移后，门限误差为 20.091 px；这一重置同样是此前输出不一致的下游效应。

### frame 322：缺失 hit 观测 + 自由重置，仍需进一步确认深层原因

- 原始 shuttle 为 Visibility=0、X=Y=0。Trajectory 插值后实际采用 `(608.5,308.5)`。
- 上段 endpoint=`(2.886796,3.989598,0.046058)`，与该插值点的投影差为 52.828 px，seed 被清空。
- 下一段初猜为 foot XY=`(3.020609,4.004711)`、Z=1.7；优化输出起点却是 `(2.972723,1.081274,0.1)`。
- shot 11（322→373）51 帧中有 21 帧被插值；初猜 vy≈5.024545，最终 vy=0，Y 全段停在 1.081274。其 endpoint 的 Z 为 −1.304655。
- 原优化器仍报告成功；这表示数值终止条件满足，不代表物理正确，更不能证明找到了全局最优解。
- 可以证明代码允许该解以及门限触发了重置。尚不能区分长段插值、单目深度歧义、目标函数取舍和局部最优各自贡献多少，不能把不确定性转化为改 hit 标签的理由。

### frame 373：上一段不合理解被接受，接着输出发生双坐标平移

- endpoint / seed=`(3.851978,1.081274,-1.304655)`，门限误差仅 19.759567 px。
- 当前 hitting foot=`(4.517056,12.546438)`，属于 bottom 半场，因此 bounds 要求初始 Y≥6.7、Z≥0.1。
- 输出起点=`(3.851978,6.7,0.1)`，平移向量=`(0,+5.618726,+1.404655)`；同时刻接缝 5.791644 m。
- 原 loss 依然使用旧 seed（错误半场且负 Z），输出却从 bounds 边界出发。这完整解释了“为什么恰好 Y=6.7、Z=0.1”。

### frame 399：shot 12 的输出偏移造成后续重置

- 前段 endpoint=`(-0.572469,6.7,1.411472)`，后段起点=`(0.284480,2.867528,0.1)`。
- 189.506 px 导致 seed=None，形成同时刻 4.140309 m 接缝。
- 同参数消除上一段的恒定起点偏移后，端点门限误差为 25.882 px，可通过门限。

### 被“大跳变”统计漏掉的 frame 267

frame 267 的上一段 endpoint Z=−0.020833，loss 继承该值，输出 Z 被裁为 0.1，同一时刻也有 0.120833 m 接缝。因为上一帧运动与这个偏移部分相抵，h−1→h 的净距离只有 0.071743 m。

这说明仅按相邻帧位移排序会漏掉小的实现错误。其余 6 个继承合法 seed 的内部边界（49、73、158、186、294、428）同时刻接缝为 0，正常的 0.11–0.22 m 相邻帧位移不应被叫作接缝不连续。

## 5. 严格隔离起点分叉与时间偏移

下表来自**同一组原始拟合参数**的事后观测，没有重新优化、没有更换时间对应关系：

| 原始 shot | 原 loss 实际采样点的平均欧氏像素残差 | 正式导出点的平均像素残差 | 仅消除已测恒定起点偏移，保留原导出时间网格后的残差 |
|---|---:|---:|---:|
| 3：112→130 | 13.617 | 146.776 | 25.240 |
| 7：224→242 | 13.973 | 92.308 | 20.386 |
| 12：373→399 | 17.241 | 117.885 | 24.120 |

这三段原始观测全部有效。最后一列仅是数学恒等关系的诊断数值，**不是已运行修复版的结果**；它隔离了原点平移的影响，但不会消除 loss/导出采样时间偏移，也不能保证重新优化后结果相同。第二列是便于读图的欧氏残差，不等于原目标函数的六次范数。

## 6. 数据输入检查与证据边界

- trajectory / hits / 两份 pose 的 frame 列均为 0–516；正式输出 29–452 对齐成立。
- 16 个真实 hit 的原始 ankle 数据均有效；16/16 foot 落在场内且 bottom/top 半场一致。没有依靠填充出一个 hit 的脚位置。
- 当前六个 court 点由 Court3D 拟合后的像素残差均小于 0.1 px。这验证了当前标定点与代码映射的内部一致性；不能代替独立相机标定或 3D ground truth。
- raw Visibility=0 有 28 帧；另外 91、99、334 的 Visibility=1 但 Y=0，也被原始 Trajectory 当作缺失。因此原优化读取规则下共有 31 帧被填充，分布在 29、91–99、322、334–353。
- 特别是 334–353，球离开图像顶部后原实现把缺失段填成图像内的线性观测。真实离画轨迹未知，不能把这些插值坐标当作真实球位置。
- 已生成异常 hit 前后视频帧供人工核对。静态图与结构检查不足以精确证明 hit frame、脚中心、杆顶都完全正确，报告不据此更改标签。

## 7. 原因分层与建议修复顺序（本次未实施）

| 层次 | 已确认的问题 | 可选修复与代价 |
|---|---|---|
| 实现错误，优先级最高 | 固定 s3d 的 loss 与使用 res.x[:3] 的输出不一致 | 首先统一 objective 与输出的起点来源。若采用固定 seed，应把位置从优化变量中移除，或明确固定并使输出也读取相同 seed。仅在输出阶段换起点可用于最小修复实验，但会保留不合理 seed，不能视为物理问题已解决。 |
| 接口/可行性处理 | 场外、错误半场、负高度的 seed 仍可能因像素接近而通过 | seed 接收时显式记录可行性。拒绝不可行 seed 会产生有标记的断开；若业务要求连续，需要选择重估前一段、联合端点变量或跨 shot 约束，不能静默裁剪 seed 再继续。真实击球也可能在边线外，不能把所有场外球一律判成假数据。 |
| 实现错误，独立实验 | loss 采样相对导出约提前使用了近 1 帧后的 3D 状态 | 按同一积分网格统一观测时刻；作为单独 variant 验证，不能用它替换正式 baseline 或同时混入起点修复而无法归因。 |
| 目标函数实现/设计 | out_loss 计算但未使用；没有轨迹中间状态的高度/可行性约束 | 判断原设计意图后单独增加经过量纲说明的惩罚或约束；改变目标函数就是新实验，应记录权重，不能为降低这条 rally 的误差调权重。 |
| 算法设计 | 40 px 重置后不保证位置连续；起点只有初猜和 bounds | 显式标记 reset，或设计共享端点/跨段连续性项。新增 start prior 约束的是与 foot 的关系，并不等价于跨段连续性，而且脚不是击球接触点。 |
| 输入处理 | 插值观测与真实检测同权；hit 322 使用插值 gate | 保留有效性掩码，明确缺失观测与 gate 的策略；针对长离画段降低假设强度。通过独立对照实验评估，不改原标签来迎合轨迹。 |
| 诊断能力 | 原源码丢弃 OptimizeResult，成功状态不能保证可行 | 保存 success/status、边界命中、目标分项、seed 接受原因和输出可行性；本次记录脚本已补齐这些诊断，不改变 solver。 |

建议第一步只验证“objective 与输出共享同一个起点”的一致性修复，并为不可行 seed 明确报错/标记策略；保留当前正式 baseline 文件。随后再分开研究时间采样、缺失检测与跨 shot 约束。不要通过平滑、插值 3D 或修改 hit/foot 来把接缝画平。

## 8. 图表与复现方法

输出均在项目内的 `diagnostics/real_rally_001_baseline_jumps/`，没有覆盖原数据目录的图或 CSV。

| 文件 | 用途 |
|---|---|
| [01_boundary_decomposition.png](01_boundary_decomposition.png) | 区分“相邻帧位移”“同一时刻接缝”和“上一段正常最后一帧运动”。 |
| [02_seven_boundary_time_traces.png](02_seven_boundary_time_traces.png) | 7 个异常边界附近 Y/Z 随 frame 的变化，显式画出 h 时刻前后两种估计。 |
| [03_loss_vs_export_projection.png](03_loss_vs_export_projection.png) | shot 3/7/12 的真实 loss 采样、导出投影，以及保持参数不变的平移恒等式诊断。 |
| [04_input_missing_and_interpolation.png](04_input_missing_and_interpolation.png) | shot 11 附近原始检测与实际送入优化器的插值观测。 |
| [05_video_hit_context_page1.png](05_video_hit_context_page1.png)、[page2](05_video_hit_context_page2.png) | 异常 hit 前后 h−2/h/h+2 原视频，黄色为原始 shuttle，青色为 h 时刻人工脚位置。 |
| [boundary_causal_evidence.csv](boundary_causal_evidence.csv) | 14 个内部边界完整坐标、门限、seed 状态、同一时刻接缝等。 |
| [optimizer_diagnostics_original.csv](optimizer_diagnostics_original.csv) | 所有原始调用的状态、参数、实际目标分项及未使用 out_loss。 |
| [input_hit_audit.csv](input_hit_audit.csv)、[observation_audit.csv](observation_audit.csv) | 原始输入和插值后观测核对。 |
| [original_replay_trace.json](original_replay_trace.json)、`original_replay_trace.npz` | 初始化、bounds、优化结果、完整 N+1 轨迹、实际 loss 采样位置；可复用而不再优化。 |
| [supplementary_evidence.json](supplementary_evidence.json) | 平移恒等式检查、同参数端点 gate 诊断、观测缺失统计和六点重投影残差。 |

在仓库根目录、激活 monotrack 环境后：

```powershell
python python/ai-badminton/diagnose_baseline_jumps.py --stage probe
python python/ai-badminton/diagnose_baseline_jumps.py --stage replay
```

第一条是无需优化的最小闭包测试；第二条运行一次完全相同的原始 baseline 并记录，当前环境耗时约 35 秒优化加图表生成。已有 trace 后，仅重新生成证据和图表：

```powershell
python python/ai-badminton/diagnose_baseline_jumps.py --stage cached
```

cached 模式先核对输入与原源码哈希，再读取记录；不调用优化器。当前报告中的数值对应本次已验证记录，未来改动输入或源码后不应沿用这些数值。
