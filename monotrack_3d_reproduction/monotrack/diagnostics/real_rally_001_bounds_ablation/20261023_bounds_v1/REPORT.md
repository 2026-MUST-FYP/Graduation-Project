# Bounds-only 独立实验记录

## 假设与控制变量

仅在 s3d 存在时，把起点 XYZ 的 bounds 最小扩展到包含该 seed，检验导出起点被裁剪造成的平移。新下限 min(old_lower,seed)，新上限 max(old_upper,seed)。seed 本身可场外或地下，故这只是机制检验，不预先保证物理正确。

以原始 A baseline 为参照，固定原相机/标注/插值/物理模型/时间采样/接球 prior/40 px gate/SLSQP 默认选项/速度与阻力 bounds。不含 A+End，不含 start prior，不修改 loss 或导出函数。唯一补丁见 bounds_only_source_diff.patch。

Bounds_frozen 使用 A 每段原先的 seed，是分段因果探针；Bounds_sequential 从真实 frame 29、seed=None 开始顺序传递新结果。两组各 15 次优化，共 30 次。A 读取通过输入/source 哈希及逐帧核验的缓存，没有重跑。忽略虚拟 0->29，与原 A 第一条真实 shot 的入段条件一致。

## 最小验证

15 组参数上的旧/新 objective、采样状态和导出轨迹逐项相同，初猜一致；改变的 bounds 严格为包含 seed 的最小扩展，速度/C 不变。每段运行时再核对一次实际入段条件；保存原/新 bounds、seed、p[:3]，直接量化起点分叉，而不假定它自动消失。

## 全局指标

424 个导出帧，frame 29..452；393 个有效原始球观测参加像素评价。接缝使用被省略的前段终点，不把相邻帧正常运动等同于跳变。负高度/越界均不裁剪；原标定的物理尺度疑点仍存在。所有指标不是相对 3D 真值的误差。

| variant | mean_px | median_px | p90_px | max_px | gap_median_m | gap_p90_m | gap_max_m | gap_over_1m |
|---|---|---|---|---|---|---|---|---|
| A_original | 34.018 | 17.978 | 94.250 | 202.469 | 1.515 | 5.769 | 8.575 | 7 |
| Bounds_frozen | 18.222 | 15.967 | 31.650 | 63.525 | 0.000 | 2.851 | 4.496 | 4 |
| Bounds_sequential | 19.115 | 17.733 | 32.764 | 63.525 | 0.000 | 0.000 | 2.924 | 1 |

| variant | optimizer_successes | optimizer_failures | xy_out_frames | max_xy_overflow_m | negative_z_frames | max_z | crossing_shots |
|---|---|---|---|---|---|---|---|
| A_original | 15 | 0 | 40 | 3.991 | 4 | 2.953 | 13 |
| Bounds_frozen | 15 | 0 | 40 | 4.235 | 11 | 2.953 | 13 |
| Bounds_sequential | 15 | 0 | 52 | 4.235 | 11 | 2.953 | 13 |

## 起点分叉与 gate

| variant | origin_shift_max_m | loss_end_mean_px | export_end_mean_px | gate_pass_internal | gate_pass_all |
|---|---|---|---|---|---|
| A_original | 5.792 | 22.894 | 57.848 | 10 | 11 |
| Bounds_frozen | 0.000 | 22.894 | 22.894 | 13 | 14 |
| Bounds_sequential | 0.000 | 22.976 | 22.976 | 13 | 14 |

## 全部内部边界

| frame | A_original | Bounds_frozen | Bounds_sequential |
|---|---|---|---|
| 49 | 0.000 | 0.000 | 0.000 |
| 73 | 0.000 | 0.000 | 0.000 |
| 112 | 4.235 | 0.000 | 0.000 |
| 130 | 8.575 | 4.496 | 0.000 |
| 158 | 0.000 | 0.000 | 0.000 |
| 186 | 0.000 | 0.000 | 0.000 |
| 224 | 3.141 | 0.000 | 0.000 |
| 242 | 5.715 | 2.712 | 0.000 |
| 267 | 0.121 | 0.000 | 0.000 |
| 294 | 0.000 | 0.121 | 0.000 |
| 322 | 2.910 | 2.910 | 2.924 |
| 373 | 5.792 | 0.000 | 0.000 |
| 399 | 4.140 | 1.983 | 0.000 |
| 428 | 0.000 | 0.000 | 0.000 |

## 每段平均重投影

| shot | A_original | Bounds_frozen | Bounds_sequential |
|---|---|---|---|
| 0 | 8.314 | 8.314 | 8.314 |
| 1 | 14.655 | 14.655 | 14.655 |
| 2 | 31.760 | 31.760 | 31.760 |
| 3 | 146.776 | 25.240 | 25.240 |
| 4 | 17.125 | 17.125 | 18.508 |
| 5 | 11.764 | 11.764 | 12.517 |
| 6 | 24.912 | 24.912 | 25.509 |
| 7 | 92.308 | 20.386 | 20.701 |
| 8 | 7.984 | 7.984 | 10.193 |
| 9 | 30.234 | 19.572 | 15.393 |
| 10 | 10.116 | 10.116 | 9.165 |
| 11 | 30.281 | 30.281 | 30.281 |
| 12 | 117.885 | 24.120 | 24.120 |
| 13 | 12.645 | 12.645 | 21.168 |
| 14 | 8.331 | 8.331 | 12.330 |

![多指标对照](01_bounds_multimetric.png)

![loss与导出的同一终端时刻比较](02_bounds_loss_vs_export.png)

第二张图比较真正终端时刻的 loss-origin 积分与导出位置；不是拿原 loss 最后一个错位像素采样和导出终点混比。filled 结束 hit 仍可能参与 gate，原始有效观测筛选另见逐帧 CSV。

## 文件与隔离

`*_frames.csv` 为 XYZ 和有效观测的投影残差；`*.npz` 为每段包含被省略终点的 N+1 个 XYZ；`*_optimizer.json` 保存完整初值/bounds/参数/状态/seed/gate；endpoint_diagnostics.csv 保存 loss/导出同刻终点和分叉。baseline、输入和历史实验只读，前后 SHA256 见 provenance.json。

环境、日志见 provenance.json 与 run.log。结果解释另见 结论与逐段分析.md。视频将从本次 Bounds_sequential_frames.csv 直接渲染，不重新优化。
