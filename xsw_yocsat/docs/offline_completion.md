# 离线补偿运行

在线命令输出现在包含左右时间戳及原图坐标，可直接输入离线命令。早期不含这些字段的JSONL需要重新运行在线命令生成，不能靠猜测补齐元数据。

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:YOLO_CONFIG_DIR = Join-Path $PWD '.ultralytics'
$env:MPLCONFIGDIR = Join-Path $PWD '.matplotlib'
& '.venv/Scripts/python.exe' -m yocsat.offline --input validation/stereo_fixture/trajectory.jsonl --output validation/stereo_fixture/completed.jsonl --calibration validation/stereo_fixture/calibration.json --weights validation/synthetic_compensation.pt --mode convex_hypothesis
```

`--mode`必须显式选择`paper_literal`（原文减法）或`convex_hypothesis`（凸组合假设）。`--max-gap-s`默认0.1秒、`--epsilon3-m`默认1米、`--alpha`默认0.5，均是本实现设置，不是作者公布的数值。

处理顺序：读取原始已接受测量及左右坐标→按同步/时间连续性分段→按权重窗口做2D补偿→双目三角化→与原3D测量的样条分支融合。拒绝的检测不作为网络可信输入。时间间隔与中位间隔相差超过10%时分段，这是简单的工程处理，不提供不规则采样重定时。短窗口不足训练长度时末端用缺失mask填充，位置仍取真实时间序列；窗口和采样率变化都可能影响学习效果。

网络结果需要同时通过三角化与原先验的空间门限，且样条必须有内部短缺失段支持。不存在先验、不同步、边缘外推或长断轨时保持缺失，不能为追求完整轨迹而强行填数。当前同步阈值与默认在线Tracker一致；如自行修改在线配置，也应显式保持离线调用一致。

输出保留`measured_world_m`及`predicted_world_m`，额外提供：

- `completed_world_m`：融合后的辅助结果，可能仍为null。
- `completion_source`：measured、missing或明确的融合模式名。
- `network_world_m`、`spline_world_m`：两条分支候选，便于调查被拒绝原因。
- `completion_offline`：恒为true，明确使用未来信息。
- `completion_weights_synthetic_only`：标识权重是否只接受过合成数据训练。

实际执行结果：现有合成训练权重在40帧双目合成样例上没有生成可接受的缺失帧三维候选，最终37帧测量、3帧仍缺失。样条分支有候选，但没有被偷偷作为网络融合结果输出。这暴露出当前补偿网络尚未达到实用精度，不能声称已经修复轨迹。

另外通过线性插值测试夹具验证了完整数据流能够接受正确候选、保留真实测量，并拒绝不同步或无先验补点。夹具只证明接口与门限逻辑，不证明神经网络准确率。全套18项测试通过。
