# 本次运行命令与复现提示

以下命令记录本次实验所用 WSL Conda 程序和入口。脚本写入 `results/sequence_length_control_64_128_20261129`；请先复制脚本并将输出路径改为新的空目录，切勿直接重放覆盖已保存结果。所有权重和缓存应先按 `input_preflight.json` 哈希验证。

从 Windows PowerShell 启动，工作目录为 GVHMR 官方源码目录；下面每行的 `<P>` 指 `/mnt/d/毕设/调研阶段/splm/GVHMR/results/sequence_length_control_64_128_20261129`，必须根据新目录展开：

```text
wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 '<P>/prepare_inputs.py'
wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 -u '<P>/predict_control.py' near
wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 -u '<P>/predict_control.py' far
wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 -u '<P>/export_control_geometry.py' near
wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 -u '<P>/export_control_geometry.py' far
wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 '<P>/analyze_control.py'
wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 '<P>/analyze_pre_ik.py'
wsl -d Ubuntu-22.04 --cd '/mnt/d/毕设/调研阶段/splm/GVHMR/GVHMR' -- /home/zp/gvhmr-conda/envs/gvhmr/bin/python -B -X utf8 '<P>/verify_control.py'
```

`run_predict.py`、`run_geometry.py` 用 Windows Python 顺序启动上述对应 Conda 阶段并采样 nvidia-smi；每人 `predict.log` 和 `geometry.log` 首行为实际完整参数列表。`plot_control.py` 和 `write_report.py` 使用 Windows Anaconda Python，仅绘图/读写本目录；运行时设置 `GVHMR_CONTROL_OUT` 为本目录、`MPLCONFIGDIR` 为本目录内 `mpl_cache`、`PYTHONUTF8=1` 和 `PYTHONDONTWRITEBYTECODE=1`。`verify_sources.py` 验证旧文件哈希。