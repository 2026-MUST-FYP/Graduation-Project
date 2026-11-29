# 推理及完整视频比较的复现说明

默认入口只复用已有 NPZ，不需要重新推理。这里的命令供确实要重跑模型的组员使用，需要 README 中的 GPU 推理环境。

## 在独立工作副本重跑三个短片

先生成一次分析工作目录，从而备齐脚本、缓存和数据：

```sh
python tools/reproduce_analysis.py --name rerun_workspace
```

使用下面的 Python 命令为工作目录安装一份上游源码/权重副本，并将此前复制的成功状态和短片输出改名备份。命令只处理 `reproductions/rerun_workspace`，不能在历史 outputs 中照做。它会复制约 116 MB 的权重，并且目标存在时停止：

```sh
python tools/prepare_inference_workspace.py --name rerun_workspace
python reproductions/rerun_workspace/deployment/shuttle_diagnostic.py infer 392
python reproductions/rerun_workspace/deployment/shuttle_diagnostic.py infer 518
python reproductions/rerun_workspace/deployment/shuttle_near_native.py
```

每组只尝试一次，失败或显存不足后保留状态标记并停止。历史脚本会捕获异常并写 JSON，进程退出码不一定反映成功；应查看各 `inference_*status.json` 中的 `status`，只有 `success` 才继续。不要删除失败标记自动重试。714 不保证在所有低显存设备上运行成功。

## 完整 MonoTrack 深度对照

`deployment/compare_monotrack_vda.py` 需要完整 `outputs/real_rally_001/depths.npz`，因此不在默认短片入口中。完整历史比较 CSV、图表和报告已经打包，可以直接阅读。

要重新执行完整对照，使用上述工作副本并在其中重新生成 full-video 392：

```sh
python reproductions/rerun_workspace/deployment/infer_metric.py --input reproductions/rerun_workspace/data/real_rally_001/video.mp4 --output reproductions/rerun_workspace/outputs/real_rally_001 --input-size 392 --fp32
python reproductions/rerun_workspace/deployment/compare_monotrack_vda.py
```

输入已有三维估计、重投影结果、场地六点和击球标签都在 `data/real_rally_001/`。这些是已保存的 MonoTrack 结果，不是独立真值。本包没有包含或运行 MonoTrack 重建训练流程。

