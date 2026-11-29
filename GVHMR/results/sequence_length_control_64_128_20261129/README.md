# 64 / 128 帧受控实验索引

- [中文完整报告](CONTROLLED_EXPERIMENT_REPORT_ZH.md)
- [共同输入逐项与权重哈希](input_preflight.json)、[控制验证](analysis/control_verification.json)、[原实验文件保全验证](analysis/preservation_verification.json)
- [逐帧比较曲线](analysis/controlled_comparison.png)、[二维投影一致性曲线](analysis/reprojection_comparison.png)，同目录另有 SVG
- [近端逐帧 CSV](analysis/near_per_frame.csv)、[远端逐帧 CSV](analysis/far_per_frame.csv)
- [近端逐关节旋转 CSV](analysis/near_per_joint_rotation.csv)、[远端逐关节旋转 CSV](analysis/far_per_joint_rotation.csv)
- [近端前 IK CSV](analysis/near_pre_ik_per_frame.csv)、[远端前 IK CSV](analysis/far_pre_ik_per_frame.csv)
- [全部量化指标 CSV](analysis/summary_metrics.csv)、[详细 JSON](analysis/comparison.json)、[前 IK JSON](analysis/pre_ik_comparison.json)
- `near/`、`far/` 保存 A/B 完整输入张量、预测输出、结果配置、显存、日志与 `overlap_geometry.npz`。原始数据和模型权重在 GVHMR 项目内既有位置，不在此目录重复存放。
- [运行命令和复现注意事项](RUN_COMMANDS.md)。脚本写入固定本目录；要重放，请先复制脚本、指定新的空输出目录，切勿覆盖已有实验。

本实验比较的是同一视频中固定重叠区的完整 GVHMR 处理结果；A/B 的 shape 平均、上下文、注意力掩码和时序后处理范围均随长度改变。固定 shape 是事后几何诊断，不能完全消除推理中 shape 对 IK 的间接影响。结果是未标定模型单位，不是三维准确度。