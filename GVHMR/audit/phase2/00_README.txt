GVHMR 第二阶段审计交付索引
日期：2026-11-28
范围：双人 64 帧既有结果，原始零起始帧 368–431，1280×720，30 FPS。
本阶段没有重新运行任何人体/检测/姿态网络，没有修改网络结构或训练权重，没有覆盖第一阶段结果，没有运行 A/B，没有生成未经验证的球场外参。
所有新增审计文件均在当前 phase2 目录（D 盘）。分析仅使用保存的参数、顶点、视频、源码和先前记录。

一、四项主要交付
01_MESH_QUALITY_REPORT.txt：shape、根平移、SO(3) 姿态变化、顶点与局部边长连续性、快速动作及双人空间检查。
02_CAMERA_ANALYSIS.txt：原视频来源、真实 K 搜索范围、既有候选标定与角点、畸变问题、已知 K 的外参准备流程。
03_COORDINATE_TRANSFORMS.txt：camera/global/court 区别、保存结果的数值核验、共同固定外参及 SMPL-X 根偏移转换。
04_AB_EXPERIMENT_PLAN.txt：严格仅 K 对照设计；B 缺少独立真实标定，尚未运行。
AB_PLAN_ONLY.json：可机读的计划状态，B_K=null。

二、先看这些证据
quality/near_keyframe_comparison.jpg、far_keyframe_comparison.jpg：关键帧原图/已有 Mesh 投影。
quality/*_sequence.jpg：连续五至七帧的深度尖峰、屈膝及挥拍检查。
quality/near_temporal_metrics.png、far_temporal_metrics.png：相机坐标运动诊断曲线。
quality/quality_metrics.json、additional_diagnostics.json、global_motion_statistics.json：量化统计。
quality/near_per_frame.csv、far_per_frame.csv：逐帧数据。
camera/court_annotation_review_frame_0029.jpg、0368.jpg、0400.jpg、0431.jpg：已有标注覆盖检查。
camera/court_correspondences_review_required.csv：18 条待人工复核的对应点；不是新生成的精确标定标签。
camera/ground_homography_DIAGNOSTIC_NOT_CALIBRATION.json：仅平面拟合诊断，不是内外参结果。
VERIFICATION.json：原始文件、源码、快照及模型文件保全核验结果。

三、实验冻结与复现边界
官方仓库：https://github.com/zju3dv/GVHMR
commit：ee960bb6e2ea2d381aa97f08e9b71ef320b624b1；branch：main。
freeze/official_base_commit.tar.gz 保存官方提交文件；freeze/source_changes.patch 保存当前跟踪源码差异；freeze/working_source 保存工作源码（包括新增适配文件）。单独应用 patch 不会恢复未跟踪新增文件，完整恢复应使用 working_source。
freeze/inputs 保存本实验视频、估算 K、历史 bbox 等输入；freeze/results 保存第一阶段完整结果与中间缓存；freeze/scripts 保存外部运行脚本；freeze/logs 保存执行日志。
freeze/audit 包含 Conda 显式环境清单、pip_freeze、环境验证、权重清单、命令记录和第一阶段报告。
freeze/configuration 保存四组解析后的 Hydra 配置、检测器/跟踪器默认配置和 runtime_contract。配置由已保存命令与源码重建，已标明来源，不能声称全部是原执行时逐项转储的配置。
freeze/weights_sha256_recomputed.json 记录六个权重/人体模型文件的路径、大小和本阶段重新计算的 SHA-256；这些大文件仍保留于原 checkpoint 目录，没有再复制一份。归档迁移时必须一并备份这些文件，不能仅带 phase2 就认为所有权重都齐备。
当前 K=[[1468.6047800548656,0,640],[0,1468.6047800548656,360],[0,0,1]]，明确为估算 K；零畸变只属于当前软件假设。
保护检查：489 个原始输入/结果/外部脚本均未改变；快照副本、工作源码、Git commit、逆向 patch 检查及六个权重哈希均通过。详见 VERIFICATION.json。
原始运行未完整记录随机种子与 CUDA 确定性状态。可以完整恢复已保存结果及缓存，并按冻结源码/配置重放流程；不承诺跨硬件、驱动和软件构建的位级数值一致。
可选 DPVO 未用于静态相机实验；不能将本冻结包宣称为已验证动态相机 SLAM 的环境。

四、未来复现的操作顺序（本阶段未执行）
1. 校验 freeze/protected_originals_sha256.json 与 weights_sha256_recomputed.json，保留当前原始结果。
2. 在 D 盘新的独立复现目录恢复 working_source、输入和所需权重。按已冻结 Conda/pip 清单准备环境，或使用当前 gvhmr 环境并先核对版本。不要改动其他项目环境。
3. 参考 freeze/audit/RUN_COMMANDS.txt 和 freeze/logs 的 COMMAND 行。原 scripts/run_stages.py 内部有固定原目录，不能直接重新执行，否则可能写入旧 results/logs。
4. 使用 tools.demo.staged_badminton 的 --run-dir 指向新目录，并显式传入冻结 --video、--prior、--intrinsics 与 near/far。按 track、pose、features、predict、export 分进程执行，先 near 再 far；重复主模型对照时复用同一套 bbox/pose/features 缓存。
5. 先复核估算 K 的 A 重放与归档结果差异及浮点容差；未经此核验不进入 B。完整具体控制见 04_AB_EXPERIMENT_PLAN.txt。本轮没有执行上述步骤。

五、当前结论
两人时序参数/网格完整，shape 稳定，但高速动作轮廓与相机深度存在需复核的误差。时序连续不能等同三维精度。
可在共同 camera 约定下合成两人；每人独立 global 不是共同球场坐标，且 camera/global 保存结果间不满足整段单一固定变换。
未发现当前视频可验证的真实 K/d；缺少相应光学配置、图像处理链及独立验证证据。未来项目硬件的 K 不能用于这个网络比赛视频。真实标定 B 与球场外参仍未完成。
