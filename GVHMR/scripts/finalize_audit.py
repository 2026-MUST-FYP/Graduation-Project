from pathlib import Path
import json,subprocess,datetime
r=Path(__file__).resolve().parents[1];repo=r/'GVHMR';run=r/'results/clip64'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
validation=read(run/'artifact_validation.json');assert validation['status']=='all checks passed'
combined=read(run/'combined_coordinate_check.json');assert combined['status']=='success'
resources=read(r/'audit/resource_summary.json');rows=[x for x in resources['rows'] if x['clip']=='clip64'];assert len(rows)==9 and all(x['status']=='success' for x in rows)
track=read(run/'tracking_summary.json');quality={p:read(run/p/'quality_metrics.json') for p in ['near','far']}
patch=subprocess.run(['git','diff','--binary'],cwd=repo,capture_output=True,check=True).stdout
new=['hmr4d/utils/geo/intrinsics_io.py','tools/demo/staged_badminton.py','tools/demo/combine_badminton.py','tools/demo/test_intrinsics_adapter.py','tools/demo/test_renderer_intrinsics.py']
for rel in new:
 result=subprocess.run(['git','diff','--no-index','--binary','--','/dev/null',rel],cwd=repo,capture_output=True);assert result.returncode in [0,1];patch+=result.stdout
(r/'audit/source_changes.patch').write_bytes(patch)
gitinfo={}
for name,args in {'commit':['rev-parse','HEAD'],'branch':['branch','--show-current'],'origin':['remote','get-url','origin'],'status':['status','--short'],'submodules':['submodule','status']}.items():
 gitinfo[name]=subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,encoding='utf-8',check=True).stdout.strip()
gitinfo['license']='Zhejiang University educational/research/non-profit; modifications must be open-source and noncommercial; retain attribution'
(r/'audit/final_git_state.json').write_text(json.dumps(gitinfo,indent=2,ensure_ascii=False),encoding='utf-8')
statuspath=r/'audit/reproduction_status.txt';s=statuspath.read_text(encoding='utf-8')
s=s.replace('GVHMR experiment preparation status','GVHMR reproduction status - completed 16/64-frame custom-video experiments')
s=s.replace('Cannot infer feasibility from parameter count. No GPU inference/OOM measurement has been completed yet.','Actual 16-frame and 64-frame runs completed for both athletes without OOM. See resource_summary.json for measured allocation peaks, NVML samples, CUDA free-memory endpoints and stage timings.')
s=s.split('\nCURRENT BLOCKER')[0].split('\nFINAL EXPERIMENT STATUS')[0]
s+='\n\nFINAL EXPERIMENT STATUS\nUbuntu migration to D:\\WSL\\Ubuntu-22.04 completed; isolated gvhmr environment verified. No pending installation blocker.\nOfficial sample demo: not separately run.\nCustom full-scene video: both 16 and 64 frames passed for both athletes.\nContinuous full SMPL-X meshes: exported for both tracks, camera and independent global frames.\nCourt world alignment: NOT completed; dataset K unknown.\nNo 517-frame inference performed.\nSee EXPERIMENT_REPORT_ZH.txt, results/clip64/artifact_validation.json and resource_summary.json for acceptance details.\n'
statuspath.write_text(s,encoding='utf-8')
qnear=quality['near']['reprojection_vs_ViTPose_not_ground_truth'];qfar=quality['far']['reprojection_vs_ViTPose_not_ground_truth']
lines=[
 'GVHMR 羽毛球双人实验报告',
 '状态：两名运动员均完成 16 帧与 64 帧推理、连续完整 SMPL-X Mesh 导出。未运行全部 517 帧。',
 '本报告中的全部结果为 NON_CALIBRATED 软件实验，不是球场坐标标定结果。',
 '', '1. 来源、环境和存储',
 f"官方仓库：https://github.com/zju3dv/GVHMR；branch={gitinfo['branch']}；commit={gitinfo['commit']}",
 '论文：https://arxiv.org/abs/2409.06662。源码使用作者官方仓库，没有替换为第三方修改版。',
 '许可证：浙江大学教育/科研/非营利用途许可；修改须开源、禁止商业用途、保留原有声明。详见 GVHMR/LICENSE。',
 'WSL2 Ubuntu 22.04；独立 Conda gvhmr：Python 3.10.22、PyTorch 2.3.0+cu121、torchvision 0.18.0+cu121、PyTorch3D 0.7.6。pip check 和导入检查通过。',
 'Ubuntu 虚拟磁盘已迁到 D:\\WSL\\Ubuntu-22.04；Linux Conda /home/zp/gvhmr-conda 物理存储也在 D 盘。环境版本锁定见 conda_explicit.txt、pip_freeze.txt。',
 '未修改 DMMR、MUC、MonoTrack、OnlineHMR 的环境。OnlineHMR 保持暂停。',
 '完整权重清单、官方链接、字节大小：weights_manifest.json；实际下载来源与 SHA256：../logs/downloaded_weights.json。',
 '官方 Google Drive 下载均触发配额限制，四个网络权重使用公开 Hugging Face camenduru/GVHMR 镜像，大小与官方清单相同并通过镜像 LFS SHA256 校验。官方未提供散列，不能宣称完成官方逐字节一致性验证。',
 'SMPL/SMPL-X 文件从既有本地模型只读复制；静态相机实验未下载/编译 DPVO。',
 '', '2. 数据及跟踪',
 '输入为原始帧 368–431（零起始编号）、64 帧、1280×720、30 FPS，完整场景无缩小、无分人视频裁剪。最小测试使用帧 368–383。',
 '调用官方 Tracker.track() 得到所有人；get_one_track() 实际按累计框面积选择一个人，不适合直接完成本次双人任务。',
 '根据既有运动员检测框的 IoU 和完整轨迹选取两个独立 ID，其他 ID（裁判/场边人员）排除。既有检测只用于选择，不代替官方 YOLO 检测。',
 f"近端 ID={track['selected_ids']['near']}、远端 ID={track['selected_ids']['far']}；均 64/64 帧有检测，无缺失补帧，选中 ID 不变。完整统计与框见 tracking_summary.json、各 preprocess/bboxes.csv。",
 '单一 ID 不自动证明没有身份切换；已结合位置、历史检测和可视化复核。结论只覆盖本段 64 帧，未证明 517 帧身份稳定。',
 '', '3. 4GB 显存和耗时实测',
 '使用分进程 tracker→ViTPose→HMR2 features→GVHMR→export，阶段间退出释放 CUDA；各轨迹缓存独立。所有网络 FP32，网络结构/权重未变。',
 'ViTPose batch=1，保留官方翻转测试，等效两个输入；HMR2 batch=1，仅当前批传到 GPU。img_ds=1.0 保留原图细节，网络内部官方人体输入尺寸不变。',
 '模型 | 参数量 | PyTorch allocated 峰值 MiB | reserved 峰值 MiB | Windows nvidia-smi 采样峰值 MiB',
 ]
for stage,label in [('track','YOLOv8x'),('pose','ViTPose-H'),('features','HMR2.0'),('predict','GVHMR')]:
 rr=[x for x in rows if x['stage']==stage]
 lines.append(f"{label} | {rr[0]['parameters']:,} | {max(x['torch_peak_allocated_MiB'] for x in rr):.2f} | {max(x['torch_peak_reserved_MiB'] for x in rr):.2f} | {max(x['whole_GPU_peak_MiB'] for x in rr):.0f}")
lines += [
 f"64 帧双人所有成功阶段子进程耗时合计：{sum(x['subprocess_seconds'] for x in rows):.2f} 秒（包括共享跟踪、模型加载和逐人导出，不含人工检查、下载/安装和双人合成）。双人合成额外 {combined['elapsed_seconds']:.2f} 秒。",
 '时长测量未做重复基准，不据此推断实时性能。全部原始显存采样/阶段日志均保留。',
 'Windows NVML 的采样用量与 WSL CUDA mem_get_info 的 total-free 口径不同。resource_summary.json 同时保存二者和 PyTorch 分配/保留峰值，不把采样数冒充精确物理显存峰值。',
 'NVIDIA WSL 限制参考：https://docs.nvidia.com/cuda/wsl-user-guide/ 。实证是本机上述设置完成推理且没有 OOM，不意味着默认 batch=16 或所有网络同时驻留也能运行。',
 '64 帧的预处理 GPU 峰值与 16 帧基本相同（固定微批）；主模型序列显存仍随长度增长，不能由 64 帧直接推断 517 帧可行。',
 '', '4. K 接口与坐标定义',
 '新增 --intrinsics JSON 接口：完整 3×3 K、image_size、source、calibration_status、image_is_undistorted、distortion、allow_resize。具体格式/运行命令见 RUN_COMMANDS.txt。',
 '完整 K 写入 K_fullimg；纯全图缩放用 diag(W/Wref,H/Href,1)@K，包含 fx、fy、skew、主点；裁剪/旋转需要另行变换 K。本实验尺寸未改变。',
 '裁剪和关键点均保留全图 bbox 坐标映射，HMR2 特征提取不另行估算焦距；框中心射线和相机平移使用完整 K 的逆。',
 '单元检查通过：原 fx=fy 行为一致、完整 K 正逆变换、非等比缩放、无效输入拒绝。CUDA 实际三角形渲染检查通过，测试包含 fx!=fy、skew、偏心主点。',
 '网络学习到的框尺度条件仍是 b/fx；支持一般 K 的几何计算不意味着已验证任意焦距比例下的模型精度。',
 '当前视频无确认的真实 K。明确使用 estimate_K 的 K=[[1468.60478,0,640],[0,1468.60478,360],[0,0,1]]，按软件测试假设忽略畸变，未套用项目未来硬件相机的 K。',
 '静态模式跳过 DPVO/VO；R_w2c=I 是算法输入假设，不能当成摄像机相对球场的实际外参。',
 'incam：相机原点、x 向右、y 向下、z 向前；两人 K/帧号/轴定义相同，可在此约定下合并 Mesh。两人推断深度和真实米制相对位置没有标定验证。',
 'global：各人独立重力/朝向对齐与落地处理，有各自原点；未将两份 global 结果直接合并为球场世界坐标。',
 '球场外参只研究流程：本视频真实 K 与畸变 + 有米制坐标的分散场线交点 → solvePnPGeneric/IPPE 或 H~K[r1 r2 t] → 正深度/相机位置检查 → LM 优化与保留点重投影检验。',
 'OpenCV 输出 X_cam=R X_court+t；Mesh 转球场需 X_court=R.T@(X_cam-t)。K 未确认，因此没有生成外参文件或虚假球场标定。',
 '', '5. Mesh 验收和局限',
 '两人各 64 帧完整 SMPL-X，10475 顶点、20908 三角面；camera/global 参数、NPZ 和逐帧 OBJ 均保存，已检查数值有限、帧号一致、所有 OBJ 顶点面数完整。',
 f"相对 ViTPose 可见点的重投影误差：近端平均 {qnear['mean_px']:.2f}px / P95 {qnear['p95_px']:.2f}px；远端平均 {qfar['mean_px']:.2f}px / P95 {qfar['p95_px']:.2f}px。",
 '这些是与预测 2D 关键点的一致性指标，不是真实标注误差；远端人物更小，不能用更低像素误差断言三维更准确。',
 '两条轨迹的 betas 跨帧极差均为 0，未见逐帧体型漂移；官方推理本身对形状取序列平均，因此这不是独立的形状准确性证据。',
 '详细手指/面部运动没有被 GVHMR 估计，SMPL-X 对应部分使用身体模型默认值。挥拍细节和球拍本身不在该重建范围。',
 '动作检查见各 motion_review_contact_sheet.jpg、worst_reprojection_*.jpg 及 visual_review.txt；每帧数据和视频供后续人工检查。',
 '', '6. 验收状态分开记录',
 '官方自带示例视频 Demo：未单独运行。',
 '本次自定义视频推理：16 帧和 64 帧均成功，两人。',
 '两人连续动态 SMPL-X Mesh：已生成并导出，可在共同相机坐标约定下可视化。',
 '球场世界坐标对齐：未完成，缺少本视频可信标定。',
 '完整 517 帧实验：未运行。',
 '', '入口文件',
 '../results/clip64/original_vs_two_meshes.mp4：原图与双人 Mesh 对照。',
 '../results/clip64/two_players_camera_overlay.mp4：同画面双人 Mesh。',
 '../results/clip64/two_players_camera_meshes.mp4：共同相机视角下的纯 Mesh 动画。',
 '../results/clip64/near、far：各自参数、OBJ、NPZ、重投影视频、关键点残差和缓存。',
 'source_changes.patch：全部官方源码改动及新增适配文件。',
 ]
(r/'audit/EXPERIMENT_REPORT_ZH.txt').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'patch_bytes':len(patch),'verified_64_frames_two_athletes':True,'report':str(r/'audit/EXPERIMENT_REPORT_ZH.txt')},ensure_ascii=False,indent=2))
