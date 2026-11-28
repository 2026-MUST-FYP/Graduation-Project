# MonoTrack 第一条真实羽毛球 Rally：从可视化方向修正到标定与时间对齐验证

> 核对日期：2026-10-17。本文从“视频下半场击球，但 3D 视图看起来从上半场发出”的讨论开始，回顾此后的任务。涉及的真实视频和结果位于 `D:\毕设\调研阶段\test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001`，仓库根目录是 `D:\毕设\调研阶段\test_MonoTrack\monotrack`。本文是讲解与证据索引，没有修改重建源码、数据或已有实验结果，也没有重新运行优化器。

## 一、先说明本文能证明什么

我核对了现存 Python 源码、真实数据目录中的 CSV/PNG/MP4/`manifest.json`、两份源码诊断报告及实验表。Git 当前工作树的 MonoTrack 原始源码没有跟踪文件差异；这一阶段增加的可视化脚本、诊断脚本和报告显示为**未跟踪文件**。因此，`git diff` 无法提供这些文件从第一次创建到每次编辑的逐行历史。下面关于“修改前”的叙述，只有在用户对话、现存注释、输出文件或诊断记录能够交叉支持时才作判断；不能从 Git 还原的精确编辑顺序会明确说明。文件时间可帮助梳理先后，不能当成完整操作日志。

这条 Rally 来自 `manifest.json` 记载的 TrackNetV2 `Test/match1/video/1_05_02.mp4`，原始羽毛球坐标来自相应的 `1_05_02_ball.csv`。工作目录中的 `video.mp4` 是该原视频副本。视频为 **1280×720、30 fps、517 帧**。已经人工准备 court 六点、16 个 hit、两名球员在 hit 帧的脚部位置；它们都曾通过结构检查。该视频**没有逐帧 3D 羽毛球真值**。因此真实数据上的 `34 px` 等数字是二维重投影偏差，不能写成“三维误差多少厘米”。

正式比较对象是 `reconstructed_3d_baseline_aligned.csv`：原始公开 `RallyReconstructor` 算法、真实 court/pose/hit/2D shuttle 输入、`recon_first=False`，将原始输出按视频帧正确取出 **29–452，共 424 个 3D 帧，15 个真实 shot**。文件名里的 `aligned` 只表示**输出 CSV 行与原视频帧对齐**，不表示内部优化目标的时间采样已修正。此前的无后缀 `baseline` 和 `baseline_corrected_court` 文件保留为历史产物，不能混入正式指标。

## 二、先懂整体流程：单目视频为什么需要物理模型

单帧图像中的一个羽毛球像素点，只说明羽毛球位于相机视线的一条射线上。沿这条射线取不同深度，会得到许多不同的三维位置，却可投影到几乎同一像素。单目相机仅靠单帧不能确定深度。MonoTrack 增加了四类信息来缩小解空间：球场的实际尺寸、相机投影、每帧二维球位置、球员及击球时刻，再要求每个 shot 的运动符合简化空气阻力模型。这是**模型辅助的三维估计**，并非直接测量三维坐标。论文也明确将单目深度歧义与缺失观察视为困难。[论文原文：方法与局限](https://arxiv.org/html/2204.01899)

```text
原视频 / TrackNetV2 2D 球标注 ───────────────┐
球场六点 ──> 地面 H 与 3D 投影矩阵 P ─────────┤
bottom/top 脚踝 ──> 球员地面 XY ─────────────┤
hits.csv ──> 相邻 hit 的 shot 时段 ──────────┤
fps ──> 每步模拟时间 ────────────────────────┘
                  ↓
       每段优化起点、初速度、阻力系数
                  ↓
       数值积分出 3D XYZ → 投影回视频检查残差
                  ↓
       拼接并导出逐帧 3D；额外计算可视化/诊断
```

具体输入读取位于 [`run_real_rally_reconstruction.py`](../python/ai-badminton/run_real_rally_reconstruction.py) 的 `read_inputs()`；原始核心为 [`rally_reconstructor.py`](../python/ai-badminton/src/ai_badminton/rally_reconstructor.py) 的 `Court3D`、`reconstruct_one_hit()` 和 `reconstruct()`。球员脚点读取见 [`pose.py`](../python/ai-badminton/src/ai_badminton/pose.py)，缺失球点处理见 [`trajectory.py`](../python/ai-badminton/src/ai_badminton/trajectory.py)。运行真实基线时没有重新调用 TrackNet、MMPose、HitNet 或 TensorFlow；我们使用已转换和人工标注的输入文件。

### 2.1 两套坐标，不能混为一谈

* 图像坐标 `(u,v)` 的单位是像素，原点在画面左上角，向右为 `u` 增大，向下为 `v` 增大。
* 世界坐标 `(X,Y,Z)` 的单位按代码约定为米：`X=0..6.1` 是球场左右宽度，`Y=0..13.4` 从**远端上半场**延伸到**近端下半场**，`Z=0` 为地面，Z 向上。网位于 `Y=6.7`，两侧柱顶高 `1.55`。
* `hit=1` 表示 bottom/近端球员击球，`hit=2` 表示 top/远端球员击球。[`pose.py:111`](../python/ai-badminton/src/ai_badminton/pose.py#L111) 将 `poses[0]`、`poses[1]` 分别读为 bottom/top。脚底位置是左右脚踝像素的中点（[`pose.py:77`](../python/ai-badminton/src/ai_badminton/pose.py#L77)），由地面单应矩阵换成 normalized court `(x,y)∈[0,1]^2`，再乘 `[6.1,13.4]`。

这里的 `X/Y` 是地面平面中的两个方向，`Z` 才是高度。把 3D 图中的近端/远端视觉方向调换，并不需要把轨迹数据的 Y 数值乘 `−1`。

### 2.2 Court3D 怎么建立相机

`court.out` 是六行 `x;y`，没有表头。当前原始六点为：

| raw 点 | 当前像素 | 图像上的物理位置 | 源码给予的世界点（m） |
| --- | ---: | --- | --- |
| `pts[0]` | `(105,663)` | 近端左侧单打边线 × 底线 | `(0,13.4,0)` |
| `pts[1]` | `(431,257)` | 远端左侧单打边线 × 底线 | `(0,0,0)` |
| `pts[2]` | `(870,283)` | 远端右侧单打边线 × 底线 | `(6.1,0,0)` |
| `pts[3]` | `(758,709)` | 近端右侧单打边线 × 底线 | `(6.1,13.4,0)` |
| `pts[4]` | `(254,265)` | 左网柱顶 | `(0,6.7,1.55)` |
| `pts[5]` | `(880,302)` | 右网柱顶 | `(6.1,6.7,1.55)` |

[`court.py:187–191`](../python/ai-badminton/src/ai_badminton/court.py#L187) 把四角重排为 `[pts1,pts2,pts0,pts3]`，即 `[UL,UR,LL,LR]`。它是二维 homography 所需的顺序，不是沿四边形周界依次走的顺序。若按 `0→1→2→3→0` 绘制会出现 `UR→LL` 的假对角线；外框应按 `0→1→3→2→0` 绘制。后续诊断已更正绘图误读。

地面 `Court` 用四角计算 3×3 单应矩阵 `H`，仅适用于 `Z=0` 地面点，例如脚踝落地位置。`Court3D` 用四个地面角及两个柱顶的三维—二维对应点，拟合 3×4 投影矩阵 `P`（[`rally_reconstructor.py:15–58`](../python/ai-badminton/src/ai_badminton/rally_reconstructor.py#L15)）。一个三维点投影为：

$$\begin{bmatrix}q_u\\q_v\\q_w\end{bmatrix}=P\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix},\qquad (u,v)=\left(\frac{q_u}{q_w},\frac{q_v}{q_w}\right).$$

这不是“每个图像像素直接查出唯一 3D 点”。它也没有独立估计镜头畸变。原代码把 `P[2,3]` 固定为 1，线性最小二乘拟合其余 11 个参数。六个训练点投影回自身几乎无误，只能说明方程求解自洽；如果把单打线错误地当作双打外线，也一样可以得到很小的训练残差。

### 2.3 每个 shot 怎么产生一条三维轨迹

设相邻 hit 是帧 `a` 和 `b`，`N=b−a`。待优化参数有七个：

$$p=(X_0,Y_0,Z_0,V_{X0},V_{Y0},V_{Z0},C).$$

其中前三个是起点，接下来三个是初速度，`C` 是该段的二次阻力系数。代码令重力 `g=(0,0,-9.8)`，每个视频帧使用 30 个积分子步：

$$v_{j+1}=v_j+\Delta t\,[g-C\lVert v_j\rVert_2v_j],\qquad x_{j+1}=x_j+\Delta t\,v_{j+1}.$$

“二次阻力”指加速度的阻力项含速度大小乘速度向量；速度越大，减速越明显。位置更新用的是**已更新的速度**，所以不是普通无阻力抛物线。当前 30 fps 下 `Δt=1/900 s`。初始猜测：击球球员脚底的地面 XY、`Z=1.7 m`，速度的水平分量由起止两球员脚点与 `N/fps` 算，`C=0.2`。当上一段终点被接受时，起点初猜改为继承的三维终点 `s3d`。bounds 限制初始 XY 在对应半场、初始 Z 在 `[0.1,6]`、速度分量及 C；**它们不约束积分后的所有点**。[`reconstruct_one_hit():81–101`](../python/ai-badminton/src/ai_badminton/rally_reconstructor.py#L81)

每试一组参数，就积分出三维路径，再用 `P` 投回每帧图像，与输入二维球位置比较。优化器为 SciPy `SLSQP`。源码实际目标函数包含像素残差的六次范数聚合、接球球员地面 XY 位置的终点 prior。通俗地说，前者鼓励轨迹“在视频中跟球点重合”，后者鼓励末端靠近接球球员。它**不是**我们报告的逐帧欧氏误差均值。目标函数返回值见 [`rally_reconstructor.py:121–167`](../python/ai-badminton/src/ai_badminton/rally_reconstructor.py#L121)：

$$L(p)=\left[\sum_{i\in\mathrm{used}}(|\hat u_i-u_i|^6+|\hat v_i-v_i|^6)\right]^{1/6}
 +\left(\|P_{:,0:3}\|_2\,\|x_{\rm terminal,XY}-x_{\rm receiver,XY}\|_2^6\right)^{1/6}.$$

`used` 是读入并经过缺失值处理后被目标函数采纳的帧。论文介绍的概念模型含**击球者起点 prior、接球者终点 prior、落地点越界惩罚**；当前公开 Python 函数中 hitting foot 仅用于初猜/bounds，并没有对称的起点损失；`out_loss` 虽被算出，却未加入返回目标。论文也写有不同的高度/速度约束表达，不应把论文公式直接当作此 Python 文件实际执行的公式。[论文 §4.5](https://arxiv.org/html/2204.01899)

### 2.4 两种“误差”与两种“跳变”

有 3D 真值的合成数据可算：`e_i^{3D}=||x_i^{pred}-x_i^{GT}||₂`，单位米/厘米。本条真实视频无这样的真值，只能算有效观测帧的 `e_i^{2D}=||project_uv(x_i^{pred})-(u_i^{obs},v_i^{obs})||₂`，单位像素。这个值小，不保证 3D 深度、场内位置或过网高度正确，因为一条相机射线上的不同三维位置都可能投到相近像素。

“击球边界跳变”也有两种量：常规视频帧步长 `||x_{h}^{next}-x_{h-1}^{prev}||` 包含正常的一帧运动；真正检查两段是否在同一击球时刻衔接，应比较上一段被省略的终点 `x_h^{prev}` 与下一段起点 `x_h^{next}`。第二种量此前未包含在初版可视化柱状图中，后续源码诊断才精确算出。

## 三、从“方向相反”之后的工作顺序

### 3.1 3D 视频方向修正：修的是视角，不是轨迹

**为什么做：** 你看到左侧原视频的下半场球员击球，而右侧 3D 球场显示的飞行方向像由上半场出发。应先区分“数据 Y 符号错了”与“绘图观察方向不符合视频”。此前脚点—court XY 映射已显示 bottom 球员在较大的 Y 一侧；现存 [`visualize_real_rally_3d.py:161–170`](../python/ai-badminton/visualize_real_rally_3d.py#L161) 注释也说明正 Y 应画成靠观察者的一侧。

**具体处理：** 3D 轴用 `ax.set_ylim(13.4,0)` 反转显示方向，保持读取的 `reconstructed_3d_baseline_aligned.csv` 的 XYZ、Court3D 投影矩阵、视频帧映射完全相同。这影响 Matplotlib 画面的近远呈现，不改变输出坐标，也不能降低任何重投影误差。现存代码可直接验证该行；该文件未纳入 Git，无法从 `git diff` 证明精确的修改前代码，只能根据你的问题与现存注释说明修改目的。文件时间为 2026-10-15 23:54；同日生成了分屏与纯 3D 视频。

**输出：** `visualization_baseline_aligned.mp4` 的左边是原视频和 2D 球点，右边是 3D 球场、当前 XYZ 和过去 20 帧尾迹；`visualization_3d_only_baseline_aligned.mp4` 只保留右侧画面。0–28、453–516 无三维输出时写 `no 3D reconstruction`。二者按 CSV 的 frame 列逐帧取 29–452，不重新重建。[视频脚本](../python/ai-badminton/visualize_real_rally_3d.py)

**得到的结论：** 用户最初指出的视觉方向问题按代码被处理，但“有些 3D 轨迹与原视频不一致”仍存在。这次可视化修正不是科学意义上的 3D 算法修复。

### 3.2 逐帧重投影和击球边界图：把主观不一致量化

**为什么做：** 仅看分屏视频很难判断 3D 点在原画面中偏离真实球多少，也很难定位突然断开的帧。2026-10-16 新增 [`visualize_real_rally_errors.py`](../python/ai-badminton/visualize_real_rally_errors.py)，读取**已有** baseline XYZ、原视频、2D trajectory、hits 和当前 court，调用 `Court3D.project_uv()` 计算逐帧投影，不执行 SLSQP。

**做了什么：** 视频和接触图上黄色圆点是有效 2D 球标注，洋红色十字是重投影点，白线连出像素差；误差曲线按 frame 画并标 hit。另画整条 3D 轨迹、每个 hit 前后各约 5 帧的局部轨迹、相邻帧边界位移柱状图；绘图的 Y 轴沿用上述显示方向。只在原始 `Visibility=1` 且 X/Y 非零时评价。输出包括 `reprojection_overlay_baseline_aligned.mp4`、`reprojection_error_curve_baseline_aligned.png`、`reprojection_overlay_examples_baseline_aligned.png`、`3d_hit_boundary_overview_baseline_aligned.png`、`3d_hit_boundary_local_trajectories_baseline_aligned.png`、`3d_hit_boundary_jump_distances_baseline_aligned.png` 以及两个诊断 CSV。[逐项文件说明](../python/ai-badminton/REAL_RALLY_OUTPUTS_GUIDE.md)

**实测：** 正式 baseline 的 424 帧 3D 中，393 帧可与有效原始球标注比较；重投影均值 **34.018 px**、中位数 **17.978 px**、最大 **202.469 px**。在 14 个有重建结果的内部 hit 边界里，7 个相邻帧位移超过 1 m：frame 112、130、224、242、322、373、399，分别为 **3.996、8.306、2.969、5.318、3.088、5.728、4.153 m**。[原始逐 hit 表](../../data/TrackNetV2/real_rally_work/real_rally_001/3d_hit_boundary_jumps_baseline_aligned.csv)；该相对路径仅供仓库布局参考，数据实际在仓库的兄弟目录 `data/`。

柱状图将异常**暴露**出来，但这时还不知道是数据、求解器还是拼接造成；且 `h−1→h` 的距离不能严格等同于同一时刻的接缝。这促成了下一步源码级诊断。

### 3.3 文件位置与来源说明：保留结果的来历

用户随后询问“具体位置在哪里”“每个 PNG/MP4 的意义”“处理的是哪个原视频”。对应的现存说明文件是 [`REAL_RALLY_OUTPUTS_GUIDE.md`](../python/ai-badminton/REAL_RALLY_OUTPUTS_GUIDE.md)，写于 2026-10-16；`manifest.json` 则明确给出 TrackNetV2 `Test/match1` 的 `1_05_02.mp4` 与 `1_05_02_ball.csv` 原路径及工作目录中的副本。此阶段是**溯源和解释已有输出**，没有找到新的重建算法改动。

阅读旧说明时要注意其时代边界：它在后来“单打角点被赋予双打宽度”的独立检查之前写成。“court 顺序/脚点都正确”是当时的结论；现在可进一步区分**排列正确**与**点所指的真实球场线是否正确**。

### 3.4 正式基线七处跳变：从图形现象追到实际数据流

**为什么做：** 相邻帧可相差数米，不符合一次正常连续飞行。新建 [`diagnose_baseline_jumps.py`](../python/ai-badminton/diagnose_baseline_jumps.py) 和 [第一份详细报告](real_rally_001_baseline_jumps/REPORT.md)。脚本先用单 shot 最小测试截获原始函数的 loss 与输出闭包，再包装原始 SLSQP 重放整个 baseline，记录每段实际继承的 seed、优化参数、被 `traj[:-1]` 省略的终点、40 px 接受门限和接缝。没有改原始优化器或原文件。

**可靠性核对：** 原始 `reconstruct()` 返回 `(453,3)`，row 0–28 为 `[-1,-1,-1]`，真实 row 29–452 对应同号视频帧。15 个真实 shot 加 1 个虚拟 0→29 段，共 16 次原始优化，均显示 `success=True`。重放结果与已保存的正式 baseline 逐帧 XYZ 最大差约 `1.84×10⁻¹⁵ m`；相关源码和输入的 SHA256 前后相同。`recon_first=False` **没有跳过**虚拟段的求解，仅在最终输出中覆盖前 29 行且不把虚拟段终点传给真实首段。虚拟段不是七处内部跳变的直接原因。[重放验证](real_rally_001_baseline_jumps/baseline_replay_verification.json)

**最小测试发现的实现分叉：** 原 loss `f(p)` 有 `s3d` 时直接设 `x=s3d`（[`rally_reconstructor.py:121–124`](../python/ai-badminton/src/ai_badminton/rally_reconstructor.py#L121)）；但导出的 `get_trajectory(res.x)` 始终设 `x=res.x[:3]`（第 106–108、168 行）。测试保持速度和 C 不变，仅换参数位置，loss 完全不变，两条导出轨迹却整体平移 **4.262 m**；数值恒等残差约 `8×10⁻¹⁵`。这个示例使用已保存 frame 111，不冒称是真正的 frame 112 继承终点。实际端点由后续完整重放取得。[最小测试结果](real_rally_001_baseline_jumps/minimal_probe.json)

| hit frame | 原图相邻帧步长 m | 同一 hit 时刻两段间隙 m | 上段终点误差 px | 当时直接机制 |
| ---: | ---: | ---: | ---: | --- |
| 112 | 3.996 | 4.235 | 32.832 | 继承了场外 seed；导出起点 Y 被 bounds 裁到 0，loss 仍用旧 Y |
| 130 | 8.306 | 8.575 | 229.900 | 前一段未通过 40 px 门限；下一段自由起步 |
| 224 | 2.969 | 3.141 | 16.762 | 继承场外 seed；导出起点 X/Y 被裁到 0 |
| 242 | 5.318 | 5.715 | 168.995 | 前段门限失败；下一段自由起步 |
| 322 | 3.088 | 2.910 | 52.828 | hit 帧球标注缺失、用插值点作门限，随后重置 |
| 373 | 5.728 | 5.792 | 19.760 | 继承负 Z、错误半场的 seed，导出 Y/Z 被裁到 6.7/0.1 |
| 399 | 4.153 | 4.140 | 189.506 | 前段门限失败；下一段自由起步 |

完整坐标及 14 个内部边界见 [逐边界证据](real_rally_001_baseline_jumps/boundary_causal_evidence.csv)。frame 267 还有一个约 **0.121 m** 的同一时刻分叉，原因是负 Z seed 裁至 0.1；相邻帧净位移仅约 0.072 m，所以最初的“超过 1 m”统计漏掉了它。

这七处包含两条因果链：frame 112/224/373 是 loss 与导出起点不一致、bounds 裁剪造成的直接平移；后续 130/242/399 是前段输出投影严重偏离下一 hit 而触发 `<40 px` 判断失败，接收方 seed 被清空，新段没有跨段位置等式约束。仅用原有参数**事后消除已测得的常量平移**，130/242/399 前段的端点门限从 229.900/168.995/189.506 px 分别降至 11.041/20.091/25.882 px。这是诊断性数值反事实，没有重新优化，不能当作已运行的修复轨迹。

frame 322 的证据应单独看。该 hit 的原始球点缺失，轨迹读取器插值得到 `(608.5,308.5)`；末端门限 52.828 px 使下一段重置。shot 11（322→373）有 21/51 帧来自填补，解的 `VY=0`、Y 几乎不动，末端 Z 为负。不能仅凭这些情况说人工 hit 错了；数据缺失、单目多解和目标函数的不足都可能参与。[第一份报告逐段解释](real_rally_001_baseline_jumps/REPORT.md)

### 3.5 相机和时间对齐的独立验证：旧结论需要再细分

**为什么做：** 七处跳变已可在代码中解释，但球场物理标定是否正确、时间修正是否真的“只改一个量”、为什么部分段改善而部分段恶化，仍需对照实验。新增 [`validate_calibration_and_time.py`](../python/ai-badminton/validate_calibration_and_time.py) 和 [第二份详细报告](real_rally_001_calibration_time_validation/REPORT.md)。所有候选矩阵和实验结果存于独立 `diagnostics/` 目录；正式 baseline、`court.out`、真实标签都未替换。

**独立标定检查：** 先前的 24 排列诊断正确找到了 raw `LL,UL,UR,LR`，且 16/16 脚点落在代码定义的球场和对应半场；这证明排序和脚点映射的**内部逻辑**可用，却不能证实四个像素点落在双打外边线。frame 29 原画面显示当前四角更接近**单打边线与底线的交点**，但程序把它们当成 6.1 m 双打四角；单打线间距是 5.18 m，因此地面横向尺度约被放大 `(6.1/5.18−1)×100%=17.76%`。这能改变地面 XY 和 3D 投影推断。论文要求四个实际球场边界角与两个网柱顶点；本地误用的是当前复现输入的物理身份，不是角点排列错误。[原/候选叠加图](real_rally_001_calibration_time_validation/01_geometry_baseline.png)、[单打身份候选叠加图](real_rally_001_calibration_time_validation/01_geometry_singles_hypothesis.png)

实验将同一组六个像素点保持不变，只把四角世界 X 从 `0/6.1` 换成 `0.46/5.64`，两个网柱及最小二乘拟合形式保持不变。另在原图人工读出 **12 个未参加拟合的地面场线特征**（近似点击误差约 ±4 px）进行检验：

| 几何解释 | 六个训练点最大残差 | 独立点中位数 | 独立点 P90 | 独立点最大值 |
| --- | ---: | ---: | ---: | ---: |
| 当前正式 court 解释 | 0.099 px | **46.862 px** | 59.070 px | 60.407 px |
| 单打角点物理身份候选 | 0.083 px | **2.325 px** | 4.350 px | 6.331 px |

两组训练残差都极小，但独立可见场线相差很大。这是“投影自洽≠物理标定正确”的具体例子。现有独立点主要位于地面，柱顶高度点本身参加了拟合；尚无独立的离地 3D 控制点，故 **2.325 px 不是 3D 标定精度或 3D 羽毛球误差**。候选尚未用于重建正式 rally，也无法把七处跳变中的某几米定量归因给它。[独立点 CSV](real_rally_001_calibration_time_validation/independent_visual_check_points.csv)、[完整候选和残差](real_rally_001_calibration_time_validation/calibration_audit.json)

**时间最小实验：** 导出函数在子步 `t=0,30,60,…` 保存位置，即第 `k` 个视频帧对应第 `30k` 次位置更新；原 loss 从 `t=1` 循环，在 `t=30,60,…` 的**本步位置更新之前**投影，却把投影配给 `observation[a+k]`。因此配对的是第 `30k+29` 次位置更新后的状态，30 fps 偏移 `29/900=0.032222 s≈0.967` 帧。实际截获原函数闭包，在 25/30/60 fps 与逐子步积分阵列核对，原采样/实验采样/输出采样的最大差均为 0。[实测索引表](real_rally_001_calibration_time_validation/measured_sampling_identity.csv)

已有的 `run_real_rally_time_alignment_ablation.py` 并非严格单行时间改动：它把每个像素观测移到真正的输出帧状态，还将接球球员 prior 的终端状态从第 `30N−1` 次位置更新后移至 `30N` 次。另外，它逐 shot 重新估计，40 px 门限一改变，下一段继承/重置也会变；因此“15 段使用完全相同初猜”的说法只能对**冻结入段 seed 的分段实验**成立。独立诊断通过复刻原方法、保存差异 patch 以及逐段 objective 恒等检查，把这两项变化分开。没有新增起点 prior，也没有改 SLSQP、bounds、物理参数或损失权重。[原始与严格时间差异](real_rally_001_calibration_time_validation/B_time_only_source_diff.patch)

五组指标采用同样 424 个输出帧，并只在其中 393 个有效原始球观测上算像素误差。A/T 是已保存结果；B/C 各冻结 A 的每段入段 seed；B-seq 从首段开始按严格时间修正顺序传 seed。**B/C 冻结版是因果探针，不是一条独立连续重建完成的 Rally**。增加的 45 次分段优化均返回 success。此表中“C”是接球 prior 子步对照，不是更早 synthetic 实验的“加 start prior”的 C。

| 变体 | 平均 px | 中位 px | P90 px | 最大 px | XY 越界帧 | 负 Z 帧 | 同时刻最大接缝 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 原始 `baseline_aligned` | 34.018 | 17.978 | 94.250 | 202.469 | 40 | 4 | 8.575 |
| T 已有 `time_aligned` | 39.008 | **12.390** | 142.681 | 394.774 | 63 | 9 | 9.911 |
| B 冻结初值，仅改时间 | 32.585 | 12.336 | 115.973 | 218.883 | 58 | 9 | 8.749 |
| C 冻结初值，时间加接球 prior 子步 | 32.576 | 12.340 | 115.980 | 218.523 | 58 | 9 | 8.745 |
| B-seq 顺序运行，仅改时间 | 39.024 | 12.390 | 142.709 | 394.951 | 63 | 9 | 9.914 |

T 相比 A 虽有 **10/15 段**平均像素残差改善，整体中位也下降，但平均、P90、最大值、越界、负高度和接缝多项恶化。B 与 C 很接近，说明接球 prior 的一个子步差别不是主要恶化原因；B-seq 与 T 又很接近，说明**顺序 seed 传播**解释了 B-frozen 与整条 Rally 的巨大差别。具体例子：shot 1 末端门限从 A 的 33.745 px 变为 T 的约 40.194 px，跨过 `<40` 判断，使 shot 2 的入段从继承变为自由初始化；shot 7 的平均残差 A 为 92.308 px，B-frozen 为 115.222 px，T 为 242.375 px，上一段场外 seed 与起点分叉把偏差继续放大。shot 6 的像素均值虽然下降，T 的最大平面越界却达到 **8.044 m**。所以时间对齐改动需要继续研究，不能只凭中位数宣告修复成功。[15 段完整指标](real_rally_001_calibration_time_validation/per_shot_all_metrics.csv)、[多指标图](real_rally_001_calibration_time_validation/02_multimetric_controls.png)

当前 `fps=30` 使原实现的积分步长恰好每帧 1/30 s；源码 `fr_adjust=30/fps` 与 `dt=fr_adjust/(fps×30)` 组合，在非 30 fps 会令每视频帧模拟 `30/fps²` 秒。这是另一个可核查的实现问题，但**不能解释本条 30 fps Rally 的异常**。

## 四、论文方法局限、公开源码问题、当前复现输入问题

| 层次 | 证据与解释 | 目前判断 |
| --- | --- | --- |
| 论文方法的普遍局限 | 单目投影缺少直接深度约束；球速度高、会遮挡或飞出画面；飞行时阻力可能变化，翻滚/切削旋转未由固定 C 的简化模型完整描述。论文也指出短 shot 和离画段观察不足，hit 检测错误会连带破坏相邻 shot。[论文 §5](https://arxiv.org/html/2204.01899) | **客观局限，非本次代码修复即可完全消除**。真实视频无 3D GT，不能直接验证深度精度。 |
| 公开 Python 实现和论文叙述不一致 | 论文最终损失列出 hitting/receiving 两侧 prior 与越界惩罚；当前源码缺显式 hitting prior，`out_loss` 算出却没参与返回。高度/速度 bounds 形式也与论文表述不同。 | **源码事实已核实**。不能把论文公式或论文 8 cm 合成结果当作当前这份代码的保证。 |
| 公开 Python 实现的内部不一致 | loss 采样相对导出晚 29 子步；继承 seed 时 loss 用 s3d、输出用可能被 bounds 截断的 p[:3]；拒绝 seed 后无跨段连续性约束；原函数不检查 `OptimizeResult.success`。 | **直接由源码、最小测试和原始重放证实**。其中起点分叉直接造成几处米级输出平移。 |
| 当前真实数据复现的输入问题 | court 四角 raw 顺序与代码匹配，16/16 hit 脚点也映射到内部定义的场内；但四个像素实际更接近单打线，原代码按双打 6.1 m 外框解释。 | **独立地面场线对照强烈支持物理尺度错配**；离地高度尚需独立验证，尚未量化其对最终 3D 的贡献。 |
| 当前真实数据的观测质量 | 原始 `Visibility=0` 有 28 帧；额外 91、99、334 三帧虽标可见但 Y=0，也被 `Trajectory` 视为缺失，共 31 帧被填充。shot 11 有 21/51 帧填补。 | **数据与读取逻辑已核实**。长段填补不是真正测到球；不能因此擅自修改 hit 或脚标注。 |
| 时间变体的归因问题 | 旧 `time_aligned` 同时后移接球 prior 1 个子步、改变门限传播路径；严格冻结/顺序对照已分离这两层。 | **已核实并量化**。它是研究变体，不是新的正式 baseline。 |

**关于论文数字：** 论文报告自己的 10,000 条合成轨迹、带 ±0.5 m 球员位置噪声条件下约 8.0 cm 的平均重建误差，并列出三场真实比赛的二维重投影误差。本文的 1 条 Rally、不同数据准备方式、当前公开源码和未获验证的三维标定，与论文实验协议不等同。特别不能把这里的 34.018 px 换算成“几厘米”，也不能把观察到的 3D 不连续直接算作相对真实三维轨迹的误差。[论文实验部分](https://arxiv.org/html/2204.01899)

## 五、Video Depth Anything：本阶段没有可核实的实验记录

此次查看了仓库中的 Python/Markdown/诊断输出和本项目 `data` 目录的相关文件名，没有发现 Video Depth Anything（VDA）的脚本、权重、深度图、运行日志、结果表，也没有在从“方向相反”起的对话中找到一次可核实的 VDA 运行。因此**不能描述其参数、方法、结果或说它改善过 MonoTrack**。

从研究定位上说，视频深度估计若将来引入，可以提供额外的深度线索，或帮助检查被投影歧义掩盖的轨迹。但它预测的深度需要定义相机坐标、绝对尺度、画面中细小高速羽毛球的观测质量，以及与 MonoTrack 世界 Z/Y 的转换；它不能代替球场物理标定和 3D 真值。若未来要做，应另设基线、固定输入、保存逐帧深度及跨帧一致性指标，并与现有 A 做受控对比。这是**下一步构想，不是已做实验或实测结论**。

## 六、项目当前进展与下一步

**已解决或已可靠定位：** Windows/Python 3.8 环境能调用 3D 核心；首条真实 Rally 数据结构、hit 与脚点已能输入；正式 baseline 29–452 的 CSV 对齐已核实；3D 图视觉上下方向已调成与视频一致；重投影和边界诊断图/视频已保存；原始 baseline 已被数值精确重放；七处大跳变的直接机制与时间采样偏移均有源码和最小实验证据。

**部分改善或只得到候选：** 严格时间采样对某些段提高像素一致性，但并未让整条 Rally 的尾部误差或 3D 合理性稳定改善；将当前四角视为单打角点显著改进了独立**地面**线投影，但尚未得到独立离地标定证明，也未生成新的重建基线；已有 16/16 脚点在场内的结论仍是“在当时错误宽度定义下”的内部一致性结论。

**仍未解决：** 真实羽毛球 3D 深度没有真值；失效的越界惩罚、固定 seed/导出起点不一致和条件式断段还在原代码中；hit 322 后长缺失段的各误差因素未被完全拆开；目前也没有 VDA 的实验数据。

建议按下面顺序做后续研究，每一步保存为单独 variant，并同时报告 median、P90、max、接缝、越界、负高度及有效 2D 观测数：

1. **先解决输入几何的物理身份。** 在不覆盖旧 `court.out` 的情况下，创建新的六点标定候选，用双打外角或明确的单打角世界坐标，并用独立场线和额外离地控制点验证。必要时检查镜头畸变和相机位置。保持当前 A 文件作永久参照。
2. **单独验证固定 seed 与导出起点统一。** 设计仅改变这一处分叉的实验，明确不可行 seed 的处理，不静默裁剪；先沿用原时间采样，才能估算这项实现错误的贡献。继而与“仅像素时间对齐”作 2×2 对照。
3. **改进跨 shot 连续性与门限诊断。** 击球瞬间位置应连续，速度可突变；记录端点是否场内、Z 是否合理、门限是否受插值球点控制。若要增加联合端点或连续性约束，单独报告它对像素误差和物理指标的影响，不以单项指标最低为目标。
4. **针对缺失球观测和标注做审计。** 尤其复核 322→373 的视频、原检测和插值区间；不为让优化结果好看而移动真实 hit/foot 标签。若未来取得多机位、深度标定或可靠人工 3D 控制点，才可能验证“真实 3D 误差”。

### 证据索引与可复现命令

* [正式 baseline CSV](../../data/TrackNetV2/real_rally_work/real_rally_001/reconstructed_3d_baseline_aligned.csv) 和 [已有时间变体 CSV](../../data/TrackNetV2/real_rally_work/real_rally_001/reconstructed_3d_time_aligned.csv)：这些数据位于仓库兄弟目录 `data/`，本 Markdown 的相对链接仅按此目录布局表达。与输入视频一起看时，以实际绝对路径为准。
* [七处跳变详细报告](real_rally_001_baseline_jumps/REPORT.md)、[原始重放与 SHA256 记录](real_rally_001_baseline_jumps/provenance_replay.json)、[最小测试](real_rally_001_baseline_jumps/minimal_probe.json)。
* [标定和时间完整报告](real_rally_001_calibration_time_validation/REPORT.md)、[全指标表](real_rally_001_calibration_time_validation/summary_all_metrics.csv)、[逐段表](real_rally_001_calibration_time_validation/per_shot_all_metrics.csv)、[全部接缝表](real_rally_001_calibration_time_validation/boundary_all_metrics.csv)、[源码差异 patch](real_rally_001_calibration_time_validation/B_time_only_source_diff.patch)。
* [原论文](https://arxiv.org/html/2204.01899) 供区分“论文提出的目标”和“公开 Python 文件实际执行的目标”；本项目 `README.md` 链接同一研究。

本次没有重新进行耗时实验。已有独立验证脚本的 `--cached` 参数可以只读取 45 次优化的缓存、复核并重新出图；本文未执行这一步。若研究要引用数值，请以对应 CSV 的观测筛选规则、版本与报告中的 SHA256 记录一起说明。
