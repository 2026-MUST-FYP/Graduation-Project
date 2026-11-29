# YO-CSA-T research code

Install with `python -m pip install -e .`. Run `python -m unittest discover -s tests`. The repository includes source, evaluation scripts and small result summaries. Obtain the public data with the scripts in examples/ and train weights locally to run inference. The following are the original experiment notes; paths to trained weights, data and full logs refer to the local experiment archive.

> 2026-11-06：已完成四项真实比赛先导验证，详见 [结果报告](docs/真实比赛四项验证结果.md)。已能输入单目视频输出预测标记，但准确性不足；下文较早的合成验证记录不代表本轮最终结果。

# YO-CSA-T 论文反推实现

这是研究用途的非官方重建。目标是让论文明确的结构可运行，让缺失细节和实现假设可以逐项审查；不冒充作者源码或已复现的论文成绩。

交付范围、逐项验证和未达成的实验结果见 [交付审核](docs/delivery_audit.md)。

当前已实现 CoT、SGE、两种明确标记的 YO-CSA 检测器结构解释，以及双目三角化、历史预测、ROI反馈和离线缺失轨迹补偿。训练、独立验证、权重保存加载、图像到在线轨迹和离线补偿命令已运行验证；尚未完成真实数据训练及精度验证。

项目使用独立 `.venv`：Python 3.12.14、PyTorch 2.5.1+cpu、torchvision 0.20.1+cpu。CPU环境用于功能验证，不代表实时部署配置。

图像对/检测坐标CSV的运行方法、标定格式和输出字段见 [数据接口说明](docs/input_formats.md)。图像模式需要已有本项目格式权重，不会自动使用随机模型。

真实数据所需标注、训练与验证命令、权重格式及已执行结果见 [训练说明](docs/training.md)。合成圆点数据仅做过1轮训练，验证mAP为0，不是可部署检测器。

离线命令与结果来源标识见 [离线补偿说明](docs/offline_completion.md)。当前合成补偿权重未能补出通过双目门控的缺失帧，结果仍保留缺失，不是可部署的补偿模型。

公开数据的标注范围、点定位评估和本机AMD运行条件见 [数据与硬件可行性](docs/data_hardware_feasibility.md)。已核查的TrackNet点标签不能直接用于检测框mAP。

在项目目录的 PowerShell 运行测试：

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:YOLO_CONFIG_DIR = Join-Path $PWD '.ultralytics'
$env:MPLCONFIGDIR = Join-Path $PWD '.matplotlib'
& '.venv/Scripts/python.exe' -m unittest discover -s tests -v
& '.venv/Scripts/python.exe' examples/check_detector.py
& '.venv/Scripts/python.exe' examples/train_compensation_synthetic.py
```

重新安装基础环境：

```powershell
python -m venv .venv
& '.venv/Scripts/python.exe' -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
& '.venv/Scripts/python.exe' -m pip install -e .
```

若受限环境的系统临时目录不可写，先创建项目内`.tmp`，把当前PowerShell的`TMP`和`TEMP`设为该目录再安装。已安装依赖时可用`pip install -e . --no-deps --no-build-isolation`验证本地包安装。本次已验证此路径。

阅读 `docs/evidence.md` 了解每项结构的来源和不确定性；`PROGRESS.md` 保存持续工作进展。CoT 参考代码的版权和许可证保存在 `references/cot_LICENSE`，注意力模块标注了改动。检测器集成 Ultralytics 8.3.0（AGPL-3.0）；本项目不将包含该依赖的完整系统宣称为宽松许可。来源：https://github.com/ultralytics/ultralytics/tree/v8.3.0 。

`examples/check_detector.py` 会保存 `validation/detector_640.json`。其中时间仅是未预热CPU单次前向运行记录，不是论文FPS的复现。当前模型随机初始化，输出框不能用于真实判球。

`examples/train_compensation_synthetic.py` 仅检查补偿网络能否在合成二维平滑曲线上优化；会保存明确标记为synthetic_only的权重和结果。它不包含真实羽毛球训练数据，不应直接用于判球。

补偿入口在 `src/yocsat/compensation.py`：`complete_view` 接受原图像素坐标，按图像宽高归一化，保留已测量点，只填内部缺失；`triangulate_completed` 转成3D候选；`spline_complete` 从已接受的3D测量插值；`fuse_completed` 要求显式选择 `paper_literal` 或 `convex_hypothesis`。后者是修正式假设，前者严格保留论文可疑减法。无有效先验或不满足门限的帧仍保持缺失。网络和样条使用未来帧，属于离线补偿，不应接入在线测量历史冒充真实观测。
