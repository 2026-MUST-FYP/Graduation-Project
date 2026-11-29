# 训练与验证

入口基于固定版本Ultralytics 8.3.0的DetectionTrainer/DetectionValidator，替换模型构建，不修改第三方安装文件。包含数据加载、优化器、检测损失、EMA、每轮验证和保存。默认300轮、640输入来自论文；其余采用该版本默认值，不能声称与作者环境一致。AMP默认关闭，当前在CPU上运行。

## 数据格式

使用YOLO检测数据集：`images/train`、`images/val`中的图像对应`labels/train`、`labels/val`的同名txt。每行 `class x_center y_center width height`，坐标按图像宽高归一化，羽毛球单类别使用class 0。数据YAML至少包含path、train、val和names。不要把相邻帧随机分到训练和验证集造成泄漏；真实评估应按场馆/拍摄序列划分。

论文使用包含球的随机640裁剪；当前加载器使用基础YOLO缩放/增强，不自动重现这一采样策略。需要用户提供相应裁剪数据或后续添加专门的采样器。这个差异会影响小目标像素大小和指标。

## 运行（项目yo-csa-t目录）

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:YOLO_CONFIG_DIR = Join-Path $PWD '.ultralytics'
$env:MPLCONFIGDIR = Join-Path $PWD '.matplotlib'
& '.venv/Scripts/python.exe' -m yocsat.train train --data path/to/data.yaml --epochs 300 --imgsz 640 --batch 8 --project runs --name experiment
& '.venv/Scripts/python.exe' -m yocsat.train val --data path/to/data.yaml --weights runs/experiment/weights/reconstruction_best.pt --imgsz 640 --batch 8 --project runs --name evaluation
```

`--variant residual_c2f` 切换另一种结构假设。训练可用 `--weights reconstruction_last.pt` 作为初始化，但这不是恢复优化器/轮次的断点续训。当前不接收普通YOLO预训练权重，以免产生未审查的部分权重加载。

CoT的全局池化分支带BatchNorm，训练批次不能只有一张；包括最后一个小批次。入口会检查这一情况并报错，请调整batch或数据划分；不会偷偷丢弃数据。

## 文件区别

- `reconstruction_best.pt` / `reconstruction_last.pt`：本项目张量权重和结构配置，供图像CLI或独立验证使用；使用weights_only读取。
- `best.pt` / `last.pt`：Ultralytics原生检查点，内部包含序列化对象，仅对自己可信的文件使用；不是本项目图像CLI的输入格式。
- `args.yaml`、`results.csv`：实际参数及逐轮结果；独立验证额外保存`reconstruction_metrics.json`。

## 已执行的验证

使用 `examples/make_detection_fixture.py` 生成8张训练和4张验证图（圆点，不是羽毛球），实际执行：

```powershell
& '.venv/Scripts/python.exe' examples/make_detection_fixture.py
& '.venv/Scripts/python.exe' -m yocsat.train train --data validation/detection_fixture/data.yaml --epochs 1 --imgsz 64 --batch 2 --project validation/training --name smoke --smoke
& '.venv/Scripts/python.exe' -m yocsat.train val --data validation/detection_fixture/data.yaml --weights validation/training/smoke/weights/reconstruction_best.pt --imgsz 64 --batch 2 --project validation/training --name independent_val
```

训练和独立加载验证均完成，mAP50和mAP50-95均为0。该结果只证明流程可运行，明确不能证明检测有效。`--smoke`关闭增强并缩短优化准备设置，不能用于宣称遵循论文训练方案。

当前THOP自动摘要给出的16.1GFLOPs也不能直接与论文20.9比较：自定义动态卷积可能未被完整统计，必须先补齐算子计数并统一输入、类别数和MAC/FLOP口径。

## 后续新增的原生恢复入口

--resume-local 指向自己可信的本地训练 last.pt，恢复已完成轮数、优化器及EMA，总轮数使用检查点设置。不能用于不可信下载文件。它不同于 --weights 的仅初始化功能；不恢复完整随机状态，不能保证与不中断训练完全一致。本轮full从15轮恢复到总20轮，具体限制见真实比赛四项验证结果.md。
