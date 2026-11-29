# 数据与硬件验证条件

核查日期：2026-10-30。区分已核实的公开说明、本地已运行结果和仍未验证的条件。

## 公开数据

TrackNet的[数据介绍](https://hackmd.io/Nf8Rh1NrSrqNUzmO0sQKZw)说明图像为1280×720、30fps，标注为Frame/Visibility/X/Y。不可见帧坐标置零。它提供的是点与可见性，不是羽毛球真实外接框，也不是已同步标定的双目数据。官方[TrackNetV3数据读取源码](https://raw.githubusercontent.com/qaz812345/TrackNetV3/master/dataset.py)使用这些字段，测试分支读取corrected_csv，训练分支读取csv，导入时需要确认版本目录。

因此适合：检测框中心与点标签的像素距离、可见性检测、人工遮挡有真值点的补偿验证。不适合直接用于：原论文框mAP、厘米级三维误差、160fps同步双目验证。用固定尺寸人为造框只能算伪标注实验，不能当人工框真值。

数据页面的SharePoint链接本次网页工具无法访问，尚未下载真实数据，也未确认数据集独立许可。[TrackNetV3许可证](https://raw.githubusercontent.com/qaz812345/TrackNetV3/master/LICENSE)为MIT，明确包含代码、预训练检查点和文档；这不自动替代外部比赛视频数据的许可。

ETH的[shuttle_detection README](https://raw.githubusercontent.com/leggedrobotics/shuttle_detection/main/README.md)描述了转YOLO框标注的流程，但数据下载位置仍为example.com占位链接。因此该README不能证明数据包已可取得，需继续查原论文/项目页。其第一人称移动相机数据与本项目固定双目场景也不同。

YO-CSA-T作者的32,539图像数据、权重与同步标定文件仍未取得。此时可以交付可运行的推断实现，但不能承诺原论文准确率或完整实验复现。

## 点标签评估入口

新增 `python -m yocsat.evaluate_points --truth labels.csv --prediction predictions.csv --output point_metrics.json --tolerance-px 5`。两个CSV均需Frame/Visibility/X/Y，原图像素坐标、帧ID严格一致。超过容差的错误定位同时计一次FP和FN，另报告误定位帧数；错误和正确定位都纳入“两侧可见时的像素误差”。缺预测不会被剔除，指标分母为零时写null。这是明确自定义协议，不宣称逐项等价于TrackNet官方指标，也不是mAP。比较实验须固定分辨率和容差。

## 本机硬件与AMD路线

本机只读查询已确认AMD Radeon RX 9070及驱动32.0.32015.7029，当前项目为PyTorch2.5.1+cpu。全部已报告运行均使用CPU，未执行GPU测试。

AMD的[Windows兼容矩阵](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/windows/windows_compatibility.html)所列7.2.1组合包含RX9070、Windows11、PyTorch2.9和Python3.12；页面也说明整个ROCm栈并非都支持Windows，且更新文档已迁移。因此不能把这一组合称为所有组件都兼容或当前最新版本。[7.2.1发行说明](https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-7-2-1.html)指向Adrenalin26.2.2驱动安装路径。

这证明有官方候选路线，不证明现有2.5.1环境、torchvision的NMS、自定义unfold注意力前后向或Ultralytics8.3.0已在本机AMD后端通过。若开展GPU验证，应建立单独环境，依次验证张量、torchvision NMS、CoT前后向和整网训练，保留CPU环境作对照。当前驱动内部版本与文档发行名尚未映射，不直接安装/替换系统驱动；GPU加速不是当前功能验证已成立的前提。
