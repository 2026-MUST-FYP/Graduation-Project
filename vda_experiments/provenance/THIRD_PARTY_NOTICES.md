# 第三方来源与本包改动

## Video Depth Anything

官方仓库为 https://github.com/DepthAnything/Video-Depth-Anything ，固定 commit 见 upstream.json。官方源码 LICENSE 为 Apache-2.0，保留于 ../Video-Depth-Anything/LICENSE。官方 README 标明 Small 模型为 Apache-2.0，参数量为 28.4M；本包只含 Metric Small checkpoint。权重的固定 Hugging Face revision 和 SHA-256 已保留。模型架构、网络源码及权重没有改动。上游 .gitignore 仅追加权重入库例外，补丁见 portability.patch。

## 数据与 MonoTrack 结果

使用已有 TrackNetV2 目录中的 Test/match1/video/1_05_02.mp4 和 Test/match1/csv/1_05_02_ball.csv。原文件在 ../data/source/，转换后的输入在 ../data/real_rally_001/。原始 manifest、准备脚本及其所属 MonoTrack 工程 LICENSE 在包内。准备脚本还依赖 pandas，但仅作为来源证据保留；默认分析入口读取已转换的 CSV，不执行该准备脚本。

原始 manifest 是当时记录，包含历史机器路径和待人工处理项目；实际使用的 court.out、hits.csv 等独立保留，不能根据旧 manifest 的待办推断当前状态。

本机所用数据目录没有提供可确认的独立数据再分发许可证。代码/模型许可证不自动授权比赛录像及标注公开再分发。本包按要求完整整理供组内复现；若小组仓库公开，应核对数据来源的再分发条款。本包不作额外授权，也不将视频或标注声称为本人原创。

## 实验脚本适配

原始脚本在 ../evidence/original_deployment/。可运行副本将三个脚本的外部 MonoTrack 路径改为包内 data 路径；infer_metric 的 commit 元数据从固定 provenance 读取，避免把小组仓库的 commit 误写为上游模型 commit。残差、背景选择、相机对照及模型推理算法没有改动。

新增 tools 负责校验、复制到隔离目录及调用已有分析。旧机器专用 run_all.ps1/write_report.py 仅作为历史证据保留，不是复现入口。整个实验目录未另外声明覆盖所有第三方数据和软件的新许可证。
