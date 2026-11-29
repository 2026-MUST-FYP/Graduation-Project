# 交付验证记录

日期：2026-11-29。使用本机既有独立 Conda 环境的 Python 3.10；未重新推理或训练模型。

## 实际执行

```sh
python tools/verify_package.py --numeric --report validation.local.json
python tools/reproduce_analysis.py --name handoff_validation
```

分析入口创建隔离工作目录，仅依赖包内数据与脚本。四个脚本实际运行并返回 0：shuttle_compare.py、shuttle_background_control.py analyze、analyze_vda_temporal.py、analyze_shuttle_near_native.py，共生成 16 张 PNG。

| 对照历史文件 | 行数 | 最大数值差 |
|---|---:|---:|
| 392/518 配对比较 | 32 | 0 |
| 球位/背景配对残差 | 64 | 0 |
| 时间上下文对应帧差异 | 32 | 0 |
| 392/518/714 配对比较 | 32 | 0 |

机器可读记录见 `analysis_reproduction_validation.json`。检查了重新生成的五列关键帧图，内容包括 RGB、三个尺寸的球位残差和 714 无球对照。

## 数据与包装检查

- 原视频解码的 frames 187–218 与已保存 RGB 缓存逐像素一致；2D 坐标与 trajectory.csv 一致。
- 从各短片 NPZ 重算中心二次拟合残差及主对照，与历史 CSV 一致；清晰 18 帧计数为 8/18、9/18、12/18。
- 三组短片数组均为 float32、32×720×1280、30 FPS，帧号正确且数值有限非负。
- 复制时对原始源文件和未适配副本进行了 SHA-256 对照。最后提供 MANIFEST.json 供组员重新校验。
- 在临时 Git 仓库检查 `.gitattributes`：权重、NPZ 和视频使用 LFS；没有被 `.gitignore` 意外忽略。超过 100 MiB 的三个随包文件均匹配 LFS。
- 新 README/docs 的相对 Markdown 链接通过存在性检查；历史文档保留的外部路径和有意省略的全视频 NPZ 链接另见 OMISSIONS.md。
- 包内无嵌套 .git、虚拟环境或完整 517 帧深度 NPZ。

数值验证记录见 `numeric_validation.json`。依赖版本与 requirements-analysis.txt 一致：numpy 1.24.3、opencv-python 4.8.1.78、matplotlib 3.7.5、Pillow 10.4.0。

## 验收范围

此次实际测试了已有数据的 CPU 分析和包装完整性，没有在全新机器重新安装环境，没有执行新的 GPU 推理，也没有向远程 GitHub 推送。网络安装、远程 LFS 配额和不同 GPU/驱动组合需由使用环境满足。推理依赖、已用权重和官方网络源码均已提供，但不能将本次 CPU 分析通过写成所有硬件均已验证。

本地测试产生的 reproductions/ 和 validation.local.json 已被 Git 忽略；交付压缩包同样排除这些临时产物。复算通过只证明数据及实现可复现，不证明深度具有真实三维精度。
