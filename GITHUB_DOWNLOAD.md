# 从 GitHub 下载并运行

三个模型权重保存在 Git LFS 中。安装 Git LFS 后克隆仓库，可下载完整模型文件：

```bash
git lfs install
git clone https://github.com/2026-MUST-FYP/Graduation-Project.git
cd Graduation-Project
git lfs pull
```

如果已经克隆仓库，在仓库目录运行 `git lfs pull` 即可。GitHub 的 Download ZIP 可能只包含权重指针；运行前请确认权重已下载。

环境安装、视频分析、判线演示和数据整理命令见 [README.md](README.md)。
