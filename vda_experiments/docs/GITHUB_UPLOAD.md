# 上传完整复现包

本文件给出实际提交指令；整理时没有连接或推送小组仓库。

## 上传者

1. 安装 Git 和 Git LFS。在已经克隆的小组仓库中创建分支。
2. 将当前 `vda_experiments` 目录整体复制到小组仓库中，包含隐藏的 `.gitattributes` 和 `.gitignore`。不要复制本机虚拟环境。
3. 在小组仓库根目录运行以下命令（分支名如已存在请换一个）：

```sh
git switch -c add-vda-experiments
git lfs install --local
git add vda_experiments
git lfs ls-files
git check-attr filter -- vda_experiments/Video-Depth-Anything/checkpoints/metric_video_depth_anything_vits.pth
git diff --cached --stat
git status --short
```

`git check-attr` 应输出 `filter: lfs`，`git lfs ls-files` 应列出 checkpoint、NPZ 和视频。若没有显示，请先排查，不要提交大文件到普通 Git 历史。上游原 `.gitignore` 忽略 checkpoints；本包已追加此唯一 checkpoint 的例外规则。

确认暂存文件符合预期后：

```sh
git commit -m "Add reproducible VDA shuttlecock depth diagnostics"
git push -u origin add-vda-experiments
```

随后在 GitHub 创建 Pull Request。实际仓库权限、组织 LFS 存储/下载额度由小组账号决定；本包整理未验证远程配额。若组织不提供足够 LFS，需改为 Release/组内存储提供相同文件及校验，不能只上传指针而缺少对象。

## 组员

```sh
git lfs install
git clone <小组仓库地址>
cd <仓库目录>
git lfs pull
cd vda_experiments
python tools/verify_package.py
```

最后一步只依赖 Python 标准库，检查文件数量、大小和 SHA-256；缺少 LFS 实体文件时会明确报错。数值验证与安装依赖见主 README。

GitHub 网页拖拽单文件限制为 25 MiB，普通 Git 禁止超过 100 MiB 的文件。权重约 111 MiB、缓存约 122 MiB，应使用上述 Git LFS 路径。不要把交付目录压成一个大 ZIP 再拖到普通源码区。

官方说明（2026-11-29 核查）：

- https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
- https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage

