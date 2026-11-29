# 触地候选、白线外沿与误差判定：三步流程复测

## 本次实现

1. **触地候选**：保留 TrackNetV3 连续下降、随后消失/停住/反向的候选帧；再对比候选位置与同场景相邻帧。若位置只是静止背景，结果强制为 `REVIEW`。
2. **最近白线外沿**：在候选帧原画面上，沿最近边线局部采样白色条带与 Canny 边缘。整段视频的混合背景图只用于整体预览，不用于候选判线。
3. **误差与三态裁决**：默认球点 6 px + 白线外沿 2 px，合计 8 px。以白线**外沿**作界，白线本身计入 `IN`；落点贴近界、白线缺失或画面证据不足时输出 `REVIEW`。每个候选另存带标记的原帧图。

这些误差值是当前保守假设，尚未从真实标注统计校准。`visual_change` 只表示候选位置相对局部背景有变化，**不是球头触地的证明**。所有自动裁决均标为 provisional。

## 复测结果

| 输入 | 触地候选 | 自动输出 | 解释 |
| --- | ---: | --- | --- |
| 已知轨迹的可控样本 | 3 | 第 25 帧 IN、第 73 帧 OUT、第 121 帧 REVIEW | 验证白线外沿和误差规则，不代表真实视频准确率。 |
| 真实 R01，原始 TrackNet 轨迹 | 0 | 无裁决 | 未得到可信触地候选。 |
| 真实 R04，原始 TrackNet 轨迹 | 0 | 无裁决 | 未得到可信触地候选。 |
| 真实 R04，球场邻域约束轨迹 | 1 | 第 199 帧 REVIEW | 几何位置看似 OUT，但候选点与局部背景几乎完全相同，属静止背景误检；局部变化均值 0.086、变化像素比例 0。 |
| 仓库示例 `short.mp4` | 0 | 无裁决 | 原轨迹仍不足以定位触地。 |

真实 R04 使用人工选取的 720p 球场外角 `(411,309),(865,307),(970,669),(310,670)`；转播切镜和单机位透视仍可能影响结果。由于缺少逐帧球头触地真值，**当前不能计算真实 IN/OUT 准确率**。

## 文件与使用

- `synthetic/`、`r01_raw/`、`r04_raw/`、`r04_roi/`、`short/`：各自的 `line_judge_report.json` 与 `court_line_preview.png`；有候选的目录还包含 `candidate_frame_帧号.jpg`。
- 代码：`badminton-pipeline-repro/scripts/line_judge/auto_judge.py`。
- 命令示例（在 `badminton-pipeline-repro` 目录运行）：

```bash
.venv/bin/python scripts/line_judge/auto_judge.py \
  --video /绝对路径/视频.mp4 \
  --ball-csv /绝对路径/轨迹.csv \
  --court-points '左上x,左上y,右上x,右上y,右下x,右下y,左下x,左下y' \
  --court-mode singles \
  --ball-uncertainty-px 6 \
  --line-uncertainty-px 2 \
  --output-dir /绝对路径/结果目录
```

`--court-points` 应填**双打球场外角**，程序会按 `--court-mode` 得到单打或双打有效边界。无真实标注时，请把程序结果用作人工复核队列。
