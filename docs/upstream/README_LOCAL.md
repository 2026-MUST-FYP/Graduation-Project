# 本机部署说明

本目录已经在 Apple Silicon Mac 上部署并用仓库自带的 `short.mp4` 跑通。Python 虚拟环境位于 `.venv/`，样例输出位于 `yumaoqiu_repro/`。

## 重跑样例

在本目录执行：

```bash
TRACKNET_VIS_THRESH=0.15 ./run_all_mac.sh \
  --input-video short.mp4 \
  --work-root ./yumaoqiu_repro \
  --court-points '352,342,628,343,944,527,52,532' \
  --python .venv/bin/python \
  --yolo-device mps \
  --eval-mode nonoverlap \
  --court-mode singles
```

`nonoverlap` 比默认的 `weight` 模式快，但没有重叠窗口集成。当前 TrackNet 在 Mac 上仍使用 CPU；球员分析用 MPS。

## 处理自己的视频

先运行 `.venv/bin/python scripts/tools/select_court.py /绝对路径/视频.mp4`，按左上、右上、右下、左下顺序选择球场四角。然后把输出的坐标填入上面命令的 `--court-points`，并替换 `--input-video`。双打视频还需把 `--court-mode` 改成 `doubles`。建议为不同视频设置独立的 `--work-root`，避免覆盖样例结果。

## 自动落点与判线

`run_all_mac.sh` 完成视频分析后，会调用 `scripts/line_judge/auto_judge.py`：

1. 从 TrackNet 坐标寻找持续下降、随后消失、停住或反向运动的**触地候选帧**。再把候选位置与同场景相邻帧比较；若只是静止的场地字样或背景，结果转为 `REVIEW`。
2. 在候选帧的原视频画面上，只沿候选附近的最近边线寻找白色条带和 Canny 边缘，记录白线**外沿**。不再用整段视频的混合背景图给候选判线；该图仍仅用于整体预览。
3. 默认把球点误差 6 px 与白线外沿误差 2 px 相加，得到 8 px 的保守范围。球头触及白线属于 `IN`；落点离白线外沿太近、白线未检出或画面证据不足时输出 `REVIEW`。可用 `--ball-uncertainty-px`、`--line-uncertainty-px` 调整假设值，或用 `--uncertainty-px` 覆盖合计值。

所有自动结果仍是候选裁决：转播视频中的二维 TrackNet 坐标不能独立证明球头首次触地。

已有球坐标 CSV 时，可只重跑这一阶段，无需再次运行 TrackNet：

```bash
.venv/bin/python scripts/line_judge/auto_judge.py \
  --video short.mp4 \
  --ball-csv yumaoqiu_repro/tracknet_v3_result_regen/short_ball.csv \
  --court-points '352,342,628,343,944,527,52,532' \
  --court-mode singles \
  --output-dir yumaoqiu_repro/line_judge
```

输出为 `line_judge_report.json`、`court_line_preview.png`，以及每个候选的 `candidate_frame_帧号.jpg`。候选图中黄色四边形是投影边界，红线是最近白线的外沿，红十字是 TrackNet 点，黄色圆圈是合计误差范围；JSON 同时给出 `review_reasons`、画面变化证据与白线外沿距离。整体预览图中的红点和青点是背景图上的白线采样，仅供观察。样例报告仍是 **0 个可信候选落点**：这不等于视频中没有球落地。若研究压线球，建议用高帧率、固定机位、边线清晰且带人工落点标注的视频评估。

## 已验证的样例输出

- `yumaoqiu_repro/tracknet_v3_result_regen/short_ball.csv`：630 帧坐标记录；其中 598 帧标为可见。这是检出帧数，不代表检测准确率。
- `yumaoqiu_repro/tracknet_v3_result_regen/short_tracknetv3.mp4`：球轨迹视频，630 帧。
- `yumaoqiu_repro/end1_fix_swap2_precision_full_regen.mp4`：球员和小球场分析视频，630 帧。
- `yumaoqiu_repro/end1_fix_swap2_precision_full_fx_regen.mp4`：附带慢动作特效的视频，1696 帧。
- `yumaoqiu_repro/line_judge/line_judge_report.json`：候选落点及 IN/OUT/REVIEW 结果。
- `yumaoqiu_repro/line_judge/court_line_preview.png`：有效边界叠加预览。

局限：单机位的二维球轨迹不能直接证明球头触地；自动候选需要人工或额外传感器/机位核验。球员遮挡、相机移动、模糊白线和场地角点标注误差会影响结果。当前只判普通回合的单打/双打外边界，不处理发球区规则。
