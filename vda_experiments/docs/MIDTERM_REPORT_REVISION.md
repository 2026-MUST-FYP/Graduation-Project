# 期中报告 VDA 段落修订

“28.4 million parameters”与官方 Metric Small 型号表一致。但参数量不能证明模型足以区分羽毛球与背景。原句“is sufficient”与目前实验结论不符；即使原意是“insufficient”，也不能由本实验断言模型能力完全不足。

原视频是 1280×720，700×392 是预处理后的网络输入。图中 392/518/714 是 input_size，对应实际输入 700×392、924×518、1274×714。图上的残差是预测的局部对比度，没有真实深度参照。低帧率、运动模糊、小目标可能相关，但没有单独控制这些变量；30 FPS 本身不能证明曝光时间或具体模糊原因。

## 可直接替换的英文正文

We applied the pretrained Metric Video Depth Anything Small model (28.4 million parameters) to the full 517-frame rally video. The original frames were 1280 × 720 pixels at 30 fps; with input_size = 392, the actual network input was 700 × 392 pixels. The shuttlecock was difficult to distinguish from its surroundings in the depth visualization. To examine the numerical predictions, we analysed a 32-frame segment (zero-based frames 187–218) using local predicted-depth residual maps. Each residual was defined as the predicted depth at the annotated shuttlecock location minus the background depth estimated by fitting a quadratic surface to an annulus with radii of 5–9 pixels in the original image coordinates. This quantity measures local predicted-depth contrast rather than error relative to ground-truth depth.

We compared the same clip at input_size values of 392, 518, and 714, corresponding to actual network inputs of 700 × 392, 924 × 518, and 1274 × 714 pixels, respectively. All three clip runs used FP32 precision, the same pretrained weights, and the same 2D shuttlecock coordinates. A separate 392 clip run controlled for the change in video context relative to full-video inference. Higher input resolution produced stronger local responses in some frames, but the responses varied in magnitude and sign. Paired background controls also exhibited nonzero residuals. The experiments therefore did not establish a reliable, independent shuttlecock-depth estimate under the tested conditions. The shuttlecock's small image footprint, motion blur, and limited temporal sampling may contribute to this difficulty, but their individual effects were not isolated. No independent ground-truth shuttlecock depth was available to assess metric accuracy.

## Figure 7 建议图注

**Figure 7. Local predicted-depth residual maps for matched 392, 518, and 714 clip inputs.** Rows show original video frames 200, 204, 208, 212, and 216. The first column shows the RGB crop centred on the existing 2D shuttlecock annotation; the remaining columns show predicted depth minus a locally fitted quadratic background. Crosses mark the sampled locations. Blue and red indicate negative and positive residuals, respectively, in metres. The depth maps share a colour scale within each row, while the scale varies between rows. The residuals indicate local prediction contrast, not ground-truth depth error.

如果使用包内五列完整版，图注最后补充：**The rightmost column shows the paired background-control residual at input_size = 714.** 用户期中报告所示四列图省略了无球对照，因此不能单独支撑目标特异性结论。

## 可支持的定量补充

For the 18 visually clear frames (200–217), the median absolute shuttlecock residuals were 0.0659, 0.0762, and 0.2316 m at input sizes 392, 518, and 714, respectively. The corresponding background-control medians were 0.0717, 0.0564, and 0.0381 m. Shuttlecock residual magnitudes exceeded those of the paired controls in 8/18, 9/18, and 12/18 frames, respectively. These descriptive statistics do not establish depth accuracy or semantic recognition.

