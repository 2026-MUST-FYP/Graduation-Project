# 数据接口与运行

当前命令接受带显式时间戳的图像对或检测坐标CSV。没有把“左右视频帧号相同”当作相机已经同步；硬件触发、时钟偏移和视频解码时间戳仍需由采集端验证。图像模式实际调用YO-CSA，再把最高置信度候选交给双目链路，候选关联策略属于实现假设。

## 标定JSON

根字段必须包括 `units: "metres"`、`extrinsics: "world_to_camera"` 以及 `left`、`right`。每台相机必须提供 `K`（3×3内参）、`R`（3×3旋转）、`t`（3元素平移，米）、`distortion`（OpenCV畸变系数）、`image_size`（宽、高）。约定为 `X_camera = R @ X_world + t`。实际图像尺寸必须与标定尺寸一致。

示例由 `examples/make_stereo_fixture.py` 生成，**仅用于合成检查，不能当作真实相机标定**。基线0.8米不能代替完整标定；世界坐标默认也不是球场坐标，判断落地还需地面/场线标定。

## 检测坐标CSV

```csv
left_time_s,right_time_s,left_u,left_v,right_u,right_v
0.0,0.0,1000,540,840,540
0.00625,0.00625,,,,
```

坐标单位为原图像素，不是ROI局部或缩放图坐标。缺失时u和v同时留空。当前接受一侧一个候选；不是通用多目标匹配器。时间为秒、递增且左右共用时基。

## 图像CSV

```csv
left_time_s,right_time_s,left_image,right_image
0.0,0.0,left/0000.png,right/0000.png
```

图片路径相对CSV所在目录。图像模式要求提供本项目格式权重，不自动下载或初始化随机模型。模型权重是否经过充分训练仍需要使用者核对。

## PowerShell命令（位于yo-csa-t目录）

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:YOLO_CONFIG_DIR = Join-Path $PWD '.ultralytics'
$env:MPLCONFIGDIR = Join-Path $PWD '.matplotlib'
& '.venv/Scripts/python.exe' examples/make_stereo_fixture.py
& '.venv/Scripts/python.exe' -m yocsat.cli detections --calibration validation/stereo_fixture/calibration.json --input validation/stereo_fixture/detections.csv --output validation/stereo_fixture/trajectory.jsonl
# 使用自己的标定、图像清单和已训练权重：
& '.venv/Scripts/python.exe' -m yocsat.cli images --calibration calibration.json --input image_pairs.csv --weights detector.pt --output trajectory.jsonl
```

输出为严格JSONL，缺失值为null。`measured_world_m`来自通过门控的双目候选，`predicted_world_m`是历史拟合预测，不能混为真值。图像模式还保存检测框、置信度、本帧使用ROI及更新后的ROI，便于检查反馈是否有效。左右时间戳与原图坐标也保存到每条记录，离线补偿命令见offline_completion.md。
