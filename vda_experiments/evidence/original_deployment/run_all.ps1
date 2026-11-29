$ErrorActionPreference = 'Stop'
$TaskRoot = Split-Path $PSScriptRoot -Parent
$CondaEnv = 'C:\Users\hongji\anaconda3\envs\video-depth-anything'
$Python = Join-Path $CondaEnv 'python.exe'
$env:PATH = "$CondaEnv;$CondaEnv\Library\bin;$CondaEnv\Scripts;" + $env:PATH
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot 'mpl-cache'
$env:PYTHONUTF8 = '1'
$Runner = Join-Path $PSScriptRoot 'infer_metric.py'
$Demo = Join-Path $TaskRoot 'Video-Depth-Anything\assets\example_videos\davis_rollercoaster.mp4'
$Rally = Join-Path (Split-Path $TaskRoot -Parent) 'test_MonoTrack\data\TrackNetV2\real_rally_work\real_rally_001\video.mp4'
& $Python $Runner --input $Demo --output (Join-Path $TaskRoot 'outputs\official_example') --input-size 392 --fp32
if ($LASTEXITCODE -ne 0) { throw 'Official example failed' }
& $Python $Runner --input $Rally --input-size 392 --fp32 --output (Join-Path $TaskRoot 'outputs\real_rally_001')
if ($LASTEXITCODE -ne 0) { throw 'Rally inference failed' }
