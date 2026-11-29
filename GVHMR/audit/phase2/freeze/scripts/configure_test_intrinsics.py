from pathlib import Path
import json,math
r=Path(r'D:\毕设\调研阶段\splm\GVHMR');p=r/'GVHMR/hmr4d/utils/geo/intrinsics_io.py';s=p.read_text(encoding='utf-8-sig')
s=s.replace('    if not info.get("image_is_undistorted", False):','    software_assumption = info["calibration_status"] == "estimated" and info.get("distortion_assumption") == "zero_for_software_test"\n    if not info.get("image_is_undistorted", False) and not software_assumption:')
p.write_text(s,encoding='utf-8')
f=math.hypot(1280,720)
info={'K':[[f,0,640],[0,f,360],[0,0,1]],'image_size':[1280,720],'calibration_status':'estimated','source':'Official estimate_K: sqrt(width^2+height^2), centered principal point. NOT camera calibration.','image_is_undistorted':False,'distortion_assumption':'zero_for_software_test','distortion':[0,0,0,0,0],'allow_resize':False}
(r/'inputs/intrinsics_ESTIMATED_1280x720.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
p=r/'scripts/run_stages.py';s=p.read_text(encoding='utf-8-sig');s=s.replace("'--prior',linuxroot+'/inputs/prior_bbox_and_blur.csv']","'--prior',linuxroot+'/inputs/prior_bbox_and_blur.csv','--intrinsics',linuxroot+'/inputs/intrinsics_ESTIMATED_1280x720.json']");p.write_text(s,encoding='utf-8')
print('Explicitly estimated K fixture; actual undistortion unverified, zero distortion only assumed for software test.')
