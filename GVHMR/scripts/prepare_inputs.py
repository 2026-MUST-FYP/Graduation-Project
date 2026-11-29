from pathlib import Path
import subprocess,shutil,json,hashlib
root=Path(r'D:\毕设\调研阶段\splm\GVHMR'); inputs=root/'inputs'
source=Path(r'D:\毕设\调研阶段\splm\OnlineHMR\inputs\clip_f0368_0431\clip_64_fullscene_lossless.mp4')
full=inputs/source.name;shutil.copy2(source,full)
ffmpeg=r'C:\Users\hongji\anaconda3\envs\umsrp-vision\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe'
small=inputs/'clip_16_f0368_0383_fullscene_lossless.mp4'
with (root/'logs'/'clip16_prepare.log').open('w') as log:
 subprocess.run([ffmpeg,'-y','-i',str(source),'-frames:v','16','-an','-c:v','libx264rgb','-crf','0','-preset','fast',str(small)],stdout=log,stderr=subprocess.STDOUT,check=True)
prior=Path(r'D:\毕设\调研阶段\splm\OnlineHMR\audit\video\bbox_and_blur.csv')
shutil.copy2(prior,inputs/'prior_bbox_and_blur.csv')
records={'calibration_status':'NON_CALIBRATED','original_start_frame_zero_based':368,'width':1280,'height':720,'fps':30,'original_frames':517,'source':str(source),'clips':[]}
for p,frames in [(full,64),(small,16)]: records['clips'].append({'path':str(p),'frames':frames,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()})
(inputs/'provenance.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
print(records)
