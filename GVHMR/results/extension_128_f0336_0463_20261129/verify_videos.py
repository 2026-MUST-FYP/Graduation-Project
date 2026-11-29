from pathlib import Path
import cv2,json
p=Path('/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129');out={}
for name in ['clip_128_fullscene_lossless.mp4','two_players_camera_overlay.mp4','two_players_camera_meshes.mp4','original_vs_two_meshes.mp4','near/mesh_overlay.mp4','far/mesh_overlay.mp4']:
 cap=cv2.VideoCapture(str(p/name));metadata={'width':int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),'height':int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),'fps':float(cap.get(cv2.CAP_PROP_FPS))};n=0
 while True:
  ok,frame=cap.read()
  if not ok:break
  n+=1
 cap.release();metadata['decoded_frames']=n;metadata['pass']=n==128 and abs(metadata['fps']-30)<.01;out[name]=metadata
(p/'analysis/video_verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))