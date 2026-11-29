from pathlib import Path
import csv,json,cv2,numpy as np
O=Path('/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129'); A=O/'analysis';D=A/'keyframes';D.mkdir(parents=True,exist_ok=True)
frames=[336,350,373,375,376,386,400,407,408,423,453,458]
labels={336:'sequence start',350:'context',365:'pre-swing',373:'overhead action',375:'near anomaly before',376:'near anomaly after',386:'far knee change',400:'racket action',407:'far anomaly before',408:'far anomaly after',423:'near knee change',453:'far root max / inspect',458:'bbox overlap / inspect'}
boxes={}
for who in ['near','far']:
 with (O/who/'preprocess/bboxes.csv').open(newline='') as f:boxes[who]=list(csv.DictReader(f))
cap=[cv2.VideoCapture(str(O/name)) for name in ['clip_128_fullscene_lossless.mp4','two_players_camera_overlay.mp4','two_players_camera_meshes.mp4','near/mesh_overlay.mp4','far/mesh_overlay.mp4']]
def text(im,s):
 im=cv2.copyMakeBorder(im,27,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25));cv2.putText(im,s,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA);return im
def crop(white,b):
 x1,y1,x2,y2=[float(b[k]) for k in ['x1','y1','x2','y2']];cx=(x1+x2)/2;cy=(y1+y2)/2; side=max(x2-x1,y2-y1)*1.5;xa=max(0,int(cx-side/2));xb=min(white.shape[1],int(cx+side/2));ya=max(0,int(cy-side/2));yb=min(white.shape[0],int(cy+side/2));im=white[ya:yb,xa:xb];h,w=im.shape[:2];canvas=np.full((max(h,w),max(h,w),3),255,np.uint8);canvas[(len(canvas)-h)//2:(len(canvas)-h)//2+h,(len(canvas)-w)//2:(len(canvas)-w)//2+w]=im;return canvas
rows=[]
for frame in frames:
 i=frame-336;imgs=[]
 for c in cap:
  c.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=c.read()
  if not ok:raise RuntimeError('video missing frame '+str(frame))
  imgs.append(im)
 raw,overlay,white,near_overlay,far_overlay=imgs
 nw=cv2.imread(str(A/'isolated_white'/f'near_{frame}.png'));fw=cv2.imread(str(A/'isolated_white'/f'far_{frame}.png'));assert nw is not None and fw is not None
 tiles=[text(cv2.resize(raw,(400,225)),f'{frame} SOURCE / {labels[frame]}'),text(cv2.resize(near_overlay,(400,225)),'NEAR OVERLAY + 2D JOINTS'),text(cv2.resize(far_overlay,(400,225)),'FAR OVERLAY + 2D JOINTS'),text(cv2.resize(overlay,(400,225)),'TWO MESHES ON SOURCE'),text(cv2.resize(crop(nw,boxes['near'][i]),(400,225)),'NEAR MESH / CAMERA VIEW'),text(cv2.resize(crop(fw,boxes['far'][i]),(400,225)),'FAR MESH / CAMERA VIEW')]
 row=np.concatenate(tiles,axis=1);rows.append(row);cv2.imwrite(str(D/f'frame_{frame:04d}_six_panel.png'),row)
for c in cap:c.release()
sheet=np.concatenate(rows,axis=0);cv2.imwrite(str(A/'12_frame_comparison.png'),sheet)
(A/'selected_frames.json').write_text(json.dumps({'frames':frames,'labels':labels,'columns':['raw full scene','near overlay with 2D joints','far overlay with 2D joints','both camera mesh overlays','near white-background crop','far white-background crop'],'interpretation':'white views are individually rendered camera projection crops, not independently rotated viewpoints; actions described as candidates for manual review; no assumed mutual occlusion'},indent=2),encoding='utf-8');print('wrote',len(frames),'six-panel frames and contact sheet')