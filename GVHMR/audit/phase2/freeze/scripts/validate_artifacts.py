"""Read-only verification of numerical artifacts; write review evidence under run dir."""
from pathlib import Path
import argparse,json
import numpy as np
import cv2
p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--video',required=True);a=p.parse_args()
def meta(path):
 c=cv2.VideoCapture(str(path)); result={'frames':int(c.get(cv2.CAP_PROP_FRAME_COUNT)),'width':int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),'height':int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),'fps':c.get(cv2.CAP_PROP_FPS)};c.release();return result
source=meta(a.video);n=source['frames']; report={'source':source,'players':{}}
for player in ['near','far']:
 d=a.run_dir/player;m=np.load(d/'meshes_smplx.npz');params=np.load(d/'smplx_params_incam.npz');repro=np.load(d/'reprojection.npz')
 assert m['vertices_incam'].shape==(n,10475,3);assert m['faces'].shape==(20908,3)
 assert all(np.isfinite(m[k]).all() for k in m.files)
 assert all(np.isfinite(params[k]).all() for k in params.files)
 assert np.array_equal(params['original_frame_ids'],np.arange(n)+368)
 assert m['faces'].min()==0 and m['faces'].max()<10475
 counts={space:len(list((d/f'obj_{space}').glob('frame_*.obj'))) for space in ['incam','global']};assert all(v==n for v in counts.values())
 for space in counts:
  for i in range(n):
   f=d/f'obj_{space}'/f'frame_{368+i:04d}.obj'
   vertices=faces=0
   with f.open() as handle:
    for line in handle:
     if line.startswith('v '): vertices+=1
     elif line.startswith('f '): faces+=1
   assert (vertices,faces)==(10475,20908),(str(f),vertices,faces)
 video=meta(d/'mesh_overlay.mp4');assert video==source
 mask=repro['vitpose'][:,:,2]>.5;res=repro['residuals_px'];means=np.sum(res*mask,axis=1)/np.maximum(mask.sum(1),1)
 worst=np.argsort(means)[-5:][::-1]
 report['players'][player]={'finite':True,'mesh_shape':list(m['vertices_incam'].shape),'faces':20908,'obj_counts':counts,'video':video,'worst_frames_by_reprojection':[{'clip_frame':int(i),'original_frame':int(i+368),'mean_px':float(means[i])} for i in worst],'camera_depth_min_median_max_m':np.percentile(params['transl'][:,2],[0,50,100]).tolist(),'root_step_max_frame':int(np.linalg.norm(np.diff(params['transl'],axis=0),axis=1).argmax()+369),'betas_range_max':float(np.ptp(params['betas'],axis=0).max())}
 # Review crops are visualization only, derived after full-resolution inference.
 import csv
 with (d/'preprocess/bboxes.csv').open() as f: boxes=list(csv.DictReader(f))
 selected=sorted(set([0,2,8,16,24,32,40,48,56,n-1,int(worst[0])]).intersection(range(n)))
 cap=cv2.VideoCapture(str(d/'mesh_overlay.mp4')); original=cv2.VideoCapture(a.video);tiles=[]
 for i in selected:
  cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=cap.read();original.set(cv2.CAP_PROP_POS_FRAMES,i);ok2,orig=original.read();assert ok and ok2
  b=boxes[i];x1,y1,x2,y2=[float(b[k]) for k in ['x1','y1','x2','y2']];cx=(x1+x2)/2;cy=(y1+y2)/2;side=max(x2-x1,y2-y1)*1.5
  xa=max(0,int(cx-side/2));xb=min(source['width'],int(cx+side/2));ya=max(0,int(cy-side/2));yb=min(source['height'],int(cy+side/2))
  tile=np.concatenate([cv2.resize(orig[ya:yb,xa:xb],(240,240)),cv2.resize(im[ya:yb,xa:xb],(240,240))],axis=1)
  cv2.putText(tile,f'{player} frame {368+i} | {means[i]:.1f}px',(6,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);tiles.append(tile)
  if i==int(worst[0]):cv2.imwrite(str(d/f'worst_reprojection_{i:04d}.jpg'),im)
 cap.release();original.release()
 while len(tiles)%3:tiles.append(np.full_like(tiles[0],245))
 sheet=np.concatenate([np.concatenate(tiles[i:i+3],axis=1) for i in range(0,len(tiles),3)],axis=0)
 cv2.imwrite(str(d/'motion_review_contact_sheet.jpg'),sheet)
report['same_frame_indices']=np.array_equal(np.load(a.run_dir/'near/smplx_params_incam.npz')['original_frame_ids'],np.load(a.run_dir/'far/smplx_params_incam.npz')['original_frame_ids'])
report['same_K']=np.array_equal(np.load(a.run_dir/'near/meshes_smplx.npz')['K_fullimg'],np.load(a.run_dir/'far/meshes_smplx.npz')['K_fullimg'])
combined=np.load(a.run_dir/'two_players_camera_meshes.npz')
assert combined['vertices'].shape==(n,2,10475,3) and np.isfinite(combined['vertices']).all()
assert np.array_equal(combined['original_frame_ids'],np.arange(n)+368)
report['combined_videos']={}
for name,multiple in [('two_players_camera_overlay.mp4',1),('two_players_camera_meshes.mp4',1),('original_vs_two_meshes.mp4',2)]:
 v=meta(a.run_dir/name);expected=dict(source,width=source['width']*multiple);assert v==expected,(name,v,expected);report['combined_videos'][name]=v
report['court_alignment_completed']=False;report['status']='all checks passed'
(a.run_dir/'artifact_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))
