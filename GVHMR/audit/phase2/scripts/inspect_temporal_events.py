from pathlib import Path
import numpy as np,json,csv,cv2
root=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');out=root/'audit/phase2/quality';run=root/'results/clip64'
extra={}
for who in ['near','far']:
 m=np.load(run/who/'meshes_smplx.npz');p=np.load(run/who/'smplx_params_incam.npz');v=m['vertices_incam'].astype(float);faces=m['faces'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
 length=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1);change=length[1:]-length[:-1];ratio=np.abs(change)/np.maximum(length[:-1],1e-12);idx=np.unravel_index(ratio.argmax(),ratio.shape);f,e=map(int,idx)
 t=p['transl'].astype(float);step=np.diff(t,axis=0);maxf=int(np.linalg.norm(step,axis=1).argmax());acc=np.linalg.norm(np.diff(t,n=2,axis=0),axis=1)*900
 extra[who]={'root_max_step_frame_pair':[368+maxf,369+maxf],'root_max_step_xyz_model_m':step[maxf].tolist(),'root_acceleration_max_at_frame':int(acc.argmax()+370),'max_edge_relative_change':{'frame_pair':[368+f,369+f],'vertex_ids':edges[e].tolist(),'before_model_m':float(length[f,e]),'after_model_m':float(length[f+1,e]),'absolute_change_model_m':float(abs(change[f,e])),'nearest_saved_body_joint_id':int(np.linalg.norm(m['joints_incam'][f,:22]-v[f,edges[e]].mean(0),axis=-1).argmin())},'edge_absolute_change_p99_model_m':float(np.percentile(np.abs(change),99)),'edge_absolute_change_max_model_m':float(np.abs(change).max()),'edge_relative_change_p99_when_previous_length_gt_5mm':float(np.percentile(ratio[length[:-1]>.005],99)),'pelvis_rest_offset_variation_model_m':float(np.ptp(m['joints_incam'][:,0]-p['transl'],axis=0).max())}
(out/'additional_diagnostics.json').write_text(json.dumps(extra,indent=2),encoding='utf-8')
sequences={'near_root_step_376':('near',range(374,379)),'far_root_step_408':('far',range(406,411)),'near_knee_change_423':('near',range(421,426)),'far_knee_change_386':('far',range(384,389)),'near_overhead_swing':('near',range(368,375))}
for name,(who,seq) in sequences.items():
 with (run/who/'preprocess/bboxes.csv').open() as f:boxes=list(csv.DictReader(f))
 source=cv2.VideoCapture(str(root/'inputs/clip_64_fullscene_lossless.mp4'));overlay=cv2.VideoCapture(str(run/who/'mesh_overlay.mp4'));tiles=[]
 for orig in seq:
  i=orig-368;source.set(cv2.CAP_PROP_POS_FRAMES,i);a,im=source.read();overlay.set(cv2.CAP_PROP_POS_FRAMES,i);b,ov=overlay.read();assert a and b
  box=boxes[i];x1,y1,x2,y2=[float(box[k]) for k in ['x1','y1','x2','y2']];side=max(x2-x1,y2-y1)*1.7;cx=(x1+x2)/2;cy=(y1+y2)/2;xa=max(0,int(cx-side/2));xb=min(1280,int(cx+side/2));ya=max(0,int(cy-side/2));yb=min(720,int(cy+side/2))
  tile=np.concatenate([cv2.resize(im[ya:yb,xa:xb],(240,240)),cv2.resize(ov[ya:yb,xa:xb],(240,240))],axis=0);tile=cv2.copyMakeBorder(tile,26,0,0,0,cv2.BORDER_CONSTANT,value=(30,30,30));cv2.putText(tile,f'{who} frame {orig}',(8,19),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);tiles.append(tile)
 cv2.imwrite(str(out/f'{name}_sequence.jpg'),np.concatenate(tiles,axis=1));source.release();overlay.release()
print(json.dumps(extra,indent=2))
