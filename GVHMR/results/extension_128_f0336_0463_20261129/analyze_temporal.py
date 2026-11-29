import os,json,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
O=Path(os.environ['GVHMR_EXT_OUT']);BASE=O.parent/'clip64';P=O/'analysis';P.mkdir(exist_ok=True)
names=['pelvis','left_hip','right_hip','spine1','left_knee','right_knee','spine2','left_ankle','right_ankle','spine3','left_foot','right_foot','neck','left_collar','right_collar','head','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
def stat(x):
 x=np.asarray(x,dtype=float);x=x[np.isfinite(x)];return {k:float(v) for k,v in [('mean',np.mean(x)),('median',np.median(x)),('p95',np.percentile(x,95)),('max',np.max(x))]}
def event(x,start,offset=1):
 i=int(np.argmax(x));return {'frame_from':start+i,'frame_to':start+i+offset,'value':float(x[i])}
def flags(x,start):
 med=float(np.median(x));mad=float(np.median(np.abs(x-med)));threshold=med+6*1.4826*mad
 return {'method':'median + 6*1.4826*MAD, screening only', 'threshold':threshold, 'pairs':[[int(start+i),int(start+i+1)] for i in np.flatnonzero(x>threshold)], 'top5_pairs':[[int(start+i),int(start+i+1),float(x[i])] for i in np.argsort(x)[-5:][::-1]]}
def rr(x):return Rotation.from_rotvec(np.asarray(x).reshape(-1,3)).as_matrix().reshape(*x.shape[:-1],3,3)
def get(run,start,player):
 with np.load(run/player/'smplx_params_incam.npz') as f:p={k:f[k] for k in f.files}
 with np.load(run/player/'meshes_smplx.npz') as f:m={k:f[k] for k in f.files}
 t=p['transl'].astype(float);v=m['vertices_incam'].astype(float);j=m['joints_incam'][:,:22].astype(float);n=len(t);R=rr(p['global_orient']);br=rr(p['body_pose'].reshape(n,21,3));jlocal=np.einsum('fvi,fij->fvj',j-j[:,:1],R);vlocal=np.einsum('fvi,fij->fvj',v-j[:,:1],R)
 root=np.linalg.norm(np.diff(t,axis=0),axis=1);acc=np.linalg.norm(np.diff(t,n=2,axis=0),axis=1)*900
 jp=np.linalg.norm(np.diff(jlocal[:,1:],axis=0),axis=2);ja=np.linalg.norm(np.diff(jlocal[:,1:],n=2,axis=0),axis=2)*900
 mv=np.linalg.norm(np.diff(v,axis=0),axis=2);local=np.linalg.norm(np.diff(vlocal,axis=0),axis=2)
 delta=np.matmul(np.swapaxes(br[:-1],-1,-2),br[1:]);angles=np.rad2deg(np.arccos(np.clip((np.trace(delta,axis1=-2,axis2=-1)-1)/2,-1,1)))
 faces=m['faces'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0);ed=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=2);ediff=np.abs(np.diff(ed,axis=0))
 i,jj=np.unravel_index(np.argmax(ja),ja.shape);ai,aj=np.unravel_index(np.argmax(angles),angles.shape);mi,mj=np.unravel_index(np.argmax(local),local.shape)
 result={'frames':n,'fps':30,'first':start,'last':start+n-1,'topology':{'vertices':v.shape[1],'faces':len(faces)},'root_step_model_units_per_frame':stat(root),'root_speed_model_units_per_s':stat(root*30),'root_acceleration_model_units_per_s2':stat(acc),'root_step_screening':flags(root,start),'root_step_max_event':event(root,start),'root_acceleration_max_center_frame':int(start+1+np.argmax(acc)), 'local_joint_step_model_units_per_frame':stat(jp),'local_joint_accel_model_units_per_s2':stat(ja),'local_joint_accel_max_event':{'joint':names[jj+1],'center_frame':int(start+i+1),'value':float(ja[i,jj])},'body_rotation_step_deg':stat(angles),'body_rotation_max_event':{'joint':names[aj+1],'frame_from':int(start+ai),'frame_to':int(start+ai+1),'degrees':float(angles[ai,aj])},'mesh_camera_mean_vertex_step_model_units':stat(mv.mean(1)),'mesh_root_removed_mean_vertex_step_model_units':stat(local.mean(1)),'mesh_root_removed_individual_vertex_step_model_units':stat(local),'mesh_root_removed_max_vertex_event':{'vertex':int(mj),'frame_from':int(start+mi),'frame_to':int(start+mi+1),'value':float(local[mi,mj])},'edge_absolute_change_model_units':stat(ediff),'shape_beta_max_range':float(np.ptp(p['betas'].astype(float),axis=0).max()),'all_finite':bool(all(np.isfinite(x).all() for x in [t,v,j,p['betas'],p['body_pose']]))}
 rows=[]
 for k in range(n):
  z={'frame':start+k,'root_x':t[k,0],'root_y':t[k,1],'root_z':t[k,2]}
  if k>0:z.update(root_step=root[k-1],root_speed=root[k-1]*30,mean_local_joint_step=jp[k-1].mean(),max_local_joint_step=jp[k-1].max(),max_body_rotation_deg=angles[k-1].max(),mesh_mean_step=mv[k-1].mean(),mesh_local_mean_step=local[k-1].mean())
  if 0<k<n-1:z.update(root_acceleration=acc[k-1],mean_local_joint_acceleration=ja[k-1].mean(),max_local_joint_acceleration=ja[k-1].max(),max_acceleration_joint=names[1+int(np.argmax(ja[k-1]))])
  rows.append(z)
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with (P/f'{run.name}_{player}_per_frame.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 return result,{'p':p,'t':t,'v':v,'j':j,'vlocal':vlocal,'jlocal':jlocal,'R':R}
report={'interpretation':'estimated K; model units not calibrated physical units; per-joint statistics pooled over 21 non-root joints and time, local coordinates remove pelvis translation and root orientation; acceleration central difference at 30 fps; no ground truth.','runs':{},'overlap':{}}
objects={}
for label,run,start in [('baseline64',BASE,368),('extension128',O,336)]:
 report['runs'][label]={}
 for player in ['near','far']:
  result,obj=get(run,start,player);report['runs'][label][player]=result;objects[label,player]=obj
for player in ['near','far']:
 a=objects['baseline64',player];b=objects['extension128',player]; sl=slice(32,96)
 dv=np.linalg.norm(a['v']-b['v'][sl],axis=2);dl=np.linalg.norm(a['vlocal']-b['vlocal'][sl],axis=2);dt=np.linalg.norm(a['t']-b['t'][sl],axis=1);dj=np.linalg.norm(a['jlocal']-b['jlocal'][sl],axis=2)
 report['overlap'][player]={'same_frame_camera_translation_difference':stat(dt),'per_frame_mean_vertex_difference_camera':stat(dv.mean(1)),'per_frame_mean_vertex_difference_root_removed':stat(dl.mean(1)),'local_joint_difference':stat(dj),'same_frame_beta_difference_max':float(np.max(np.abs(a['p']['betas']-b['p']['betas'][sl]))),'limitations':'both sequence length and preprocessing/tracker context differ; cannot attribute difference solely to sequence length'}
for label,run in [('baseline64',BASE),('extension128',O)]:
 a=objects[label,'near']['v'];b=objects[label,'far']['v']; gap=np.linalg.norm(np.maximum(np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)),0),axis=1);report['runs'][label]['two_person']={'aabb_gap_min':float(gap.min()),'aabb_disjoint_all':bool((gap>0).all())}
(P/'temporal_statistics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(report,indent=2,ensure_ascii=False))