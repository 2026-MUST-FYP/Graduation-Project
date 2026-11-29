from pathlib import Path
import os,json,csv
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np
from scipy.spatial.transform import Rotation
R=Path('/mnt/d/毕设/调研阶段/splm/GVHMR/results/sequence_length_control_64_128_20261129');D=R/'analysis';D.mkdir(exist_ok=True)
def st(x):
 a=np.asarray(x,dtype=float);a=a[np.isfinite(a)];assert a.size;return {'mean':float(a.mean()),'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'maximum':float(a.max()),'minimum':float(a.min())}
def rot(x):return Rotation.from_rotvec(np.asarray(x,dtype=np.float64).reshape(-1,3)).as_matrix().reshape(*x.shape[:-1],3,3)
def angle(A,B):return np.rad2deg(np.arccos(np.clip((np.trace(np.swapaxes(A,-1,-2)@B,axis1=-2,axis2=-1)-1)/2,-1,1)))
joint_names=['left_hip','right_hip','spine1','left_knee','right_knee','spine2','left_ankle','right_ankle','spine3','left_foot','right_foot','neck','left_collar','right_collar','head','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
res={'first_frame':368,'last_frame':431,'fps':30,'comparison':'A64 vs B128 overlap same upstream inputs','interpretation':'uncalibrated camera convention; units are model units, reprojection reference is predicted ViTPose; frames serially dependent, no ground truth','players':{}}
allmetric=[]
for who in ['near','far']:
 p=R/who;a=torch.load(p/'A64_prediction.pt',map_location='cpu');b=torch.load(p/'B128_prediction.pt',map_location='cpu');A={k:v.numpy().astype(float) for k,v in a['smpl_params_incam'].items()};B={k:v[32:96].numpy().astype(float) for k,v in b['smpl_params_incam'].items()}
 with np.load(p/'overlap_geometry.npz') as z:g={k:z[k].astype(float) for k in z.files if k!='faces'}
 assert np.array_equal(g['original_frame_ids'],np.arange(368,432)); assert np.array_equal(g['A_betas'],A['betas']) and np.array_equal(g['B_betas'],B['betas'])
 delta=A['transl']-B['transl']; rootnorm=np.linalg.norm(delta,axis=1);ar=rot(A['body_pose'].reshape(64,21,3));br=rot(B['body_pose'].reshape(64,21,3));r=angle(ar,br);gr=angle(rot(A['global_orient']),rot(B['global_orient']))
 va=g['A_vertices'];vb=g['B_vertices'];vf=g['A_shape_B_vertices'];ja=g['A_joints'][:,0];jb=g['B_joints'][:,0];jf=g['A_shape_B_joints'][:,0]
 vdist=np.linalg.norm(va-vb,axis=-1).mean(axis=1);pelvis=np.linalg.norm((va-ja[:,None])-(vb-jb[:,None]),axis=-1).mean(axis=1)
 rrA=rot(A['global_orient']);rrB=rot(B['global_orient']);canonA=np.einsum('fvi,fij->fvj',va-ja[:,None],rrA);canonB=np.einsum('fvi,fij->fvj',vb-jb[:,None],rrB);canonF=np.einsum('fvi,fij->fvj',vf-jf[:,None],rrA)
 canon=np.linalg.norm(canonA-canonB,axis=-1).mean(axis=1);fixed=np.linalg.norm(vf-vb,axis=-1).mean(axis=1);fixed_canon=np.linalg.norm(canonF-canonB,axis=-1).mean(axis=1);shapeonly=np.linalg.norm(vf-va,axis=-1).mean(axis=1)
 aroot=np.linalg.norm(np.diff(A['transl'],axis=0),axis=1);broot=np.linalg.norm(np.diff(B['transl'],axis=0),axis=1);amesh=np.linalg.norm(np.diff(va,axis=0),axis=-1).mean(axis=1);bmesh=np.linalg.norm(np.diff(vb,axis=0),axis=-1).mean(axis=1);alocal=np.linalg.norm(np.diff(canonA,axis=0),axis=-1).mean(axis=1);blocal=np.linalg.norm(np.diff(canonB,axis=0),axis=-1).mean(axis=1)
 errA=np.linalg.norm(g['A_coco_uv']-g['kp2d'][:,:,:2],axis=-1);errB=np.linalg.norm(g['B_coco_uv']-g['kp2d'][:,:,:2],axis=-1);vis=g['kp2d'][:,:,2]>.5;count=vis.sum(1);ea=np.divide((errA*vis).sum(1),count,out=np.full(64,np.nan),where=count>0);eb=np.divide((errB*vis).sum(1),count,out=np.full(64,np.nan),where=count>0)
 shape=A['betas']-B['betas']; metrics={'root_signed_difference_xyz':{c:st(delta[:,i]) for i,c in enumerate('xyz')},'root_absolute_difference_xyz':{c:st(np.abs(delta[:,i])) for i,c in enumerate('xyz')},'root_difference_norm':st(rootnorm),'body_rotation_difference_pooled_deg':st(r),'body_rotation_difference_frame_mean_deg':st(r.mean(1)),'body_rotation_difference_frame_max_deg':st(r.max(1)),'root_rotation_difference_deg':st(gr),'camera_mesh_frame_mean_vertex_distance':st(vdist),'pelvis_aligned_mesh_frame_mean_vertex_distance':st(pelvis),'root_removed_mesh_frame_mean_vertex_distance':st(canon),'fixed_Bshape_camera_mesh_distance':st(fixed),'fixed_Bshape_root_removed_mesh_distance':st(fixed_canon),'A_shape_replacement_only_camera_mesh_change':st(shapeonly),'shape_beta_abs_pooled_difference':st(np.abs(shape)),'shape_beta_A_minus_B':shape[0].tolist(),'A_beta_range':float(np.ptp(A['betas'],axis=0).max()),'B_beta_range':float(np.ptp(B['betas'],axis=0).max()),'A_reprojection_frame_mean_px':st(ea),'B_reprojection_frame_mean_px':st(eb),'A_minus_B_reprojection_frame_mean_signed_px':st(ea-eb),'A_vs_B_projected_joint_difference_pooled_px':st(np.linalg.norm(g['A_coco_uv']-g['B_coco_uv'],axis=-1)[vis]),'A_root_step':st(aroot),'B_root_step':st(broot),'root_step_absolute_difference':st(np.abs(aroot-broot)),'A_camera_mesh_mean_step':st(amesh),'B_camera_mesh_mean_step':st(bmesh),'A_local_mesh_mean_step':st(alocal),'B_local_mesh_mean_step':st(blocal),'max_root_difference_frame':int(368+np.argmax(rootnorm)),'max_camera_mesh_difference_frame':int(368+np.argmax(vdist)),'max_body_rotation_frame_joint':{'frame':int(368+np.unravel_index(np.argmax(r),r.shape)[0]),'body_joint_index_0_based':int(np.unravel_index(np.argmax(r),r.shape)[1]),'joint_name':joint_names[int(np.unravel_index(np.argmax(r),r.shape)[1])],'degrees':float(r.max())}}
 metrics['boundary_16_center_32']={key:{'first_16':st(v[:16]),'center_32':st(v[16:48]),'last_16':st(v[48:])} for key,v in [('root_norm',rootnorm),('camera_mesh_mean',vdist),('body_rotation_frame_mean',r.mean(1))]}
 res['players'][who]=metrics
 rows=[]
 for i in range(64):
  row={'original_frame':368+i,'root_dx_AminusB':delta[i,0],'root_dy_AminusB':delta[i,1],'root_dz_AminusB':delta[i,2],'root_diff_norm':rootnorm[i],'body_rotation_mean_deg':r[i].mean(),'body_rotation_max_deg':r[i].max(),'root_rotation_diff_deg':gr[i],'camera_mesh_mean_vertex_diff':vdist[i],'pelvis_aligned_mesh_mean_vertex_diff':pelvis[i],'root_removed_mesh_mean_vertex_diff':canon[i],'fixed_Bshape_camera_mesh_diff':fixed[i],'fixed_Bshape_root_removed_mesh_diff':fixed_canon[i],'shape_replacement_only_mean_vertex_diff':shapeonly[i],'A_reprojection_mean_px':ea[i],'B_reprojection_mean_px':eb[i],'A_minus_B_reprojection_px':ea[i]-eb[i],'valid_keypoints':int(count[i])}
  for j in range(10):row[f'A_beta_{j}']=A['betas'][i,j];row[f'B_beta_{j}']=B['betas'][i,j]
  if i>0:row.update(A_root_step=aroot[i-1],B_root_step=broot[i-1],A_camera_mesh_mean_step=amesh[i-1],B_camera_mesh_mean_step=bmesh[i-1],A_local_mesh_mean_step=alocal[i-1],B_local_mesh_mean_step=blocal[i-1])
  rows.append(row)
 with (D/f'{who}_per_joint_rotation.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['original_frame']+[f'{name}_rotation_difference_deg' for name in joint_names]);w.writerows([[368+i]+r[i].tolist() for i in range(64)])
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with (D/f'{who}_per_frame.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 def flatten(prefix,obj):
  for k,v in obj.items():
   if isinstance(v,dict) and set(['mean','median','p95','maximum','minimum']).issubset(v):allmetric.append([who,prefix+k,*[v[a] for a in ['mean','median','p95','maximum','minimum']]])
   elif isinstance(v,dict):flatten(prefix+k+'.',v)
 flatten('',metrics)
with (D/'summary_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:w=csv.writer(f);w.writerow(['player','metric','mean','median','p95','maximum','minimum']);w.writerows(allmetric)
(D/'comparison.json').write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps(res,indent=2))