"""CPU-only audit of SAVED arrays. No model construction or inference."""
from pathlib import Path
import os
ROOT=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');OUT=ROOT/'audit/phase2';RUN=ROOT/'results/clip64'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['MPLCONFIGDIR']=str(OUT/'mpl_cache')
import json,csv,hashlib,cv2,numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
(OUT/'quality').mkdir(exist_ok=True)
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
def stats(x):
 x=np.asarray(x);return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(x.max()),min=float(x.min()))
def angle(R):return np.rad2deg(np.arccos(np.clip((np.trace(R,axis1=-2,axis2=-1)-1)/2,-1,1)))
def rots(x):return Rotation.from_rotvec(x.reshape(-1,3).astype(np.float64)).as_matrix().reshape(*x.shape[:-1],3,3)
def flags(x,first):
 med=np.median(x);mad=np.median(np.abs(x-med));thr=med+6*1.4826*mad
 return {'rule':'median + 6*1.4826*MAD; review flag, not physical impossibility','threshold':float(thr),'frames':[int(i+first) for i in np.where(x>thr)[0]]}
joint_names=['left_hip','right_hip','spine1','left_knee','right_knee','spine2','left_ankle','right_ankle','spine3','left_foot','right_foot','neck','left_collar','right_collar','head','left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist']
summary={'fps':30,'frame_start':368,'units_note':'m-like model units with estimated K; NOT validated metric truth','players':{}}
allmesh={};allparams={};selected={}
for who in ['near','far']:
 params=dict(np.load(RUN/who/'smplx_params_incam.npz'));g=dict(np.load(RUN/who/'smplx_params_global.npz'));m=dict(np.load(RUN/who/'meshes_smplx.npz'));rp=dict(np.load(RUN/who/'reprojection.npz'))
 allmesh[who]=m;allparams[who]=params
 v=m['vertices_incam'].astype(np.float64);vg=m['vertices_global'].astype(np.float64);t=params['transl'].astype(np.float64);j=m['joints_incam'].astype(np.float64)
 R=rots(params['body_pose'].reshape(64,21,3));G=rots(params['global_orient']);W=rots(g['global_orient'])
 rotsteps=angle(np.swapaxes(R[:-1],-1,-2)@R[1:]);rootrot=angle(np.swapaxes(G[:-1],-1,-2)@G[1:])
 step=np.linalg.norm(np.diff(t,axis=0),axis=-1);acc=np.linalg.norm(np.diff(t,n=2,axis=0),axis=-1)*900
 disp=np.linalg.norm(np.diff(v,axis=0),axis=-1);rel=v-j[:,0:1];reldisp=np.linalg.norm(np.diff(rel,axis=0),axis=-1)
 # Remove pelvis translation and global root rotation, exposing pose deformation alone.
 canonical=np.einsum('fvi,fij->fvj',rel,G);canonical_disp=np.linalg.norm(np.diff(canonical,axis=0),axis=-1)
 faces=m['faces'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
 lengths=np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1);ratios=lengths[1:]/np.maximum(lengths[:-1],1e-12)
 # Same-frame camera->saved-global fit using root orientations and all vertices. Not a court calibration.
 Rcw=W@np.swapaxes(G,-1,-2);rotated=np.einsum('fij,fvj->fvi',Rcw,v);tcw=(vg-rotated).mean(1)
 fiterr=np.linalg.norm(rotated+tcw[:,None]-vg,axis=-1)
 fixederr=np.linalg.norm(np.einsum('ij,fvj->fvi',Rcw[0],v)+tcw[0]-vg,axis=-1)
 rotdev=angle(Rcw@Rcw[0].T);tdiff=np.linalg.norm(tcw-tcw[0],axis=-1)
 vis=rp['vitpose'][:,:,2]>.5;res=rp['residuals_px'];reproj=(res*vis).sum(1)/np.maximum(vis.sum(1),1)
 # Geometric hinge angle at elbows/knees from saved joints; unsigned angle is not a clinical joint-limit check.
 hinges={}
 for name,(a,b,c) in {'left_elbow':(16,18,20),'right_elbow':(17,19,21),'left_knee':(1,4,7),'right_knee':(2,5,8)}.items():
  u=j[:,a]-j[:,b];w=j[:,c]-j[:,b];ang=np.rad2deg(np.arccos(np.clip((u*w).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(w,axis=1)),-1,1)));hinges[name]=stats(ang)
 info={'shape_beta_peak_to_peak_max':float(np.ptp(params['betas'].astype(np.float64),axis=0).max()),'finite_all_parameters_and_vertices':all(np.isfinite(x).all() for x in [v,vg,*params.values(),*g.values()]),'root_step_model_m':stats(step),'root_speed_model_m_per_s':stats(step*30),'root_acceleration_model_m_per_s2':stats(acc),'root_rotation_step_deg':stats(rootrot),'body_joint_rotation_step_deg':stats(rotsteps),'per_joint_rotation_step_deg':{n:stats(rotsteps[:,i]) for i,n in enumerate(joint_names)},'mesh_mean_vertex_step_model_m':stats(disp.mean(1)),'mesh_max_vertex_step_model_m':stats(disp.max(1)),'pelvis_relative_mean_vertex_step_model_m':stats(reldisp.mean(1)),'root_rotation_removed_mean_vertex_step_model_m':stats(canonical_disp.mean(1)),'mesh_edge_relative_change_p99':float(np.percentile(np.abs(ratios-1),99)),'mesh_edge_relative_change_max':float(np.max(np.abs(ratios-1))),'hinge_internal_angle_deg':hinges,'root_step_flags':flags(step,369),'pose_step_flags':flags(rotsteps.max(1),369),'vertex_step_flags':flags(disp.mean(1),369),'camera_global_relation':{'per_frame_rigid_fit_residual_model_m':stats(fiterr),'first_frame_fixed_transform_residual_model_m':stats(fixederr),'R_c2g_deviation_from_frame0_deg':stats(rotdev),'t_c2g_deviation_from_frame0_model_m':stats(tdiff),'body_pose_equal':bool(np.array_equal(params['body_pose'],g['body_pose']))},'reprojection_vs_predicted_ViTPose_px':stats(res[vis])}
 summary['players'][who]=info
 np.savez_compressed(OUT/'quality'/f'{who}_camera_to_saved_global_diagnostic_ONLY.npz',R_c2g=Rcw,t_c2g=tcw,frame_ids=np.arange(64)+368,not_court_extrinsics=True)
 rows=[]
 for f in range(64):
  row={'original_frame':368+f,'root_x':t[f,0],'root_y':t[f,1],'root_z':t[f,2],'reprojection_mean_px':reproj[f]}
  if f:row.update(root_step=step[f-1],root_rotation_deg=rootrot[f-1],body_joint_max_step_deg=rotsteps[f-1].max(),joint_with_max_step=joint_names[int(rotsteps[f-1].argmax())],mesh_mean_step=disp[f-1].mean(),mesh_max_step=disp[f-1].max(),pelvis_relative_mean_step=reldisp[f-1].mean(),canonical_mean_step=canonical_disp[f-1].mean())
  if f>1:row['root_acceleration']=acc[f-2]
  rows.append(row)
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with (OUT/'quality'/f'{who}_per_frame.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 selected[who]=sorted(set([0,2,8,16,24,32,40,48,56,63,int(step.argmax()+1),int(rotsteps.max(1).argmax()+1),int(disp.mean(1).argmax()+1),int(reproj.argmax())]))
 fig,axes=plt.subplots(3,2,figsize=(13,10),constrained_layout=True)
 axes[0,0].plot(np.arange(64)+368,t);axes[0,0].set_title('Root translation in camera frame');axes[0,0].legend(['x','y','z']);axes[0,0].set_ylabel('model m (uncalibrated)')
 axes[0,1].plot(np.arange(63)+369,step*30);axes[0,1].set_title('Root speed (diagnostic only)');axes[0,1].set_ylabel('model m/s')
 axes[1,0].plot(np.arange(63)+369,rotsteps.max(1),label='max body joint');axes[1,0].plot(np.arange(63)+369,rootrot,label='root');axes[1,0].legend();axes[1,0].set_ylabel('degrees / frame')
 axes[1,1].plot(np.arange(63)+369,disp.mean(1),label='camera mesh');axes[1,1].plot(np.arange(63)+369,reldisp.mean(1),label='pelvis-relative');axes[1,1].plot(np.arange(63)+369,canonical_disp.mean(1),label='root-rotation removed');axes[1,1].legend();axes[1,1].set_ylabel('mean vertex step / model m')
 axes[2,0].plot(np.arange(64)+368,reproj);axes[2,0].set_title('Reprojection vs predicted ViTPose');axes[2,0].set_ylabel('px (not ground truth)')
 axes[2,1].plot(np.arange(64)+368,np.linalg.norm(tcw-tcw[0],axis=-1));axes[2,1].set_title('Camera->global fitted offset drift');axes[2,1].set_ylabel('model m')
 for ax in axes.flat:ax.grid(alpha=.3);ax.set_xlabel('original frame')
 fig.suptitle(who+' | saved 64 frames | NON_CALIBRATED');fig.savefig(OUT/'quality'/f'{who}_temporal_metrics.png',dpi=160);plt.close(fig)
# Conservative bounding-volume separation proves no inter-person intersection when positive.
na=allmesh['near']['vertices_incam'];fa=allmesh['far']['vertices_incam'];sep=np.maximum(np.maximum(na.min(1)-fa.max(1),fa.min(1)-na.max(1)),0);lower=np.linalg.norm(sep,axis=1)
nearest=[]
for n,f in zip(na,fa):nearest.append(float(cKDTree(f).query(n,k=1)[0].min()))
summary['two_player_spatial_check']={'AABB_separation_lower_bound_model_m':stats(lower),'AABB_disjoint_all_frames':bool((lower>0).all()),'nearest_vertex_distance_model_m':stats(nearest),'note':'Positive AABB gap proves two saved surfaces do not intersect. Nearest-vertex distance is NOT exact triangle-surface distance. This says nothing about real court positions.'}
np.savez_compressed(OUT/'quality/two_person_separation.npz',aabb_gap=lower,nearest_vertex_distance=np.array(nearest))
write(OUT/'quality/quality_metrics.json',summary);write(OUT/'quality/keyframes_selected.json',selected)
# Source + existing mesh overlay: no re-rendering or inference.
for who,indices in selected.items():
 with (RUN/who/'preprocess/bboxes.csv').open() as f:boxes=list(csv.DictReader(f))
 c=cv2.VideoCapture(str(ROOT/'inputs/clip_64_fullscene_lossless.mp4'));o=cv2.VideoCapture(str(RUN/who/'mesh_overlay.mp4'));tiles=[]
 for i in indices:
  c.set(cv2.CAP_PROP_POS_FRAMES,i);ok,im=c.read();o.set(cv2.CAP_PROP_POS_FRAMES,i);ok2,ov=o.read();assert ok and ok2
  b=boxes[i];x1,y1,x2,y2=[float(b[k]) for k in ['x1','y1','x2','y2']];side=max(x2-x1,y2-y1)*1.7;cx=(x1+x2)/2;cy=(y1+y2)/2;xa=max(0,int(cx-side/2));xb=min(1280,int(cx+side/2));ya=max(0,int(cy-side/2));yb=min(720,int(cy+side/2))
  tile=np.concatenate([cv2.resize(im[ya:yb,xa:xb],(260,260)),cv2.resize(ov[ya:yb,xa:xb],(260,260))],axis=1);tile=cv2.copyMakeBorder(tile,28,0,0,0,cv2.BORDER_CONSTANT,value=(30,30,30));cv2.putText(tile,f'{who} frame {368+i} | source / saved overlay',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.53,(255,255,255),1);tiles.append(tile)
  cv2.imwrite(str(OUT/'quality'/f'{who}_frame_{368+i:04d}.jpg'),np.concatenate([im,ov],axis=1))
 while len(tiles)%2:tiles.append(np.full_like(tiles[0],245))
 sheet=np.concatenate([np.concatenate(tiles[i:i+2],axis=1) for i in range(0,len(tiles),2)],axis=0);cv2.imwrite(str(OUT/'quality'/f'{who}_keyframe_comparison.jpg'),sheet);c.release();o.release()
print(json.dumps(summary,indent=2))
