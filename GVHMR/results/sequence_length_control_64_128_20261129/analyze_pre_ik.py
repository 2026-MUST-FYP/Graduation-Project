import os,json,csv
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np
from pytorch3d.transforms import rotation_6d_to_matrix
from hmr4d.model.gvhmr.utils import stats_compose
O=Path('/mnt/d/毕设/调研阶段/splm/GVHMR/results/sequence_length_control_64_128_20261129');A=O/'analysis';stats=stats_compose.MM_V1_AMASS_LOCAL_BEDLAM_CAM
mean=torch.tensor(stats['mean']).float();std=torch.tensor(stats['std']).float()
def st(x):
 a=np.asarray(x);return {'mean':float(a.mean()),'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'maximum':float(a.max())}
summary={}
for who in ['near','far']:
 aa=torch.load(O/who/'A64_prediction.pt',map_location='cpu');bb=torch.load(O/who/'B128_prediction.pt',map_location='cpu');x=aa['net_outputs']['model_output']['pred_x'][0]*std+mean;y=bb['net_outputs']['model_output']['pred_x'][0,32:96]*std+mean
 ra=rotation_6d_to_matrix(x[:,:126].reshape(64,21,6).double());rb=rotation_6d_to_matrix(y[:,:126].reshape(64,21,6).double());rel=ra.transpose(-1,-2)@rb;tr=torch.diagonal(rel,dim1=-2,dim2=-1).sum(-1).numpy();ang=np.rad2deg(np.arccos(np.clip((tr-1)/2,-1,1)))
 predA=aa['net_outputs']['model_output']['pred_cam'][0].numpy();predB=bb['net_outputs']['model_output']['pred_cam'][0,32:96].numpy()
 summary[who]={'pre_IK_body_rotation_diff_pooled_degrees':st(ang),'pre_IK_body_rotation_diff_per_frame_mean_degrees':st(ang.mean(1)),'per_frame_max_angle':st(ang.max(1)),'pred_cam_scale_absolute_difference':st(np.abs(predA[:,0]-predB[:,0])),'method':'denormalize saved model_output.pred_x and convert first 126 body 6D rotations using official PyTorch3D; no inverse kinematics or SMPL shape replacement; body head does not depend on avgbeta slice replacement'}
 with (A/f'{who}_pre_ik_per_frame.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(['frame','pre_IK_body_angle_mean_deg','pre_IK_body_angle_max_deg','A_pred_cam_scale','B_pred_cam_scale']);
  for i in range(64):w.writerow([i+368,float(ang[i].mean()),float(ang[i].max()),float(predA[i,0]),float(predB[i,0])])
(A/'pre_ik_comparison.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))