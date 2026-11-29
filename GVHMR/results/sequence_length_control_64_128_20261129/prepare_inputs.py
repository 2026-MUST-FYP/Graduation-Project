from pathlib import Path
import json,hashlib,os,sys
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np
from hmr4d.utils.geo_transform import compute_cam_angvel
from hmr4d.utils.geo.hmr_cam import normalize_kp2d,compute_bbox_info_bedlam
R=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');B=R/'results/extension_128_f0336_0463_20261129';O=R/'results/sequence_length_control_64_128_20261129'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for a in iter(lambda:f.read(8*1024*1024),b''):h.update(a)
 return h.hexdigest()
def thash(t):return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()
manifest={'frames_A':[368,431],'frames_B':[336,463],'slice_B_to_A':[32,96],'source_cache':str(B),'notes':['cam_angvel reconstructed by exact static-camera code using identity rotations, then sliced','original complete data dict was not separately persisted, B replay will check reconstruction','input consistency checks are exact byte equality, not approximate'],'players':{},'weights':{}}
for who in ['near','far']:
 folder=B/who/'preprocess';box=torch.load(folder/'bbx.pt',map_location='cpu');pose=torch.load(folder/'vitpose.pt',map_location='cpu');feat=torch.load(folder/'vit_features.pt',map_location='cpu')
 with np.load(B/who/'smplx_params_incam.npz') as x:K=torch.from_numpy(x['K_fullimg'].copy());ids=x['original_frame_ids']
 with np.load(B/who/'reprojection.npz') as x:predkp=x['vitpose']
 assert len(ids)==128 and np.array_equal(ids,np.arange(336,464)) and np.array_equal(predkp,pose.numpy())
 assert pose.shape==(128,17,3) and feat.shape==(128,1024) and box['bbx_xys'].shape==(128,3) and K.shape==(128,3,3) and bool(box['observed'].all())
 assert torch.equal(K,K[:1].repeat(128,1,1))
 d={'length':torch.tensor(128),'bbx_xys':box['bbx_xys'].contiguous(),'kp2d':pose.contiguous(),'K_fullimg':K.contiguous(),'cam_angvel':compute_cam_angvel(torch.eye(3).repeat(128,1,1)).contiguous(),'f_imgseq':feat.contiguous()}
 a={k:(torch.tensor(64) if k=='length' else v[32:96].clone().contiguous()) for k,v in d.items()}
 identity=compute_cam_angvel(torch.eye(3).repeat(64,1,1));assert torch.equal(a['cam_angvel'],identity)
 checks={k:{'exact':torch.equal(a[k],d[k][32:96]),'shape_A':list(a[k].shape),'dtype':str(a[k].dtype),'sha256_A':thash(a[k]),'sha256_B_overlap':thash(d[k][32:96])} for k in d if k!='length'}
 checks['normalized_obs']={'exact':torch.equal(normalize_kp2d(a['kp2d'],a['bbx_xys']),normalize_kp2d(d['kp2d'],d['bbx_xys'])[32:96])}
 checks['bbox_camera_condition']={'exact':torch.equal(compute_bbox_info_bedlam(a['bbx_xys'],a['K_fullimg']),compute_bbox_info_bedlam(d['bbx_xys'],d['K_fullimg'])[32:96])}
 assert all(x['exact'] for x in checks.values());assert all(torch.isfinite(v).all() for v in d.values())
 out=O/who;out.mkdir();torch.save(a,out/'input_A64.pt');torch.save(d,out/'input_B128.pt')
 manifest['players'][who]={'checks':checks,'K':K[0].tolist(),'source_sha256':{p.name:sha(p) for p in [folder/'bbx.pt',folder/'vitpose.pt',folder/'vit_features.pt',B/who/'hmr4d_results.pt']},'predicted_pose_matches_reprojection_cache':True,'all_tracking_frames_observed':True,'track_id':int(box['track_id'])}
weights=R/'audit/phase2/freeze/weights_sha256_recomputed.json';original=json.loads(weights.read_text(encoding='utf-8'))
for x in original:
 # Windows-path metadata converted to matching files under repository without relying on Windows drive mapping.
 match=list((R/'GVHMR/inputs/checkpoints').rglob(Path(x['path'].replace('\\','/')).name));assert len(match)==1,(x['path'],match)
 digest=sha(match[0]);assert digest==x['sha256'],str(match[0]);manifest['weights'][str(match[0])]={'sha256':digest,'matches_frozen_hash':True}
(O/'input_preflight.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8');print(json.dumps({'status':'PASS','players':list(manifest['players']),'all_overlap_inputs_exact':True,'weights_verified':len(manifest['weights'])},indent=2))