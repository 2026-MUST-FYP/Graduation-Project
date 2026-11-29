import os,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np
from omegaconf import OmegaConf
R=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');O=R/'results/sequence_length_control_64_128_20261129';OLD=R/'results/extension_128_f0336_0463_20261129'
config_exclude=['video_name','video_path','output_root','output_dir','preprocess_dir','paths','intrinsics_path']
out={'all_pass':True,'players':{},'method':'Comparison of current B replay against archived B. Config comparison excludes only file/identity paths; original inputs created by exact slice. B output repeat and replay compare all smpl params.', 'excluded_config_fields':config_exclude}
for who in ['near','far']:
 current=OmegaConf.to_container(OmegaConf.load(O/who/'reconstructed_config.yaml'),resolve=True);archived=OmegaConf.to_container(OmegaConf.load(OLD/f'reconstructed_{who}_resolved.yaml'),resolve=True)
 for k in config_exclude:current.pop(k,None);archived.pop(k,None)
 md=json.loads((O/who/'predict_metrics.json').read_text());a=torch.load(O/who/'input_A64.pt',map_location='cpu');b=torch.load(O/who/'input_B128.pt',map_location='cpu')
 with np.load(O/who/'overlap_geometry.npz') as x, np.load(OLD/who/'meshes_smplx.npz') as y, np.load(OLD/who/'reprojection.npz') as q:
  vertices=float(np.max(np.abs(x['B_vertices']-y['vertices_incam'][32:96])));uv=float(np.max(np.abs(x['B_coco_uv']-q['projected_coco17'][32:96])));faces=np.array_equal(x['faces'],y['faces'])
 checks={'config_matches_archived_excluding_paths':current==archived,'all_A_input_equals_B_overlap':all(torch.equal(a[k],b[k][32:96]) for k in b if k!='length'),'B_repeat_exact':all(v['max_abs']==0 for v in md['B_repeat_vs_B'].values()),'B_archived_replay_exact':all(v['max_abs']==0 for v in md['B_vs_archived_128'].values()),'B_mesh_max_abs_vs_archived':vertices,'B_reprojected_uv_max_abs_vs_archived':uv,'topology_same':bool(faces),'fixedBshape_analysis_only':True}
 checks['pass']=all([checks['config_matches_archived_excluding_paths'],checks['all_A_input_equals_B_overlap'],checks['B_repeat_exact'],checks['B_archived_replay_exact'],vertices==0,uv==0,faces]);out['players'][who]=checks;out['all_pass']&=checks['pass']
(O/'analysis/control_verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2));assert out['all_pass']