import os,sys,json,time
from pathlib import Path
import numpy as np,torch
from hmr4d.utils.smplx_utils import make_smplx
R=Path('/mnt/d/毕设/调研阶段/splm/GVHMR');O=R/'results/sequence_length_control_64_128_20261129';who=sys.argv[1];P=O/who;metrics=json.loads((P/'predict_metrics.json').read_text());assert metrics['repeat_pass']
a=torch.load(P/'A64_prediction.pt',map_location='cpu');b=torch.load(P/'B128_prediction.pt',map_location='cpu');inp=torch.load(P/'input_A64.pt',map_location='cpu');pa=a['smpl_params_incam'];pb={k:v[32:96] for k,v in b['smpl_params_incam'].items()};assert torch.equal(a['K_fullimg'],b['K_fullimg'][32:96]) and torch.equal(a['K_fullimg'],inp['K_fullimg'])
assert torch.equal(pb['betas'],pb['betas'][:1].repeat(64,1));pafix={k:(pb['betas'].clone() if k=='betas' else v.clone()) for k,v in pa.items()}
torch.cuda.init();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();model=make_smplx('supermotion').cuda().eval();coco=make_smplx('supermotion_coco17').cuda().eval();result={};f=np.asarray(model.faces)
for label,par in [('A',pa),('B',pb),('A_shape_B',pafix)]:
 vs=[];js=[];uv=[]
 for i in range(64):
  with torch.no_grad():
   kw={k:v[i:i+1].cuda() for k,v in par.items()};m=model(**kw);c=coco(**kw)[0];K=a['K_fullimg'][i].cuda();h=c@K.T
   vs.append(m.vertices[0].cpu().numpy());js.append(m.joints[0].cpu().numpy());uv.append((h[:,:2]/h[:,2:]).cpu().numpy())
 result[label+'_vertices']=np.stack(vs);result[label+'_joints']=np.stack(js);result[label+'_coco_uv']=np.stack(uv)
print(who,'saving',flush=True)
result.update(faces=f,K=a['K_fullimg'].numpy(),kp2d=inp['kp2d'].numpy(),original_frame_ids=np.arange(368,432),A_betas=pa['betas'].numpy(),B_betas=pb['betas'].numpy())
np.savez_compressed(P/'overlap_geometry.npz',**result)
torch.cuda.synchronize();summary={'elapsed_seconds':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'vertices':int(result['A_vertices'].shape[1]),'faces':len(f),'fixed_beta_note':'A-shaped B betas is post-hoc forward kinematics only; preserves A root and body poses including original shape-influenced IK, not a fixed-shape model inference.'};(P/'geometry_metrics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)