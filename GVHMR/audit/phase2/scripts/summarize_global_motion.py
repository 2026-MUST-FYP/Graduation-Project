from pathlib import Path
import numpy as np,json
p=Path('/mnt/d/毕设/调研阶段/splm/GVHMR/audit/phase2')
r=p.parents[1]/'results/clip64'
data={}
for who in ['near','far']:
 c=np.load(r/who/'smplx_params_incam.npz')
 g=np.load(r/who/'smplx_params_global.npz')
 m=np.load(r/who/'meshes_smplx.npz')
 step=np.linalg.norm(np.diff(g['transl'].astype(float),axis=0),axis=1)
 disp=np.linalg.norm(np.diff(m['vertices_global'].astype(float),axis=0),axis=2).mean(1)
 data[who]={'global_root_step_median_p95_max':np.percentile(step,[50,95,100]).tolist(),
 'global_root_max_step_frame_pair':[int(step.argmax()+368),int(step.argmax()+369)],
 'global_mean_vertex_step_median_p95_max':np.percentile(disp,[50,95,100]).tolist(),
 'beta_equals_camera':bool(np.array_equal(c['betas'],g['betas']))}
(p/'quality/global_motion_statistics.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
print(json.dumps(data,indent=2))
