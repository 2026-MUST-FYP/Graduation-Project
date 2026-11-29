from pathlib import Path
import numpy as np,json,hashlib
r=Path(r'D:\毕设\调研阶段\splm\GVHMR');p=r/'GVHMR/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz'
f=np.load(p,allow_pickle=False);report={}
for k in ['v_template','f','shapedirs','posedirs','J_regressor','weights','kintree_table','hands_componentsl','hands_componentsr','hands_meanl','hands_meanr']:
 a=f[k];report[k]={'shape':a.shape,'dtype':str(a.dtype),'finite':bool(np.isfinite(a).all())}
assert report['v_template']['shape']==(10475,3)
assert report['f']['shape'][1]==3
(r/'audit'/'smplx_file_structure.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
