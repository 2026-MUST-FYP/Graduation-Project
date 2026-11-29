from pathlib import Path
import numpy as np, torch, cv2
from hmr4d.utils.vis.renderer import Renderer
O=Path('/mnt/d/毕设/调研阶段/splm/GVHMR/results/extension_128_f0336_0463_20261129');D=O/'analysis/isolated_white';D.mkdir(parents=True,exist_ok=True);frames=[336,350,373,375,376,386,400,407,408,423,453,458]
for who,color in [('near',[.9,.35,.15]),('far',[.1,.65,.95])]:
 with np.load(O/who/'meshes_smplx.npz') as d:
  verts=d['vertices_incam'];faces=d['faces'];K=d['K_fullimg'][0]
 renderer=Renderer(1280,720,faces=faces,K=torch.from_numpy(K).cuda(),bin_size=0)
 for f in frames:
  with torch.no_grad():im=renderer.render_mesh(torch.from_numpy(verts[f-336]).cuda(),colors=color)
  cv2.imwrite(str(D/f'{who}_{f}.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
print('saved isolated meshes:',2*len(frames))