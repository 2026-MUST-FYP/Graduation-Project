"""Verify full-K mesh rasterization against analytic projected triangle centroid."""
import numpy as np
import torch
from hmr4d.utils.vis.renderer import Renderer
K=torch.tensor([[900.,25.,620.],[0.,1100.,340.],[0.,0.,1.]],device='cuda')
v=torch.tensor([[-.15,-.1,2.],[.15,-.1,2.],[0.,.2,2.]],device='cuda')
r=Renderer(1280,720,faces=np.array([[0,1,2]],dtype=np.int64),K=K,bin_size=0)
with torch.no_grad(): out=r.render_mesh(v,colors=[.9,.1,.1],VI=1)
out=out.astype(np.float32)
mask=(out[:,:,0]>out[:,:,1]+20)&(out[:,:,0]>out[:,:,2]+20)
y,x=np.where(mask);assert len(x)>50,'Triangle not rasterized'
centroid=np.array([x.mean(),y.mean()]);hom=v@K.T;expected=(hom[:,:2]/hom[:,2:]).mean(0).cpu().numpy()
error=np.linalg.norm(centroid-expected);print('raster centroid',centroid,'analytic',expected,'error_px',error)
assert error<2.0,'Renderer does not preserve the supplied full K'
print('PASS: PyTorch3D CUDA rasterizer with unequal fx/fy, skew and off-center principal point')

