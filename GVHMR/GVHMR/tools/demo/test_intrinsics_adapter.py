"""Regression checks for explicit intrinsics, resize geometry and camera decoding."""
import json,tempfile
from pathlib import Path
import torch
from hmr4d.utils.geo.intrinsics_io import load_intrinsics
from hmr4d.utils.geo.hmr_cam import compute_bbox_info_bedlam,compute_transl_full_cam,get_a_pred_cam,perspective_projection

K=torch.tensor([[1400.,0.,640.],[0.,1400.,360.],[0.,0.,1.]])
bbx=torch.tensor([[520.,440.,210.],[680.,220.,150.]])
pred=torch.tensor([[.8,.1,-.2],[1.2,-.05,.3]])
Ks=K.expand(2,-1,-1)
sb=pred[:,0]*bbx[:,2]
legacy=torch.stack([pred[:,1]+2*(bbx[:,0]-640)/(sb+1e-9),pred[:,2]+2*(bbx[:,1]-360)/(sb+1e-9),2800/(sb+1e-9)],-1)
actual=compute_transl_full_cam(pred,bbx,Ks)
assert torch.allclose(actual,legacy,atol=2e-6)
assert torch.allclose(compute_bbox_info_bedlam(bbx,Ks),torch.stack([bbx[:,0]-640,bbx[:,1]-360,bbx[:,2]],-1)/1400,atol=1e-7)
K2=torch.tensor([[1300.,11.,600.],[0.,1550.,350.],[0.,0.,1.]]).expand(2,-1,-1)
t=compute_transl_full_cam(pred,bbx,K2)
assert torch.allclose(get_a_pred_cam(t,bbx,K2),pred,atol=2e-6)
# Zero local offsets must project exactly onto the supplied box centers.
zpred=pred.clone();zpred[:,1:]=0
ztrans=compute_transl_full_cam(zpred,bbx,K2)
uv=perspective_projection(ztrans[:,None],K2)[:,0]
assert torch.allclose(uv,bbx[:,:2],atol=1e-4)
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'K.json'
 info={'K':K2[0].tolist(),'image_size':[1280,720],'source':'synthetic unit-test fixture, NOT experiment calibration','calibration_status':'estimated','image_is_undistorted':True,'distortion':[0,0,0,0,0],'allow_resize':True}
 p.write_text(json.dumps(info));resized,meta=load_intrinsics(p,640,540)
 A=torch.diag(torch.tensor([.5,.75,1.]));assert torch.equal(resized,A@K2[0]);assert not meta['calibrated_experiment']
 points=torch.tensor([[[.2,.3,2.],[.1,-.2,4.]]])
 uv1=perspective_projection(points,K2[:1]);uv2=perspective_projection(points,resized[None])
 assert torch.allclose(uv2,uv1*torch.tensor([.5,.75]),atol=1e-4)
 info['allow_resize']=False;p.write_text(json.dumps(info))
 try: load_intrinsics(p,640,540);raise AssertionError('unconfirmed resize accepted')
 except ValueError: pass
 info['distortion']=[.1];p.write_text(json.dumps(info))
 try: load_intrinsics(p,1280,720);raise AssertionError('distorted image accepted')
 except ValueError: pass
print('PASS: legacy isotropic parity, complete-K inverse and principal ray, anisotropic resize, provenance and invalid-input rejection')
