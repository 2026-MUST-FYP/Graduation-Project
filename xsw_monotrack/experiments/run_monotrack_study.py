"""Independent audit and isolated reconstruction controls; no new model training."""
from pathlib import Path
import sys, json, shutil, difflib, hashlib, time, inspect, types, os
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'.matplotlib')
import numpy as np, pandas as pd, scipy, scipy.optimize, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
HAND=ROOT/'handoff'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
PACKAGE=HAND/'monotrack/python/ai-badminton'
DATA=HAND/'data/TrackNetV2/real_rally_work/real_rally_001'
COMPAT=ROOT/'compat_src'
shutil.copytree(PACKAGE/'src',COMPAT,dirs_exist_ok=True)
patches=[]
for name in ['court.py','pose.py','trajectory.py']:
    p=COMPAT/'ai_badminton'/name; original=p.read_text(encoding='utf-8'); new=original
    if name=='court.py': new=new.replace('import ipywidgets as wdg  # Using the ipython notebook widgets','wdg = None  # Interactive notebook labeling is not used in this audit.')
    for variable in ['trajectory','bottom_player','top_player']:
        for method in ['bfill','ffill']:
            new=new.replace(f"{variable}.fillna(method='{method}', inplace=True)",f'{variable}.{method}(inplace=True)')
    patches.extend(difflib.unified_diff(original.splitlines(True),new.splitlines(True),fromfile=name,tofile='compat/'+name))
    p.write_text(new,encoding='utf-8')
(ROOT/'compatibility.patch').write_text(''.join(patches),encoding='utf-8')
sys.path.insert(0,str(PACKAGE));sys.path.insert(0,str(COMPAT))
from run_real_rally_reconstruction import read_inputs
sys.path.insert(0,str(COMPAT))
from ai_badminton.rally_reconstructor import RallyReconstructor, Court3D
from ai_badminton.court import read_court, court_points_to_corners_and_poles
from ai_badminton.pose import Pose
import ai_badminton.rally_reconstructor as module

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def project(P,xyz):
    q=np.c_[xyz,np.ones(len(xyz))]@P.T
    return q[:,:2]/q[:,2:]
def fit_projection(world,image):
    A=[];b=[]
    for w,uv in zip(world,image):
        for j in range(2):
            row=np.zeros(11);row[j*4:j*4+4]=[*w,1];row[8:]=-uv[j]*w
            A.append(row);b.append(uv[j])
    return np.r_[np.linalg.lstsq(A,b,rcond=None)[0],1].reshape(3,4)
def corrected_court(original):
    corners,poles=court_points_to_corners_and_poles(read_court(str(DATA/'court.out')))
    world=np.array([[.46,0,0],[5.64,0,0],[.46,13.4,0],[5.64,13.4,0],[0,6.7,1.55],[6.1,6.7,1.55]])
    image=np.array(corners+poles)
    P=fit_projection(world,image)
    H,_=cv2.findHomography(world[:4,:2]/[6.1,13.4],image[:4],0)
    out=Court3D(corners,poles);out.camProj=P;out.court2d.H=H;out.court2d.inv_H=np.linalg.inv(H)
    return out
def run_audit(data):
    raw=data['raw_trajectory'];saved=pd.read_csv(DATA/'reconstructed_3d_baseline_aligned.csv')
    frames=saved.frame.to_numpy(int);xyz=saved[['X','Y','Z']].to_numpy();obs=raw.iloc[frames]
    valid=(obs.Visibility.to_numpy()==1)&(obs.X.to_numpy()!=0)&(obs.Y.to_numpy()!=0)
    err=np.linalg.norm(project(data['court3d'].camProj,xyz)-obs[['X','Y']].to_numpy(),axis=1)
    summary={'frames':len(frames),'valid_observations':int(valid.sum()),'baseline_recomputed_mean_px':float(err[valid].mean()),'baseline_recomputed_median_px':float(np.median(err[valid]))}
    check=pd.read_csv(HAND/'monotrack/diagnostics/real_rally_001_calibration_time_validation/independent_visual_check_points.csv')
    for name,court in [('original',data['court3d']),('singles_identity',corrected_court(data['court3d']))]:
        e=np.linalg.norm(project(court.camProj,check[['world_X','world_Y','world_Z']].to_numpy())-check[['pixel_X','pixel_Y']].to_numpy(),axis=1)
        summary['geometry_'+name]={'median_px':float(np.median(e)),'p90_px':float(np.quantile(e,.9)),'max_px':float(e.max()),'note':'Independent points are previous investigator visual picks, ~4px uncertainty; not physical 3D ground truth.'}
    pred=pd.read_csv(HAND/'monotrack/reproduction_resources/20261106_tracknet_v1/full_tail_fixed/input_predict.csv')
    assert np.array_equal(pred.Frame,raw.Frame)
    v=(raw.Visibility==1)&(raw.X!=0)&(raw.Y!=0);pv=(pred.Visibility==1)&(pred.X!=0)&(pred.Y!=0)
    e=np.linalg.norm(pred[['X','Y']].to_numpy()-raw[['X','Y']].to_numpy(),axis=1)
    summary['tracknet_saved_predictions']={'rows':len(pred),'gt_visible':int(v.sum()),'pred_visible':int(pv.sum()),'both_visible_mean_px':float(e[v&pv].mean()),'both_visible_median_px':float(np.median(e[v&pv])),'note':'Re-evaluation of handoff predictions; no new network inference and not unseen-test performance.'}
    for tol in [5,10,20]:
        tp=int((v&pv&(e<=tol)).sum());fp=int(pv.sum())-tp;fn=int(v.sum())-tp
        summary['tracknet_saved_predictions'][str(tol)]={'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp),'recall':tp/(tp+fn),'f1':2*tp/(2*tp+fp+fn)}
    pd.DataFrame({'frame':raw.Frame,'gt_visible':v,'pred_visible':pv,'error_px':np.where(v&pv,e,np.nan)}).to_csv(OUT/'tracknet_point_errors.csv',index=False)
    videos={}
    canvas=np.full((540,960,3),255,np.uint8)
    for row,(name,path) in enumerate([('source',DATA/'video.mp4'),('classmate_demo',ROOT/'同学演示视频.mp4')]):
        cap=cv2.VideoCapture(str(path));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        videos[name]={'frames':n,'fps':fps,'width':cap.get(3),'height':cap.get(4)}
        for j,ratio in enumerate([.15,.45,.75]):
            frame=int(n*ratio);cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=cap.read()
            if ok:
                thumb=cv2.resize(im,(320,240));canvas[row*270+30:row*270+270,j*320:(j+1)*320]=thumb
                cv2.putText(canvas,f'{name} f{frame}',(j*320+5,row*270+20),0,.45,(0,0,0),1)
        cap.release()
    cv2.imencode('.png',canvas)[1].tofile(str(OUT/'video_contact_sheet.png'))
    summary['videos']=videos
    # Reproduce loss/export inconsistency using actual original nested closures, no optimization.
    model=RallyReconstructor(data['court3d'],data['poses'],data['trajectory'],data['hits'])
    original_minimize=scipy.optimize.minimize
    class StopProbe(Exception):pass
    def intercept(fun,x0,**kw):
        rollout=inspect.currentframe().f_back.f_locals['get_trajectory'];bounds=np.array(kw['bounds'])
        a=np.clip(x0,bounds[:,0],bounds[:,1]);b=a.copy();b[:3]=bounds[:3].mean(1)
        summary['seed_mismatch_probe']={'loss_a':fun(a),'loss_b':fun(b),'export_shift_m':float(np.linalg.norm(np.array(rollout(a))[0]-np.array(rollout(b))[0]))}
        raise StopProbe()
    scipy.optimize.minimize=intercept
    try:model.reconstruct_one_hit(np.array([4.9,.48]),np.array([4.1,10.9]),[112,130],saved.loc[saved.frame==111,['X','Y','Z']].to_numpy()[0],fps=30,fr_adjust=1)
    except StopProbe:pass
    finally:scipy.optimize.minimize=original_minimize
    save(OUT/'independent_audit.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

def variants(data):
    source=(COMPAT/'ai_badminton/rally_reconstructor.py').read_text(encoding='utf-8')
    original_minimize=scipy.optimize.minimize;all_metrics=[]
    for name in ['A_original','B_seed_export','C_consistent_time','D_consistent_geometry','E_tracknet_input']:
        target=OUT/name;target.mkdir(exist_ok=True)
        already_done=(target/'metrics.json').exists()
        text=source
        if name!='A_original':
            text=text.replace('def get_trajectory(p):\n            x = np.array(p[:3])','def get_trajectory(p):\n            x = np.array(p[:3] if s3d is None else s3d)')
        if name.startswith(('C_','D_','E_')):
            a,b=text.split('        def f(p, debug=False):',1)
            _,tail=b.split('        res = scipy.optimize.minimize(',1)
            text=a+'''        def f(p, debug=False):
            trajectory = np.asarray(get_trajectory(p))
            observed = np.array([self.trajectory.X[T[0]:T[1]], self.trajectory.Y[T[0]:T[1]]]).T
            q = trajectory[:-1] @ camProj[:, :3].T + camProj[:, 3]
            uv = q[:, :2] / q[:, 2:]
            valid = (observed[:, 0] != 0) & np.isfinite(observed[:, 0])
            residual = np.abs(uv[valid] - observed[valid])
            # Same L6 aggregation and receiver weight, but both use exported states.
            pixel_loss = np.sum(residual**6)**(1./6)
            receiver_loss = norm_scale**(1./6) * np.linalg.norm(trajectory[-1, :2]-e2d)
            return pixel_loss + receiver_loss

        res = scipy.optimize.minimize('''+tail
            text=text.replace('fr_adjust = 30. / fps','fr_adjust = 1.0')
        (target/'algorithm.patch').write_text(''.join(difflib.unified_diff(source.splitlines(True),text.splitlines(True),fromfile='original',tofile=name)),encoding='utf-8')
        (target/'variant.py').write_text(text,encoding='utf-8')
        if already_done:
            all_metrics.append(json.loads((target/'metrics.json').read_text()));continue
        env=dict(module.__dict__);exec(compile(text,str(target/'variant.py'),'exec'),env)
        court=corrected_court(data['court3d']) if name.startswith(('D_','E_')) else data['court3d']
        trajectory=data['trajectory']
        if name.startswith('E_'):
            from ai_badminton.trajectory import Trajectory
            trajectory=Trajectory(str(HAND/'monotrack/reproduction_resources/20261106_tracknet_v1/full_tail_fixed/input_predict.csv'),interp=True)
        model=env['RallyReconstructor'](court,data['poses'],trajectory,data['hits'])
        optim=[];segments=[];start=time.perf_counter()
        def minimize(fun,x0,**kw):
            res=original_minimize(fun,x0,**kw)
            optim.append({'success':bool(res.success),'status':int(res.status),'message':str(res.message),'nit':int(res.nit),'objective':float(res.fun)})
            save(target/'optimizer_progress.json',optim)
            print(name,'segment',len(optim),'success',res.success,'elapsed',round(time.perf_counter()-start,1),flush=True)
            return res
        original_method=model.reconstruct_one_hit
        def shot(s,e,T,seed=None,fps=25,fr_adjust=1.2):
            tr=original_method(s,e,T,seed,fps,fr_adjust)
            segments.append({'start':T[0],'end':T[1],'xyz':tr,'seed':seed})
            return tr
        model.reconstruct_one_hit=shot;scipy.optimize.minimize=minimize
        try:xyzall=model.reconstruct(data['fps'],recon_first=False)
        finally:scipy.optimize.minimize=original_minimize
        frames=np.arange(29,453);xyz=xyzall[frames]
        pd.DataFrame({'frame':frames,'X':xyz[:,0],'Y':xyz[:,1],'Z':xyz[:,2]}).to_csv(target/'trajectory.csv',index=False)
        np.savez(target/'segments.npz',**{f'segment_{i}':s['xyz'] for i,s in enumerate(segments)})
        obs=data['raw_trajectory'].iloc[frames];valid=(obs.Visibility==1)&(obs.X!=0)&(obs.Y!=0)
        uv=project(court.camProj,xyz);err=np.linalg.norm(uv-obs[['X','Y']].to_numpy(),axis=1)
        pd.DataFrame({'frame':frames,'u':uv[:,0],'v':uv[:,1],'valid_observation':valid.to_numpy(),'error_px':err}).to_csv(target/'reprojection.csv',index=False)
        gaps=[np.linalg.norm(b['xyz'][0]-a['xyz'][-1]) for a,b in zip(segments[1:-1],segments[2:])]
        saved=pd.read_csv(DATA/'reconstructed_3d_baseline_aligned.csv')[['X','Y','Z']].to_numpy()
        metric={'variant':name,'frames':len(xyz),'valid_observations':int(valid.sum()),'mean_px':float(err[valid].mean()),'median_px':float(np.median(err[valid])),'p90_px':float(np.quantile(err[valid],.9)),'max_px':float(err[valid].max()),'gap_max_m':float(max(gaps)),'gap_over_1m':int(np.sum(np.array(gaps)>1)),'negative_z_frames':int(np.sum(xyz[:,2]<-1e-6)),'xy_out_frames':int(np.sum((xyz[:,0]<-1e-6)|(xyz[:,0]>6.1+1e-6)|(xyz[:,1]<-1e-6)|(xyz[:,1]>13.4+1e-6))),'optimizer_success':sum(r['success'] for r in optim),'optimizer_calls':len(optim),'seconds':time.perf_counter()-start,'max_distance_from_handoff_baseline_m':float(np.linalg.norm(xyz-saved,axis=1).max()),'interpretation':'Fitted reprojection residual, not held-out error or 3D accuracy. C/D change pixel and receiver-prior timing together; D also changes both projection and foot mapping. Outside-court flight is not inherently invalid.'}
        save(target/'metrics.json',metric);all_metrics.append(metric);pd.DataFrame(all_metrics).to_csv(OUT/'reconstruction_comparison.csv',index=False)
    save(OUT/'run_environment.json',{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'compatibility_patch':str(ROOT/'compatibility.patch')})
    print('COMPLETE',flush=True)

if __name__=='__main__':
    data=read_inputs(DATA)
    run_audit(data)
    if '--audit-only' not in sys.argv:variants(data)
