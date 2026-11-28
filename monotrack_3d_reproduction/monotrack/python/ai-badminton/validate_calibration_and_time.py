"""Independent calibration/time audit; original inputs and algorithms stay on disk unchanged.

New experiment methods are compiled from the current original method with explicit,
saved text diffs. Frozen-seed experiments are causal probes, not a replacement rally.
No learned models, annotation edits, or baseline overwrites.
"""
import argparse
import difflib
import hashlib
import inspect
import json
import linecache
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import scipy.optimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from diagnose_baseline_jumps import read_inputs, hashes, write_json, observe_loss
from ai_badminton.rally_reconstructor import RallyReconstructor
import ai_badminton.rally_reconstructor as original_module
from ai_badminton.court import read_court, court_points_to_corners_and_poles
from run_real_rally_time_alignment_ablation import (
    reconstruct_one_hit_time_aligned, rollout_original_order)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parent / 'data/TrackNetV2/real_rally_work/real_rally_001'
OUT = ROOT / 'diagnostics/real_rally_001_calibration_time_validation'
CACHE = ROOT / 'diagnostics/real_rally_001_baseline_jumps'


def project(P, xyz):
    xyz = np.atleast_2d(xyz)
    q = np.column_stack([xyz, np.ones(len(xyz))]) @ P.T
    return q[:, :2] / q[:, 2:]


def fit_projection(world, pixels):
    A, b = [], []
    for w, uv in zip(world, pixels):
        for j in range(2):
            a = np.zeros(11)
            a[4*j:4*j+4] = list(w)+[1]
            a[-3:] = -uv[j]*w
            A.append(a)
            b.append(uv[j])
    A = np.array(A)
    c, _, rank, singular = np.linalg.lstsq(A, np.array(b), rcond=None)
    return np.r_[c, 1].reshape(3, 4), int(rank), float(singular[0]/singular[-1])


def calibration(data, folder, out):
    raw = read_court(str(folder/'court.out'))
    corners, poles = court_points_to_corners_and_poles(raw)
    pixels = np.array(corners+poles)
    world = np.array(data['court3d'].boundary+data['court3d'].net_line_top)
    base = data['court3d'].camProj
    # Hypothesis ONLY: the four clicked corners are singles-baseline intersections.
    # Same pixels, same poles, same least-squares solver; only their world X changes.
    singles_world = world.copy()
    singles_world[:4, 0] = [.46, 5.64, .46, 5.64]
    candidate, _, _ = fit_projection(singles_world, pixels)
    np.savez(out/'calibration_candidates.npz', baseline_P=base, singles_hypothesis_P=candidate)
    # Approximate independent visual readings from frame 29, NOT training labels.
    # Coordinates picked on the original image before viewing candidate projections.
    # Nominal +/-4 px selection uncertainty; painted lines have finite width.
    holdout = [
        ('doubles_UL', 0, 0, 392, 255), ('doubles_UR', 6.1, 0, 911, 285),
        ('doubles_LL', 0, 13.4, 45, 660), ('doubles_LR', 6.1, 13.4, 818, 716),
        ('far_short_left', 0, 4.72, 300, 363), ('far_short_right', 6.1, 4.72, 886, 398),
        ('near_short_left', 0, 8.68, 201, 480), ('near_short_right', 6.1, 8.68, 858, 523),
        ('left_pole_base', 0, 6.7, 251, 414), ('right_pole_base', 6.1, 6.7, 873, 450),
        ('far_baseline_center', 3.05, 0, 650, 270),
        ('near_baseline_center', 3.05, 13.4, 426, 687)]
    hp = pd.DataFrame(holdout, columns=['feature', 'world_X', 'world_Y', 'pixel_X', 'pixel_Y'])
    hp['world_Z'] = 0.
    hp['frame'] = 29
    hp['nominal_pick_uncertainty_px'] = 4.
    hp.to_csv(out/'independent_visual_check_points.csv', index=False)
    cap = cv2.VideoCapture(str(folder/'video.mp4'))
    video_info=dict(frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                    fps=float(cap.get(cv2.CAP_PROP_FPS)),
                    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    assert (video_info['width'],video_info['height'])==(1280,720), 'Visual check points are for this 1280x720 rally only'
    assert abs(video_info['fps']-data['fps'])<1e-6
    index_checks={}
    for filename,column in [('trajectory.csv','Frame'),('hits.csv','frame'),
                            ('rally_player_bottom.csv','frame'),('rally_player_top.csv','frame')]:
        df=pd.read_csv(folder/filename)
        correct=(len(df)==video_info['frames'] and np.array_equal(df[column],np.arange(len(df))))
        assert correct, filename+' index mismatch'
        index_checks[filename]=dict(rows=len(df),zero_based_contiguous=bool(correct))
    write_json(out/'video_and_frame_index_audit.json',dict(video=video_info,files=index_checks))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 29)
    ok, im = cap.read()
    cap.release()
    assert ok
    summary, rows = {}, []
    for label, P, w in [('baseline', base, world), ('singles_hypothesis', candidate, singles_world)]:
        uv = project(P, hp[['world_X', 'world_Y', 'world_Z']].to_numpy())
        err = np.linalg.norm(uv-hp[['pixel_X','pixel_Y']].to_numpy(), axis=1)
        # Source convention (image-right X, near-side Y, up Z) is left-handed.
        # For conventional right-handed K[R|t] diagnostics ONLY, use Y'=-Y.
        # Do not mistake negative depths from an unreflected decomposition for
        # a reconstruction defect. This basis change never affects projection.
        reflection=np.diag([1.,-1.,1.,1.])
        K, R, center, *_ = cv2.decomposeProjectionMatrix(P@reflection)
        K = K/K[2,2]
        center_right = (center[:3]/center[3]).ravel()
        center = center_right*np.array([1.,-1.,1.])
        depth_grid=np.array([[x,y,z] for x in [0,6.1] for y in [0,13.4] for z in [0,6]])
        depths=(depth_grid*np.array([1.,-1.,1.])-center_right)@R[2]
        _, rank, condition = fit_projection(w, pixels)
        summary[label] = dict(P=P, K=K, rotation=R, camera_center=center,
            training_errors_px=np.linalg.norm(project(P, w)-pixels, axis=1),
            holdout_median_px=float(np.median(err)), holdout_p90_px=float(np.percentile(err,90)),
            holdout_max_px=float(err.max()), linear_rank=rank, raw_linear_condition=condition,
            focal_ratio=float(abs(K[0,0]/K[1,1])), skew=float(K[0,1]),
            rotation_det=float(np.linalg.det(R)),depth_volume_min=float(depths.min()),
            depth_volume_max=float(depths.max()),rotation_basis="right-handed: X'=X, Y'=-Y, Z'=Z",
            camera_center_basis="original MonoTrack coordinates")
        image = im.copy()
        lines = [([x,0,0],[x,13.4,0]) for x in [0,.46,5.64,6.1]]
        lines += [([0,y,0],[6.1,y,0]) for y in [0,.76,4.72,8.68,12.64,13.4]]
        lines += [([3.05,0,0],[3.05,4.72,0]),([3.05,8.68,0],[3.05,13.4,0])]
        lines += [([0,6.7,0],[0,6.7,1.55]),([6.1,6.7,0],[6.1,6.7,1.55]),
                  ([0,6.7,1.55],[6.1,6.7,1.55])]
        for a,b in lines:
            q = np.rint(project(P,[a,b])).astype(int)
            cv2.line(image,tuple(q[0]),tuple(q[1]),(0,220,255),2,cv2.LINE_AA)
        for i,(u,v) in enumerate(raw):
            cv2.circle(image,(int(u),int(v)),6,(255,0,255),2)
            cv2.putText(image,'raw'+str(i),(int(u)+8,int(v)-6),0,.48,(255,0,255),1,cv2.LINE_AA)
        for i,row in hp.iterrows():
            a = (int(row.pixel_X), int(row.pixel_Y))
            b = tuple(np.rint(uv[i]).astype(int))
            cv2.circle(image,a,5,(0,255,0),-1)
            cv2.line(image,a,b,(0,0,255),2)
            cv2.putText(image,str(i), (a[0]+5,a[1]+15),0,.4,(0,255,0),1)
            rows.append(dict(variant=label,feature=row.feature,observed_X=row.pixel_X,
                observed_Y=row.pixel_Y,projected_X=uv[i,0],projected_Y=uv[i,1],error_px=err[i]))
        cv2.rectangle(image,(0,0),(1280,65),(0,0,0),-1)
        cv2.putText(image,label+' | yellow=model, magenta=training, green=independent visual picks',
                    (12,25),0,.58,(255,255,255),1,cv2.LINE_AA)
        cv2.putText(image,'Holdout median/P90/max: {:.2f}/{:.2f}/{:.2f} px | picks ~ +/-4 px'.format(
            np.median(err),np.percentile(err,90),err.max()),(12,50),0,.58,(255,255,255),1,cv2.LINE_AA)
        cv2.imencode('.png',image)[1].tofile(str(out/('01_geometry_'+label+'.png')))
    pd.DataFrame(rows).to_csv(out/'heldout_calibration_errors.csv',index=False)
    # Scale diagnostic: where physically identified doubles corners land in current homography.
    summary['doubles_corners_in_current_normalized_court'] = {
        r.feature:data['court3d'].pixel_to_court([r.pixel_X,r.pixel_Y]) for _,r in hp.iloc[:4].iterrows()}
    # Noise sensitivity is NOT an accuracy estimate; pixels are perturbed only in memory.
    rng = np.random.RandomState(20261017)
    grid = np.array([[x,y,z] for x in [0,3.05,6.1] for y in [0,6.7,13.4] for z in [0,1.55,4]])
    sensitivity = []
    pole_noise=rng.uniform(-2,2,(100,2,2))
    for label,w,P in [('baseline',world,base),('singles_hypothesis',singles_world,candidate)]:
        shifts=[]
        for noise in pole_noise:
            perturbed = pixels.copy()
            perturbed[4:] += noise
            pp,_,_ = fit_projection(w,perturbed)
            shifts.extend(np.linalg.norm(project(pp,grid)-project(P,grid),axis=1))
        sensitivity.append(dict(variant=label,median_px=np.median(shifts),p90_px=np.percentile(shifts,90),max_px=max(shifts)))
    pd.DataFrame(sensitivity).to_csv(out/'pole_2px_sensitivity.csv',index=False)
    write_json(out/'calibration_audit.json',summary)
    print('Calibration holdout:',[(k,v['holdout_median_px']) for k,v in summary.items() if 'holdout_median_px' in v],flush=True)


def experimental_methods(out):
    original = textwrap.dedent(inspect.getsource(RallyReconstructor.reconstruct_one_hit))
    start = original.index('                q = camProj')
    stop = original.index('\n                tid += 1',start)
    block = original[start:stop]
    header = '            if t % substeps == 0:\n'
    assert original[start-len(header):start] == header
    # Only move the pixel sampling condition from t%30==0 to (t-1)%30==0.
    # x is not yet updated, hence the first sample is the true x(0).
    # The original tid advances at t%30==0; receiver drift remains there unchanged.
    replacement = '            if (t - 1) % substeps == 0:\n'+block+'\n\n            if t % substeps == 0:'
    B = original[:start-len(header)] + replacement + original[stop:]
    C = B.replace('np.linalg.norm(x[:2] - e2d)**pord',
                  'np.linalg.norm((x + dt * v)[:2] - e2d)**pord')
    result = {'A':RallyReconstructor.reconstruct_one_hit}
    for label, source in [('B_time_only',B),('C_time_plus_drift_step',C)]:
        (out/(label+'_source_diff.patch')).write_text(''.join(difflib.unified_diff(
            original.splitlines(True),source.splitlines(True),fromfile='original_method',tofile=label)),encoding='utf-8')
        namespace = dict(original_module.__dict__)
        filename='<isolated_'+label+'>'
        linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
        exec(compile(source,filename,'exec'),namespace)
        result[label] = namespace['reconstruct_one_hit']
    return result


def capture(method,model,rec,seed,fps,p=None):
    """Call original/derived method; intercept ONLY to log or evaluate without solving."""
    saved = {}
    solver = scipy.optimize.minimize
    def hook(fun,x0,**kw):
        saved.update(fun=fun,initial=np.array(x0),bounds=np.array(kw['bounds']),kwargs=kw)
        if p is None:
            res=solver(fun,x0,**kw)
        else:
            res=scipy.optimize.OptimizeResult(x=np.array(p),success=True,status=0,fun=fun(p),nit=0,message='probe only')
        saved['result']=res
        return res
    with patch('scipy.optimize.minimize',hook):
        full=method(model,np.array(rec['s2d']),np.array(rec['e2d']),[rec['start'],rec['end']],
                    seed,fps,30./fps)
    return np.array(full),saved


def minimum_tests(data, records, methods, out):
    model=RallyReconstructor(data['court3d'],data['poses'],data['trajectory'],data['hits'])
    checks=[]
    for r in records:
        p=np.array(r['parameters'])
        seed=None if r['s3d'] is None else np.array(r['s3d'])
        _,a=capture(methods['A'],model,r,seed,data['fps'],p)
        assert np.isclose(a['result'].fun,r['objective'],rtol=1e-10,atol=1e-9)
        _,b=capture(methods['B_time_only'],model,r,seed,data['fps'],p)
        _,c=capture(methods['C_time_plus_drift_step'],model,r,seed,data['fps'],p)
        bs,bt=observe_loss(b['fun'],p)
        samples,at=observe_loss(a['fun'],p)
        assert bt['drift_loss']==at['drift_loss'], 'B must retain the exact original receiver time'
        assert np.allclose(bs[0,1:],seed if seed is not None else p[:3])
        # Existing experimental implementation should match C, not strict B.
        captured={}
        def hook(fun,x0,**kw):
            captured['value']=fun(p)
            return scipy.optimize.OptimizeResult(x=p)
        with patch('scipy.optimize.minimize',hook):
            reconstruct_one_hit_time_aligned(data['court3d'],data['trajectory'],np.array(r['s2d']),
                np.array(r['e2d']),[r['start'],r['end']],seed,data['fps'],30./data['fps'])
        assert np.isclose(c['result'].fun,captured['value'],rtol=1e-10,atol=1e-8)
        checks.append(dict(shot=r['shot_index'],original_value=a['result'].fun,
            original_cache_delta=a['result'].fun-r['objective'],strict_time_value=b['result'].fun,
            old_variant_value=c['result'].fun,old_variant_equivalence_delta=c['result'].fun-captured['value'],
            original_receiver_term=(at['norm_scale']*at['drift_loss'])**(1/6),
            strict_receiver_term=(bt['norm_scale']*bt['drift_loss'])**(1/6)))
    pd.DataFrame(checks).to_csv(out/'minimum_objective_identity_tests.csv',index=False)
    times=[]
    measured=[]
    for fps in [25,30,60]:
        dt=(30./fps)/(fps*30)
        r=records[0];p=np.array(r['parameters']);N=r['end']-r['start']
        full,a=capture(methods['A'],model,r,None,fps,p)
        _,b=capture(methods['B_time_only'],model,r,None,fps,p)
        sa,_=observe_loss(a['fun'],p);sb,_=observe_loss(b['fun'],p)
        x=p[:3].copy();v=p[3:6].copy();high=[x.copy()]
        for _ in range(30*N):
            v+=dt*(np.array([0.,0.,-9.8])-p[6]*np.linalg.norm(v)*v)
            x+=dt*v
            high.append(x.copy())
        high=np.array(high)
        mismatch=[np.max(np.abs(sa[:,1:]-high[29::30])),
                  np.max(np.abs(sb[:,1:]-high[::30][:-1])),np.max(np.abs(full-high[::30]))]
        assert max(mismatch)<1e-10
        measured.append(dict(fps=fps,original_sample_max_delta=mismatch[0],
            strict_time_sample_max_delta=mismatch[1],export_sample_max_delta=mismatch[2],
            original_first_substep=29,strict_first_substep=0,export_first_substep=0))
        for k in [0,1,2]:
            times.append(dict(fps=fps,observation_offset=k,video_time=k/fps,
                exported_physical_time=30*k*dt,original_loss_physical_time=(30*k+29)*dt,
                time_only_physical_time=30*k*dt,physical_seconds_per_video_second=30./fps))
    pd.DataFrame(times).to_csv(out/'time_index_probe.csv',index=False)
    pd.DataFrame(measured).to_csv(out/'measured_sampling_identity.csv',index=False)
    print('Minimum tests PASSED: all 15 original objectives identical; strict B drift unchanged; existing B equals C.',flush=True)


def run_experiment(label,method,model,records,fps,sequential,out):
    seed=None
    arrays={}
    results=[]
    for r in records:
        if not sequential:
            seed=None if r['s3d'] is None else np.array(r['s3d'])
        incoming=None if seed is None else seed.copy()
        full,info=capture(method,model,r,seed,fps)
        # Frozen controls must retain exact baseline init, bounds, options.
        if not sequential:
            assert np.array_equal(info['initial'],np.array(r['initial']))
            assert np.array_equal(info['bounds'],np.array(r['bounds']))
        res=info['result']
        obs=np.array([model.trajectory.X[r['end']],model.trajectory.Y[r['end']]])
        gate=float(np.linalg.norm(model.court3d.project_uv(full[-1])-obs))
        seed=full[-1] if gate<40 else None
        results.append(dict(shot_index=r['shot_index'],start=r['start'],end=r['end'],
            s3d=incoming,initial=info['initial'],bounds=info['bounds'],parameters=res.x,
            success=bool(res.success),status=int(res.status),message=str(res.message),
            objective=float(res.fun),gate_error_px=gate,carry_to_next=bool(gate<40)))
        arrays['shot_'+str(r['shot_index'])]=full
        print('{} shot {}: success={} gate={:.3f}'.format(label,r['shot_index'],res.success,gate),flush=True)
    np.savez_compressed(out/(label+'.npz'),**arrays)
    write_json(out/(label+'_optimizer.json'),results)
    return results,arrays


def metrics(label,arrays,records,data,out):
    rows,boundaries,shots=[],[],[]
    previous=None
    for r in records:
        idx=r['shot_index']
        full=arrays['shot_'+str(idx)]
        kept=full[:-1]
        if previous is not None:
            boundaries.append(dict(variant=label,frame=r['start'],adjacent_step_m=float(np.linalg.norm(kept[0]-previous[-2])),
                same_time_gap_m=float(np.linalg.norm(kept[0]-previous[-1]))))
        previous=full
        errors=[]
        for f,xyz in zip(range(r['start'],r['end']),kept):
            raw=data['raw_trajectory'].iloc[f]
            uv=data['court3d'].project_uv(xyz)
            valid=(raw.Visibility==1 and raw.X!=0 and raw.Y!=0 and np.isfinite([raw.X,raw.Y]).all())
            error=float(np.linalg.norm(uv-np.array([raw.X,raw.Y]))) if valid else np.nan
            errors.append(error)
            rows.append(dict(variant=label,frame=f,shot_index=idx,X=xyz[0],Y=xyz[1],Z=xyz[2],
                projected_X=uv[0],projected_Y=uv[1],valid_observation=valid,error_px=error))
        overflow=np.maximum.reduce([np.zeros(len(kept)),-kept[:,0],kept[:,0]-6.1,-kept[:,1],kept[:,1]-13.4])
        vals=np.array(errors)[np.isfinite(errors)]
        shots.append(dict(variant=label,shot=idx,start=r['start'],end=r['end'],observations=len(vals),
            mean_px=np.mean(vals),median_px=np.median(vals),p90_px=np.percentile(vals,90),max_px=np.max(vals),
            xy_out_frames=int(np.sum(overflow>1e-6)),max_xy_overflow_m=float(overflow.max()),
            negative_z_frames=int(np.sum(kept[:,2]<-1e-6)),min_z=float(kept[:,2].min()),max_z=float(kept[:,2].max()),
            crosses_net=bool(kept[:,1].min()<6.7-1e-6 and kept[:,1].max()>6.7+1e-6),
            nonfinite_values=int(np.sum(~np.isfinite(kept)))))
    frames=pd.DataFrame(rows); sh=pd.DataFrame(shots); bd=pd.DataFrame(boundaries)
    frames.to_csv(out/(label+'_frames.csv'),index=False)
    vals=frames.error_px.dropna().to_numpy()
    summary=dict(variant=label,frames=len(frames),observations=len(vals),mean_px=np.mean(vals),
        median_px=np.median(vals),p90_px=np.percentile(vals,90),max_px=np.max(vals),
        xy_out_shots=int(sum(sh.xy_out_frames>0)),xy_out_frames=int(sh.xy_out_frames.sum()),
        max_xy_overflow_m=sh.max_xy_overflow_m.max(),negative_z_shots=int(sum(sh.negative_z_frames>0)),
        negative_z_frames=int(sh.negative_z_frames.sum()),max_z=sh.max_z.max(),crossing_shots=int(sh.crosses_net.sum()),
        gap_median_m=bd.same_time_gap_m.median(),gap_p90_m=bd.same_time_gap_m.quantile(.9),
        gap_max_m=bd.same_time_gap_m.max(),gap_over_1m=int(sum(bd.same_time_gap_m>1)),
        adjacent_median_m=bd.adjacent_step_m.median(),adjacent_p90_m=bd.adjacent_step_m.quantile(.9),
        adjacent_max_m=bd.adjacent_step_m.max(),nonfinite_values=int(sh.nonfinite_values.sum()))
    return summary,sh,bd


def figures(summaries,shots,boundaries,out):
    colors=['#264653','#e76f51','#2a9d8f','#e9c46a','#7b2cbf']
    names=list(summaries.variant)
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for c,name in zip(colors,names):
        sh=shots[shots.variant==name]; bd=boundaries[boundaries.variant==name]
        axes[0,0].plot(sh.shot,sh.mean_px,'o-',label=name,color=c)
        axes[0,1].plot(sh.shot,sh.p90_px,'o-',color=c)
        axes[1,0].plot(bd.frame,bd.same_time_gap_m,'o-',color=c)
        axes[1,1].plot(sh.shot,sh.max_xy_overflow_m,'o-',color=c)
    for ax,title in zip(axes.flat,['Mean reprojection (px)','P90 reprojection (px)',
                                 'Same-time boundary gap (m)','Max ground-boundary overshoot (m)']):
        ax.set_title(title);ax.grid(alpha=.25)
    axes[1,0].set_xlabel('Hit frame');axes[1,1].set_xlabel('Shot')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=9)
    fig.suptitle('Multiple metrics: a smaller pixel residual does not prove physical correctness')
    fig.tight_layout(rect=(0,.09,1,.96));fig.savefig(out/'02_multimetric_controls.png',dpi=170);plt.close(fig)
    keep=['A_saved_baseline','T_saved_time_aligned']
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for c,name in zip(colors,keep):
        sh=shots[shots.variant==name]; bd=boundaries[boundaries.variant==name]
        axes[0].plot(sh.shot,sh.mean_px,'o-',label=name,color=c)
        axes[1].plot(bd.frame,bd.same_time_gap_m,'o-',label=name,color=c)
    axes[0].set(xlabel='Shot',ylabel='Mean reprojection (px)');axes[1].set(xlabel='Hit frame',ylabel='Same-time gap (m)')
    for ax in axes:ax.grid(alpha=.3);ax.legend(fontsize=9)
    fig.tight_layout();fig.savefig(out/'03_saved_A_vs_T.png',dpi=180);plt.close(fig)


def md_table(df):
    def fmt(v):
        if isinstance(v,(float,np.floating)):
            return '{:.3f}'.format(v)
        return str(v)
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |',
                      '| '+' | '.join(['---']*len(df.columns))+' |']+
                     ['| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])


def write_report(sums,shots,bounds,out):
    aliases={'A_saved_baseline':'A 原始基线','T_saved_time_aligned':'T 已有时间变体',
             'B_frozen_time_only':'B 固定入段初值/仅时间',
             'C_frozen_time_plus_drift':'C 固定初值/时间+子步',
             'B_sequential_time_only':'B-seq 顺序/仅时间'}
    display=sums.copy();display['variant']=display.variant.map(aliases)
    primary=md_table(display[['variant','mean_px','median_px','p90_px','max_px','optimizer_successes']])
    physics=md_table(display[['variant','xy_out_shots','xy_out_frames','max_xy_overflow_m',
        'negative_z_shots','negative_z_frames','crossing_shots','max_z']])
    seams=md_table(display[['variant','gap_median_m','gap_p90_m','gap_max_m','gap_over_1m',
        'adjacent_median_m','adjacent_p90_m','adjacent_max_m']])
    per=shots.pivot(index='shot',columns='variant',values='mean_px').reset_index()
    per=per[['shot','A_saved_baseline','T_saved_time_aligned','B_frozen_time_only',
             'C_frozen_time_plus_drift','B_sequential_time_only']]
    per.columns=['shot','A mean px','T mean px','B-frozen mean px','C-frozen mean px','B-seq mean px']
    a=shots[shots.variant=='A_saved_baseline'].set_index('shot')
    t=shots[shots.variant=='T_saved_time_aligned'].set_index('shot')
    per['T vs A']=np.where(t.mean_px.to_numpy()<a.mean_px.to_numpy(),'改善','恶化')
    boundary=bounds[bounds.variant.isin(['A_saved_baseline','T_saved_time_aligned'])].pivot(
        index='frame',columns='variant',values=['adjacent_step_m','same_time_gap_m'])
    boundary.columns=['A 相邻帧 m','T 相邻帧 m','A 同时刻 m','T 同时刻 m']
    cal=json.loads((out/'calibration_audit.json').read_text(encoding='utf-8'))
    cal_rows=[]
    for name in ['baseline','singles_hypothesis']:
        d=cal[name]
        cal_rows.append(dict(候选=name,训练六点最大px=max(d['training_errors_px']),
            独立点中位数px=d['holdout_median_px'],独立点P90px=d['holdout_p90_px'],独立点最大px=d['holdout_max_px'],
            fx_fy=d['focal_ratio'],skew_px=d['skew']))
    source='../../python/ai-badminton/src/ai_badminton/'
    report=f'''# MonoTrack 相机标定与时间对齐独立验证

日期：2026-10-17。对象：real_rally_001，正式 `baseline_aligned`，以及已保存的 `time_aligned`。

## 结论先行

1. **四角排列正确不等于物理点选对。当前四角实际贴着单打边线，代码却将其解释为宽 6.1 m 的双打外框。** 未参与拟合的双打角、发球线交点、网柱底部提供了独立反证；并非依赖六点自投影或脚点是否在场内。
2. **原始重投影 loss 的采样确实比对应输出帧晚 29 个积分子步。** 在本视频 30 fps 下为 0.9667 帧，即 32.222 ms。这是段内状态采样问题，不是 `baseline_aligned.csv` 的 frame 列整体错位。
3. **已有 time_aligned 还将 receiver prior 后移了一个子步，并通过顺序传递端点改变后段初值。** 新增严格实验把两者分开；子步差异影响很小，初值传播和已有起点实现错误影响很大。
4. **不能宣布时间修正使真实三维结果更准确。** 已有 T 中位像素误差下降，但 P90、最大误差、同一击球时刻的段间间隙、越界和负高度都恶化。没有三维 GT，本文所有米制量都是模型坐标下的位移/越界，不是三维真值误差。

所有原始源码、court/hit/pose/trajectory、正式基线及已有变体均未改写。新的实验与候选矩阵只存放在本目录。SHA256 检查见 `provenance.json` 和 `provenance_cached.json`。

## 1. 六点、尺寸、坐标与相机

实际读取链：`pipeline_clean.py:305–319` → `read_court()` → `court_points_to_corners_and_poles()` → `Court3D`。CSV/文件名本身不决定坐标语义，最终由矩阵拟合的三维对应点决定。

| raw 点 | 当前像素 | 当前图像身份 | 源码赋予的世界坐标 (m) |
|---|---|---|---|
| pts[0] | (105,663) | 近端左侧单打线 × 底线 | (0,13.4,0) |
| pts[1] | (431,257) | 远端左侧单打线 × 底线 | (0,0,0) |
| pts[2] | (870,283) | 远端右侧单打线 × 底线 | (6.1,0,0) |
| pts[3] | (758,709) | 近端右侧单打线 × 底线 | (6.1,13.4,0) |
| pts[4] | (254,265) | 图像左网柱顶部 | (0,6.7,1.55) |
| pts[5] | (880,302) | 图像右网柱顶部 | (6.1,6.7,1.55) |

`court.py:187–191` 将 raw 四点变为 `[pts1,pts2,pts0,pts3] = [UL,UR,LL,LR]`；`Court:44–47` 对应 normalized `(0,0),(1,0),(0,1),(1,1)`；`Court3D:23–28` 对应上述米制四角。外框连线应为 **0→1→3→2→0**。当前没有 permutation 错误，错误是把**内侧单打线**当成**外侧双打线**。

源码的长度单位：reconstructor 宽 6.1、长 13.4、网柱高 1.55、网面 y=6.7；C++ 场地模型中两条单打线 x=0.46 与 5.64，间距 5.18（`badminton-court-detection/TennisCourtModel.cpp:21–43`）。将 5.18 m 解释成 6.1 m，相当于地面横向尺度约放大 **17.76%**。C++ 长度 13.41、`Court.unnormalize_court_position()` 也用 13.41，但重建实际手动乘 13.4；1 cm 的长度差异不是此次数米跳变的主因。`Court.sr/lr` 的英尺近似内线比例与精确米制线位也有毫米至厘米级差别。

世界 X 从图像左场边到右场边，Y 从远端到近端，Z 向上；hit=1 的 bottom 在高 Y 半场，hit=2 的 top 在低 Y 半场。图像 u 向右、v 向下，原始分辨率 1280×720。二维 homography 返回 normalized ground XY，必须乘 `[6.1,13.4]`。不能把像素 v 直接当世界 Y，不能将 3D 显示相机翻转当成坐标修复。

投影约定：`Court3D:30–51` 用 12 个线性方程最小二乘拟合 11 个自由参数，固定 `P[2,3]=1`；`project_uv:56–58` 是 `q=P@[X,Y,Z,1]`，`uv=q[:2]/q[2]`。没有独立相机内参、畸变参数、零 skew 或等焦距约束；也不是 OpenCV 相机外参的直接输入。P 是齐次矩阵，整体符号不改变投影。

K/R 诊断需要处理手性：本场景原世界轴的约定与常用右手相机分解不同；仅为解释分解结果使用 `X'=X,Y'=-Y,Z'=Z`，没有改变任何投影。JSON 中 rotation 属于这个右手坐标系，camera_center 已转回原 MonoTrack 坐标。两候选在所测地面至 6 m 体积内都具有有限、正的右手相机深度；不能因未经处理的分解出现负号，就认定点在真实相机背后。

## 2. 不使用训练点作物理真值：独立几何实验

在原视频 frame 29 上，先按可见线条读出 12 个未参与六点拟合的特征：4 个双打外角、4 个短发球线与外侧边线交点、2 个网柱底部、2 个底线中心。坐标在 `independent_visual_check_points.csv` 中公开。它们是**约 ±4 px 的视觉近似读数，不是精密测量或新的真实数据标签**；画线宽度、遮挡及旧角点误差仍会影响结果。

对照只改变原四角的世界 X 身份：baseline 为 0/6.1，候选为 0.46/5.64。六个像素点、网柱高度/位置、拟合方法完全相同。候选没有使用这 12 个核验点进行拟合，也没有重建轨迹或调整球/脚/hit 标签。

{md_table(pd.DataFrame(cal_rows))}

当前四个真实双打外角在旧 homography 下约为 `u=-0.09` 或 `u=1.09`、`v≈0/1`，符合把内框扩大到单位正方形的预期。旧标定甚至将两根“竖直网柱”的地面底部投到离真实底部约 48–50 px 处；候选降到约 4.47/6.33 px。

![原标定：网柱倾斜、外侧边线落在单打线上](01_geometry_baseline.png)

![只改变角点物理身份的候选：黄线与独立场线更吻合](01_geometry_singles_hypothesis.png)

黄线为模型，紫点为原六点，绿点为独立视觉读数，红线是预测与独立读数的差。候选具有更合理的 `fx/fy≈1.003`；旧值约 1.685，且旧主点约 `(567,1097)` 落在 720 高图像之外。**这些内参迹象只是辅证**：未知裁切、缩放和镜头参数时，不能仅凭焦距比或主点位置定罪。两者六点训练误差都不足 0.1 px，更直接说明训练自洽无力区分错误尺度。

还用相同的 100 组网柱像素 ±2 px 扰动做灵敏度测试，角点固定；结果见 `pole_2px_sensitivity.csv`。这是候选投影的敏感性，不是实际相机精度。独立核验特征都在地面，两个已知高度点同时用于训练，**尚无独立的离地高度测量**，因此还不能认定候选已经获得准确三维标定。

## 3. 时间与分段：最小可复现证据

`Trajectory:6–23` 按 CSV 行读 X/Y，Time 不参与积分，Frame 列不参与数组索引；X=0 或 Y=0 的整行先变 NaN，再线性插值、前后填充。`reconstruct:185` 通过 `enumerate(hits.hit)` 取帧号，也不是读取 frame 列。现有 517 行已按 0..516 对齐，fps.txt 和视频均为 30 fps。

`reconstruct:186–187` 即使 `recon_first=False` 也会加入虚拟 frame 0，最终 `:205–206` 把前 29 行覆盖为 -1。真正 15 段覆盖 29..452，424 行；原始完整返回 453 行，row i 对应 video frame i。`baseline_aligned` 的“aligned”仅指正确取出这段，不是修正 loss 时间。末端 hit=453 用于结束/门限，`traj[:-1]` 不导出该帧。

定义 N=end-start，`dt=fr_adjust/(fps*30)`，`fr_adjust=30/fps`：

- 积分为先 `v += dt*(g-C*||v||*v)`，后 `x += dt*v`，g=(0,0,-9.8)。
- `get_trajectory:113–118` 保存第 k 帧时的位置已更新 **30k** 次，frame 0 保存的就是 p[:3]。
- 原 `f:135–159` 在 t=30,60,… 时先更新速度，尚未更新本步位置就投影，因此 observation[start+k] 对应已更新 **30k+29** 次的位置。
- 本视频 dt=1/900 s，偏移 29/900=0.032222 s，约 **0.9667 帧**。
- 原接球 prior 在第 **30N−1** 次位置更新后评价；已有 T 在 **30N** 次评价。额外差异是 1/900 s，并非完整一帧。

最小测试实际截获原始闭包并读取采样 XYZ，分别在 25/30/60 fps 与逐子步 Euler 状态逐项比较；三种 fps 的原采样、严格 B 采样、导出采样最大差均为 0，见 `measured_sampling_identity.csv`。15 段原 objective 与此前原始源码重放缓存数值一致；严格 B 的 drift_loss 与 A **逐值相等**；新 C 与现有 T 的 objective 数值相等，见 `minimum_objective_identity_tests.csv`。

另有非 30 fps 的潜在时间尺度问题：每个视频帧模拟时长是 `30/fps²`，而不是 `1/fps`；25 fps 时每视频秒模拟 1.2 s，60 fps 时为 0.5 s。当前 30 fps 不受这项影响，不能拿它解释本 rally 的差异。

## 4. 实验设计与纪律

- **A**：读取已保存原始基线，完整端点取自此前原始函数的精确重放缓存；缓存与当前输入及源码 hash 一致。
- **T**：读取已有 time_aligned；根据其优化参数只做原积分 rollout，核对全部 424 行与已保存 CSV 一致，不重新优化 T。
- **B-frozen**：15 段各自固定 A 的入段 s3d、initial guess、bounds；只将像素采样条件由 `t%30==0` 改为 `(t−1)%30==0`。drift 仍在原始时刻。原函数文本变更见 `B_time_only_source_diff.patch`。
- **C-frozen**：在相同固定输入上，除 B 外仅把 drift 的 x 改为 x+dt*v，等价于已有 T 的子步选择。**这里 C 的命名与历史 synthetic 的 start-prior C 无关；本次任何实验都没有 start prior。**
- **B-seq**：从首个真实 shot 的 s3d=None 开始，严格 B 顺序传递端点，并保留原 40 px 门限。用于检验固定初值结果能否推广成完整顺序运行。

新增 45 次 SLSQP 调用，全部保留原 solver、默认 options、bounds、物理参数初始化、loss 权重、接球 prior、插值 observations；全部返回 success=True。没有调参。A/T 的 30 个历史结果也均报告 success，但这不代表物理合理。

重要限制：B/C frozen 是**分段因果对照集合**，后段仍接收 A 的端点，不接收实验前段的端点；因此其拼接间隙仍公开报告，但不能把它们当成一个已实施连续传递的修复版 rally。完整顺序结论应看 A、T、B-seq。

## 5. 多指标结果

像素误差只统计原始 `Visibility=1` 且 X/Y 非零且有限的观测，五组使用相同 **393 帧**；全部 424 个三维输出帧参与越界统计。没有把插值得到的球位置当成观测真值。median/P90 为逐帧欧氏像素误差的分位数，不是段均值的分位数；原优化 objective 本身是 L6 聚合，二者不能直接混称。

{primary}

XY 越界定义为超出 `[0,6.1]×[0,13.4]` 大于 1e−6 m；负 Z 同样用 1e−6 容差，不裁剪。越界幅度为四边中最大外超量。以下只统计导出的 424 帧；不把省略的终端帧混入数量。

{physics}

`crossing_shots` 仅表示离散轨迹在 y=6.7 两侧均有点，**不保证在 1.55 m 以上过网**。世界坐标/尺寸本身尚有上述标定问题，表中的米制值不能当物理真值精度。

击球边界分别报告：同一时刻间隙 `||next_start(h)-previous_endpoint(h)||` 与相邻已导出帧步长 `||next(h)-previous(h−1)||`。后者包含正常一帧飞行，不能全部叫作断裂。

{seams}

所有组 NaN/inf 数量均为 0。尽管 T 的中位数 17.978→12.390 px，P90 却 94.250→142.681 px，最大值 202.469→394.774 px；同一时刻最大间隙 8.575→9.911 m，越界帧 40→63，负高度帧 4→9。**中位数改善没有抵消这些恶化。**

固定初值 B 相比 A 均值稍降，但仍有尾部、越界和负高度恶化；因此并非所有问题都能归咎于初值连锁。C 与 B 的均值差约 0.009 px，已有 T 与 B-seq 只差约 0.016 px，接球 prior 的一个子步不是此次恶化主因。

![五组多指标比较](02_multimetric_controls.png)

## 6. 为什么有的段改善、有的段恶化

T 相对 A：10 段 mean 改善、5 段恶化（3、7、9、11、12）。下面同时给固定初值对照，避免将所有变化都解释成“时间修正的直接作用”。

{md_table(per)}

直接机制在 `rally_reconstructor.py:86–88,98–101,122–124,107–108,197–202`：有 s3d 时 loss 使用固定 s3d，p[:3] 被忽略；但输出 get_trajectory 仍从优化向量 p[:3] 起步。若入段 s3d 越过下一段 bounds，SLSQP 会把 p[:3] 压到边界，loss 与导出的轨迹就出现常量平移。原代码既没有对两段端点施加一致的连续性约束，也没有检查这种起点不一致。

逐段解读：

- **shot 0**：无继承初值，8.314→1.936 px，固定初值 B 也是 1.935；最清楚的直接时间采样收益。
- **shot 1**：像素 mean 改善，但末端门限 A=33.745 px，T=40.194 px。从 `<40` 变为不满足，**shot 2 的入段由继承变为重置**，不能再声称它用的是完全相同的 initial guess。
- **shot 2**：A 31.760→T 21.475 px，固定初值 B 只有 30.532 px；大部分变化来自重置/传播路径。T 的离散轨迹甚至不横跨 net plane。门限改变与非凸优化足以让逐段结果不同。
- **shot 3 (112→130)**：仍有 loss/export 起点冲突。A 的 Y seed=−4.235，T=−3.968，输出 Y 被夹到 0。固定初值 B mean=160.622 px，顺序 T=151.753，比 A=146.776 还差；时间修正不会自动修复这个实现错误。
- **shot 4、5**：均改善；4 因前段门限失败而重新自由初始化，直接时间收益较清楚；5 还混合前段端点的微小变化。
- **shot 6**：mean 从 24.912 降至 13.147 px，但最大 XY 越界从 2.954 增至 8.044 m，还出现 3 帧负 Z。其末端 gate 仅 3.833 px，却有 `(−1.332,−8.322,−0.685)` 的世界位置。**像素吻合并不排除严重错误的深度/物理轨迹。**
- **shot 7 (224→242)**：继承上述异常末端；loss/export 起点差从 3.141 增至 8.465 m。固定 A 初值时 B mean=115.222，顺序传播后 T=242.375；对照明确指出很大的连锁放大。并非 1/30 子步本身造成 150 px 的恶化。
- **shot 8**：重新初始化，7.984→3.723 px，固定 B 也约 3.722，主要是直接收益。
- **shot 9**：A 30.234→T 33.703 px，但固定 B 降至 24.535。入段 seed 的负高度从 −0.021 变为 −0.134，起点不一致幅度从 0.121 增至 0.234 m；恶化主要与传播初值相关。
- **shot 10**：mean 改善，但 gate 52.828→57.988 px 均失败，下一段都重置。这也说明 gate 用的是省略的 hit 终端点，不等于本段 mean。
- **shot 11 (322→373)**：30.281→30.665 px，固定与顺序几乎一致，故不是前段初值连锁造成。51 个拟合观测中有 21 个原始缺失/零坐标而被插值，包含一段长缺失；Y 速度落在边界、轨迹未跨网且有负 Z。观测不足、单目歧义和失效的越界惩罚是候选原因；不能据此断言 hit 标签错误。
- **shot 12 (373→399)**：继承 shot 11 异常终点，起点差从 5.792 增至 6.558 m。A 117.885，固定 B 127.026，顺序 T 142.557：直接差异和传播均有贡献。
- **shot 13、14**：均改善；13 被 gate 重置，固定 B 与 T 一致；14 的收益混有前段端点变化。

接球门限只是投影误差门限，没有场内、正高度或可行 bounds 检查。`f:155–157` 虽计算 out_loss，`:162` 返回时并没有加进去；优化成功也不能保证不越界。现有标定尺度错误会影响深度与先验，但本次没有在候选标定下重建，**不能把上述各段的差值定量归因于标定**。

完整内部边界：

{md_table(boundary.reset_index())}

## 7. 修复建议与验证顺序（未应用到正式基线）

1. 先确认单打/双打特征身份，以独立可见场线/网柱底部检验。可重新选双打外角，或明确使用单打角点的物理坐标；两者都应先写新标定文件，不覆盖 court.out。再用额外的离地控制点或独立相机信息检验高度与畸变，不能只看训练 residual。
2. 单独处理 loss 与导出使用不同起点的实现错误，确保 s3d 存在时两条路径一致，同时明确继承点不可行的策略。不得通过静默 clip 令结果看起来在场内。先保留原时间采样作独立对照，再与严格 time-only 做组合实验；本次没有实施该修复。
3. 时间修正应以状态更新次数定义，把 observation[start+k] 对应到输出第 k 个位置。receiver prior 应独立决定是否对应末端 hit 时刻；不要把该更改混入“仅像素时间修正”。非 30 fps 的 fr_adjust 问题另设实验，不混入当前 30 fps 比较。
4. 是否引入连续性约束、如何处理失败的 40 px 门限、是否启用/重设计越界惩罚，都属于额外算法改变，须单独实验。位置应在击球时连续，速度可以突变；不要靠强平滑掩盖跳变。
5. 对缺失观测长段单列质量标志并复核视频，不为降低指标改真实 hit/foot 标签。不把新候选/T 替代正式 A，直至所有指标与独立几何证据共同支持。

## 8. 文件与复现

新脚本：[validate_calibration_and_time.py](../../python/ai-badminton/validate_calibration_and_time.py)。从仓库根目录、monotrack 环境执行：

```powershell
python python/ai-badminton/validate_calibration_and_time.py --cached
```

上述命令复核/重新出图和报告，不再优化。去掉 `--cached` 才重新运行本报告的 45 个受控 shot 求解。运行前验证此前原 baseline 缓存对应的输入/source hash；不符合即退出。脚本依赖现有 `diagnostics/real_rally_001_baseline_jumps` 缓存，不能随意换成其他 rally 而沿用端点。

主要证据文件：

- `summary_all_metrics.csv`、`per_shot_all_metrics.csv`、`boundary_all_metrics.csv`：整体、15 段及 14 内部边界的完整指标。
- `seed_chain_all_variants.csv`：每段继承初值、gate、loss/export 起点差。
- `calibration_audit.json`、`calibration_candidates.npz`：原矩阵与独立候选矩阵；候选不是新正式标定。
- `independent_visual_check_points.csv`、`heldout_calibration_errors.csv`、`pole_2px_sensitivity.csv`：独立地面核验、误差及灵敏度。
- `minimum_objective_identity_tests.csv`、`measured_sampling_identity.csv`、`time_index_probe.csv`：原闭包等价性和时间索引最小测试。
- `B_time_only_source_diff.patch`、`C_time_plus_drift_step_source_diff.patch`：仅在内存中编译实验方法的明确差异，未写原始模块。
- `*_optimizer.json`、`*.npz`、`*_frames.csv`：实验优化参数、完整含末端轨迹及逐帧结果。A/T frames 为诊断副本，原文件未覆盖。
- `01_geometry_*.png`：物理特征身份检查；`02_multimetric_controls.png`：全部控制组；`03_saved_A_vs_T.png`：已有 A/T 简化对比。均可用于组会图示，但图中的量不应称为 3D GT error。

核心源码：[rally_reconstructor.py]({source}rally_reconstructor.py)、[court.py]({source}court.py)、[trajectory.py]({source}trajectory.py)、[pipeline_clean.py]({source}pipeline_clean.py)。上述行号以本次 hash 对应文件为准。
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--cached',action='store_true',help='Reuse this script\'s experiment outputs; no optimization')
    args=parser.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    before=hashes(args.data)
    for name in ['court.py','pose.py','trajectory.py','pipeline_clean.py']:
        path=Path(inspect.getfile(RallyReconstructor)).parent/name
        before[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ['reconstructed_3d_time_aligned.csv','optimizer_diagnostics_time_aligned.csv']:
        path=args.data/name;before[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    previous=json.loads((CACHE/'provenance_replay.json').read_text(encoding='utf-8'))['input_and_source_hashes']
    assert all(before[k]==v for k,v in previous.items()), 'Prior baseline cache does not match current inputs'
    data=read_inputs(args.data)
    records=json.loads((CACHE/'original_replay_trace.json').read_text(encoding='utf-8'))[1:]
    calibration(data,args.data,out)
    methods=experimental_methods(out)
    minimum_tests(data,records,methods,out)
    model=RallyReconstructor(data['court3d'],data['poses'],data['trajectory'],data['hits'])
    npz=np.load(CACHE/'original_replay_trace.npz')
    variants={'A_saved_baseline':{'shot_'+str(i):npz['trajectory_'+str(i+1)] for i in range(15)}}
    saved_A=pd.read_csv(args.data/'reconstructed_3d_baseline_aligned.csv').set_index('frame')
    for i,r in enumerate(records):
        assert np.allclose(variants['A_saved_baseline']['shot_'+str(i)][:-1],
            saved_A.loc[r['start']:r['end']-1,['X','Y','Z']].to_numpy(),rtol=1e-8,atol=1e-8)
    optimizer_records={'A_saved_baseline':records}
    opt=pd.read_csv(args.data/'optimizer_diagnostics_time_aligned.csv')
    existing=pd.read_csv(args.data/'reconstructed_3d_time_aligned.csv')
    variants['T_saved_time_aligned']={}
    optimizer_records['T_saved_time_aligned']=[]
    seed=None
    for i,r in enumerate(records):
        p=opt.iloc[i][['x0','y0','z0','vx0','vy0','vz0','drag']].to_numpy(dtype=float)
        full=rollout_original_order(p,r['end']-r['start'],data['fps'],30./data['fps'])
        kept=existing[existing.shot_index==i][['X','Y','Z']].to_numpy()
        assert np.allclose(full[:-1],kept,atol=1e-8,rtol=1e-8), 'Saved time variant replay mismatch'
        variants['T_saved_time_aligned']['shot_'+str(i)]=full
        obs=np.array([data['trajectory'].X[r['end']],data['trajectory'].Y[r['end']]])
        gate=float(np.linalg.norm(data['court3d'].project_uv(full[-1])-obs))
        optimizer_records['T_saved_time_aligned'].append(dict(shot_index=i,start=r['start'],end=r['end'],
            s3d=None if seed is None else seed.copy(),parameters=p,success=bool(opt.iloc[i]['success']),
            gate_error_px=gate,carry_to_next=bool(gate<40)))
        seed=full[-1] if gate<40 else None
    configs=[('B_frozen_time_only','B_time_only',False),
             ('C_frozen_time_plus_drift','C_time_plus_drift_step',False),
             ('B_sequential_time_only','B_time_only',True)]
    for label,method,sequential in configs:
        if args.cached:
            variants[label]=dict(np.load(out/(label+'.npz')))
            optimizer_records[label]=json.loads((out/(label+'_optimizer.json')).read_text(encoding='utf-8'))
        else:
            optimizer_records[label],variants[label]=run_experiment(label,methods[method],model,records,data['fps'],sequential,out)
    sums,shots,bounds=[],[],[]
    for label,arrays in variants.items():
        s,h,b=metrics(label,arrays,records,data,out)
        s['optimizer_successes']=sum(r['success'] for r in optimizer_records[label])
        s['optimizer_failures']=15-s['optimizer_successes']
        sums.append(s);shots.append(h);bounds.append(b)
    sums=pd.DataFrame(sums);shots=pd.concat(shots);bounds=pd.concat(bounds)
    sums.to_csv(out/'summary_all_metrics.csv',index=False)
    shots.to_csv(out/'per_shot_all_metrics.csv',index=False)
    bounds.to_csv(out/'boundary_all_metrics.csv',index=False)
    seed_rows=[]
    for label,recs in optimizer_records.items():
        for r in recs:
            i=r['shot_index'];p=np.array(r['parameters'])
            inherited=r['s3d'] is not None
            incoming=np.array(r['s3d']) if inherited else np.full(3,np.nan)
            shift=np.linalg.norm(p[:3]-incoming) if inherited else 0.
            seed_rows.append(dict(variant=label,shot=i,start=r['start'],end=r['end'],
                inherited=inherited,incoming_X=incoming[0],incoming_Y=incoming[1],incoming_Z=incoming[2],
                fitted_X=p[0],fitted_Y=p[1],fitted_Z=p[2],loss_export_origin_shift_m=shift,
                gate_error_px=r['gate_error_px'],carry_to_next=r['carry_to_next']))
    pd.DataFrame(seed_rows).to_csv(out/'seed_chain_all_variants.csv',index=False)
    figures(sums,shots,bounds,out)
    write_report(sums,shots,bounds,out)
    after={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in before}
    assert before==after,'Protected file changed during audit'
    write_json(out/('provenance_cached.json' if args.cached else 'provenance.json'),dict(input_hashes=before,protected_files_unchanged=True,
        fps=data['fps'],new_optimizations=0 if args.cached else 45,
        python_version=sys.version,numpy_version=np.__version__,scipy_version=scipy.__version__,
        diagnostic_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        frozen_experiments_are_not_sequential_reconstruction=True,
        baseline_cache_verified=True,existing_time_variant_rollout_verified=True))
    print(sums.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
