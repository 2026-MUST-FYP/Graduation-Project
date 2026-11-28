"""Read-only source instrumentation of the original public MonoTrack baseline.

No model/label edits. Probe original nested functions before optimization, then
replay the unmodified reconstruct() once, forwarding all SLSQP arguments intact.
All new artifacts go to a separate workspace diagnostics folder.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_real_rally_reconstruction import read_inputs
from ai_badminton.rally_reconstructor import RallyReconstructor
from ai_badminton.pose import Pose

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT.parent / 'data/TrackNetV2/real_rally_work/real_rally_001'
DEFAULT_OUT = ROOT / 'diagnostics/real_rally_001_baseline_jumps'
BAD = [112, 130, 224, 242, 322, 373, 399]


def serial(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=serial), encoding='utf-8')


def hashes(data_dir):
    names = ['court.out', 'trajectory.csv', 'hits.csv', 'rally_player_bottom.csv',
             'rally_player_top.csv', 'fps.txt', 'reconstructed_3d_baseline_aligned.csv']
    files = [data_dir / n for n in names]
    files += [Path(inspect.getfile(RallyReconstructor))]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def get_foot(data, frame, player):
    pose = Pose()
    pose.init_from_kparray(data['poses'][player - 1].iloc[frame].tolist())
    base = pose.get_base()
    xy = data['court3d'].pixel_to_court(base) * np.array([6.1, 13.4])
    return base, xy


def audit_inputs(data, folder, out):
    rows = []
    raw = data['raw_trajectory']
    for h, player in enumerate(data['hits'].hit):
        if player <= 0:
            continue
        base, xy = get_foot(data, h, int(player))
        pose_raw = pd.read_csv(folder / ('rally_player_bottom.csv' if player == 1 else 'rally_player_top.csv'))
        ankle = pose_raw.loc[h, ['left_ankle_x', 'left_ankle_y', 'right_ankle_x', 'right_ankle_y']].to_numpy(dtype=float)
        obs = raw.iloc[h]
        rows.append(dict(frame=h, player=int(player), foot_pixel_x=base[0], foot_pixel_y=base[1],
                         foot_X=xy[0], foot_Y=xy[1], in_court=bool(0 <= xy[0] <= 6.1 and 0 <= xy[1] <= 13.4),
                         expected_half=bool((xy[1] >= 6.7) if player == 1 else (xy[1] <= 6.7)),
                         ankle_raw_present=bool(np.isfinite(ankle).all() and np.all(ankle != 0)),
                         raw_visibility=int(obs.Visibility), raw_X=obs.X, raw_Y=obs.Y,
                         used_X=data['trajectory'].X[h], used_Y=data['trajectory'].Y[h]))
    pd.DataFrame(rows).to_csv(out / 'input_hit_audit.csv', index=False)
    for name, col in [('trajectory.csv', 'Frame'), ('hits.csv', 'frame'),
                      ('rally_player_bottom.csv', 'frame'), ('rally_player_top.csv', 'frame')]:
        df = pd.read_csv(folder / name)
        assert np.array_equal(df[col].to_numpy(), np.arange(len(raw))), name
    return rows


class ProbeDone(Exception):
    pass


def minimal_probe(data, saved, out):
    """One original shot method; intercept before solving, use its actual closures.

    Seed is saved frame 111, not the omitted previous endpoint at 112. This probe
    establishes the implementation contract bug only; exact seeds come from replay.
    """
    seed = saved.loc[111, ['X', 'Y', 'Z']].to_numpy(dtype=float)
    _, s = get_foot(data, 112, 2)
    _, e = get_foot(data, 130, 1)
    model = RallyReconstructor(data['court3d'], data['poses'], data['trajectory'], data['hits'])
    result = {}

    def intercept(fun, x0, **kwargs):
        rollout = inspect.currentframe().f_back.f_locals['get_trajectory']
        bounds = np.array(kwargs['bounds'])
        p = np.clip(x0, bounds[:, 0], bounds[:, 1])
        alt = p.copy()
        alt[:3] = bounds[:3].mean(axis=1)
        f1, f2 = fun(p), fun(alt)
        a, b = np.array(rollout(p)), np.array(rollout(alt))
        delta = alt[:3] - p[:3]
        result.update(seed_origin='saved frame 111, illustrative; NOT exact replay seed at 112',
                      seed=seed, initial=x0, clipped_parameters=p, alternate_parameters=alt,
                      f_clipped=f1, f_alternate=f2, objective_difference=abs(f1-f2),
                      output_start_a=a[0], output_start_b=b[0],
                      output_translation_m=float(np.linalg.norm(delta)),
                      translation_identity_max_abs=float(np.max(np.abs((b-a)-delta))),
                      original_nested_functions=True, optimizer_run=False)
        assert f1 == f2, 'Expected p[:3] independence with s3d'
        assert np.allclose(b-a, delta, atol=1e-10)
        assert not np.allclose(a[0], seed)
        raise ProbeDone()

    try:
        with patch('scipy.optimize.minimize', intercept):
            model.reconstruct_one_hit(s, e, [112, 130], seed, data['fps'], 30. / data['fps'])
    except ProbeDone:
        pass
    write_json(out / 'minimal_probe.json', result)
    print('MINIMAL PROBE:', json.dumps(result, default=serial), flush=True)


def observe_loss(fun, p):
    """Capture actual f() sample positions and final loss terms without copying f."""
    code = fun.__code__
    source, start = inspect.getsourcelines(fun)
    project_line = next(start+i for i, line in enumerate(source) if 'q = camProj' in line)
    samples, terms = [], {}

    def trace(frame, event, arg):
        if frame.f_code is code:
            loc = frame.f_locals
            if event == 'line' and frame.f_lineno == project_line:
                samples.append([int(loc['tid']), *loc['x'].copy()])
            if event == 'return':
                terms.update({k: float(loc[k]) for k in ['loss', 'drift_loss', 'out_loss', 'norm_scale']})
                terms['objective'] = float(arg)
            return trace
        return None

    old = sys.gettrace()
    try:
        sys.settrace(trace)
        fun(p)
    finally:
        sys.settrace(old)
    return np.array(samples), terms


def replay(data, saved, out):
    records, arrays = [], {}
    original_minimize = scipy.optimize.minimize
    active = {}

    def observe_optimizer(fun, x0, *args, **kwargs):
        local = inspect.currentframe().f_back.f_locals
        rollout = local['get_trajectory']
        seed = local['s3d']
        # Identical solver, starting vector, bounds and default options.
        res = original_minimize(fun, x0, *args, **kwargs)
        samples, terms = observe_loss(fun, res.x)
        terms['pixel_term'] = terms['loss'] ** (1./6)
        terms['receiver_term'] = (terms['norm_scale'] * terms['drift_loss']) ** (1./6)
        assert np.isclose(terms['objective'], terms['pixel_term'] + terms['receiver_term'])
        alt = res.x.copy()
        alt[:3] = np.array(kwargs['bounds'])[:3].mean(axis=1)
        active.update(initial=np.array(x0).copy(), bounds=kwargs['bounds'], parameters=res.x.copy(),
                      success=bool(res.success), status=int(res.status), message=str(res.message),
                      iterations=int(res.nit), objective=float(res.fun), terms=terms,
                      pxyz_perturb_objective_delta=float(fun(alt)-fun(res.x)),
                      method=kwargs.get('method'), explicit_options=kwargs.get('options'))
        idx = len(records)
        arrays[f'loss_samples_{idx}'] = samples
        if seed is not None:
            p_seed = res.x.copy()
            p_seed[:3] = seed
            seed_path = np.array(rollout(p_seed))
            output_path = np.array(rollout(res.x))
            shift = res.x[:3] - seed
            active['fixed_start_export_offset'] = shift
            active['constant_translation_residual'] = float(np.max(np.abs(output_path-seed_path-shift)))
        return res

    class ObservedOriginal(RallyReconstructor):
        def reconstruct_one_hit(self, s2d, e2d, T, s3d=None, fps=25, fr_adjust=30./25):
            active.clear()
            idx = len(records)
            traj = super().reconstruct_one_hit(s2d, e2d, T, s3d, fps, fr_adjust)
            pix = np.array([self.trajectory.X[T[1]], self.trajectory.Y[T[1]]])
            gate = float(np.linalg.norm(self.court3d.project_uv(traj[-1])-pix))
            row = dict(active)
            row.update(source_segment=idx, shot_index=idx-1, start=T[0], end=T[1],
                       s2d=s2d.copy(), e2d=e2d.copy(), s3d=None if s3d is None else s3d.copy(),
                       full_start=traj[0].copy(), full_endpoint=traj[-1].copy(),
                       kept_last=traj[-2].copy(), gate_error_px=gate,
                       carry_to_next=bool(gate < 40 and idx != 0))
            records.append(row)
            arrays[f'trajectory_{idx}'] = traj.copy()
            print('segment {} [{}..{}] seed={} success={} gate={:.3f}px'.format(
                idx, *T, s3d is not None, row['success'], gate), flush=True)
            return traj

    model = ObservedOriginal(data['court3d'], data['poses'], data['trajectory'], data['hits'])
    with patch('scipy.optimize.minimize', observe_optimizer):
        raw = model.reconstruct(data['fps'], recon_first=False)
    frames = saved.index.to_numpy(dtype=int)
    mismatch = np.linalg.norm(raw[frames]-saved[['X', 'Y', 'Z']].to_numpy(), axis=1)
    equality = dict(raw_shape=list(raw.shape), placeholders_0_28=bool(np.all(raw[:29] == -1)),
                    compared_frames=len(frames), max_xyz_distance=float(np.max(mismatch)),
                    mean_xyz_distance=float(np.mean(mismatch)),
                    matches_saved_baseline=bool(np.allclose(raw[frames], saved[['X','Y','Z']], rtol=1e-8, atol=1e-8)))
    arrays['raw'] = raw
    np.savez_compressed(out / 'original_replay_trace.npz', **arrays)
    write_json(out / 'original_replay_trace.json', records)
    write_json(out / 'baseline_replay_verification.json', equality)
    print('BASELINE VERIFICATION:', equality, flush=True)
    return records, arrays, equality


def summarize_boundaries(records, saved, out):
    rows = []
    for prev, curr in zip(records[1:-1], records[2:]):
        h = curr['start']
        endpoint = prev['full_endpoint']
        start = curr['full_start']
        old = prev['kept_last']
        b = np.array(curr['bounds'])[:3]
        lower, upper = b[:,0], b[:,1]
        fixed = curr['s3d'] is not None
        outside = bool(np.any(endpoint < lower-1e-9) or np.any(endpoint > upper+1e-9))
        mechanism = 'fixed_seed_clipped_output' if fixed and outside else ('gate_reset_free_start' if not fixed else 'continuous_fixed_seed')
        row = dict(hit_frame=h, previous_shot=prev['shot_index'], next_shot=curr['shot_index'],
                   saved_step_m=float(np.linalg.norm(saved.loc[h,['X','Y','Z']].to_numpy(dtype=float)-saved.loc[h-1,['X','Y','Z']].to_numpy(dtype=float))),
                   replay_step_m=float(np.linalg.norm(start-old)),
                   same_time_gap_m=float(np.linalg.norm(start-endpoint)),
                   previous_one_frame_motion_m=float(np.linalg.norm(endpoint-old)),
                   gate_px=prev['gate_error_px'], inherited_seed=fixed, seed_outside_next_bounds=outside,
                   mechanism=mechanism, next_optimizer_success=curr['success'], next_optimizer_status=curr['status'],
                   next_loss=curr['objective'], next_export_shift_m=float(np.linalg.norm(start-curr['s3d'])) if fixed else np.nan)
        for label, point in [('previous_kept',old),('previous_endpoint',endpoint),('next_start',start),('next_foot',curr['s2d'])]:
            for axis, value in zip('XYZ', point):
                row[label+'_'+axis] = float(value)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / 'boundary_causal_evidence.csv', index=False)
    optim = []
    for r in records:
        row = {k:r[k] for k in ['shot_index','start','end','success','status','message','iterations','objective','gate_error_px','carry_to_next']}
        row.update(r['terms'])
        row['fixed_seed'] = r['s3d'] is not None
        for k,v in zip(['x0','y0','z0','vx0','vy0','vz0','C'], r['parameters']):
            row[k] = float(v)
        optim.append(row)
    pd.DataFrame(optim).to_csv(out / 'optimizer_diagnostics_original.csv', index=False)
    return df


def figures(df, saved, records, arrays, data, out):
    fig, ax = plt.subplots(figsize=(13,5), constrained_layout=True)
    x = np.arange(len(df))
    ax.bar(x-.24, df.saved_step_m, width=.24, label='Saved h-1 to h displacement')
    ax.bar(x, df.same_time_gap_m, width=.24, label='Previous endpoint(h) to next start(h)')
    ax.bar(x+.24, df.previous_one_frame_motion_m, width=.24, label='Previous shot final one-frame motion')
    ax.set_xticks(x); ax.set_xticklabels(df.hit_frame)
    ax.set(xlabel='Hit frame h', ylabel='Distance (m)', title='Separate actual seam mismatch from one-frame motion')
    ax.legend(fontsize=9); ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'01_boundary_decomposition.png', dpi=220); plt.close(fig)

    fig, axes = plt.subplots(4,2,figsize=(14,13), constrained_layout=True)
    for ax,h in zip(axes.flat,BAD):
        prev = next(r for r in records if r['end']==h)
        curr = next(r for r in records if r['start']==h)
        left = arrays['trajectory_'+str(prev['source_segment'])]
        right = arrays['trajectory_'+str(curr['source_segment'])]
        lf = np.arange(prev['start'],prev['end']+1)
        rf = np.arange(curr['start'],curr['end']+1)
        for dim,color in [(1,'tab:blue'),(2,'tab:orange')]:
            m=lf>=h-4; n=rf<=h+4
            ax.plot(lf[m], left[m,dim], 'o-', color=color, label='XYZ'[dim]+' previous segment')
            ax.plot(rf[n], right[n,dim], 's--', color=color, label='XYZ'[dim]+' next segment')
            ax.plot([h,h],[left[-1,dim],right[0,dim]],':',color='red')
        d=df[df.hit_frame==h].iloc[0]
        ax.axvline(h,color='gray',alpha=.3)
        ax.set_title('h={}: seam {:.3f} m | {}'.format(h,d.same_time_gap_m,'seed retained' if d.inherited_seed else 'seed reset'))
        ax.set(xlabel='Video frame (two estimates at h)',ylabel='Y / Z (m)'); ax.grid(alpha=.2)
    axes.flat[-1].axis('off')
    handles,labels=axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles,labels,loc='center')
    fig.savefig(out/'02_seven_boundary_time_traces.png',dpi=200); plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(12,10),constrained_layout=True)
    for ax,shot in zip(axes,[3,7,12]):
        r=next(r for r in records if r['shot_index']==shot)
        samp=arrays['loss_samples_'+str(r['source_segment'])]
        export=arrays['trajectory_'+str(r['source_segment'])][:-1]
        a=np.array([data['court3d'].project_uv(p) for p in samp[:,1:]])
        b=np.array([data['court3d'].project_uv(p) for p in export])
        f=samp[:,0].astype(int)
        obs=np.array([[data['trajectory'].X[t],data['trajectory'].Y[t]] for t in f])
        ax.plot(f,np.linalg.norm(a-obs,axis=1),label='Actual loss samples vs optimizer observations')
        ax.plot(f,np.linalg.norm(b-obs,axis=1),label='Exported XYZ projection vs same observations')
        if r['s3d'] is not None:
            shift=np.array(r['full_start'])-np.array(r['s3d'])
            c=np.array([data['court3d'].project_uv(p-shift) for p in export])
            ax.plot(f,np.linalg.norm(c-obs,axis=1),'--',label='Diagnostic only: origin offset removed, no refit')
        ax.set(title='Original shot {} [{} -> {}], identical fitted parameters'.format(shot,r['start'],r['end']),xlabel='Video frame',ylabel='Euclidean pixel residual')
        ax.legend(); ax.grid(alpha=.2)
    fig.savefig(out/'03_loss_vs_export_projection.png',dpi=220); plt.close(fig)


def supplementary(data, folder, records, arrays, out):
    import cv2
    raw=data['raw_trajectory']
    used=np.column_stack([data['trajectory'].X,data['trajectory'].Y])
    raw_xy=raw[['X','Y']].to_numpy(dtype=float)
    valid=(raw.Visibility.to_numpy()==1) & np.isfinite(raw_xy).all(axis=1) & (raw_xy!=0).all(axis=1)
    audit=pd.DataFrame(dict(frame=np.arange(len(raw)), visibility=raw.Visibility,
                            raw_X=raw.X,raw_Y=raw.Y, valid_raw=valid,used_X=used[:,0],used_Y=used[:,1]))
    audit.to_csv(out/'observation_audit.csv',index=False)
    gaps=[]
    for f in np.flatnonzero(~valid):
        if gaps and f==gaps[-1][-1]+1:
            gaps[-1].append(int(f))
        else:
            gaps.append([int(f)])
    calibration=[]
    court=data['court3d']
    from ai_badminton.court import read_court, court_points_to_corners_and_poles
    corners,poles=court_points_to_corners_and_poles(read_court(str(folder/'court.out')))
    for xyz,pixel in zip(court.boundary+court.net_line_top,corners+poles):
        calibration.append(float(np.linalg.norm(court.project_uv(xyz)-pixel)))
    details=[]
    for r in records[1:]:
        sam=arrays['loss_samples_'+str(r['source_segment'])]
        expo=arrays['trajectory_'+str(r['source_segment'])][:-1]
        f=sam[:,0].astype(int)
        lossuv=np.array([court.project_uv(p) for p in sam[:,1:]])
        exportuv=np.array([court.project_uv(p) for p in expo])
        origin_mean, origin_gate = None, None
        if r['s3d'] is not None:
            # Diagnostic identity only: same fitted velocities/drag, same output
            # times, subtract the recorded constant origin discrepancy. No new
            # optimizer, corrected baseline or trajectory CSV is produced.
            shift=np.array(r['full_start'])-np.array(r['s3d'])
            origin_uv=np.array([court.project_uv(p-shift) for p in expo])
            origin_mean=float(np.linalg.norm(origin_uv-used[f],axis=1).mean())
            origin_gate=float(np.linalg.norm(court.project_uv(np.array(r['full_endpoint'])-shift)-used[r['end']]))
        details.append(dict(shot=r['shot_index'],start=r['start'],end=r['end'],
                            raw_valid=int(valid[f].sum()),used_interpolated=int((~valid[f]).sum()),
                            loss_sample_euclidean_mean_px=float(np.linalg.norm(lossuv-used[f],axis=1).mean()),
                            exported_euclidean_mean_same_used_px=float(np.linalg.norm(exportuv-used[f],axis=1).mean()),
                            diagnostic_only_same_params_loss_origin_mean_px=origin_mean,
                            diagnostic_only_same_params_loss_origin_gate_px=origin_gate))
    checks=[]
    for prev,r in zip(records[:-1],records[1:]):
        if r['s3d'] is None:
            assert not prev['carry_to_next']
        else:
            seed=np.array(r['s3d']); bounds=np.array(r['bounds'])[:3]
            residual=float(np.max(np.abs(np.clip(seed,bounds[:,0],bounds[:,1])-r['full_start'])))
            assert prev['carry_to_next']
            assert np.allclose(seed,prev['full_endpoint'])
            assert residual < 1e-8
            assert r['pxyz_perturb_objective_delta']==0
            checks.append(dict(shot=r['shot_index'], clipped_seed_equals_returned_start_residual=residual,
                               translation_identity_residual=r['constant_translation_residual']))
    summary=dict(calibration_residual_px=calibration,
                 invalid_observation_blocks=[dict(start=g[0],end=g[-1],count=len(g)) for g in gaps],
                 per_shot_observations=details,fixed_seed_contract_checks=checks,
                 all_solver_success=all(r['success'] for r in records),
                 net_sample_step_seconds=(30./data['fps'])/data['fps'],
                 objective_export_sampling_offset_seconds=29*(30./data['fps'])/(data['fps']*30))
    write_json(out/'supplementary_evidence.json',summary)
    print('SUPPLEMENTARY:',json.dumps(summary,default=serial),flush=True)
    fig,axes=plt.subplots(2,1,figsize=(13,6),sharex=True,constrained_layout=True)
    frames=np.arange(len(raw)); window=(frames>=310)&(frames<=380)
    for dim,ax in enumerate(axes):
        ax.plot(frames[window],used[window,dim],color='tab:orange',label='Observations used by original optimizer (interpolated)')
        v=window&valid
        ax.scatter(frames[v],raw_xy[v,dim],s=18,color='tab:blue',label='Valid raw annotations')
        for g in gaps:
            if g[-1]>=310 and g[0]<=380:
                ax.axvspan(g[0]-.4,g[-1]+.4,color='gray',alpha=.2)
        for h in [322,373]:
            ax.axvline(h,color='red',linestyle='--',alpha=.6)
        ax.set(ylabel='XY'[dim]+' (pixel)'); ax.grid(alpha=.2)
    axes[0].set_title('Input evidence near shot 11: missing samples are filled before optimization')
    axes[0].legend(fontsize=8); axes[1].set_xlabel('Video frame; gray = unavailable/zero coordinate, dashed = hit')
    fig.savefig(out/'04_input_missing_and_interpolation.png',dpi=220); plt.close(fig)

    cap=cv2.VideoCapture(str(folder/'video.mp4'))
    try:
        for page,hs in enumerate([BAD[:4],BAD[4:]],1):
            fig,axes=plt.subplots(len(hs),3,figsize=(15,len(hs)*3.1),constrained_layout=True)
            for row,h in enumerate(hs):
                for col,f in enumerate([h-2,h,h+2]):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,img=cap.read()
                    if not ok:
                        raise RuntimeError('Video frame unreadable: '+str(f))
                    ax=axes[row,col]; ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
                    if valid[f]:
                        ax.scatter(*raw_xy[f],s=100,edgecolors='yellow',facecolors='none',linewidths=1.5)
                    if f==h:
                        player=int(data['hits'].hit.iloc[h]); base,xy=get_foot(data,h,player)
                        ax.scatter(*base,s=110,marker='+',color='cyan')
                    ax.set_title('hit {} | frame {}{}'.format(h,f,' (shuttle missing)' if not valid[f] else ''),fontsize=10)
                    ax.axis('off')
            fig.suptitle('Video evidence: yellow = raw shuttle annotation; cyan = annotated foot at hit')
            fig.savefig(out/('05_video_hit_context_page%d.png'%page),dpi=160); plt.close(fig)
    finally:
        cap.release()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('rally_dir',nargs='?',type=Path,default=DEFAULT_DATA)
    p.add_argument('--output',type=Path,default=DEFAULT_OUT)
    p.add_argument('--stage',choices=['probe','replay','cached'],default='probe')
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    before=hashes(args.rally_dir)
    data=read_inputs(args.rally_dir)
    saved=pd.read_csv(args.rally_dir/'reconstructed_3d_baseline_aligned.csv').set_index('frame')
    assert np.array_equal(saved.index,np.arange(29,453))
    audit_inputs(data,args.rally_dir,args.output)
    if args.stage=='probe':
        minimal_probe(data,saved,args.output)
    else:
        if args.stage=='replay':
            records,arrays,equality=replay(data,saved,args.output)
        else:
            prov=json.loads((args.output/'provenance_replay.json').read_text(encoding='utf-8'))
            assert prov['input_and_source_hashes']==before, 'Cached trace no longer matches inputs/source'
            records=json.loads((args.output/'original_replay_trace.json').read_text(encoding='utf-8'))
            for r in records:
                for key in ['full_endpoint','full_start','kept_last','s2d','e2d','s3d']:
                    if r[key] is not None:
                        r[key]=np.array(r[key])
            arrays=np.load(args.output/'original_replay_trace.npz')
        df=summarize_boundaries(records,saved,args.output)
        figures(df,saved,records,arrays,data,args.output)
        supplementary(data,args.rally_dir,records,arrays,args.output)
        print(df.to_string(index=False),flush=True)
    after=hashes(args.rally_dir)
    assert before==after,'Source or input files changed'
    write_json(args.output/('provenance_'+args.stage+'.json'),dict(
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,input_and_source_hashes=before,
        inputs_unchanged=True,stage=args.stage,fps=data['fps']))


if __name__=='__main__':
    main()
