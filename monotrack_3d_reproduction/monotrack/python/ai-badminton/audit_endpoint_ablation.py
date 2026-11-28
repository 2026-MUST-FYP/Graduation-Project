"""Read-only fixed-parameter audit of the saved A+End run; NEVER optimize."""
import inspect
import json
import linecache
import sys
import textwrap
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import ai_badminton.rally_reconstructor as module
from ai_badminton.rally_reconstructor import RallyReconstructor
from diagnose_baseline_jumps import read_inputs,observe_loss,write_json
from validate_calibration_and_time import capture
from run_real_rally_endpoint_ablation import sha,DATA,CACHE

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'diagnostics/real_rally_001_endpoint_observation/20261023_AplusEnd_v1'


def main():
    out=RUN/'audit_20261023'
    out.mkdir(exist_ok=False)
    provenance=json.loads((RUN/'provenance.json').read_text(encoding='utf-8'))
    changed=[p for p,h in provenance['protected_hashes_after'].items() if sha(p)!=h]
    assert not changed,changed
    saved_hashes={str(p):sha(p) for p in RUN.iterdir() if p.is_file()}
    source=(RUN/'AplusEnd_method.txt').read_text(encoding='utf-8')
    start=source.index('        # EXPERIMENT A+End:')
    end=source.index('        pinv = 1. / pord',start)
    original=textwrap.dedent(inspect.getsource(RallyReconstructor.reconstruct_one_hit))
    assert source[:start]+source[end:]==original
    filename=str(RUN/'AplusEnd_method.txt')
    linecache.cache[filename]=(len(source),None,source.splitlines(True),filename)
    ns=dict(module.__dict__);exec(compile(source,filename,'exec'),ns)
    method=ns['reconstruct_one_hit']
    data=read_inputs(DATA);fps=data['fps'];dt=(30/fps)/(fps*30)
    model=RallyReconstructor(data['court3d'],data['poses'],data['trajectory'],data['hits'])
    refs=json.loads((CACHE/'original_replay_trace.json').read_text(encoding='utf-8'))[1:]
    rows=[];seams=[]
    for label in ['AplusEnd_frozen','AplusEnd_sequential']:
        records=json.loads((RUN/(label+'_optimizer.json')).read_text(encoding='utf-8'))
        arrays=np.load(RUN/(label+'.npz'));csv=pd.read_csv(RUN/(label+'_frames.csv'))
        expected_seed=None;previous_full=None
        for r,ref in zip(records,refs):
            p=np.array(r['parameters']);seed=None if r['s3d'] is None else np.array(r['s3d'])
            if label.endswith('frozen'):
                expected_seed=None if ref['s3d'] is None else np.array(ref['s3d'])
            assert (seed is None)==(expected_seed is None)
            if seed is not None: assert np.array_equal(seed,expected_seed)
            full,info=capture(method,model,ref,seed,fps,p=p)
            _,old=capture(RallyReconstructor.reconstruct_one_hit,model,ref,seed,fps,p=p)
            samples,terms=observe_loss(info['fun'],p)
            old_samples,old_terms=observe_loss(old['fun'],p)
            assert np.array_equal(samples,old_samples)
            assert terms['drift_loss']==old_terms['drift_loss']
            assert np.array_equal(info['initial'],r['initial']) and np.array_equal(info['bounds'],r['bounds'])
            assert np.isclose(info['result'].fun,r['objective'],rtol=1e-12,atol=1e-8)
            assert np.array_equal(full,arrays['shot_'+str(r['shot_index'])])
            stored=csv[csv.shot_index==r['shot_index']]
            assert np.array_equal(stored.frame,np.arange(r['start'],r['end']))
            assert np.allclose(stored[['X','Y','Z']],full[:-1],rtol=0,atol=1e-12)
            # Independent position updates, no source method or optimizer.
            x=p[:3].copy() if seed is None else seed.copy();v=p[3:6].copy();states=[x.copy()]
            for j in range(30*(r['end']-r['start'])):
                v+=dt*(np.array([0.,0.,-9.8])-p[-1]*np.linalg.norm(v)*v)
                x+=dt*v;states.append(x.copy())
            states=np.array(states)
            assert np.array_equal(samples[:,1:],states[29::30])
            end=np.array([model.trajectory.X[r['end']],model.trajectory.Y[r['end']]])
            pen=np.array([model.trajectory.X[r['end']-1],model.trajectory.Y[r['end']-1]])
            extra=np.linalg.norm(model.court3d.project_uv(states[-1])-end,ord=6)**6
            assert np.isclose(terms['loss'],old_terms['loss']+extra,rtol=1e-12,atol=1e-8)
            gate=float(np.linalg.norm(model.court3d.project_uv(full[-1])-end))
            assert np.isclose(gate,r['gate_error_px']) and bool(gate<40)==r['carry_to_next']
            origin=0. if seed is None else float(np.linalg.norm(p[:3]-seed))
            if previous_full is not None:
                gap=float(np.linalg.norm(full[0]-previous_full[-1]))
                seams.append(dict(variant=label,frame=r['start'],gap_m=gap,inherited=seed is not None,
                    loss_export_shift_m=origin,mechanism='origin_mismatch' if seed is not None and origin>1e-6 else
                    ('continuous' if seed is not None else 'gate_reset')))
            previous_full=full;expected_seed=full[-1] if gate<40 else None
            rows.append(dict(variant=label,shot=r['shot_index'],start=r['start'],end=r['end'],
                original_last_observation_frame=r['end']-1,last_sample_updates=len(states)-2,
                added_sample_updates=len(states)-1,model_separation_seconds=dt,video_separation_seconds=1/fps,
                target_separation_px=float(np.linalg.norm(end-pen)),
                model_pixel_separation_px=float(np.linalg.norm(model.court3d.project_uv(states[-1])-model.court3d.project_uv(states[-2]))),
                start_X=full[0,0],start_Y=full[0,1],start_Z=full[0,2],end_Y=full[-1,1],
                crosses_net_kept=bool(full[:-1,1].min()<6.7-1e-6 and full[:-1,1].max()>6.7+1e-6),
                crosses_net_full=bool(full[:,1].min()<6.7-1e-6 and full[:,1].max()>6.7+1e-6),
                objective_delta=float(info['result'].fun-r['objective']),origin_shift_m=origin))
    pd.DataFrame(rows).to_csv(out/'fixed_parameter_checks.csv',index=False)
    pd.DataFrame(seams).to_csv(out/'seam_mechanisms.csv',index=False)
    assert all(sha(p)==h for p,h in saved_hashes.items())
    write_json(out/'verification.json',dict(new_optimizations=0,verified_parameter_sets=30,
        protected_files_rechecked=len(provenance['protected_hashes_after']),protected_unchanged=True,
        experiment_outputs_unchanged=True,source_only_adds_endpoint=True,
        original_pixel_sample_states_unchanged=True,receiver_prior_unchanged=True,
        objective_and_export_replay_verified=True,seed_chain_and_gate_verified=True,
        endpoint_interobservation_time_ratio=1/30))
    print(pd.DataFrame(rows).query("variant == 'AplusEnd_sequential'").to_string(index=False))
    print(pd.DataFrame(seams).query("variant == 'AplusEnd_sequential'").to_string(index=False))


if __name__=='__main__':main()
