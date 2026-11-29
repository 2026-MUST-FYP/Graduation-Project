"""Compare fits on the handoff rally and repeat with deterministic hidden intervals."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import run_monotrack_study as study
from stable_reconstruction import fit_rally, flight_positions, net_crossings
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'stability_results'
PRED = study.HAND/'monotrack/reproduction_resources/20261106_tracknet_v1/full_tail_fixed/input_predict.csv'


def foot_locations(data, court, events):
    locations = []
    for frame, player in events:
        pose = study.Pose()
        pose.init_from_kparray(data['poses'][player-1].iloc[frame].tolist())
        locations.append(court.pixel_to_court(pose.get_base()) * np.array([6.1, 13.4]))
    return np.array(locations)


def masked_points(table):
    points = table[['X','Y']].to_numpy(dtype=float, copy=True)
    valid = (table.Visibility.to_numpy() == 1) & np.isfinite(points).all(axis=1) & (points != 0).all(axis=1)
    points[~valid] = np.nan
    return points, valid


def evaluate(name, segments, hits, projection, reference, valid, used, hidden, fps, result=None):
    frames = np.arange(hits[0], hits[-1])
    xyz = np.concatenate([segment[:-1] for segment in segments])
    residual = np.linalg.norm(study.project(projection, xyz) - reference[frames], axis=1)
    gaps = np.linalg.norm([b[0]-a[-1] for a,b in zip(segments[:-1],segments[1:])], axis=1)
    assert np.isfinite(xyz).all()
    diag = []
    for i, (segment,a,b) in enumerate(zip(segments,hits[:-1],hits[1:])):
        crossings = net_crossings(segment)
        z = float(min(crossings[:,2])) if len(crossings) else None
        n = int(used[a:b+1].sum())
        observations = np.flatnonzero(used[a:b+1])
        longest_gap = int(np.diff(np.r_[-1,observations,b-a+1]).max()-1)
        weak = n < 5 or n/(b-a+1) < .4
        diag.append(dict(shot=i,start=a,end=b,observed=n,coverage=n/(b-a+1),
                         longest_missing_run_frames=longest_gap,weak_2d_support=weak,
                         long_detection_gap=longest_gap/fps >= .30,
                         net_crossings=len(crossings),
                         min_net_plane_height_m=z,below_net_center=z is not None and z<1.524,
                         next_seam_m=gaps[i] if i<len(gaps) else None))
    target = OUT/name
    target.mkdir(exist_ok=True)
    pd.DataFrame(diag).to_csv(target/'shots.csv',index=False)
    pd.DataFrame(dict(frame=frames,X=xyz[:,0],Y=xyz[:,1],Z=xyz[:,2],
                      detector_used=used[frames],artificially_hidden=hidden[frames],
                      reference_error_px=residual)).to_csv(target/'trajectory.csv',index=False)
    np.savez(target/'segments.npz',**{f'shot_{i}':segment for i,segment in enumerate(segments)})
    if result is not None:
        pd.DataFrame(result.x.reshape(-1,7),columns=['X0','Y0','Z0','VX0','VY0','VZ0','drag']).to_csv(target/'parameters.csv',index=False)
    subset = residual[valid[frames]]
    held = residual[valid[frames] & hidden[frames]]
    return dict(variant=name, mean_px=float(subset.mean()),p90_px=float(np.quantile(subset,.9)),
                reference_frames=int(len(subset)), observed_detector_frames=int(used[frames].sum()),
                heldout_frames=int(len(held)), heldout_mean_px=float(held.mean()) if len(held) else None,
                heldout_p90_px=float(np.quantile(held,.9)) if len(held) else None,
                max_seam_m=float(max(gaps)), seams_gt_1m=int((gaps>1).sum()),
                negative_z_frames=int((xyz[:,2]<-1e-6).sum()),
                no_net_crossing=sum(row['net_crossings']==0 for row in diag),
                low_net_crossing=sum(row['below_net_center'] for row in diag),
                weak_shots=int(sum(row['weak_2d_support'] for row in diag)),
                converged=bool(result.success) if result is not None else None,
                solver_message=result.message if result is not None else None,
                evaluations=int(result.nfev) if result is not None else None)


def main():
    OUT.mkdir(exist_ok=True)
    data = study.read_inputs(study.DATA)
    court = study.corrected_court(data['court3d'])
    reference, valid = masked_points(data['raw_trajectory'])
    prediction = pd.read_csv(PRED)
    if not np.array_equal(prediction.Frame,np.arange(len(reference))):
        raise ValueError('Prediction frame IDs must align with the rally')
    uv, detected = masked_points(prediction)
    events = [(i,int(h)) for i,h in enumerate(data['hits'].hit) if h>0]
    hits = np.array([i for i,_ in events])
    feet = foot_locations(data,court,events)
    hidden = np.zeros(len(uv),dtype=bool)
    for a,b in zip(hits[:-1],hits[1:]):
        center = (a+b)//2
        hidden[center-2:center+3] = True
    hidden &= detected
    hidden_boundary = np.zeros(len(uv),dtype=bool)
    for frame in hits[1:-1]:
        hidden_boundary[frame-2:frame+3] = True
    hidden_boundary &= detected
    initial = np.load(study.OUT/'E_tracknet_input/segments.npz')
    old = [initial[f'segment_{i+1}'] for i in range(len(hits)-1)]
    empty = np.zeros(len(uv),dtype=bool)
    rows = [evaluate('E_previous',old,hits,court.camProj,reference,valid,detected,empty,data['fps'])]
    for name,seam_weight,net_prior,holdout in [
        ('masked_independent',0.,False,False),
        ('joint',20.,False,False),
        ('joint_weight_40',40.,False,False),
        ('joint_weight_80',80.,False,False),
        ('joint_with_net_prior',20.,True,False),
        ('holdout_independent',0.,False,True),
        ('holdout_joint',20.,False,True),
        ('holdout_joint_weight_40',40.,False,True),
        ('holdout_joint_weight_80',80.,False,True),
        ('boundary_holdout_independent',0.,False,'boundary'),
        ('boundary_holdout_joint',20.,False,'boundary'),
    ]:
        withheld = hidden_boundary if holdout == 'boundary' else hidden if holdout else empty
        points = uv.copy()
        points[withheld] = np.nan
        states,result = fit_rally(points,hits,feet,court.camProj,data['fps'],
                                  seam_weight=seam_weight,net_prior=net_prior)
        row = evaluate(name,states,hits,court.camProj,reference,valid,detected & ~withheld,withheld,data['fps'],result)
        rows.append(row)
        (OUT/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        print(name,row,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False)
    verify_integrator(data['fps'])
    fig, axes = plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    for name,color in [('E_previous','#999999'), ('joint','#1667a6')]:
        track = pd.read_csv(OUT/name/'trajectory.csv')
        axes[0].plot(track.frame,track.Y,label=name,color=color)
        axes[1].plot(track.frame,track.Z,label=name,color=color)
    for axis,label in zip(axes,['Court length coordinate (m)','Height (m)']):
        for frame in hits: axis.axvline(frame,color='#dddddd',lw=.6,zorder=0)
        axis.set_ylabel(label)
        axis.legend()
    axes[1].set_xlabel('Video frame')
    fig.suptitle('Offline monocular model coordinates — measured 3D reference unavailable')
    fig.savefig(OUT/'trajectory_comparison.png',dpi=160)
    plt.close(fig)


def verify_integrator(fps):
    times = np.full(30,1./fps)
    sample = np.array([[2.,3.,1.5,4.,5.,6.,0.]])
    t = np.r_[0,np.cumsum(times)]
    exact = sample[0,:3]+t[:,None]*sample[0,3:6]+.5*t[:,None]**2*[0,0,-9.8]
    error = float(np.max(abs(flight_positions(sample,times)[0]-exact)))
    assert error < 1e-9
    parameters = pd.read_csv(OUT/'joint/parameters.csv').to_numpy()
    checks = []
    for i,row in pd.read_csv(OUT/'joint/shots.csv').iterrows():
        dt = np.full(int(row.end-row.start),1./fps)
        p4 = flight_positions(parameters[i:i+1],dt,4)[0]
        p12 = flight_positions(parameters[i:i+1],dt,12)[0]
        checks.append(float(np.linalg.norm(p4-p12,axis=1).max()))
    (OUT/'verification.json').write_text(json.dumps({
        'zero_drag_analytic_max_abs_error_m':error,
        'max_4_vs_12_substep_distance_m':max(checks),
        'statement':'Discretization comparison at fitted parameters; no measured 3D ground truth.'
    },indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
