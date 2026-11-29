"""Matched-input comparison with the paper's Fig. 4 geometric approximation."""
import numpy as np
import pandas as pd
from run_stability_experiment import OUT, PRED, study, foot_locations, masked_points
from stable_reconstruction import net_crossings


def fill_short_gaps(points, limit):
    filled = points.copy()
    present = np.flatnonzero(np.isfinite(points).all(axis=1))
    for left, right in zip(present[:-1], present[1:]):
        missing = right-left-1
        if 0 < missing <= limit:
            weight = np.arange(1, missing+1)[:, None] / (missing+1)
            filled[left+1:right] = (1-weight)*points[left] + weight*points[right]
    return filled


def geometry(points, hits, feet, projection, gap):
    inverse = np.linalg.inv(projection[:, :3])
    center = -inverse @ projection[:, 3]
    ground_inverse = np.linalg.inv(projection[:, [0, 1, 3]])
    foot_pixels = study.project(projection, np.c_[feet, np.zeros(len(feet))])
    endpoint_points = fill_short_gaps(points, gap)[hits]
    image_anchors = np.c_[endpoint_points[:, 0], foot_pixels[:, 1], np.ones(len(hits))]
    anchors = image_anchors @ ground_inverse.T
    anchors = anchors[:, :2] / anchors[:, 2:]
    forward_sign = np.sign(projection[2] @ [3.05, 6.7, 0, 1])
    output = []
    for i, (a, b) in enumerate(zip(hits[:-1], hits[1:])):
        uv = points[a:b+1].copy()
        uv[[0, -1]] = endpoint_points[[i, i+1]]
        uv = fill_short_gaps(uv, gap)
        xyz = np.full((len(uv), 3), np.nan)
        axis = anchors[i+1]-anchors[i]
        length = np.linalg.norm(axis)
        if np.isfinite(length) and length > 1e-8:
            normal = np.array([-axis[1], axis[0], 0.]) / length
            rays = np.c_[uv, np.ones(len(uv))] @ inverse.T
            denominator = rays @ normal
            depth = np.divide(normal[:2] @ (anchors[i]-center[:2]), denominator,
                              out=np.full(len(uv), np.nan), where=np.abs(denominator)>1e-12)
            valid = np.isfinite(depth) & (depth*forward_sign > 0)
            xyz[valid] = center + depth[valid, None]*rays[valid]
            assert np.allclose(study.project(projection, xyz[valid]), uv[valid], atol=1e-7)
        output.append(xyz)
    return output


def statistics(mono, geo, hits, P, reference, hidden):
    frames = np.arange(hits[0], hits[-1])
    arrays = [np.concatenate([segment[:-1] for segment in method]) for method in (mono, geo)]
    reports = [np.isfinite(array).all(axis=1) for array in arrays]
    valid = np.isfinite(reference[frames]).all(axis=1)
    errors = [np.linalg.norm(study.project(P, array)-reference[frames], axis=1) for array in arrays]
    shared = valid & reports[0] & reports[1]
    withheld = hidden[frames]
    row = dict(covered_reference_total=int(valid.sum()), shared_reference=int(shared.sum()),
               hidden_reference=int((valid & withheld).sum()), shared_hidden=int((shared & withheld).sum()))
    def measure(error, mask):
        return float(np.mean(error[mask])) if mask.any() else None
    for name, method, error, available, xyz in zip(('mono','plane'), (mono,geo), errors, reports, arrays):
        row.update({f'{name}_shots':sum(np.isfinite(s[:-1]).all(axis=1).any() for s in method),
                    f'{name}_frames':int(available.sum()),
                    f'{name}_shared_mean_px':measure(error, shared),
                    f'{name}_own_hidden':int((valid & withheld & available).sum()),
                    f'{name}_shared_hidden_mean_px':measure(error, shared & withheld),
                    f'{name}_shared_below_ground':int((shared & (xyz[:,2]<-1e-6)).sum())})
    geo_seams = np.array([np.linalg.norm(a[-1]-b[0]) for a,b in zip(geo[:-1],geo[1:])])
    mono_seams = np.array([np.linalg.norm(a[-1]-b[0]) for a,b in zip(mono[:-1],mono[1:])])
    comparable = np.isfinite(geo_seams)
    row.update(shared_seams=int(comparable.sum()),
               mono_shared_max_seam_m=float(max(mono_seams[comparable])) if comparable.any() else None,
               plane_shared_max_seam_m=float(max(geo_seams[comparable])) if comparable.any() else None)
    details = pd.DataFrame(dict(frame=frames, hidden=withheld, reference_available=valid,
                                mono_error_px=errors[0],plane_error_px=errors[1],
                                mono_Z=arrays[0][:,2],plane_Z=arrays[1][:,2]))
    return row,details


def main():
    data = study.read_inputs(study.DATA)
    court = study.corrected_court(data['court3d'])
    prediction = pd.read_csv(PRED)
    reference, _ = masked_points(data['raw_trajectory'])
    assert np.array_equal(prediction.Frame,np.arange(len(reference)))
    uv,_ = masked_points(prediction)
    events = [(i,int(h)) for i,h in enumerate(data['hits'].hit) if h>0]
    hits = np.array([i for i,_ in events])
    feet = foot_locations(data,court,events)
    output = OUT.parent/'freetrack_matched_results'
    output.mkdir(exist_ok=True)
    rows = []
    for case in ('joint','holdout_joint','boundary_holdout_joint'):
        baseline = pd.read_csv(OUT/case/'trajectory.csv')
        hidden = np.zeros(len(uv), dtype=bool)
        hidden[baseline.frame] = baseline.artificially_hidden
        points = uv.copy()
        points[hidden] = np.nan
        assert np.array_equal(np.isfinite(points[baseline.frame]).all(axis=1),baseline.detector_used)
        with np.load(OUT/case/'segments.npz') as cache:
            mono = [cache[f'shot_{i}'] for i in range(len(hits)-1)]
        for limit in (0, 12):
            geo = geometry(points,hits,feet,court.camProj,limit)
            stats, details = statistics(mono,geo,hits,court.camProj,reference,hidden)
            rows.append(dict(case=case,max_interpolated_gap_frames=limit,**stats))
            details.to_csv(output/f'{case}_gap{limit}.csv',index=False)
    table = pd.DataFrame(rows)
    table.to_csv(output/'comparison.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':
    main()
