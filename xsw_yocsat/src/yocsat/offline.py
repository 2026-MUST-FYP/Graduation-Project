"""Offline auxiliary completion CLI. Does not feed completed values into tracking."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .compensation import TrajectoryUNet, complete_view, triangulate_completed, spline_complete, fuse_completed
from .pipeline import load_calibration, json_ready


def complete_records(records, left, right, model, *, window, mode, max_gap_s=.1,
                     epsilon3_m=1., alpha=.5, sync_tolerance_s=.002):
    if window < 4 or not isinstance(window, int):
        raise ValueError('Window must be integer >=4')
    if not records:
        return []
    times = np.array([r['time_s'] for r in records], float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('Times must strictly increase')
    paired = np.array([[r['left_time_s'], r['right_time_s']] for r in records], float)
    if not np.isfinite(paired).all() or not np.allclose(times, paired.mean(1), atol=1e-9, rtol=0):
        raise ValueError('Invalid paired timestamps or midpoint')
    synced = abs(paired[:, 0]-paired[:, 1]) <= sync_tolerance_s
    def points(key, dimensions):
        return np.array([r.get(key) if r.get(key) is not None else [np.nan]*dimensions for r in records], float)
    measured, prior = points('measured_world_m', 3), points('predicted_world_m', 3)
    observed = np.isfinite(measured).all(1)
    if np.any(observed & ~synced):
        raise ValueError('Unsynchronized frame labelled as accepted measurement')
    views = [points(side+'_center_px', 2) for side in ('left', 'right')]
    if any(not np.isfinite(v[observed]).all() for v in views):
        raise ValueError('Accepted measurements need both original image coordinates')
    # Never use rejected detections as trusted network anchors.
    completed = [np.full_like(v, np.nan) for v in views]
    network = np.full_like(measured, np.nan)
    spline = np.full_like(measured, np.nan)
    # Split at unsynchronized frames and temporal discontinuities.
    step = np.median(np.diff(times)) if len(times) > 1 else 0
    chunks = []
    current = []
    for i in range(len(times)):
        discontinuity = i > 0 and step > 0 and abs(times[i]-times[i-1]-step) > .1*step
        if not synced[i] or discontinuity:
            if current:
                chunks.append(current)
            current = []
        if synced[i]:
            current.append(i)
    if current:
        chunks.append(current)
    for indices in chunks:
        idx = np.array(indices)
        spline[idx] = spline_complete(times[idx], measured[idx], observed[idx], max_gap_s)
        for local, global_index in enumerate(idx):
            if observed[global_index]:
                for v, filled in zip(views, completed):
                    filled[global_index] = v[global_index]
                continue
            # Spline support also prevents extrapolation and long-gap completion.
            if not np.isfinite(spline[global_index]).all():
                continue
            start = max(0, min(local-window//2, len(idx)-window))
            selected = idx[start:start+window]
            if len(selected) < 4:
                continue
            position = local-start
            for v, filled, camera in zip(views, completed, (left, right)):
                xy = np.full((window, 2), np.nan)
                mask = np.zeros(window, bool)
                xy[:len(selected)] = v[selected]
                mask[:len(selected)] = observed[selected]
                candidate = complete_view(model, xy, mask, camera.image_size)
                filled[global_index] = candidate[position]
    network[:] = triangulate_completed(left, right, *completed)
    fused, labels = fuse_completed(measured, observed, network, spline, prior,
                                   mode=mode, alpha=alpha, epsilon3_m=epsilon3_m)
    output = []
    for i, record in enumerate(records):
        out = dict(record)
        out.update(completed_world_m=fused[i], completion_source=labels[i],
                   network_world_m=network[i], spline_world_m=spline[i],
                   completion_offline=True)
        output.append(out)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Online CLI JSONL containing original image coordinates')
    parser.add_argument('--output', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--mode', required=True, choices=['paper_literal', 'convex_hypothesis'])
    parser.add_argument('--max-gap-s', type=float, default=.1)
    parser.add_argument('--epsilon3-m', type=float, default=1.)
    parser.add_argument('--alpha', type=float, default=.5)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output in [Path(p).resolve() for p in (args.input, args.weights, args.calibration)]:
        raise ValueError('Output must not overwrite an input artifact')
    payload = torch.load(args.weights, map_location='cpu', weights_only=True)
    if payload.get('format') not in {'synthetic-compensation-v1', 'yocsat-compensation-v1'}:
        raise ValueError('Unknown compensation weight format')
    if payload.get('normalization') != 'xy / [width,height]':
        raise ValueError('Unsupported normalization')
    model = TrajectoryUNet(payload['width']).eval()
    model.load_state_dict(payload['state_dict'], strict=True)
    records = [json.loads(line) for line in Path(args.input).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    left, right = load_calibration(args.calibration)
    result = complete_records(records, left, right, model, window=payload['window_length'], mode=args.mode,
                              max_gap_s=args.max_gap_s, epsilon3_m=args.epsilon3_m, alpha=args.alpha)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as stream:
        for record in result:
            record['completion_weights_synthetic_only'] = bool(payload.get('synthetic_only', False))
            stream.write(json.dumps(json_ready(record), allow_nan=False)+'\n')
    print(f'Wrote {output}; offline auxiliary values, not measurements')


if __name__ == '__main__':
    main()
