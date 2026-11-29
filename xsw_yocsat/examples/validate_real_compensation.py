"""Train reconstructed 1D U-Net on real trajectories; compare fixed held-out gaps."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import CubicSpline
import torch

from yocsat.compensation import TrajectoryUNet, masked_loss
from yocsat.evaluate_points import read_points

ROOT = Path(__file__).resolve().parents[1]
GAPS = (1, 3, 5, 10)


def windows(records, split, length=33, stride=16):
    arrays, origins = [], []
    for record in records:
        if record['split'] != split:
            continue
        points = read_points(record['label'])
        for start in range(0, record['frames']-length+1, stride):
            values = [points.get(i) for i in range(start, start+length)]
            # Unknown coordinates never become supervised truth.
            if any(x is None for x in values):
                continue
            arrays.append(np.array(values)/[record['width'], record['height']])
            origins.append({'video': record['video'], 'start': start,
                            'size': [record['width'], record['height']]})
    if not arrays:
        raise ValueError(f'No fully labelled windows for {split}')
    return torch.tensor(np.array(arrays), dtype=torch.float32), origins


def hide(truth, gap):
    observed = torch.ones(truth.shape[:2], dtype=torch.bool)
    start = (truth.shape[1]-gap)//2
    observed[:, start:start+gap] = False
    inputs = truth.clone()
    inputs[~observed] = float('nan')
    return inputs, observed


def validation_loss(model, truth):
    losses = []
    model.eval()
    with torch.no_grad():
        for gap in GAPS:
            for batch in truth.split(128):
                x, mask = hide(batch, gap)
                losses.append((masked_loss(model(x, mask), batch, ~mask).item(), len(batch)))
    return sum(x*n for x, n in losses)/sum(n for _, n in losses)


def score(errors):
    errors = np.asarray(errors)
    return {'points': len(errors), 'mean_error_px': float(errors.mean()),
            'median_error_px': float(np.median(errors)), 'p95_error_px': float(np.quantile(errors, .95)),
            'within_5px': float(np.mean(errors <= 5)), 'within_10px': float(np.mean(errors <= 10))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default=str(ROOT / 'data/real_validation/split_manifest.json'))
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    records = json.loads(Path(args.manifest).read_text(encoding='utf-8'))['rallies']
    train, train_origins = windows(records, 'train', stride=8)
    val, val_origins = windows(records, 'val', stride=33)
    test, test_origins = windows(records, 'test', stride=33)
    destination = ROOT / 'validation/real_compensation'
    destination.mkdir(parents=True, exist_ok=True)
    model = TrajectoryUNet(width=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    best_loss, best, curve = float('inf'), None, []
    start_time = time.perf_counter()
    for step in range(1, args.steps+1):
        model.train()
        truth = train[rng.integers(len(train), size=64)]
        # Same four gap lengths, random location; no test trajectories in training.
        mask = torch.ones(truth.shape[:2], dtype=torch.bool)
        for i in range(len(truth)):
            gap = int(rng.choice(GAPS))
            start = int(rng.integers(2, truth.shape[1]-gap-1))
            mask[i, start:start+gap] = False
        inputs = truth.clone()
        inputs[~mask] = float('nan')
        optimizer.zero_grad()
        loss = masked_loss(model(inputs, mask), truth, ~mask)
        loss.backward()
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            metric = validation_loss(model, val)
            row = {'step': step, 'train_batch_loss': loss.item(), 'val_normalized_mse': metric}
            curve.append(row)
            if metric < best_loss:
                best_loss, best = metric, deepcopy(model.state_dict())
            (destination / 'learning_curve.json').write_text(json.dumps(curve, indent=2), encoding='utf-8')
            print(json.dumps(row), flush=True)
    model.load_state_dict(best)
    model.eval()
    torch.save({'format': 'yocsat-compensation-v1', 'width': 32, 'state_dict': best,
                'window_length': 33, 'normalization': 'xy / [width,height]', 'synthetic_only': False},
               destination / 'real_compensation_best.pt')
    results = {}
    for gap in GAPS:
        x, mask = hide(test, gap)
        with torch.no_grad():
            prediction = torch.cat([model(a, b) for a, b in zip(x.split(128), mask.split(128))]).numpy()
        errors = {'unet': [], 'linear': [], 'natural_cubic': []}
        hidden = np.flatnonzero(~mask[0].numpy())
        visible = np.flatnonzero(mask[0].numpy())
        for index, truth in enumerate(test.numpy()):
            linear = np.stack([np.interp(hidden, visible, truth[visible, j]) for j in range(2)], axis=1)
            cubic = CubicSpline(visible, truth[visible], axis=0, bc_type='natural')(hidden)
            scale = np.array(test_origins[index]['size'])
            for name, points in [('unet', prediction[index, hidden]), ('linear', linear), ('natural_cubic', cubic)]:
                errors[name].extend(np.linalg.norm((points-truth[hidden])*scale, axis=1).tolist())
        results[str(gap)] = {key: score(value) for key, value in errors.items()}
    report = {'dataset': 'real TrackNetV2 author archive', 'seed': 42, 'steps': args.steps,
              'window_length': 33, 'training_windows': len(train), 'validation_windows': len(val),
              'test_windows': len(test), 'validation_best_normalized_mse': best_loss,
              'elapsed_seconds': time.perf_counter()-start_time, 'results_by_gap_frames': results,
              'limitations': ['2D offline compensation, not stereo or causal prediction',
                             'Only fully visible annotated windows; no claim on truly occluded frames',
                             'Model architecture is a reconstruction hypothesis',
                             'Correlated windows; no independent-point confidence intervals claimed']}
    (destination / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (destination / 'window_origins.json').write_text(json.dumps({'train': train_origins, 'val': val_origins, 'test': test_origins}), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
