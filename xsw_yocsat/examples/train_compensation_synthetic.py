"""Synthetic optimization check, not real-data training or paper reproduction."""
import json
from pathlib import Path
import torch
from yocsat.compensation import TrajectoryUNet, masked_loss


def batch(generator, count=32, length=33):
    t = torch.linspace(-1, 1, length)[None, :, None]
    center = .25 + .5*torch.rand(count, 1, 2, generator=generator)
    slope = .18*(torch.rand(count, 1, 2, generator=generator)-.5)
    curvature = .08*(torch.rand(count, 1, 2, generator=generator)-.5)
    truth = center + slope*t + curvature*t*t
    observed = torch.rand(count, length, generator=generator) > .25
    observed[:, :2] = True
    observed[:, -2:] = True
    observed[:, 14:18] = False
    xy = truth.clone()
    xy[~observed] = float('nan')
    return xy, observed, truth


def main():
    torch.manual_seed(29)
    torch.set_num_threads(2)
    train_rng, test_rng = torch.Generator().manual_seed(30), torch.Generator().manual_seed(31)
    model = TrajectoryUNet(width=16)
    test_x, test_mask, test_truth = batch(test_rng, count=64)
    with torch.no_grad():
        before = masked_loss(model(test_x, test_mask), test_truth, ~test_mask).item()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    for step in range(200):
        x, mask, truth = batch(train_rng)
        optimizer.zero_grad()
        loss = masked_loss(model(x, mask), truth, ~mask)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        after = masked_loss(model(test_x, test_mask), test_truth, ~test_mask).item()
    destination = Path(__file__).resolve().parents[1] / 'validation'
    destination.mkdir(exist_ok=True)
    torch.save({'format': 'synthetic-compensation-v1', 'width': model.width,
                'state_dict': model.state_dict(), 'synthetic_only': True,
                'window_length': 33, 'normalization': 'xy / [width,height]'},
               destination / 'synthetic_compensation.pt')
    report = {'dataset': 'synthetic smooth quadratic 2D paths, NOT badminton recordings',
              'steps': 200, 'training_batch': 32, 'held_out_sequences': 64,
              'held_out_masked_mse_before': before, 'held_out_masked_mse_after': after,
              'metric_units': 'squared normalized image coordinates',
              'paper_accuracy_reproduced': False, 'real_data_evaluated': False}
    (destination / 'compensation_training.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
