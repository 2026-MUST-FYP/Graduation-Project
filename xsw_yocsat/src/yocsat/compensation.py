"""Offline trajectory completion. Architecture/hyperparameters are hypotheses.

Paper IV-D specifies a 1D U-shaped network, coordinates and mask; it does not
specify widths, depth, loss, or boundary handling. This implementation uses
future observations and MUST NOT be described as zero-latency causal tracking.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.interpolate import CubicSpline
from .geometry import triangulate


def _block(cin, cout):
    return nn.Sequential(nn.Conv1d(cin, cout, 3, padding=1), nn.SiLU(),
                         nn.Conv1d(cout, cout, 3, padding=1), nn.SiLU())


class TrajectoryUNet(nn.Module):
    """One shared-view model: normalized xy[B,T,2], observed mask[B,T].

    Defaults: two downsample levels, widths 32/64/128, kernel 3. These are
    reconstruction choices. Missing values may be NaN; observed values may not.
    Predicts all positions; caller preserves actual observations when filling.
    """
    def __init__(self, width=32):
        super().__init__()
        if not isinstance(width, int) or width < 1:
            raise ValueError("width must be a positive integer")
        self.width = width
        self.enc1 = _block(3, width)
        self.enc2 = _block(width, 2*width)
        self.middle = _block(2*width, 4*width)
        self.dec2 = _block(6*width, 2*width)
        self.dec1 = _block(3*width, width)
        self.output = nn.Conv1d(width, 2, 1)

    def forward(self, xy, observed):
        if xy.ndim != 3 or xy.shape[-1] != 2 or observed.shape != xy.shape[:2]:
            raise ValueError("Expected xy[B,T,2] and observed[B,T]")
        if observed.dtype != torch.bool or xy.shape[1] < 4:
            raise ValueError("Mask must be boolean and sequence length >=4")
        if not torch.isfinite(xy[observed]).all():
            raise ValueError("Observed coordinates must be finite")
        clean = torch.where(observed[..., None], xy, torch.zeros_like(xy))
        x = torch.cat((clean, observed[..., None].to(xy.dtype)), -1).transpose(1, 2)
        a = self.enc1(x)
        b = self.enc2(F.avg_pool1d(a, 2))
        middle = self.middle(F.avg_pool1d(b, 2))
        b_up = self.dec2(torch.cat((F.interpolate(middle, size=b.shape[-1], mode='linear', align_corners=False), b), 1))
        a_up = self.dec1(torch.cat((F.interpolate(b_up, size=a.shape[-1], mode='linear', align_corners=False), a), 1))
        return self.output(a_up).transpose(1, 2)


def masked_loss(predicted, truth, hidden):
    """MSE on artificially hidden, ground-truth-valid positions only.

    Real unknown frames cannot supervise training. Empty selection is an error,
    avoiding a silently successful training step with no usable labels.
    """
    if predicted.shape != truth.shape or hidden.shape != truth.shape[:-1] or hidden.dtype != torch.bool:
        raise ValueError("Invalid masked loss shapes or dtype")
    if not hidden.any() or not torch.isfinite(truth[hidden]).all():
        raise ValueError("Need finite ground truth for at least one hidden sample")
    return F.mse_loss(predicted[hidden], truth[hidden])


def complete_view(model, pixel_xy, observed, image_size):
    """Offline view completion with caller-supplied trained weights.

    Scales by image width/height. Preserves measured pixels exactly and leaves
    boundary gaps missing. Fixed windows should match the model's training
    window; no automatic chunking is hidden here. No frame-rate correction.
    """
    xy = np.asarray(pixel_xy, float)
    mask = np.asarray(observed)
    scale = np.asarray(image_size, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or mask.shape != (len(xy),) or mask.dtype != bool:
        raise ValueError("Expected pixel_xy[T,2] and boolean observed[T]")
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Image size must be finite positive width/height")
    if not np.isfinite(xy[mask]).all():
        raise ValueError("Observed pixels must be finite")
    output = np.full_like(xy, np.nan)
    output[mask] = xy[mask]
    anchors = np.flatnonzero(mask)
    if len(anchors) < 2:
        return output
    if model.training:
        raise ValueError("Call model.eval() before completing trajectories")
    parameter = next(model.parameters())
    tensor = torch.as_tensor(xy / scale, dtype=parameter.dtype, device=parameter.device)[None]
    tensor_mask = torch.as_tensor(mask, device=parameter.device)[None]
    with torch.no_grad():
        prediction = model(tensor, tensor_mask)[0].cpu().numpy() * scale
    eligible = (~mask) & (np.arange(len(xy)) > anchors[0]) & (np.arange(len(xy)) < anchors[-1])
    eligible &= np.isfinite(prediction).all(axis=1)
    output[eligible] = prediction[eligible]
    return output


def spline_complete(times, points, observed, max_gap_s=.1):
    """Offline cubic interpolation of bounded interior gaps only; no extrapolation.

    Splits support at long outages, so observations across an excluded gap do
    not influence the same spline. Uses natural boundary conditions (hypothesis).
    """
    times = np.asarray(times, float)
    points = np.asarray(points, float)
    observed = np.asarray(observed)
    if times.ndim != 1 or points.ndim != 2 or points.shape[0] != len(times) or observed.shape != times.shape:
        raise ValueError("Expected times[T], points[T,D], observed[T]")
    if observed.dtype != bool or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Boolean mask and strictly increasing finite timestamps required")
    if not np.isfinite(points[observed]).all() or not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Invalid observations or gap limit")
    output = np.full_like(points, np.nan)
    output[observed] = points[observed]
    anchors = np.flatnonzero(observed)
    segments = np.split(anchors, np.flatnonzero(np.diff(times[anchors]) > max_gap_s) + 1)
    for indices in segments:
        if len(indices) < 2:
            continue
        inside = np.arange(indices[0], indices[-1] + 1)
        missing = inside[~observed[inside]]
        if len(missing):
            spline = CubicSpline(times[indices] - times[indices[0]], points[indices],
                                 axis=0, bc_type='natural', extrapolate=False)
            output[missing] = spline(times[missing] - times[indices[0]])
    return output


def triangulate_completed(left, right, xy_left, xy_right, max_reprojection_px=3.):
    """Turn completed ORIGINAL-image pixel coordinates into candidate world points."""
    xy_left, xy_right = np.asarray(xy_left, float), np.asarray(xy_right, float)
    if xy_left.shape != xy_right.shape or xy_left.ndim != 2 or xy_left.shape[1] != 2:
        raise ValueError("Expected equal [T,2] coordinate sequences")
    result = np.full((len(xy_left), 3), np.nan)
    for i, (a, b) in enumerate(zip(xy_left, xy_right)):
        if np.isfinite(a).all() and np.isfinite(b).all():
            try:
                result[i], _ = triangulate(left, right, a, b, max_reprojection_px)
            except ValueError:
                pass
    return result


def fuse_completed(measured, observed, network, spline, prior, *, mode, alpha=.5, epsilon3_m=1.):
    """Keep accepted measurements unchanged; gate missing frames against prior.

    mode='paper_literal': alpha*network - alpha*spline (literal suspicious Eq.1).
    mode='convex_hypothesis': alpha*network + (1-alpha)*spline (our hypothesis).
    Undefined paper branches stay missing; no silent fallback to fabricated data.
    Outputs also label provenance per frame.
    """
    arrays = [np.asarray(x, float) for x in (measured, network, spline, prior)]
    measured, network, spline, prior = arrays
    observed = np.asarray(observed)
    if measured.ndim != 2 or measured.shape[1] != 3 or any(a.shape != measured.shape for a in arrays):
        raise ValueError("All point sequences must be [T,3]")
    if observed.dtype != bool or observed.shape != (len(measured),) or not np.isfinite(measured[observed]).all():
        raise ValueError("Invalid observation mask/data")
    if mode not in {'paper_literal', 'convex_hypothesis'}:
        raise ValueError("Explicit fusion mode required")
    if not 0 <= alpha <= 1 or not np.isfinite(epsilon3_m) or epsilon3_m <= 0:
        raise ValueError("Invalid fusion parameters")
    output = np.full_like(measured, np.nan)
    labels = np.full(len(measured), 'missing', dtype=object)
    output[observed], labels[observed] = measured[observed], 'measured'
    eligible = ~observed & np.isfinite(network).all(1) & np.isfinite(spline).all(1) & np.isfinite(prior).all(1)
    eligible &= np.linalg.norm(network - prior, axis=1) <= epsilon3_m
    if mode == 'paper_literal':
        output[eligible] = alpha * (network[eligible] - spline[eligible])
    else:
        output[eligible] = alpha * network[eligible] + (1-alpha) * spline[eligible]
    labels[eligible] = mode
    return output, labels
