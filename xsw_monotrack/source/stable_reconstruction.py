"""Offline fit of adjacent flights with robust observations and shared boundary penalties."""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def flight_positions(parameters, times, substeps=4):
    """Integrate gravity and quadratic drag for all shots on the same frame grid."""
    positions = parameters[:, :3].copy()
    velocities = parameters[:, 3:6].copy()
    drag = parameters[:, 6:7]
    gravity = np.array([0., 0., -9.8])
    dt = times / substeps
    frames = [positions.copy()]

    def acceleration(velocity):
        return gravity - drag * np.linalg.norm(velocity, axis=1, keepdims=True) * velocity

    for step in range(times.size * substeps):
        delta = dt[step // substeps]
        midpoint = velocities + .5 * delta * acceleration(velocities)
        positions += delta * midpoint
        velocities += delta * acceleration(midpoint)
        if (step + 1) % substeps == 0:
            frames.append(positions.copy())
    return np.stack(frames, axis=1)


def net_crossings(points):
    y = points[:, 1] - 6.7
    indices = np.flatnonzero((y[:-1] * y[1:] <= 0) & (np.abs(np.diff(y)) > 1e-10))
    fractions = -y[indices] / (y[indices + 1] - y[indices])
    return points[indices] + fractions[:, None] * (points[indices + 1] - points[indices])


def fit_rally(uv, hits, feet, projection, fps, *, seam_weight=20., net_prior=False):
    """Missing observations must be NaN. Hits are row indices, feet are metric XY."""
    hits = np.asarray(hits, dtype=int)
    lengths = np.diff(hits)
    if fps <= 0 or len(hits) < 2 or np.min(lengths) < 1 or hits[0] < 0 or hits[-1] >= len(uv):
        raise ValueError("Invalid frame rate or hit sequence")
    if feet.shape != (len(hits), 2) or not np.isfinite(feet).all():
        raise ValueError("Each hit needs one finite XY foot estimate")
    count = len(lengths)
    nmax = max(lengths)
    frames = [np.arange(a, b + 1) for a, b in zip(hits[:-1], hits[1:])]
    observed = [np.flatnonzero(np.isfinite(uv[ids]).all(axis=1)) for ids in frames]
    if not any(len(i) for i in observed):
        raise ValueError("No observed shuttle points within the hit sequence")
    valid_times = [np.arange(n+1) for n in lengths]
    time_steps = np.full(nmax, 1./fps)
    destination_direction = np.sign(feet[1:, 1] - feet[:-1, 1])
    opposite = (feet[1:, 1]-6.7)*(feet[:-1, 1]-6.7) < 0
    start = np.c_[feet[:-1], np.full(count, 1.65)]
    duration = lengths / fps
    horizontal_velocity = (feet[1:] - feet[:-1]) / duration[:, None] * 1.8
    initial = np.c_[start, horizontal_velocity, 4.9*duration, np.full(count, .16)]
    lower = np.tile([-3,-4,.04,-150,-150,-80,.015], (count,1))
    upper = np.tile([9,18,7,150,150,100,.4], (count,1))

    def residuals(flat):
        parameters = flat.reshape(-1, 7)
        states = flight_positions(parameters, time_steps)
        blocks = []
        for i, ids in enumerate(frames):
            trajectory = states[i, valid_times[i]]
            xyzh = trajectory[observed[i]]
            camera = xyzh @ projection[:, :3].T + projection[:, 3]
            uv_pred = camera[:, :2] / camera[:, 2:]
            error = (uv_pred-uv[ids[observed[i]]]) / 4.
            # Pseudo-Huber on the 2D residual norm, preserving the residual direction.
            ratio_sq = np.sum(error**2, axis=1) / 2.5**2
            robust_scale = np.sqrt(2. / (1. + np.sqrt(1. + ratio_sq)))
            parts = [(error*robust_scale[:, None]).ravel(),
                     1.4 * (trajectory[0, :2]-feet[i]),
                     1.4 * (trajectory[-1, :2]-feet[i+1]),
                     10. * np.minimum(trajectory[:, 2], 0.),
                     np.array([(parameters[i, 6]-.16)/.13])]
            if net_prior and opposite[i]:
                crossings = net_crossings(trajectory)
                if len(crossings):
                    z = crossings[:, 2].min()
                    violation = max(1.524 - z, 0.)
                else:
                    # Encourage the segment to reach the opposite half if no crossing exists.
                    violation = .2 + max(destination_direction[i]*(6.7-trajectory[-1, 1]), 0.)
                parts.append(np.array([8.*violation]))
            blocks.append(np.concatenate(parts))
        if seam_weight:
            for i in range(count-1):
                blocks.append(seam_weight * (states[i, lengths[i]]-states[i+1, 0]))
        return np.concatenate(blocks)

    sizes = [2*len(inds)+4+n+1+1+int(net_prior and cross)
             for inds,n,cross in zip(observed,lengths,opposite)]
    pattern = lil_matrix((sum(sizes)+(3*(count-1) if seam_weight else 0), 7*count), dtype=int)
    row = 0
    for i, size in enumerate(sizes):
        pattern[row:row+size, i*7:(i+1)*7] = 1
        row += size
    if seam_weight:
        for i in range(count-1):
            pattern[row:row+3, i*7:(i+2)*7] = 1
            row += 3
    result = least_squares(residuals, np.clip(initial,lower,upper).ravel(),
                           bounds=(lower.ravel(), upper.ravel()),
                           jac_sparsity=pattern.tocsr(), x_scale=np.tile([2,3,1,10,10,8,.1],count),
                           max_nfev=120, ftol=2e-5)
    states = flight_positions(result.x.reshape(-1,7), time_steps)
    return [states[i,:n+1] for i,n in enumerate(lengths)], result
