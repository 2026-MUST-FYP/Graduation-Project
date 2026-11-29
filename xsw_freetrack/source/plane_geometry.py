"""FreeTrack Fig. 4 geometry approximation used in this project."""
import numpy as np


def project(projection, xyz):
    camera = np.c_[xyz,np.ones(len(xyz))] @ projection.T
    return camera[:,:2]/camera[:,2:]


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
    foot_pixels = project(projection, np.c_[feet, np.zeros(len(feet))])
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
            assert np.allclose(project(projection, xyz[valid]), uv[valid], atol=1e-7)
        output.append(xyz)
    return output


