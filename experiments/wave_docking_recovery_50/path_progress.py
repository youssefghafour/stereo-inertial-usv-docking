"""Continuous progress on a holonomic route, preserving planned rotations/cusps."""
import math

import numpy as np


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def limit_translation(velocity, forward, reverse, sway):
    """Respect the existing axis limits without changing the demanded direction."""
    velocity = np.asarray(velocity, float).copy()
    bounds = np.array([forward if velocity[0] >= 0 else reverse, sway], float)
    # An explicitly forbidden axis remains zero (e.g. pure sideways recovery).
    velocity[bounds <= 0] = 0.
    ratio = np.divide(bounds, np.abs(velocity), out=np.full(2, np.inf),
                      where=np.abs(velocity) > 1e-12)
    return velocity * min(1., float(np.min(ratio)))


def route_target(path, pose, index=0, lookahead=.55):
    """Project onto the remaining translation leg instead of visiting every pixel.

    Progress cannot cross a deliberate rotation or direction-reversal cusp until
    that manoeuvre is reached. Lookahead ends at sharp corners, following the
    polyline rather than cutting directly across the next bend.
    """
    path, pose = np.asarray(path, float), np.asarray(pose, float)
    if path.ndim != 2 or path.shape[1] != 3 or not len(path) or not np.isfinite(path).all():
        raise ValueError('Invalid route')
    if pose.shape != (3,) or not np.isfinite(pose).all():
        raise ValueError('Invalid boat pose')
    delta = np.diff(path[:, :2], axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    products = np.sum(delta[:-1]*delta[1:], axis=1)
    cusps = np.r_[False, products < -.5*lengths[:-1]*lengths[1:]]
    index = int(np.clip(index, 0, len(path)-1))
    while index < len(path)-1:
        if lengths[index] < 1e-9:
            end = index + 1
            while end < len(path)-1 and lengths[end] < 1e-9:
                end += 1
            # Preserve the old follower's 0.20 rad lookahead heading window:
            # smaller prefix turns can be tracked while translating. Requiring
            # return to its old anchor would recreate the passed-waypoint bug.
            turn = np.sum(np.abs(wrap(np.diff(path[index:end+1, 2]))))
            if turn <= .20:
                index = end
                continue
            if (abs(float(wrap(path[end, 2]-pose[2]))) <= .10 and
                    np.linalg.norm(path[end, :2]-pose[:2]) <= .12):
                index = end
                continue
            return dict(index=index, target_index=end, target=path[end].copy(),
                        projection=path[index].copy(), mode='rotation')

        # Vectorised search keeps long, densely sampled routes inexpensive.
        barriers = np.flatnonzero((lengths[index+1:] < 1e-9) | cusps[index+1:])
        end = index+1+int(barriers[0]) if len(barriers) else len(path)-1
        ids = np.arange(index, end)
        u = np.clip(np.sum((pose[:2]-path[ids, :2])*delta[ids], axis=1)/lengths[ids]**2, 0., 1.)
        projected = path[ids, :2] + u[:, None]*delta[ids]
        nearest = int(np.argmin(np.linalg.norm(projected-pose[:2], axis=1)))
        index, fraction = int(ids[nearest]), float(u[nearest])
        projection = np.r_[projected[nearest], path[index, 2] + fraction*wrap(path[index+1, 2]-path[index, 2])]
        if (index == end-1 and fraction >= 1.-1e-8 and
                np.linalg.norm(path[end, :2]-pose[:2]) <= .12):
            index = end
            continue

        remaining = lookahead
        for j in range(index, end):
            begin = fraction if j == index else 0.
            available = (1.-begin)*lengths[j]
            if remaining <= available:
                f = begin + remaining/lengths[j]
                target = np.r_[path[j, :2]+f*delta[j], path[j, 2]+f*wrap(path[j+1, 2]-path[j, 2])]
                return dict(index=index, target_index=j+1, target=target,
                            projection=projection, mode='translation')
            remaining -= available
            if (j+1 < end and np.dot(delta[j], delta[j+1]) <
                    math.cos(.35)*lengths[j]*lengths[j+1]):
                end = j+1
                break
        return dict(index=index, target_index=end, target=path[end].copy(),
                    projection=projection, mode='translation')
    return dict(index=index, target_index=index, target=path[index].copy(),
                projection=path[index].copy(), mode='endpoint')
