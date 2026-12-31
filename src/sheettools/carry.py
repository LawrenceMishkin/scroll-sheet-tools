"""Carry one hand-drawn line up and down through the scan.

You trace a sheet once, on one level slice. The profile of the scan across the line
is matched on the next slice (4 voxels further), the sideways shift is chosen by
dynamic programming along the line, and the reference profile slowly adapts.
The result is a sheet that can be opened in VC3D.
"""
from __future__ import annotations

import csv

import numpy as np
import scipy.ndimage as nd
from scipy.spatial import cKDTree

from .volume import Volume

STEP_ALONG = 4.0  # voxels between points of the line
STEP_Z = 4  # voxels between slices
WINDOW = 18.0  # the profile reaches this many voxels to both sides of the line
SHIFTS = np.arange(-6, 6.1, 0.75)


def read_line(path) -> np.ndarray:
    """CSV with x,y in voxels, one point per row, in order along the sheet; a header row is optional."""
    rows = []
    with open(path, newline="", encoding="utf8") as f:
        for r in csv.reader(f):
            try:
                rows.append((float(r[0]), float(r[1])))
            except (ValueError, IndexError):
                if rows:
                    raise ValueError(f"{path}: cannot read row {r}") from None
    if len(rows) < 8:
        raise ValueError(f"{path}: need at least 8 points")
    return np.array(rows)


def _even(p, index=None, n=None):
    index = np.arange(len(p)) if index is None else index
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.arange(0, s[-1], STEP_ALONG) if n is None else np.arange(n) * STEP_ALONG + np.median(s - index * STEP_ALONG)
    q = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
    if n is not None:
        lo, hi = t < 0, t > s[-1]
        e0 = (p[0] - p[4]) / np.linalg.norm(p[0] - p[4])
        e1 = (p[-1] - p[-5]) / np.linalg.norm(p[-1] - p[-5])
        q[lo] = p[0] + e0 * (-t[lo])[:, None]
        q[hi] = p[-1] + e1 * (t[hi] - s[-1])[:, None]
    return q


def _unloop(p):
    index = np.arange(len(p))
    while True:
        k = [(abs(i - j), min(i, j), max(i, j)) for i, j in cKDTree(p).query_pairs(3.2) if 4 < abs(i - j) < 120]
        if not k:
            return p, index
        _, i, j = max(k)
        p = np.concatenate([p[: i + 1], p[j:]])
        index = np.r_[index[: i + 1], index[j:]]


def _normal(p):
    g = nd.gaussian_filter1d(np.gradient(p, axis=0), 5, axis=0)
    g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
    return np.c_[-g[:, 1], g[:, 0]]


def _profile(image, origin, p, n, window, extra=0):
    k = round((window + extra) / 0.75)
    d = np.arange(-k, k + 1) * 0.75
    return nd.map_coordinates(image, [p[:, 1, None] + d * n[:, 1, None] - origin[1], p[:, 0, None] + d * n[:, 0, None] - origin[0]], order=1, mode="nearest")


def _run(slices, origin, p, window, keep=0.8, stiffness=0.05):
    """Follow p through a list of slices; the first slice is the one the line was drawn on."""
    out, ref, count = [], None, len(p)
    for image in slices:
        a = nd.gaussian_filter(image.astype(np.float32), 0.8)
        n = _normal(p)
        if ref is None:
            ref = _profile(a, origin, p, n, window)
            out.append((p.copy(), np.ones(count)))
            continue
        wide = _profile(a, origin, p, n, window, 6)
        cost = np.empty((count, len(SHIFTS)))
        t = ref - ref.mean(1, keepdims=True)
        f = lambda q: nd.gaussian_filter1d(q, 4, mode="nearest")  # noqa: E731
        for j in range(len(SHIFTS)):
            b = wide[:, j : j + ref.shape[1]]
            b = b - b.mean(1, keepdims=True)
            cost[:, j] = f((t * b).sum(1)) / np.sqrt(f((t * t).sum(1)) * f((b * b).sum(1)) + 1e-3)
        best = cost.copy()
        back = np.zeros(cost.shape, int)
        penalty = stiffness * (SHIFTS[:, None] - SHIFTS[None]) ** 2 / 0.5625
        for i in range(1, count):
            q = best[i - 1][None] - penalty
            back[i] = q.argmax(1)
            best[i] += q.max(1)
        path = [best[-1].argmax()]
        for i in range(count - 1, 0, -1):
            path.append(back[i][path[-1]])
        path = np.array(path[::-1])
        quality = cost[np.arange(count), path]
        p = p + nd.gaussian_filter1d(SHIFTS[path], 2)[:, None] * n
        p, index = _unloop(p)
        p = _even(p, index, count)
        ref = keep * ref + (1 - keep) * _profile(a, origin, p, _normal(p), window)
        out.append((p.copy(), quality))
    return out


def carry(vol: Volume, line: np.ndarray, z: int, up: int = 200, down: int = 200, margin: int = 150, window: float = WINDOW):
    """Follow `line` (x, y at height z) to z - up and z + down.

    Returns heights [H], points [H, N, 2] (x, y) and match quality [H, N] (1 = same profile).
    """
    up, down = up // STEP_Z * STEP_Z, down // STEP_Z * STEP_Z
    lo = np.floor(line.min(0) - margin).astype(int)
    hi = np.ceil(line.max(0) + margin).astype(int)
    zs = np.arange(z - up, z + down + 1, STEP_Z)
    slices = []
    for a in range(0, len(zs), 20):
        part = zs[a : a + 20]
        b = vol.box((part[0] - 1, lo[1], lo[0]), (part[-1] + 2, hi[1], hi[0])).astype(np.float32)
        slices += [b[i : i + 3].mean(0).astype(np.uint8 if vol.dtype == np.uint8 else np.float32) for i in range(0, b.shape[0] - 2, STEP_Z)]
    k = up // STEP_Z
    start = _even(np.asarray(line, float))
    above = _run(slices[k::-1], lo, start, window)
    below = _run(slices[k:], lo, start, window)
    both = above[::-1] + below[1:]
    return zs, np.stack([b[0] for b in both]), np.stack([b[1] for b in both])


def as_sheet(zs, points, quality=None, min_quality: float = 0.0, step: int = 20) -> np.ndarray:
    """Every 20th voxel in both directions as [rows, columns, 3]; rows run with z."""
    a, b = step // STEP_Z, int(step // STEP_ALONG)
    p = points[::a, ::b]
    sheet = np.concatenate([p, np.broadcast_to(zs[::a, None, None], (*p.shape[:2], 1))], -1).astype(float)
    if quality is not None and min_quality > 0:
        sheet[nd.uniform_filter(quality, (5, 9))[::a, ::b] < min_quality] = -1
    return sheet
