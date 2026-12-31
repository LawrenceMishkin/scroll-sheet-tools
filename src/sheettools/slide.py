"""Does a traced sheet slide from one papyrus layer to the next, and can it be put back?

A trace can cross the layers at an angle of one or two degrees. Every step looks right, and
carrying it away and back closes, yet after 2000 voxels it lies two or three layers off.
Here the scan is straightened along the sheet. If the sheet stays on its layer, all layers
above and below it run level in that view. Their mean slope is measured in blocks of
200 x 200 voxels, in both directions, and summed up from a place that is trusted. The sum is
the height by which the layers have moved away from the sheet.

    slopes = measure(sheet, step, vol)              slope of the layers along columns and rows, per block
    height = away(slopes, trusted)                  voxels along the front normal, 0 at the trusted blocks
    fixed, first, last = follow(sheet, step, vol, trusted)   the sheet moved back onto its layer
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.ndimage as nd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .render import fill, normals
from .tifxyz import resample, valid

NODE = 20.0  # voxels between nodes while measuring
BLOCK = 10  # nodes
HALF = 36  # voxels looked at above and below the sheet
MIN_FILLED = 0.45


def _block(vol, pts, nrm, ok, r, c):
    inside = ok[r : r + BLOCK, c : c + BLOCK]
    if inside.sum() < MIN_FILLED * BLOCK**2:
        return None
    rows = np.arange(r - 1, min(r + BLOCK + 1, ok.shape[0] - 1), 0.1)
    cols = np.arange(c - 1, min(c + BLOCK + 1, ok.shape[1] - 1), 0.1)
    at = np.meshgrid(rows, cols, indexing="ij")
    if min(at[0].shape) < 40:
        return None
    p, n = (np.stack([nd.map_coordinates(a[..., k], at, order=1, mode="nearest") for k in range(3)], -1) for a in (pts, nrm))
    ends = np.concatenate([(p - HALF * n).reshape(-1, 3), (p + HALF * n).reshape(-1, 3)])
    lo, hi = np.floor(ends.min(0)).astype(int) - 2, np.ceil(ends.max(0)).astype(int) + 3
    box = vol.box(lo[::-1], hi[::-1]).astype(np.float32)
    cut = np.empty((2 * HALF + 1, *at[0].shape), np.float32)
    for i, d in enumerate(range(-HALF, HALF + 1)):
        q = p + d * n - lo
        cut[i] = nd.map_coordinates(box, [q[..., 2], q[..., 1], q[..., 0]], order=1)
    mask = nd.map_coordinates(ok.astype(float), at, order=0, mode="nearest") > 0.5
    # gradients in voxels: 1 between the layers, 2 inside them
    gh, gr, gc = np.gradient(nd.gaussian_filter(cut, (1.5, 2, 2)))
    keep = np.s_[6:-6, 5:-5, 5:-5]
    gh, gr, gc = gh[keep], gr[keep] / 2, gc[keep] / 2
    w = mask[keep[1:]] / (1 + 4 * (gr**2 + gc**2) / (np.abs(gh).mean() + 1e-3) ** 2)
    s = (w * gh * gh).sum()
    if not s > 0:
        return None
    return -(w * gc * gh).sum() / s, -(w * gr * gh).sum() / s


def measure(sheet, step, vol, threads=8):
    """[block rows, block columns, 2]: slope of the layers against the sheet along the columns and along the rows."""
    g = resample(sheet, step, NODE)
    ok = valid(g)
    pts = fill(g, ok)
    nrm = normals(pts, 1.5)
    pts = nd.gaussian_filter(pts, (1, 1, 0), mode="nearest")
    out = np.full((-(-ok.shape[0] // BLOCK), -(-ok.shape[1] // BLOCK), 2), np.nan)
    where = list(np.ndindex(out.shape[:2]))
    with ThreadPoolExecutor(threads) as pool:
        for (r, c), s in zip(where, pool.map(lambda b: _block(vol, pts, nrm, ok, b[0] * BLOCK, b[1] * BLOCK), where)):
            if s is not None:
                out[r, c] = s
    return out


def away(slopes, trusted=None, rounds=12):
    """Height of the layers over the sheet per block, 0 at the trusted blocks (default: the block nearest the middle)."""
    ok = np.isfinite(slopes).all(-1)
    if not ok.any():
        raise ValueError("no block with enough of the sheet in it")
    if trusted is None or not (trusted & ok).any():
        b = np.argwhere(ok)
        trusted = np.zeros(ok.shape, bool)
        trusted[tuple(b[np.linalg.norm(b - b.mean(0), axis=1).argmin()])] = True
    index = np.full(ok.shape, -1)
    index[ok] = np.arange(ok.sum())
    a, b, rise = [], [], []
    for axis, (one, two) in ((0, (np.s_[:, :-1], np.s_[:, 1:])), (1, (np.s_[:-1], np.s_[1:]))):
        k = ok[one] & ok[two]
        a.append(index[one][k])
        b.append(index[two][k])
        rise.append((slopes[..., axis][one][k] + slopes[..., axis][two][k]) / 2 * BLOCK * NODE)
    a, b, rise = map(np.concatenate, (a, b, rise))
    m = ok.sum()
    hold = np.where((trusted & ok)[ok], 4.0, 1e-6)
    d = sp.coo_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[np.arange(len(a)), np.arange(len(a))], np.r_[b, a])), (len(a), m)).tocsr()
    w = np.ones(len(a))
    for _ in range(rounds):  # steps that do not fit their neighbours count less and less
        h = spsolve((d.T @ sp.diags(w**2) @ d + sp.diags(hold)).tocsc(), d.T @ (w**2 * rise))
        w = 1 / np.maximum(np.abs(d @ h - rise) / 3, 1)
    out = np.full(ok.shape, np.nan)
    out[ok] = h
    return out


def to_nodes(height, shape, step):
    """Block heights -> one value per node of the sheet's own lattice."""
    i = nd.distance_transform_edt(~np.isfinite(height), return_distances=False, return_indices=True)
    f = step / NODE
    at = np.meshgrid(*((np.arange(n) * f + 0.5) / BLOCK - 0.5 for n in shape), indexing="ij")
    return nd.gaussian_filter(nd.map_coordinates(height[tuple(i)], at, order=1, mode="nearest"), 2 / f)


def block_mask(nodes, step):
    """Trusted nodes (bool, the sheet's lattice) -> trusted blocks."""
    f = step / NODE / BLOCK
    out = np.zeros([int(np.ceil(((n - 1) * step / NODE + 1) / BLOCK)) for n in nodes.shape], bool)
    r, c = np.nonzero(nodes)
    out[np.minimum((r * f).astype(int), out.shape[0] - 1), np.minimum((c * f).astype(int), out.shape[1] - 1)] = True
    return out


def follow(sheet, step, vol, trusted=None, rounds=3, threads=8):
    """Move the sheet back onto the layer it has at the trusted blocks. Returns (sheet, heights before, heights left)."""
    ok = valid(sheet)
    now, first = sheet, None
    for _ in range(rounds):
        h = away(measure(now, step, vol, threads), trusted)
        first = h if first is None else first
        n = normals(fill(now, ok), 1.5 * NODE / step)
        now = np.where(ok[..., None], now + to_nodes(h, ok.shape, step)[..., None] * n, -1)
    return now, first, away(measure(now, step, vol, threads), trusted)
