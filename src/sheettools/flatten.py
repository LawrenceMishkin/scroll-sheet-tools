"""Flatten a sheet so that distances on the picture are distances on the papyrus.

Stress majorisation on the distances between neighbouring nodes, then resampling on
an even lattice. Keeps the largest connected piece. Meant for pieces up to roughly
20 000 nodes (80 cm2 at 20 voxels and 9.4 um).
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as nd
import scipy.sparse as sp
import scipy.sparse.linalg as sl

from .tifxyz import valid

_NEIGHBOURS = ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0), (2, 2), (2, -2), (3, 3), (3, -3), (0, 4), (4, 0))


def _pairs(sheet, ok, index):
    h, w = ok.shape
    rows, cols = np.mgrid[:h, :w]
    for dr, dc in _NEIGHBOURS:
        length, good, prev = np.zeros((h, w)), np.ones((h, w), bool), (rows, cols)
        for t in range(1, max(abs(dr), abs(dc)) + 1):
            r, c = rows + np.sign(dr) * t, cols + np.sign(dc) * t
            inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            q = (np.clip(r, 0, h - 1), np.clip(c, 0, w - 1))
            good &= inside & ok[q] & ok[prev]
            length += np.linalg.norm(sheet[q] - sheet[prev], axis=-1)
            prev = q
        yield index[good], index[prev][good], length[good]


def flatten(sheet: np.ndarray, step: float = 20.0, rounds: int = 700):
    """Return (flat sheet, info). info holds picture length / true length (5, 50, 95 %) before and after."""
    parts, n = nd.label(valid(sheet))
    if n == 0:
        raise ValueError("empty sheet")
    ok = parts == 1 + int(np.argmax(nd.sum(valid(sheet), parts, range(1, n + 1))))
    h, w = ok.shape
    index = np.full(ok.shape, -1)
    index[ok] = np.arange(ok.sum())
    X = sheet[ok]
    r, c = np.nonzero(ok)
    I, J, D = (np.concatenate(v) for v in zip(*_pairs(sheet, ok, index)))
    keep = D > 0
    I, J, D = I[keep], J[keep], D[keep]
    k, N = 1 / D, len(X)
    L = sp.coo_matrix((np.r_[k, k], (np.r_[I, J], np.r_[J, I])), (N, N)).tocsr()
    solve = sl.splu((sp.diags(np.asarray(L.sum(1)).ravel()) - L + sp.eye(N) * 1e-9).tocsc()).solve
    U = np.c_[c, r] * float(step)
    dist = lambda U: np.linalg.norm(U[I] - U[J], axis=1)  # noqa: E731
    before = np.percentile(dist(U) / D, [5, 50, 95])
    for it in range(rounds):
        pull = (U[I] - U[J]) * (k * D / np.maximum(dist(U), 1e-6))[:, None]
        b = np.stack([np.bincount(I, pull[:, a], N) - np.bincount(J, pull[:, a], N) for a in (0, 1)], 1)
        V = solve(b)
        V -= V.mean(0)
        moved = abs(V - U + U.mean(0)).max()
        U = V
        if moved < 0.02:
            break
    after = np.percentile(dist(U) / D, [5, 50, 95])

    # keep the old row direction level and the old handedness
    kr, kc = ok[:, :-1] & ok[:, 1:], ok[:-1] & ok[1:]
    along = lambda U: (U[index[:, 1:][kr]] - U[index[:, :-1][kr]]).mean(0)  # noqa: E731
    t = along(U)
    a = np.arctan2(t[1], t[0])
    U = U @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]).T
    if np.linalg.det(np.stack([along(U), (U[index[1:][kc]] - U[index[:-1][kc]]).mean(0)])) < 0:
        U[:, 1] = -U[:, 1]
    U = (U - U.min(0)) / step

    out = np.full((int(U[:, 1].max()) + 2, int(U[:, 0].max()) + 2, 3), np.nan)
    for rr in range(h - 1):
        for cc in range(w - 1):
            q = [index[rr, cc], index[rr, cc + 1], index[rr + 1, cc], index[rr + 1, cc + 1]]
            good = [e for e in q if e >= 0]
            tris = [q[:3], [q[1], q[3], q[2]]] if len(good) == 4 else [good] if len(good) == 3 else []
            for tri in tris:
                p = U[tri]
                M = np.array([p[1] - p[0], p[2] - p[0]]).T
                if abs(np.linalg.det(M)) < 1e-6:
                    continue
                x0, y0 = np.ceil(p.min(0) - 1e-6).astype(int)
                x1, y1 = np.floor(p.max(0) + 1e-6).astype(int)
                for yy in range(y0, y1 + 1):
                    for xx in range(x0, x1 + 1):
                        l1, l2 = np.linalg.solve(M, np.array([xx, yy]) - p[0])
                        if l1 >= -1e-6 and l2 >= -1e-6 and l1 + l2 <= 1 + 1e-6:
                            out[yy, xx] = X[tri[0]] * (1 - l1 - l2) + X[tri[1]] * l1 + X[tri[2]] * l2
    out = np.where(np.isfinite(out).all(-1)[..., None], out, -1)
    return out, dict(before=before.round(3).tolist(), after=after.round(3).tolist(), rounds=it + 1, nodes_in=N, nodes_out=int(valid(out).sum()))
