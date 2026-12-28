"""Sample the scan in layers along the normal of a sheet (CPU, numpy/scipy only).

Normal convention used everywhere in this package:
    n = (step down the rows) x (step along the columns),   in x, y, z
"front" = the side n points to. In right-handed coordinates that is the side facing
you when the sheet is shown as a picture with row 0 on top and column 0 on the left.
"""
from __future__ import annotations

import numpy as np
import scipy.ndimage as nd

from .tifxyz import valid
from .volume import Volume


def fill(sheet: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Copy the nearest valid node into the holes (so that normals and interpolation work at the rim)."""
    i = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
    return sheet[tuple(i)]


def upsample(sheet: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """(points [H, W, 3], mask [H, W]) with `factor` pixels per node."""
    ok = valid(sheet)
    f = fill(sheet, ok)
    h, w = ok.shape
    at = np.meshgrid(np.arange((h - 1) * factor + 1) / factor, np.arange((w - 1) * factor + 1) / factor, indexing="ij")
    pts = np.stack([nd.map_coordinates(f[..., k], at, order=1, mode="nearest") for k in range(3)], -1)
    return pts, nd.map_coordinates(ok.astype(float), at, order=1, mode="nearest") > 0.999


def normals(pts: np.ndarray, smooth: float = 8.0) -> np.ndarray:
    n = np.cross(np.gradient(pts, axis=0), np.gradient(pts, axis=1))
    if smooth:
        n = nd.gaussian_filter(n, (smooth, smooth, 0), mode="nearest")
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def layers(vol: Volume, pts: np.ndarray, nrm: np.ndarray, mask: np.ndarray, offsets) -> np.ndarray:
    """Scan values at pts + offset * normal -> [len(offsets), H, W] float32 (0 outside the mask)."""
    offsets = np.asarray(offsets, float)
    reach = np.abs(offsets).max() + 2
    p = pts[mask]
    lo = np.floor(p.min(0) - reach).astype(int)[::-1]
    hi = np.ceil(p.max(0) + reach).astype(int)[::-1] + 1
    box = vol.box(lo, hi)
    out = np.zeros((len(offsets), *mask.shape), np.float32)
    n = nrm[mask]
    for k, d in enumerate(offsets):
        q = (p + d * n)[:, ::-1] - lo
        out[k][mask] = nd.map_coordinates(box, q.T, order=1, output=np.float32)
    return out
