"""Which face of a traced sheet carries the writing? Decided from the papyrus fibres, not from ink.

On the writing side of a Herculaneum roll the fibres run level (along the roll's
length, at right angles to the scroll axis z); on the back they run upright. The
two faces of the sheet are sampled, the fibre directions measured, and the shares
of level fibres compared.

Result per window:
    difference > 0   the front (see render.py for the convention) is the writing side
    difference < 0   the back is the writing side
    clear            |difference| >= 0.027 and tilt < 25 degrees; other windows should not be used
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.ndimage as nd

from .render import layers, normals, upsample
from .tifxyz import resample, valid
from .volume import Volume

MIN_DIFFERENCE = 0.027
MAX_TILT = 25.0
WINDOW = 42  # nodes of 20 voxels


@dataclass
class Window:
    row: int
    column: int
    x: float
    y: float
    z: float
    difference: float
    tilt: float
    two_way: float
    clear: bool

    def as_dict(self):
        return asdict(self)


def _fibres(stack: np.ndarray, mask: np.ndarray, level: float):
    """Fibre directions (degrees) and weights on the face at the low-index end of a 25-layer stack."""
    smooth = nd.gaussian_filter(stack, (1, 1, 1))
    rise = np.gradient(smooth, axis=0)
    mid = smooth[9:17].argmax(0) + 9
    z = np.arange(25)[:, None, None]
    surface = nd.uniform_filter(np.where((z <= mid) & (z >= mid - 9), rise, -1e3).argmax(0).astype(np.float32), 5)
    i, j = np.mgrid[: surface.shape[0], : surface.shape[1]]
    face = np.mean([nd.map_coordinates(stack, [surface + t, i, j], order=1) for t in (0, 1)], 0)
    m = nd.binary_erosion((stack[12] > level) & mask, iterations=3)
    if m.sum() < 30000:
        return None
    face = face - nd.gaussian_filter(face, 8)
    gy, gx = np.gradient(nd.gaussian_filter(face, 1.2))
    w = np.hypot(gx, gy)
    keep = m & (w > np.percentile(w[m], 60))
    return np.degrees(np.arctan2(gy[keep], gx[keep])) + 90, w[keep]


def judge(stack: np.ndarray, mask: np.ndarray, z_nodes: np.ndarray, level: float = 90):
    """(difference, tilt, two_way) for a 25-layer stack ordered from back to front; None if too little papyrus."""
    gr, gc = np.gradient(np.where(z_nodes > 0, z_nodes, np.nan).astype(float))
    k = np.isfinite(gr) & np.isfinite(gc)
    if k.sum() < 30:
        return None
    axis = np.degrees(np.arctan2(np.median(gr[k]), np.median(gc[k])))
    faces = [_fibres(q, mask, level) for q in (stack[::-1], stack)]
    if any(f is None for f in faces):
        return None
    t = np.concatenate([f[0] for f in faces])
    w = np.concatenate([f[1] for f in faces])
    c4 = (w * np.exp(4j * np.radians(t))).sum()
    grid = np.degrees(np.angle(c4)) / 4
    lev = axis + 90
    c = min((grid + 90 * j for j in range(4)), key=lambda q: abs((q - lev + 90) % 180 - 90))
    tilt = (c - lev + 90) % 180 - 90
    share = [float((w * (np.cos(2 * np.radians(t - c)) > 0)).sum() / w.sum()) for t, w in faces]
    return share[0] - share[1], float(tilt), float(abs(c4) / w.sum())


def test_sheet(sheet: np.ndarray, step: float, vol: Volume, windows: int = 6, level: float = 90) -> list[Window]:
    """Judge up to `windows` separate, well-filled windows of a sheet."""
    sheet = resample(sheet, step, 20.0)
    ok = valid(sheet)
    n = WINDOW
    full = nd.uniform_filter(ok.astype(float), n, mode="constant")
    out: list[Window] = []
    while len(out) < windows:
        r, c = np.unravel_index(full.argmax(), full.shape)
        if full[r, c] < 0.25:
            break
        full[max(r - n, 0) : r + n, max(c - n, 0) : c + n] = 0
        a, b = max(r - n // 2, 0), max(c - n // 2, 0)
        g = sheet[a : a + n, b : b + n]
        if min(g.shape[:2]) < 10:
            continue
        pts, mask = upsample(g, 20)
        s = layers(vol, pts, normals(pts), mask, range(-12, 13))
        res = judge(np.floor(s), mask, g[..., 2], level)
        if res is None:
            continue
        d, tilt, two = res
        x, y, z = g[valid(g)].mean(0)
        out.append(Window(int(a), int(b), float(x), float(y), float(z), float(d), tilt, two, abs(tilt) < MAX_TILT and abs(d) >= MIN_DIFFERENCE))
    return out


def verdict(windows: list[Window]) -> str:
    clear = [w for w in windows if w.clear]
    front = sum(w.difference > 0 for w in clear)
    if not clear or front * 2 == len(clear):
        return "undecided"
    return "front" if front * 2 > len(clear) else "back"
