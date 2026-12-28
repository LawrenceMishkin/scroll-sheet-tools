"""Find letter-size marks made of thin, even strokes in ink pictures of a sheet.

Works on the output of any ink detector. Running it on both faces of the same sheet
gives an estimate of the false-mark rate: the back of a roll normally has no writing.
A mark found this way is a candidate, not a letter.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.ndimage as nd

from .render import normals
from .tifxyz import valid

PIXEL = 0.0374  # mm; pictures are resampled to this


@dataclass
class Mark:
    score: float
    row: float  # nodes of the sheet
    column: float
    height_mm: float
    width_mm: float
    stroke_length_mm: float
    stroke_width_mm: float
    ink: float
    around: float
    x: float = 0
    y: float = 0
    z: float = 0
    nx: float = 0
    ny: float = 0
    nz: float = 0

    def as_dict(self):
        return asdict(self)


def find(pictures: list[np.ndarray], mask: np.ndarray, pixel_mm: float, threshold: float = 0.42) -> list[Mark]:
    """pictures: ink maps of one face scaled so that 0 = no ink and 1 = sure ink (one or more detectors)."""
    f = pixel_mm / PIXEL
    small = [nd.zoom(np.where(mask, p, 0).astype(np.float32), f, order=1) if abs(f - 1) > 1e-3 else np.where(mask, p, 0) for p in pictures]
    ok = nd.zoom(mask.astype(np.float32), f, order=1) > 0.5 if abs(f - 1) > 1e-3 else mask
    level = nd.gaussian_filter(np.mean(small, 0), 1.2)
    lowest = np.min(small, 0)
    parts, _ = nd.label(level > threshold)
    out = []
    for k, box in enumerate(nd.find_objects(parts)):
        h, w = ((s.stop - s.start) * PIXEL for s in box)
        if not (1.7 < h < 4.6 and 0.8 < w < 5.5):
            continue
        cut = tuple(slice(max(s.start - 14, 0), s.stop + 14) for s in box)
        blob = parts[cut] == k + 1
        inside = nd.distance_transform_edt(np.pad(blob, 1))[1:-1, 1:-1] * PIXEL
        stroke, widest = 4 * inside[blob].mean(), 2 * inside.max()
        length = blob.sum() * PIXEL**2 / stroke
        if not (0.4 < stroke < 1.15 and widest < 1.5 and length > 3.2):
            continue
        wide = nd.binary_dilation(blob, iterations=12)
        ring = wide & ~nd.binary_dilation(blob, iterations=5) & ok[cut] & (parts[cut] == 0)
        if ring.sum() < 100 or ok[cut][wide].mean() < 0.7:
            continue
        around, ink = float(level[cut][ring].mean()), float(lowest[cut][blob].mean())
        if ink < 0.38 or around > 0.2:
            continue
        cy, cx = ((s.start + s.stop) / 2 / f for s in box)
        out.append(Mark(length * (ink - around) * stroke / widest, cy, cx, h, w, length, stroke, ink, around))
    return sorted(out, key=lambda m: -m.score)


def place(marks: list[Mark], sheet: np.ndarray, pixels_per_node: float) -> list[Mark]:
    """Fill in scan position and front normal; row and column become node numbers."""
    from .render import fill

    ok = valid(sheet)
    pts = fill(sheet, ok)
    n = normals(pts, 1.0)
    for m in marks:
        m.row, m.column = m.row / pixels_per_node, m.column / pixels_per_node
        r, c = min(int(m.row), ok.shape[0] - 1), min(int(m.column), ok.shape[1] - 1)
        m.x, m.y, m.z = (float(v) for v in pts[r, c])
        m.nx, m.ny, m.nz = (float(v) for v in n[r, c])
    return marks
