"""Cut training patches from the scan at listed positions, e.g. the back-side false marks in data/.

Each patch is a stack of flat layers [depth, height, width] centred on the mark and
square to the sheet: layer order runs from back to front along the normal in the table,
rows run with z as far as the sheet allows. All ink labels are zero for a false mark.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import scipy.ndimage as nd

from .volume import Volume


def read_table(path) -> list[dict]:
    with open(path, newline="", encoding="utf8") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def frame(normal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(down, right, normal) in x, y, z with down as close to +z as possible and down x right = normal."""
    n = np.asarray(normal, float)
    if np.linalg.norm(n) < 0.5:
        raise ValueError("no normal for this position")
    n = n / np.linalg.norm(n)
    down = np.array([0, 0, 1.0]) - n[2] * n
    down /= np.linalg.norm(down)
    return down, np.cross(n, down), n


def cut(vol: Volume, centre, normal, size: int = 256, depth: int = 65) -> np.ndarray:
    down, right, n = frame(normal)
    a = np.arange(size) - (size - 1) / 2
    d = np.arange(depth) - (depth - 1) / 2
    p = np.asarray(centre, float) + d[:, None, None, None] * n + a[None, :, None, None] * down + a[None, None, :, None] * right
    q = p[..., ::-1]
    lo = np.floor(q.reshape(-1, 3).min(0)).astype(int) - 1
    hi = np.ceil(q.reshape(-1, 3).max(0)).astype(int) + 2
    out = nd.map_coordinates(vol.box(lo, hi), np.moveaxis(q - lo, -1, 0), order=1, output=np.float32)
    return np.rint(out).astype(vol.dtype) if np.issubdtype(vol.dtype, np.integer) else out


def cut_table(vol: Volume, table: list[dict], out, size: int = 256, depth: int = 65, limit: int | None = None, reserved: bool = False) -> int:
    """Write patch_00000.npy ... and index.json. Rows flagged in_reserved_top_third are skipped unless reserved=True."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for r in table:
        if limit is not None and len(index) >= limit:
            break
        if r.get("in_reserved_top_third") and not reserved:
            continue
        normal = [r["nx"], r["ny"], r["nz"]]
        if np.linalg.norm(normal) < 0.5:
            continue
        name = f"patch_{len(index):05d}.npy"
        np.save(out / name, cut(vol, [r["x"], r["y"], r["z"]], normal, size, depth))
        index.append(dict(file=name, label="no ink", **r))
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf8")
    return len(index)
