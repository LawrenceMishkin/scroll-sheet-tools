"""Read and write tifxyz sheets (x.tif, y.tif, z.tif, meta.json) as used by VC3D.

A sheet is a float array [rows, columns, 3] holding x, y, z in voxels.
Empty nodes have z <= 0 (written as -1).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile


def valid(sheet: np.ndarray) -> np.ndarray:
    return np.isfinite(sheet).all(-1) & (sheet[..., 2] > 0)


def read(path) -> tuple[np.ndarray, float]:
    """Return (sheet, step), step = voxels between neighbouring nodes."""
    path = Path(path)
    sheet = np.stack([tifffile.imread(path / f"{c}.tif") for c in "xyz"], -1).astype(np.float64)
    meta = json.loads((path / "meta.json").read_text(encoding="utf8"))
    scale = meta.get("scale", [0.05, 0.05])
    if abs(scale[0] - scale[1]) > 1e-6 * abs(scale[0]):
        raise ValueError(f"{path}: different row and column scales {scale} are not supported")
    sheet[~valid(sheet)] = -1
    return sheet, 1.0 / float(scale[0])


def write(path, sheet: np.ndarray, step: float = 20.0, name: str | None = None, **extra) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    out = np.where(valid(sheet)[..., None], sheet, -1).astype(np.float32)
    for k, c in enumerate("xyz"):
        tifffile.imwrite(path / f"{c}.tif", out[..., k])
    nodes = out[valid(out)]
    box = [nodes.min(0).tolist(), nodes.max(0).tolist()] if len(nodes) else None
    meta = dict(type="seg", format="tifxyz", uuid=name or path.name.removesuffix(".tifxyz"),
                scale=[1.0 / step, 1.0 / step], bbox=box, **extra)
    (path / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf8")


def resample(sheet: np.ndarray, step: float, new_step: float) -> np.ndarray:
    """Put a sheet on a lattice with another node spacing (linear; holes stay holes)."""
    from scipy.ndimage import map_coordinates

    if abs(step - new_step) < 1e-6:
        return sheet
    ok = valid(sheet)
    f = new_step / step
    r = np.arange(0, sheet.shape[0] - 1 + 1e-6, f)
    c = np.arange(0, sheet.shape[1] - 1 + 1e-6, f)
    at = np.meshgrid(r, c, indexing="ij")
    keep = map_coordinates(ok.astype(float), at, order=1) > 0.999
    out = np.stack([map_coordinates(np.where(ok, sheet[..., k], 0), at, order=1) for k in range(3)], -1)
    out[~keep] = -1
    return out
