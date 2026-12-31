"""Cut training patches from the scan at listed positions, e.g. the back-side false marks in data/.

Each patch is a stack of layers [depth, height, width] centred on the mark, seen from the
marked face, layer order running outwards along the normal in the table. All ink labels are
zero for a false mark.

With surfaces (the .npz next to the table) every layer follows the bent sheet. Without them the
layers are flat: use that only for small patches, because a sheet of a carbonised roll leaves a
flat plane quickly.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import scipy.ndimage as nd

from .render import layers, normals, upsample
from .volume import Volume

STEP = 20  # voxels between the nodes of a stored surface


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


def cut(vol: Volume, centre, normal, size: int = 256, depth: int = 17) -> np.ndarray:
    down, right, n = frame(normal)
    a = np.arange(size) - (size - 1) / 2
    d = np.arange(depth) - (depth - 1) / 2
    p = np.asarray(centre, float) + d[:, None, None, None] * n + a[None, :, None, None] * down + a[None, None, :, None] * right
    q = p[..., ::-1]
    lo = np.floor(q.reshape(-1, 3).min(0)).astype(int) - 1
    hi = np.ceil(q.reshape(-1, 3).max(0)).astype(int) + 2
    out = nd.map_coordinates(vol.box(lo, hi), np.moveaxis(q - lo, -1, 0), order=1, output=np.float32)
    return np.rint(out).astype(vol.dtype) if np.issubdtype(vol.dtype, np.integer) else out


def read_surfaces(path) -> np.ndarray:
    """[table row, 21, 21, 3]: the sheet round each mark, x, y, z every 20 voxels, -1 where there is no sheet."""
    with np.load(path) as f:
        return f["surfaces"].astype(np.float32)


def cut_along(vol: Volume, surface, normal, size: int = 384, depth: int = 17) -> tuple[np.ndarray, np.ndarray]:
    """(layers, mask) along the sheet itself, seen from the face the normal points out of."""
    pts, ok = upsample(np.asarray(surface, np.float32), STEP)
    if size > pts.shape[0]:
        raise ValueError(f"these surfaces reach {pts.shape[0]} voxels, not {size}")
    if not ok.any():
        raise ValueError("no sheet at this position")
    n = normals(pts)
    out_of_back = float(n[ok].mean(0) @ np.asarray(normal, float)) < 0
    if out_of_back:
        n, pts, ok = -n[:, ::-1], pts[:, ::-1], ok[:, ::-1]
    a = (pts.shape[0] - size) // 2
    cut_ = (slice(a, a + size), slice(a, a + size))
    if not ok[cut_].any():
        raise ValueError("no sheet at this position")
    s = layers(vol, pts[cut_], n[cut_], ok[cut_], np.arange(depth) - (depth - 1) / 2)
    return (np.rint(s).astype(vol.dtype) if np.issubdtype(vol.dtype, np.integer) else s), ok[cut_]


def cut_table(vol: Volume, table: list[dict], out, size: int = 384, depth: int = 17, limit: int | None = None, reserved: bool = False, surfaces: np.ndarray | None = None) -> int:
    """Write patch_00000.npy ... and index.json; with surfaces also patch_00000_mask.npy (True = on the sheet).

    surfaces must have one entry per table row. Rows flagged in_reserved_top_third are skipped unless reserved=True.
    """
    if surfaces is not None and len(surfaces) != len(table):
        raise ValueError(f"{len(surfaces)} surfaces for {len(table)} table rows")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for k, r in enumerate(table):
        if limit is not None and len(index) >= limit:
            break
        if r.get("in_reserved_top_third") and not reserved:
            continue
        normal = [r["nx"], r["ny"], r["nz"]]
        if np.linalg.norm(normal) < 0.5:
            continue
        name = f"patch_{len(index):05d}.npy"
        if surfaces is None:
            np.save(out / name, cut(vol, [r["x"], r["y"], r["z"]], normal, size, depth))
        else:
            stack, mask = cut_along(vol, surfaces[k], normal, size, depth)
            np.save(out / name, stack)
            np.save(out / name.replace(".npy", "_mask.npy"), mask)
        index.append(dict(file=name, label="no ink", **r))
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf8")
    return len(index)
