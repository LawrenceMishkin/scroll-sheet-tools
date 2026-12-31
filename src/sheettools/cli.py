"""Command line: sheettools side | carry | flatten | marks | patches"""
from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from . import __version__, tifxyz


def _side(a):
    from . import side
    from .volume import Volume

    vol = Volume(a.volume)
    for path in a.sheets:
        sheet, step = tifxyz.read(path)
        w = side.test_sheet(sheet, step, vol, a.windows, a.papyrus_level)
        clear = sum(x.clear for x in w)
        front = sum(x.clear and x.difference > 0 for x in w)
        if a.json:
            print(json.dumps(dict(sheet=str(path), writing_side=side.verdict(w), windows=[x.as_dict() for x in w])))
        else:
            print(f"{path}: writing side = {side.verdict(w)}  ({front} of {clear} clear windows say front; {len(w)} windows looked at)")


def _carry(a):
    from . import carry
    from .volume import Volume

    zs, p, q = carry.carry(Volume(a.volume), carry.read_line(a.line), a.z, a.up, a.down)
    sheet = carry.as_sheet(zs, p, q, a.min_quality)
    tifxyz.write(a.out, sheet, 20.0)
    print(f"{a.out}: heights {zs[0]} to {zs[-1]}, {tifxyz.valid(sheet).sum()} nodes; match quality at top / bottom {np.median(q[0]):.2f} / {np.median(q[-1]):.2f}")


def _flatten(a):
    from .flatten import flatten

    sheet, step = tifxyz.read(a.sheet)
    flat, info = flatten(sheet, step)
    tifxyz.write(a.out, flat, step)
    print(f"{a.out}: {info['nodes_out']} nodes; picture length / true length (5, 50, 95 %): before {info['before']}, after {info['after']}")


def _picture(path, zero, full):
    if str(path).endswith(".npy"):
        p = np.load(path).astype(np.float32)
    else:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        p = np.asarray(Image.open(path).convert("F"), np.float32)
    return (p - zero) / (full - zero)


def _marks(a):
    from . import marks

    sheet, step = tifxyz.read(a.sheet)
    rows = []
    for face, files in (("front", a.front), ("back", a.back or [])):
        if not files:
            continue
        pics = [_picture(f, a.zero, a.full) for f in files]
        per = pics[0].shape[1] / sheet.shape[1]
        if any(p.shape != pics[0].shape for p in pics) or abs(pics[0].shape[0] / sheet.shape[0] / per - 1) > 0.05:
            sys.exit(f"the {face} pictures must all have the shape of the sheet (same number of pixels per node)")
        ok = np.kron(tifxyz.valid(sheet), np.ones((int(np.ceil(per)),) * 2, bool))
        r, c = (np.minimum((np.arange(n) / per * np.ceil(per)).astype(int), m - 1) for n, m in zip(pics[0].shape, ok.shape))
        found = marks.place(marks.find(pics, ok[np.ix_(r, c)], step * a.voxel_um / 1000 / per), sheet, per)
        print(f"{face}: {len(found)} marks, best scores {[round(float(m.score), 2) for m in found[:5]]}")
        rows += [dict(face=face, **m.as_dict()) for m in found]
    if a.out:
        with open(a.out, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, ["face", *marks.Mark.__dataclass_fields__])
            w.writeheader()
            w.writerows([{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows])


def _patches(a):
    from . import patches
    from .volume import Volume

    surfaces = patches.read_surfaces(a.surfaces) if a.surfaces else None
    n = patches.cut_table(Volume(a.volume), patches.read_table(a.table), a.out, a.size, a.depth, a.limit, a.include_reserved, surfaces)
    print(f"{n} patches of {a.depth} x {a.size} x {a.size} voxels in {a.out}" + ("" if a.surfaces else " (flat cuts; give --surfaces to follow the bent sheet)"))


def main(argv=None):
    p = argparse.ArgumentParser(prog="sheettools", description="Tools for traced papyrus sheets in Vesuvius Challenge scans")
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="command", required=True)
    vol = dict(required=True, help="scan: https://... or s3://... of a public .vcd3d.zarr, a local OME-Zarr, or a .npy")

    q = s.add_parser("side", help="which face of a sheet is the writing side (from the fibres)")
    q.add_argument("sheets", nargs="+", help="tifxyz folders")
    q.add_argument("--volume", **vol)
    q.add_argument("--windows", type=int, default=6)
    q.add_argument("--papyrus-level", type=float, default=90, help="scan value above which a voxel counts as papyrus")
    q.add_argument("--json", action="store_true")
    q.set_defaults(run=_side)

    q = s.add_parser("carry", help="carry one hand-drawn line up and down")
    q.add_argument("line", help="CSV with x,y in voxels, points in order along the sheet")
    q.add_argument("--volume", **vol)
    q.add_argument("--z", type=int, required=True, help="height the line was drawn at")
    q.add_argument("--up", type=int, default=200, help="voxels towards smaller z")
    q.add_argument("--down", type=int, default=200, help="voxels towards larger z")
    q.add_argument("--min-quality", type=float, default=0.0, help="leave out nodes whose match is worse than this (0 to 1)")
    q.add_argument("--out", required=True, help="tifxyz folder to write")
    q.set_defaults(run=_carry)

    q = s.add_parser("flatten", help="flatten a sheet to true lengths")
    q.add_argument("sheet")
    q.add_argument("--out", required=True)
    q.set_defaults(run=_flatten)

    q = s.add_parser("marks", help="letter-size marks of thin strokes in ink pictures, front against back")
    q.add_argument("sheet")
    q.add_argument("--front", nargs="+", required=True, help="ink picture(s) of the front, one per detector")
    q.add_argument("--back", nargs="+", help="ink picture(s) of the back")
    q.add_argument("--zero", type=float, default=0, help="picture value that means no ink")
    q.add_argument("--full", type=float, default=255, help="picture value that means sure ink")
    q.add_argument("--voxel-um", type=float, default=9.362)
    q.add_argument("--out", help="CSV to write")
    q.set_defaults(run=_marks)

    q = s.add_parser("patches", help="cut training patches at the positions of a table")
    q.add_argument("table", help="CSV with x, y, z, nx, ny, nz")
    q.add_argument("--volume", **vol)
    q.add_argument("--out", required=True)
    q.add_argument("--surfaces", help=".npz with the sheet round each mark, so that the layers follow it")
    q.add_argument("--size", type=int, default=384)
    q.add_argument("--depth", type=int, default=17)
    q.add_argument("--limit", type=int)
    q.add_argument("--include-reserved", action="store_true", help="also use rows in the top third reserved by the prize rules")
    q.set_defaults(run=_patches)

    a = p.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
