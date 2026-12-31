"""How far can one drawn line be carried, and does "it comes back when carried back" prove that it is right?

    python examples/validate_long_carry.py --scroll PHerc0814 --out out

One level line of 500 voxels is taken from every published sheet and carried 800 voxels in steps of
100. After every step it is carried back; points that return to within 5 voxels in every step so far
count as closed. Written down per height: share of points within 8 voxels of the published sheet,
the same for the closed points only, and the share of closed points.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.ndimage as nd
from validate_public import BUCKET, SCROLLS, TAIL, distance, fetch_sheets, level_line, longest_run

from sheettools import carry, tifxyz
from sheettools.volume import Volume

LENGTH, REACH, STEP = 500, 800, 100


def longest_line(sheet, step):
    """Start height and columns of the longest stretch that is unbroken over the whole reach."""
    ok = tifxyz.valid(sheet)
    lo, hi = np.quantile(sheet[ok][:, 2], [0.02, 0.98])
    n, best = int(LENGTH / step), None
    for z in np.arange(int(lo) + 20, int(hi) - REACH - 20, 60):
        whole = [np.isfinite(level_line(sheet, z + d)).all(-1) for d in range(0, REACH + 1, 100)]
        a, b = longest_run(np.all(whole, 0))
        if b - a >= n + 30 and (best is None or b - a > best[0]):
            best = (b - a, int(z), (a + b - n) // 2)
    return best and best[1:]


def stretch(flags, n):
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(flags)), flags.astype(float)) > 0.5


def test(vol, sheet, step):
    ok = tifxyz.valid(sheet)
    z = np.where(ok, sheet[..., 2], np.nan)
    if np.nanmean(np.abs(np.diff(z, axis=1))) > np.nanmean(np.abs(np.diff(z, axis=0))):
        sheet = sheet.transpose(1, 0, 2)  # stored lying on its side
    found = longest_line(sheet, step)
    if found is None:
        return []
    z0, a = found
    n = int(LENGTH / step)
    line = level_line(sheet, z0)[a : a + n]
    closed, rows = None, []
    for z in range(z0, z0 + REACH, STEP):
        zs, p, _ = carry.carry(vol, line, z, 4, STEP)
        start, end = p[zs == z][0], p[zs == z + STEP][0]
        zs, back, _ = carry.carry(vol, end, z + STEP, STEP, 4)
        good = nd.median_filter(distance(back[zs == z][0], start), 9) < 5
        closed = good if closed is None else stretch(closed, len(good)) & good
        truth = level_line(sheet, z + STEP)[max(a - 25, 0) : a + n + 25]
        near = distance(end, truth[np.isfinite(truth).all(-1)]) < 8
        k = stretch(closed, len(near))
        rows.append((z + STEP - z0, 100 * near.mean(), 100 * near[k].mean() if k.any() else np.nan, 100 * k.mean()))
        line = end
    return rows


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--scroll", choices=SCROLLS, default="PHerc0814")
    a.add_argument("--sheets", nargs="+", default=["all"])
    a.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    a.add_argument("--out", type=Path, default=Path("out"))
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    vol = Volume(f"{BUCKET}/{a.scroll}/volumes/{SCROLLS[a.scroll][0]}{TAIL}")
    table = [("scroll", "sheet", "voxels", "within_8", "within_8_of_closed", "closed")]
    for i, (name, sheet, step) in enumerate(fetch_sheets(a.scroll, a.sheets, a.out / "sheets")):
        if i % a.part[1] != a.part[0]:
            continue
        rows = test(vol, sheet, step)
        print(a.scroll, name, " ".join(f"{h}: {v:.0f}/{c:.0f}/{k:.0f}" for h, v, c, k in rows) or "no unbroken stretch", flush=True)
        table += [(a.scroll, name, h, *(f"{v:.1f}" for v in r)) for h, *r in rows]
    with open(a.out / f"long_carry_{a.scroll}_{a.part[0]}.csv", "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(table)


if __name__ == "__main__":
    main()
