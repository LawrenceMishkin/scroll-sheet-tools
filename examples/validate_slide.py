"""Check the slide test on published sheets (needs a good internet connection).

    python examples/validate_slide.py --out out --scroll PHerc0814

From every published sheet the best unbroken window of 800 x 2400 voxels is taken: as it is, and
after making it slide evenly across the papyrus layers by 45 voxels (two to three layers) in either
direction. Only the first 200 voxels are given as trusted. Written down are the height the test
sees at the far end, 2300 voxels away, and how far the repaired window lies from the published one.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from validate_public import BUCKET, SCROLLS, TAIL, fetch_sheets

from sheettools import render, slide, tifxyz
from sheettools.volume import Volume

ROWS, COLS, SLIDE = 40, 120, 45.0


def best_window(sheet, filled=0.97):
    ok = tifxyz.valid(sheet).astype(float)
    if ok.shape[0] < ROWS or ok.shape[1] < COLS:
        return None
    s = np.pad(ok.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = s[ROWS:, COLS:] - s[:-ROWS, COLS:] - s[ROWS:, :-COLS] + s[:-ROWS, :-COLS]
    if n.max() < filled * ROWS * COLS:
        return None
    all_ = np.argwhere(n >= max(filled * ROWS * COLS, n.max() - 1))
    r, c = all_[len(all_) // 2]
    return sheet[r : r + ROWS, c : c + COLS]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--scroll", choices=SCROLLS, default="PHerc0814")
    a.add_argument("--sheets", nargs="+", default=["all"])
    a.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"))
    a.add_argument("--out", type=Path, default=Path("out"))
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    vol = Volume(f"{BUCKET}/{a.scroll}/volumes/{SCROLLS[a.scroll][0]}{TAIL}", threads=16)
    rows = []
    for i, (name, sheet, step) in enumerate(fetch_sheets(a.scroll, a.sheets, a.out / "sheets")):
        if i % a.part[1] != a.part[0]:
            continue
        ok = tifxyz.valid(sheet)
        z = np.where(ok, sheet[..., 2], np.nan)
        if np.nanmean(np.abs(np.diff(z, axis=1))) > np.nanmean(np.abs(np.diff(z, axis=0))):
            sheet = sheet.transpose(1, 0, 2)  # stored lying on its side
        w = best_window(tifxyz.resample(sheet, step, slide.NODE))
        if w is None:
            print(a.scroll, name, "no unbroken window", flush=True)
            continue
        t = time.time()
        ok = tifxyz.valid(w)
        n = render.normals(render.fill(w, ok), 1.5)
        first = np.zeros(ok.shape, bool)
        first[:, : slide.BLOCK] = True
        trusted = slide.block_mask(first, slide.NODE)
        for made in (0.0, SLIDE, -SLIDE):
            moved = np.where(ok[..., None], w + np.linspace(0, made, COLS)[None, :, None] * n, -1)
            fixed, seen, left = slide.follow(moved, slide.NODE, vol, trusted)
            off = lambda s: np.abs(((s - w) * n).sum(-1))  # noqa: E731
            end = np.s_[:, -20:]
            r = dict(scroll=a.scroll, sheet=name, made_to_slide=made, seen_at_far_end=-np.nanmedian(seen[:, -2:]),
                     far_end_off_before=np.median(off(moved)[end][ok[end]]), far_end_off_after=np.median(off(fixed)[end][ok[end]]),
                     within_8_before=100 * (off(moved)[ok] < 8).mean(), within_8_after=100 * (off(fixed)[ok] < 8).mean())
            rows.append({k: round(float(v), 1) if isinstance(v, (float, np.floating)) else v for k, v in r.items()})
            print(" ".join(str(v) for v in rows[-1].values()), f"{time.time() - t:.0f} s", flush=True)
    if rows:
        with open(a.out / f"slide_{a.scroll}_{a.part[0]}.csv", "w", newline="", encoding="utf8") as f:
            c = csv.DictWriter(f, rows[0])
            c.writeheader()
            c.writerows(rows)


if __name__ == "__main__":
    main()
