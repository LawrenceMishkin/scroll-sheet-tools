"""Check the line carrier and the writing-side test on published sheets (needs a good internet connection).

    python examples/validate_public.py --out out --sheets w043 w044 w045
    python examples/validate_public.py --out out --scroll PHerc0814 --only carry --sheets all

Line carrier: one level line is taken from a published sheet as if it had been drawn by
hand, carried up and down through the raw scan, and compared with the published sheet at
the other heights. "Unchanged" is the same line simply copied to those heights.

Writing side: in a rolled scroll the writing faces the axis, so the published geometry
gives the right answer, and the fibre test, which never sees the axis, is compared with it.
Every sheet is also tested turned over, because the published ones all face the same way.
On PHerc0814 the answer comes from ink instead: on the 11 sheets in INK_ON_FRONT a detector
reading of the front matches the published 2.4 um ink map and a reading of the back does not.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from sheettools import carry, render, side, tifxyz
from sheettools.volume import Volume, fetch

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
TAIL = "-masked-fast-q1-c64-v0.3.2.vcd3d.zarr"
SCROLLS = {  # scan and the ending of the published meshes that belong to it
    "PHerc0139": ("20250728140407-9.362um-1.2m-113keV", "20250728140407-9.362um.tifxyz/"),
    "PHerc0814": ("20250804134230-9.362um-1.2m-113keV", "20250804134230-9.362um.tifxyz/"),
    "PHerc0841": ("20250821151531-9.366um-1.2m-113keV", "20250821151531-9.366um.tifxyz/"),
    "PHerc0009B": ("20250521125136-8.640um-1.2m-116keV", "20250521125136-8.64um.tifxyz/"),
}
INK_ON_FRONT = """20250925182632 20250925204843 20250925212701 20250925222237 20250926051122 20250926165636
20250926203608 20250928235953 20250929040153 20250930083742 20251001060526""".split()  # PHerc0814


def fetch_sheets(scroll, names, folder: Path):
    """Download the low-resolution tifxyz of each named sheet; "all" = every published sheet of the scroll."""
    def listing(prefix, delimiter=""):
        u = f"{BUCKET}/?list-type=2&max-keys=1000&prefix={prefix}&delimiter={delimiter}"
        return [k for k in re.findall(r"<(?:Key|Prefix)>([^<]+)<", fetch(u).decode()) if k != prefix]

    mesh = SCROLLS[scroll][1]
    folders = listing(f"{scroll}/segments/", "/")
    if names == ["all"]:
        homes = {f.split("/")[2]: f for f in folders}
    else:
        homes = {n: next(f for f in folders if f"-{n}_" in f or f.split("/")[2].startswith(n)) for n in names}
    for name, home in homes.items():
        keys = [k for k in listing(home + "mesh/") if mesh in k]
        if not keys:
            continue
        name = name.split("-")[0] if names == ["all"] else name
        target = folder / f"{name}.tifxyz"
        target.mkdir(parents=True, exist_ok=True)
        for k in keys:
            f = target / k.rsplit("/", 1)[1]
            if f.name in ("x.tif", "y.tif", "z.tif", "meta.json") and not f.exists():
                half = f.with_suffix(f".{os.getpid()}.part")  # several parts may run side by side
                half.write_bytes(fetch(f"{BUCKET}/{k}"))
                half.replace(f)
        yield name, *tifxyz.read(target)


def level_line(sheet, z):
    """x, y where each column of the sheet crosses height z (nan where it does not)."""
    ok = tifxyz.valid(sheet)
    h = np.where(ok, sheet[..., 2], np.nan)
    cross = (h[:-1] - z) * (h[1:] - z) <= 0
    r = cross.argmax(0)
    c = np.arange(sheet.shape[1])
    t = (z - h[r, c]) / (h[r + 1, c] - h[r, c])
    p = sheet[r, c, :2] * (1 - t)[:, None] + sheet[r + 1, c, :2] * t[:, None]
    p[~cross.any(0)] = np.nan
    return p


def longest_run(ok):
    edge = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    runs = edge.reshape(-1, 2)
    return runs[(runs[:, 1] - runs[:, 0]).argmax()] if len(runs) else (0, 0)


def distance(points, line):
    dense = np.concatenate([line[:-1] + (line[1:] - line[:-1]) * t for t in np.linspace(0, 1, 20)[:-1]])
    return cKDTree(dense).query(points)[0]


def check_carry(vol, sheet, step, reach, length, at=0.5, window=carry.WINDOW):
    ok = tifxyz.valid(sheet)
    z = np.where(ok, sheet[..., 2], np.nan)
    if np.nanmean(np.abs(np.diff(z, axis=1))) > np.nanmean(np.abs(np.diff(z, axis=0))):
        sheet, ok = sheet.transpose(1, 0, 2), ok.T  # this one is stored lying on its side
    z0 = int(np.quantile(sheet[ok][:, 2], at))
    heights = np.arange(-reach, reach + 1, 50)
    truth = {d: level_line(sheet, z0 + d) for d in heights}
    a, b = longest_run(np.all([np.isfinite(t).all(-1) for t in truth.values()], 0))
    n = int(length / step)
    if b - a < n + 20:
        return None
    a = (a + b - n) // 2
    zs, p, q = carry.carry(vol, truth[0][a : a + n], z0, reach, reach, window=window)
    rows = []
    for d in heights[heights != 0]:
        k = int(np.flatnonzero(zs == z0 + d)[0]) if (zs == z0 + d).any() else int(np.abs(zs - z0 - d).argmin())
        line = level_line(sheet, zs[k])[a - 10 : a + n + 10]
        line = line[np.isfinite(line).all(-1)]
        rows.append((int(d), distance(p[k], line), distance(p[zs == z0][0], line)))
    return z0, zs, p, rows, truth[0][a : a + n], level_line(sheet, zs[-1])[a : a + n]


def picture(vol, p, zs, k, drawn, truth, path, size=360, zoom=3):
    """Raw level slice with the carried line (red), the unchanged line (blue) and the published sheet (green)."""
    c = p[k][len(p[k]) // 2].astype(int)
    lo = c - size // 2
    a = vol.box((zs[k], lo[1], lo[0]), (zs[k] + 1, lo[1] + size, lo[0] + size))[0]
    im = Image.fromarray(a).convert("RGB").resize((size * zoom, size * zoom), Image.LANCZOS)
    both = Image.new("RGB", (2 * size * zoom + 8, size * zoom), (255, 255, 255))
    both.paste(im, (0, 0))
    d = ImageDraw.Draw(im)
    for line, colour, w in ((truth[np.isfinite(truth).all(-1)], (70, 255, 90), 7), (drawn, (80, 140, 255), 3), (p[k], (255, 60, 50), 3)):
        q = (line - lo) * zoom
        q = q[(q > -200).all(-1) & (q < size * zoom + 200).all(-1)]
        d.line([tuple(v) for v in q], fill=colour, width=w)
    both.paste(im, (size * zoom + 8, 0))
    both.save(path)


def check_side(vol, sheet, step, windows, ink=None):
    """ink = 1 or -1: the ink is known to be on the front or the back; None: take the face that looks to the axis."""
    ok = tifxyz.valid(sheet)
    out = []
    for w in side.test_sheet(sheet, step, vol, windows):
        if not w.clear:
            continue
        if ink:
            out.append((w, w.difference * ink > 0))
            continue
        s = tifxyz.resample(sheet, step, 20.0)
        g = s[w.row : w.row + side.WINDOW, w.column : w.column + side.WINDOW]
        v = tifxyz.valid(g)
        n = render.normals(render.fill(g, v), 1.0)[v].mean(0)
        near = ok & (np.abs(sheet[..., 2] - w.z) < 100)
        ring = sheet[near][:, :2]
        axis = (ring.min(0) + ring.max(0)) / 2  # middle of this winding at this height
        inward = float((n[:2] * (axis - g[v].mean(0)[:2])).sum()) > 0
        out.append((w, (w.difference > 0) == inward))
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--scroll", choices=SCROLLS, default="PHerc0139")
    a.add_argument("--sheets", nargs="+", default=["w043", "w044", "w045"], help="names or time stamps of published sheets, or: all")
    a.add_argument("--part", type=int, nargs=2, default=(0, 1), metavar=("K", "N"), help="only every N-th sheet, starting with K")
    a.add_argument("--out", type=Path, default=Path("out"))
    a.add_argument("--reach", type=int, default=200, help="voxels up and down")
    a.add_argument("--length", type=int, default=1200, help="length of the line in voxels")
    a.add_argument("--window", type=float, default=carry.WINDOW, help="voxels to both sides of the line that the carrier compares")
    a.add_argument("--windows", type=int, default=4)
    a.add_argument("--only", choices=["carry", "side"])
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    vol = Volume(f"{BUCKET}/{a.scroll}/volumes/{SCROLLS[a.scroll][0]}{TAIL}", threads=32)
    results = {}
    for i, (name, sheet, step) in enumerate(fetch_sheets(a.scroll, a.sheets, a.out / "sheets")):
        if i % a.part[1] != a.part[0]:
            continue
        r = results[name] = {}
        if a.only != "side":
            t = time.time()
            c = check_carry(vol, sheet, step, a.reach, a.length, window=a.window)
            if c is None:
                print(name, "carry: no unbroken stretch long enough")
            else:
                z0, zs, p, rows, drawn, truth = c
                r["carry"] = [dict(height=d, carried_within_8=float((e < 8).mean()), unchanged_within_8=float((u < 8).mean()), carried_median=float(np.median(e)), unchanged_median=float(np.median(u))) for d, e, u in rows]
                for q in r["carry"]:
                    print(f"{name} carry {q['height']:+5d}: within 8 voxels {q['carried_within_8']:.0%} (unchanged line {q['unchanged_within_8']:.0%}), median distance {q['carried_median']:.1f} ({q['unchanged_median']:.1f})")
                picture(vol, p, zs, len(zs) - 1, drawn, truth, a.out / f"{a.scroll}_{name}_carried.png")
                print(f"{name} carry: line at z {z0}, {time.time() - t:.0f} s with download", flush=True)
        if a.only != "carry":
            ink = 1 if name in INK_ON_FRONT else None
            if a.scroll != "PHerc0139" and ink is None:
                print(name, "writing side: no independent answer known here")
                continue
            s = check_side(vol, sheet, step, a.windows, ink) + check_side(vol, sheet[:, ::-1], step, a.windows, ink and -ink)
            r["side"] = [dict(**w.as_dict(), right=bool(g)) for w, g in s]
            print(f"{name} writing side: {sum(g for _, g in s)} of {len(s)} clear windows right (half of them turned over)", flush=True)
    (a.out / f"results_{a.scroll}_{a.part[0]}.json").write_text(json.dumps(results, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
