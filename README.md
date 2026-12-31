# scroll-sheet-tools

Small command-line tools for traced papyrus sheets in [Vesuvius Challenge](https://scrollprize.org) scans.
They read the public volumes straight from the web, need no GPU, and use the `tifxyz` format of VC3D for input and output.

| command | what it does |
|---|---|
| `sheettools carry` | you draw **one** line along a sheet on one level slice; it follows that sheet up and down and writes a `tifxyz` |
| `sheettools side` | tells which face of a sheet is the **writing side**, from the papyrus fibres, without looking at ink |
| `sheettools slide` | tells whether a traced sheet **slides from one papyrus layer to the next**, how far, and moves it back |
| `sheettools flatten` | flattens a sheet so that lengths on the picture are lengths on the papyrus |
| `sheettools marks` | finds letter-size marks of thin strokes in ink pictures, on the front and on the back as a control |
| `sheettools patches` | cuts training patches from the scan at the positions of a table, layer by layer along the bent sheet |

It also holds a table of **530 presumed false marks** from the back of PHerc0826 for use as hard negatives, see [`data/`](data/README.md).

![one line carried through the scan](examples/carried_line.png)

## Install

Python 3.12 or newer.

```
git clone https://github.com/LawrenceMishkin/scroll-sheet-tools
cd scroll-sheet-tools
pip install .
```

## Use

`$VOL` is a scan: the web address of a public `...vcd3d.zarr`, a local OME-Zarr, or a `.npy` array (z, y, x).

```
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr

# line.csv: x,y in voxels, points in order along the sheet, drawn at z = 5138
sheettools carry line.csv --volume $VOL --z 5138 --up 200 --down 200 --out sheet.tifxyz
sheettools side sheet.tifxyz --volume $VOL
sheettools slide sheet.tifxyz --volume $VOL --trusted 0 43 0 10 --out fixed.tifxyz   # rows 0-43, columns 0-10 are known to be right
sheettools flatten sheet.tifxyz --out flat.tifxyz

# ink pictures of the sheet from any detector, 0 = no ink, 255 = sure ink
sheettools marks flat.tifxyz --front ink_front.png --back ink_back.png --out marks.csv

# hard negatives; use the PHerc0826 volume here
sheettools patches data/PHerc0826_back_side_false_marks.csv --surfaces data/PHerc0826_back_side_surfaces.npz --volume $VOL_0826 --out patches --limit 20
```

"Front" means the side that faces you when the sheet is shown with row 0 on top and column 0 on the left
(in right-handed coordinates). `marks` expects pictures with the same number of pixels per sheet node in both directions.

## How well it works

All checks use sheets published by the Vesuvius Challenge as the answer, and the raw scans at 8.6 to 9.4 um.

**Line carrier.** One level line, 600 to 800 voxels long, was taken from a published sheet as if drawn by hand,
carried up and down, and compared with the published sheet at the new height. "Copied" is the same line without carrying.
The settings were chosen before on other data and were the same for all scrolls. Points within 8 voxels (about 75 um) of the published sheet:

| scroll | sheets | 50 voxels (0.5 mm) away: carried / copied | 100 voxels (0.9 mm) | 150 voxels (1.4 mm) | worst sheet at 100 voxels |
|---|---|---|---|---|---|
| PHerc0139, w040 to w050 | 11 | 95 % / 67 % | 89 % / 48 % | 83 % / 33 % | 76 % |
| PHerc0814 | 12 | 96 % / 45 % | 91 % / 28 % | 86 % / 17 % | 61 % |
| PHerc0009B | 16 | 93 % / 63 % | 87 % / 36 % | 81 % / 23 % | 59 % |
| PHerc0841 | 3 | 54 % / 27 % | 44 % / 15 % | 46 % / 10 % | 27 % |

For PHerc0814, PHerc0009B and PHerc0841 every published sheet was tried; nine more had no unbroken stretch long enough.
An earlier run on 11 PHerc0139 sheets with lines from another part of the scan gave 98, 95 and 88 %; the row above is the one that the script below repeats.
The carrier compares 18 voxels of papyrus on both sides of the line (`--window`). 64 voxels was also tried on all 42 sheets and was worse
on PHerc0139, PHerc0814 and PHerc0009B (at 150 voxels 66, 79 and 73 %), so 18 stays the default.
PHerc0841 is a failure: the papyrus there is torn into loose strands and leans strongly from one height to the next.
Every single result is in [`examples/line_carrier_results.csv`](examples/line_carrier_results.csv). One example per scroll:

![the same test on four scrolls](examples/four_scrolls.jpg)

**Writing side.** The test looks only at fibres, so ink and geometry can serve as independent answers. Windows it calls unclear are left out.

| scroll | the right answer comes from | clear windows right | sheets right |
|---|---|---|---|
| PHerc0139 | geometry: in a roll the writing faces the axis | 75 of 75 (7 unclear) | 30 of 30 |
| PHerc0139, sheets turned over | the answer has to change | 30 of 30 | |
| PHerc0814 | ink: the face whose reading matches the published 2.4 um ink map | 55 of 55 (11 unclear) | 11 of 11 |

The cut-offs had been set earlier on patches of 10 of the PHerc0139 sheets. On the other 20 sheets it was right in 47 of 47 windows,
and in 20 of 20 turned over. Nothing was changed for PHerc0814.

Run the same checks yourself (they download scan data):

```
python examples/validate_public.py --out out                                  # three sheets of PHerc0139, both checks
python examples/validate_public.py --out out --scroll PHerc0814 --sheets all --only carry --length 700 --reach 150
```

The second line repeats the PHerc0814 row of the table; the other rows work the same way (for PHerc0139 with `--sheets w040 w041 ... w050`).

## Limits

- `carry` can slip to a neighbouring sheet where sheets are torn or pressed together. It reports a match quality, but a
  good match is no proof. Look at the result on a few slices.
- `side` needs about 8 x 8 mm of fairly flat sheet. It marks unclear windows and leaves them out. Its papyrus level
  (90) fits the 9.4 um, 113 keV volumes; use `--papyrus-level` for others.
- `flatten` is meant for pieces up to about 20 000 nodes.
- A mark found by `marks` is a candidate, not a letter. Always compare with the back.
- Remote reading works for the `vcd3d.zarr` volumes. For other remote volumes, use a local copy.

## Tests

```
pip install ".[test]"
pytest
```

They run offline on made-up data in about 40 seconds.

## Licence and credits

Code and table: [MIT](LICENSE). The scans, the published sheets and the scan slices in the picture above are from the
Vesuvius Challenge open data, CC BY-NC 4.0; the scan data itself is not included here. Volumes are decoded with
[vc-delta3d](https://github.com/ScrollPrize/vc-delta3d) (MIT). The code was written with AI coding assistants.
