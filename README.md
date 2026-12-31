# scroll-sheet-tools

Small command-line tools for traced papyrus sheets in [Vesuvius Challenge](https://scrollprize.org) scans.
They read the public volumes straight from the web, need no GPU, and use the `tifxyz` format of VC3D for input and output.

| command | what it does |
|---|---|
| `sheettools carry` | you draw **one** line along a sheet on one level slice; it follows that sheet up and down and writes a `tifxyz` |
| `sheettools side` | tells which face of a sheet is the **writing side**, from the papyrus fibres, without looking at ink |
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
sheettools flatten sheet.tifxyz --out flat.tifxyz

# ink pictures of the sheet from any detector, 0 = no ink, 255 = sure ink
sheettools marks flat.tifxyz --front ink_front.png --back ink_back.png --out marks.csv

# hard negatives; use the PHerc0826 volume here
sheettools patches data/PHerc0826_back_side_false_marks.csv --surfaces data/PHerc0826_back_side_surfaces.npz --volume $VOL_0826 --out patches --limit 20
```

"Front" means the side that faces you when the sheet is shown with row 0 on top and column 0 on the left
(in right-handed coordinates). `marks` expects pictures with the same number of pixels per sheet node in both directions.

## How well it works

Measured on published PHerc0139 sheets in the raw 9.362 um scan. The published sheets were not used to tune the line carrier.

**Line carrier.** On 11 sheets one level line, 600 to 800 voxels long, was taken from the published sheet as if drawn by hand,
carried up and down, and compared with the published sheet at the new height. "Copied" is the same line without carrying.

| distance from the drawn line | points within 8 voxels (75 um), carried | copied | worst single case, carried |
|---|---|---|---|
| 50 voxels (0.5 mm) | 98 % | 48 % | 82 % |
| 100 voxels (0.9 mm) | 95 % | 25 % | 59 % |
| 150 voxels (1.4 mm) | 88 % | 19 % | 58 % |
| 200 voxels (1.9 mm), 3 sheets | 87 % | 6 % | 67 % |

**Writing side.** The fibre test was right in all 75 clear windows on 30 sheets (7 more windows were unclear and left out), and in
all 30 windows of the same sheets turned over, where the answer has to change. Its cut-offs had been set earlier on patches of 10 of
these sheets; on the 20 sheets it had never seen it was right in 47 of 47 and 20 of 20 windows. "Right" means it agrees with the
geometry: in a roll the writing faces the axis.

Run the same checks yourself with `python examples/validate_public.py --out out` (downloads scan data; choose the sheets with `--sheets`).
It picks its own lines and windows, so its numbers will differ a little from the table.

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

They run offline on made-up data in about 20 seconds.

## Licence and credits

Code and table: [MIT](LICENSE). The scans, the published sheets and the scan slices in the picture above are from the
Vesuvius Challenge open data, CC BY-NC 4.0; the scan data itself is not included here. Volumes are decoded with
[vc-delta3d](https://github.com/ScrollPrize/vc-delta3d) (MIT). The code was written with AI coding assistants.
