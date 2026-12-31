# PHerc0826: marks on the back of the papyrus

`PHerc0826_back_side_false_marks.csv` lists 530 places where published ink detectors draw a letter-size
mark of thin strokes on the **back** of an automatically traced sheet of PHerc0826
(volume `20250821151701`, 9.362 um). The back of a roll normally carries no writing, so these are presumed
false marks. They are meant as hard negatives when training or testing ink models.

| column | meaning |
|---|---|
| `rank` | order by `score` |
| `x, y, z` | position in voxels of the 9.362 um volume |
| `nx, ny, nz` | unit normal of the sheet, pointing out of the marked (back) face |
| `height_mm, width_mm` | size of the mark |
| `stroke_length_mm, stroke_width_mm` | total length and mean width of its strokes |
| `mean_detector_level, level_around` | detector level on the mark and round it (0 = none, 1 = sure) |
| `score` | length x contrast x evenness, as in `sheettools marks` |
| `in_reserved_top_third` | 1 = z >= 11280, the top third of the scan as counted here. Leave these out of training; `sheettools patches` skips them unless told otherwise |

`PHerc0826_back_side_surfaces.npz` holds the sheet round every mark: `surfaces[i]` belongs to line i of the table
and is a grid of 21 x 21 points (x, y, z in voxels, 20 voxels apart, -1 where there is no sheet). It is needed because
the sheets are bent: 120 voxels (1.1 mm) from the mark, a flat cut is off the papyrus by 16 voxels in the median
and by 46 voxels at one mark in ten. With the surfaces every layer of a patch follows the papyrus:

```
sheettools patches data/PHerc0826_back_side_false_marks.csv --surfaces data/PHerc0826_back_side_surfaces.npz \
    --volume $VOL_0826 --out patches
```

This writes stacks of 17 layers of 384 x 384 pixels, the input size of reader-v4, and a mask of where there is papyrus.

**How it was made.** Sheets were traced automatically in 73 blocks of the scan. Both faces were read with
[argus-v3](https://huggingface.co/ruiconte/argus-v3) and
[reader-v4](https://huggingface.co/domenicor046/reader-v4) (both MIT). A mark needs both detectors, a height
of 1.7 to 4.6 mm, strokes 0.4 to 1.15 mm wide and dark papyrus round it.

**Limits.**
- "Presumed" matters. Nobody has checked the marks one by one. A scroll can be written on both sides, and a
  sheet that touches its neighbour can pick up the neighbour's ink. Marks within 150 voxels of any mark on a
  writing side were therefore removed (237 of 767 were dropped by this and a similar distance rule).
- The tracing is automatic and jumps between layers in squeezed places. A few marks may lie on the wrong face.
- The two detectors belong to the same model family, so their agreement is not independent.
- It has not been shown yet that training with this list improves a model.
