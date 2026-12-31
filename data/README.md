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
- Training with this list darkens the back of PHerc0826, but the model we trained reads another scroll slightly worse. See below.

## Does it help to train with these marks?

Partly. The plan, the test data and the pass mark were written down before any model was trained. **The pass mark was missed.**

[reader-v4](https://huggingface.co/domenicor046/reader-v4) was trained further for 1500 steps (AdamW, learning rate 1e-5; per step three text patches
of PHerc0814, labelled with the published 2.4 um ink map, and two blank patches) in three ways: with text only, with text and **random** patches from the
back of PHerc0826, and with text and patches at the **listed marks**. The last two were done twice with different seeds.
Tested on data none of them was trained on: another PHerc0814 sheet, PHerc0139 sheet w047, and 65 cm2 of the back of PHerc0826 between z 6500 and 8900
(training used other heights). Each model's threshold was set so that all find the same share of the known ink.

| model | back of PHerc0826 lit (should be 0) | text AUC PHerc0814 | text AUC PHerc0139 w047 | blank papyrus lit on these two text sheets |
|---|---|---|---|---|
| published reader-v4 | 3.3 % | 0.812 | 0.894 | 4.9 % / 4.4 % |
| + text only | 4.4 % | 0.836 | 0.866 | 5.8 % / 4.6 % |
| + text and random back patches (two seeds) | 1.2 % / 1.2 % | 0.837 / 0.836 | 0.866 / 0.865 | 6.1 to 6.3 % / 4.4 to 4.5 % |
| + text and the listed marks (two seeds) | **0.7 % / 0.7 %** | 0.827 / 0.827 | 0.858 / 0.857 | 6.5 to 6.7 % / 5.1 % |

- The listed marks remove 78 % of the false light on the back. That leaves 39 % less than random blank papyrus does. Every one of the 27 test pages got darker.
- The pass mark also asked for text AUC not more than 0.01 below the published model on both sheets. On w047 it fell by 0.036. Most of that
  (0.028) also happens with text only, so it comes mainly from training further on one scroll, but the list adds a little.
- On the blank parts of the two other scrolls nothing was gained. The effect is shown for PHerc0826 only.
- So: useful for testing a detector on this scroll and as a small share of a wider training mix; not proven as a general improvement.
  The trained weights are not released.
- The plan asked for about 120 cm2 of test pages; without overlaps only 65 cm2 were left.

![published model and the model trained with the list](before_after.jpg)

The two PHerc0826 rows are the pages with the most false light in the published model. The right column was also trained on PHerc0814 text.
