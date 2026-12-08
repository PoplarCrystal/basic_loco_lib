# Recovery motion data (LAFAN1)

The NPZ file previously distributed here was derived from the **Ubisoft La
Forge Animation Dataset (LAFAN1)**. It is not distributed with this repository.
LAFAN1 is licensed under CC BY-NC-ND 4.0; redistribution of adapted or converted
motions is not permitted. Obtain LAFAN1 from the official source and regenerate
the file locally for non-commercial use.

## Source

- Dataset: <https://github.com/ubisoft/ubisoft-laforge-animation-dataset>
- License: <https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt>
- Clip: `fallAndGetUp1_subject1`
- Reference: Félix G. Harvey, Mike Yurick, Derek Nowrouzezahrai, and
  Christopher Pal, *Robust Motion In-Betweening*, ACM Transactions on Graphics
  (SIGGRAPH), 39(4), 2020.

## Regeneration

The removed file was generated from a G1-retargeted LAFAN1 CSV sampled at
30 Hz, using source frames 408-1953 (1-indexed, inclusive), and resampled to
50 Hz:

```bash
python scripts/mimic/csv_to_npz.py \
    --input_file <lafan1_g1_csv>/fallAndGetUp1_subject1.csv \
    --input_fps 30 --output_fps 50 --backend newton \
    --frame_range 408 1953 \
    --output_name data/amp/Recovery/fallAndGetUp1_subject1.npz
```

The result is 2575 frames at 50 Hz. Use `--backend physx` for PhysX tasks; the
NPZ ordering must match the task backend. The G1-retargeted LAFAN1 CSV is
itself a derivative of LAFAN1. The retargeting pipeline used to create it is
not included in this repository; use an LAFAN1-to-G1 retargeting pipeline that
you are permitted to use, and do not redistribute the result.

Do not commit the generated NPZ file. `data/amp/**/*.npz` is ignored by Git;
keep your local copy out of the repository.
