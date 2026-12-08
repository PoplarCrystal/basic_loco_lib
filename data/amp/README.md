# AMP motion data

This repository does **not** redistribute third-party motion data. The NPZ
files that were previously stored under `WalkandRun/` and `Recovery/` have been
removed from the current tree and from the public Git history. These
directories now contain provenance and regeneration notes only.

| Directory | Original source | Official download | License |
|---|---|---|---|
| `WalkandRun/` | [BONES-SEED by Bones Studio](https://bones.studio/datasets/seed) | [Hugging Face `bones-studio/seed`](https://huggingface.co/datasets/bones-studio/seed) | [BONES-SEED Dataset License Agreement](https://bones.studio/info/seed-license) |
| `Recovery/` | [Ubisoft La Forge Animation Dataset (LAFAN1)](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) | Same repository | [CC BY-NC-ND 4.0](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt) |

BONES-SEED has its own access eligibility and attribution terms and prohibits
public dataset mirrors and redistribution. The Apache license of its viewer
code does not license the motion data. LAFAN1 is published with noncommercial
and no-derivatives terms; redistribution permission for the converted robot
trajectories has not been established. The repository's Apache-2.0 code license
does not apply to either dataset.

## WalkandRun (BONES-SEED)

The 17 clips used by the AMP style reward are listed in
[WalkandRun/README.md](WalkandRun/README.md), together with the conversion
commands. BONES-SEED's official G1 export is already retargeted to the Unitree
G1; this repository does not perform a custom human-to-robot IK retargeting
step. The conversion is CSV format normalization plus a kinematic replay that
records 50 Hz joint/body states in the backend's ordering.

## Recovery (LAFAN1)

The recovery clip is `fallAndGetUp1_subject1`; see
[Recovery/README.md](Recovery/README.md). Obtain LAFAN1 from the official source
under its license and regenerate the NPZ locally; do not redistribute the
converted trajectory.

## Credits

Locomotion motion capture: Bones Studio, BONES-SEED.
Recovery motion capture: Ubisoft La Forge, LAFAN1.

LAFAN1 reference: Félix G. Harvey, Mike Yurick, Derek Nowrouzezahrai,
and Christopher Pal, *Robust Motion In-Betweening*, ACM Transactions on Graphics
(SIGGRAPH), 39(4), 2020.
