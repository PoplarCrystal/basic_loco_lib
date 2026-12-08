# WalkandRun motion data (BONES-SEED)

The 17 NPZ files previously distributed here were derived from **BONES-SEED**
by Bones Studio. They are not distributed with this repository: the BONES-SEED
license prohibits public mirrors and redistribution. Obtain the source from
Bones Studio under its terms and regenerate the files locally.

## Source

- Dataset page: <https://bones.studio/datasets/seed>
- Official download: <https://huggingface.co/datasets/bones-studio/seed>
- Archive: `g1.tar.gz` (G1-retargeted CSV clips)
- License: <https://bones.studio/info/seed-license>
- Access: gated; sign in and accept the license before downloading.

BONES-SEED's official G1 export is already retargeted to the Unitree G1 and is
sampled at 120 Hz. Each source CSV contains the root translation (cm), root
Euler angles (deg), and the 29 G1 joint angles (deg) in the SDK joint order.
No additional human-to-robot IK retargeting is performed by this repository.

## Clips used by the previous release

| Clip (source CSV and output NPZ stem) | Frames at 50 Hz | Duration (s) |
|---|---:|---:|
| `arc_jog_left_loop_002__A029` | 345 | 6.88 |
| `arc_walk_left_loop_001__A029` | 621 | 12.40 |
| `idle_turn_270_001__A048` | 298 | 5.94 |
| `idle_turn_360_001__A047` | 371 | 7.40 |
| `jog_arc_cw_loop_004__A045` | 443 | 8.84 |
| `jog_backward_loop_002__A022` | 287 | 5.72 |
| `jog_backward_loop_003__A023` | 285 | 5.68 |
| `jog_forward_loop_003__A021` | 401 | 8.00 |
| `jog_forward_loop_003__A022` | 286 | 5.70 |
| `step_rotate_idle_000_002__A026` | 260 | 5.18 |
| `walk_arc_cw_loop_002__A046` | 291 | 5.80 |
| `walk_backward_loop_001__A022` | 520 | 10.38 |
| `walk_backward_loop_001__A024` | 729 | 14.56 |
| `walk_forward_loop_002__A022` | 455 | 9.08 |
| `walk_forward_loop_002__A024` | 482 | 9.62 |
| `walk_sideway_left_loop_002__A021` | 713 | 14.24 |
| `walk_sideway_right_loop_001__A022` | 630 | 12.58 |

## Regeneration

The known conversion chain is:

1. Download and extract the official archive:

   ```bash
   huggingface-cli download bones-studio/seed g1.tar.gz \
       --repo-type dataset --local-dir <download_dir>
   tar -xzf <download_dir>/g1.tar.gz -C <bones_csv_dir>
   ```

2. Convert each official CSV to the headerless 36-column format expected by
   `scripts/mimic/csv_to_npz.py`. BONES-SEED uses root translation in
   centimeters, Euler XYZ angles in degrees, and joint angles in degrees. The
   `robot_retargeter` converter normalizes those to meters, an XYZW quaternion,
   and radians:

   ```bash
   python scripts/convert_bones_to_lafan1.py \
       --input-root <bones_csv_dir> \
       --output-root <lafan_csv_dir>
   ```

   See <https://github.com/ccrpRepo/robot_retargeter> for that converter.

3. Replay the normalized CSV at 120 Hz and record the 50 Hz NPZ. Repeat for
   every clip, changing the input and output names:

   ```bash
   python scripts/mimic/csv_to_npz.py \
       --input_file <lafan_csv_dir>/walk_forward_loop_002__A022.csv \
       --input_fps 120 --output_fps 50 --backend newton \
       --output_name data/amp/WalkandRun/walk_forward_loop_002__A022.npz
   ```

   Use `--backend newton` for Newton/Warp tasks and `--backend physx` for
   PhysX tasks. The ordering embedded in the NPZ must match the task backend.

The previously distributed files were produced with the AMP_mjlab
`scripts/csv_to_npz.py` pipeline and then post-processed: `body_quat_w` was
converted from WXYZ to XYZW, and `ordering=newton`, `quaternion_order=xyzw`,
`root_name=pelvis`, `joint_names`, and `body_names` were added. The in-repo
`scripts/mimic/csv_to_npz.py` above records the backend ordering and name lists
directly, so it is the supported regeneration path.

## Expected NPZ schema

| Key | Shape | Notes |
|---|---|---|
| `fps` | `(1,)` | Output frame rate, 50 Hz. |
| `joint_pos` | `(T, 29)` | G1 joint positions (rad). |
| `joint_vel` | `(T, 29)` | G1 joint velocities (rad/s). |
| `body_pos_w` | `(T, 30, 3)` | Body positions in world frame (m). |
| `body_quat_w` | `(T, 30, 4)` | Body quaternions, XYZW order. |
| `body_lin_vel_w` | `(T, 30, 3)` | Body linear velocities in world frame (m/s). |
| `body_ang_vel_w` | `(T, 30, 3)` | Body angular velocities in world frame (rad/s). |
| `ordering` | scalar string | `newton` or `physx`; must match the task. |
| `quaternion_order` | scalar string | `xyzw`; optional but recommended. |
| `root_name` | scalar string | `pelvis`; optional, defaults to body 0. |
| `joint_names` | `(29,)` | Joint names for the arrays. |
| `body_names` | `(30,)` | Body names for the arrays. |

Do not commit the generated NPZ files. `data/amp/**/*.npz` is ignored by Git;
keep your local copies out of the repository.
