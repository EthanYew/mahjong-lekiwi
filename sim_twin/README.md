# sim_twin: a simulated copy of the pickup bench

An Isaac Lab scene of the face-down bench: the SO-101 on the LeKiwi, the standard mat, and face-down tiles at
even-hand14's spots. The aim is to run the real hover and v13 against it and see whether it fails where the arm does
(the plan: ROADMAP.md's sim twin row). It only screens: the arm decides, and nothing here changes the default policy.

It doesn't move the arm. **Don't run Isaac while the arm runs on this machine**: on 2026-11-27 it slowed the bench's
loop to 13-17 Hz.

## Files

| File | Runs in | What |
|---|---|---|
| `spec.py` | either | The numbers the twin copies: tile size and mass, the base's pose over the table, each spot's tile |
| `make_mat.py` | the repo's env | The mat texture, from the owner's straight-down photo |
| `build_usd.py` | Isaac Lab's venv | The tile and mat as USD files, with their physics |
| `scene.py` | Isaac Lab's venv | The scene, with three checks: `--fk-check`, `--drop-test`, `--overview` |
| `assets/` | | What `make_mat.py` and `build_usd.py` wrote |

## Running

From the repo root. Isaac Lab 3.0's venv here is `~/IsaacLabTutorial/.venv` (it has the SO-101 asset):

```bash
python -m sim_twin.make_mat PHOTO.jpg                      # only when the photo changes
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.build_usd   # only when spec.py's tile or mat changes
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --fk-check
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --drop-test
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --overview out.png --renderer ovrtx
```

`--backend newton` (the default) runs in that venv as it is. `--backend physx` needs the `ovphysx` extra or Isaac Sim.
`--renderer newton` (the default) draws only flat colours, and not the mat, the tiles or the arm. Use `ovrtx` for any
picture: it's installed in that venv (2026-12-03, `uv sync --frozen --inexact --extra video --extra ovrtx --extra
ovphysx`; list every extra already in use, so none is removed). `rtx` needs Isaac Sim. OVRTX draws only what is under
`/World/envs/env_0`, so the whole scene lives there.

## What it copies, and from where

- **Arm:** Isaac Lab's SO-101 (`so101_new_calib`, the same model as `mahjong/kinematics.py`). Lerobot degrees are the
  asset's joint angles. `--fk-check` puts its wrist within 0.6 mm of `mahjong.kinematics`, with its axes consistent to
  0.12° across poses (2026-12-03). That needed two fixes found by the check: the asset's root is the URDF base turned
  90° about z and shifted (-15.7, +21.0, +32.6) mm (`scene.ASSET_YAW_TO_URDF`, `ASSET_ROOT_OFFSET_BASE`). The gripper's
  percent-to-radians map is IsaacLabTutorial's example. It isn't checked on this arm yet.
- **Base over the table:** `config.TABLE_Z0` and its slopes put the table 67 mm below the base, pitched 8.1°. The
  twin keeps the table level and pitches the arm instead. Part of that slope may be arm sag, not tilt
  (`spec.BASE_TILT_NOTE`); the replays will show which.
- **Tile:** 35 × 26 × 20 mm (`config.TILE_FACE_M`, `TILE_THICKNESS_M`), 40 g (the owner, 2026-12-03). Green back on
  top, ivory face below; the green layer's 8 mm is a guess. Friction 0.5 is a starting guess. Edges are square; the
  real ones are rounded. `--drop-test`: all 14 dropped from 20 mm land flat and still within 1 s (2026-12-03).
  The downloaded riichi tile (CC-BY-4.0, codeberg.org/amenoasa/mahjong_assets) is too small (21 × 28 × 16.5 mm) and
  visual only, so it isn't used.
- **Mat:** it covers the table, as the real one does. Past the photo's edges the texture repeats along the stripes and
  mirrors across them, so that stretch is made up. The photo is 9.55 px/mm. A second photo with a ruler is 11.44 px/mm, and the first matches it at
  0.835× by stripe hue. Stripes run along base x. Which way round y goes, and which stripe is under which spot, is set
  in step 3 from real wrist frames.
- **Overview (2026-12-03, `--renderer ovrtx`):** rendered from the RealSense's hand-eye pose, the 14 tiles land where
  they do in a real `overview_before.jpg`, rows and spacing alike. Still different:
  - the arm is the asset's yellow, not teal;
  - the tiles look paler;
  - no stripe phase is set;
  - there's none of the desk around the mat.
- **LeKiwi body:** a cylinder, radius 120 mm, behind the arm. Approximate, collision only.
