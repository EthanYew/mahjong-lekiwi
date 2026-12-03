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
| `scene.py` | Isaac Lab's venv | The scene, with checks `--fk-check`, `--drop-test`, `--overview`, and `--wrist-jobs` (wrist frames at logged joints) |
| `fit_wrist_camera.py` | the repo's env | The wrist camera's model (joint offsets, lens, mount) from checkerboard runs at bench poses |
| `wrist_camera.py` | either | That model in use: the camera's pose for given joints, and the lens (distort a pinhole render, paste the jaws) |
| `jaw_layer.py` | the repo's env | The real jaws cut from bench hover frames, as a layer to paste over sim wrist frames |
| `wrist_sheet.py` | the repo's env | `jobs`: the joints and tiles of real attempts, to render; `sheet`: real, sim and 50/50 side by side |
| `wrist_overlay.py` | the repo's env | Helpers for the above: a session's frames and its scanned tiles |
| `replay.py` | the repo's env | Step 4: real attempts as replay jobs (joints, gripper, tiles), and the report against what really happened |
| `assets/` | | What `make_mat.py`, `build_usd.py`, `fit_wrist_camera.py` and `jaw_layer.py` wrote |

## Running

From the repo root. Isaac Lab 3.0's venv here is `~/IsaacLabTutorial/.venv` (it has the SO-101 asset):

```bash
python -m sim_twin.make_mat PHOTO.jpg                      # only when the photo changes
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.build_usd   # only when spec.py's tile or mat changes
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --fk-check
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --drop-test
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --overview out.png --renderer ovrtx

# the wrist camera (bench sessions are in the main checkout's sessions/: pass --sessions from a worktree)
python -m sim_twin.fit_wrist_camera [--write]               # refit from the gridcal sessions it names
python -m sim_twin.jaw_layer                                # only when the jaws or the camera change
python -m sim_twin.wrist_sheet jobs OUT_DIR                 # joints and tiles of the reference attempts
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT_DIR/jobs.json --renderer ovrtx
python -m sim_twin.wrist_sheet sheet OUT_DIR                # OUT_DIR/sheet.jpg

# replays (step 4): the jaw probe only when the gripper or the tile changes
python -m sim_twin.replay jobs OUT_DIR --sessions ~/Projects/mahjong-lekiwi/sessions
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --jaw-probe OUT_DIR/replay_jobs.json
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --replay OUT_DIR/replay_jobs.json [--only 003,010]
python -m sim_twin.replay report OUT_DIR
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

## Wrist camera (step 3, 2026-12-03)

The wrist frames are v13's input, so the sim's wrist camera has to see the mat, the tiles and the jaws where the real
one does. Where it stands: **tiles land within about 10-30 px of the real frame's at 640 × 480** (15 attempts from
`20261118_221723_bench` and `20261129_100338_bench`, at each attempt's logged first-frame joints). The real jaws are
pasted on. The look is still rough: the sim tiles are paler and square-edged, and the light is flat.

### How the camera is placed

`fit_wrist_camera.py` fits one model to checkerboard frames taken at the bench's own hover poses
(`scripts/grid_capture.py --bench-poses --stations 3`: `20261203_110954_gridcal` and `20261203_112840_gridcal`, 64
frames with the whole board in view, 5 board placements). The RealSense measures the board's pose in each placement;
the model has to project its corners onto the wrist frame. It fits:

- **joint offsets** added to lerobot's readings before forward kinematics (FK: the computed pose from the joints): the
  servo calibration's offsets (below), plus a small extra per joint held near 0 by a 3° prior;
- **the lens**: fx, fy, cx, cy and one radial term k1 (a second term folds the image back on itself past the board's
  reach, and Isaac then tried to allocate a 2 TB camera);
- **the mount**: the camera's pose on the gripper.

| Model | Corner error (median) |
|---|---|
| Plain joints | 45.5 px |
| + the servo calibration's offsets | 12.4 px |
| + extra offsets [2.7, 4.8, 0.8, −4.1]° (used) | **4.5 px** (90th percentile 6.7) |

Holding out each board placement in turn (fit without it, score on it): 5.7, 5.8, 6.1, 5.8 and 9.7 px. The model is
stored as `bench_2026_12_03` in `assets/wrist_camera.json`: joint offsets [2.65, 7.27, −7.35, −6.85]° on pan, shoulder
lift, elbow and wrist flex; fx 331, fy 325, k1 −0.018; mount (−59.9, −2.8, 9.3) mm.

In the scene (`--wrist-jobs`), the camera is posed every frame from the joints through this model, not fixed to the
simulated gripper. Isaac renders a pinhole image a little larger than the frame; `wrist_camera.Lens` bends it into the
real lens's 640 × 480. The simulated gripper is hidden from that camera, and `jaw_layer.py`'s real jaws are pasted over
the frame. Why: the model places the camera right for the board, but it puts the simulated jaws large and coming in from
the top of the frame. The real jaws sit at the same pixels in every frame from 11-18 to 12-03 (the camera rides the
gripper body), so a fixed layer is exact for the hover's opening. A constraint that pinned the fixed jaw's tip to its
pixels made the board fit fail (fx fell to 181), so it's off (`JAW_TIP_WEIGHT = 0`).

### What it found about the arm

**lerobot's joint zero is not the arm model's zero.** In degrees mode lerobot reads 0° at the middle of the range swept
when the servos were calibrated (`motors_bus.py`, `(val − (min+max)/2) · 360/4095`). On this arm's calibration
(`ethan_lekiwi_arm.json`, 2026-10-20) that middle is off the homing pose by shoulder lift +2.5°, elbow −8.1°, wrist flex
−2.7°, pan −0.1°. The tabletop arm, where the FK and the RealSense transform were checked, had all four at 0. Adding
these offsets cut the board fit from 45.5 to 12.4 px; adding them with the opposite sign made it worse (71 px). The
fitted extras push the same way on lift.

What this would mean: at the 11-18 session's hovers the model puts the pincer tip about 27 mm further out, 7 mm to the
side and 11 mm lower than FK says. "Further out" fits October's "the wrist camera reads tiles ~30 mm further out" after
the LeKiwi re-mount (`~/Projects/MahjongBot/lekiwi_return_experiments_2026-10.md` §5). The arm check below measured the
arm itself: it supports the outward shift but puts the tip higher, not lower, so the offsets don't explain why far
spots sit 10-15 mm below FK (`docs/invariant_notes.md`).

This is a camera model at bench poses, not a measurement of the arm:

- **The 11-23 board runs don't fit with it.** `20261123_*_gridcal` (higher poses, rolled wrist, gripper open to 90)
  and 12-03's fit no single model together (31-35 px). Unexplained.
- **Ruled out** as the cause of the pose-dependent error, each by refitting: the RealSense having moved between runs;
  the camera having moved on the gripper; the camera riding the moving jaw (it doesn't: the fixed jaw's tip doesn't
  move in the frame as the gripper opens); the board's square size (the RealSense measures 8.0-8.45 mm, printed 8);
  a scale error on wrist roll; gravity flex as three stiffness terms (no gain on held-out placements).

**The arm check (`scripts/joint_check.py`):** a printed marker on the gripper, watched by the RealSense at 36 hovers,
with the marker's place and the RealSense's pose left free, so it doesn't rest on the stored hand-eye transform. It
compares the plain arm model with offsets on shoulder lift, elbow and wrist flex (pan and roll can't be seen this way).
In `--sim`, with the calibration's offsets built in, it recovers them within 0.5°.

**Run on the arm 2026-12-03 (`20261203_204604_jointcheck`, 30 mm marker on a stick on the fixed jaw, 28 of 34 reachable
poses seen):**

| Model | lift, elbow, wrist flex | held-out error |
|---|---|---|
| Plain arm model | 0, 0, 0 | 3.70 px (about 5 mm) |
| Servo calibration's offsets | +2.5, −8.1, −2.7° | 1.67 px |
| Wrist camera fit's | +7.3, −7.3, −6.9° | 2.11 px |
| Fitted to this run | +1.8, −7.7, −0.1° | **0.95 px** (about 1.3 mm) |

- The elbow is the firm part: −8.1° from the calibration file, −7.7° fitted here, −7.35° from the wrist camera.
- Dropping any quarter of the poses moves the fitted angles by under 1°. Fits on one height, distance or side alone
  differ by several degrees (lift, elbow and wrist flex trade off, and left against right differ by more than their
  standard errors), though the all-pose offsets explain each subset nearly as well. Don't quote single angles to better
  than a few degrees. A term for the stick drooping under gravity changed nothing.
- The fitted offsets put the pincer tip a median x +22, y +3, z +11 mm from FK at these poses.

**Checked against data the fit never saw (the hover corrections).** Every correction is large: the tip, by FK, has to
go a median 40 mm in x and 15 mm in y past the RealSense's detection to be over the tile. (An earlier note here and the
plan said "a few mm": wrong.) Each model was given one fixed sideways aim point on the gripper (2 numbers, since a
person doesn't aim the fixed jaw's tip at the tile) and scored on corrections held out of that fit:

| Corrections | plain | calibration's offsets | fitted offsets | the affine map (6 numbers, no arm model) |
|---|---|---|---|---|
| 27 by gamepad | 15.7 mm | 6.5 mm | 6.2 mm | 4.7 mm |
| 99 from demos | 12.7 mm | 8.2 mm | 7.4 mm | 6.7 mm |

With offsets the aim point comes out about 27 mm sideways of the fixed jaw's tip, plausibly the middle of the open
jaws (not checked). So the offsets explain most of how the correction changes across the mat. The demo rows rest on
joints rebuilt from the grasp point, not recorded ones. Scripts: `checks/` in the session folder.

**The wrist camera's boards don't fully agree.** With lens and mount refitted and these offsets held, the board error is
14.0 px (8.3 px with pan also moved +3°), against 12.4 px for the calibration's and 4.5 px for the wrist fit. The sim
twin keeps the wrist fit.

Putting offsets in `mahjong/kinematics.py` moves every hover and means refitting the RealSense transform and the table
plane; the hover and return corrections would be set aside. That is a `needs-owner` change after Saturday, and the
bench is unchanged.

### What's tested

- Offline, in `tests/test_sim_twin_wrist.py`: the lens model against OpenCV's `projectPoints`, the distort resample,
  the fold-back guard, `pose_base` against FK and the mount, the jaw paste, and the board-fit similarity.
- By eye: the contact sheets (real | sim | 50/50) for 15 attempts. They're re-made with the commands above and not
  kept in the repo.
- Not yet: the jaws while closing (the moving jaw swings, so it needs a layer per opening), tile colour and light,
  and any number for the frame match beyond the eye's 10-30 px.

## Replays (step 4, 2026-12-03)

v13's attempts replayed along their measured joints at 30 Hz, hover to lift: 28 in `20261129_100338_bench` (daylight,
5 bumps; the plan's gate is on 10 of them) and 28 in `20261118_221723_bench` (evening, no bumps, 1 not clean), which no
setting was tuned on. No rendering: this is the physics. One session takes under a minute. Result after two rounds:
**the gate still fails, 6 of the plan's 10 match (it needs 8)**. The sim separates the two sessions but can't call
single attempts.

| | daylight, after round 1 | daylight, now | evening, round 1's setup | evening, now |
|---|---|---|---|---|
| Outcome matches (of 28) | 17 | 19 | 21 | 23 |
| The plan's gate (of 10, needs 8) | 7 | 6 | | |
| Real bumps the sim touches | 4 of 5 | 3 of 5 | | |
| Other attempts the sim touches | 10 of 23 | 7 of 23 | 4 of 28 | 4 of 28 |
| Target lifted | 26 | 27 | 25 | 25 |
| Arm furthest off its recorded joints | 3.2° | 0.9° | 3.2° | 1.9° |

Of the sim's largest neighbour moves, a real bump's is bigger than a clean attempt's in 68% of pairs (50% is chance; it
was 76% after round 1; 5 bumps, so both are rough). Not touched now: 034 at S9 (the sim only grazed it before) and 050
at S13.

How it's set up (`replay.py`'s docstring has the detail):

- **The real bumps were contacts, not pushes.** Every one was a person's `b`. The scans before and after saw no neighbour
  move more than 2 mm, 4.2 mm at 050. So the plan's "neighbour moved > 5 mm" would call them all clean. The sim counts a
  neighbour that moved 1 mm or turned 1°. Sim tiles at rest don't move at all. The threshold was set before the first run.
- **The arm carries the arm check's offsets** (lift +1.8°, elbow −7.7°, wrist flex −0.1°). Without them, a map from the
  RealSense to where the jaws closed has to shrink the mat 13-14% across (the jaws then hit neighbours 14-18 mm on
  every attempt), and a rigid map misses by 13 mm. With them, a rigid map, which keeps the real 51 mm spacing, places
  as well as a free one (4.2 mm held out; 3.6 mm in `20261118_221723`). This is a second check of the offsets, on data
  the arm check never saw.
- **The table is refitted for that arm.** The tip keeps, at every hover and close, the height above config's table
  that the touch-tested arm model gives it: z0 −0.0625, slopes −0.125 and −0.014. Both reference sessions agree to 1 mm,
  and the plane fits every hover and close within 3 mm. With the offsets and config's table, the jaws closed on top of
  the tiles.
- **The target lies where its own jaws closed, half the jaws' slack back.** `--jaw-probe` squeezes a tile at 3 poses
  and finds where it ends in the tool frame (the grip point, the same within 3.2 mm): pressed on the fixed jaw. Before
  the close it lay in the middle of the slack, toward the moving jaw (about 2 mm). The neighbours go at their scanned
  places relative to it. The map alone is good to about 4 mm, and the jaws pass neighbours with a few mm to spare. So
  "lifted" checks the sim's grip and predicts nothing; neighbour contact is what the replay tests.
- **The gripper is driven open of the real readings** (5.9 points in daylight, 4.3 in the evening: the held reading
  differs by session). The sim's travel per point matches the arm's calibrated range (127.5°); where 0% sits doesn't:
  the probe's squeezed tile reads 14.0. Unshifted, the sim's jaws at the real close opening are narrower than a tile.
  The jaws' collision boxes are within about 1.5 mm of their meshes.

**Round 2's three changes**, each a fault found in round 1:

1. The drives had no velocity target, so the sim arm trailed the recorded motion by about 0.1 s (1.4-3°).
2. The wrist runs a little past the asset's joint limit; the limits are widened for replays.
3. Round 1 had the jaws' sides backwards. **`kinematics.pincer_tip`, documented as the fixed jaw's tip, lies on the
   moving jaw's side**: on the sim gripper it falls inside the moving jaw at 20% open, 29 mm off the wrist roll's axis,
   and real wrist frames show the still jaw toward base +y, the other side. So round 1's "every contact is on the fixed
   jaw's side" was wrong (it was the moving jaw's), and its centring change had moved the tile into the fixed jaw.

Changes 1 and 2 moved no outcome in daylight. Change 3 fixed 3 clean attempts' false contacts, stopped the sim arm
being held off its path by the target, and lost one bump (S9). Replays stop here: what's left turns on a few mm of
where each tile lay.

**For the bench, unchecked on the arm:** if `pincer_tip` isn't the fixed jaw's tip, its height is still what the tip
floor and clearances use; in the sim gripper it sits about 5 mm above the lowest jaw tips. Nothing was changed.

Bench-side the replay changes nothing. The arm's offsets and the refitted table are set only in the sim's replay jobs.
`assets/jaw_centre.json` is the probe's output. Tests: `tests/test_sim_twin_replay.py` (the rigid map, the offsets, the
table plane, the gripper drive, the verdict). The Isaac side has no fast test.
