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
| `tile_mesh.py` | either | The tile's visible shape: a box with rounded edges, in two layers |
| `fit_mat.py` | the repo's env | Which way round and where the mat's stripes lie, fitted to real wrist frames (writes `assets/standard_mat.json`) |
| `servo.py` | either | The real arm's readings for its commands: a deadband per joint, fitted to v13's traces (writes `assets/servo.json`) |
| `arm_asset.py` | either | How Isaac Lab's SO-101 asset sits against `mahjong.kinematics`: its root, its gripper's units, its joint limits; shared by `scene.py` and `rl/` |
| `scene.py` | Isaac Lab's venv | The scene, with checks `--fk-check`, `--drop-test`, `--overview`, and `--wrist-jobs` (wrist frames at logged joints) |
| `fit_wrist_camera.py` | the repo's env | The wrist camera's model (joint offsets, lens, mount) from checkerboard runs at bench poses |
| `wrist_camera.py` | either | That model in use: the camera's pose for given joints, and the lens (distort a pinhole render; paste the jaws, older models) |
| `jaw_layer.py` | the repo's env | The real jaws cut from bench hover frames, as a layer to paste over sim wrist frames (layouts before 2026-12-10) |
| `fit_jaw_camera.py` | the repo's env | The camera's pose on the gripper from the real jaws' outlines at several openings (`scripts/jaw_sweep.py`) |
| `wrist_sheet.py` | the repo's env | `jobs`: the joints and tiles of real attempts, to render; `sheet`: real, sim and 50/50 side by side |
| `wrist_overlay.py` | the repo's env | Helpers for the above: a session's frames and its scanned tiles |
| `replay.py` | the repo's env | Step 4: real attempts as replay jobs (joints, gripper, tiles), and the report against what really happened |
| `fit_bench_camera.py` | the repo's env | Step 5: the wrist camera refitted to the bench's own frame-0 tile tops, in the sim's frame |
| `twin.py` | the repo's env | Step 5: `layout` (what the server needs from a reference session), `report` (a twin session against the real ones) |
| `probe.py` | the repo's env (GPU) | Step 5's diagnosis: `mat` (what v13 plans from real and twin frame 0s, mats swapped), `loop` (a closed loop without Isaac: frame 0 warped as a simple arm moves), `jobs` (the twin's frame 0s to render again, for `loop --twin-frames`) |
| `../mahjong/isaac_twin.py` | the repo's env | Step 5: the bench's arm, wrist camera, mat and policy wrapper, as a client of `scene.py --serve` |
| `rl/` | Isaac Lab's venv, mostly | The sim-trained pickup (`docs/sim_rl_pickup.md`): its own README |
| `assets/` | | What `make_mat.py`, `build_usd.py`, the camera fits and `jaw_layer.py` wrote |

## Running

From the repo root. Isaac Lab 3.0's venv here is `~/IsaacLabTutorial/.venv` (it has the SO-101 asset):

```bash
python -m sim_twin.make_mat PHOTO.jpg                      # only when the photo changes
python -m sim_twin.fit_mat                                 # only when the mat or the wrist camera changes
python -m sim_twin.servo fit                               # only when the arm's response changes
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.build_usd   # after any of these, or when spec.py's tile or mat changes
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --fk-check
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --drop-test
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --overview out.png --renderer ovrtx

# the wrist camera (bench sessions are in the main checkout's sessions/: pass --sessions from a worktree)
python -m sim_twin.fit_wrist_camera [--write]               # refit from the gridcal sessions it names
python -m sim_twin.jaw_layer                                # only when the jaws or the camera change
python -m sim_twin.fit_jaw_camera SWEEP_SESSION --model so101_new_calib.xml [--held-out]   # after a jaw sweep
#   --write --sessions ~/Projects/mahjong-lekiwi/sessions   stores it and the tiles' shift: the layouts' camera
python -m sim_twin.wrist_sheet jobs OUT_DIR                 # joints and tiles of the reference attempts
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT_DIR/jobs.json --renderer ovrtx
python -m sim_twin.wrist_sheet sheet OUT_DIR                # OUT_DIR/sheet.jpg
# as the twin sees them (its jaws, tiles in its frame), at the hover and the close:
python -m sim_twin.wrist_sheet jobs OUT_DIR --layout day.json --at-close
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT_DIR/jobs.json --layout day.json --renderer ovrtx --light 0.3

# replays (step 4): the jaw probe only when the gripper or the tile changes
python -m sim_twin.replay jobs OUT_DIR --sessions ~/Projects/mahjong-lekiwi/sessions
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --jaw-probe OUT_DIR/replay_jobs.json
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --replay OUT_DIR/replay_jobs.json [--only 003,010]
python -m sim_twin.replay report OUT_DIR

# closed loop (step 5): the real bench and v13 against the twin; Isaac in one terminal, the bench in another
python -m sim_twin.fit_bench_camera --sessions ~/Projects/mahjong-lekiwi/sessions [--write]   # only when the camera changes
python -m sim_twin.twin layout day.json --session 20261129_100338_bench --sessions ~/Projects/mahjong-lekiwi/sessions
#   --camera bench_frames_2026_12_04   round 2's camera: the sim's jaws hidden, the real hover jaws pasted
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --serve day.json --renderer ovrtx --light 0.3
python scripts/bench.py --sim --twin day.json --face-down --layout even-hand14 --policy pickup_mat_cl_v13 --trials 2 --unattended
python -m sim_twin.twin report sessions/<the new>_bench --sessions ~/Projects/mahjong-lekiwi/sessions

# why v13 drifts in the twin, without Isaac (GPU, no arm session running): docs/sim_twin_step5_findings.md
python -m sim_twin.probe mat --sessions ~/Projects/mahjong-lekiwi/sessions [--out DIR]
python -m sim_twin.probe loop --sessions ~/Projects/mahjong-lekiwi/sessions

# does a change to the scene help, before an Isaac run: render the twin's frame 0s again, then the loop on them
python -m sim_twin.probe jobs --out OUT_DIR
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.scene --wrist-jobs OUT_DIR/jobs.json --layout OUT_DIR/twin_layout.json --renderer ovrtx --light 0.3
python -m sim_twin.probe loop --twin-frames OUT_DIR --steps 150
```

`scene.py --serve ... --mat plain` swaps the striped mat for plain dark ground.

`--backend newton` (the default) runs in that venv as it is. `--backend physx` needs the `ovphysx` extra or Isaac Sim.
`--renderer newton` (the default) draws only flat colours, and not the mat, the tiles or the arm. Use `ovrtx` for any
picture: it's installed in that venv (2026-12-03, `uv sync --frozen --inexact --extra video --extra ovrtx --extra
ovphysx`; list every extra already in use, so none is removed). `rtx` needs Isaac Sim. OVRTX draws only what is under
`/World/envs/env_0`, so the whole scene lives there.

## What it copies, and from where

- **Arm:** Isaac Lab's SO-101 (`so101_new_calib`, the same model as `mahjong/kinematics.py`). Lerobot degrees are the
  asset's joint angles. `--fk-check` puts its wrist within 0.6 mm of `mahjong.kinematics`, with its axes consistent to
  0.12° across poses (2026-12-03). That needed two fixes found by the check: the asset's root is the URDF base turned
  90° about z and shifted (-15.7, +21.0, +32.6) mm (`arm_asset.ASSET_YAW_TO_URDF`, `ASSET_ROOT_OFFSET_BASE`). The gripper's
  percent-to-radians map is IsaacLabTutorial's example. It isn't checked on this arm yet.
- **Base over the table:** `config.TABLE_Z0` and its slopes put the table 67 mm below the base, pitched 8.1°. The
  twin keeps the table level and pitches the arm instead. Part of that slope may be arm sag, not tilt
  (`spec.BASE_TILT_NOTE`); the replays will show which.
- **Tile:** 35 × 26 × 20 mm (`config.TILE_FACE_M`, `TILE_THICKNESS_M`), 40 g (the owner, 2026-12-03). Green back on
  top, ivory face below; the green layer's 5 mm is a guess. Friction 0.5 is a starting guess. Edges are rounded
  (2.5 mm, `tile_mesh.py`) and the plastic glossy; the collider is a plain box. `--drop-test`: all 14 dropped from 20 mm land flat and still within 1 s (2026-12-03).
  The downloaded riichi tile (CC-BY-4.0, codeberg.org/amenoasa/mahjong_assets) is too small (21 × 28 × 16.5 mm) and
  visual only, so it isn't used.
- **Mat:** it covers the table, as the real one does. Past the photo's edges the texture repeats along the stripes and
  mirrors across them, so that stretch is made up. The photo is 9.55 px/mm. A second photo with a ruler is 11.44 px/mm, and the first matches it at
  0.835× by stripe hue. Stripes run along base x. Which way round y goes, and which stripe is under which spot, is fitted
  to real wrist frames (`fit_mat.py`, 2026-12-04: unflipped, shifted -38.5 mm).
- **Overview (2026-12-03, `--renderer ovrtx`):** rendered from the RealSense's hand-eye pose, the 14 tiles land where
  they do in a real `overview_before.jpg`, rows and spacing alike. Still different:
  - the arm is the asset's yellow, not teal;
  - the tiles look paler;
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

### The pose on the gripper, from the jaws (2026-12-10; the layouts' camera since)

`fit_jaw_camera.py` on `20261210_153302_jawsweep` (6 openings, 4 backgrounds), the lens fixed at `bench_2026_12_03`'s:

- **Jaws:** the stock SO-101 gripper meshes overlap the real jaws at 0.967 mean IoU (0.96-0.97 at every opening). The
  camera sits at (−2, 54, −64) mm in the MJCF `gripper` body. Poses up to about 3° and 4 mm away score as well, so
  that's how well the jaws alone pin it. Leaving one opening out barely tests it: the views are nearly the same.
- **Against the 12-04 tile-top mount:** 7 mm and 2° apart.
- **Checkerboards:** 6.8 px with the arm check's offsets, 4.6 px with the board fit's, but only after one rigid move of
  the RealSense's boards (about 5 cm, the RealSense-to-arm error); without it about 110 px, as for the 12-04 mount.
- **Tile tops:** 27 px, against 11.6 px for the 12-04 mount (which was fitted to them). Moving the tiles by
  (−4, −4, −2) mm brings the jaw pose to 12 px, also on frames the shift wasn't fitted to (every other frame). That's
  within the table map's own error (median 3-4 mm). These tops are nearly all from `20261129_100338_bench`;
  `20261118_221723_bench` yields 10, which match neither mount. The mat's stripes, fitted again under this camera
  (`fit_mat.py`, not stored), want 3.5 mm of the same move: separate evidence for it.

**In the scene** (`jaws_2026_12_10`, `own_jaws`), checked with still renders, no closed-loop run:

- The layout moves the tiles and the table by the shift; the mat moves across with them. Older layouts are as before.
- The sim's wrist roll is set back 2.8°: the asset's gripper link is turned that far from the arm model's
  (`--fk-check`). The pasted jaws had hidden it.
- The moving jaw is drawn 0.9° more closed than its joint (drawing only; the grip's physics is unchanged).
- Isaac's jaws against the real outlines at the sweep's six openings: **0.95-0.96 IoU**.
- Tile tops in the rendered frames against the real ones, `20261129_100338_bench` hovers: 12 px, round 2's 16.
- The asset's own camera model is hidden, and its printed parts coloured teal. Still unlike the real frames: the jaws
  render darker (RGB 56, 146, 150 against 81, 189, 195 over the mat), and in bench daylight the real ones have white
  upper faces that the sim's don't.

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

## Closed loop (step 5, 2026-12-04)

`bench.py --sim --twin LAYOUT --face-down` runs the real bench against the twin: the real hover, the real hover
correction, the real `Policy.run` of `pickup_mat_cl_v13` and the real squeeze and lift. Only the arm, the wrist camera
and the mat's detections come from Isaac, over a local socket (`mahjong/isaac_twin.py` is the client, `scene.py --serve`
the server: two processes because Isaac Lab and lerobot have their own torch). Every attempt also writes
`twin_truth.json`: the target (the tile nearest the jaws at the hover), how high it was lifted, and which neighbours
moved more than 5 mm or turned more than 5°. Clean is held, lifted, no neighbour moved.

**Round 2 (2026-12-04, the five fixes below built, then one run): the twin now picks, and the gate still fails.**
20 of 28 picked up and clean (71%, 95% 53-85%, overlapping both real sessions), the jaws closing on the tile as the
arm's do (jaw centre minus tile, median y +0.8 mm against +0.9 and +2.3). Close height per spot still runs against
the arm's (Spearman -0.61 and -0.68; gate +0.7). Details: `docs/sim_twin_step5_findings.md`, "Round 2".

**Round 1: the gate fails, and the kill rule stopped it after 4 iterations.** The twin doesn't close where v13 closes on
the arm. Across spots its close heights run against the real ones (Spearman −0.5 to −0.7; the gate is +0.7, and real
against real is +0.84 to +0.89), and it picks 4-5 tiles of about 20 where the arm picks 28 of 28.

| Run (`sessions/`, main checkout) | Change | Attempts | Clean (95% range) | Spearman vs 11-18 / 11-29 | Offset vs 11-18 / 11-29 |
|---|---|---|---|---|---|
| `20261204_000004_bench` | first run | 20 | 1 (5%, 1-24%) | −0.53 / −0.50 | +6.0 / +4.6 mm |
| `20261204_001806_bench` | 1: camera refitted to bench frames | 19 | 4 (21%, 9-43%) | −0.71 / −0.51 | +4.0 / +4.7 mm |
| `20261204_002949_bench` | 2: sag per spot | 8 (the physics diverged) | 1 | (5 spots) | |
| `20261204_003458_bench` | 3: arm torque capped at the servos' | 22 | 4 (18%, 7-39%) | −0.68 / −0.57 | +3.4 / +3.5 mm |
| `20261204_004731_bench` | 4: lights dimmed to the real exposure, 5 mm back layer | 21 | 3 (14%, 5-35%) | −0.57 / −0.49 | +4.9 / +3.9 mm |
| `20261204_131543_bench` | round 2: servo deadband, stripes lined up, rounded tiles, tiles put back | 28 | 20 (71%, 53-85%) | −0.61 / −0.68 | −0.6 / −2.3 mm |

Real clean: 27 of 28 (82-99%) in `20261118_221723_bench`, 23 of 28 (64-92%) in `20261129_100338_bench`; no twin run
overlaps either in round 1. Round 1's sessions are under 28 attempts because a tile pushed or tipped by one attempt
left its spot empty for the next. Each folder holds the layout it ran with (`twin_layout.json`) and its `twin_report.json`.

**Where it really goes wrong (corrected 2026-12-04, `docs/sim_twin_step5_findings.md`): v13 turns sideways from its
first step, closes beside the tile and drops it.** The first reading of these runs said v13 "closes 13-24 mm high on the
near row" and blamed what v13 sees. The traces say otherwise:

- **v13 descends and closes much as on the arm** (22-35 mm down, against 30-40). The gripper then reads ~8%, a tile in
  the jaws, but the target isn't lifted and has slid 15-50 mm: it was pinched at its edge and dropped. v13 opens and
  tries again until the 16 s cap. The high "close heights" are mostly these regrasps.
- **The jaws close 10-12 mm to the side of the tile** (base +y; the arm: 1 mm), with a 10-13 mm spread in x (the arm:
  3.6). At frame 0 the two agree, so the hover is right.
- **v13 turns the pan from its first step:** −1.9° by step 10 and −3.1° by step 30 in the last run, against −0.1 to
  −0.3° on the arm. Roll drifts too (−1.7° by step 30). It's the same in the run before any of the four changes, which is
  why none of them moved the score.

`sim_twin/probe.py` (no Isaac) found three causes that add up:

1. **The twin's arm moves at once.** On the arm, the readings don't move for the first ~7 steps after v13's first small
   commands. In the twin they follow at once: pan −1.6°, elbow +2.0° by step 7. The server also adds the sag on top of an
   anchor that is a measured pose, which already holds it. v13 sees itself already turning and turns further. Modelling
   the real lag halves the drift.
2. **The mat.** Real tiles on the twin's mat drift twice as far (−2.0° against −1.2° at 2 s); on plain black they don't
   drift. The stripes have no phase set, so they don't line up with the real ones.
3. **The tiles: the largest part, not yet explained.** Twin tiles drift on the real mat (−2.5°) and on plain black
   (−2.3°). It isn't their colour, nor their place (v13 hardly responds to where the tiles are at frame 0). Likely their
   shape and look: square edges with dark outlines, flat side walls. Tiles knocked over by earlier attempts also stay
   in later frames.

Ruled out:
- **The camera's place:** the model predicts how the real tile moves along real descents within ~10-20%.
- **The readings' constant offsets:** they add 0.1-0.5° of pan.

The five fixes this led to are round 2's: the readings through a fitted servo deadband (`servo.py`), rounded
glossy tiles, the stripes lined up, tiles put back between attempts, and jaw centre minus tile in `twin.py report`.

Fixes made on the way, which hold whatever the gate says:

- **Isaac's pinhole camera ignores an off-centre principal point and averages fx and fy.** `wrist_camera.Lens` now
  renders with one focal length and a centred principal point, then distorts to the real lens; the render's K matches.
  **Step 3's sheets were made before this fix** and are off by the principal point's offset (about 10-20 px).
- **The wrist camera refitted to bench frames** (`fit_bench_camera.py`, model `bench_frames_2026_12_04`): the green
  tile tops in frame 0 of the reference sessions, the arm check's offsets, the sim's frame. The board fit with offsets
  missed tiles by half a tile. Mount about (−54.6, 50.8, −11.5) mm in the tool frame.
- **The arm's torque is capped at the servos' 3.35 Nm** (`TWIN_ARM`). At 50 Nm the arm shoved tiles 6-42 mm where a
  servo stalls, and pressing a held tile into the mat sent the physics to NaN; the server now stops on a NaN.
- **`--light 0.3`**: at 1.0 the wrist frames were about 1.7× too bright.
- **The tile's back layer is 5 mm**, as measured, not 8.

Not done: the evening layout (`20261118_221723_bench`'s) closed loop, so the light stretch is untested. The plan's
frame-0 check is in every attempt's folder (`wrist_0000.jpg` and `act_trace.npz`, as on the arm).

Tests: `tests/test_sim_twin_probe.py` checks the probe (image swaps, warp, arm models) with a fake policy. `tests/test_isaac_twin.py` runs `bench.py --twin` end to end against a fake server (no Isaac), with a scripted
policy, and checks the ground truth, the sag, putting tiles back, jaw centre minus tile, `seen_at`, Spearman and
Wilson. `tests/test_sim_twin_servo.py` checks the servo model and its fit; `tests/test_sim_twin.py` the stripe fit
and the tile mesh. The Isaac side has no fast test.

## Real against twin, frame by frame (the co-training gate, 2026-12-10): fails, no spot passes

`paired.py` shows v13 a real wrist frame and the twin's frame of the same moment, with the same joints, and compares the
moves it plans over the next second. 280 moments: five per attempt (hover, half way down, just before the close, just
after it, lifted), every v13 attempt of `20261129_100338_bench` (bright daylight) and `20261118_221723_bench` (ceiling
light). The pass rule was written before the first run: a spot's gap must be inside the gap v13 shows between a real
frame and the same frame brighter or darker, at every moment of both sessions.

Median distance between the two planned jaw-centre positions, mm (daylight / ceiling):

| | hover | descent | before close | close | lift |
|---|---|---|---|---|---|
| twin | 3.9 / 5.2 | 4.7 / 6.5 | 5.6 / 4.9 | 10.7 / 9.9 | 11.4 / 10.8 |
| brightness only | 0.6 / 0.5 | 0.9 / 0.6 | 0.6 / 0.5 | 1.2 / 1.1 | 0.6 / 0.3 |
| twin frame of another spot | 4.9 / 9.0 | 8.5 / 10.1 | 7.5 / 8.8 | 16.3 / 11.7 | 19.9 / 22.2 |

- Just before the close the gripper commands differ by 4.0 / 4.4 points, as much as with another spot's frame (4.2 / 4.3).
- The twin's frame does carry where the tile is (nearer than another spot's), weakly at the daylight hover.
- **What the gap is** (`why`: one part of the twin frame replaced by the real one). Colour and exposure matched: no change.
  Real jaws and tiles together: close 10.7 → 4.3 / 9.9 → 7.2, lift 11.4 → 2.8 / 10.8 → 4.2. No single part explains the
  hover and descent.
- **Not where the tiles are:** laying the picked tile where each attempt's close says it was (`--target-from-close`)
  changed the hover from 3.9 / 5.2 to 3.6 / 5.3.
- Seen in the pairs: real tile sides are white and the twin's grey; the real fingertips had white tape on them (since
  removed); the real frames show the LeKiwi base under the jaws and hard shadows, and the twin has neither.
- One harness fault was found and fixed after the first score: held tiles lay beside the jaws, which gave lift gaps of
  20 / 32 mm. The rule and every other moment were unaffected.

Tables, pairs and renders: `sessions/20261210_step4/`.

### Round 2 of the gate (2026-12-11): white tiles, the LeKiwi's front, each session's light; still fails

Three changes, then all 280 moments again, with the pass rule unchanged:
- **Tile body neutral white** (`spec.FACE_RGB` 240, 238, 240): real sides read R ≈ B, and the ivory rendered
  yellow-grey. The reference tile set (`~/Projects/mahjong_assets`, a game model: 21 × 16.5 × 28 mm) agrees on a
  white body under a back layer ~30% of the thickness; ours is 25%. Its edges are rounded ~1 mm, ours 2.5 mm, which
  was chosen from wrist frames; left as is.
- **The LeKiwi's front** (`fit_base.py`, `scene.py --base`): at every near-row spot the real camera sees the base's
  dark body and grey omniwheels under the jaws, and the twin saw mat. A black cylinder and two wheels, fitted to the
  real frames' near-black pixels, overlap them only 19%. The real base (clear plate, wheels, wires) isn't a cylinder,
  and the model also shows a sliver at the far row where the real frames have none. Crude.
- **Each session's light** (`fit_lighting.py`, `scene.py --lighting`): one distant key light and a dome, chosen from
  32 by how the tile sides, tops and large-scale shade compare with 8 real frames per session. Both sessions want hard
  light with little fill (daylight: from straight ahead, 30° up; evening: from the right, 30° up). The directions
  score close to each other, and the sides stay 30-40% off in brightness, so the light doesn't explain the sides.

Median planned jaw-centre gap, mm (daylight / ceiling light), first round → this one:

| | hover | descent | before close | close | lift |
|---|---|---|---|---|---|
| twin | 3.9 → 3.5 / 5.2 → 6.1 | 4.7 → 5.0 / 6.5 → 6.3 | 5.6 → 5.8 / 4.9 → 6.5 | 10.7 → 9.8 / 9.9 → 9.6 | 11.4 → 3.4 / 10.8 → 7.7 |
| brightness only | 0.6 / 0.5 | 0.9 / 0.6 | 0.6 / 0.5 | 1.2 / 1.1 | 0.6 / 0.3 |

Better at the lift in both sessions; daylight a little better before it, the evening a little worse. No spot passes.
Swapping in the real jaws and tiles together still leaves 2.6-9.3 mm, so what's left isn't one part of the
picture. Renders, tables and the light fit: `sessions/20261210_step4/v2/`, `lighting/`, `base.json`.
