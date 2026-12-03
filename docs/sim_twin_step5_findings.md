# Sim twin, step 5: why v13 fails in the twin (2026-12-04)

The sim twin is an Isaac Lab copy of the face-down pickup bench. Step 5 ran the real bench code and the v13 policy
against it, closed loop (`bench.py --sim --twin`), and asked whether the twin fails where the arm fails. It didn't. The
twin was clean on 1-4 of about 20 attempts, against 27/28 and 23/28 on the arm. Its close heights per spot ran against
the real ones: Spearman −0.5 to −0.7, where the gate was +0.7.

Four iterations each changed one thing: the camera refitted, sag per spot, the arm's torque capped, the light dimmed.
None moved the result, and the kill rule stopped the work. The run's write-up concluded "v13 closes 13-24 mm high on the
near row, so what's left is in what it sees".

This review re-read the twin and real sessions, then ran v13 offline against real and twin wrist frames
(`sim_twin/probe.py`, no Isaac).

**In short:** the write-up misread the failure. In the twin, v13 starts turning sideways at its first step. It closes
10-12 mm beside the tile, pinches its edge, drops it and tries again until its 16 s limit. Three things add up to the
sideways turn, and none of the four iterations touched them:

1. the twin's arm responds to v13's first small commands at once, where the real servos' readings stay still for about
   a quarter of a second;
2. the twin's mat;
3. the twin's tiles: the largest part, still unexplained.

Terms: **pan** is the base joint that turns the arm left and right. **Roll** turns the wrist. **Frame 0** is the wrist
frame at the hover, when v13 takes over. **Anchor** is the measured pose at that moment: v13's commands and readings are
deltas from it. A **chunk** is the 100 steps of actions v13 plans from one frame; the bench blends overlapping chunks.

## Sessions used

- **Real (v13 on the arm):**
  - `20261129_100338_bench`: daylight, 28 attempts, 23 clean.
  - `20261118_221723_bench`: evening, 28 attempts, 27 clean.
- **Twin:** `20261204_000004`, `_001806`, `_003458` and `_004731_bench`. The run `_002949` diverged.

All of them are in the main checkout's `sessions/`.

## 1. What the failure really is

From each attempt's `act_trace.npz`, its `twin_truth.json` and `events.jsonl`:

- **v13 descends and closes in the twin much as on the arm.** The tip goes down 22-35 mm, against 30-40 mm real, and
  the jaws close at about the same step.
- **The tile isn't held.** After the close, the gripper reads ~8%, the reading of a tile squeezed in the jaws (the arm
  reads 8 too). Yet the twin's ground truth has the target not lifted and moved 15-50 mm across the mat. v13 sees it
  isn't held, opens and tries again until the 16 s cap: 17 of 21 attempts in the last run.
- **So the "high closes" are mostly regrasps after a dropped tile.** The close heights the gate scored include them.
  Only S6, S8 and S14 sometimes stall without closing at all.

## 2. The jaws close beside the tile

Where the jaws' centre was at the first close, minus the tile. Both are measured the same way: the arm model with the
arm check's joint offsets, the jaw probe's centre, and the RealSense-to-sim map.

| | x (mm), median (spread) | y (mm), median (spread) |
|---|---|---|
| Arm, `20261129_100338` | −2 (3.6) | +1 (1.4) |
| Twin runs `_001806`, `_003458`, `_004731` | −3 to +3 (10-13) | **+10 to +12** (4-7) |

At frame 0 the two agree (−8 mm in x for both), so the hover is right and the error builds during the descent.

## 3. The twin turns the pan from the first step

Median command minus anchor over all attempts, in degrees:

| Step | 10 | 30 | 60 | 150 |
|---|---|---|---|---|
| Pan, arm (`1129` / `1118`) | −0.1 / −0.2 | −0.1 / −0.3 | −0.2 / −0.8 | −0.2 / −0.5 |
| Pan, twin (`000004` / `004731`) | −1.1 / −1.9 | −2.3 / −3.1 | −2.7 / −3.3 | −3.9 / −4.1 |
| Roll, twin (`004731`) | −0.9 | −1.7 | −1.8 | −2.7 |

The twin's drift is the same in the run before any fix and in the last run. At the close, the last run's first
attempt at each spot had commanded −3 to −8° of pan at 11 of 13 spots (S11 +0.2°, S13 −1.4°), against −3.1 to +2.6° on
the arm.

## 4. Why: what the probe found

### Frame 0 alone explains little

`python -m sim_twin.probe mat` gives each attempt's frame 0 and state to `Policy.plan` and reads where the chunk would
take the arm 30 steps (1 s) out. Twin against real, paired by spot (the median of the spot differences):

| Frames | Pan | Sideways (y) |
|---|---|---|
| Real evening against real daylight | −0.4° | +1.2 mm |
| Twin (`_001806`, `_004731`) against real daylight | −0.8 to −0.9° | +2.1 to +2.8 mm |

The twin's first frame is off by about twice what two real sessions in different light are. That is far short of the
−3° and 10 mm the twin reached.

Pairing by spot matters: the planned sideways move runs from +20 mm at S1 to −11 mm at S14. The twin runs miss some
spots and repeat others, so unpaired medians mislead (an earlier read of this probe said 6-9 mm for that reason).

### On real frames, v13 barely uses the stripes at frame 0

On real daylight frames, changing only the mat moves the plan very little:

| Change to the mat | Pan | Sideways |
|---|---|---|
| Slid 5-40 px across the stripes | up to 0.33° | up to 1.4 mm |
| Plain black, green or grey | up to 0.3° | up to 1.1 mm |

Three one-off checks, run in the session and not kept in `probe.py`:

- moving every tile 20 px sideways moved the planned sideways move by only ~1.4 mm;
- colour-matching the twin frame to the real one changed nothing;
- pasting the real frame's bottom strip over the twin's changed little.

### The drift grows as the arm moves: the two halves

v13's first commands ask for a small pan in both worlds. In the first 7 steps (0.23 s), the readings and frames differ:

| | Arm | Twin |
|---|---|---|
| Readings minus anchor | 0 on pan, lift, elbow and roll | pan −1.6°, elbow +2.0°, wrist flex −2.4° |
| Mean frame change from frame 0 | 2-9 | 10-32 |
| Pan planned from each frame (step 30 of its chunk) | −0.1° throughout | −1.2° → −2.5° |

So in the twin, v13 sees itself already turning, plans to turn further, and the turn feeds on itself. The elbow also
moves at once: the twin adds the arm's sag on top of an anchor that is a measured pose, and so already holds it.

`python -m sim_twin.probe loop` tests this without Isaac. Frame 0 is warped to the camera's pose at each step through
the twin's camera model, as seen on a plane 10 mm above the table, with the jaws pasted back. The readings come from a
simple arm model:

- `follow`: moves 0.3 of the way to command plus sag each step, as the twin's arm does;
- `lag6`: doesn't respond for 6 steps, as the arm's readings don't.

With the twin's frame and `follow`, it reproduces the twin's logged drift: −2.7° at 2 s, against about −3° logged at 1 s.

Pan after 2 s (60 steps), median over 13 spots shared by `20261129_100338` (real) and `20261204_004731` (twin):

| Frame 0 | Arm follows at once | Arm lags 6 steps |
|---|---|---|
| Real, as it is | −1.2° | −0.6° |
| Real tiles on the **twin's mat** | **−2.0°** | **−1.1°** |
| Real tiles on **plain black** | +0.3° | +0.1° |
| Twin, as it is | **−2.7°** | −1.8° |
| Twin tiles on the **real mat** | −2.5° | −1.4° |
| Twin tiles on **plain black** | −2.3° | −1.8° |

Reading it:

- **The arm's response halves the drift**, in every row.
- **The twin's mat:** under real tiles it doubles the drift, and it accounts for the twin's roll drift. The real mat
  under twin tiles takes roll from −1.0° to −0.1° with `follow`.
- **The twin's tiles:** they drift on the real mat and on plain black alike. This is the largest part, still to explain.
  It isn't their colour, and it isn't their place (above). What's left is their shape and look: square box edges with
  dark outlines, large flat side walls, no bevel, gloss or grain. Tiles knocked over by earlier attempts also stay in
  later frames.
- **Real tiles on a plain floor don't drift at all.** So v13 copes with plain ground, as long as its tiles look real.

## 5. What was ruled out

- **The camera's place and motion.** Along real descents, the twin's camera model predicts how the target tile moves
  across the real video: sideways within a few px, and about 10-20% more travel down the frame than real. This was
  checked at the spots where the tile tracker locked on the right tile. So the camera doesn't move the image the wrong
  way as the arm moves.
- **The readings' constant offsets.** On the arm, wrist roll reads about 1° below its command and wrist flex 0.6° above;
  the twin reads them as commanded. v13 replayed along real attempts with readings shaped as the twin gives them drifts
  only 0.1-0.55° more in pan by 5 s, and its roll goes the other way. The same replay with the real readings reproduces
  the logged commands to within 0.2°, which confirms the probe runs v13 as the bench does.
- **One earlier probe result is void.** Replaying v13 along the twin's own recorded descents with a plain floor or blur
  changed nothing. But open loop, v13's commands follow the readings it's given, so a drifted trajectory gives drifted
  commands whatever the image. Only the closed loop above separates image from arm.

## 6. What to change before the next twin run

In order, each checked with `probe loop` (minutes) before an Isaac run (~25 min):

1. **The arm's response.**
   - In `scene.py --serve`, make the readings start late and move through a small deadband, as the real servos' do.
   - Fit the delay and deadband from the real traces' first steps.
   - Stop adding sag to commands taken from a measured anchor.
   - Target: `lag6`-like readings in the twin's logs.
2. **The tiles' look.**
   - Bevelled edges, a little gloss, the measured two-tone layers, no dark outline edges.
   - Check it in `probe loop` with re-rendered frame 0s: the twin row should come down towards the real one.
3. **The mat.** Line up the stripes per spot from real frame 0s; the README says no stripe phase has been set. Or try
   plain ground, which real tiles cope with.
4. **Test hygiene.**
   - Put the tiles back on their spots between attempts.
   - Count a neighbour that rose as a bump.
5. **The gate's measure.** Add jaw centre minus tile at the close (section 2) to `twin.py report`. Close height mixes in
   the regrasps.

Randomising the mat (stripe slide, colours, plain surfaces), the owner's suggestion, is right for anything trained in
the sim, such as the HIL-SERL residual. It doesn't help this test, which asks whether the twin predicts the trained v13
on the arm: there the mat has to match.

A finding for the next real training run: v13's face-down data (`mahjong_facedown_dagger_v9-v11`) was all recorded on
the standard mat. `make_policy.py --replace-mat` swaps the background only in black-table-top episodes, which are face
up. So no face-down episode was ever shown another surface. Real tiles still cope with plain black in the warp test.

## 7. Limits of these results

- **The warp loop is a stand-in.** It warps frame 0 as if the scene were flat, 10 mm above the table, so a tile's sides
  shift slightly wrong, more so lower down. It shows no new view and the jaws never close. Read it over the first 2 s
  only.
- **Spot counts are small.** 13 spots, one twin session (`_004731`), one real session for the closed loop. The frame-0
  table uses two of each.
- **The masks are rough.** Tiles are found by colour and grown by 13 × 41 px to cover their white sides. That leaves a
  thin ring of the original mat around each tile, and the twin's grey tile sides are caught only in part. The tighter
  7 px mask gave the same answer.
- **The arm models are crude.** `lag6` is a pure delay; the real response is closer to a deadband plus a delay. A
  deadband-only model froze the whole descent.

## Reproducing

From the repo root in the sim-twin branch, on the GPU, with no arm session running:

```bash
python -m sim_twin.probe mat --sessions ~/Projects/mahjong-lekiwi/sessions --out /tmp/probe   # ~30 s
python -m sim_twin.probe loop --sessions ~/Projects/mahjong-lekiwi/sessions                   # ~5 min
```

Tests: `tests/test_sim_twin_probe.py` (fake policy, synthetic frames: the image swaps, the planned move, the warp and
the arm models).
