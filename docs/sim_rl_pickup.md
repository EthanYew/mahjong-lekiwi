# Training the pickup in simulation: what is trained, and how it is judged

**Status (2026-12-12): built in `sim_twin/rl/` and trained in simulation; no arm. Over main's remounted table the
camera student passes every mark on three seeds, under the evaluation's measured draws (owner, 2026-12-12; see "As
built").** "As built" below says where the
build departs from this plan. What's done and next lives in ROADMAP.md's sim-trained pickup row, not here.

## Why train in simulation

- Policies trained on real demonstrations (ACT, v1 to v17) have been brittle: each change to the setup (light, mat, a
  lone tile, the arm's place on the base) needed new recordings. Every demo costs the owner's time at the arm. The
  moving jaw has also cracked again, which stops all arm work until a replacement arrives.
- The simulator (the Isaac Lab twin, `sim_twin/`) can show a policy far more variation than a person can record:
  tiles anywhere in reach, the arm moved on the LeKiwi, other colours, other light.
- The real-against-sim check (`sim_twin/paired.py`, 2026-12-10 and 12-11) says the twin's pictures still move v13's
  plan 3-10 mm more than brightness alone does (`sim_twin/README.md`, "Real against twin"). The owner chose not to wait
  on it: the twin's pictures are randomised widely instead of being matched exactly, and only the arm judges the result.
  That check stays as a diagnostic.

## How it works, in one paragraph

Two policies are trained, as in `~/IsaacLabTutorial`'s SO-101 vial task. First a **teacher** learns by trial and error
(reinforcement learning, below), in thousands of copies of the scene at once. It is given the exact positions of the
tiles, which no real sensor provides, so it learns quickly and needs no pictures. Then a **student** learns to copy the
teacher using only what the real arm has: the wrist camera and the joint readings. The student is what would run on the
arm.

Terms used below:
- **Episode:** one attempt, from the hover to a lift or a failure.
- **Step:** one control tick, 1/30 s, as on the arm.
- **Privileged:** information only the simulator has, like a tile's true position.
- **PPO** (proximal policy optimisation): the trial-and-error method. Run many episodes, score them with the reward, and
  nudge the policy toward what scored better. Each nudge is kept small so learning doesn't collapse.
- **Distillation:** training the student to copy the teacher. It is done DAgger-style: the student drives, and the
  teacher says what it would have done in each state the student reached. The student thus learns to recover from its
  own mistakes, not only the teacher's clean paths.

## Task definition

**Pick up one face-down tile, starting from the hover above it, and lift it, without disturbing its neighbours.**

- **Starts:** at the hover the bench already uses (RealSense detection, then closed-loop IK above the tile; v13's hover:
  45 mm offset, 40 mm clearance, gripper 20.6). The policy's first frame is the same as ACT's, so a trained student
  drops into `bench.py` in ACT's place.
- **Succeeds:** the target is held between the jaws and lifted, and stays lifted for 1.5 s (the real stop rule,
  `policy.py`). No neighbour moved, and no one helped. That is the scorecard's "clean" (`docs/scorecard.md`).
- **Fails:** dropped, shoved off its place, a neighbour knocked, the tip pressed into the table, or 16 s passing (the
  real cap).
- **Out of scope:** finding the tile (the RealSense does that), carrying and placing it, face-up tiles (a planned
  follow-on: "Next: face-up tiles" below), and the wall station.
- **Decided (owner, 2026-12-11):** hover to lift. It keeps the deploy path and the comparison with v13.

## Environment configuration

An Isaac Lab `ManagerBasedRLEnv`, `Mahjong-Pickup-FaceDown-SO101`, packaged with `sim_twin` and run in
`~/IsaacLabTutorial/.venv`.
- Newton physics at 120 Hz. The policy acts every 4th physics step, so 30 Hz, as on the arm.
- Episodes last at most 16 s (480 steps).
- The teacher runs 4,096 copies of the scene with no cameras; the student runs fewer, with cameras.
- Starts from `sim_twin/scene.py`'s scene (made per-copy) and its measured pieces: the arm matched to
  `mahjong.kinematics` to 0.6 mm, the tile, the mat, the joint zero offsets, the servo response (`servo.py`), and the
  wrist camera on the gripper (`fit_jaw_camera.py`).

## Scene

- **The arm:** the SO-101 asset, its printed parts recoloured. Joints are driven with the servo deadband and sag
  fitted to the arm's traces (`servo.py`).
- **The LeKiwi:** the collision body, plus the dark body and front wheels the wrist camera sees at the near row
  (`fit_base.py`; crude). The arm's place on the plate varies (Reset events).
- **The table and mat:** the standard mat's texture, its stripes lined up (`fit_mat.py`).
- **The tiles:** 35 × 26 × 20 mm, 40 g, rounded edges, a green back over a white body (`spec.py`). One target, and 0 to
  13 neighbours.
- **The wrist camera** (student only): at the pose measured from the jaws (2026-12-10), through the real lens
  (`wrist_camera.Lens`).
- **The lights** (student only): a key light and a fill, varied (`fit_lighting.py`'s form).
- **The replacement jaw:** assumed not to move the camera much (owner, 2026-12-11); the camera mount's randomisation
  (±3 mm, ±3°) is there for small shifts.

## Observations

What each network is given at every step:

| | Teacher (privileged) | Critic (scores the teacher's states; training only) | Student (runs on the arm) |
|---|---|---|---|
| Joint readings, as the arm's bus reports them (zero offsets included) | yes | yes | yes, as deltas from the hover, as ACT's are |
| The last action | yes | yes | yes |
| Gripper reading | yes | yes | yes |
| Tool pose | yes | yes | no |
| Target tile's pose relative to the jaws | yes | yes | no |
| The 4 nearest neighbours' poses relative to the jaws | yes | yes | no |
| Contacts (jaws on tile, tile on neighbours), friction, true sag | no | yes | no |
| Wrist camera picture | no | no | yes |

- **The student's picture size:** 128 × 96 to start. The target tile is about 124 px wide in the real 640 × 480 hover
  frames (56 moments, 2026-12-11), so one pixel of a 128-wide picture is about 1 mm there (ACT's 224: 0.6 mm; the
  tutorial's 64: 2 mm), finer as the arm comes down. Size matters to transfer both ways: too small and the close is
  imprecise; larger and the picture carries more detail the sim gets wrong. If the sim student trails the teacher, go
  larger; if it does well in sim but not on real frames, more pixels aren't the fix.

## Actions

- Each step, a change to each of the five arm joints' targets and to the gripper's, scaled to at most 4.5° a step.
- The same kind of command `Policy.run` sends today, through the same safety steps (`tip_floor`, joint limits).
- In joint space, not tool-point steps through inverse kinematics, so the deploy path needs no IK solver.
- Small commands stall on the real servos. The sim drives through the fitted deadband, so the policy learns to command
  past it, as the tutorial's sim-to-real preset found it had to.

## Reset events

At every episode start, each copy gets new values. Values are measured or from the twin's fits where marked, otherwise
proposed (the ranges accepted by the owner, 2026-12-11).

**The setup:**
- The arm's place on the LeKiwi plate: ±30 mm forward and back, ±10 mm sideways, ±3° turn. The owner moved it forward
  after the recordings, and wants its place varied. Proposed range; the new position is measured with
  `setup_check.py` before the arm trial.
- The table's height and slope: ±3 mm.
- The target anywhere on the mat that the arm can hover over and close at within its joint limits (the owner's
  request), not only the 14 spots. Turned square to the arm ±15°, and sometimes sideways (about 90°, as the
  `mahjong_facedown_daytime` demos have).
- Neighbours: none, a few, or a full hand around the target, at least 4 mm apart. A lone tile closes higher than one in
  a full layout (`.claude/rules/policy_data.md`), so both kinds are needed.
- Eval layouts are never trained on (`data/eval_split.json`, `data/layouts.json`).
- The hover: the real hover error added (`hover_sag_xyz_m` from sessions; recordings use ±6 mm), and the gripper at the
  hover opening ±2 points.

**The physics:**
- Friction, tile on mat and tile on jaw: ±30% around 0.39 (`spec.TILE_FRICTION`, the owner's mat tilt test,
  2026-12-11). The jaw side wasn't measured.
- Tile mass: ±10%.
- The joint zero offsets: ±1° around the arm check's (elbow −7.7°).
- The gripper's zero: 4-6 points (it differs between sessions).
- The servo deadband, drive strength and sag: around `servo.py`'s fit.

**Appearance** (student only):
- The robot's printed colour (the owner's request), and the jaws' shade.
- **Each jaw's colour on its own** (owner, 2026-12-11): a reprinted part may not match the rest of the arm. The moving
  jaw, and the fixed jaw, each get their own colour, sometimes the arm's teal and often not, so the student can't rely
  on the jaws matching each other or on teal. Over the whole range of hues, plus white, grey and black. The asset colours
  every printed part through one material, so the jaws need materials of their own; not yet tried.
- Two things outside the sim still look for teal, and need the new part's colour if it differs: the jaw outline in
  `fit_jaw_camera.py`, and `--replace-mat`'s keep-the-jaws rule for real recordings (`mahjong/dataset.py`,
  `KEEP_CYAN`).
- The mat: the standard mat's texture, turned and shifted, plus other textures. Face-down data has only ever seen the
  standard mat.
- The light: direction, hardness, fill and colour, spanning `fit_lighting.py`'s daylight and evening fits and beyond.
- The camera: its mount ±3 mm and ±3°, the lens' focal length ±5%, and exposure, contrast, white balance and blur.
- Tile shading: the body's white and the back's green, ±.

## Rewards

The teacher's score each step: the sum of these terms.

| Term | What it pays for | Why |
|---|---|---|
| Approach | the jaws' centre moving toward the grasp point | gets learning started |
| Line up | the jaws across the tile's short side | the tile only fits that way |
| Close height | closing with the tip 0-5 mm above the grasp point (5-10 mm above the table) | shallow grips seen on the arm. See "Grip quality" |
| Grasp | the target between both jaws, both touching | |
| Lift | the target's height off the table | |
| Success | a one-off bonus for a clean pick, scaled by grip quality | the task's definition, and a solid grip over a marginal one |
| Shove (cost) | the target moved more than 3 mm before the close | a sim where pushing a tile is easy is the first thing RL would exploit (twin step 5) |
| Neighbour (cost) | any neighbour moving more than 1 mm or 1° | real bumps were contacts, not big pushes (twin step 4) |
| Squeeze (cost) | jaw force on the tile above a cap | **proposed because the jaw has cracked twice.** The sim can measure grip force; the arm can't |
| Table (cost) | the tip more than 5 mm under the table | the base is light enough that pressing lifts the robot |
| Smoothness (cost) | big changes between actions, fast joints, joint limits | jerky policies don't transfer |

- Weights start from the tutorial's (success 200, milestones 10, action rate −0.002) and are tuned on the nominal
  scene before randomisation.
- **Assumed (owner, 2026-12-11): squeezing the tile too hard cracked the jaw.** The arm already caps the gripper at
  half torque (LeRobot's follower setup: `Max_Torque_Limit` 500, `Protection_Current` 250), so the sim's gripper gets
  the same cap, and the squeeze cost keeps the policy well under it.

### Grip quality

The owner has seen policies trained on real demonstrations grip off the middle of the tile, toward its sides, or only
near its top. Such a grip can drop the tile after the lift, or change where it is put back. Without this part, an edge
pinch that stays up for 1.5 s would earn the same as a centred, deep grip.

The success bonus is scaled by two measures, taken at the lift from the simulator's true positions:
- **Along the tile:** how far the jaws' centre is from the middle of the tile's 35 mm side.
- **Depth:** how much of the tile's 20 mm thickness the jaws cover.

Each has a tolerance with full marks inside it and less outside, so the policy doesn't chase the last millimetre.
Starting guesses, not measured: full marks within 5 mm of the middle and with at least 10 mm of depth. How fast the
marks fall outside, and the least a poor but successful grip earns, are tuned on the nominal scene. It is paid once, at
success, so it can't be collected by hovering over a good position.

**The close-height band** was 0-10 mm. At 10 mm the tip is 15 mm above the table, leaving only the tile's top 5 mm below
it. The 0-10 mm figure came from whether the arm picked at all (under 10 mm, 127 of 130; 20 mm or more, 3 of 25), not
from how good the grip was. Before the band is fixed at 0-5 mm, check that the teacher can reach it among close
neighbours without pressing the table or knocking them.

**Test of the hold:** after the lift, during the 1.5 s, the arm is shaken slightly or the tile is pushed with small
random forces, so a weak grip drops. The size of the shake is tuned so that centred, deep grips survive it. What it
drops depends on the sim's friction between tile and jaw, which is assumed equal to the mat's 0.39 and not measured.
The jaw tilt test ("Friction tilt test", item 2) was skipped and is now worth doing.

The 2026-11-30 decision not to score shallow grips was about the real-arm reward, whose wrist-camera measure can't see
depth (`mahjong/held_tile.py`). The simulator can, so it is scored here.

## Termination conditions

An episode ends early on:
- **Success:** held and lifted for 1.5 s, through the test of the hold.
- **Dropped:** after a lift.
- **Shoved off:** the target moved more than 10 mm or tipped more than 20°.
- **Knocked:** a neighbour moved more than 5 mm.
- **Pressed:** the tip more than 5 mm into the table.
- **Unstable:** the simulation went unstable.
- **Out of time:** 16 s (counted as cut short, not as failure, for learning).

## Learning configuration (PPO runner)

From the tutorial's `rsl_rl_ppo_cfg.py`, which trained its SO-101 vial teacher on this PC:
- **Networks:** the actor (the policy) and the critic (which estimates how good a state is) are each three layers of
  256, 256 and 128.
- **Exploration:** the actor's randomness starts at 0.2 and is kept between 0.05 and 0.3.
- **Rollouts:** 64 steps per copy between updates.
- **PPO settings:** clip 0.2, discount 0.995, GAE λ 0.95, entropy 0.005, learning rate 3e-4 adapted to a KL of 0.01,
  5 passes over each batch in 8 mini-batches.

The student (distillation runner, `rsl_rl_distillation_cfg.py`):
- A small convolutional encoder (16, 32, 32 channels) on the picture, then 256 and 128.
- The teacher's actions as labels, clipped as the environment applies them.

## Training

1. **The teacher on the nominal scene** (no randomisation) until it picks cleanly. The tutorial's teacher took 800
   iterations in 24 minutes here (2026-12-01); this task has more contacts, so expect hours, not minutes.
2. **The teacher again, under the physics and setup randomisation.**
3. **The student by distillation, under all the randomisation, appearance included.**
   - Mat textures need the `ovrtx` renderer; Newton's own renderer draws flat colours only.
   - About 16-32 copies fit in 16 GB at the real resolution, more at 128 × 96.
4. **Optional, later:** fine-tune the student on real face-down demos. Not planned, given the owner's choice not to
   anchor on real data.

Runs go in `sessions/<ts>_simrl/`, with their configs and the git commit. Isaac never runs during an arm session.

## Video recordings

So the owner can replay a run afterwards and see how the policy changed (requested 2026-12-11).

**What is recorded:**
- **During training:** a short clip (one episode, 16 s at most) every 50 iterations, the checkpoint interval. Isaac Lab
  has this built in (`--video`, `--video_length`, `--video_interval`). It shows what the policy was doing then,
  exploration noise included.
- **After training, the comparison clips:** every saved checkpoint plays the **same fixed starting scenes** (same seed:
  a near, a middle and a far tile, one alone and one in a full hand), without exploration noise. Only the policy differs
  between clips, so progress can be compared.
- **The student:** the same, with what its wrist camera sees beside the outside view.
- **A progress reel:** the comparison clips joined in order, each labelled with its iteration, the scene and the result
  (clean, dropped, shoved, knocked, out of time).

**Where:** `sessions/<ts>_simrl/videos/`, with the run's config. They stay on this PC until the owner moves them.

**Limits:**
- The outside view is Isaac Lab's own viewer: flat colours, no mat texture. It's for watching movement, not for judging
  how real the scene looks. The wrist view uses the `ovrtx` renderer.
- Recording slows training. The tutorial recorded only play clips here, so recording during training with 4,096 copies
  is untested on this PC; if it costs too much, only the after-training clips are made.
- A clip shows one episode. Success rates come from the evaluation, not from watching.

## Collected experiences

Each teacher iteration collects 4,096 copies × 64 steps = 262,144 steps: about 2.4 hours of arm time at 30 Hz. 800
iterations are about 210 million steps, some 1,900 hours. For comparison, v13 trained on 97,446 real frames, about 54
minutes. Simulated steps aren't worth as much as real ones, but they cover far more of the space.

Each step stores:
- the observations (the teacher's and the critic's);
- the action and its probability under the policy;
- the reward and whether the episode ended.

The student's steps store the student's observation and the teacher's action at that state.

## Evaluation

Evaluation runs in this order; each must pass before the next:

1. **Teacher in sim:** held-out layouts and seeds, under randomisation. Clean ≥ 85% at every one of even-hand14's
   spots. Closes inside the close-height band. No spot where success needs a shove. Grip quality reported per spot: the
   offset from the tile's middle and the depth (no pass mark yet).
2. **Student in sim:** the same test. It should be within 10 points of the teacher at every spot.
3. **Student on real frames, open loop** (`paired.py`'s method, no arm): its actions on recorded bench frames beside the
   demos' and v13's. A diagnostic: a spot far off says where to look, it doesn't block. Started 2026-12-12
   (`sim_twin/rl/real_frames.py`; findings in `sim_twin/rl/README.md`): the picture steers the student (on a flat grey one it rises where on the real frames it goes down), the only
   face-down recordings predate the remount. The side-by-side (`sim_twin/rl/real_render.py`: each real moment drawn by
   the student's own camera) found the student goes the same way on a real picture as on the sim's of the same moment,
   but about half as far toward the tile: the gap is 3-6 times the spread training's looks give and 3-5 times what
   misplacing the tiles by 5 mm does. The swap test (`sim_twin/rl/real_swap.py`, 2026-12-15) found which part: the
   teacher sides with the sim picture's answer, so the real one falls short; the mat and the tiles together are about
   nine tenths of the gap, the mat's stripes the larger part at the hover and descent, the tiles near the close; the
   jaws, colour and sharpness don't matter. The drawn tiles were about 4 mm
   out of place (the side-by-side's own error, fixed); the gap is the same without it. The made looks (`look.py`, a
   printed mat and a varied light) showed it moves short on any print and hard light it hasn't seen, wrong ones too, so
   training varies both rather than copying this mat. Round 1 of that closed most of the gap at the hover and
   descent, and missed two other gates (README, "Round 1 under the looks"). Training's gripper is rolled 2.8° off the real one at the
   same reading; scored with that taken out, the student does as well.
4. **On the arm,** after the new jaw and a camera re-sweep:
   - first a few supervised attempts at the middle spots;
   - then `bench.py` paired against v13 across even-hand14, face down, in both lightings, with grips marked at the
     bench as they happen: `d` low, `u` high, `s` shallow.
   - Only the arm decides; the default changes only through `status.py --set-default`.

**Kill rule (relaxed by the owner, 2026-12-26: another round is allowed after the student's 0 of 2 on the arm):** three training rounds that don't raise step 3's agreement or step 4's clean rate end the route, and the
fallback below is taken.

## Updates

Each PPO iteration:
- Collect the rollouts.
- The critic scores every state.
- Each action is credited with how much better its outcome was than the critic expected.
- The actor and critic take 5 passes of gradient steps over the batch.
- Any step that would move the policy too far is cut back (the clip and the KL target).

Distillation iterations do the same collecting, then one step of copying the teacher's actions on what the student saw.

Checkpoints are saved every 50 iterations (teacher) or 100 (student). The one taken to the arm is chosen by step 1-3's
scores, not the last.

**Fallback (route B):** if the student doesn't transfer, keep the teacher and give it its tile poses from a small
network trained on real wrist frames (labels from the bench's scans). Then no simulated pixel reaches the controller.

## Evidence of task success

What will count, and where it will be kept:
- **In sim:** per-spot clean rates, close heights, grip offsets and depths from the simulator's own truth (where the
  tile really is), saved with each run.
- **On the arm:** paired bench sessions against v13, read with `session_report.py`. Clean is the scorecard's
  (`docs/scorecard.md`). The decision and its sessions are recorded through `status.py --set-default ... --evidence`
  and in ROADMAP.md.
- **Robustness**, the point of the exercise: the same student run with the arm at its new place on the plate, under
  both lightings, and with a non-standard mat. None of these has been possible for ACT without new recordings.

The sim's part exists: each evaluation's `evaluation.json`, in its session.

## As built (2026-12-11)

`sim_twin/rl/README.md` has the commands, the files and every training run with what it taught. Where the build
departs from the plan above, and why:

- **The close band is scored in the bench's measure**, FK of the joint readings over the standard table, not the
  simulator's truth. The asset's jaws reach 7-9 mm below `kinematics.pincer_tip`, so a true 0-5 mm puts them on the
  table, and the 0-10 mm the band came from was the bench's measure in the first place. FK of the readings puts the tip
  4-7 mm under its true place at the nominal joint offsets; the true height is logged beside it. Scripted closes at a
  true 6 mm read 2-4.5 mm and were clean, so the band is reachable.
- **The policies see that measure.** Under the joint offsets' ±1° the bench's reading of a close moves by several mm
  while the true height doesn't; a teacher given only the truth closed steadily in it and spread over 6-8 mm a spot in
  the band's measure. The readings' tip height needs nothing the arm lacks.
- **Contact settings:** MJWarp's data refreshed every step and an elliptic friction cone. With the tutorial's (every
  second step, pyramidal) squeezed tiles slid out of the jaws during the lift.
- **The evaluation draws the joint offsets within ±0.3° of the latest arm check** (`mdp.ARM_CHECK_OFFSETS`, the
  fit after the remount), as the real arm is known, where training keeps the ±1° above, now around the same fit
  (owner, 2026-12-12). Under the
  spec's draws the bench's reading at near spots 4 and 6 moved enough that no close could be in band 90% of the time
  without pressing the table. Most of that spread is the ±3 mm table draw, so the evaluation draws the true table
  within ±1 mm of config's, as a touch test should put it (owner, 2026-12-12); training keeps ±3 mm. The touch test
  (2026-12-21) put the real mat 2-18 mm off it in the twin's measure: "The touch test of the remounted table" below.
- **config's table is drawn too.** The spec's ±3 mm moves the true table against the bench's; training now also
  moves the bench's own table ±5 mm, after main's 3.5 mm recalibration put both policies 1-2 mm high
  (`sim_twin/rl/README.md`). A recalibration moves the band in the arm's frame, and the policy mustn't learn it.
- **The student's last stage trains at a fifth of the rate** (1e-4 from 5e-4): at the tutorial's rate its checkpoints
  wandered between 5 and 8 spots failing the band.
- **Episodes don't all start at the hover.** From the hover alone PPO learned to keep still. For targets turned under
  8°, a fifth of training episodes start low and open, a fifth with the jaws at the tile and a fifth 25 mm up, as the
  tutorial's grasp starts part-way. The evaluation always starts at the hover.
- **The gripper steps up to 10 points a step**, the arm joints 4.5°.
- **The randomised stage explores less:** the actor's noise held to 0.03-0.1 (the tutorial's 0.05-0.3) and no entropy
  bonus. With the tutorial's, the noise grew to 0.25 of a step and the teacher kept a margin over the close band's
  middle that its deterministic self didn't need. That stage also started from a teacher told to stop 5 mm lower
  (`widen.py --shift-at`), which training had stalled short of.
- **Rewards added:** the gripper's progress to a close while the jaws are in place; the lift paid once per new
  5 mm high up to 80 mm (paid every step for the height, holding a tile at 30 mm all episode earned more than a clean
  pick); and a still tip at the close (the teacher closed on the way down, a step's 1-4 mm of descent landing in the
  close height). The weights moved from the tutorial's: close height 150 (full marks 1 mm inside the band, none 3 mm
  outside), shove −30, squeeze −2 from 20 N over 20 N.
- **Squeeze:** closes squeeze about 30 N in the sim (median) under the half-torque cap; the cost starting at 10 N made
  every grasp cost more than it paid. How far 30 N is under the cap, and what force cracked the jaw, aren't known.
- **The test of the hold** is a push of 0.15 N on the tile (about 40% of its weight) in a new direction every 0.3 s,
  during the 1.5 s hold.
- **Appearance:** Newton's renderer draws flat colours, so the mat is a plain colour from black to pale, with no print.
  The light isn't varied; exposure, contrast, white balance, brightness, gamma and blur are. Each jaw's colour is drawn
  on its own: a third teal, a sixth grey, half any colour. The rest of the arm stays teal.
- **No clips during training**; `clips.py` makes them afterwards from any checkpoint, one episode at each spot.

## The touch test of the remounted table (2026-12-21)

The evaluation's ±1 mm table draw rested on a touch test of the remounted table (owner, 2026-12-12). It was run on
2026-12-21 and **the assumption doesn't hold**: under the twin's own model of the arm the real mat sits 2-18 mm above the
twin's table across the layout, and tilts 0.18 against it along x, where training drew ±3 mm and slopes of ±0.01.

- **How:** `scripts/touch_test.py` by gamepad with the motors on, at each `even-hand14-fwd` spot twice
  (`sessions/20261221_212946_touchtest`, main checkout): the jaws levelled to the hover's angle as measured (-1.0 to -2.6°
  left at capture), lowered by D-pad in 0.5 mm steps, first contact judged by a paper strip pinched under the jaws. The
  two touches at a spot differ by 0.55 mm (median), 1.26 at most.
- **In the bench's measure** (FK of the readings): the mat is 1.4 mm (S14) to 13.0 mm (S3) above config's table, the far
  column 8-13 mm, the near 1-7. A plane fits all 26 to 0.75 mm rms (1.36 worst; a spot left out is predicted within
  0.74 mm, median, 2.0 at worst): z0 -0.0838, slope x -0.015, slope y +0.027, where config has -0.0713, -0.143, -0.002.
  A height by reach alone fits worse (3.9 mm worst).
- **In the twin's measure** (true joints = readings + the arm check's offsets, `mdp.ARM_CHECK_OFFSETS`, the truth the
  twin's arm runs on): z0 -0.0904, slope x +0.035, slope y +0.011, 1.26 mm rms; 2-18 mm above the twin's table (config's
  plane) over the layout. The 12-10 estimate from the arm check alone was 3.5 mm and a slope of -0.031
  (`docs/invariant_notes.md`, "Table height when the arm is moved").
- **Powered, not by hand:** the same mat touched with the motors off and the arm held (`20261221_180539_touchtest`) reads
  7-12 mm lower by FK at the same places: the arm bends under its own load when powered, more with reach. The bench and
  every policy run powered, so the powered touches describe them. The 2026-10-20 touch test that config's table was
  checked against was the motors-off kind.
- **Decided (owner, 2026-12-21):** config's table stays for the bench and ACT; the twin and the student are to take the
  mat from these touches. Both planes are in `sim_twin/assets/touched_table.json`.
- **In the twin (2026-12-21):** `SIMTWIN_MAT=touched` (`evaluate.py --mat touched`) places the base over the level
  table where the touches put the mat, against the twin's arm (`spec.MAT_PLANE`: the base pitches +2.0° instead of
  −8.1°); the bench's measure, the hover's IK and the close band stay over config's table, as on the arm. The mat is
  then 4-17 mm above config's at the evaluation's spots (the far column 13-17). The twin's `even-hand14` spots, x
  0.142-0.192, are inside the touched region. Taken as the table's place; a reach-dependent bend of the arm or new joint
  offsets would reproduce the touches as well, and weren't tried.
- **Re-tested there, it fails** (`sessions/20261221_221720_simrl_touched_mat`, three seeds, 384 episodes a spot, with a control over config's table on the
  same code): the teacher 98.8% → 47.2% clean, the student 95.7-96.0% → 33.4-34.6% (both looks). Half the teacher's
  episodes and 37-41% of the student's end pressing the table; the student also shoves the tile (18-21%). By spot it
  follows the mat's rise: where it's 13-17 mm up (spots 1, 3, 5, 7, 9) the student picks 0-7%; where 4-8 mm (2, 4, 6, 8,
  10, 12, 14) 14-84%. The teacher, which sees the tile's true place, still holds 96-100% at spots 10-14.
- **Retrained over it (owner, 2026-12-22;** `sim_twin/rl/README.md` "Retrained on the touched mat"): the policy now
  measures its height from the touched mat (`SIMTWIN_POLICY_TABLE`; on the arm from the export's `table_plane`), and
  teacher and student were fine-tuned there: teacher 98.9% clean, student 94.9-95.2% (three seeds, both looks). Both
  fail the close band at spots 4, 5, 6 and 8, where the twin's two fits of the touches disagree by 1-2.5 mm; the true
  closes there are like the passing spots'.

## Next: face-up tiles (planned, not built)

The owner chose on 2026-12-11 to add face-up pickups in a follow-on branch, once the face-down student passes on main's
code. The plan, to be checked when that branch starts:

- **The same tile turned over.** Shape, thickness, close band and lift don't change. The face may grip unlike the back;
  the mat friction draw (±30%) probably covers it, a tilt test of the face would settle it.
- **The teacher:** one input sees which side is up (`mdp.Geometry.tiles_in_jaws`, the tile's up axis along the
  approach), and turns over with the tile. Made blind to the side, keeping face-down values as they are, the current
  teacher should teach face-up picks as it is; an evaluation face up says whether it needs a short fine-tune.
- **The student:** a share of training tiles (half to start) laid face up; the tile asset already has its back and
  face as separate colours. The face's print is the hard part: Newton's renderer draws flat colours, so the face would
  be plain ivory where the real one has high-contrast characters. First, random marks on the face (a few thin coloured
  shapes, new each episode) so the student learns to ignore print; checked against real face-up wrist frames (the
  ACT recordings have many), as step 3 checks face down. If that isn't enough, a renderer that draws the faces'
  pictures, at more cost.
- **Evaluation:** even-hand14 face up as its own run, the same marks; face up and face down are never added together,
  as on the bench. One student trained on both and passing each; two students if one can't.

## Friction tilt test (owner; no arm)

Friction is the angle at which something starts to slide: raise one end of a board slowly and note the angle when the
tile first moves (a phone's level app lying on the board reads it). The friction value is the tangent of that angle.
Five times each, from a flat start:

1. **Tile on mat:** the mat flat and taped to the board, the tile face down (green back up), as it lies on the table.
2. **Tile on jaw plastic:** the jaw piece taped to the board, gripping face up, and the tile resting on it on one of its
   long white sides (the side the jaws grip), long edge pointing down the slope so it slides rather than tips. The
   cracked moving jaw will do: only its surface matters. If it's too small to hold the tile steady, any flat print in
   the same filament, printed the same way up, will.

Send the ten angles. `spec.TILE_FRICTION` takes the first (done, 2026-12-11); a new jaw value would take the second.

## Owner decisions and inputs

- Decided 2026-12-11: hover-to-lift scope; the randomisation ranges; squeeze assumed as the jaw's cause; the camera
  assumed unmoved by the new jaw.
- Measured 2026-12-11, tile on mat (owner, five slides): 18.8, 22.3, 21.5, 21.1, 23.3 degrees. Mean 21.4 degrees, friction 0.39 (range 0.34-0.43).
  `spec.TILE_FRICTION` is set to it (it was a 0.5 guess). The twin's earlier replays and closed-loop runs used 0.5.
- Skipped for now: the tile on jaw plastic test (now worth doing: the test of the hold depends on it).
- Decided 2026-12-11: score grip quality, test the hold, tighten the close-height band to 0-5 mm (once checked among
  neighbours), and report grip quality in evaluation. The tolerances are still guesses.
- Done 2026-12-21: `setup_check.py` for the arm's new place on the plate, after the new jaw (passed).
- Decided 2026-12-11: face-up pickups, as a follow-on branch after this one ("Next: face-up tiles").
- Decided 2026-12-12: the evaluation draws the joint offsets within the arm check's own error (±0.3°) of its latest
  fit; training stays at ±1°.
- Decided 2026-12-12: the evaluation draws the true table within ±1 mm of config's, a touch test's precision; training
  stays at ±3 mm. It rests on a touch test of the remounted table, owed before the arm uses it anyway.
- Measured 2026-12-21, the touch test: the real mat is 2-18 mm off the twin's table in its own measure (1-13 mm in the
  bench's), so the ±1 mm draw's assumption fails. Decided the same day (option 2): config's table stays for the bench
  and ACT; the twin and the student are to take the mat from the touches. "The touch test of the remounted table".
- Later: deploying the student needs a new `Policy` wrapper (a different network from ACT), the owner's call then.
