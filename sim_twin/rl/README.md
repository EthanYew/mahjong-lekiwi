# The sim-trained pickup (`docs/sim_rl_pickup.md`)

A state **teacher** trained with PPO in the Isaac twin, then a wrist-camera **student** distilled from it. Everything here
runs in Isaac Lab's venv (`~/IsaacLabTutorial/.venv`), from the repo root, except where marked. No arm. Isaac never runs
during an arm session.

## Running

```bash
PY=~/IsaacLabTutorial/.venv/bin/python
# is the task doable? a scripted pick at each even-hand14 spot (one copy each), corrected at the hover as the bench does
$PY -m sim_twin.rl.check --num_envs 14 --narrow 15 --aim 0.003 --steps 360 --visualizer none
$PY -m sim_twin.rl.check --num_envs 28 --low open --visualizer none     # a straight close from the low training starts
$PY -m sim_twin.rl.check --num_envs 4096 --speed 100 --visualizer none  # time only
$PY -m sim_twin.rl.check --touches sessions/20261221_212946_touchtest     # the jaws at the recorded touches: how far off the twin's mat
$PY -m sim_twin.rl.check --control narrow --num_envs 896                 # no pick: does the start itself knock a neighbour (or `still`)
# train (each run makes sessions/<time>_simrl_<stage>/ in the main checkout)
$PY -m sim_twin.rl.train nominal --num_envs 4096 --max_iterations 1500
$PY -m sim_twin.rl.train random  --num_envs 4096 --checkpoint <nominal run>/model_N.pt
$PY -m sim_twin.rl.train student --num_envs 512 --checkpoint <random run>/model_N.pt
# a slower last stage: the rate goes in the checkpoint, since resuming restores the optimiser's own
$PY -m sim_twin.rl.widen <student run>/model_N.pt model_N_lr1e-4.pt --learning-rate 1e-4
$PY -m sim_twin.rl.train student --num_envs 512 --max_iterations 400 --checkpoint model_N_lr1e-4.pt \
    agent.algorithm.learning_rate=1e-4
# a student carried on under random prints and lights (look.py); widen sets the rate, the checkpoint's own wins otherwise
$PY -m sim_twin.rl.widen <student>.pt student_lr5e-4.pt --learning-rate 5e-4
$PY -m sim_twin.rl.train student_looks --num_envs 512 --max_iterations 400 --checkpoint student_lr5e-4.pt \
  agent.algorithm.learning_rate=5e-4
# a student carried to a retrained teacher; the average of a run's last checkpoints
$PY -m sim_twin.rl.widen <student>/model_N.pt model_N_tNEW.pt --teacher <random run>/model_M.pt
$PY -m sim_twin.rl.widen <run>/model_2796.pt model_avg.pt --average-with <run>/model_2400.pt <run>/model_2500.pt ...
# evaluate (writes sessions/<time>_simrl_eval_<stage>/evaluation.json)
$PY -m sim_twin.rl.evaluate --checkpoint <random run>/model_N.pt --stage random
$PY -m sim_twin.rl.evaluate --checkpoint <student run>/model_N.pt --stage student \
    --teacher-result <teacher's evaluation.json>
# clips: one episode at each spot, the wrist view beside the arm (sessions/<time>_simrl_clips_<policy>/)
$PY -m sim_twin.rl.clips --checkpoint MODEL.pt --policy teacher|student
# a progress reel: the same spots from successive checkpoints' clips (same --seed), captioned
$PY -m sim_twin.rl.reel CLIPS_1 CLIPS_2 ... --out reel.mp4 --spots 1 7 13
# the starts (the repo's env): rebuilds assets/hover_pool.npz
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.hover_pool
# step 3, the student on real wrist frames, open loop (no arm): inputs, the student, the table and a picture sheet
OUT=~/Projects/mahjong-lekiwi/sessions/$(date +%Y%m%d_%H%M%S)_simrl_realframes
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.real_frames prepare $OUT      # [--sessions S ...]
$PY -m sim_twin.rl.real_frames act $OUT --checkpoint <student>.pt
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.real_frames report $OUT
# the side-by-side: the same moments drawn by the student's own sim camera (the simulator), then act and report again
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.real_frames moments $OUT
$PY -m sim_twin.rl.real_render $OUT       # [--draws 8] [--shift-mm 5 --shift-draws 4] [--limit N] [--where]
# the swap test: one part of the picture at a time taken from the other (the sim's masks first, one look)
$PY -m sim_twin.rl.real_render $OUT --masks       # [--nominal: a geometry check, its own file]
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.real_swap build $OUT
$PY -m sim_twin.rl.real_swap act $OUT --checkpoint <student>.pt     # the teacher in the same checkpoint answers too
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.real_swap report $OUT
# the made looks (the mat's print, the light): do they move the student as the real picture does?
$PY -m sim_twin.rl.real_render $OUT --looks
$PY -m sim_twin.rl.real_look act $OUT --checkpoint <student>.pt
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.real_look report $OUT
$PY -m sim_twin.rl.evaluate --checkpoint <student>.pt --stage student --look train     # closed loop under them
# the demo pace ("The demo pace", below): train, evaluate and export with SIMTWIN_PACE=demo; compare the motion with the demos
SIMTWIN_PACE=demo SIMTWIN_MAT=touched SIMTWIN_POLICY_TABLE=touched $PY -m sim_twin.rl.train random --num_envs 4096
$PY -m sim_twin.rl.evaluate --checkpoint <run>/model_N.pt --stage random --pace demo --mat touched --policy-table touched \
    --log-joints
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.demo_ref build        # sim_twin/assets/demo_ref.json from the fwd demos
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.demo_ref compare <eval>/joints.npz sessions/<time>_student
```

The student on the arm: export it once (Isaac's venv, no simulator), then `scripts/run_student.py` in the repo's env
(`docs/usage.md`, "The sim-trained student on the arm"):

```bash
$PY -m sim_twin.rl.export_student <student>.pt --table config|touched [--pace none|demo]   # writes <student>.student.pt: TorchScript, checked on load
~/miniforge3/envs/lerobot/bin/python scripts/run_student.py --student <student>.student.pt --sim --trials 2 --tile 8D
```

Everything after the stage in `train` goes to Isaac Lab's RSL-RL trainer (`--seed`, `--max_iterations`, `--video` ...).
`run.json` in the session has the command and the git commit; the trainer's checkpoints, configs and tensorboard are
under `logs/rsl_rl/<teacher|student>/<run>/`.

## Files

| File | Runs in | What |
|---|---|---|
| `tasks.py` | Isaac | The tasks, registered with gymnasium: `-Nominal`, the randomised teacher's, `-Camera` (the student's), `-Camera-Looks` (the student's under `look.py`'s random looks) |
| `env_cfg.py` | Isaac | The scene (the arm with its jaw colliders only, a kinematic table and LeKiwi, 14 tiles), observations, events, rewards, terminations, physics |
| `camera_env_cfg.py` | Isaac | The student's task: the jaws fit's wrist camera on the gripper, the appearance randomised |
| `mdp.py` | Isaac | The task's terms: the episode's draws, the servo model as the action, the tracker that decides how an episode ends, the rewards |
| `camera.py` | Isaac | The wrist camera's mount and image for the student |
| `agents.py` | Isaac | PPO (teacher) and distillation (student) settings, the tutorial's |
| `kin.py` | either | `mahjong.kinematics` batched in torch; the command's step and the joint inputs both policies see |
| `layouts.py` | either | The training hands and even-hand14, batched |
| `hover_pool.py` | the repo's env | The starts: the bench's hover over a tile (and, for training, a low pose), solved once |
| `check.py` | Isaac | The scripted pick above |
| `widen.py` | either | Edits a checkpoint: a new observation (zero-weighted), an input shifted, the learning rate a resumed run trains at |
| `train.py`, `evaluate.py`, `clips.py`, `reel.py` | Isaac | Training in a session folder; the spec's evaluation; the clips; a progress reel from them |
| `real_frames.py` | both, by step | Step 3: the student on recorded real attempts, open loop (inputs and report in the repo's env, the student in Isaac's, no simulator) |
| `real_render.py` | Isaac | Step 3's side-by-side: each real moment drawn by the student's own camera, under training's random looks |
| `look.py` | no Isaac | The picture's look made again from the renderer's parts: the mat's print, the light's balance and shadows, the tiles' gloss (`camera.relit_wrist_rgb`, `camera_env_cfg.with_look`; the task `-Camera-Looks`) |
| `real_look.py` | both, by step | Whether a made look moves the student as the real picture does, with two looks wrong on purpose |
| `export_student.py` | Isaac's venv, no simulator | The student as TorchScript for the arm (`mahjong/student.py`), with probes the loader reruns |
| `real_swap.py` | both, by step | Step 3's swap test: the real and drawn pictures with one part (mat, jaws, tiles) taken from the other, and the teacher's answer at each drawn moment |
| `demo_ref.py` | the repo's env | The demos' motion (close time, pan and roll corrections, reversals, speed, the lift's path) measured one way on demos, `evaluate.py --log-joints` rollouts and real attempts; writes `sim_twin/assets/demo_ref.json` (the demo pace's gate 1) |

## What the scripted pick found (2026-12-11)

The task can be done in this twin, but only after two changes:

- **The tutorial's contact settings let squeezed tiles slide out.** With MJWarp's data refreshed every second step and
  a pyramidal friction cone, the jaw forces read 0 for 4-5 steps at a time during the lift, and centred grasps slid out
  of the jaws at the top (5 of 11 grasps). Data every step and an elliptic cone held every grasp that reached the
  close (9 of 9, then 13 of 14 picks clean).
- **The close-height band is the bench's measure.** The bench's 0-5 mm is from FK of the readings, which puts the tip
  4-7 mm below its true place. This asset's jaw colliders reach 7-9 mm below `kinematics.pincer_tip`, so at a true
  5 mm they are on the table. The tracker scores the close in the readings' view; the true height is logged beside it.
  The scripted picks closed at a true 10 mm, which reads 3-7 mm on the bench.

Also:

- **The hover misses.** A command solved through the readings misses by 10-15 mm sideways under the servo model, as
  on the arm, so the script corrects at the hover's height before going down, as the bench's measured correction does.
  Correcting lower put the fixed jaw on the tile's top.
- **Speed:** 4096 copies step at 44,000 steps a second with zero actions on the RTX 5080 laptop, but train at
  16,000 (nominal) and 13,000 (randomised): a PPO iteration (64 steps a copy) takes 16-20 s.

## What training found (2026-12-11)

Sessions are in the main checkout's `sessions/`. Each run's `run.json` has its command and commit.

- **From the hover alone PPO learned to keep still** (`20261211_125819_simrl_nominal`, stopped at iteration 40: 99%
  timed out, mean reward 0). A shove or knock on the way down cost more than the approach paid. Training episodes now
  start part-way, as IsaacLabTutorial's grasp does: for targets turned under 8°, a fifth start low and open, a fifth
  with the jaws at the tile and a fifth 25 mm up (`env_cfg.LOW_SHARE`). The policy's reference is still the hover, and
  the evaluation always starts there.
- **Still keeping still with the low starts** (`_131257`): nothing paid for closing until the grasp. The gripper now
  steps up to 10 points a step (it stepped 4.5, as the joints do), `close_progress` pays each new low of the gripper's
  command while the jaws are in place, and the approach weighs ×3.
- **Grasping cost more than it paid** (`_132004`, found by `check.py --trace`): the squeeze cost was a full −5 a step
  above 10 N, and every close squeezes 20-35 N. It now starts at 20 N and grows over 20 N (`_132742` then grasped).
- **The lift reward was farmed** (`_132742`): paid every step for the tile's height, holding a tile at 30 mm all
  episode earned more than a clean pick, which ends the episode. It now pays each new 5 mm high once.
- **A NaN reward crashed the trainer** at iteration 131 (`_134903`); every reward is now made finite.
- **Grasped and lifted, then timed out** (`_141303`, resumed from `_132742`'s model_100): 68% of episodes from the hover
  grasped and lifted, but the lift paid only up to 55 mm, about the success height, so nothing pulled the tile on to
  60 mm. Paid up to 80 mm, it picked 71% at iteration 200 and 92% at 250.
- **Nominal teacher, model_200** (`20261211_144023_simrl_eval_nominal`, 896 episodes): 99.7% clean, but closing at
  −3 to +7 mm by the bench's measure (band 0-5) and with up to 39% of a spot's clean picks shoving the tile past 3 mm.
  Close height weighed ×6 and shoves ×15.
- **Randomised, from the nominal model_250**: 99.9% clean straight away (`_145618_simrl_eval_random`), still out of
  the band and shoving. 50 iterations with the new weights (`20261211_145221_simrl_random`, model_300,
  `_151246_simrl_eval_random`) brought shoves under the mark at every spot. The band didn't follow: the true close
  height stayed within 4-5 mm (p10-p90) at each spot while the bench's measure of it spread over 6-8 mm, the readings'
  error under the zero offsets' ±1°. The policy saw only the true height. `obs_joints` now carries the bench's, and
  `widen.py` gave the trained network the input (`20261211_151951_simrl_random`, from model_300 widened).
- **The near spots stayed over the band** (model_350, `_153822_simrl_eval_random`: spots 4 and 6 at 9% and 16% in
  band). A close 1.5 mm over the band cost about 0.4 against a success's 6.7. Scripted closes at a true 6 mm there read
  2-4.5 mm and were clean, so the band was reachable. Close height ×2.5, its score falling over 4 mm, not 7
  (`20261211_154410_simrl_random`): at model_400 every spot's median close was inside the band
  (`_160258_simrl_eval_random`), 59-86% of closes in it, and model_450 no better.
- **Paid alike anywhere in the band, closes spilled over its edges.** Full marks now only 1 mm inside it
  (`20261211_162334_simrl_random`); model_500 passed the band at spots 8 and 10, the others 62-89%
  (`_164214_simrl_eval_random`).
- **The teacher closed on the way down**: the bench's tip height fell 1-2 mm in the step before the close at the near
  spots and 3.5-4.4 mm at the far ones, the weakest in band. `close_still` pays for a still tip at the close
  (`20261211_164733_simrl_random`, from model_500).
- **Settled, but stopping high.** With `close_still` at 150 the tip moved 0.2-0.5 mm in the last step, but stopped
  at 4-5 mm (`20261211_172629_simrl_random`, model_700: 55-98% a spot in band). A close-height score peaking at the
  band's middle didn't move it (model_750, `_182534_simrl_eval_random`).
- **The noise kept it high.** Shifting model_750's bench-height input by 5 mm (it then stops about 1 mm lower)
  passed the band at 11 of 14 spots, clean 99.3% (`_183347_simrl_eval_random`), and summing every reward term over the
  same episodes the lower teacher earned more (19.5 against 19.2). Yet training from it brought the closes straight back
  up within 50 iterations (`20261211_183539_simrl_random`, model_800). The actor's exploring noise had grown to 0.25 of
  a step under the tutorial's entropy bonus, about 1.1° a joint a step, and the deterministic teacher kept the margin
  the noisy one needed. The randomised stage now trains with the noise held to 0.03-0.1 and no entropy bonus
  (`agents.TeacherRandomPPOCfg`). From the shifted model_750 (`widen.py --shift-at`), 50 iterations kept the closes
  low: 10 of 14 spots in band (`20261211_190427_simrl_random`, model_800, `_192254_simrl_eval_random`).
- **Training still drifts the closes up, only slower.** model_850 passed 9 spots; told to stop 3 mm lower it passed
  13 (`model_850_lower3mm`); 50 more iterations from that brought it back to 8 (`20261211_194152_simrl_random`,
  model_900, `_200158_simrl_eval_random`). Training stopped there.
- **The teacher the student learns from: `model_850_lower3mm`** (`20261211_190427_simrl_random`). 1,792 episodes,
  128 a spot (`20261211_200317_simrl_eval_random`): clean 99.3% (93.8-100% a spot), shoves within the mark everywhere,
  grip 3-7 mm off the tile's middle and 9-15 mm deep (medians). The close band passes at 13 spots (93-100% in it); spot 13, the
  far corner, has 86%. **So the teacher fails the spec's pass on one mark at one spot.** At the far spots the bench's
  measure reads 8-10 mm under the truth, so a close in its band there is a true 10-12 mm: grips 9-11 mm deep against
  13-15 mm at the near spots.

## What distilling the student found (2026-12-11)

128 episodes a spot (1,792), held to the teacher's evaluation (`20261211_200317_simrl_eval_random`).

- **At 5e-4 the student wandered.** 1,000 iterations (`20261211_200327_simrl_student`, behaviour loss 0.26 to 0.02):
  model_999 clean 98.3%, within 10 points of the teacher everywhere, shoves within the mark, but the band failed at 6
  spots (`_213816_simrl_eval_student`). 370 more (`20261211_214338_simrl_student`): model_1100, 1200 and 1300 failed 7,
  5 and 7 spots (`_221748`, `_222037`, `_221358`). Its closes sat at the teacher's medians but spread 0.5-1 mm wider,
  enough to cross the band's edge where the teacher has little room (spots 4, 13, 14).
- **At 1e-4 it settled.** From model_1200, 400 iterations (`20261211_222126_simrl_student`; `widen.py --learning-rate`):
  model_1300, 1400, 1500 failed 3, 1 and 4 spots (`_223404`, `_224352`, `_225359`). **model_1599 passed every mark**
  (`_230229_simrl_eval_student`): clean 98.3% (90.6-100% a spot), the band 90.5-100% a spot, shoves within the mark.
- **On a seed no checkpoint was chosen on** (2002) it passed again (`_230528_simrl_eval_student`, against the teacher's
  `_230343_simrl_eval_random`): clean 98.1%, the band 90.6% at spot 13 and higher elsewhere. The teacher fails spot 13
  there too (88.3%); the student is held to the teacher's clean rate, not its band. A narrow pass: spots 12 and 13 by
  half a point at seed 1001, spot 13 at 2002.
- **Clips:** `20261211_214427_simrl_clips_student` (model_999, 14/14 clean); a reel of the teacher at 300, 500 and 850
  and the student at 999, spots 1, 7 and 13: `20261211_2150_simrl_reel/reel.mp4`.

## Main's remount moved the table, and both policies closed high (2026-12-11)

Main's 2026-12-10 remount lowered config's table 3.5 mm in the arm's frame (computed, not touched), and the twin lays its
table there. Over it, with the starts rebuilt, the teacher and model_1599 closed 1-2 mm higher: the band failed at 11
and 5 spots (`20261211_231007_simrl_eval_random`, `_231147_simrl_eval_student`); both still picked 98.9-99.9% clean.
Training had moved the true table ±3 mm around config's but never config's, so the band sat at one height in the arm's
frame and the policies could learn it.

- **Now config's table moves too**, ±5 mm a training start (`hover_pool.PLANE_M`; the true table, tiles, the bench's
  floor and readings ride on it). The evaluation stays at config's.
- **The teacher hasn't come back into the band.** 200 iterations from model_850_lower3mm with the draw
  (`20261211_231816_simrl_random`): models 900-1049 failed the band at 11-13 spots, clean 99.2-99.7%
  (`_233909`, `_235703`, `20261212_001312`, `_002924`). model_1049 with its input shifted 4, 6 and 8 mm failed 4, 5
  and 11 (`_003037`, `_003142`, `_003250`): the far spots went low while near spots 4 and 6 stayed high. 100 more from
  the 4 mm shift (`20261212_003405_simrl_random`) failed 6 (`_010834`, `_010938`), spots 4 and 6 closing at 5.7-6.1 mm.
- **At spots 4 and 6 it is the test, not the teacher** (corrected 2026-12-12: the first reading of the scripted closes
  below took `check.py`'s copy numbers, which count from 0, for spots). Every near spot closes at about the same true
  height, 6-6.5 mm, just above where spots 2 and 4 start pressing the table (a true ~5 mm). What differs is how far the
  bench reads under the truth: 4.8 mm at spot 10, 1.2-1.6 at spots 6 and 4. Scripted closes under the spec's draws
  (`check.py --random`, 20 a spot): at spot 4 the bench reads from 2 mm under the truth to 2 mm over it, so without
  going under a true 5 mm at most 43% of closes could be in band (spot 6: 70%). No policy passes there.
- **What spreads the reading:** at the arm check's measured offsets (±0.3°, below) scripted closes at spot 4 still read
  1.5-7.7 mm; with the ±3 mm table draw off as well, 11 of 11 and 13 of 15 clean closes were in band (spot 6: 20/20,
  17/20); with it at ±1 mm, 10/12 and 12/15 (spot 6: 18/20, 15/20). The table's draw is most of it.
- **Every evaluation in this file ran with the table's tilt about the wrong point** (fixed after: `mdp.py`'s reset):
  at the randomised stage's slopes, up to 0.01, the true top sat up to 1.5 mm off the plane the tiles were laid on and
  the clearances measured from. How much that moved the scores isn't measured.
- **The evaluation now draws the joint offsets as the arm measured them** (owner, 2026-12-12): within ±0.3° of the
  arm check after the remount (`20261210_100223_jointcheck`: shoulder lift +1.9°, elbow −8.2°, wrist flex +0.5°),
  where training keeps ±1°. `evaluation.json` records both. There, `model_1049_lower4mm` and the band-weighted
  `model_1148` (`20261212_075619_simrl_random`, close height paid 300) fail only the band at spots 4 and 6, 57-67%
  (`20261212_084726_simrl_eval_random`, `_084821`).
- **And the true table within ±1 mm of config's** (owner, 2026-12-12), as a touch test should put it; training keeps
  ±3 mm. Scripted closes then reach the band 75-90% of the time at spots 4 and 6, where at ±3 mm no close could. The
  remounted table was touch-tested on 2026-12-21 and the assumption fails: 2-18 mm off in the twin's measure
  (`docs/sim_rl_pickup.md`, "The touch test of the remounted table"; `assets/touched_table.json`).
- **Stopped there (owner, 2026-12-11):** the branch was handed back with the student passing over the table it was
  trained on and failing over main's; the teacher over the new table was the next branch's first task.

## Over main's table: teacher and student pass (2026-12-12)

Everything here is under the evaluation's measured draws above (joint offsets ±0.3° of the arm check, table ±1 mm),
over main's remounted table, with the table-tilt fix in.

- **Teacher: `model_1148_lower3mm`.** `model_1049_lower4mm` (the plane-draw run `20261211_231816_simrl_random`,
  shifted 4 mm), trained 100 more iterations with the close height paid 300 (`20261212_075619_simrl_random`), then
  shifted 3 mm lower (`widen --shift-at 18 --by 0.06`). Shifts of 2 and 4 mm, and 5 mm on `model_1049`, each failed a
  spot (`20261212_095606`-`_095908_simrl_eval_random`).

  | Seed | Clean | Lowest band (spot) | Passes | Session |
  |---|---|---|---|---|
  | 1001 | 98.7% | 90.0% (13) | yes | `20261212_095800_simrl_eval_random` |
  | 2002 | 99.2% | 88.2% (13) | no: spot 13 | `20261212_100450_simrl_eval_random` |
  | 3003 | 98.8% | 92.2% (6) | yes | `20261212_122054_simrl_eval_random` |

  Spot 13 misses low by the bench's reading (it reads just under 0 where the tip is truly ~10 mm up); a shift that
  fixes it puts spots 4 and 6 back out of the band, so the teacher is a narrow pass there.
- **Student: `model_avg2400-2796`.** `model_1599` given the new teacher (`widen --teacher`), 400 iterations at 5e-4
  (`20261212_100242_simrl_student`; `model_1998` failed the band at spots 2, 4, 6), then 800 at 1e-4
  (`20261212_104531_simrl_student`, `20261212_112904_simrl_student`). Those checkpoints swing: each fails one to three
  spots at 80-90% in the band, a different set each time (`model_2397` passed seed 1001 and failed spot 2 on 2002;
  `model_2700` the reverse at spot 13). The average of `model_2400`-`model_2796` (`widen --average-with`) passes on
  all three seeds, the third (3003) not used to choose it:

  | Seed | Clean | Lowest band (spot) | Lowest clean (spot) | Session |
  |---|---|---|---|---|
  | 1001 | 97.8% | 91.6% (13) | 92.2% (11) | `20261212_121756_simrl_eval_student` |
  | 2002 | 98.5% | 94.2% (13) | 94.5% (13) | `20261212_121941_simrl_eval_student` |
  | 3003 | 97.5% | 91.4% (13) | 90.6% (13) | `20261212_122239_simrl_eval_student` |

  Within 10 points of the teacher's clean rate at every spot; clean picks with a shove at most 4.0% of a spot's
  (seed 2002; 3.2% on the others; the mark is 10%). Each seed is compared with the teacher's evaluation on the same
  seed.
- **Training's draws moved with the evaluation's centre:** the reset draws every offset around
  `mdp.ARM_CHECK_OFFSETS`, so from 67cf1aa training's ±1° sits around the post-remount fit, not the pre-remount one
  (wrist flex 0.6° and elbow 0.5° apart). The teacher (`20261212_075619_simrl_random`, started before it) trained
  around the old fit; the three student runs above around the new.
- **What the pass rests on:** the owner's measured draws (the touch test of 2026-12-21 put the real mat 2-18 mm off
  the twin's table, outside them: `docs/sim_rl_pickup.md`, "The touch test of the remounted table"); the band scored in the bench's measure (my reading of the spec); and the sim twin, which models neither
  the new layouts nor the LeKiwi base's new place. Nothing has run on the arm.

## Over the touched mat: teacher and student fail (2026-12-21)

The 12-16 student (`20261216_120624_simrl_lower025/model_by0.012.pt`, the one exported for `run_student.py`) and its
teacher (`model_1148_lower3mm`) with the mat where the 2026-12-21 touch test put it (`evaluate.py --mat touched`,
`spec.MAT_PLANE`), the bench's measure still over config's table. Seeds 4004/6006/7007, both looks, and a control over
config's table on the same code: `sessions/20261221_221720_simrl_touched_mat` (`run.sh`, `summary.txt`).

| | config's table | touched mat |
|---|---|---|
| teacher | 98.8% clean | 47.2% (pressed the table 50.3%) |
| student, training's looks | 95.7% | 33.4% (pressed 37.2%, shoved 20.6%) |
| student, Newton's look | 96.0% | 34.6% (pressed 41.0%, shoved 18.2%) |

The control matches the 12-16 pass within half a point. Every spot fails for the student; the teacher keeps spots
10-14 (96-100%) and loses the rest. The loss follows the mat's rise over config's at the spot: 13-17 mm (spots 1, 3, 5,
7, 9: the student 0-7%), 4-8 mm (the even spots: 14-84%). The policies close where config's table says the tile is.

## Retrained on the touched mat (2026-12-22)

Owner, 2026-12-22: retrain over the measured mat. `sessions/20261222_113657_simrl_retrain_touched` (`check.sh`, `teacher.sh`, `student.sh`, `runs.txt`,
`summary.txt`).

- **The policy measures its height from the mat** (`SIMTWIN_POLICY_TABLE=touched`, with `SIMTWIN_MAT=touched`): its
  tip-clearance input, the close band and the floor are over the touched mat as the arm's readings put it
  (`readings_plane`), not config's table. Trained over config's table it would have learned to close 1-13 mm "over"
  it: a calibration in its weights (the 2026-12-11 lesson above). On the arm the export carries the plane
  (`export_student`'s `table_plane`) and `mahjong/student.py` measures from it; the bench, ACT and the hover keep
  config's table. The starts are `hover_pool_touched.npz`: low and mid poses true heights over the mat, targets within
  20 mm of the touched region.
- **Reading the mat alone isn't enough** (`check_*`): the 12-12 teacher 68.7% clean, the 12-16 student 52.4%, mostly
  pressing the table at the far column.
- **Teacher:** `model_1148_lower3mm`, 200 iterations on the touched mat (`20261222_114921_simrl_random`, close height
  paid 300, as it was trained), then `widen --shift-at 18 --by 0.04` (2 mm lower): **98.9% clean** over three seeds
  (`teacher_model_1347_lower2mm_*`). Shifts of 1 and 1.5 mm, and none, failed the same spots' band.
- **Student:** the 12-16 student (`model_by0.012.pt`) moved onto that teacher (`widen --teacher`), 400 iterations at
  5e-4 and 400 at 1e-4 under the random looks (`20261222_130605_simrl_student_looks`, `20261222_135119_...`), the
  last five averaged (`student_avg.pt`, exported `student_avg.student.pt`): **94.9% clean (training's looks), 95.2%
  (Newton's)**, against 33.4-34.6% before. Every spot at least 89% clean pooled.
- **It fails the close band at spots 4, 5, 6 and 8** (6: 21-37% in band; 4: 64-75%), as the teacher does, and two
  marginal marks once each (spot 6 13 points under the teacher with Newton's look on two seeds; spot 13 10.6% shoved
  on one). **The band there is the twin's two planes disagreeing**: with the tip truly 3 mm over the mat, what the policy
  reads is 1.0-2.5 mm more at spots 4-8 and 1.1-3.3 mm less at 11-14 (the readings plane and the twin's mat are
  separate fits to the same touches, 0.75 and 1.26 mm rms, through the arm check's offsets). The student's true close
  there is 1.8-3.6 mm, like the passing spots'. On the arm only the readings plane matters.
- **Scored by the true height instead (owner, 2026-12-22; `evaluate.BAND_MEASURE`, `rescore.py`) the failures move,
  they don't go:** spots 4-8 pass, and 1, 2 and 11-14 fail, where the reading sits under the truth (spot 14 truly closes
  at a median 6.2 mm, in band 13-26%). The teacher by the truth fails 11-14 (and 1-2 on some seeds). The student learnt
  to close in band by its reading, so as long as the twin's truth and reading disagree by up to 3 mm one of them fails.
  The fix is in the twin, not the student: a mat that agrees with the readings plane at the closing poses.

## The student on real frames, step 3 (2026-12-12, first run)

`real_frames.py` gives the student what it would have had at each step of a real bench attempt, built as the sim
builds it, and reads its answer as the tip's move over one step. Run on `model_avg2400-2796`
(`sessions/20261212_145051_simrl_realframes`, 112 attempts, every step up to each attempt's own close; none had a
person take over).

- **Which recordings.** Every bench session since the 2026-12-10 remount laid its tiles face up (white faces, printed
  characters), which the student never saw: a first run on them (`20261212_142409_simrl_realframes`, 45 attempts) was
  out of its scope. The face-down ones are from before the remount: paired.py's two, bright daylight (`20261129_100338`)
  and the ceiling light (`20261120_181225`), v13 with v17 and v14. Their tiles sat 40-75 mm farther from the arm than the
  twin's even-hand14 spots (FK of the hovers' readings against the pool's), inside the training starts' reach (a fifth
  are at x >= 0.22 m); the tip heights are over the table config had then (3.5 mm higher).
- **The inputs look like the sim's.** Every joint input's mean on real steps is within about 2 standard deviations of
  the student's own normaliser (the sim's statistics). The real hover's wrist sits flatter than the sim's average.
- **The picture steers it.** Another attempt's frames, at the same point of its descent with every other input
  unchanged, move the student's answer 3.4 (hover), 4.3 (descent) and 6.9 (just before the close) times as much as
  making the frames 20% darker or brighter does. With a flat grey picture, every other input unchanged, it goes up
  (median 7 mm a step at the hover): down in 0 of 112 attempts at the hover and 12 of 112 in the descent, where with
  the real frames it goes down in 109 and 103. What sends it down is what it sees in the real camera.
- **Open loop can't say much more.** The attempt's own policy drove, so every input but the picture is its
  trajectory; the student commands well ahead of the servo model, where ACT's commands sit near the readings, so their
  step sizes don't compare (median 25 mm a step apart at the hover). And it can't show where the student would close:
  each of its narrowing steps lands on the other policy's opening. A first version of the report counted a close
  there and found one at the hover in every attempt; that was this, and the count is gone.
- **The pictures differ plainly** (`sheet.png`): the real mat has bold blue, yellow and white stripes and the sim's is
  one flat colour; the real jaws are teal, the sim's any colour.
- **The side-by-side** (same folder, `paired_report.json`, `drawn_sheet.png`): at three moments of each attempt the
  student's own sim camera (`real_render.py`) draws the arm at the real readings plus the arm check's offsets of the
  time, the tiles where the scan before the attempt found them and the table as each session's map has them
  (`twin.layout`: the scan against where the arm's closes took the tiles, 4.1 and 4.9 mm median fit; it puts the tiles
  about 5 cm farther out than the RealSense did, and without it the drawn tiles sat about 100 px of 640 low). Eight of
  training's random looks a moment (seeds 5005-5012); a moment redrawn under its seed is identical. The student then
  answers from each drawn picture with the real moment's other inputs:

  | moment | goes down: real, drawn (most looks), both | real to drawn | drawn among themselves | a 5 mm tile shift | another attempt's frames |
  |---|---|---|---|---|---|
  | hover | 110, 112, 110 of 112 | 15.7 mm | 3.4 mm | 4.5 mm | 11.8 mm |
  | descent | 101, 112, 101 of 112 | 20.3 mm | 3.2 mm | 3.7 mm | 13.5 mm |
  | preclose | 40, 72, 40 of 112 | 15.3 mm | 4.4 mm | 5.6 mm | 13.7 mm |

  (Medians over moments of how far apart the student's tip moves are, mm a step. The 5 mm shift: every tile moved 5 mm
  out and 5 mm in along base x under the first four looks (`drawn_shift.npz`), each against its own look unmoved.)
  - **It goes the same way on both.** Where it goes down on the real picture it goes down on the drawn ones.
  - **But not as far.** Most of the gap is along base x, toward the tile from the hover (which sat 4.5 cm past it):
    medians of 33, 33 and 24 mm a step at the three moments on the drawn pictures, 17, 15 and 9 on the real; sideways
    6-9 mm apart, the real and drawn going opposite ways; vertical 2-4 mm apart. The gripper agrees until just before the close.
  - **It's the picture's look, not where the tiles were put.** A real picture's answer is 3-6 times as far from the
    drawn ones as training's looks spread them, as far as another attempt's picture is, and 3-5 times what moving the
    tiles 5 mm does (the map's own error). Which part of the look (the striped mat, the jaws, the light) isn't measured.
- **Next (done 2026-12-15):** which part of the look, by swapping parts of the pictures: "The swap test" below.
- **The evaluation isn't exactly repeatable.** The same student, seed and code gave clean 97.5%, 97.9% and 97.7% and a
  lowest band of 91.4%, 90.8% and 94.1% (`20261212_122239`, `20261212_143407`, `20261212_143601_simrl_eval_student`; the
  last two after `kin.joint_inputs` took over `mdp.obs_joints`' formula unchanged). The seed fixes the draws; the GPU's
  physics varies a few tenths of a point from run to run. All three pass. A fourth, after the reset's arm, table and
  tile placement moved into `mdp.place_arm`, `place_table` and `place_tiles` for the side-by-side
  (`20261212_163225_simrl_eval_student`): clean 98.4%, lowest band 92.2%, passes.

## The swap test: which part of the look (2026-12-15)

`real_swap.py` on the side-by-side's 336 moments (`sessions/20261215_142325_simrl_swap`, the inputs linked from
`20261212_145051_simrl_realframes`; student `model_avg2400-2796`). `real_render --masks` draws one of training's looks
(seed 5005) with the scene labelled, so each drawn picture has a mask of its jaws, tiles and mat through the same lens.
The jaws are the sim's mask grown 2 px; the tiles the sim's or the real picture's (`real_tiles`; `mask_check.png`); the
mat is the rest. Each part is pasted from one picture into the other, the seam feathered, and the student answers with
the real moment's other inputs. The teacher, whose weights are in the student's checkpoint, answers each drawn moment
from the sim's tile poses and the real joint inputs. `swap_report.json` has every row.

Share of the real-to-drawn gap closed along base x (0: the drawn picture's answer, 1: the real one's; medians over
moments at least 3 mm apart). The three parts cover the picture once, so a part's reverse (the real picture with the
sim's part) is the same picture as the drawn one with the real other two: one row, not a second piece of evidence.

| picture | hover | descent | preclose | all |
|---|---|---|---|---|
| drawn + real mat | 0.50 | 0.34 | 0.37 | 0.41 |
| drawn + real mat's pattern | 0.53 | 0.30 | 0.28 | 0.38 |
| drawn + real tiles | 0.14 | 0.19 | 0.52 | 0.26 |
| drawn + real tiles, no real mat | 0.16 | 0.26 | 0.70 | 0.32 |
| drawn + real jaws | 0.02 | 0.05 | 0.03 | 0.03 |
| drawn + real mat and tiles | 0.89 | 0.88 | 0.96 | 0.91 |
| drawn + real mat and jaws | 0.57 | 0.50 | 0.40 | 0.51 |
| drawn + real jaws and tiles | 0.25 | 0.30 | 0.72 | 0.35 |
| drawn, tiles in real tiles' colours | -0.02 | -0.02 | 0.02 | -0.01 |
| drawn, real's colour | 0.00 | -0.01 | 0.00 | 0.00 |
| real, mat flattened | 0.19 | 0.24 | 0.72 | 0.36 |
| real, blurred | 0.93 | 0.98 | 1.05 | 0.99 |

- **The real picture's answer is the one that falls short.** The teacher moves -32 to -37 mm a step along x at the
  three moments, 6-11 mm from the student's answer on the drawn picture (-24 to -34) and 19-27 mm from its answer on
  the real one (-9 to -17).
- **The mat and the tiles together are the gap** (0.88-0.96 by moment, 0.86-0.99 by session and
  moment); no single part is at every moment.
- **The mat is the larger part at the hover and descent, by its stripes.** Its pattern at the sim mat's colour closes as
  much as the real mat itself. Flattening the real mat to one colour brings back most of the missing move at the hover
  and descent, and a quarter near the close.
- **The tiles are the larger part near the close, not by their colour** (the sim's tiles recoloured move nothing), not
  by the striped mat that shows where only the sim has a tile ("no real mat" closes as much or more), and not by being
  out of place (next section). What's left is their shape and shading: the white sides, the shadows on and by them.
- **The jaws, the whole picture's colour and its sharpness don't matter:** at most 7% by moment.
- **The evening session is worse:** its gap is 27 mm a step against 10.7 in daylight (`20261120_181225` under the
  ceiling light, `20261129_100338` in daylight). Its shadows are in the mat and tile parts, not tested apart.
- **The rule written before the run doesn't fit cleanly:** the mat reaches 0.5 only at the hover, and closes 0.38-0.50
  over all moments, too much for "several parts add up" (no part over 0.3), though that is the nearest reading.
- **Two earlier runs are superseded.** `20261215_122035_simrl_swap` masked the real tiles badly (green tops only,
  sunlit ones missed, black shadows taken for tiles). `20261215_140127_simrl_swap` had the masks right and the drawn
  tiles out of place. The findings are the same in all three.
- **Next:** part B, one training round (the kill rule's first), on the looks below.

### The made looks, before any training (2026-12-15)

`look.py` makes the student's picture again with a printed mat and another light; `real_look.py` asks the student, not
trained on any of it, about the same 336 moments (`sessions/20261215_165909_simrl_look`, `look_sheet.png`). `closed` is
the swap test's share of the gap; `alike` the correlation, moment by moment, between what the look and what the real
picture change in its answer. For scale, the real mat and tiles pasted in together score 0.91 and 0.93.

| look | closed | alike |
|---|---|---|
| the real mat's photo in its place | 0.12 | 0.46 |
| each session's light (its direction, dark shadows) and a gloss on the tiles | 0.33 | 0.30 |
| both | 0.58 | 0.56 |
| both, the photo 90 mm across its stripes (wrong on purpose) | 0.65 | 0.40 |
| both, the light from the other side (wrong on purpose) | 0.82 | 0.55 |

- **The student moves short on any print and hard light it hasn't seen, not on this mat's.** The wrong looks close as
  much of the gap as the right one, or more. So `closed` mostly says that a look unsettles it, and the swap test's shares
  are to be read that way too: which parts unsettle it, not what this mat's stripes tell it. The right print does agree
  better moment by moment than the wrong one (0.56 against 0.40); the right light no better than the wrong one.
- **The light matters beside the print.** The photo alone closes 0.12 where the real mat pasted in closed 0.41: the
  pasted one brings the real shadows on it. Training has had one light, from one side.
- **So train on many looks, not on this mat copied.** `with_look(cfg)` ("train") draws a third of episodes plain, a
  third the photo (moved, turned up to 10 degrees, tinted) and a third random stripes, with the light's level, share, shadow
  depth and side, and the tiles' gloss, varied. The light's side is one for all copies (Newton has one light), turned
  every 3-6 s.
- **Closed loop in the sim the student drops, but far less than its moves suggest:** 84.1% and 90.3% clean under
  training's looks (seeds 1001 and 2002, 1,792 episodes each, `eval_train_fixedlight_<seed>` there) against 97.4% with the
  picture as Newton draws it (1001, `eval_newton`), mostly shoving the tile; it fails a mark at 14 and 7 of 14 spots.
  Those are the round's starting point. The seeds differ that much because all copies share each light, so one
  evaluation sees only a handful: score this look on several seeds. (`eval_train`'s 91.0% is void: its first seconds
  were under the old light.)
- **The plan's check on the looks' spread isn't met:** one moment's answers are a median 10 mm apart across training's
  looks, where it asked for about 3-5. That is this student's unfamiliarity, which the round is for, but it is a bigger
  step than the earlier stages': start from a lower share of printed copies if it doesn't hold its clean rate.

### Round 1 under the looks: real pictures agree, two sim gates missed (2026-12-15)

`model_avg2400-2796` carried on with `train student_looks`: 400 iterations at 5e-4, 800 at 1e-4, the last five
checkpoints averaged (`model_avg.pt`, `round.sh` and every result in `sessions/20261215_201850_simrl_looks_round1`; the
runs `20261215_201856` and `20261215_210326_simrl_student_looks`). The three gates set before it:

- **Real pictures (passed).** On the same 336 moments and the same drawn looks as before training, all offline:

  | moment | real move / drawn (looks), before | after | real to drawn, before | after | between looks, before | after |
  |---|---|---|---|---|---|---|
  | hover | 0.61 | **0.90** | 13.1 mm | 6.7 | 8.7 | 4.5 |
  | descent | 0.53 | **0.91** | 15.9 mm | 7.5 | 10.2 | 4.7 |
  | preclose | 0.55 | 0.68 | 13.4 mm | 10.8 | 12.3 | 6.8 |

  The marks were 0.8 at hover and descent and a gap within twice the spread. The ceiling-light session gained most (hover
  0.33 to 0.84, descent 0.29 to 0.83), though its descent gap, 10.1 mm, is just over twice its spread (4.6). Just before the
  close it still moves a third short. It improved, so it isn't one of the kill rule's three.
- **Sim evaluation (missed, narrowly).** Clean 96.8 / 96.5 / 95.9% under the looks on seeds 1001 / 2002 / 3003 (the first
  two were 84.1 and 90.3) and 96.4 / 97.1 / 96.3% plain (97.8 / 98.5 / 97.5 before). Only seed 1001 under the looks passes: spots 4 and 6
  close in the band 81-89% of the time in the other five, mark 90%. Every miss there is too high: the median close is
  4.0-4.3 mm in a band that ends at 5, where the teacher's own is 4.0. Plain, it is also up to 12.5 points behind the
  teacher's clean rate at a spot (11, seed 3003), mark 10.
- **The picture steers it (half missed).** Another attempt's frames move it 6.9 / 9.5 / 7.4 times what brightness does
  (mark 3; 3.4 / 4.3 / 6.9 before). But on a flat grey picture it now goes down: at the hover in 112 of 112 attempts, 3.4 mm
  a step against 9.7 with the real picture, and 72 of 112 in the descent, where before it went up. It has learned a
  slow descent for when the picture tells it nothing. It doesn't just before the close (0 of 112).

**400 more iterations at 1e-4 changed little (2026-12-16)**, `sessions/20261216_103928_simrl_looks_round1b` (run
`20261216_103932_simrl_student_looks`, `model_4100`-`model_4393` averaged, chosen before any score):

- Real pictures: 0.92 / 0.91 / 0.69 of the drawn move at hover / descent / preclose, the gaps unchanged to 0.1 mm.
- Sim: clean 96.8 / 96.8 / 96.3% under the looks, 95.6 / 97.2 / 96.0% plain. One of six evaluations passes again (3003,
  looks). Over the three seeds together spots 4 and 6 are in the band 91.2 and 90.1% under the looks (90.7 and 89.3), 87.6
  and 89.0% plain (85.8 and 88.3). Plain, seed 2002 also shoves just over the mark at spots 11 and 12 (11.5 and 10.5%, mark 10),
  and spot 11 on 3003 is 10.2 points behind the teacher's clean rate (mark 10). More of the same training isn't the fix.
- Steering: other/bright 7.8 / 9.8 / 9.3. On flat grey it goes down at the hover in 112 of 112 (4.5 mm a step), the descent
  in 82 and just before the close in 2: a little more than before. Grey pictures in training wouldn't cure that: the
  teacher knows the tile, so it would label them "go down". It takes a check outside the policy that stops on a
  picture with nothing in it: `camera.blank`, in `policy.run` and `rl_env` since 2026-12-16. No script runs this student on
  the arm yet; the one that will has to go through either, or ask it itself.
- **Where the close misses:** the teacher itself aims at 4.0 and 4.1 mm at spots 4 and 6, in a band that ends at 5, and the
  student adds its own scatter (0.6-0.7 mm). Subtracting 0.25 mm from every recorded close puts every spot at 90.8% or better
  with and without the looks; 0.5 mm drops spots 9 and 13 under 90% with them. An estimate, three seeds pooled and fitted
  on them: it needs the shift made and seeds it hasn't seen.

**The close 0.25 mm lower, on new seeds (2026-12-16)**, `sessions/20261216_120624_simrl_lower025` (`model_by0.012.pt`:
`model_avg.pt` of `_round1b` through `widen --shift-at 18 --by 0.012`). The student follows only about 0.4 of a shift of
its height input, since it goes by the picture too: 0.005 (0.25 mm asked) lowered the close 0.09-0.12 mm on seed 1001, 0.012
lowered it 0.24-0.26. Scored on seeds 4004, 6006 and 7007, which nothing was chosen or fitted on, beside itself
unshifted and the teacher (1,792 episodes each):

| | clean, plain / looks | evaluations passed | height marks missed (spot x evaluation) | lowest spot in the band, seeds pooled, plain / looks |
|---|---|---|---|---|
| unshifted | 96.5 / 96.1% | 0 of 6 | 11 of 84 | 86.5 / 84.0% (spot 6) |
| 0.25 mm lower | 96.1 / 95.8% | 2 of 6 | 2 of 84 | 91.8 / 91.6% (spots 4, 6) |
| teacher | 98.8% | 0 of 3 | 3 of 42 | 85.5% (spot 13) |

- **The height is fixed as far as these seeds can tell;** the two misses left are 89.6 and 88.8% against 90.
- **The sim gate as written (every seed passes) is still missed:** once on shoving (spot 11, 12.1%, mark 10), twice on
  trailing the teacher's clean rate by just over 10 points at a spot (11 and 2), and those two on height. A spot has 128
  episodes an evaluation, so one near a mark crosses it by chance; the teacher fails all three seeds at spot 13. With the three
  seeds pooled the lowered student meets every mark, plain and with the looks (lowest clean 89.3%, most shoves 8.1%, at most 6.8
  points behind the teacher). Pooling wasn't the rule set beforehand; the owner
  counted it as the sim pass on 2026-12-16, having seen these results.
- Real pictures (0.91 / 0.91 / 0.71 of the drawn move) and steering (7.8 / 9.9 / 9.2; the descent on flat grey) are as before.

Open loop on recorded pictures only, from before the remount; nothing has run on the arm.

### The drawn tiles were out of place (2026-12-15)

The real tiles' tops sat about 5 px (of 128 x 96) below the drawn ones in daylight. Neither the scan map nor the
camera's fit was the cause: the side-by-side laid the tiles wrong (`20261215_141013_simrl_tile_offset`).

- **The map gives where a tile's top is; `mdp.place_tiles` takes where the tile stands.** The table leans about 8 degrees
  in the base frame, so every drawn top was 3.9 mm too far out. `layouts.laid_for_tops` converts. Drawn with the fit's
  camera and lens and no random draws (`real_render --masks --nominal`), the tops were 14-21 px (of 640) above where the fit
  projects them, and are 4-6 px above it now; the camera itself sits where the fit says to 0.03 mm.
- **The drawn gripper and camera were also rolled 2.8 degrees** (the asset's turn, `ASSET_ROLL_DEG`), which the twin
  takes out (`scene.for_own_jaws`) and the side-by-side didn't. It does now.
- **What's left:** a median 2-3 px in daylight and under 1 px in the evening (its tops are cut by shadows). Scored on
  held-out attempts, no one shift of the map and no one turn of the camera improves it, so it isn't one error to fix.
- **It wasn't why the student moves short.** Redrawn with both put right, the gap is 16-21 mm a step (15-20 before),
  against 3-5 between training's looks and 3-5 for a 5 mm tile shift.
- **Not changed: training.** Its tiles are placed at random and its teacher knows where they are, so the first doesn't
  matter there. Nor does the roll, in the sim: training's gripper is 2.8 degrees off what the arm's has at the same
  reading, so the student and the teacher were scored again with it taken out of the true joint and the start, the
  readings as they were (`20261215_154831_simrl_roll`, `eval_roll.py`; seeds 1001/2002/3003, 5376 episodes each way).
  Student clean 97.8% with it out against 97.9% as trained, closes in the band 98.2% against 97.9%; teacher 98.4%
  against 98.7%, and 98.4% against 97.2%. With it out every run passes every mark. As trained, spot 13 misses the band
  (86-89% against 90%) in one student run and two teacher runs: it is at the edge of that mark, as seed 2002 showed before.

## The demo pace (built 2026-12-22, trained 2026-12-23 to 12-25)

Why: the first arm run of the student (`sessions/20261222_164202_student`, S7) swung erratically and the owner stopped it;
fresh clips of the current teacher and student (`sessions/20261222_230000_simrl_clips_current`) show both grasping cleanly,
then lifting by folding the tile back over the LeKiwi and swinging forward again. Against the owner's 70 fwd-mount demos
(`Yewy/mahjong_facedown_fwd`, the reference in `sim_twin/assets/demo_ref.json`), measured one way by `demo_ref.py`:

| | close at | pan / roll to the close | largest pan step | reversals /10 steps | speed deg/step | lift (1.5 s) |
|---|---|---|---|---|---|---|
| fwd demos, p50 (54 closing training episodes; motion to the lift window's end) | 8.2 s | 2.6° / 4.1° | 0.25° | 0 | 0.8 | up 9 mm, 3 mm out |
| the student on the arm (S7) | shut at step 2 | 5.0° / 2.8° | 4.5° | 16.2 | 7.8 | (no lift) |
| the twin's teacher / student before it (`sessions/20261223_090000_simrl_demo_smoke`) | 0.6 s | 3.3° / 4.3°, 3.2° / 4.0° | 4.5° | 5.7 / 6.7 | 12.2 / 12.1 | ~100 mm up, 11 / 7 mm in |

The twin's policies step up to 4.5° a joint and the reward barely charges for motion; the S7 analysis
(`sessions/20261222_200000_simrl_swing_causes`) found real servos acting 1-2 steps late at rates unlike `servo.json`, frames
smeared 5-9 px once the arm moved fast (training blurred under a pixel), and ruled out stale, repeated or torn frames and the
pan servo's speed. `SIMTWIN_PACE=demo` (`sim_twin/spec.py`; unset, the twin is as every earlier policy trained) changes, together:

- the step (`kin.STEP_DEMO`): 0.5° a step for lift, elbow and wrist flex (1.5 until 2026-12-24, when a teacher trained with the
  `pace` penalty still moved 2.7° a step in all), 0.3° for pan and roll (0.5 until 2026-12-23). **Pan and roll stay in the
  action**: the demos correct a perturbed hover with them (owner: needed when the hover is off the tile), but slowly and
  without turning back;
- the hover turned by up to ±4° of pan and ±6° of roll (`hover_pan_deg`, `hover_roll_deg`), for it to correct: in training,
  and in the evaluation too, so its clean rate is over crooked hovers;
- the servos act on the command 1-2 steps late, at rates drawn per joint between `servo.json`'s and the arm run's
  (`mdp.DEMO_SERVO_RATE`): the owner chose drawing over that range to an arm step-response run (2026-12-22);
- the hover opening: the fwd demos' 27.2, not v13's 20.6 (owner); the export carries it to `run_student.py`;
- the camera (`camera.wrist_rgb.camera_blur`): the picture smeared by its move between frames times a shutter share drawn
  per episode (0.3-1, at most 15 px), and softened within 10 cm of the mat;
- rewards (`env_cfg.RewardsCfg`): turning pan or roll back (`turn_reversal`), turning them after the close
  (`turn_after_close`), the tip moving toward or away from the base in the lift past 7 mm (`lift_drift`; inward only
  until 2026-12-23, when the teacher swung 91 mm out instead), rising past 75 mm (`lift_overshoot`), the arm commanded
  past 1° a step in all (`pace`), and pan and roll's action
  changes (`turn_rate`).

The fwd demos' held-out episodes (each spot's third attempt, `data/eval_split.json`) are never trained on or used as the
reference (v18 and v19 were built from all 70 before the split merged: `offline_eval` leaves these 14 out for them). The plan's gates before the arm: the twin's motion inside the demos' p10-p90 (`demo_ref.py compare` on
`evaluate.py --log-joints`), clean at least 90% on three seeds with the delay and blur on, then the student on the held-out
fwd frames (`real_frames.py`), then watched attempts. Co-training (the student distilled in the sim plus a copying loss on
the real fwd demo frames) is the next step, after the teacher moves at the demos' pace: before, the two would disagree.

### Trained (2026-12-25)

Folder: `sessions/20261225_000117_simrl_demo_student`. The teacher: nominal, 50 iterations at the 0.5° step, 1500 of the
random stage (`20261224_075256_simrl_random`), then its height input shifted 1 mm lower (2 and 3 mm lower brought back
presses: 10-13 and 27-31 of 896, against 2-4). The student: 1000 plain iterations, 500 + 500 under the random looks, the
last five averaged, then its height input shifted by 0.03 (`student_up0.03.pt`): unshifted it pressed the mat on 4-10% of
attempts. The shift was chosen on seed 4004; the rows below are seeds 1001/2002/3003, which chose nothing.

| | clean | true close height 0-5 mm | the arm's reading 0-5 mm | true height over 8 mm |
|---|---|---|---|---|
| teacher (`teacher_lower1mm.pt`) | 98.6 / 99.1 / 98.7% | 91% | 94% | 0.1% |
| student, training's looks | 97.0 / 97.3 / 97.0% | 72% | 90% (both looks) | 1.9% (both looks) |
| student, plain picture | 95.4 / 96.8 / 96.0% | 77% | | |

- Clean gate (90% on three seeds): passed. `evaluate.py`'s spot marks: failed, mostly the height band (9-11 spots a run;
  spot 14 is worst, 17-32% in band), and spot 6 on the plain picture (82.8% clean on one seed, mark 85%).
- Motion against the demos: no reversals, pan and roll inside their p10-p90; speed 1.12° a step (0.62-0.97), lift 44 mm
  (up to 40) and the close at 1.1 s (6-10 s) outside it. So the motion gate isn't fully met.
- **Roll is barely corrected.** Pan undoes all of a crooked start; roll undoes 24-29% of it, in the teacher and the student,
  plus 3-4° one way whatever the tile. The sim's grasp holds as well 6° crooked (98.5-100% clean), so no reward asks for it.
- On the 14 held-out fwd demos' frames (`real_frames.py`, offline): pan starts the demo's way on 5 of 6, roll on 2 of 7. It goes
  down on 9 of 14 at the hover, 11 of 14 in the descent. No swinging: 0 reversals (worst 0.05 per 10 steps).
- **On `even-hand14-fwd` as the arm finds it.** The evaluation lays `even-hand14`'s spots. 30 real closes on the forward layout
  (the held-out demos, `20261224_234908_bench`, `20261225_000612_bench`), put in the twin's frame, sit up to about 50 mm from
  those and turned 7.5° (residual 3.4 mm median, 10.7 at most): S1, S2, S11 and S13 have no training target within 10 mm.
  Evaluated there (`fwd/` in the session, seeds 1001/2002, 64 a spot): student 94.9 / 93.8% clean, teacher 97.2%; S11 is
  weakest (80 / 78%), mostly knocking a neighbour. With the hover turned as `--turn-hover` does: 94.5 / 92.9%, no better.
  The mat past the touched region is the plane carried on, so heights at the edge spots are the least certain.
- Fixed on the way: the camera blur ignored the camera's own travel (the same descent smears 1.6 times as much now), and
  low starts were turned with the jaws round the tile. The teacher trained before the second fix.
- Next teacher: training targets over the forward layout as the arm finds it, evaluated there; a reward for squaring the roll to the tile, and `lift`'s top lowered to 70 mm (it still pays past
  `lift_overshoot`'s 75).

### On the arm, and Gate 0 of the next round (2026-12-26)

The 12-25 student went 0 of 2 on the arm (`sessions/20261226_135949_student`, S6 and S7): the gripper's command turned back about 26 times a
second, and against v18/v19's picks at the same spots the jaws closed 10-25 mm farther out and 7-10 mm higher. Its "no reversals" above
is the arm joints' only. Then, with no training and no arm (`sessions/20261226_170654_simrl_gate0`, `README.md` there):

- **The touched mat is about 5 mm too high for the twin's jaws.** `twin_model_plane` runs through the pincer tip at the touches, and the
  twin's jaws reach lower: posed at the 26 touches they sit 2.1-8.0 mm inside the mat (`check.py --touches SESSION`). The real demos close with
  the tip within about 3 mm of the mat; the 0-5 mm band asks for 5-10 mm over it. `SIMTWIN_MAT=contact` puts the mat at the jaws' lowest point. No
  policy is trained over it, and its starts are the real hovers (Gate 1, below).
- **The early knocks are the start's.** At the forward positions, only narrowing the jaws from the hover (`check.py --control narrow`) knocks
  a neighbour in 60 of 896 copies on the touched mat and 5 on the contact one; holding still, 4 and 0. The pool puts the *true* tip 40 mm up where the bench
  settles the *readings* there, so the starts read 16-29 mm at a spot's median where real ones read 26-40.
- **The real hover isn't centred on the tile:** its tool point is about 12 mm from where the jaws close, by place, with about 7 mm of scatter
  left; the pool draws ±6 mm around the tile.
- **`demo_ref.py screen` judges a whole attempt, gripper included:** it flags all 5 student attempts on the arm, and none of v18/v19's 20 or the
  56 demos.
- The arm runner and the twin turn the same action into the same command (12,937 steps, no difference).

### Gate 1, before the arm (2026-12-26, `sessions/20261226_191947_simrl_gate1_hovers`)

- **The first forward test had the tiles in the wrong places.** Its fit could stretch the hand: 55 mm along the rows for the real 51, and up to about
  22 mm from the real closes. So its 94.0% isn't the score at the real positions. `real_hovers.py` moves the layout as one piece:
  held-out demos then close 4.0 mm (median) from the tile's centre and 0.2 mm from the grasp height, v18/v19's bench picks 5.6 and -0.2.
- **`SIMTWIN_MAT=contact` now starts from real hovers** at the forward hand. They sit 1-24 mm off the tile and 34-51 mm up (true tip over the
  grasp point), the jaws 6-7° off its lay. Training, and the evaluation with `SIMTWIN_HOVERS=wide`, draw anywhere to 28 mm
  off and 26-58 mm up (the owner, 2026-12-26: the hover won't be perfect, the policy has to take a tile off-centre and at any height);
  plain evaluation draws the demos' own. The bench's hovers follow the demos' pattern only to 12 mm, so `evaluate.py --mat contact --hovers measured|wide` also gives clean picks by how far off and how high the start was.
- No start knocks a neighbour now, still or narrowing, measured or wide (0 of 896 each; 60 before).
- **Off-centre is a seeing problem.** From the wide starts the 12-25 teacher, told the tile's place, picks 94% clean from 21-28 mm off; its student,
  from the camera, 59% (98-99% within 14 mm, 88% at 14-21; 896 each, one seed). Both still close 5-11 mm high where real picks close at 0. The
  gripper isn't fitted yet, so these aren't predictions for the arm.
- **Every forward spot was touched on 12-21.** "Five spots outside the measured mat" compared tile centres with jaw-tip readings, about 25 mm apart.
### Gate 1, the arm's motors and its real picks (2026-12-26, `sessions/20261226_202022_simrl_gate1_replay`): not passed

- **The motors match.** `servo_response.py` fits dead time (56-70 ms), deadband, lean and speed to `20261226_195909_response`, for the gripper too, each
  move's first go fitted and its second the check. `SIMTWIN_SERVO=measured` steps it with the physics. In Isaac (`replay_real.py response`) the
  second goes are off by a median of 0.09-0.44° a joint and 0.14 points at the gripper (limits 1° and 2). Unset, nothing changed.
- **The jaws opened too wide.** The twin adds 5 points to every gripper reading; on a tile it then reads 7.0 where the arm read 9.8 (12-24/25) and 8.0-9.0
  (12-26). `replay_real.py` takes the shift from each session's own good picks (2.2-3.8). Training still draws 4-6: **not changed yet**.
- **Good picks replay, misses don't.** 32 copies an attempt, tiles from the scan and up to 3 mm and 3° off; picked when most copies hold it at the end:

  | | good picks | misses |
  |---|---|---|
  | v18/v19's 20 (the gate: 14 of 16, 3 of 4), logged commands | 16 of 16 | **2 of 4** |
  | the same, arm led through its readings | 16 of 16 | 3 of 4 |
  | 25 of 12-26's, run once after everything was set, commands | 20 of 21 | **1 of 4** |
  | the same, by readings | 21 of 21 | 1 of 4 |

- **The twin holds what the arm drops.** In the wrist videos three misses had turned the tile before the close, and two (`20261226_191317_bench` 002, 003)
  gripped it well and lost it during the lift. Squeezing as softly as the motor's load says didn't help and made the empty jaws lag (taken out again). Tile on jaw at the
  mat's 0.39 was never measured: 0.12-0.30 changes nothing, 0.05 gives 32 of 37 and 7 of 8, **0.02 gives 35 of 37 and 7 of 8** (by readings, 24 copies). That was found on
  these same attempts, and no plastic is that slippery, so it stands in for something else (rounded edges, jaws that give or crack): a lead to test on new grips, not a pass.
- **Height is what loses a tile on the arm, not slipperiness** (six grips at S7, `20261226_213135` to `214032_response`; `replay_real.py grips`). Held: centred, 12 mm
  toward the far end, 11 toward the near one, and 8.7 mm high; dropped on the way up: 9.7 mm high, though the closed jaws read 7.5 on it (7.5-7.7 for the high
  grip that held, 7.9 for the low ones). The twin at 0.39 holds that one and loses it only from about 15 mm; at 0.02-0.05 it has the limit about right but drops the far-end
  grip the arm held. Neither friction is the arm's, so it stays at the mat's. Not explained: jaws that give at the tips would do it.
- **So a close over 5 mm counts as a likely loss, whatever the twin says.** Over v18/v19's real attempts, jaws on the tile: 0 of 35 closes at or under 5 mm lost it, 3 of 6
  over 5 (jaws over the grasp point on the contact mat, `heights.py` in the session). The 5 was read off these attempts. The other five misses closed on nothing, the
  tile turned or pushed first, at 0.5-7 mm: height alone doesn't catch those.
- Next: no more tuning of the twin's grip. Gate 2's scripted pick, closing low, first here and then on the arm.

### Gate 2, the scripted pick (2026-12-26, `sessions/20261226_215248_simrl_gate2_scripted`): works in the simulator, and 8 of 8 on the arm

No learning: `mahjong/scripted_pick.py` lines up over the tile the scan saw, narrows the jaws to 18.5, goes straight down, feels for the mat, closes once
and lifts. `sim_twin/rl/scripted.py` runs it here, `scripts/run_scripted.py` on the arm; both step the same `Picker`. The measured mat and motors, scans
up to 3 mm off, seeds 3 and 4 (tuned on 0, checked on 1 and 2), 336 picks each:

| Hovers | Held | Clean | Close, 5-50-95% | Hover to lifted and held 1.5 s |
|---|---|---|---|---|
| as the arm's (`measured`) | 99.4%, 98.5% | 91.4%, 90.8% | 1.1, 2.4, 4.8 mm | 7.5 s |
| up to 28 mm off, 26-58 up (`wide`) | 98.2%, 98.8% | 88.1%, 89.3% | 1.1, 2.4, 4.9 mm | 7.7 s |

- **Where it starts hardly matters**: 21-28 mm off, 90-91% clean (the student 59%). Scans 6 mm off: 91% clean; 10 mm off: 75%.
- **Clean** = held, and closed at or under 5 mm, the tile not moved over 5 mm or turned over 10 degrees first, no neighbour moved over 5 mm, no push on the
  mat over 66 N, no erratic gripper. What's left is mostly closes at 5-6 mm and hard pushes: the hidden joint and mat errors (0.3 degrees, 1 mm) are about as
  wide as the room between touching the mat and 5 mm, so a fixed height got 63%, and feeling for the mat got the rest.
- **The training's press rule (12 N) isn't one the arm obeys**: its own 37 good v18/v19 picks, replayed, break it in 80% of copies (46 N median, 66 N
  90th percentile). It isn't used here; a policy trained under it learns to stay off the mat more than the arm needs.
- **Off the mat**: stopped on a tile's top it eases off and goes back up with the jaws open, and it doesn't go down if it couldn't line up within 5 mm.
- **Faults**: closing early, shut from the start and flapping came out 0% clean, closing at 9 mm 2% (one landed under 5). Aimed 16 mm off: 11%, all of
  them low closes near the tile's end, which the arm also holds (Gate 1, 12 mm).
- **The tiles here are probably about 4 mm off across, and this isn't settled.** They're placed where the demos' jaws closed (`real_hovers.json`), but a close
  drags the tile to the fixed jaw. Here the best line down is 4 mm toward the fixed jaw; the arm's good picks go down 2 mm toward the moving jaw of the
  scanned tile (p10-90: 4 to -1), its misses 4 mm. So the arm's script goes down at 0 (`ARM_ASIDE_M`). If the tiles here are right after all, 0 holds 86% and is
  66% clean, with the tile nudged first: a tile that twists or slides before the close on the arm says so.
  **It shows on turned tiles** (2026-12-29, the 64 saved face-down picks of 12-27): the slide is in `scan_map` as the demos' tiles lay, fixed to the mat, so on a turned tile it points the wrong way. In the wrist
  picture at 28 mm up, tiles turned anticlockwise lay 0.3 mm along from the jaws, straight ones 2.1, clockwise ones 5.3, and the owner marked 6 of 9, 1 of 7 and 0 of 5 of them gripped high. A slide of 4.3 mm fits. The arm's
  script now turns 3 mm of it with the jaws (`TURNED_ASIDE_M`), unturned tiles unchanged; **not run on the arm yet**. The scan's place for a turned tile may be off by 1-2 mm too (against `lay.py`'s outline): not corrected.
- **On the arm, 2026-12-27** (`sessions/20261227_003026_scripted`): 8 of 8 at S6, S7, S8, S10, nothing knocked, closes 1.8-3.7 mm up, lifted at 5.7-6.8 s, and
  no tile twisted before the close (the wrist pictures show the wide gap on the fixed jaw's side, so 0 looks right).

**Joints that stick (2026-12-27, `sessions/20261227_005657_simrl_scripted_fixes`).** In 5 of those 8 it stopped for nothing 5-14 mm up, and one S7 pick closed 7 mm
short. The recordings give one cause: the servos catch, then take up to 1.5 degrees more to start again. The elbow never came back down with the path, which swung
the jaws toward the robot, and a caught joint read as the mat. Now a joint that lags is pushed harder while the jaws go down, and "on something" means the command
went on 3 mm lower (6 mm high up, that push included) with no fall in the readings. `SIMTWIN_STICK=1` gives the twin's joints that sticking (read off the 8 picks by eye, not fitted).
224 picks each, before and after the change:

| Sticking | Held | Clean | Gave up | Off the line at the close, median and 95% |
|---|---|---|---|---|
| none | 97.3% → 100% | 91.1% → 92.4% | 3 → 0 | 3.6, 8.6 → 0.9, 2.5 mm |
| 1 | 87.9% → 97.3% | 83.9% → 91.1% | 20 → 3 | 4.6, 11.1 → 1.5, 6.0 mm |
| 1, `wide` hovers | 87.5% → 96.9% | 80.8% → 92.9% | 22 → 4 | 4.3, 10.8 → 1.2, 6.2 mm |
| 2 | 50.9% → 83.5% | 42.0% → 71.4% | 102 → 33 | 6.7, 15.9 → 2.3, 8.7 mm |
| 3 | 30.4% → 65.6% | 21.9% → 50.9% | 147 → 63 | 8.8, 18.7 → 3.9, 10.6 mm |

A seed run only on the final code (7, sticking 1): 95.5% held, 88.4% clean, S13 lowest at 10 of 16. A first draft held 1-10 points more with sticking, but on a
tile's top it pushed 12 mm under the contact; the push on lagging joints now counts toward that depth, and it is 8 mm, as before the change.
How much the arm sticks isn't settled: it stopped high more often (5 of 8) than the old code does here at 1 (13%), yet picked 8 of 8, which at 2 or 3 it hardly
could.

**All 14 spots on the arm, 2026-12-27** (`sessions/20261227_092329_scripted`): 24 of 28 (v20 28 of 28 the night before). All 24 closes held, 1.4-3.6 mm up, no
stop in mid-air among them, lifted at 4.9-5.9 s. The 4 misses never closed: S3 and S14 once and S13's second took the lift's dead travel for contact 33-48 mm up;
S13's first ran out of depth 6.4 mm up, the push on lagging joints counted as depth; S13's second then waited out the 16 s cap, the tile twisted.

A moving joint's command runs a fixed amount off its reading, different each way (36 picks, medians, `scripted_pick.RUN_UP`, `RUN_DOWN`): the lift -0.35 degrees going
up its range and -4.05 coming back, so 3.7 to cross before the jaws start down. Now the script leads each joint across that first, judges contact from where the command
would put a free arm, asks for 18 mm of it over 25 mm up (nothing flat is there), and always ends: it closes or gives up, and the attempt stops there.
From the arm's 28 recorded starts, on a model of joints that stick as measured (`slip2.py` in the session below), 112 of 112 close (before: 103), the four misses' among them.
In Isaac (`sessions/20261227_095052_simrl_scripted_contact`, 224 picks each, starting offsets as the arm's), before and after:

| Sticking | Held | Clean | Gave up |
|---|---|---|---|
| none | 98.7% → 99.6% | 90.2% → 92.4% | 0 → 0 |
| 1 | 98.2% → 98.2% | 92.4% → 93.3% | 2 → 0 |
| 1, `wide` hovers | 95.1% → 97.8% | 89.7% → 92.4% | 8 → 2 |
| 2 | 83.5% → 94.2% | 69.2% → 83.0% | 27 → 10 |

Isaac held 98% with the code the arm got 24 of 28 with, so it doesn't show how often these misses happen; the recorded starts are the better test. Not run on the arm.

### Two-high wall stacks, turned and off-centre tiles (2026-12-27, `sessions/20261227_135118_simrl_scripted_wall`): in the simulator only

The fixed script picked 40 of 40 face down and 14 of 14 face up on the arm (ROADMAP.md). For a wall it's told how high the tile lies (`level_m`) and what stands beside it (`beside_m`).

**What the arm's own draws at L2 say** (22, v13-v20, 2026-12-25/26; the jaws' height over the target's grasp point, by the readings): v20's clean top tiles closed at 0.2-5.1 mm, v18's
closes that lifted two tiles 7-10 mm under. In the simulator the tile underneath moves when the jaws close truly under about 1.5 mm (56 of 63) and seldom over it
(6 of 48). So a top tile is closed on at 4.5 mm, not 3. The jaws don't slow down for it: there's no mat to feel for, and a joint that slows down catches, then drops them up to 4 mm more. Coming back up is coarse
(about 5 mm at a time), so that's only under 1.5 mm, and still under it, it doesn't close.

| Draw, sticking joints | Held | Clean | n |
|---|---|---|---|
| Top, jaws 1 mm higher than the script thinks | 96.4% | 66.1% (67 closed over 5 mm) | 224 |
| Top, height as it thinks | 97.8% | 93.8% | 224 |
| Top, jaws 2 mm lower than it thinks | 52.7% | 52.7% (52 took or moved the tile underneath) | 112 |
| Top, the mat drawn for every pick (jaws up to 4 mm either way) | 88.8% | 69.2% | 224 |
| Top, jaws 2 mm higher | 95.5% | 30.4% (72 closed over 5 mm) | 112 |
| Bottom, the next stack touching, the mat drawn as in every evaluation | 98.2% | 91.1% | 224 |

The height is what a top tile depends on. v20's clean closes at 0.2 mm say the arm's jaws are about 1 mm or more higher than the script reads there, the safe side; five draws, so watch the first ones.
Faults (closing early, high, low): none of 168 clean. Aimed 5 mm to the side, 18 of 112 top draws were out of reach: L2 is near the arm's limit.

**A tile not where or how the script was told** (flat, 14 spots, 112 picks each, on top of a scan up to 3 mm off):

| | Held |
|---|---|
| As told | 99% |
| Turned 10, 15, 20, 30 degrees | 90, 95, 92, 89% |
| Off along its length 5, 10, 15 mm | 96, 97, 69% |
| Off across its width 3, 6, 9 mm | 99, 85, 55% |
| The hover up to 28 mm off, the scan right (224) | 99.6% |

A turned tile is squared up by the jaws as they go down and close, so it moves before the close (none is clean from 15 degrees). A tile leaning on something isn't modelled or tested.

**On the arm at L2, 2026-12-27:** 5 of 5 top, 5 of 5 bottom, then a cycle of 12 draws with 5 pushes, all clean. Closes 3.8-4.1 mm over a top tile's grasp point, 1.8-5.1 mm over a bottom one's.

**More places to draw from (2026-12-29, `sessions/20261229_105315_simrl_wall_spots`): in the simulator only.** One stack standing alone (`--station F3 --stacks 1`), 112 picks each, the settings of the table above (top: height as it thinks):

| Station | Top held / clean | Bottom held / clean | Refused as out of reach, top / bottom |
|---|---|---|---|
| L2, today's, the wall behind it | 92.9 / 88.4% | 97.3 / 91.1% | 0 / 0 |
| L2, a stack alone | 94.6 / 92.0% | - | 0 |
| Beyond the hand's middle (S7; not in the layout) | 96.4 / 90.2% | 100 / 94.6% | 0 / 0 |
| F4, beyond S1 | 88.4 / 78.6% | 98.2 / 89.3% | 0 / 0 |
| F3, beyond S13 | 82.1 / 72.3% | 96.4 / 87.5% | 7 / 3 |
| L3, the next stack out from L2 | 79.5 / 70.5% | 73.2 / 62.5% | 15 / 30 |

A stack alone is no harder; the ends of the reach are. A refused pick never goes down. L3's are the simulator's: it aims 4 mm further out than the arm does (`ASIDE_M` against `ARM_ASIDE_M`), and without that none of 112 was refused.
L2's top was 97.8% held of 224 on 2026-12-27 with another seed, so differences of a few points here mean nothing. The hovers are L2's spread, not measured at the new stations.

**The whole row, and R2 (2026-12-29, `sessions/20261229_201340_simrl_wall_around`): in the simulator only.** As above, 112 picks each, held / clean. Beside it: a stack two high at each station next to it (`--beside F5 F7`):

| Station | Top, alone | Bottom, alone | Top, stacks beside it | Bottom, stacks beside it | Of those, a neighbour knocked |
|---|---|---|---|---|---|
| F4 (S1) | 88.4 / 78.6% | 98.2 / 89.3% | 88.4 / 78.6% | 95.5 / 88.4% | 2 |
| F5 (S3) | 91.1 / 83.9% | 100 / 92.0% | 91.1 / 83.9% | 99.1 / 90.2% | 1 |
| F6 (S5) | 97.3 / 88.4% | 100 / 95.5% | 97.3 / 88.4% | 99.1 / 93.8% | 1 |
| F7 (S7) | 96.4 / 90.2% | 100 / 94.6% | 96.4 / 90.2% | 100 / 95.5% | 0 |
| F8 (S9) | 96.4 / 88.4% | 100 / 93.8% | 96.4 / 88.4% | 100 / 95.5% | 0 |
| F9 (S11) | 90.2 / 80.4% | 99.1 / 94.6% | 90.2 / 80.4% | 96.4 / 92.0% | 2 |
| F3 (S13) | 82.1 / 72.3% | 96.4 / 87.5% | 82.1 / 72.3% | 96.4 / 88.4% | 0 |
| R2 | 92.9 / 79.5% | 99.1 / 92.0% | - | - | - |

A full row costs next to nothing: a neighbour knocked in 6 of 784 bottom draws. That rests on the picker lining up 20 mm higher for a bottom tile (`beside_m`), as `wall_test.py` and `play_face_down.py` do for every one. Without it (`too_low/`) F4-F6 knocked the stack on their right in 13-15% of picks. The F4 and F3 rows'
"alone" are the table's above, F7's its "hand's middle". Not run on the arm.

### Reading how a tile lies from overhead (2026-12-27, `mahjong/lay.py`, `sessions/20261227_152023_simrl_scan_lay`): not run on the arm

A tile is about 20 x 27 px, so its known outline is fitted to the picture's edges, with the back's green (or the face's white) wanted just inside. The arm's teal is the mat's blue stripe's, so the
arm is told by its thickness. On saved scans, five pictures averaged:

| | |
|---|---|
| Face-down tiles read (benches and scripted runs, 12-24 to 12-27; the same scans it was tuned on) | 1,184 of 1,187; 1,110 with enough showing (70% of the outline) to trust the turn, the rest go by the layout |
| Just-emptied spots read as a tile | 0 of 56 |
| A real tile pasted back at a known place and turn (391 read of 392) | out by a median 0.2-0.4 mm along, 0.3-0.9 across and 1-2 degrees; 9 in 10 within 4 degrees |
| Face up, the same (98) | 0.4 mm and 1.5 degrees; 9 in 10 within 4.7. It needs the detector's box: white stripes look like a tile |
| Wall draws at L2 read (12-25 to 12-27) | 46 of 47 |

On the wall only the stray sideways was used until 2026-12-29: the parked arm hides the near end and the next stack the far one (since then the arm swings aside and the near end gives the place along it: `docs/invariant_notes.md`, "The wall read forward and back"). It can't tell a top tile from the one under it (both heights fit as well).
In the cycle it has the stack 1-2 mm to the right for 8 draws, then 3 mm to the left for the last 4: about 5 mm sideways over the fourth push.
**The placement guide draws L2's outline at the mat's height**, so a two-high stack lined up with it by its top stands 4.6 mm to the right (by the camera's geometry; hand-laid stacks read 2-6 mm right). Left as it is: v20's wall draws were laid by it.

Told the turn, 2.5 degrees out (one standard deviation), 224 picks each, joints that stick:

| Turned | Held, going by the layout | Held, told | Clean, told |
|---|---|---|---|
| 0 | 100% | 99.1% | 89.7% (92.4% by the layout) |
| 15 | 93.3% | 98.7% | 90.6% |
| 30 | 84.8% | 96.9% | 87.5% |
| 35 | - | 98.2% | 86.2% |
| 40 | - | 98.7% | 88.8% |
| 45 | - | 96.4% | 87.1% |

(By the layout none is clean from 15: the jaws square the tile up before they close.) So a reading under 7 degrees (8 face up) is left alone. Turned clockwise, the wrist's roll runs out first at S2 (from about 30), S4 and S1 (from about 40): the pick isn't started. A tile turned past about 45 degrees, crosswise too, is left alone (31 until 2026-12-27; on the arm it had held 6 of 6 turned 25-31 degrees, `20261227_202700_scripted` and the three after). Real tiles pasted back at every 10 degrees (`20261227_205914_simrl_lay_fixes`): up to 40, 1 of 378 (face up, 10 degrees) was read wrong; of those at 40, 75 of 84 were turned for and 9 left alone; at 50 and over, 375 of 378 were left alone, 2 at 50 turned for rightly, and one, face up, went by the layout. None of the 1,511 tiles in the saved scans, all lying about as laid, is left alone. White tiles on white stripes can fit crosswise as well or better (by up to 0.11 at a straight S7, `20261227_005524_bench`), so crosswise has to win by 0.12; closer than that, a tile that reads as laid goes by the layout (20 of 324 face up). From the arm's real starts every aim up to 8 mm either side of L2
is in reach and 10 mm to the left isn't, so over 8 mm a person straightens the wall. It's looked for up to about 45 mm to each side, to say how far to move it; an unread one is for a person too.

The arm's teal is the blue stripe's too, so its mask reached up the stripe and called fully visible backs beside the arm mostly hidden (S6, `20261227_213628_scripted`). A side with the back's own green just inside it now counts as showing. In the saved scans (`20261227_215104_lay_hidden_landing`): 1 of 1,229 backs
unread (77 before), none found at 167 just-emptied spots, and with arm-coloured patches pasted over 30% or more of a back, 0 of 333 read. After a return, the check finds the back in all 24 of the 157 returns where the scan shows none near its home (median 1.9 mm from the scan where both see it).

## The student's camera

The jaws fit's camera (`assets/wrist_camera.json`, `jaws_2026_12_10`) on the gripper link: placed against
`kinematics`' tool at the sim's roll plus the asset's 2.8° turn (`scene.py`'s `ASSET_ROLL_DEG`). The real hover jaws'
outlines (`assets/jaw_layer_hover.png`) fall on the sim's jaws within a few pixels. The asset's own camera model is
removed. The policy sees 128 × 96 through the real lens's focal lengths, principal point and k1, with per-episode
variation of the lens, the mount (±3 mm, ±3°), exposure, contrast, white balance, gamma and blur. Each jaw's colour is
varied on its own, as are the tiles' backs and bodies and the mat's colour. Newton's renderer draws flat colours, so the
mat has no print.
