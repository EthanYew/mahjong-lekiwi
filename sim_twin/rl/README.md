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
# train (each run makes sessions/<time>_simrl_<stage>/ in the main checkout)
$PY -m sim_twin.rl.train nominal --num_envs 4096 --max_iterations 1500
$PY -m sim_twin.rl.train random  --num_envs 4096 --checkpoint <nominal run>/model_N.pt
$PY -m sim_twin.rl.train student --num_envs 512  --enable_cameras --checkpoint <random run>/model_N.pt
# evaluate (writes sessions/<time>_simrl_eval_<stage>/evaluation.json)
$PY -m sim_twin.rl.evaluate --checkpoint <random run>/model_N.pt --stage random
$PY -m sim_twin.rl.evaluate --checkpoint <student run>/model_N.pt --stage student --enable_cameras \
    --teacher-result <teacher's evaluation.json>
# clips: one episode at each spot, the wrist view beside the arm (sessions/<time>_simrl_clips_<policy>/)
$PY -m sim_twin.rl.clips --checkpoint MODEL.pt --policy teacher|student
# the starts (the repo's env): rebuilds assets/hover_pool.npz
~/miniforge3/envs/lerobot/bin/python -m sim_twin.rl.hover_pool
```

Everything after the stage in `train` goes to Isaac Lab's RSL-RL trainer (`--seed`, `--max_iterations`, `--video` ...).
`run.json` in the session has the command and the git commit; the trainer's checkpoints, configs and tensorboard are
under `logs/rsl_rl/<teacher|student>/<run>/`.

## Files

| File | Runs in | What |
|---|---|---|
| `tasks.py` | Isaac | The three tasks, registered with gymnasium: `-Nominal`, the randomised teacher's, `-Camera` (the student's) |
| `env_cfg.py` | Isaac | The scene (the arm with its jaw colliders only, a kinematic table and LeKiwi, 14 tiles), observations, events, rewards, terminations, physics |
| `camera_env_cfg.py` | Isaac | The student's task: the jaws fit's wrist camera on the gripper, the appearance randomised |
| `mdp.py` | Isaac | The task's terms: the episode's draws, the servo model as the action, the tracker that decides how an episode ends, the rewards |
| `camera.py` | Isaac | The wrist camera's mount and image for the student |
| `agents.py` | Isaac | PPO (teacher) and distillation (student) settings, the tutorial's |
| `kin.py` | either | `mahjong.kinematics` batched in torch |
| `layouts.py` | either | The training hands and even-hand14, batched |
| `hover_pool.py` | the repo's env | The starts: the bench's hover over a tile (and, for training, a low pose), solved once |
| `check.py` | Isaac | The scripted pick above |
| `train.py`, `evaluate.py`, `clips.py` | Isaac | Training in a session folder; the spec's evaluation; the clips |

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
- **From the hover alone PPO learned to keep still** (session `20261211_125819_simrl_nominal`, stopped at iteration
  40: 99% timed out, mean reward 0). A shove or knock on the way down cost more than the approach shaping paid. 30% of
  training episodes now start low and open, and 30% with the jaws at the tile, for targets turned under 8°, as
  IsaacLabTutorial's grasp starts episodes part-way through. A straight close from those starts was clean every time.
  The policy's reference is still the hover, and the evaluation always starts there.
- **Speed:** 4096 copies step at 44,000 steps a second on the RTX 5080 laptop; a PPO iteration (64 steps a copy)
  takes about 10 s.

## The student's camera

The jaws fit's camera (`assets/wrist_camera.json`, `jaws_2026_12_10`) on the gripper link: placed against
`kinematics`' tool at the sim's roll plus the asset's 2.8° turn (`scene.py`'s `ASSET_ROLL_DEG`). The real hover jaws'
outlines (`assets/jaw_layer_hover.png`) fall on the sim's jaws within a few pixels. The asset's own camera model is
removed. The policy sees 128 × 96 through the real lens's focal lengths, principal point and k1, with per-episode
variation of the lens, the mount (±3 mm, ±3°), exposure, contrast, white balance, gamma and blur. Each jaw's colour is
varied on its own, as are the tiles' backs and bodies and the mat's colour. Newton's renderer draws flat colours, so the
mat has no print.
