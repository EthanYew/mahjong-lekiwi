# Running mahjong-lekiwi

The full command reference: every script, its options, and how each part of the pipeline is run. The project overview is
in the [README](../README.md).

## Setup

- `lerobot` conda env (`~/miniforge3/envs/lerobot/bin/python`), with `pytest`.
- XLeRobot checkout at `~/Projects/XLeRobot` (gamepad teleop is imported from it).
- Follower calibration `ethan_lekiwi_arm`; wrist camera at `/dev/wristcam`; RealSense serial in
  `mahjong/config.py`.

Run everything from the repo root with that Python (`python` below means
`~/miniforge3/envs/lerobot/bin/python`). Every script takes `--help`.

## The usual loop

```
collect_corrections.py  →  record.py  →  quality_report.py  →  make_policy.py  →  offline_eval.py  →  bench.py  →  session_report.py
 measure hover error       demos         drop bad episodes      train + register    score offline      test on arm   what happened
```

Hardware scripts connect to everything first (retry / quit if something's unplugged), then ask the
setup questions (daylight, lamp, ceiling lights...), then write a session folder `sessions/<time>_<kind>/`.
`sessions/` belongs to the checkout you run from and isn't in git: run hardware from the main checkout,
not a worktree, or the sessions go when the worktree does.

A script started from inside Claude Code won't open the real arm unless the command starts with `ARM_RUN_OK=1`, and Claude Code asks
you before running that. In your own terminal nothing changes. If you see "Not opening the real arm" on a run you meant, run it in
your own terminal or add `ARM_RUN_OK=1` in front. `--sim` runs are never affected.
Never `export` it: every Claude session started from that terminal could then move the arm without asking.

## When the arm stops answering

**Rest with a tile in the jaws:** the arm stops with its wrist tilted up 20° (`config.HELD_REST`), so a held tile clears the LeKiwi base's wheel; with empty jaws it rests folded as before. If you see it stop there after a pickup, that's why. Check by eye that the tile clears the wheel (the angle is from the arm model, not measured), and change `HELD_REST_WRIST_UP_DEG` if not.

A bad reply from the arm is tried again by itself (logged `arm_retried`). If it stays silent, every script that moves it
stops and asks you to check the servo cable, the LeKiwi board's USB cable and its battery, then **Enter to try again**
(`q` stops). Keep clear: when it answers, the arm carries on from where it stopped. It doesn't carry on, and the script
closes down instead, if:

| What it finds | What happens |
|---|---|
| The motors lost power | nothing more is sent: check the battery, put the arm at rest, start the script again |
| The arm missed the last commands | the script stops, and the arm goes to rest |

What it happened in:

| Script | What doesn't count |
|---|---|
| `bench.py`, `play.py` | the whole pickup, from the hover on: voided ("arm stopped answering"), a held tile set back, run again |
| `record.py` | the episode being recorded is discarded; saved ones are kept |
| `collect_corrections.py` | that tile's line-up isn't recorded |
| `wall_test.py` | the whole try, held or not: voided, a held tile goes in the container, you lay the station again |
| `crude_run.py`, `play_face_down.py`, `base_cam_collect.py` | a pickup that ended empty-handed runs again; one holding the tile carries on (the log marks it `arm_lost`); a drawn tile still held when the script stops is set on the drop zone before the motors go off |
| `joint_check.py` | that pose's reading (`skipped: arm_lost`); the poses before and after count |

Each time you're asked is logged as a rescue (`arm_silent`), so a played hand with one grades "rescued", not clean.
An unattended run waits at the prompt. If the arm can't be taken to rest as a script closes, you're asked to **hold it,
then Enter**: that switches the motors off. Without an answer they're left powered, so switch the LeKiwi off before
moving the arm. `setup_check.py` grades and saves nothing if the arm didn't close down cleanly.

## Quick reference

| I want to... | Command |
|---|---|
| Check nothing's broken (no hardware, ~11 s) | `python -m pytest -m "not slow" -n 8` |
| See where things stand (default policy and why, bench totals, layouts, the drop zone, this checkout) | `python scripts/status.py` |
| Ask a quick read-only question about the repo without Claude Code | `piq` ([Asking the local model](#asking-the-local-model-piq)) |
| See which tiles get misread, and how much it matters | `python scripts/name_report.py` |
| Approve and merge a branch's PR, then clean up after it | `python scripts/merge_pr.py` (lists them), then `python scripts/merge_pr.py <number>` |
| Train on the PC, or check on a run | `/train-policy` in Claude Code |
| Review a recording before training | `/clean-dataset <repo>` in Claude Code |
| Plan the next run: one change, a prediction, the command | `/next-run` in Claude Code |
| Diagnose odd behaviour on the arm from its logs | `/debug-arm <symptom>` in Claude Code |
| Check a plan or branch against what has merged since | `/recheck-main <plan or branch>` in Claude Code |
| Write up a run of work | `/write-retro` in Claude Code |
| Review a batch of merges for what the tests didn't reach | `python scripts/merge_pr.py --review`, or `/post-merge-review` in Claude Code |
| Leave out a played hand that was stopped partway by something that isn't the robot's doing | `python scripts/status.py --void <session> --why "..."` |
| Check the table's height by lowering the jaws onto each spot by gamepad (A captures; `--by-hand` with the motors off) | `python scripts/touch_test.py` ([Touch-testing the table](#touch-testing-the-table-scriptstouch_testpy)) |
| Measure how fast and how exactly the jaws and joints answer commands, for the simulator (about 7 min by itself, then one tile by gamepad) | `python scripts/response_test.py` ([Response test](#response-test-scriptsresponse_testpy)) |
| Run the sim-trained student on the arm (or `--sim`) | `python scripts/run_student.py --student <export>.student.pt --layout even-hand14-fwd --face-down --spots S6 --trials 1` ([The sim-trained student on the arm](#the-sim-trained-student-on-the-arm-scriptsrun_studentpy)) |
| Run the scripted pick (no policy) on the arm (or `--sim`) | `python scripts/run_scripted.py --layout even-hand14-fwd --face-down --spots S6,S7,S8,S10 --trials 2` ([The scripted pick on the arm](#the-scripted-pick-on-the-arm-scriptsrun_scriptedpy)) |
| Test the scripted pick on tiles laid anywhere, turned any way (no layout) | `python scripts/bench.py --policy scripted_pick --face-down --trials 2` (face up: leave out `--face-down`) |
| Compare the scripted pick with a policy, paired | `python scripts/bench.py --policy scripted_pick,<id> --layout even-hand14-fwd --face-down --trials 1` |
| Make another policy the default | `python scripts/status.py --set-default <id> --evidence "sessions/<bench session>: <scores>" --why "..."` |
| Check the workspace is set up as before (after packing up / moving things) | `python scripts/setup_check.py` (once, on a good setup: `--save-reference`) |
| Run the bench without the robot | `python scripts/bench.py --sim --trials 3 --tile 8D` |
| Test a policy on the arm, interactively | `python scripts/bench.py` |
| Run N pickup trials on one tile | `python scripts/bench.py --trials 5 --tile 8D` |
| Run the bench with no one watching, then check what the scans said moved | `python scripts/bench.py --unattended --layout even-hand14 --trials 2`, then `python scripts/bump_report.py` |
| Test a specific policy | `python scripts/bench.py --policy pickup_mat_cl_v1 --trials 5 --tile 8D` |
| Check a policy steers to the tile (vs. a memorised move) | `python scripts/bench.py --trials 15 --tile 4D --hover-perturb-mm 0,6x,-6x,6y,-6y` |
| Try a narrower (or wider) gripper opening at the hover | `python scripts/bench.py --layout hand14 --trials 3 --hover-gripper 25` |
| Try a lower hover where the policy closes high (S8) | `python scripts/bench.py --trials 3 --tile 1B --hover-lower-mm 6` (lay that tile on S8) |
| See what happened in the last session | `python scripts/session_report.py` |
| Find which part makes the wrist camera drop, and how drops ended | `python scripts/wrist_usb_watch.py --label still`, then `--report` |
| See how the arm sagged / drifted while lining up corrections | `python scripts/handoff_report.py` |
| See how well returns land tiles back where they were | `python -m mahjong.return_correction` |
| Compare all bench sessions | `python scripts/session_report.py --all` |
| See where each held tile sat between the jaws (low / fine / high, face down) | `python scripts/grip_report.py sessions/<folder>` (no folder: the band against your blind marks) |
| Check the hand's slots and the drop zone on the bench before playing | `python scripts/bench.py --layout even-hand14-fwd --trials 2` (a tile on every spot), then `--carry S7,S1` added (a tile on S7, S1 empty) |
| Check a new policy iteration against the default (`docs/scorecard.md`) | `python scripts/bench.py --policy BASELINE,CANDIDATE --layout even-hand14 --trials 1`, then `session_report.py` |
| Check a policy is ready for scored hands | `python scripts/bench.py --policy ID --layout even-hand14 --trials 2`, then `session_report.py` (add `--face-down` for the face-down setup: counted on its own, `docs/scorecard.md`) |
| A face-down candidate's face-up round | `python scripts/bench.py --policy FACE_UP_BEST,CANDIDATE --layout even-hand14 --trials 1`, face up: anything but Drop (`status.py` says when it's owed) |
| Play a hand on its own (you only put drawn tiles on the drop zone) | `python scripts/play.py --layout even-hand13-fwd` |
| Play a hand without the robot | `python scripts/play.py --sim` |
| Make a video of a played hand (to show it) | `python scripts/game_video.py --crop mat` (play with `--record-desk` to see the arm move) |
| Measure the hover's real error with the gamepad (first step of the loop; after a recalibration) | `python scripts/collect_corrections.py` |
| Record demonstrations | `python scripts/record.py --dataset Yewy/<new_name>` |
| Find the hesitant / jerky demos and leave them out of training | `python scripts/quality_report.py --dataset Yewy/<name>` (then `--drop 8,39 --reason "..."`) |
| See every episode left out of training after review, and why | `python scripts/quality_report.py` |
| Check how demos convert into the reinforcement-learning actions | `python scripts/rl_data_report.py --recipe pickup_mat_cl_v13` |
| Train the residual policy on the arm: ACT picks, RL corrects it by a few mm; A nudges (learner running; moves the arm) | `python scripts/rl_train.py --config outputs/rl/mahjong_rl_residual_prior_v1.json --residual --rounds 3` |
| Run the reinforcement learner: trains on the arm's attempts, saves and resumes (no arm) | `python scripts/rl_learner.py --config outputs/rl/mahjong_rl_prior_v4.json` |
| Train the reinforcement-learning pickup on the arm (learner running; moves the arm) | `python scripts/rl_train.py --config outputs/rl/mahjong_rl_prior_v4.json --rounds 3` |
| Build the reinforcement learner's starting data and config (no arm, nothing uploaded) | `python scripts/rl_prior.py --name Yewy/mahjong_rl_prior_v4` |
| Build the residual learner's starting data from ACT's own bench attempts (no arm, nothing uploaded) | `python scripts/rl_residual_prior.py --name Yewy/mahjong_rl_residual_prior_v1` |
| Find the demos that gripped short of the tile's middle ("gripped low") | `python scripts/quality_report.py --grip-reach --recipe pickup_mat_cl_v13` |
| Find the demos of tiles turned on purpose (sideways), and where to watch each one | `python scripts/quality_report.py --turned --recipe pickup_mat_cl_v16` |
| Add hover-correction samples from demos or older bench sessions | `python scripts/hover_samples.py --dataset Yewy/<name>` / `--sessions` |
| Add return-correction samples from older bench sessions | `python scripts/return_samples.py` |
| Train a policy | `python scripts/make_policy.py --source <the default's source> --add <each dataset it added> --add Yewy/<new> <its options> --version <next> --dry-run` (then drop `--dry-run`; it stops if one of the default's datasets is missing) |
| Score a policy offline | `python scripts/offline_eval.py --policy pickup_mat_cl --against pickup_mat_cl_v1` |
| Set up tile positions on the mat | `python scripts/layout.py --name <layout> --teach` |
| Check eval spots are new (or familiar) to a policy | `python scripts/spot_novelty.py <layout>` |
| Record training demos that steer to the tile | `python scripts/record.py --dataset Yewy/<new_name> --hover-jitter-mm 6` |
| Correct the default policy where it goes wrong (DAgger) | `python scripts/record.py --dataset Yewy/mahjong_mat_dagger_v20 --policy pickup_mat_cl_v20` (press A on the gamepad to take over) |
| Show the policy how to recover, from where it went wrong in a bench or face-down run (DAgger) | add `--dagger-dataset Yewy/<new dagger set>` to `bench.py`, `base_cam_collect.py`, `wall_test.py` or `crude_run.py`, and press A on the gamepad when a pickup goes wrong ([below](#taking-over-mid-pickup---dagger-dataset)) |
| Train on the corrections too | `python scripts/make_policy.py --source <default's source> --add <each dataset the default trained on> --add Yewy/<new dagger set> --version <next> --dry-run` (it stops, with the flags to paste, if one of the default's is missing) |
| Compare two policies across the mat on the arm | `python scripts/bench.py --policy pickup_mat_cl,pickup_mat_cl_v2n --layout <layout> --trials 2` (2 rounds at every spot, both policies each round) |
| Take photos of tiles for the tile detector (no arm) | `python scripts/capture_frames.py` (`--exam` for exam frames) |
| Export the frames the detector struggled with, for labelling | `python scripts/mine_frames.py --list` (then drop `--list`) |
| Teach the detector tile backs, so face-down benches can run unattended | capture, then `python scripts/mine_frames.py <session> --backs-layout even-hand14` ([below](#teaching-the-detector-tile-backs)) |
| Score the tile detector on its exam | `python scripts/detector_eval.py --exam-dir data/detector/<exam export>` |
| Photograph every tile on the mat with the wrist camera from jittered hovers | `python scripts/wrist_capture.py` (rings when a set is done) |
| Check the wrist photos of each tile name (mark wrong ones, rename misfiled ones) | `python scripts/wrist_review.py` |
| Check labelled detector frames by eye: one picture per tile name | `python scripts/label_sheets.py data/detector/<folder>` |
| Train or score the wrist-camera name check | `python scripts/train_name_check.py`, `python scripts/name_check_eval.py` |
| Photograph a layout's bare spots with the wrist camera (the back check's "empty") | `python scripts/wrist_capture.py --empty even-hand14` |
| Train or score the wrist-camera back check (is a face-down tile still there) | `python scripts/train_back_check.py` |
| See how many base camera photos each tile has, fewest first (no arm) | `python scripts/base_cam_review.py --counts` |
| Check the base camera photos of each tile name (mark wrong ones, rename misfiled ones) | `python scripts/base_cam_review.py` |
| Teach the base camera's reader more tiles (the arm holds each up; then train, score and install) | `python scripts/base_cam_collect.py`, then `python scripts/base_cam_train.py --test-session <newest>_holdup`, then `--save-reader` |
| Drive the arm by gamepad watching the wrist and base cameras, and save poses that hold a tile up to the base camera | `python scripts/teleop_view.py` |
| Photograph a checkerboard on the mat from the wrist camera at spread-out poses, to check the wrist camera's calibration (`--bench-poses --stations 3`: at the bench's own hover, for the sim twin) | `python scripts/grid_capture.py` (arm) |
| Photograph the gripper's jaws from the wrist camera at every opening over several backgrounds, to fit the sim twin's wrist camera (about 5 min; nothing touches the mat) | `python scripts/jaw_sweep.py` (arm) |
| Check the arm's joint zeros: a printed marker on the gripper, watched by the RealSense at 36 hovers, then a fit (about 6 min; changes nothing) | `python scripts/joint_check.py --marker-mm 30` (arm) |
| Check the saved base-camera poses with nothing in the jaws, before collecting | `python scripts/base_cam_collect.py --empty` |
| Try a whole face-down turn: draw, show, read, you check, discard (crude, to find where it breaks) | `python scripts/crude_run.py --hand <13 names> --turns 6` |
| Play a face-down hand: the arm reads its own hand, then draws from the wall until a win or the wall runs out | `python scripts/play_face_down.py` (`--unattended`: no names asked, only the wall; `--reveal`: the starting hand named face up from above, then turned over by you) ([below](#face-down-play-scriptsplay_face_downpy)) |
| Play a hand against the robot, from a page in the browser | `python scripts/play_match.py` (`--sim`: no arm, simulated tiles; `--resume`: carry on a stopped hand) ([details](#a-hand-against-the-robot-scriptsplay_matchpy)) |
| Check the photos face-down play saved before the reader trains on them, then score its reads | `python scripts/base_cam_review.py --play`, then `python scripts/play_face_down.py --report` |
| Test drawing face-down tiles from a wall, at one station you feed by hand | `python scripts/wall_test.py --cases flat --trials 10`; `--report` scores every session so far |
| Re-split a Roboflow download so no scene is in train and valid | `python scripts/split_by_scene.py --data <download>/data.yaml --out data/detector/train_<v> --list` (then drop `--list`) |
| Score a played hand frame by frame against a person's names, or build training frames from it | `python scripts/hand_frames.py <session>` (`--out`, `--onto`) |
| Retrain the tile detector | `python scripts/train_detector.py --data <export>/data.yaml --name <name> --dry-run` (then drop `--dry-run`) |

Registered policies live in `data/policies.json` (default: `pickup_mat_cl_v20`, the owner's pick on 2026-12-27 for the arm's forward position; before it `pickup_mat_cl_v13`, the owner's pick on 2026-11-17 after its first clean paired face-down bench
against v11, `status.py` has the evidence; before it `pickup_mat_cl_v11` (2026-11-16), before that `pickup_mat_cl_v10` (2026-11-12, for the face-down turn), and before that `pickup_mat_cl_v8`, 37 standard-mat demos + other surfaces + black-top
jittered demos, no DAgger, `--trim-narrowing`, hover 20.6%;
also `pickup_mat_cl_v9` (v8's data + 80 DAgger corrections of v8 on wall picks at station F, 16 of them with the green hand in view; trained 2026-11-10, private on the Hub, not benched yet),
`pickup_mat_cl_v11` (v10's data + 39 DAgger corrections of v10 face down at station L2 and even-hand14 spots; 88075 frames, 120000 steps; trained 2026-11-12, private on the Hub; face down it led v10 25/28 to 23/28 clean in `20261116_213816_bench`),<!-- new policies are added below this line (mahjong/recipe.py) -->
`pickup_mat_cl_v20` (v18's data + the 40 wall station corrections of `Yewy/mahjong_wall_dagger_v18` (episodes 0-39: top and bottom tiles at `wall-stations-fwd` L2, to stop v18 closing low on stacked tiles there; 40-75 held back, `docs/invariant_notes.md`), less 14 of the 70 forward demos, now held out for scoring; 117470 frames, 160000 steps; trained 2026-12-26, private on the Hub; hover opening 26.8: at 20.6, its source's, it pushed the top tile 6 times in 6, `20261226_215325_wall`, `20261226_220143_wall`; at 26.8 it was clean on 5/5 top and 5/5 bottom tiles at L2 with no top shift, `20261226_222841_wall`, `20261226_223422_wall`, and picked 28/28 on `even-hand14-fwd`, 24 clean, `20261226_234557_bench`),
`pickup_mat_cl_v18` (v13's data less the 29 near-row face-down corrections dropped on 2026-11-27, + the 70 face-down demos at the forward arm position that v19 trained on alone, `Yewy/mahjong_facedown_fwd`, about 19% of its frames, to adapt v13 to `even-hand14-fwd`; 111976 frames, 153000 steps; trained 2026-12-24, private on the Hub; hover opening 26.8 since 2026-12-25: at 20.6 it pushed the tile 4 times in 4, `20261224_234908_bench`, at 26.8 it picked 4/4, `20261225_000612_bench`),
`pickup_mat_cl_v19` (only `Yewy/mahjong_facedown_fwd`: 70 face-down demos at the forward arm position, with the jaws fitted 2026-12-21, none of v13's data, to see if they do better alone than mixed in; for `even-hand14-fwd`, not the original position; 21234 frames, 29000 steps; trained 2026-12-24, private on the Hub; 8/8 picked at S6, S7, S8 and S10 in those two benches),
`pickup_mat_cl_v17` (data: `mahjong_surfaces_standard_mat_v1` + `Yewy/mahjong_surfaces_mat_v1` + `Yewy/mahjong_mat_pickup_jitter_v3` + `Yewy/mahjong_wall_dagger_v8` + `Yewy/mahjong_facedown_dagger_v9` + `Yewy/mahjong_facedown_dagger_v10` + `Yewy/mahjong_facedown_dagger_v11` + `Yewy/mahjong_facedown_dagger_v13` + `Yewy/mahjong_facedown_dagger_v14` + `Yewy/mahjong_facedown_daytime` + `Yewy/mahjong_facedown_dagger_v16`; 128163 frames; 175000 steps; listed 2026-11-29),
`pickup_mat_cl_v16` (v15's data + 56 face-down demos driven by hand in bright daylight, ceiling and lamp off, `Yewy/mahjong_facedown_daytime`, 8 of them on sideways tiles, with 44 near-row face-down corrections dropped; 122009 frames, 166000 steps; registered 2026-11-28, not the default; benched face down on even-hand14: 28/28 picked in two full runs and 25/28 in a third, but 1/7 against v13's 7/7 at S1-S4 in morning daylight with the lights off, `20261128_095939_bench`; ROADMAP.md has the detail),
`pickup_mat_cl_v15` (v14's data + 48 face-down DAgger episodes on v14, `Yewy/mahjong_facedown_dagger_v14`, 30 with a takeover, some picking turned tiles; 116732 frames, 159000 steps; trained 2026-11-27, public on the Hub; registered, not benched),
`pickup_mat_cl_v14` (v13's data + 73 face-down DAgger corrections of v13 at the near row, the corners and recoveries from shallow/low grips, `Yewy/mahjong_facedown_dagger_v13`, 58 with a takeover; 109185 frames, 149000 steps; trained 2026-11-20, public on the Hub; not the default; benched against v13: face down 28/28 clean to 27/28 in `20261120_181225_bench`, after the owner judged two scan-called knocks on v13 false; face up behind in the morning round, 13/28 to 16/28, and level or ahead in three partial evening sessions; ROADMAP.md has the detail),
`pickup_mat_cl_v13` (v11's data + 44 DAgger corrections of v11 face down, `Yewy/mahjong_facedown_dagger_v11`, 32 with a takeover; 97446 frames, 133000 steps; trained 2026-11-17, private on the Hub; face down it led v11 27/28 to 25/28 clean in `20261117_093921_bench`),
`pickup_mat_cl_v10` (v9's data + 80 DAgger corrections of v9 face down: the hand's spots green side up and station L; trained 2026-11-12, private on the Hub, one crude run so far),
`pickup_mat_cl_v7` (`pickup_mat_cl_v6`'s data + 52 brown/white paper demos, 30 of them closing short as recorded, the default on 2026-11-04),
`pickup_mat_cl_v6` (v3c's hover-jittered demos, DAgger corrections of v3c and of v4 at 4D/7D, and 33 green-mat demos,
trained with `--augment --replace-mat 0.7`),
`pickup_mat_cl_v5` (without the green demos or augmentation; fails on the green mat), `pickup_mat_cl_v4`
(without v4's corrections),
`pickup_mat_cl_v3c`, `pickup_mat_cl_v3b`, `pickup_mat_cl_v3` (demos from jittered
hovers, so they'd steer to the tile; the perturbation test says only partly, ROADMAP 1), `pickup_mat_cl` (v2),
`pickup_mat_cl_v1`, and `pickup_mat_cl_v2n`: v2's episodes with
the gripper narrowing trimmed and the eval episodes left out). Why the default is the default, and how each
did on the bench: `python scripts/status.py` (tests/test_docs.py keeps this paragraph in step). How the versions evolved, what each one's data captured and how each was trained: `docs/policy_history.md`.

---

## When the wrist camera drops out: `scripts/wrist_usb_watch.py`

A lost wrist camera now tries to come back with no one touching it. Every script waits up to 10s and then shows "Fix
that, then Enter". **Don't replug during the wait**: a replug there would be counted as the camera coming back by itself.
`session_report.py` prints how each loss ended, and `wrist_usb_watch.py --report` totals them.
A camera that comes back giving the wrong frame size on a slow link ("160x120 frames, not 640x480, USB link at 12 Mbit/s")
is refused with no wait, and it says "Replug it now": a link stuck slow only comes back right after a firm replug.

The wait is all it does: over 94 logged losses the wait recovered 85 (median 1.55s) and the port power cycle 0 of the 9
it ran on, so the cycle is off and the prompt comes 10s sooner (`mahjong/wrist_usb.py`; pass `cycle=power_cycle` to
`recover` to try it again on a new cable or port).

The same link can also keep sending frames that are **torn**: bands of rows shifted or smeared where USB data was lost.
The policy can't see the tile in them and closes in the air (20261113_100710_bench: 10 of 34 such attempts picked).
A pickup that sees 5 torn frames before its jaws hold a tile stops the same way a lost camera does: the bench voids it
("wrist camera frames torn"), reopens the camera and runs it again, and record.py's DAgger and the face-down scripts treat
it as a dropout. `session_report.py` lists the voids by reason, and counted attempts that saw a few torn frames. Torn
frames that keep coming back mean the cable or its port: reseat it and watch the link with `wrist_usb_watch.py`.

A **blank** picture (lens covered, black, washed out) stops a pickup too, since 2026-12-16: the arm is sent nothing while the
picture is blank, and after 5 blank frames with no tile in the jaws the attempt stops. If you have taken over with the gamepad
you keep driving, but a recovery with a blank picture in it isn't saved for training. The bench voids it ("wrist camera
picture blank"), reopens the camera and runs it once more; the frame is saved as `wrist_blank.jpg` in the attempt's folder.
If it says so twice, look at the lens and the light before carrying on. Recording (record.py) doesn't check for it.

The power cycle (now off by default, above) and turning autosuspend off need root, so run this once per machine
(`--remove` takes it out again):

```
sudo scripts/wrist_usb/setup.sh
```

It installs a udev rule, a helper in `/usr/local/sbin`, and a sudoers entry that lets your user run that helper without a
password. The helper takes only a port name and refuses any port with something on it other than the wrist camera.
Without the setup, the wait and the prompt still work. Many ports can't really cut power, so the cycle may do nothing:
the logged outcomes will say.

To find which part fails, watch the link while you try one thing at a time. The watcher moves nothing and never recovers
the camera, so it shows what the link does by itself:

```
python scripts/wrist_usb_watch.py --label still --seconds 600     # arm left alone: the control
python scripts/wrist_usb_watch.py --label by-hand --seconds 300   # motors off, move the arm by hand, right side especially
python scripts/wrist_usb_watch.py --kernel-only --label bench     # 2nd terminal during a bench or teleop run: motors on
python scripts/wrist_usb_watch.py --label new-cable --seconds 300 # then swap one part at a time
python scripts/wrist_usb_watch.py --report                        # every watch, and how real losses ended
```

Drops by hand point to the cable or connector; drops only with the motors on point to electrical noise; drops that follow
the camera onto a new cable point to the camera board. Run it from the main checkout, like other hardware scripts.

Each watch prints every kind it counted, `other` included, and says `kernel` instead of a frame count when it was
`--kernel-only`. Two kinds matter besides drops: `-110` is the camera answering on USB but not to control transfers
(it enumerates and gives no frames), and `slow` is an enumeration falling back to low or full speed. Both used to land
in `other`, which wasn't printed, so `20261113_123953_usbwatch` reported zeros across the board on a camera that gave
no frames for 10 minutes.
Options: `--label`, `--seconds`, `--kernel-only` (the camera stays with another script), `--port` (default: where the
camera is now), `--report`, `--sim`.

## Checking the setup after a pack-up: `scripts/setup_check.py`

The policies, the hover correction and the return correction assume the RealSense, the arm and the table
are where they were when they were recorded and fitted. A few mm off and every hover lands off-target with
no error. `setup_check.py` compares the setup with a reference taken once on a setup you trust:

| Check | What it measures | Warn / fail |
|---|---|---|
| camera | where the LeKiwi base and the folded arm appear in the RealSense image (1px ≈ 1.5mm on the mat) | 2 / 5mm, 0.5 / 1.5° |
| table | the mat's height and tilt from the RealSense depth, vs the reference | shown as `info`, not graded (below) |
| tiles | a tile placed to green on 3 spots; the arm hovers over its measured position with the hover correction stored in the reference; where the tile sits in the wrist view. Graded on the median spot; its angle is shown, not graded | median 4 / 7mm, size 10 / 20% |
| brightness | the mat (RealSense) and the wrist view, vs the reference | outside 0.7-1.4x |
| parked | where the arm settles when switched off at the end (a recalibrated servo shows here) | 3 / 6° |

```
python scripts/setup_check.py --save-reference     # once, on a good setup (e.g. right after a good bench session); commit data/setup_reference/
python scripts/setup_check.py                      # after every setup; exits 1 if a check fails
python scripts/setup_check.py --skip-tiles         # camera, table, parked pose only
python scripts/setup_check.py --sim --save-reference && python scripts/setup_check.py --sim   # no hardware
```

If the camera check isn't green, a window shows the robot zoomed in, live, with the reference robot's outline in
magenta. Line the robot up with the outline one step at a time, as the window says: **1 TURN** (a curved arrow,
"turn it 0.8 deg clockwise (seen from above)") first, then **2 SLIDE** (a straight arrow, "slide it 4mm back and 2mm to
its right"; forward is toward the tiles). Each step goes green inside its pass line (0.5°, 2mm) and then shows no
arrow, so small noise can't swing it. The numbers are the median of the last 7 frames: move, then let it settle. Enter
when it says "Lined up". The arrows are for moving the robot; if it was the tripod that got knocked, move that the
opposite way. Moving it back keeps `T_cam_to_base` and both corrections valid; recalibrating sets the
corrections aside. If a tile isn't found (by the RealSense at its spot, or in the wrist view at the hover), the check
asks you to reposition it: the placing window opens again to chase green, then it looks again (Enter), or `s` skips
the spot, `q` stops the tile test.

**The table line isn't graded.** The RealSense's depth reading wanders by several mm with nothing moved, so it's
printed and logged but never changes the overall result; it warns only if there's almost no depth at all. A real change
in the table's height is caught only through the other checks, and only when it's large (roughly 15mm in the tile's size
in the wrist view).

Two wrist-view problems are caught before that question:
- **The wrist camera isn't on the arm.** The wrist and base cameras can only be told apart by USB port, so cables
  swapped between ports make the "wrist camera" the base camera's view of the room. If the wrist view doesn't change
  between rest and the hover, the tile test stops and says to swap the cables (the wrist camera goes in
  `config.WRIST_USB_PORT`); `setup_wrist_camera_still` event.
- **A weak match.** If the reference's tile matches only weakly (0.6 to 0.78, usually the light has changed since the
  reference), the window shows the match's cross and asks whether it's on the tile: `y` grades it as found (logged as
  `confirmed_by` a person, `setup_tile_confirmed`), anything else goes on to the reposition question. If this happens on
  most runs, take a new reference in your usual light.

The tile test asks only whether the RealSense and the arm still agree about where a tile is, so it leaves out
what legitimately changes:
- **The hover correction.** The reference stores the correction it hovered with at each spot, and a check uses
  that one, so refitting the correction doesn't move the tile in the wrist view. How far the live correction
  now differs at each spot is printed, not graded. (Refitting it from 23 to 27 samples moved the hover 4-8mm at
  the check spots, about what the first real check reported, on 2026-10-29.)
- **How the tile was placed.** The hover follows the tile's measured position, so placement within green
  cancels. Its angle in the wrist view (green allows ±6°) is shown next to how differently the RealSense saw it
  placed, and isn't graded.
- **Noise at one spot.** The test is graded on the median spot: a moved camera or arm shifts them all. One spot
  past the line makes it a warning.

Saving a reference shows each wrist frame with a cross on the tile: click the middle of the tile in the window if
the cross is off it, then Enter (`r` to reposition and look again). A check finds the tile by the reference's picture of
it, so each spot needs the same tile every time: saving asks which you used, and a check asks for that one. A reference
saved before this asks to be saved again.

On a pale or patterned mat the RealSense can't read a tile's turn, so green means position only (in `layout.py` and
`record.py` too): line the outline up by eye. Placing finds tiles with the tile detector, whatever the mat.

When the detector can't name a tile but still boxes it (down to 0.1 confidence), the tile counts as there and no one
looks: `tile_faint` events. A tile a spot's scan can't name is picked up from that box, logged as `unnamed` with `name_source` saying how it was found (never under a spot id or layout label).

Otherwise, on a pale mat the bench's wrist look can't tell a tile's face from the mat (a back it finds by its shape; measured on the standard mat only). So when the scans lose a tile it asks you
the first time at that place, then compares the view with what it saw there.

Each run writes `sessions/<time>_setup/`
(the RealSense frame, `camera_vs_reference.jpg`, each spot's `wrist_<spot>_vs_reference.jpg`, and a
`setup_check` event).

| Option | What it does |
|---|---|
| `--save-reference` | measure this setup and save it as the reference (asks before replacing one) |
| `--layout NAME`, `--spots IDS` | with `--save-reference`: the check spots (default `eval_familiar`, `F2,F3,F6`); a check uses the reference's |
| `--skip-tiles` | no tile test |
| `--reference DIR` | another reference folder (default `data/setup_reference`; `sessions/sim_setup_reference` with `--sim`) |
| `--no-view` | no alignment window |
| `--sim` | simulated arm, cameras and mat |

---

## Laying tiles: answer in the window or the terminal

When a script asks you to put tiles somewhere it knows, a window shows the live mat with each place outlined. Type in that window or in
the terminal, whichever has the focus: both are read, and what you type in one shows in the other.

- **A line of keys at the bottom** (`Space/Enter: laid, go    s: skip    q: quit`): one key, no Enter.
- **The question under the picture**, with `>` and what you've typed: type the answer, then Enter.

Face-up tiles turn their outline green when they're in place. Green backs can't be read, so their outlines are always green: line them up by eye.
The window closes once you've answered. There is none with `--sim`, with `--no-view` where a script has it, or with no display (over SSH): the terminal asks.
Two kinds of question don't have one: tiles that go anywhere (`run_scripted.py` with no `--layout`, `collect_corrections.py`), and
things that aren't laid on a layout (the board, the paper, the marker). `play.py`'s window of the hand only shows: answer those questions in the terminal.

---

## Testing on the arm: `scripts/bench.py`

The main test bench. Detects tiles, hovers over one, runs the policy, checks success, puts the tile back.

```
python scripts/bench.py                                   # interactive menu, default policy
python scripts/bench.py --policy pickup_mat_cl_v1         # interactive, another policy
python scripts/bench.py --trials 5 --tile 8D              # 5 pickup→return trials on 8D, then quit
python scripts/bench.py --sim --trials 3 --tile 8D        # same, all simulated (no hardware)
python scripts/bench.py --sim --twin LAYOUT.json --face-down --layout even-hand14 --trials 2 --unattended   # against the Isaac sim twin
python scripts/bench.py --trials 15 --tile 4D --hover-perturb-mm 0,6x,-6x,6y,-6y
python scripts/bench.py --policy pickup_mat_cl,pickup_mat_cl_v2n --layout eval_new --trials 2   # paired: 2 rounds x 6 spots x 2 policies = 24 pickups
python scripts/bench.py --trials 2 --tiles 2D,6B,1D,3D    # several tiles in turn (no layout), 2 rounds on each
python scripts/bench.py --layout even-hand14 --trials 2 --spots S2,S5    # only these spots of the layout, in this order
python scripts/bench.py --layout even-hand14 --trials 2 --start-spot S3  # from S3 to the layout's last spot
python scripts/bench.py --unattended --layout even-hand14 --trials 2     # no one watching: nothing is asked once the trials start
python scripts/bench.py --layout even-hand14 --trials 2 --carry S7,S1   # carry a tile from the drop zone to a slot and back, as a hand does
python scripts/bench.py --layout even-hand14 --trials 2 --face-down      # tiles GREEN side up (found by the scan once the detector sees backs)
python scripts/bench.py --unattended --layout even-hand14 --trials 3 --face-down   # face down, no one watching: needs weights with the back class
python scripts/bench.py --layout even-hand14 --trials 2 --dagger-dataset Yewy/mahjong_bench_dagger_v10   # A on the gamepad takes over a pickup going wrong
```

| Option | What it does |
|---|---|
| `--policy ID` | policy from `data/policies.json` (default: the registry's default). `a,b` compares two, paired: rounds alternate a b / b a from the same hover. `scripted_pick` is [the pick with no learning](#the-scripted-pick-on-the-arm-scriptsrun_scriptedpy), alone or in a pair, on `--layout even-hand14-fwd` or with no layout |
| `--no-look` | `scripted_pick`: don't read from the overhead camera how each tile is turned: go by the layout's angle (with no layout: square to the robot) |
| `--unattended` | with `--trials` and `--tile` or `--layout`: run with no one watching (see below) |
| `--layout NAME` | trials walk this layout's spots (`scripts/layout.py`); the report shows success by spot and policy |
| `--trials N` | run N rounds of pickup/return trials, then quit. A round is one attempt per policy, at every spot with `--layout`: pickups = N × policies × spots. Without `--tile` or `--layout`, it asks which tile. Every return aims the tile at its home (see below), so it doesn't walk off |
| `--tile NAME` | tile for `--trials`, e.g. `8D` |
| `--sim` | simulated arm, cameras, detection and policy |
| `--twin LAYOUT` | with `--sim --face-down`: run against the Isaac sim twin instead of the plain sim (`sim_twin/README.md`, "Closed loop"). The real policy, hover correction and bench code run; the arm, wrist camera and tile positions come from the twin's server (`sim_twin.scene` serving LAYOUT; the command is in `sim_twin/README.md`), which must already be running in Isaac Lab's venv. Each attempt also writes `twin_truth.json` (lifted, neighbours moved). Make LAYOUT with `python -m sim_twin.twin layout`, score the session with `python -m sim_twin.twin report`. Sim sessions never count. Don't run Isaac while the arm runs. The scan before each pickup puts knocked tiles back on their spots. |
| `--hover-perturb-mm LIST` | shift the hover on purpose, cycling through e.g. `0,6x,-6x,6y,-6y` (mm). A policy that steers follows the tile; one that replays a memorised move follows the offset. `session_report.py` prints which. |
| `--hover-gripper PCT` | gripper opening at the hover for every policy, instead of the one its episodes started at (`data/policies.json`; v6 26.7). The policy moves the gripper as changes from there, so its narrowing on the way down shifts by the same amount. Logged per attempt; `session_report.py` flags the session. Far outside the training opening is untested territory for the policy |
| `--hover-lower-mm MM` | hover this many mm lower than the policy's own, up to 10 (negative = higher, to -15): the hover's offset and the clearance the settle aims for move together. For a spot where the policy closes high. On 2026-11-05 v8 at S8 closed 24.5mm up, and with 4 lower 21-23mm: the close moves about 0.6mm per mm of hover, so it cannot reach the 10mm that picks (127 of 130) inside the arm's 10mm limit. Read `grasp_clearance_m` in `session_report.py`. An experiment: the attempts save no hover samples, the session is flagged in `session_report.py` and is no counted result. The policy was trained from its own hover, so a lower start is a different image |
| `--turn-hover` | with `--layout`: turn the jaws at the hover to how each spot's tile lies, as returns always do ([below](#return-correction-setting-tiles-down-where-they-were)); about 8° on `even-hand14-fwd`. Off by default: the policies learned from the unturned hover, and v18 already turns up to 9° itself, so it may turn too far. An experiment: the attempts save no hover samples, `session_report.py` flags the session and it's no counted result. Can't be combined with `--dagger-dataset` |
| `--carry FROM,TO` | with `--layout`: trials carry one tile between these two spots, across the mat and back (a tile on FROM, TO empty) instead of returning it where it came from. A round is two carries. Every carry's landing is logged; from the drop zone's spot, it's what `play.py` checks before a hand. Needs one policy and someone watching. For a first run, consider leaving TO's neighbours off |
| `--no-view` | no window showing where tiles go: those questions in the terminal only |
| `--face-down` | with `--layout` (no `--tile`): tiles lie GREEN side up, and you're asked once to lay a tile on each spot. At the menu, `pickup` and `hover` ask which spot. What happens next depends on the detector. **Weights with the `back` class** ([teaching it backs](#teaching-the-detector-tile-backs)): a scan right after you lay them says any spot with no back seen; each pickup aims at the back the scan finds nearest its spot (a back the scans lose is looked at with the wrist camera, which finds it by its shape, and picked up if it's there), a return's landing is checked, and a knocked back shows in the scans as any tile does, so `--unattended` works. Their hover and return samples are logged but kept out of the fits (`excluded`) until those weights pass `detector_eval.py`'s check of back centres against face centres. **Older weights** see no backs: every pickup aims at its spot's saved position (as `record.py --face-down` and `crude_run.py` do), nothing sees where a return lands (no landing check, no samples), a tile that walked is yours to square up (press `r`), and `--unattended` is refused. Either way `session_report.py` flags the session and it's no counted result |
| `--dagger-dataset REPO` | connect the gamepad too: A during any pickup hands you the arm, and your recovery is saved to REPO as a DAgger episode ([Taking over mid-pickup](#taking-over-mid-pickup---dagger-dataset)). The attempt counts as a rescue, not clean. With `--policy a,b` both must start from the same hover |
| `--device PATH` | gamepad device path (teach-discard, `--dagger-dataset`) |

**Menu commands** (type the number or name): `1 hover`, `2 pickup`, `3 return`, `4 discard`,
`5 teach-discard` (drive the arm over the discard bin with the gamepad and save it), `6 trials`,
`7 rest`, `8 note` (log something you did by hand), `9 setup` (lighting/battery/surface changed mid-session),
`10 quit`.

**Setup questions** (asked at the start of every hardware session, and again on `9 setup`): the surface question
takes a number, a name or a unique prefix. Type a surface that isn't listed (say `blue felt`) and it offers to add it;
say `y` and it's answered now and listed from then on (`data/added_choices.json`, after the built-in ones, so existing
numbers don't shift).

**A tile the trials can't find** (not detected by name, or nothing near a `--layout` spot) is first looked
at with the wrist camera: the arm hovers where it was first seen and checks for a tile face between the jaw
tips. If it's there (the detector flickered) the pickup goes ahead from there. If not, it stops for you:
put it back where it belongs, Enter rescans (logged as a reset), `s` skips the spot (`--tile`: ends the
trials). `--unattended` skips it without asking.

**`--unattended`** asks nothing once the trials start (the setup questions come first, so stay for those). Ctrl-C stops
it. Where a run with you there would ask, it does this instead, and `bump_report.py` shows the result:

| With you there | Unattended |
|---|---|
| A neighbour moved or turned: asked what moved it | a self-reported bump, unless a later scan shows it undone (a glitch). It counts as a knock until you say otherwise |
| A change with the arm at rest: taken as you moving tiles | watched the same way, as a tile moved away from the arm, not a reset |
| A tile not found: asked to put it back | spot skipped (`--tile`: the trials end) |
| A return landing over 25mm off its home, or out of reach: asked to put it back | left there (`reset_skipped` event). The next pickup starts from there if the hover finds it, else the spot is skipped |
| A pale surface the wrist look can't judge: asked if a tile's there | left unknown, and the scans settle it |
| Wrist camera won't reopen: retry prompt | the run ends |
| Arm stops answering: retry prompt | the same prompt: it waits for you ([When the arm stops answering](#when-the-arm-stops-answering)) |
| A marked or stopped attempt: asked why | not asked; listed as unexplained |

It doesn't stop by itself after repeated misses or knocks: it runs its whole plan, so the mat can drift out of shape.
One closing scan at the end gives a bump in the last return a later scan to settle against.

**While the arm picks up or returns a tile, say what you see with a key** (no Enter; the terminal prints
`[b] bumped another tile (noted)`; the keys are printed as each pickup and return starts). Keys typed at a
prompt or the menu don't count.

| Key | Means | Counts as |
|---|---|---|
| `b` | the arm bumped another tile | a collision (failure; the success stays clean), and a neighbour that moved is a knock without asking |
| `p` | the arm pushed or turned the tile it's picking up | a failure |
| `e` | the jaws closed too early: in the air, or on the tile's top edge (often shoving it, so press `p` too if it moved). Pickups only: a return isn't listening for it | a failure: the attempt isn't clean even if the tile still comes up. The report's "where to record more" table has an `early` column, and its close-height table shows how high each close was |
| `d` | gripped low on the tile (near its bottom) | precarious, it may slip: counted ("gripped low") but the attempt stands; works during the return too, while you watch it carried |
| `u` | gripped high on the tile (near its top) | the same, "gripped high" |
| `s` | gripped shallow: held, but only by the jaw tips (the tile didn't go deep enough between the jaws) | the same, "gripped shallow": it may drop, but the attempt stands |
| `r` | I moved a tile by hand (e.g. put a knocked one back for the next run) | what that pickup's or return's scan sees change was you: straightening a tile a knock left (a rescue), else putting tiles back (a reset); never a knock or a glitch |
| `l` | look at this (nothing touched) | an observation |

Keys (these letters, `→`, `←`, `Esc`) are read from the bench's own terminal tab while the arm works,
so type them there; what you type in another tab or window isn't heard (it used to be: 2026-10-30).
`Esc` stops the policy. `→` marks "something happened here" without stopping it (a hand on the tile, a
caught drop); a `→` with no key is asked about right after that attempt (not at the end of a batch). A pickup stops itself once the tile
has been held and lifted for 1.5s (max 16s). Every attempt saves the full wrist video (`wrist.mp4`) in
its folder, so a new policy can be replayed on it. The `hover` command saves a wrist photo in a folder of its
own (`wrist_0000.jpg`, named like a pickup's first frame), and `wrist_review.py` and `wrist_capture.py` count it with them.

After each pickup and return the RealSense rescans the mat. A tile the scan says went is looked at with the
wrist camera first (once the arm has put down what it holds); one still there is logged as a detection
glitch, with the wrist frame in the session's `wrist_checks/`. No look is needed where the scan still has a box on the tile: one it
couldn't name, or a back it's sure of whose height read too low ("its height misread as 2mm"). When the tile looked at is the one
to pick up next, the arm goes on from there without resting first. What else changed is settled like this:

- **you pressed `r`** during that pickup or return: the changes were yours (with `b` as well, the
  neighbours are asked about, since either could have moved them);
- **a neighbour** (within 85mm of the tile the arm handled) **moved or turned**: if you pressed `b` during
  that pickup or return, it's a knock; if not, you're asked right then what moved it: the arm (Enter), you
  by hand, or nothing (a glitch);
- **anything else** (tiles further away, tiles gone or appearing, changes between attempts): no question.
  The next scans decide: undone by a later scan, it was the detector (a glitch), unless you said you moved
  tiles (`r`, or a `note`): then it was a knocked tile you put back; still so 3 scans later (about one
  attempt), it happened: a knock near the arm, "moved by something else" further away (you straightening
  it, if it started where a knock left a tile), a reset between attempts. The end of the trials lists the
  tiles whose detections flickered (`3B x2`);
- **a tile found again isn't a knock**: one the wrist camera or a faint box saw still in place, or one the arm
  set down that the next scan didn't see, can turn up there over the next 3 scans without counting as one.

Moved tiles between commands? `note` → straightened / put back: the next scan's changes are yours, not
counted again. The same goes for a discard you said missed, and in `play.py` for a tile you moved after the
robot gave up or put on an empty slot.

Every scan also saves the frames the detector looked at in the session's `scans/` folder, for improving
the detector (see below).

**Returns go home.** With `--layout`, a tile's home is its spot, however far off it the tile was found, so drift
doesn't stay. If tiles beside it have drifted, it's set down at the nearest place that leaves 5mm between them and the
tile and the opening jaws (at most 15mm from its spot; the terminal says how far off and how clear). If it can't be set down
without touching one, the bench asks you to straighten them first (Enter to look again, `g` to go ahead); `--unattended` goes
where there's most room. Where a neighbour is, and how it's turned, comes from the scan and the overhead picture.
Without a layout, home is where that tile name was first seen this session (found more than 40mm from it, it was moved
on purpose and gets a new one; moved by less, the next return puts it back). A return
aims the tile at its home, not where the jaws closed, so errors don't add up round after round, using
the return correction (below). The scan after a return checks where it landed: over 12mm from home it
says so; over 25mm, or out of the hover's reach, it asks you to put the tile back on its home (Enter
when done; logged as a reset).

### Saying what's on the mat

Trials on a `--layout` start with one scan and one question: each spot with what the scan reads there. Enter if they're
right, `S7=2B` to correct one, `-S7` for no tile there, `r` to scan again, `q` to leave them unchecked (those placements then
go unscored in `name_report.py`). `--unattended` asks this too, before the trials start. If a tile has to be put back
mid-run, type its name at that prompt if it's a different tile.

## Touch-testing the table: `scripts/touch_test.py`

Is the table where the arm thinks it is? After the arm moved on its plate (2026-12-10) config's table was lowered 3.5 mm by
calculation, never measured, and the sim-trained student's pass assumes it's within 1 mm. About 15 minutes.

```
python scripts/touch_test.py                       # on the arm, by gamepad: it goes to each spot, you lower it, A captures
python scripts/touch_test.py --by-hand             # motors off, the jaws set on the mat by hand, Space captures
python scripts/touch_test.py --layout even-hand14  # another layout's spots (default even-hand14-fwd)
python scripts/touch_test.py --report sessions/<time>_touchtest   # its summary again, no hardware
python scripts/touch_test.py --sim                 # a scripted gamepad on the simulated arm (--sim-table-mm 2: the mat 2 mm higher; --by-hand: a hand)
```

**By gamepad** (the default; the motors stay on):

1. The arm goes to rest, then over the first spot, jaws shut, 30 mm up, as the bench hovers. There it goes up and down
   30 mm and turns the wrist until the jaws, as measured, point the way the hover means them to (the lift and elbow sag
   under their commands, which tips the jaws toward the base: 3.4° at S13). The jaws keep that angle whatever you do,
   and the line shows the lean as you go.
2. **Right stick** down to come down (10 mm/s at most), then the **D-pad** down for the last few millimetres (0.5 mm a press).
3. When the jaws reach the mat, the line shows **ON THE MAT**: the arm has stopped and the command hasn't. Press **A** (or
   Space) and take your hands off the pad for half a second. Past 4 mm of contact (less where the arm sags less) it won't
   go further down, so the command never goes under the mat: the arm rests on it and doesn't push.
4. **R** for the next spot (it lifts and moves there itself), **L** the previous (or `n` / `p`). The **left stick** moves the
   jaws sideways (up = away from the base, right = the robot's right) with the tip at least 20 mm up, for a point that
   isn't a spot; when you let go it goes up and down 30 mm and levels again (a few seconds) before you can go on down.
5. `u` takes back the last touch; `q` (or Esc, or Ctrl-C) ends, and the arm goes back to rest.

**By hand** (`--by-hand`; motors off):

1. It connects, then asks you to hold the arm: Enter switches its motors off (it drops if it isn't at rest). Nothing is sent
   to the arm after that, and nothing is captured until you press Space.
2. Hold the jaws shut and pointing straight down as at a hover, and lower them until the tips rest on the mat. Don't press:
   the mat gives, and the LeKiwi lifts.
3. Press **Space** (or Enter) and keep still for half a second. `u` takes back the last touch.
4. Put the arm back at rest by hand, then `q`. The motors stay off.

**Judge contact with a paper strip, not the meter.** Lay a strip of paper under the jaws, come down by D-pad and tug it
between presses: press A at the first press where it's pinched. "ON THE MAT" is a guide only: at S14 the meter drifted
3 mm on the way down and the arm's give let it pass the mat with no signal (2026-12-21). **Touch with the motors on for
numbers that describe the bench:** by hand the arm reads the same mat 7-12 mm lower, since powered it bends under its
own load. The D-pad can't send the jaws more than 5 mm under the last touch test's mat where it measured
(`sim_twin/assets/touched_table.json`), or 10 mm under config's table elsewhere. The 2026-12-21 results and what was decided: `docs/sim_rl_pickup.md`, "The touch test of the remounted table".

Either way a capture is refused, and says why, if the arm moved during it, the tip is more than 30 mm over config's table,
or the jaws lean more than 3° from the hover's angle (each degree moves the reading about 0.5 mm: 2026-12-21's touches by
hand leaned 4-11°). A taken-back touch stays in the log, marked, and `--report` leaves it out. The line under the readout
shows the tip's height over config's table and the nearest spot. Touch every spot (4 and 6 at least), some twice for the
spread.

It ends with each touch, the median per spot, a plane through them against config's, and the verdict: every touch within
1 mm, or how far off and the `TABLE_Z0` that would centre them. It changes nothing: a new table height is the owner's call,
and the sim student's evaluation should run again over it. Saved in `sessions/<time>_touchtest/`.

## Response test: `scripts/response_test.py`

How late, how far and how fast the real jaws and joints follow a command, and how late the wrist picture shows it. The
simulator guesses these, and its guess about the gripper hid the flapping of 2026-12-26 (`sim_twin/rl/README.md`). Its results
fit the simulator; they change nothing on the arm. About 7 minutes of moves by itself, then 5-10 with one tile.

```
python scripts/response_test.py                        # everything: jaws, joints, camera, tile
python scripts/response_test.py --parts jaws,joints    # only some, e.g. over two sessions
python scripts/response_test.py --layout even-hand14   # another layout's S2, S7 and S13 (default even-hand14-fwd)
python scripts/response_test.py --report sessions/<time>_response   # its summary again, no hardware
python scripts/response_test.py --sim                  # the simulated arm and a scripted gamepad
```

1. Take **every tile off the mat**, plug the gamepad in, and keep a hand on **Esc** (or `q`): it stops at the next command, then
   the arm lifts and goes to rest. What was finished is saved.
2. **jaws** (1 min): 60 mm up over S7, only the gripper moves: single steps, small moves, slow closes on nothing.
3. **joints** (5-6 min): about 100 mm up over S2, S7 and S13, one joint at a time, 0.5-4° steps and a slow 10° turn that
   raises the jaws. It looks like small nods; nothing goes near the mat.
4. **camera** (10 s): the arm turns 3° back and forth while the wrist camera records.
5. **tile**: the arm rests and asks for one tile, face down on S7, nothing within 60 mm. After Enter the open jaws come over
   it. **Left stick** moves them sideways (only while high), **right stick** or the **D-pad** down until they're around the
   tile, then **A**: it closes three times, slowly, and lifts 30 mm on the last if it holds the tile, then sets it back and opens. Do it
   centred at your usual height first (the later ones are measured from it), then 4-6 mm higher, then about 10 mm toward the tile's
   far and near ends; `q` ends. **Nothing stops the jaws at the mat here: watch them.** (It used to, and stopped them in the air.)

Stop it if the jaws creak or the tile is squeezed out: it closes with the policies' own command (0), but a cracked jaw is weaker.
A move it won't make (out of reach, too low) is skipped and says why; one during which the arm was lost doesn't count.

## The sim-trained student on the arm: `scripts/run_student.py`

The bench with the student from the simulator (`docs/sim_rl_pickup.md`) picking up in ACT's place. Before the arm: the new
jaw, a camera re-sweep (`setup_check.py`), and the remounted table touch-tested (`touch_test.py`, above). The student to run is
the demo-paced one, `sessions/20261225_000117_simrl_demo_student/student_up0.03.student.pt` (the one before it,
`sessions/20261222_113657_simrl_retrain_touched/student_avg.student.pt`, swung on the arm). **Don't run either again: the demo-paced one went 0 of 2 on 2026-12-26, its gripper opening and closing about 26 times a second. Wait for the next student (ROADMAP's row).** It measures its height, and its floor, from that mat, so the arm and the mat
must be where they were on 2026-12-21 (touch a spot or two again if either moved). Lay the tiles on `even-hand14-fwd`: the
mat was touched there, and past it (20 mm wider) the student says it's off the touched region.

Once per checkpoint, turn the training checkpoint into a file this python can run (in Isaac's venv; no simulator, a few
seconds). It writes `<checkpoint>.student.pt` beside it:

```
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.export_student sessions/20261216_120624_simrl_lower025/model_by0.012.pt --table config --pace none
```

`--table` says which table the student measures its height from, as it trained: `config` (the bench's), or `touched` for
one trained on the touched mat (`sim_twin/rl/README.md`, "Retrained on the touched mat"). The export records it and
`run_student.py` follows it; a checkpoint whose training run says otherwise is refused. A touched student holds the mat's
plane at the edge of where it was touched (20 mm wider), and says so, past it:

```
~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.export_student sessions/20261222_113657_simrl_retrain_touched/student_avg.pt --table touched --pace none
```

Both students above are already exported.
A student trained at the demo pace is exported with `SIMTWIN_PACE=demo` set, as it trained. A checkpoint outside its
training run (an averaged one) must say its pace: `--pace none` (before the demo pace) or `--pace demo`. Another pace, or
a demo-paced run at another step than today's (`kin.STEP_DEMO`, 0.3-0.5°), is refused: the arm would move another distance.

Then, from the main checkout:

```
S=sessions/20261225_000117_simrl_demo_student/student_up0.03.student.pt
python scripts/run_student.py --student $S --sim --trials 2 --tile 8D                  # no hardware
python scripts/run_student.py --student $S --layout even-hand14-fwd --face-down --spots S6,S7 --trials 1   # a few, watched
python scripts/run_student.py --student $S --policy student,pickup_mat_cl_v13 --layout even-hand14-fwd --face-down --trials 2
```

Every option, the menu and the keys are the bench's (above). In `--policy`, `student` names the student and any other id a
registered policy, so `student,pickup_mat_cl_v13` takes turns with v13 from the same hover offset. It hovers at v13's hover,
which it was trained from; a student trained at the demo pace (`SIMTWIN_PACE=demo`, `sim_twin/rl/README.md`, "The demo
pace") hovers with the fwd demos' opening, 27.2, and steps at that pace (0.3-0.5° a step): its export carries both. Esc stops it, and `--dagger-dataset` gives the gamepad's A, as with ACT. The wrist camera's stops are
ACT's too: five blank pictures with nothing held stop the attempt, and the arm is sent nothing on any of them.

What's different from the bench:
- the session is `sessions/<time>_student/`, which nothing that counts bench results reads (whether they count is the owner's
  call); `python scripts/session_report.py sessions/<time>_student` reads it;
- its grasps aren't fitted into the hover or return corrections: they stay in the session folder;
- each attempt also saves `student_trace.npz` (its actions) and `student.json` (which export drove).

On a picture it doesn't know, the student's steps flip back and forth (on the toy `--sim` picture its pan swings 4.5° a step
and the jaws open and shut). On recorded real pictures it was steady. Keep a hand on Esc for the first attempts.

## The scripted pick on the arm: `scripts/run_scripted.py`

The bench with a script picking up instead of a policy (`mahjong/scripted_pick.py`): over the tile where the overhead camera has it, jaws narrowed to
18.5, straight down, one close, straight up. It doesn't look at the wrist picture, so it can't correct a tile that moved after the scan.

```
python scripts/run_scripted.py --sim --trials 2 --tile 8D                                                   # no hardware
python scripts/run_scripted.py --layout even-hand14-fwd --face-down --spots S6,S7,S8,S10 --trials 2         # a hand on Esc
python scripts/run_scripted.py --layout even-hand14-fwd --face-down --trials 2                                # all 14 spots
python scripts/run_scripted.py --layout even-hand14-fwd --face-down --spots S3,S13,S14 --trials 4            # the spots it missed on 2026-12-27
python scripts/run_scripted.py --face-down --trials 2                                                        # no layout: tiles anywhere, turned any way
python scripts/run_scripted.py --face-down                                                                    # the same from the menu: `trials`, move the tiles, `trials` again
python scripts/bench.py --policy scripted_pick,<id> --layout even-hand14-fwd --face-down --trials 1           # paired with a policy
```

`bench.py --policy scripted_pick` is the same run. It's also a `--policy` of `play.py`, `play_face_down.py`, `crude_run.py`, `wall_test.py`, `base_cam_collect.py`
and `run_student.py` (`--policy student,scripted_pick`). Not of `record.py` or `rl_train.py`: they collect corrections and rewards for a policy to learn from, and it learns nothing.

**With no `--layout`**, lay tiles anywhere in reach, at any angle, one or several. The scan finds them and names each a spot (`T1`, `T2` ... from the left), and it prints where
each lies and how it's turned; `--trials N` picks each N times (`--tile 8D`: only that one). At the menu, every `trials`, `pickup` and `hover` looks again, so move the tiles and go again:
one that hasn't moved keeps its name. Leave out `--face-down` for tiles lying face up. What to know:
- The camera has to read the angle, as there's no layout to go by. A tile it can't read, or one that could lie either of two ways, is left alone and it says why. So is one
  with another tile too close for the jaws, or one the arm or the wrist can't reach: on the left side of the mat, not much past 15 to 30 degrees clockwise.
- A return turns the jaws at most 15 degrees, so a tile picked turned further goes back lying straight, and its next round is of a straight tile. For another try at that angle, turn it again and run `trials` again.
- Where the arm goes was measured on `even-hand14-fwd`'s area. A tile outside it is gone for all the same, and the line about it says how far out it lies (`outside_m` in the log): expect more misses there.
- For `--unattended` it needs `--trials` and at least one tile on the mat.

Before the arm goes over a tile, the overhead camera reads how it's turned (`mahjong/lay.py`), and the jaws turn with it if it's 7 degrees or more off the
layout's angle (8 face up); it prints when they do, and when it can't read the tile and goes by the layout. A tile turned more than about 45 degrees is left alone: straighten it. At S1, S2 and S4 the wrist runs out of roll sooner for
one turned clockwise (seen from above), from about 30 degrees at S2: the script says so and doesn't go down. A pick it doesn't go down for isn't an attempt: it's in no count, the trials go on to the next spot (for a paired policy too), and
`session_report.py` lists it as "not attempted". `--no-look` turns the check off. For a turned tile the jaws also aim up to 2.3 mm to one side (`TURNED_ASIDE_M`; a tile lying
as laid is aimed at as before). A back is aimed at where this check has it, as in `play_face_down.py`; a face, or a back it can't read, where the scan has it.
If the scan missed the tile (`--face-down`), the arm goes where this check has it, up to 16 mm from the spot's saved place, and it says so. After a return it looks the same way for a back the scan doesn't show near its home, before the landing is judged.

The jaws never open again once they close. If they close on nothing, or it can't get low enough to close, it says so, lifts and the
attempt ends. On the arm a `--layout` has to be `even-hand14-fwd`: where the arm must go for a scanned tile was measured
there, on 2026-12-21 to 26. If the arm or the mat has moved since, run `touch_test.py` first. Every other option but `--twin`, the menu and the keys are
the bench's. The session is `sessions/<time>_scripted/`: it counts as no bench result, and its grasps stay out of the hover and return corrections.

### What the wrist camera would have done: `scripts/wrist_shadow.py`

After each scripted pick, the last wrist picture before the jaws went down is measured: how far the tile sat along and across the jaws from where straight, held picks had it, and how crooked it lay.
It's only a log (`wrist_shadow.json` in the attempt's folder); it's worked out once the pick is over, and nothing moves by it. The run prints a line when it would have turned the jaws (over 8 degrees) or
moved them (over 5 mm). Face-down tiles flat on the mat only: a tile in a stack, face up, touching another or lying sideways reads "can't tell",
and one more than about 25 degrees crooked gives only its turn ("?" for its place).

```
python scripts/wrist_shadow.py                                 # the latest scripted session
python scripts/wrist_shadow.py sessions/20261227_2*_scripted   # several, added up; older sessions are worked out from their videos
python scripts/wrist_shadow.py --again sessions/<folder>       # work it out again, whatever was logged
```

It prints each pick beside how it went (held, missed, by hand after a takeover, your high and low grip marks), then how many it would have acted on. Along: + is further out than the jaws; across: + toward the moving jaw;
crooked: + is anticlockwise of the jaws.

## Checking what the scans said moved: `scripts/bump_report.py`

Goes through a bench session's pickups and returns, for you to say which tiles really moved. `bench.py --unattended`
writes the page as it ends; any bench session with scans works.

```
python scripts/bump_report.py                       # the latest bench session, opens in your browser
python scripts/bump_report.py sessions/<folder>
python scripts/bump_report.py --no-serve            # only write <session>/bump_report.html (buttons won't save)
```

| Option | What it does |
|---|---|
| `--no-serve` | write the page and stop. Opened as a file it's readable, but its buttons can't save |
| `--port N` | port for the page, on this machine only (default: any free one) |

Each pickup and return is a card: the mat before and after, cropped around the tile the arm handled, and the same two
frames flipping back and forth with nothing drawn on them, which is the easiest way to see a small shift. Below it, a row
per neighbouring tile with what the scans said and **Moved** / **Didn't move**. Cards where the scans saw a change are
open; quiet ones are closed, so open one if you think the scans missed something (under 5mm doesn't count as a change).

Clicks save straight away, and the latest click on a tile stands. A verdict is a `scan_verdict` line in the session's
`events.jsonl`, and `session_report.py`, the scorecard and `status.py` follow it: **Didn't move** turns a bump into a
glitch, and **Moved** on a neighbour the scans said nothing about makes it a knock. Until you check them, self-reported
bumps count as knocks.

## Which tiles get misread: `scripts/name_report.py`

```
python scripts/name_report.py                    # every tile, per detector and surface, worst first
python scripts/name_report.py --by lighting      # also split by lighting (or spot, or session; repeatable)
python scripts/name_report.py --tile 8C --list   # one tile, and each placement behind it
python scripts/name_report.py --since 20261103   # sessions from that date (name prefix) on
python scripts/name_report.py --json out.json    # the same rows and placements, as a file
python scripts/name_report.py --sim              # include simulated sessions (left out by default)
python scripts/name_report.py --sessions-dir ../other/sessions   # another checkout's sessions
```

A *placement* is one physical tile at one place, until a person or a knock changes that. The report scores every read of
it against what a person said was there: bench attempts and hovers (at a spot or not) and `wrist_capture.py` tiles, the
last as "read once" since one scan can't vote. Exam sessions are never read. Its sample size is placements and sessions, not scans. A placement ends up
**accepted wrong** (the votes cleared their bar for a wrong name, so the robot would act without asking), **asks**, or
accepted right.

| Band | Meaning (thresholds are first guesses) |
|---|---|
| severe | a wrong name was accepted without asking |
| costly | a person is asked on 25%+ of placements |
| flaky | votes right, but 10%+ of scans wrong or unnamed |
| fine | none of those, over 5+ placements and 3+ sessions |
| not enough data | anything else; names with no placement at all are listed under the table |

"(up to)" is the highest accepted-wrong rate the placements so far can't rule out (95%). The truth comes from your check of
the mat before trials, your answers during a hand, and `wrist_review.py`, whose verdicts overrule the others (the report
counts how often). The first lines also show what play's extra checks would have done (`identity.doubt`); the bands stay on
the votes alone. Older sessions have only reviewed photos, and their votes are replayed over the whole placement, so they
say less than a played hand will. `status.py` prints the worst tiles and `session_report.py` the session's. Run it from
the main checkout. What's collected and why: `docs/name_data.md`.

## Grip position: `scripts/grip_report.py`

```
python scripts/grip_report.py                                   # the band against your blind marks
python scripts/grip_report.py sessions/20261129_100338_bench    # every pickup of a bench session
```

Measures, from the last wrist frame of each pickup, where the held tile sat between the jaws (`mahjong/held_tile.py`):
**low** (toward the robot), **fine** or **high**, by spot and policy. No arm and no cameras; the first run downloads a 39MB
segmentation model to `assets/mobile_sam.pt` and a GPU makes it quick. Run it from the main checkout, where the sessions are.

The rows called fine are in `data/grip_reward.json`, set on three blind marking sheets (`data/grip_labels.jsonl`) with one
rule: where a blind low or high on a bench pickup isn't what you keyed at the bench, the bench wins. On those marks, 10 of 30
low or high grips fall inside the band (242-285; 9 of them demo frames, which have no bench keys) and 15 of 117 other grips
fall outside it. Against the blind marks alone it would let 48 of 75 through.
Below the table it prints the reward reinforcement learning would have given those pickups (`mahjong/rl_reward.py`): 1 only
for a held, fine grip with nothing disturbed. Bumps come mostly from your `b` and `p` keys: the scans miss light touches.

**Face down only** (face up has no band yet), and it says nothing about shallow grips. A camera or jaw that moves shifts the
numbers: if a whole session reads low or high, check that before believing it.

## Reading results: `scripts/session_report.py`

```
python scripts/session_report.py                                 # the latest session
python scripts/session_report.py sessions/20261024_101500_bench  # a specific one
python scripts/session_report.py --all                           # every bench session side by side, with its setup
```

Shows the setup, success per tile and policy, stalls, clearances, ACT seconds, the scorecard (clean attempts,
and a ship / revert / extend verdict when the session paired two policies: `docs/scorecard.md`), interventions
(rescues per 10 attempts, unassisted vs. assisted successes) and saves a contact sheet (one image row per attempt).
Bench sessions also get close height: how high the tip was as the jaws closed, per policy and spot. Under 10mm
picked 127/130 and 20mm or more 3/25 (`docs/retrospectives/2026-11-03_eval_validity.md`); since then, under 13mm 92-96%
and 13-16mm 66%, hence the 13mm+ column (`docs/retrospectives/2026-11-17_scorecard_refresh.md`). It explains a run; it
doesn't decide one or rank policies. Above it, **misses** says how each ended: jaws shut on nothing (commanded shut and closed to the command, no hold),
ran to the 16s cap, closed under 10mm or 13mm+, never closed. When most of a policy's misses and picks both closed low it says close height doesn't
explain them (`20261123_085733_bench`: 10 of 10 misses closed at 1-6mm on nothing, as did 40 of 46 picks under 10mm). A session named in `data/void_sessions.json` says VOIDED at the top and in `--all`,
and counts for nothing in `status.py` or the checks.

A played hand (face up or face down) stopped partway by something that isn't the robot's doing (a power cut, a script's crash,
you called away) is voided with `python scripts/status.py --void <session folder> --why "what stopped it"`, which writes that
file: commit it and merge it yourself. The face-down tally lists the hand as voided and counts neither for nor against it (if a
later `--resume` carried it on, any help you gave in the voided part still counts against that hand's grade). It
refuses a hand that ran to its end, one that only lacks its end check (face down: `--end-check`; face up has no late end
check, so it stays as it is), and one with a wrong tile name or a photo marked wrong; a wrong name found in a voided
face-down hand's photos later is still a silent error.
Layout sessions also get **where to record more**: per spot, the misses, the keys you pressed (pushed, bumped, low,
high, shallow) and knocks the scans found, closes 20mm or more up, and the wrist camera there (attempts it voided and
reran, or a pickup it stopped). Then a list of the spots with trouble, most first, each saying whether the camera
played a part, which is where to point the next demonstrations or DAgger takeovers.
For a played hand, face up (`play.py`) or face down (`play_face_down.py`), it adds the result, the grade, the hand and the tile
it won on, whether the win is verified (below), what you were asked and the turn times; `--all` ends with one line per hand,
both kinds.

A win is **verified** when a person vouched for all 14 tiles: the end check covers the hand, and after a win the drawn tile on
the drop zone (`ZONE=NAME`); a face-down hand that won before the end check covered the drop zone needs that tile's photos
reviewed (`python scripts/base_cam_review.py --play`). **Not verified yet** names what's missing; **not a win** means the
names a person gave don't make one.

## A game's video: `scripts/game_video.py`

A video of a played hand, face up or face down, to show it (no arm). The desk from above as the hand goes, each pickup's gripper
clip (`wrist.mp4`) cut in where it happened, and on every frame the session and the clock; the turn (what was drawn, with the
reader's confidence when no person checked it, and what it's discarding); the hand and the discards as they stand; and the counts
so far: pickups held, turns played, questions answered, and hands-on (rescues and resets, the session report's classes). It
opens with the session and policy and ends with the result, the winning hand split into its sets, the grade, the totals and
whether the win is verified (as the session report says it), so every video traces back to one session.

A face-down hand also shows what the base camera saw, so a viewer can check a read rather than trust it: after the gripper clip
of every tile held up to it (the 13 read registering the hand, then each draw) and before the next clip, that tile's hold-up
photos for 2.5s with the name the hand went on (the reader's and
its confidence, or a person's), and before the ending, the 13 and the winning draw (outlined) as the base camera saw them,
grouped into the sets they win with. The photos are cut down to each pose's tile box, the square the reader reads, so the room
stays out of them. `--style story` only; `--clip-every` doesn't thin them.

```
python scripts/game_video.py                                              # the latest play session
python scripts/game_video.py sessions/20261104_183142_play --crop mat     # a square of the tiles and the arm
python scripts/game_video.py latest --style timelapse --clip-every 4      # the desk only; or every 4th pickup for a shorter one
```

The desk comes from `desk.mp4` when the hand was played with `--record-desk` (the arm seen moving), else from the first frame of each
scan, where the arm is always at rest: the board changes and the arm doesn't. Faces are blurred on every desk frame (`privacy.py`)
and `--crop mat` cuts it to a square around the tiles down to the arm, which leaves most of the room out. The blur lowers the
chance of a face; watch the video through before posting it. Written to `<session>/video/game_<style>.mp4` (H.264 through
`ffmpeg`), or `--out`. Options: `--fps` (desk frames a second: 8 from scans, 30 from a desk video), `--clip-speed` (4).

## Autonomous play: `scripts/play.py`

The robot plays one closed hand (no calls, no flowers). Your only job is to put each drawn tile on the
drop zone and press Enter. Why it works the way it does, and the targets it's measured against:
`docs/autonomy_plan.md`.

```
python scripts/play.py --layout even-hand13-fwd             # play a hand
python scripts/play.py --layout even-hand13-fwd --teach-zone    # move the drop zone: read the marker for its new position
python scripts/play.py --layout even-hand13-fwd --resume        # carry on the latest play session's hand
python scripts/play.py --sim                           # no hardware: a fixed hand that wins in 3 draws
```

Before the first hand:
1. **The hand slots**: `even-hand13-fwd` (`even-hand13` before the arm was moved forward on 2026-12-10), 13 spots in two rows (13 in one row don't fit the reach), part of the standard
   setup (`data/standard_setup.json`).
2. **The test layout** `even-hand14-fwd`: the same 13 slots plus one spot where the drawn tile will go (S7, at
   (0.152, −0.011), the middle of the far row, where picks are most reliable). Check it with `bench.py --layout even-hand14-fwd --trials 2`, a tile on
   every spot: pickups and returns at every slot *and* at the drop zone.
3. **The drop zone**: lay ArUco marker 3 (DICT_6X6_250, as in MahjongBot) flat on the mat, uncovered, on
   even-hand14-fwd's extra spot. The first run finds it and saves its position (`data/drop_zone.json`, tied to the
   RealSense calibration). Every hand after that uses the saved position and never reads the marker, so you can move it or
   take it off the mat; the window outlines the zone, and the startup line gives its position. Only `--teach-zone` reads
   the marker again (a recalibrated RealSense asks for it too).
4. **The discard pose**: `bench.py`, `teach-discard`, over the container.

Play reaches the drop zone only once a hand is under way, so it won't start a hand (on the arm) until it's
checked: even-hand14-fwd must still hold all of even-hand13-fwd's slots, have a spot within 25mm of the taught zone, and bench
sessions must have picked up and returned a tile there, and carried at least 2 from there to a slot
(`bench.py --layout even-hand14-fwd --trials 2 --carry S7,S1`) landing a median of 12mm or less from home. Only benches on
that layout count: one from before the arm moved was at another place on the mat. If not, it prints the commands that fix it
(e.g. `layout.py --name even-hand14-fwd --remove S7` then `--add S7 X Y` at the zone, then the bench walk) and
stops. `--skip-zone-test` plays anyway, logged. `status.py` shows the same check.

Each turn waits for a tile on the drop zone: after you press Enter, a scan has to see one within 25mm of the zone, or it asks again
and says where the zone is. A tile it can only box, not name, counts as there, and it asks you the name.

A hand: it reads the 13 tiles (asking about any it isn't sure of), then **shows you the whole hand to check against the table**:
Enter if it's right, or the wrong ones as `S9=5C`. It won't ask for a drawn tile until you've done this (`--resume` asks too, if
the hand never had it), and the draw prompt takes `S9=5C` as well, for a tile you spot later. Then each turn it reads the drawn tile,
checks the table still matches its hand, chooses the discard (lowest shanten, then the most improving
tiles still left, then kinds), drops it in the container, and if it came from the hand moves the drawn
tile into the slot it left, aimed so it lands on the slot's home. Each turn the terminal and the window say what it's after:
the tiles that win once it's ready, else how far from ready it is and which draws get it closer, with the copies of each still
left (4 minus its hand and its discards; there are no other players' tiles to count). Type `end` at the draw prompt when the
wall is empty. At the end you check its hand against the table and its discards (`D1`, `D2`...) against the
container: Enter if it's right, or the wrong slots
as `H3=5D`.

It asks rather than guess: a name the votes over the scans aren't clearly for, a read of 7C, 4B, 3C, EW, 6C, 5C, 2C or 9C (names
other tiles get misread as: `identity.ALWAYS_ASK_READS`, a stopgap, `docs/name_data.md`), a read under 0.80 confidence, a slot
that reads differently from the hand, a fifth copy of a tile, a pickup that failed 3 times (you move the tile). Each
question is logged, and the hand is graded **clean** (nothing asked; pressing Enter at the hand check doesn't count, correcting
a tile there does), **attended** (questions only), **rescued** (you touched something) or **silent error** (the end check found a
tile it had wrong).

Your word on a tile holds: once you've named it, or pressed Enter at the hand check, later scans that read it differently are ignored
(and logged) until the tile moves more than 5mm. Then you're asked once, after the wrist camera's look, and your answer holds from
there. The tile's word ends when it leaves the slot. The wrist camera disagreeing at a pickup still asks about a tile you only passed
with Enter, since that's a new read. `--resume` starts without these words, so a tile that reads differently is asked about once again.

A read on that list gets the wrist camera's look first: the arm hovers over the tile before you're asked. While registering the
hand, if the camera agrees you aren't asked about that tile (you still check it with the rest of the hand); if it disagrees you
are, with both reads. A drawn tile on the list is always asked about, since no hand check follows it. Any question about a drawn
tile gets the look first, whatever made it uncertain (split votes, a low-confidence read, the list), with the camera's read in the
question or a note that it got none. A camera found lost at a read is reopened and read again.

A window shows what each question is about: the mat zoomed in on the tiles, every slot labelled with the robot's name for it, and
the wrist camera's view beside the tile in question once the arm has looked. When you're reviewing names (the hand check, a name
question, a slot that doesn't match, a fifth copy), the tiles to look at stand out from a dimmed mat, thick orange (thick yellow:
the one being asked about now). Each is labelled with what it might be (`S9 5C or 9C`: the robot has 5C, it could be 9C) and listed
under the picture with every other name and why. At the hand check that means another name in the votes (5% or more), a read on the
list above, a read under 0.80, or the wrist camera disagreeing; you still check all 13, and the marks ask nothing and don't affect
the grade. While the arm is over the mat the picture is the latest scan's, taken at rest and marked `[mat from before the arm moved]`,
so the arm never covers the tiles, and each look saves it beside the wrist photo (`overview_before.jpg`). You answer in the terminal, so click back on it if the window takes the keyboard. `--no-view` turns it off.

Before each pickup, at the hover, the wrist camera reads the tile too (`assets/name_check.pt`). If it agrees nothing changes. If
it disagrees you're asked, with the arm waiting over the tile, and if your answer changes the name of the tile about to be
discarded, the discard is chosen again and the arm goes straight to it. It never names a tile on its own.

A tile the policy picked up goes straight from there to the container or the slot, without a trip to rest. Everything else goes back
to rest first, a look with the wrist camera included, so the RealSense has a clear view whenever it needs one, and the scan after a
tile is set down answers for its pickup too. A miss, or a key you pressed during the pickup, goes to rest and scans at once. `--via-rest`
goes to rest and scans after every pickup too, as the bench does.

Every step is checkpointed: after Ctrl-C or a stop, `--resume` carries on (it refuses while the arm
holds a tile).

| Option | What it does |
|---|---|
| `--layout NAME` | **required** (except `--sim`): the 13 hand slots |
| `--policy ID` | policy from `data/policies.json` (default: the registry's default), or `scripted_pick`: [the pick with no learning](#the-scripted-pick-on-the-arm-scriptsrun_scriptedpy), with `--layout even-hand13-fwd` only (`--no-look`: go by the layout's angles) |
| `--teach-zone` | move the drop zone: read the marker for its new position, which later hands carry over; it must be uncovered |
| `--resume [FOLDER]` | carry on a play session's hand (default: the latest) |
| `--skip-zone-test` | play even if the bench hasn't picked up and returned a tile on the drop zone (logged) |
| `--no-name-check` | play without the wrist camera's second read |
| `--read-hand` | after registering the hand, hover over all 13 tiles and read each with the wrist camera (a tile never discarded is otherwise never read) |
| `--via-rest` | go to rest and scan after every pickup before setting the tile down, as the bench does (slower) |
| `--no-view` | no window showing what each question is about, or where a tile goes; the terminal only |
| `--record-desk` | keep a slow video of the desk from the RealSense (`desk.mp4`, 2 fps), so a [game's video](#a-games-video-scriptsgame_videopy) shows the arm moving: the scans only see it at rest. Taken between scans, never through the depth filters |
| `--sim` | simulated arm, cameras, mat and policy (no second read) |

## Recording demonstrations: `scripts/record.py`

The arm hovers over a tile, then you take over with the gamepad. `→` starts recording / saves,
`←` discards, `Esc` ends. After a discard it asks *Same tile, same hover again?*: Enter goes
straight back to the same hover (same tile, same jitter offset, no trip to rest), `n` goes to rest and
asks for a tile. Enter means no after "knocked a tile" or "hover was wrong".

A tile still in the jaws when an episode ends (saved, discarded or Esc) is set back down at its home (with `--layout`
its spot, or beside it if neighbours have drifted, and if they leave no room you're asked to straighten them before the hover; else where it was first seen this session, as the bench does: aimed with the return model, so tiles don't walk across
the mat episode after episode), then the arm rests — no putting it back by hand. A RealSense scan then logs
where it landed (a sample for `data/return_corrections.jsonl`); past 25mm from home, or out of the hover's
reach, you're asked to put it back. It's a little off from where it was detected, so a discard doesn't offer
the same hover again. Move tiles to new places now and then (more than 40mm, or they're returned to their
old home): v3 needs spots spread across the mat.

```
python scripts/record.py --dataset Yewy/mahjong_mat_pickup_v3
python scripts/record.py --dataset Yewy/mahjong_mat_pickup_v3 --layout eval_v1 --repeats 2
python scripts/record.py --dataset Yewy/mahjong_mat_eval_v1 --slice new --layout eval_new
python scripts/record.py --dataset Yewy/mahjong_mat_pickup_v3_jitter --hover-jitter-mm 6      # training: random hover offsets
python scripts/record.py --dataset Yewy/mahjong_mat_eval_v1 --slice jitter --layout eval_new --hover-offsets-mm 6x,-6y
python scripts/record.py --dataset Yewy/mahjong_mat_dagger_v20 --policy pickup_mat_cl_v20                 # DAgger corrections
python scripts/record.py --dataset Yewy/mahjong_wall_dagger_v20 --policy pickup_mat_cl_v20 --wall-station L2 --hover-jitter-mm 6   # DAgger on wall picks
python scripts/record.py --dataset Yewy/mahjong_zone_dagger_<v> --policy <ID> --wall-station zone --wall-layers flat --hover-jitter-mm 6   # DAgger at the drop zone, on the policy crude_run.py drove
python scripts/record.py --dataset Yewy/mahjong_facedown_dagger_<v> --policy <ID> --layout even-hand14 --face-down --start-spot S11 --repeats 3 --hover-jitter-mm 6   # DAgger on green-back tiles at layout spots
```

**DAgger (`--policy ID`)**: the policy does the pickup and you correct it where it goes wrong. After
the hover, `→` starts the episode with the policy driving. Press **A** (the rightmost face button) and
the policy stops and you have the arm, from where the policy last put it, with the gripper
held. Sticks and other buttons do nothing until then, and an A held before `→` doesn't count. The wrist
window shows `POLICY drives` or `YOU`. Finish the pickup, then `→` saves as usual. Every frame is recorded. Training
(`make_policy.py --add`) keeps only your frames, from the takeover on. An episode where you never took
over is saved, but it isn't trained on. Take over as soon as you see the mistake coming (heading low,
about to drag the table or bump a neighbour), not after it. The policy's own hover (offset, clearance,
gripper) replaces `--hover-*`. Each takeover is logged as a rescue, and `session_report.py` lists them
with when you took over. Use a dataset of their own, never an eval slice.

### Taking over mid-pickup (`--dagger-dataset`)

`bench.py`, `base_cam_collect.py`, `wall_test.py` and `crude_run.py` take `--dagger-dataset REPO`. It does the same as `record.py --policy` at
the moment a pickup goes wrong, without setting the failure up again in `record.py`. The gamepad connects with the arm. During any pickup
the policy drives as usual. When you see it going wrong, press **A** (the rightmost face button). The policy stops and you have the arm from where it last
put it, with the gripper held. Show the recovery and finish the pickup.

- **A again** ends it and saves it. It also ends by itself once the tile is held and lifted for 1.5s, as a policy's pickup does, or after 30s.
- **Esc** throws the recovery away. A camera dropout during the recovery throws it away too, because its frames have a gap.

Then the script carries on as it would after the policy's pickup: bench returns the tile home, and base_cam_collect shows it to the camera. Writing the
episode takes a few seconds after the pickup. A pickup nobody took over isn't saved, and the loop runs as fast as it does without the option.

The episode is the whole attempt from the hover, in `record.py`'s format: the `episode_log.jsonl` row has `policy`, `takeover_frame`, the hover, the
spot and the session. `make_policy.py --add REPO` trains only on your frames, from the takeover on. One dataset holds one hover, so the scripts refuse a dataset
recorded from another hover, and `bench.py --policy a,b` refuses policies whose hovers differ. Name the dataset after the policy that drove, as for
`record.py --policy`.

Each takeover is logged as a `takeover` rescue on its attempt, so the attempt isn't clean (`docs/scorecard.md`). `wall_test.py` won't take `c` for one.
The attempt's `grasp_clearance_m` is still the policy's own close, so close-height reports judge the policy. The return aims from where your jaws closed.
A takeover's grasp saves no hover sample. With `--sim` the option does nothing, because there's no gamepad.

### Turned hovers (`--turn-hover`)

The hover normally holds the jaws at one fixed angle, about 8° clockwise of the tiles on `even-hand14-fwd` and at `L2`. `record.py --turn-hover` lines them up with the tile first:

```
python scripts/record.py --dataset Yewy/<new_name> --layout even-hand14-fwd --face-down --hover-gripper 27.2 --turn-hover
```

- **It needs a new dataset.** Actions are saved as changes from the hover, so turned and unturned episodes can't be mixed: `record.py` refuses to add one to the other, and `make_policy.py` refuses to train on both.
- **A policy trained on it hovers turned by itself.** `make_policy.py` writes `turned` into its hover in `data/policies.json`, and `bench.py`, `play.py`, `wall_test.py`, `crude_run.py` and `record.py --policy` follow it, with no option. `bench.py` then needs `--layout`, for the tiles' angle.
- **Corrections of an unturned policy (v18, v13) stay unturned**: `--turn-hover` can't be used with `--policy`. Keep rolling the wrist there.
- A layout with a spot turned more than 15° (`eval_tilt`) is refused, and so is a tile lying on no spot of the layout: the hover can't line up there.
- Eval sets recorded from the other kind of hover are left out of `offline_eval.py` and `make_policy.py`'s scores, which say so. All of them are unturned so far, so a turned policy is screened on the bench only.

**Wall picks (`--wall-station ID`)**: aims at that station of the layout `wall-stations-fwd` (`L2`; `--wall-layout wall-stations` for the stations from before the arm moved) instead of a tile the detector found, because it can't see green backs. Before each episode the terminal says what to lay, with a side view, and
waits for Enter. The layers in `--wall-layers` are taken in turn, and a discarded episode tries the same layer again. The hovers are `wall_test.py`'s: a top tile's is one tile higher and `--wall-top-back-mm` nearer the robot, and a bottom tile's is the policy's own. A
tile still held afterwards goes in the discard container, which needs a discard pose. For DAgger, take over before the jaws close and bring them down so they close low on the tile and centred along it: a grip near the top edge lets the tile swing round in the jaws.

**Face-down spots (`--layout NAME --face-down`)**: any spot of a layout with the tiles green side up, e.g. the hand's right end with `--layout even-hand14 --face-down --start-spot S11 --repeats 3`. The detector can't see a green back, so each episode names the spot, waits for Enter (`s` skips the spot, `q` quits) and aims at the spot's saved position; `--hover-jitter-mm` stands in for where a real tile sits. Lay the layout's other tiles green side up as they'd be. A held tile goes in the discard container afterwards: a scan can't check where a returned green back landed. Each log row has `face_down`.

**The drop zone (`--wall-station zone --wall-layers flat`)**: the same, aimed at the drop zone, for the tile `crude_run.py` sets there and picks up
again. Lay the crude run's hand green side up first (S7 stays empty: the zone is there), then one green-back tile on the zone each episode; the
hover jitter stands in for where the arm's own set-down leaves it.

| Option | What it does |
|---|---|
| `--dataset REPO` | **required**. A new name for a new hover; never append to a dataset recorded from a different hover. (One eval set holds all its slices: each episode's row logs its slice, layout and offset) |
| `--task TEXT` | task string stored with the episodes |
| `--episodes N` | stop after N saved episodes (default 200) |
| `--slice` | `train` (default), or an eval-only set: `familiar`, `new`, `dim`, `tilt`, `jitter`. Eval sets are never trained on |
| `--hover-jitter-mm R` | move each episode's hover by a random offset within R mm (training data: the policy has to steer to the tile). An episode keeps its offset through re-hovers and discards |
| `--jitter-zero-fraction F`, `--jitter-seed N` | with `--hover-jitter-mm`: share of episodes left at the clean hover (default 0.2); random seed |
| `--hover-offsets-mm LIST` | cycle fixed offsets instead (not with `--hover-jitter-mm`), e.g. `6x,-6y` — for the `jitter` eval slice, so it can be recorded again identically |
| `--layout NAME` | guides you to place each tile on a taught spot (outline turns green when it's right) |
| `--repeats N` | with `--layout`: episodes per spot (default 2) |
| `--start-spot ID` | with `--layout`: start at this spot |
| `--face-down` | with `--layout`: tiles lie green side up, so each episode aims at the spot's saved position instead of a detected tile; a tile still held afterwards goes in the discard container (see below) |
| `--hover-gripper PCT` | gripper opening at the hover (default 90%). A narrower start skips the slow narrowing: v2n's trimmed episodes start at 27.2, so record at that to compare with v2n. Changing it means a new dataset |
| `--hover-offset-mm`, `--clearance-mm` | the pincer tip is commanded this far above the grasp point (default 45), then settled until it measures this far (default 40) |
| `--turn-hover` | with `--layout` or `--wall-station`: turn the jaws at the hover to how the spot's tile lies (about 8° on the `-fwd` layouts), so you don't roll the wrist by hand. Off by default. See [Turned hovers](#turned-hovers---turn-hover) |
| `--no-correction` | hover over the raw detection |
| `--no-view` | no wrist camera window, and no window for laying green-back tiles or putting one back (the terminal asks). `--layout`'s placing window for face-up tiles always opens |
| `--no-return` | don't set a held tile back down: it's released at rest, as before |
| `--policy ID` | DAgger: this registered policy drives from its own hover until you press A on the gamepad (see above) |
| `--wall-station ID` | record wall picks at this station of `--wall-layout` (see above), or `zone` for the drop zone's saved position (`data/drop_zone.json`); not with `--layout` |
| `--wall-layout NAME` | the layout holding the wall's station (default `wall-stations-fwd`; `wall-stations` has `F`, `L`, `F2`, `L2` from before the arm moved) |
| `--wall-layers LIST` | with `--wall-station`: `top`, `bottom` and `flat` (one tile on its own, as on the zone), taken in turn (default `top,bottom`); repeat one for more of it, e.g. `top,top,bottom` |
| `--wall-top-back-mm N` | with `--wall-station`: a top tile's hover starts this much nearer the robot (default 0 since 2026-12-27; 10 was for v8 at F) |
| `--stick-commit-s S` | a gamepad stick moves the arm only once held that long (default 0.1), so flicks don't. The right stick moves height *or* wrist roll: whichever moves first, until it's back at centre |
| `--deadzone F` | stick deadzone, fraction of its travel (default 0.35, as collect_corrections: a thumb resting past XLeRobot's 0.15 pulled the arm 87mm). The wrist window's bottom line shows what the sticks read (red while they move the arm), and a stick off centre when you take over is said in the terminal. Lower it if gentle pushes don't register |
| `--left-stick-max-mm-s F` | the jaws' speed at a full push of the left stick (pan, reach), with lighter pushes scaled down from it, so it can't jump to a fast move just past the deadzone (default 30, 0 for no cap). The right stick's height is capped at 50 mm/s the same way, so `+` past 0.5x changes little. The L/R tilt buttons and wrist roll aren't capped. The window's line then shows the scaled stick: a full push reads below 1, its raw value in brackets |
| `--device PATH` | gamepad device path (default: the first gamepad found) |

## Reviewing a dataset: `scripts/quality_report.py`

Ranks episodes by hesitation / jerky motion, so you can drop the worst before training. Then the
pickup phases per slice: gripper narrowing, wait at the hover, approach to the close (with its pauses,
reversals and detour: path over the straight line), time after the close, and wobble. Wobble has been
~0.3 mm in every recording: what looks jittery is stop-go corrections, not noise a filter would remove.

With no `--dataset`, it lists every dropped episode in every dataset, with the reason (held-out eval episodes
are left out of training too, but aren't drops: they're in `data/eval_split.json`).

```
python scripts/quality_report.py                                                     # all dropped episodes, and why
python scripts/quality_report.py --dataset Yewy/mahjong_mat_pickup_v3
python scripts/quality_report.py --dataset Yewy/mahjong_mat_pickup_v3 --episode 37   # when each reversal happened
python scripts/quality_report.py --dataset Yewy/mahjong_mat_eval_v1 --phases          # phases per episode
python scripts/quality_report.py --dataset Yewy/mahjong_mat_eval_v1 --against Yewy/mahjong_mat_pickup_lekiwi_cl_hover
python scripts/quality_report.py --dataset Yewy/mahjong_mat_pickup_jitter_v3 --drop 8,39 --reason "searching"
python scripts/quality_report.py --dataset mahjong_surfaces_standard_mat_eval_v1 --clean Yewy/mahjong_surfaces_standard_mat_eval_v1_clean
python scripts/quality_report.py --grip-reach --recipe pickup_mat_cl_v13 --calibration   # demos that gripped short
python scripts/quality_report.py --turned --recipe pickup_mat_cl_v16      # tiles turned on purpose, and where each video starts
```

**Tiles turned on purpose are marked, from the wrist roll at the close** (face-down backs have no detected angle):
`sideways` when it rolled 60° or more, `turned` from 20° to 60°. A quarter turn takes longer and closes elsewhere, so
a sideways episode is never flagged in the ranking (it's listed apart), is left out of the median the scores are measured
against, has its own line in the phases, and isn't judged by `--grip-reach` (its basis reads `sideways`). A `turned`
one is only marked: the 20-60° rolls in the older sets go both ways and haven't been checked by eye. Training is
unchanged: they stay in the mix. `--turned` lists them per dataset, and `--phases` gives every episode's video file and
start time. The files are under the dataset's folder in `~/.cache/huggingface/lerobot/`, with several episodes back to back
in each. To watch one episode with its joint plots: `lerobot-dataset-viz --repo-id REPO --episode-index N`.

`--drop EPS` leaves reviewed episodes out of training without deleting them: they're listed in
`data/dropped_episodes.json` (with `--reason`), marked `x` in the table, and `make_policy.py` skips them.
The recording keeps its episode numbers, so you can go on recording into it.
`--fix-gripper EPS` is for an episode whose only fault is a gripper command that stopped short of 0 on
the tile: `make_policy.py` builds it with the command carried on to 0 at the rate it was closing
(`data/episode_fixes.json`). The jaws had already stalled on the tile, so the frames still match.

`--clean REPO` writes a copy under a new name with every stop in the commands cut to one frame (the build's idle
trim leaves about half of a stop-go demo's still frames) and dropped episodes left out; each row of its episode log
names its source episode. The recording isn't changed. A move backwards stays: cutting it would make the arm jump.
A cleaned eval set runs faster than the demos a policy trained on, so read its `arm_mae` and `grasp_mm`, not its timing:
on `mahjong_surfaces_standard_mat_eval_v1` the descent lag went from 14 to 29 steps and the close error from 0.34s to
0.76s for v6 with its arm error barely moved, past gates calibrated on the standard trim.

`--against REPO` compares each spot's hover→grasp move with the other recording's at the same place
(within 15 mm), counting only demos that steered. A demo lowered straight down only says the tile was
close enough for the jaws (a third of v2's were). Shifts beyond ~6 mm in one direction at most spots
are worth a `collect_corrections.py` check; a few spots differing is as likely to be how the demos were done.

`--grip-reach` finds demos whose jaws closed short of the tile's middle, toward the robot: what `d` ("gripped low") marks
on the bench. It takes where the close landed in x, less the tile's detected x, and compares it with what the bench
attempts the owner didn't mark low did at that position (face up, sessions since 11-18 with at least one `d`, lone-tile
runs left out). An episode 4 mm or more short is proposed. For an episode whose log has only the spot's saved
position (v8 to v10 face down, `spot-only`), the cutoff is 6 mm. A tile with no bench attempts near it (`outside`)
isn't judged. A DAgger episode is measured from the takeover on. Held-out episodes, eval slices and earlier drops are
never proposed. The report lists the proposed episodes and their close heights, warns when a spot would be left with
under 3 episodes or lose over a third, and prints the `--drop` command for each dataset. Look at each one's close in
the wrist video before running it. `--recipe POLICY` checks every dataset that policy trained on instead of `--dataset`.
`--calibration` shows each cutoff's trade-off on the bench attempts: on 2026-11-23, 4 mm caught 68% of the marked-low
ones and flagged 16% of the unmarked. It reads the bench sessions, so run it from the main checkout or pass
`--sessions DIR`.

Options: `--worst N` (rows shown, default 15), `--flag SCORE` (threshold, default 4), `--csv PATH` (save the table),
`--phases`, `--against REPO`, `--drop EPS --reason TEXT`, `--fix-gripper EPS --reason TEXT`, `--clean REPO`,
`--grip-reach`, `--recipe POLICY`, `--calibration`, `--sessions DIR`.

## Demos as reinforcement-learning actions: `scripts/rl_data_report.py`

```
python scripts/rl_data_report.py --recipe pickup_mat_cl_v13              # every dataset that policy trained on
python scripts/rl_data_report.py --dataset Yewy/mahjong_facedown_dagger_v11
```

The HIL-SERL policy being built (`docs/code_map.md`, `mahjong/rl_actions.py`) acts in steps of the jaw tip (x, y, z), the
wrist's roll and the jaw opening at 10 Hz, holding the wrist's pitch. This says how well recorded demos convert: how many steps
are cut to the step limit, how far a replay ends from the demo, and how far the replayed jaws are from the demo's as they
close, with the wrist held or freed. It reads the local datasets only: no arm, nothing written. On v13's data (2026-11-30, 350
episodes): 0.5% of steps cut, and as the jaws close, x/y/z alone is within 3mm and 5° on 56% of episodes, with roll added
(what the policy uses) on 96%.

## The reinforcement learner's starting data: `scripts/rl_prior.py`

```
python scripts/rl_prior.py --name Yewy/mahjong_rl_prior_v4 --dry-run     # what would be kept
python scripts/rl_prior.py --name Yewy/mahjong_rl_prior_v4               # write it, and the learner's config
```

Keeps the face-down demos (of `--recipe`, v17's by default, which holds every face-down recording, or one `--dataset`) whose
grip the held-tile measure calls fine and whose close the new actions can reproduce (a tile lying sideways can't be), converts
them into what the RL environment sees and does, and gives each a reward of 1 at its end. Writes a local dataset under
`--name` (never appended to, never uploaded), `<name>_heldout` beside it, and `outputs/rl/<name>.json`, the config for the
learner (`--device` for its device).

- **Idle steps are left out**, by the rule the ACT datasets use (nothing moves within a quarter of a second either side):
  still steps teach waiting. Before 2026-12, 69% of the steps barely moved, and the policy warmed on them hovered on the arm.
- **One demo in ten is held out** (always the same ones), for the learner's check: demos the policy never trains on.
- **The image model is LeRobot's pretrained ResNet-10** (`lerobot/resnet10`), not one trained from scratch on these demos.
  It needs `transformers` in LeRobot's pinned range (`pip install 'transformers>=5.4.0,<5.6.0'` in the lerobot
  environment; installed on this machine 2026-11-30). It runs code from the model's page, so it's pinned to the revision
  whose code was read, checked by hash before it runs (`mahjong/rl_prior.py`). `--no-pretrained` trains one from scratch.

Built 2026-11-30 (`mahjong_rl_prior_v4`): 235 demos, 9516 steps (16,682 before the idle steps went), 33 held out; at the
priority spots S1 12, S2 15, S3 12, S6 8, S8 15, S10 10.

## The residual learner's starting data: `scripts/rl_residual_prior.py`

For RL that corrects ACT instead of replacing it (`mahjong/rl_residual.py`). Run it from the main checkout: it reads `sessions/`.

```
python scripts/rl_residual_prior.py --name Yewy/mahjong_rl_residual_prior_v1 --dry-run     # the report only
python scripts/rl_residual_prior.py --name Yewy/mahjong_rl_residual_prior_v1               # write it, and the config
```

Takes the base policy's own bench attempts (`--policy`, the registry's default if left out): face down, at the problem spots
(`--spots`, S1, S2, S3, S6, S8, S10 by default), from every `sessions/*_bench` (or `--sessions` named). Each becomes the steps
the residual environment would have recorded with the correction at zero: what it saw, ACT's command at each step, and the
**graded** reward at the end: 1 for a grip in the band, falling to 0 over 20 pixels of far edge outside it, and 0 for a miss, a
bump or a push (`rl_reward.graded`).

- **It teaches the critics, not the corrections.** Every action in it is "no correction", so it shows which of ACT's
  situations end well, not which corrections help. Those come from the arm and from nudges.
- **Left out:** attempts someone took over, attempts hovered off on purpose (`--hover-perturb-mm`), attempts from before the bench logged the hover's sag (the commanded hover isn't
  in the trace without it), and anything the reward can't judge.
- **One in ten is held out**, for the learner's check.
- **The report** gives each spot's attempts and rewards, and how often the residual's guards would have cut ACT's own
  commands with the correction at zero (a check that the wrapper leaves ACT alone).

Writes a local dataset under `--name`, `<name>_heldout` beside it, `outputs/rl/<name>.json` (the learner's config: 18 numbers of
state, 4 corrections) and `outputs/rl/<name>.base.json` (the ACT policy the corrections are learned on; a run refuses another).

Dry run, 2026-12-01, v13: 83 attempts (78 + 5 held out), 5,761 steps. Mean reward S1 0.28 (17 attempts), S2 0.61 (15),
S3 0.97 (16), S6 0.70 (12), S8 0.59 (11), S10 0.71 (12). The guards would have cut none of ACT's 18,292 commands. Left out:
3 started off the hover on purpose, 1 not judged.

## Training on the arm: `scripts/rl_train.py`

Two processes, both from the main checkout: the learner (`rl_learner.py`: holds the replay buffers and trains; no arm),
and `rl_train.py` (drives the arm and sends it every attempt). Both need `grpcio` (`pip install 'lerobot[grpcio-dep]'` in the
lerobot environment; installed on this machine 2026-11-30). Build the starting data first (above): its config names the
dataset and where the learner writes.

```
# terminal 1: the learner. Leave it running; wait for "ready" (a new run learns the demos first, about 6 minutes)
python scripts/rl_learner.py --config outputs/rl/mahjong_rl_prior_v4.json
# terminal 2: the arm
python scripts/rl_train.py --config outputs/rl/mahjong_rl_prior_v4.json --rounds 2 --check    # a check-in
python scripts/rl_train.py --config outputs/rl/mahjong_rl_prior_v4.json --rounds 3
python scripts/rl_train.py --config outputs/rl/sim.json --sim       # no hardware; a copy of the config (below), with its own learner
```

**To finish:** let `rl_train.py` end (or Ctrl-C it), then Ctrl-C the learner and wait: it saves before it quits.
**To carry on another day:** the same two commands. Nothing needs deleting.

**Never run `--sim` on the config you train with:** the learner learns the made-up attempts. Copy the config (say to
`outputs/rl/sim.json`), change its `output_dir` (to end in `sim`), and give that copy to both commands.

Two check-ins have run on the arm. `20261130_164824_rl`, before the warm-up: the untrained policy moved erratically, A did
nothing in a check-in then, and it knocked a neighbour at S1. `20261130_205331_rl`, warmed on the v3 data: calmer, but it
never came down (47mm above the table at its lowest) and rose in 4 of 5 attempts; both picks were the person's. Lay a tile green side up on every spot of the layout (`even-hand14`). It starts
like a bench (setup questions, then the session folder, `sessions/<time>_rl`), and each round picks at S1, S6, S2, S8, S3
and S10 in turn.

| You do | When |
|---|---|
| `b` | the arm bumped another tile. **The scans miss light touches, so the learner only hears of a bump through this key** |
| `p` | it pushed or turned the tile it was picking up |
| A on the gamepad | take the arm; A again hands it back. Shut the jaws fully (trigger to 0) to end the attempt. L / R (tilt) are off |
| Esc | stop the attempt: the arm lifts straight up, and it isn't learned from |
| Ctrl-C | stop the session: the arm lifts straight up and goes to rest; the learner keeps what it was sent |

An attempt ends once the jaws have been shut for half a second, or after 16s (30s if you took over). Jaws that stopped
nearly shut on a tile are closed the rest of the way, the arm lifts straight up, goes to rest, scans, scores the attempt
(1 only for a held tile gripped inside `data/grip_reward.json`'s range, with no neighbour within 85mm moved or turned and
no `b` or `p` pressed), sends it, and puts the tile back. **It is still learning:** keep a hand on Esc and A, and
expect to take over often at first. What the script holds it to: no joint further than 4.5° a step, the jaws
3mm above the table, not low over a neighbouring tile, and straight up only once the jaws are narrower than 12. It can
still push the tile it is picking up, and the guard doesn't see the moving jaw.

| Option | |
|---|---|
| `--config PATH` | the learner's config, the same file the learner runs (required) |
| `--rounds N` | times round the spots (default 1) |
| `--spots S1,S6,...` | the spots, in order (default S1,S6,S2,S8,S3,S10) |
| `--layout NAME` | the layout the tiles lie on (default even-hand14) |
| `--check` | a check-in: nothing sent to the learner. A still takes over (logged as a rescue) |
| `--sim` | simulated arm, cameras and perception |
| `--device cpu` | where the arm side runs the policy (default: the config's, cuda) |
| `--gamepad PATH` | the gamepad's evdev path |
| `--no-view` | no wrist camera window |
| `--residual` | the residual policy (below): ACT picks, the RL policy corrects it. Needs the config's `<name>.base.json` |
| `--correction off` | with `--residual`: the wrapper check. ACT alone, in the same wrapper (the guards included); nothing sent |
| `--compare` | with `--residual`: the eval. At each spot, one attempt with the correction off and one with it on, the order swapping each round; nothing sent |
| `--takeover-button CODE` | with `--residual`: the evdev code of the full takeover's button (default 304, the bottom face button) |
| `--force-check` | with `--residual --check` or `--compare`: go on though the offline check of the weights failed |

**A window shows the wrist camera** through each attempt, saying who drives (`--no-view`: none). Keys pressed while it
has focus (`b`, `p`, `x`, Esc) count as in the terminal.

### The residual policy: `--residual`

ACT (the policy the starting data was built from, named in `<config name>.base.json`) picks up exactly as on the bench, and
the RL policy only adds a **correction**: a shift of where ACT is aiming, at most 8mm sideways or along, 5mm in height and
10° of wrist roll (`mahjong/rl_residual.py`). A new run starts with the correction at zero, so at first it *is* ACT. Build
the starting data and config with `scripts/rl_residual_prior.py` (above), start the learner on that config, then:

```
python scripts/rl_train.py --config outputs/rl/mahjong_rl_residual_prior_v1.json --residual --rounds 2 --correction off  # the wrapper check: sends nothing
python scripts/rl_train.py --config outputs/rl/mahjong_rl_residual_prior_v1.json --residual --rounds 3                  # training
python scripts/rl_train.py --config outputs/rl/mahjong_rl_residual_prior_v1.json --residual --rounds 2 --check          # a check-in, once trained
python scripts/rl_train.py --config outputs/rl/mahjong_rl_residual_prior_v1.json --residual --rounds 4 --compare        # the eval
```

| You do | What happens |
|---|---|
| A | **nudge**: ACT keeps driving, and the sticks move the correction instead of the policy. A again hands the correction back, from where you left it |
| left stick, while nudging | up: further out from the base; sideways: the arm's left or right |
| right stick, while nudging | up / down: higher / lower; sideways: the wrist's roll (one or the other, never both) |
| the bottom face button (B) | **full takeover**: you drive, as on the bench. Shut the jaws to end, or press it again to end the attempt there. A rescue |
| `x` | don't learn from this attempt. Works until the arm is back at rest, so you can watch the lift first |
| `b`, `p`, Esc, Ctrl-C | as above |

- **Nudges are slow on purpose**: a full push moves the correction 10mm a second, a tap about 1mm. Nothing happens inside the
  0.35 deadzone, and a stick resting off centre is called out when you press A. Let go and the correction stays where it
  is: push, let go, look, push again.
- **The wrist window shows the correction in numbers**, for example `out +3.0mm  right +0.0mm  up -1.0mm  roll +0deg  (38% of
  the limit)`, and who has it (`ACT + the policy's correction`, `ACT + YOUR nudge`, `YOU drive`).
- **A bad nudge needn't be thrown away**: the policy learns from the score, not by copying you, so a nudge that ends in a low
  or high grip teaches "not that". Press `x` only for an attempt that says nothing (you were testing the stick, say).
- **Once the jaws narrow on a tile the correction freezes**, and every guard above still applies on top of it.
- **While training it explores gently**: the policy's correction wanders by about 1mm (one sigma; the wrist roll about
  0.7 degrees), drifting over about a second and starting each attempt at the policy's own correction. Until 2026-12-01 it
  re-rolled every 0.1s and the arm jerked; if it jerks now, that's a fault to report, not something to steer around.
- **A check-in (`--check`) and `--compare` use the policy's most likely correction**, without the exploring noise. Before
  the arm moves they run the learner's offline check (`mahjong/rl_residual_check.py`) on the very weights they'll drive
  with, and refuse unless it passes (a new run's zero correction doesn't: train first, or `--force-check`); those weights then stay fixed for the session, whatever the learner sends meanwhile. If the
  check couldn't run (no held-out attempts, or starting data built before the check by halves existed), rebuild the
  starting data.
- **A run is tied to one ACT**: if that policy's weights change, `rl_train.py` refuses the run, and a new base policy
  needs a new run.
- **Scored on a sliding scale**, as its starting data: 1 for a grip in the band, less the further its far edge is outside
  it, 0 past 20 pixels, and 0 for a miss, a bump or a push (`rl_reward.graded`).
- **Each step the guards cut costs the policy a little** (0.01, against an attempt's reward of up to 1), so it learns to stay
  clear of them. Your steps cost nothing.
- `--compare` is the eval, not a bench result: its session is a `*_rl` one, never counted. Score it from each attempt's
  `rl_episode` events (`rl_correction` says which arm) and the held-tile grip, plus a blind mark sheet.
- **The takeover button is unconfirmed**: 304 is the bottom face button as Linux names it, not yet pressed on this pad. If B
  does nothing, find its code with XLeRobot's teleop scripts (their probe option prints each press) and pass `--takeover-button`.

Not yet run on the arm.

It needs detector weights with the `back` class, and stops before the next pickup if the learner has gone. The hover and
return samples of these pickups stay in the session folder: they don't feed the correction models.

## The reinforcement learner: `scripts/rl_learner.py`

LeRobot's learner, with what it lacks for this: use this script, not `python -m lerobot.rl.learner`, which starts the
policy from random when resumed and doesn't save when stopped (`mahjong/rl_learner.py` has the list).

- **A new run learns the demos before it's ready** (`--warmup`, 5000 updates, about 5 minutes on this GPU with the
  pretrained image model): the arm gets no weights until then. LeRobot's learner trains only on steps from the arm, so
  without it the first attempts are random (a spread of 1.08 around its own guess, where an action is -1 to 1); after it,
  0.15, what SAC's own randomness target asks for. `mahjong/rl_warmup.py`.
- **Then it's checked on the held-out demos, and the arm gets nothing unless it passes.** Each held-out demo is replayed
  with the policy driving its own position from the demo's first step: it must come down to the demo's closing depth in
  time on 80% of them, and head the demo's way (a mean cosine of 0.7 where the demo moves). Those marks were set on the two
  policies whose arm behaviour is known: the one that hovered on the arm reached the depth on 28%, and an untrained one
  headed the demos' way at 0.49 and 0.32 (two draws of its random weights; it reached the depth on 88% and 12%, so that
  score is noisy near the mark). A score per step on the demos' own frames had passed both, so it isn't used. Failing, it saves and stops (exit code 2); `--skip-check` sends it anyway. Passing says it heads down the way the
  demos did, not that it picks up a tile: the check-in says that. On the v4 data (2026-11-30) it failed: 44% and 0.78
  after 5000 updates, and worse after 20000 (32%, 0.75), so a longer warm-up isn't the way through. Held out: 25 demos, so
  each is 4 points.
- Then it trains once it has 100 steps from the arm (10 seconds of attempts), and goes on training while the arm is idle.
  `rl_train.py` can start, stop and start again against it, a check-in included.
- A config that doesn't set them gets two of LeRobot's own recommendations: a starting temperature (what SAC pays for
  randomness) of 0.01, not 1.0, and weights sent every 2 seconds, not 4. New configs from `rl_prior.py` set them.
- It saves the policy and both buffers when you Ctrl-C it or close its terminal (what it prints then goes to
  `outputs/rl/<name>.after-terminal-closed.log`), and every 20 minutes while training. A save took a minute on
  the starting data alone and grows with what the arm sends; training waits meanwhile. A second Ctrl-C only says it's
  still saving; a third quits without saving.
- Started again, it resumes from the last save that finished and says what it read back ("the saved policy came back",
  "carrying on from ... training updates and ... arm steps"). It stops with an error rather than carry on with anything
  missing.
- **Nothing is deleted.** A run that stopped before its first save is moved to `outputs/rl/<name>.unsaved-<time>` and a
  new one starts; one replaced with `--fresh` goes to `<name>.replaced-<time>`. Remove those yourself when you like.
- A resumed run goes by the config it began with: it refuses one that has changed since.
- A resumed run trains on the buffers it saved. New starting data (a rebuilt dataset) is only read by a new run: build it
  under a new name, or `--fresh` for the same one.
- **It runs under a memory limit of its own** (`--memory-gb`, 20 by default, less if there isn't that much free with 3GB
  left for everything else): past it, only the learner stops. On 2026-11-30 the learner and another program filled this
  machine's memory and Ubuntu logged you out to free it. It refuses to start without room, naming the biggest programs,
  and saves and stops itself at 90% of its limit. It holds about 0.2MB a step: 5.2GB with the starting data loaded (13.6GB
  before it loaded a step at a time), and up to about 11GB with the arm's 30,000 steps.
- It keeps the arm's newest 30,000 steps (about 400 attempts), and the demos plus the steps you drove up to 100,000.
- `outputs/` and the datasets are local to this machine.

**A correction policy's run** (a config with 4 actions, from `rl_residual_prior.py`: RL correcting ACT's aim,
`mahjong/rl_residual.py`) differs in these ways (`mahjong/rl_residual_check.py`):
- A new run starts at no correction (plain ACT) and refuses to start otherwise. Its warm-up trains the critics alone (SAC's
  guess of how well a situation ends), on ACT's own past attempts; the policy isn't touched, since all those attempts
  show is no correction. It prints the critics' loss before and after.
- **The leash**: the actor's loss gets 1.0 times the correction's squared size (1 = at the limit), so a correction grows
  only where the rewards pay for it. 1.0 is the plan's proposal, not tuned.
- A step a person drove past the correction's limit (a full takeover) isn't learned from: it prints how many it left out.
- **The check**, as it starts and every 10 minutes while it trains, on the held-out attempts. It is **safe** when both hold:
  - size: the median correction is at most 3mm, and at most 10% of steps are at the limit on any axis;
  - direction: in the half second before ACT's jaws narrow, the correction along x points toward the tile's middle in
    more attempts than away, in each half that has corrections (S1-S3: forward; S6, S8, S10: back toward the robot).
    With no corrections anywhere it says "no corrections yet", and size alone makes it safe.
  It **passes**, which a check-in or `--compare` on the arm needs, when it is safe and has corrections that point the right
  way: one attempt along x in one half is enough, if no half points the wrong way. A zero correction is safe to train from
  but doesn't pass.
  It prints one line ("check on ... held-out attempts: ... PASSED / SAFE to train, no check-in yet / FAILED") and writes the newest to
  `outputs/rl/<name>/residual_check.json`, a record (a check-in on the arm runs its own check on the weights it loaded). Not safe as it starts, the arm gets nothing
  (exit code 2; `--skip-check` sends it anyway); later, training goes on, and a check-in that doesn't pass is refused. No held-out
  attempts, held-out data that doesn't name its spots (built before they were kept: rebuild it), or a check that breaks
  counts as a fail.
  The starting data holds out 1 attempt in 3 for it (owner, 2026-12-01; 1 in 10 left one attempt at S6-S10). Calibrated
  on v13's 29 held-out attempts (16 at S1-S3, 13 at S6-S10; built locally, not uploaded): it fails random weights in three
  draws (median 4.0-7.7mm), LeRobot's own untrained policy in three (2.7-3.1mm, on direction) and a constant +3mm
  everywhere (all 13 wrong at S6-S10), finds the zero start safe, and passes a 2mm correction toward the middle.
  Teacher-forced on attempts ACT drove with no correction, it says the corrections are small and point the right way, not
  that they pick up a tile: the check-in says that.

| Option | |
|---|---|
| `--config PATH` | the config `rl_prior.py` wrote, the file `rl_train.py` takes too (required) |
| `--fresh` | start over, moving the saved run aside |
| `--save-minutes M` | minutes between saves while it trains (default 20) |
| `--warmup N` | a new run's updates on the demos before it's ready (default 5000; 0: none, the policy starts untrained) |
| `--memory-gb G` | the memory limit it runs under (default 20) |
| `--skip-check` | send the arm a policy that failed its check |

## Training a policy: `scripts/make_policy.py`

One command from recorded dataset to registered policy: quality summary → build the training dataset
(trims idle frames, leaves out eval episodes) → upload → train ACT (**hours**) → score offline →
register in `data/policies.json`.

```
python scripts/make_policy.py --source Yewy/mahjong_mat_pickup_v3 --version v3 --dry-run   # check the plan first
python scripts/make_policy.py --source Yewy/mahjong_mat_pickup_v3 --version v3 --default   # registers pickup_mat_cl_v3
```

(v3 was the first. A later version starts from the default's datasets and options, listed in its `data/policies.json`
entry, plus the new recording: the script stops if one of the default's datasets is missing, prints the `--add` flags,
and warns when `--augment`, `--replace-mat` or `--actions` differ from the default's (`--trim-narrowing` too, for a default
registered since 2026-11-17: older notes never recorded it). `--leave-out REPO` drops one on purpose.)

| Option | What it does |
|---|---|
| `--source REPO`, `--version vN` | **required**: the recorded dataset, and a version tag for output names |
| `--policy-id ID` | registry name (default `pickup_mat_cl_<version>`, like the registered ones) |
| `--default` | make it the default policy for `bench.py` |
| `--dry-run` | print the plan and stop. Always do this first |
| `--add REPO` | train on another recorded dataset as well (repeatable), e.g. DAgger corrections: only their frames from the takeover on |
| `--leave-out REPO` | leave out one of the default's datasets on purpose (repeatable); without it, a run missing one stops (`mahjong/recipe.py`) |
| `--trim-narrowing` | also cut the slow gripper narrowing at the start of each episode |
| `--augment` | colour jitter while training (brightness, contrast, saturation, hue, sharpness; no shifting or rotating the image, the jaws stay put) |
| `--replace-mat FRACTION` | swap the black table top for another surface (grid mat, plain colour, wood, cloth, paper) in that fraction of episodes, e.g. `0.7`; `--dry-run` saves a preview sheet next to the training output to check before training |
| `--actions joint\|tool` | what the policy sees and predicts: `joint` (default, every policy so far: how far each joint turns from the hover) or `tool` (how the gripper moves from it, in mm and degrees, so old recordings can carry over a change of arm position; `mahjong/tool_actions.py`). The trained policy says which it is, and `bench.py`, `record.py`, `play.py` run either the same way. Nothing has been trained with it yet |
| `--steps N` | training steps (default ~131 passes over the data) |
| `--private` | upload as private (default is public under `Yewy/`) |
| `--skip-build`, `--skip-upload`, `--skip-train` | resume a run partway through |
| `--no-usage-line` | don't add the new policy to this file's policy list (registering adds its line otherwise; `train_remote.py` passes this to the training machine) |

**What the names mean.** There are three kinds of repo under `Yewy/`, and only the first is yours to name:

| Kind | Made by | Name |
|---|---|---|
| recorded dataset (raw episodes) | `record.py --dataset` | whatever you choose, e.g. `mahjong_mat_pickup_jitter_v3`, `mahjong_mat_dagger_v3c` |
| training dataset (trimmed, 224px) | `make_policy.py` | `<--source>_<version>_224`, e.g. `mahjong_mat_pickup_jitter_v3_v4_224` |
| policy | `make_policy.py` | `<--source>_<version>_policy`, registered as `pickup_mat_cl_<version>` |

So in `jitter_v3_v4`, `jitter_v3` is the recording and `v4` the policy version. `--add` datasets don't
show in the name, only in the policy's `notes` in `data/policies.json` (v4 = `jitter_v3` + `dagger_v3c`).
Record DAgger corrections to a new dataset named after the policy that drove, e.g.
`mahjong_mat_dagger_v4` for `--policy pickup_mat_cl_v4`, never to a `_224` or `_policy` repo.

## Training on a remote machine: `scripts/train_remote.py`

Runs `make_policy.py` on a Windows/WSL training machine over SSH. The job runs
detached (a PowerShell keepawake script suppresses sleep and launches WSL via
`Win32_Process`, which outlives the SSH session). Connection details go in
`data/train_machine.json` (gitignored; copy from `data/train_machine.example.json`).

**A new version is the default's recipe plus the new recording.** List every dataset the default trained on
(its `notes` in `data/policies.json` start with them) and add the new one. Both scripts stop if the list leaves one of the
default's out, and print the `--add` flags to paste; `--leave-out REPO` drops one on purpose. v12 (2026-11-17) was
started from a one-dataset example and trained on 15k frames where v11 had 88k.

```
# Check the plan before starting: make_policy.py's own dry run here (the recipe check, episodes, frames,
# steps, and the default's for scale), then the scripts it would upload. No connection to the training machine.
python scripts/train_remote.py --source <the default's source> --add Yewy/<each dataset it added> \
    --add Yewy/<the new recording> <the default's options, e.g. --augment --replace-mat 0.7> \
    --private --version vN --dry-run

# Start training: the same without --dry-run (detaches; prints status/sync commands)

# Check whether a detached run has finished
python scripts/train_remote.py --status --version vN

# Sync results back (data/policies.json, data/offline_eval/ and this file's policy list), then power both machines off
python scripts/train_remote.py --sync --version vN --shutdown-train --shutdown-local
```

Both scripts warn when `--augment`, `--replace-mat` or `--actions` differ from what the default used (and `--trim-narrowing`,
once the default was registered with its options), and
`train_remote.py` stops if this checkout's default isn't `origin/main`'s (the PC trains from main).

`--shutdown-train` when *starting* powers the training machine off as training ends, before anything is
synced: use it there only when the sync can wait until it's switched on again.

The same `make_policy.py` options apply: `--source`, `--version`, `--add`, `--leave-out`, `--trim-narrowing`,
`--augment`, `--replace-mat`, `--actions`, `--steps`, `--private`, `--default`, `--policy-id`.

`--sync` adds the new policy's line to this file's policy list (its datasets, frames and steps from its registry
entry, and the day it was listed), so the fast tests pass with it; `make_policy.py` does the same for a run on this machine, and the
remote run is told not to (`--no-usage-line`). Add what it was recorded for, and later what the bench showed, by hand.
Run the sync from a worktree and merge it through a PR: in the main checkout the uncommitted files stop `merge_pr.py`
and can stop the next pull, and the sync says how to clear them.

`data/train_machine.example.json` documents the config keys (`ssh`, `wsl_distro`, `wsl_home`,
`windows_home`, `repo`, `lerobot`). Keep `data/train_machine.json` out of commits — it holds the
machine's address and is gitignored.

## Scoring offline: `scripts/offline_eval.py`

Scores a policy on recorded episodes it never trained on (GPU, minutes, no arm). Good for catching gross failures;
it doesn't rank policies that work, and the bench decides what ships. The gates are no freezes on a gated slice and,
with `--against`, no slice much worse on arm error or grasp point. Descent lag and close timing are printed, not gated
(they failed v6, v10, v11 and v13, which all worked: `docs/scorecard.md`). The `tilt` and `facedown` slices aren't gated.

```
python scripts/offline_eval.py --policy pickup_mat_cl                                  # scores per slice
python scripts/offline_eval.py --policy pickup_mat_cl --against pickup_mat_cl_v1       # + pass/fail gates vs a reference
python scripts/record.py --dataset Yewy/mahjong_facedown_eval_v1 --slice facedown --layout even-hand14 --face-down   # face-down eval demos, then --add-eval-set
python scripts/offline_eval.py --policy pickup_mat_cl --by spot                        # or --by lighting / surface (default: --by slice)
python scripts/offline_eval.py --show                                                  # what's in the eval split
python scripts/offline_eval.py --make-split Yewy/<training_dataset>                    # hold out 1 per spot, >= 10% (v2: 15/104)
python scripts/offline_eval.py --add-eval-set Yewy/mahjong_mat_eval_v1                 # register an eval-only recording
```

Other options: `--max-episodes N` (quick look), `--stride N` (score every Nth frame, default 3),
`--fraction`/`--seed`/`--force` (for `--make-split`).
Don't change an existing split, or scores stop being comparable.

## Hover correction (measuring where the arm really goes)

The arm sags and the camera calibration isn't perfect, so the hover is corrected by measured errors
stored in `data/hover_corrections.jsonl`. Redo this after recalibrating the RealSense.

```
python scripts/collect_corrections.py           # line the jaws up over each tile with the gamepad, → saves, ← skips, Esc ends
python scripts/collect_corrections.py --raw     # start from the raw detection instead of the current correction
python -m mahjong.hover_correction              # the current fit, per-tile errors
python -m mahjong.hover_correction --sources gamepad,demo:0.5    # what the hover would become with these sources

python scripts/hover_samples.py --dataset Yewy/mahjong_mat_pickup_lekiwi_cl_hover   # import grasp points from demos (repeatable)
python scripts/hover_samples.py --sessions                                          # ...from every bench session
python scripts/hover_samples.py --sessions sessions/20261023_123549_bench           # ...or just these
```

While lining up, the wrist roll follows the pan, so the jaws stay square as the hover holds them (it used to stay at the
hover's, and the jaws turned with the arm: 12.5° on 2026-12-10). The right stick sideways trims the roll by hand; each record
keeps the trim (`roll_trim_deg`). The bench hovers square, so trim only for a tile that really is turned, and re-centre
after. Pitch (L/R) stays locked.

`collect_corrections.py --device PATH` picks the gamepad (default: the first one found). A `wrist` window
shows the wrist camera while you line up, and the frame at → is saved as `sessions/<time>_corrections/aligned/<n>_<tile>.jpg`;
`--no-view` runs without the window (and without the wrist camera plugged in).

The window's bottom line is what the gamepad reads: each stick as it reaches the arm, with its raw position
in brackets, red while it's moving the arm and green while it isn't. If a stick rests off centre when you
take over, the terminal says so: let go of it. `--deadzone` (default 0.35 of the stick's travel; XLeRobot's
own is 0.15) is wider so a thumb resting on a stick doesn't drive the arm; push a bit further for the same
slow speed. `--left-stick-max-mm-s` (default 30, 0 for no cap) is the jaws' speed at a full push of the left
stick, as in `record.py`.

Each tile's teleop is traced too (`handoff/<n>_<tile>.jsonl`: command, measured joints and gamepad input
every step), and a few lines after → / ← say what the arm did once you had it. To look back at a session:

```
python scripts/handoff_report.py                 # the latest session with traces: a table per tile + a plot each
python scripts/handoff_report.py sessions/20261029_101500_corrections --no-plot
```

| Column | Means |
|---|---|
| sag at handoff / at end | measured − commanded tool point (x reach, y robot's left, z up), mm. At the end, it's error the correction records (it stores the commanded point) |
| drift before input | how far the arm moved under an unchanged command before you touched anything: sinking servos |
| cmd idle | how far the *command* moved in steps with nothing pressed: should be 0 (else a teleop bug) |
| IK deg | how far the hover is from XLeRobot's own IK solution: the first stick push eases onto it |

In the plots (`handoff/<n>_<tile>.png`) a red (measured) line leaving a flat blue (commanded) one is the
servos; blue moving outside the grey (input) stretches is the teleop.

Which sources are live is set in `data/hover_model.json`. Don't change the live hover for v2-style
policies (they replay a memorised move from it; see `.claude/rules/policy_data.md`).

## Return correction (setting tiles down where they were)

**Which way the tile lies**: a return turns the jaws to the spot's `yaw_deg` plus `config.JAW_OFFSET_DEG` (5°, how far
clockwise the jaws really sit when the arm model calls them square), so about 8° on `even-hand14-fwd`. This covers `bench.py`,
`record.py` and `play.py` on a layout; without one, or at a spot turned more than 15°, they are set down square to the arm as
before. The offset goes with the arm's mounting: if returned tiles lean right, raise it; left, lower it. Each `return`
event logs its `heading_deg`.

The jaws pull a tile only partway to their centre, so where a returned tile lands depends on how
off-centre that grasp was. Every bench return logs where it was set down and where the RealSense saw
it land (`data/return_corrections.jsonl`); the bench fits from these and aims each return so the tile
lands at its home. The fit is used only if it predicts landings better than "the tile keeps its offset
in the jaws", by leave-one-position-out error. Like the hover correction, it's tied to the RealSense
calibration.

```
python -m mahjong.return_correction                 # the fit: landing error per position, before and after
python scripts/return_samples.py                    # import returns from every bench session (bench.py adds its own)
python scripts/return_samples.py sessions/20261028_090511_bench   # ...or just these
```

`session_report.py` prints how far a session's returns landed from home, and how the open jaws left the tile:
how far the measured tip rose of the 30mm commanded after the release, how far it moved sideways doing so,
and how high it was when the swing to rest began (a return goes higher over the tile first if it's under
60mm). A return lets the tile go just above where the jaws closed on it at the pickup (1mm, measured), so it
lands as it was held instead of dropping; the report's "return release" line says how far above that each
one actually let go.

## Tile layouts: `scripts/layout.py`

Named sets of target spots on the mat (`data/layouts.json`), drawn on the RealSense view: green =
tile placed right (within 5mm / 6°), amber = close, red = off. Used by `record.py --layout` and
`bench.py --layout`. Commit `data/layouts.json` once a layout is used for a recording (the spots are in
the arm's base frame, so the set can be recorded again); `data/layouts/` (ghost photos, captures) is
only valid for the current camera placement and stays out of git.

```
python scripts/layout.py --list                                   # all layouts (add --name X for its spots)
python scripts/layout.py --name eval_v1 --teach                   # place tiles, d detects them, t saves them as spots
python scripts/layout.py --name eval_v1 --teach --append --prefix N   # add more spots (N1, N2, ...)
python scripts/layout.py --name eval_v1                           # live view: n/p spot, a all, g ghost, r reach, c capture, q quit
python scripts/layout.py --name eval_v1 --add T1 --like S2 --yaw 15   # a tilted copy of a spot
python scripts/layout.py --name eval_v1 --add N7 0.24 0.17        # a spot at x y (metres, arm base frame)
python scripts/layout.py --name eval_v1 --remove N7
```

**Is it in reach?** `r` (live view and `--teach`) tints the mat where the arm reaches a tile comfortably
(green), only at the edge of its reach (amber), or not at all (untinted), and prints the spots outside the
green. Amber means the hover gets there but at grasp height the wrist is within 8mm of the gamepad's reach
or past it: on hand14 that's 1D and WW, the spots pickups and corrections struggled with. Keep new spots
in the green. It goes through the hover correction as the bench does, and takes a few seconds the first time.

In the live view, `c` captures every spot at once (averaged over 30 frames): offset, yaw, how much each
wobbles, and whether the yaw reading drifts across the mat. It prints a table and saves
`data/layouts/<name>_capture_<time>.json`. Outlines are smoothed over ~10 frames, and a green spot
stays green up to 1.5× the tolerance, so a tile at the edge doesn't flicker.

`--sim` uses a rendered frame instead of the camera; `--note` describes the layout when teaching.

### Is a spot new to the policy? `scripts/spot_novelty.py`

Each spot's distance to the nearest tile in a training recording's episode log: **familiar** within
10 mm, **new** from 25 mm, "near a demo" in between. v2's rows are ~6 cm apart along y, so the newest
reachable spots are between the rows (x ≈ 18-19 cm).

```
python scripts/spot_novelty.py                         # every layout, against v2's recording
python scripts/spot_novelty.py eval_familiar eval_new
python scripts/spot_novelty.py eval_new --against Yewy/mahjong_mat_pickup_v3_jitter   # repeatable
```

## The wrist-camera name check

A small classifier reads a tile's name from the wrist camera at the hover, and is never told what the detector said. It trains on
wrist photos a person named (`wrist_capture.py` views, photos reviewed in `wrist_review.py`). Its exam is whole sessions in
`data/name_check_exam.json`, which never train it. `docs/name_check_plan.md` has the evidence and the gate.

```
python scripts/train_name_check.py --dry-run          # the photos it would train on
python scripts/train_name_check.py                    # weights in outputs/name_check/name_check.pt (GPU, about a minute)
python scripts/name_check_eval.py --weights outputs/name_check/name_check.pt
python scripts/name_check_eval.py --list              # what the exam holds
```

`train_name_check.py`: `--out PATH`, `--seed N` (default 0: choose before any score), `--epochs N`, `--sessions-dir DIR`, `--dry-run`.
`name_check_eval.py`: `--weights PATH` (default: the installed `assets/name_check.pt`), `--sessions-dir DIR`, `--list`. It refuses
weights that trained on an exam session, and scores go in `data/name_check_eval/`. The score that matters is **accepted and wrong**:
the two agree on a wrong name, so nothing catches it. To install new weights, copy them to `assets/name_check.pt` and commit them
with the score.

## The wrist-camera back check

When a scan loses a face-down tile, the bench hovers there and looks with the wrist camera. A back has no face to see, so the
look went by the back's shape (a tile-sized patch of its green), which found the back in 79% of face-down first frames at the
hover and asked a person in 4 of 5 looks on 2026-11-18. The back check is a small classifier for that question: is there a
back between the jaw tips, or nothing (`mahjong/back_check.py`). Backs come from every face-down pickup's first frame and the
looks a person answered; empty spots from `wrist_capture.py --empty LAYOUT` (lay backs on some spots, leave the rest bare). Its
exam is whole sessions in `data/back_check_exam.json`, which never train it; the gate is no empty spot read as a back (over at
least 100 empty photos) and at least 97% of backs read as backs.

```
python scripts/train_back_check.py --dry-run --sessions-dir ~/Projects/mahjong-lekiwi/sessions   # the photos, from a worktree
python scripts/train_back_check.py                    # weights in outputs/back_check/back_check.pt, then scored on the exam
python scripts/train_back_check.py --score outputs/back_check/back_check.pt                     # score only
```

`train_back_check.py`: `--out PATH`, `--seed N` (default 0), `--epochs N`, `--sessions-dir DIR`, `--score WEIGHTS`, `--dry-run`.
Scores go in `data/back_check_eval/`. To install, copy the weights to `assets/back_check.pt` (the owner's call, with the score):
the bench's look at a back then asks it first, acts when all 3 frames agree at 0.9 or more (`by` "back model" in the
`wrist_check` event), and otherwise goes by the back's shape and then you, as before. Without the file nothing changes.

## Reading a held tile with the base camera (face-down plan)

Three cameras, three readers. A *detector* finds every tile in a picture and names each one (boxes); a *classifier* is
shown one tile and names it.

| Camera | Reader | Kind | Weights | What it's for | Trained by |
|---|---|---|---|---|---|
| RealSense, above the mat | tile detector | detector | `assets/tile_detector.pt` | where every face-up tile on the mat is, and its name | Roboflow labels, `train_detector.py` |
| Wrist camera | name check | classifier | `assets/name_check.pt` | a second read of the tile under the jaws at the hover | `wrist_capture.py`, `train_name_check.py` |
| Wrist camera | back check | classifier | `assets/back_check.pt` | is a face-down tile still under the jaws at the hover | face-down pickups, `wrist_capture.py --empty`, `train_back_check.py` |
| Base camera, the LeKiwi's front | holdup reader | classifier | `assets/holdup_reader.pt` | the name of a face-down tile the arm holds up after drawing it | `base_cam_collect.py`, `base_cam_train.py` |

Neither of the first two reads the base camera's view (~0%, test 1), and the detector can't see a tile's back, so the base
camera has its own reader. Which tiles it knows: `crude_run.py` prints them at the start. Making it know more:

```
python scripts/teleop_view.py                                     # once: drive by gamepad, s saves a base_view_N pose (arm)
python scripts/base_cam_collect.py --empty                        # after teaching poses: visit them with nothing in the jaws (arm)
python scripts/base_cam_collect.py                                # collect every tile short of 6 holds each way up (arm, ~13 min a tile)
python scripts/base_cam_review.py --counts                        # holds per tile, fewest first (no arm)
python scripts/base_cam_review.py                                 # check no photo is filed under the wrong name (a window)
python scripts/base_cam_train.py --mark-boxes                     # once per new pose: drag a box round where the held tile shows
python scripts/base_cam_train.py --test-session <newest>_holdup   # score a fresh reader on a session it never trained on
python scripts/base_cam_train.py --save-reader --sessions sessions/A_holdup,sessions/B_holdup   # install it (GPU, minutes)
python scripts/base_cam_train.py --history                        # every score so far, oldest first
```

### The pose a tile is read at

`play_face_down.py`, `crude_run.py`, `wall_test.py` and `base_cam_collect.py` hold a tile up at the poses named in
`READ_POSES` (`mahjong/base_cam_collect.py`), not at every saved one. `base_view_1` to `base_view_4` were taught before the arm
was moved forward and no longer suit it; they stay saved because the older photos are cropped by their boxes. A newly
taught pose is used once it's named there. Each tile is shown at every pose in the list, and named by the reader's confidence added up
over them; `wall_test.py`, which names nothing, uses only the first.

A new pose has no tile box, and the reader can't read a tile without one. If some poses have one, the tile is named from those, and
`play_face_down.py` and `crude_run.py` warn at the start which poses don't count yet. If none has, they say so
and ask you for every name, and `--unattended` refuses to start. To give it one, photograph a few tiles there, then draw the box
(`--target-holds 99` because holds at the older poses count toward the usual 6):

```
python scripts/base_cam_collect.py --tiles 1B,EW,7C --rounds 3 --target-holds 99       # (arm)
python scripts/base_cam_train.py --mark-boxes --sessions sessions/<time>_holdup       # drag the box, Enter saves
```

The reader was trained on photos from the older poses, so check its names at a new one before relying on them. At `base_view_5`, 6 and 7 it
named every photo of three tiles right (EW, 1B, 7C); the other tiles haven't been checked there.

`base_cam_train.py`: `--sessions A,B` (default: every real holdup session, and face-down play's reviewed holds; simulated ones never count), `--by auto|session|hold`
(auto holds out the newest session when every tile in it is also in an older one, else the last `--test-holds` 2 holds of each
tile and way up, which is optimistic: the same light and hands are on both sides), `--test-session NAME` (hold out that
session and train on the others in `--sessions`, whatever `--by` says; only the tiles another session has are tested, the rest
left out and counted: train on an evening, test on a day, or a new room; it writes `holdup_check_held_out.json` into that
session), `--framing tile|whole` (tile), `--epochs` (150), `--seeds` (3, for the check and again for the control),
`--mark-boxes`, `--save-reader`, `--history`. A check is not a fine-tune of the installed weights: it trains a fresh YOLO11n-cls
from its ImageNet weights, for just the tiles in the photos, and scores the held-out photos against chance and the best
constant answer. `tile` framing crops each photo to the tile box of the pose the arm held it at (a box per `base_view_*` pose in
`data/camera_poses.json`, drawn with `--mark-boxes` on the average of that pose's photos: Enter saves, `c` keeps the old one);
photos with no box, such as the hand-held ones of 2026-11-05, are left out. The control trains again on the whole frame with
the tile box greyed out: if that beats the best constant answer by 15 points, the verdict is BACKGROUND (the scene names the
tile, as on 2026-11-06 when each tile's holds were taken in a row). With no boxes there is no control, and a pass reads
UNCONTROLLED. The bar (70% or more, on 3+ tiles, well above the constant answer) is in `docs/face_down_plan.md` test 1b. It
writes `holdup_check.json` into the newest session. `--save-reader` trains one reader on every photo of `--sessions` (name the
clean, interleaved ones) and saves it to `assets/holdup_reader.pt`, which `crude_run.py` reads with. `--history` reads the
JSON files back, trains nothing: each result's split, the reader's rate, the control and the constant answer, then which results
have a clean control and which of those were on a session never trained on, which is what says training pays off.

`teleop_view.py` (moves the arm: asks a person to run it): the gamepad drives the arm as in `collect_corrections.py`, and one
window shows the wrist and base cameras side by side with the commanded pose, the tool point and its distance from the
shoulder. Keys in the window: `s` saves the commanded pose as the next `--name` (default `base_view_`) in
`data/camera_poses.json`, `c` saves both frames to the session's `captures/` with a `NNN_pose.json` beside them (the commanded and the measured joints, and whether the 9x6-corner checkerboard is whole in the wrist view: what a wrist-camera calibration check needs), `g` returns to `--go`'s pose, `q` rests and
quits. Options: `--go POSE`, `--name PREFIX`, `--device PATH` (gamepad), `--sim`. `data/camera_poses.json` starts with the two
poses placed by hand on 2026-11-05 (`manual_1`, `manual_2`: measured, not commanded).

`joint_check.py` (moves the arm: asks a person to run it): tests whether the arm model's joint zeros are off, as the sim twin's wrist camera fit suggests (`sim_twin/README.md`, "Wrist camera"). First, `python scripts/joint_check.py --make-marker marker.png` writes an ArUco marker (4X4_50, id 7; no hardware): print it with the black square about 30mm, keep the white border, and measure the square with a ruler. Mount it on a stiff flag fixed to the fixed jaw (not the moving one): with the jaws pointing straight down, as at a hover, the flag sticks out away from the arm, about 10cm, level, marker face up. The RealSense looks down from behind the arm, so the jaws' own faces are edge-on or turned away from it, and a flag pointing back toward the arm puts the marker under the wrist, which hides a corner (2026-12-03: 5 of 34 poses read). It must not flex or shift during the run. Take tiles and rulers off the mat in front of the arm, every other print of the marker out of the RealSense's view, and don't move the RealSense. Then `python scripts/joint_check.py --marker-mm N` (N: what the ruler says) rests the arm, asks for Enter, and hovers at 36 poses (3 distances, 4 across, 40, 90 and 140mm above the grasp point, wrist roll -45, 0 or +45 degrees), reading the marker at each. It stops if the first 5 never see it, if it sees two copies of the marker, or if its first 5 sightings sit at the same pixels (a print lying in view, not the gripper's), and ends at rest. A run cut short later (Ctrl-C, or a second marker coming into view) still fits the poses it had read, if there are 12. It then fits (about a minute) the marker's place, the RealSense's pose and the marker's size against four arm models: as it is, with the servo calibration's offsets on shoulder lift, elbow and wrist flex, with the wrist camera fit's, and with fitted ones, each also scored on poses held out of the fit, and prints a one-line verdict. Pan and roll offsets can't be seen this way. It changes nothing on the arm or in the bench. Saved to `sessions/<time>_jointcheck/` (frames in `realsense/`, `joint_pose` and `joint_fit` events). Other options: `--analyze SESSION` (fit a saved run again, no hardware), `--poses` (up to 36), `--marker-id`, `--sim`.

`remount_shift.py` (no arm, no hardware): after the arm is moved on its base, the new camera-to-arm transform without recalibrating. It needs a `joint_check.py` run from before the move and one from after (marker mounted any way in each; the RealSense may have moved too; at least 12 poses seen in both). `python scripts/remount_shift.py OLD_SESSION NEW_SESSION --forward-mm N --suffix=-NAME` reports how the transform changed, each spot's reach and jaw tilt before and after, and what to check about the table's height; N is how far the spots move closer to the arm, negative when the arm goes back (as far as the arm moved keeps them put on the base; less leaves them further out on the mat). `--apply` writes `assets/T_cam_to_base.npy` and moved copies of `--layouts` (default the ones on the mat now, `even-hand14-fwd,even-hand13-fwd,wall-stations-fwd,wall-alone-fwd`), with `--suffix` in place of `-fwd` (`--suffix=-mid` makes `even-hand14-mid`); it refuses a `--sim` run, runs given the wrong way round, a poor fit, a moved spot out of reach or on a wall station, a second apply, and a name that is taken. The layouts it moves from stay as they were. After an applied move, set `MOVED_SUFFIX` in `mahjong/markers.py` to the new suffix: every script's default layout is built from it. The arm is as far forward as it goes, so a next move is back. Since the 2026-12-10 move, run with `--layout even-hand14-fwd` (bench, record) or `--layout even-hand13-fwd` (play; its drop zone is then benched on `even-hand14-fwd`). The new transform sets the hover and return corrections and the drop zone aside: then `collect_corrections.py`, then `setup_check.py --save-reference` (it stores the correction it hovers with). Run `joint_check.py` once more before any later move.

`grid_capture.py` (moves the arm: asks a person to run it): checks the wrist camera's calibration against the RealSense. Lay the 10x7-square checkerboard (about 8mm squares, 9x6 inner corners) flat on the mat with no tiles near it, and leave it and the RealSense alone. The RealSense finds the board and computes where its corners lie on the mat; the arm then hovers over it at `--poses` (default 24) positions spread over a `--jitter-mm` disc, with heights from `--clearances-mm` (default 60,80,100,120) and a wrist roll cycled through -`--roll-deg`, 0, +`--roll-deg`, and saves the wrist frame when the whole board is in it. Each pose's commanded and measured joints go in a `grid_pose` event; `grid_located` holds the RealSense's pixels and the corners' base-frame positions. Saved to `sessions/<time>_gridcal/frames/` (the board whole) and `frames_partial/` (it wasn't). It says if fewer than `--min-found` (15) saw the whole board. `--bench-poses` hovers the way the bench does before the policy takes over: the default policy's hover height and gripper opening, at 40 and 50mm, no added roll, over a 35mm disc centred 45mm beyond the board, since the wrist camera looks ahead of the jaws (it replaces `--clearances-mm`, `--roll-deg` and `--jitter-mm`). It measures the wrist camera where the sim twin needs it: the 2026-11-23 calibration came from higher, rolled poses and doesn't fit bench frames. `--stations N` (1-3) repeats the run with the board moved along the tile rows: S1's end, the middle, S13's end. Between stations the arm rests, it asks the person to move the board and press Enter, and the RealSense finds it again (its view saved as `realsense_N.jpg`); if it sees the board more than 60mm from that station it asks again, up to 3 times, then skips the station; each event says its station. For the sim twin: `python scripts/grid_capture.py --bench-poses --stations 3` (72 poses, about 15 minutes; don't run Isaac on this machine meanwhile). Other options: `--frames`, `--grid-xy X,Y` (the board's centre; skips the RealSense look; not with `--stations`), `--sim`. It's a check, not a recalibration: nothing reads its output yet (the sim twin will fit its wrist camera from a `--bench-poses` run).

`jaw_sweep.py` (moves the arm: asks a person to run it): photographs the gripper's jaws from the wrist camera at each opening over several backgrounds, for fitting the sim twin's wrist camera to the real jaws (`sim_twin/README.md`, "Wrist camera"). The camera rides the gripper, so the jaws sit at the same pixels in every frame at a given opening; the steady pixels across backgrounds are the jaws alone, which bench frames can't give (a tile sits between the jaws on a close). Keep the lighting as the bench has it and unchanged between backgrounds. For each of `--backgrounds` (default 4) the arm rests, asks you to lay a sheet (the mat as it is, a black sheet, a white sheet, a patterned cloth; the prompt says which and how far out it must reach: nothing else under the jaws, no tile, no hand) and waits for Enter. Then it lifts, hovers at the bench's 40mm over the middle of the tile rows (`--xy X,Y` to change it), and steps the gripper through `--openings` (default 20,16,12,8,4,0, in that order), waiting for the jaws to stop and saving `--frames` (default 2) wrist frames at each. It warns if any other joint drifts over 2 degrees during a sweep, and rests before the next background. The jaws shut on nothing at the last opening, as on every empty close in the bench. Saved to `sessions/<time>_jawsweep/frames/bg<k>_g<opening>_f<j>.jpg`, with a `jaw_frame` event for each (background, its label, the commanded and measured gripper, the measured joints, the drift). `python -m sim_twin.fit_jaw_camera <session>` fits the sim twin's camera to it (`sim_twin/README.md`). `--sim` runs it with the simulated arm and camera.

`crude_run.py` (moves the arm: asks a person to run it; `docs/face_down_plan.md`, test 8): the whole face-down turn, crude on purpose, for a list of where it breaks. Lay 13 tiles green side up on the hand's slots and name them with `--hand`, in the layout's order.

```
python scripts/base_cam_train.py --sessions sessions/20261106_195636_holdup,sessions/20261109_100829_holdup,sessions/20261109_122910_holdup --save-reader   # once: train the reader (GPU, minutes)
python scripts/crude_run.py --hand 1C,2C,3C,5C,5C,7C,7C,9C,9C,1B,1B,2C,3C --turns 6        # a wall one tile high
python scripts/crude_run.py --hand ... --turns 6 --stacked                                   # two high: top, bottom, feed
python scripts/crude_run.py --hand ... --policy scripted_pick                                # the pick with no learning: the overhead camera looks before each pick (--no-look: it doesn't)
python scripts/crude_run.py --hand ... --sim                                                # simulated arm and cameras
```

A turn: the arm draws from the station and holds the tile up to the base camera ([which pose](#the-pose-a-tile-is-read-at)). It keeps the tile in the jaws while a window shows the photos and the reader's guess: Enter accepts it, or type the name, and `X` says the face wasn't visible. `game.py` chooses the discard: a drawn tile that's thrown goes straight from the jaws to the container; one that's kept is set on the drop zone while its slot's tile goes to the container, then put in that slot. A win's tile is set on the drop zone. Where the photos can't name the tile for you (`X`, no frames, `--no-view`, or an unattended read with no name), it's set on the drop zone first, for you to look at. Whatever fails is written down
(`crude_break`, printed as "Noted for the list") and you do that step by hand, in the outline the window shows; each turn ends by asking if anything else went wrong. If the jaws read too low for the held check but not as low as empty (the held reading fell from 9.5 to 3.0 over 2026-11-09), it asks whether there's a tile in them, and carries on if so.
`--dagger-dataset REPO`: A on the gamepad takes over a draw or a pick going wrong, and your recovery is saved ([Taking over mid-pickup](#taking-over-mid-pickup---dagger-dataset)). `--leave-empty S7` is for a slot with no tile on the mat: still named in `--hand`, never chosen as a discard. The wall's station is `L2` of `wall-stations-fwd` (`--station`, `--wall-layout`; the default was `F` until 2026-12-25). At `F` (`--wall-layout wall-stations --station F`) a tile on S7 sits right behind the wall and threw the draw off.
**The arm goes straight from one move to the next** (the pick, the base camera's poses, the set-down, the container). It goes to rest only before it asks you something, before the RealSense window, after a miss, and at the end: in the sim that's 2 trips to rest a turn. The swings to and from the base camera go straight too: the poses are in front of the LeKiwi base, and the old way past the raised rest turned the arm back toward the base's side. A sim turn (no photo window: on the arm the window rests first, holding the tile) that throws the drawn tile moves for ~27s (was ~50s); one that keeps it, ~59s (was ~66s). `--via-rest` goes back to rest between every move, as before. Other options: `--station ID` (of `--wall-layout`, default `L2`), `--layout NAME` (default `even-hand13`), `--policy ID`. The reader only knows the tiles it trained on (`--save-reader`, saved to `assets/holdup_reader.pt`); without it you name every tile. Results: `sessions/<time>_crude/`, with `crude_summary.json`. It needs a discard pose and a taught drop zone.

### Face-down play: `scripts/play_face_down.py`

The hand (`--layout even-hand13-fwd`) and the wall (`wall-stations-fwd`) default to where the arm is now, in `crude_run.py` too.
The drop zone was taught before the arm moved: teach it again (`play.py --teach-zone`). `--resume` needs the same `--layout`, `--wall-layout` and `--station` as the stopped hand, and refuses others.

Moves the arm (asks a person to run it). A hand of play with face-down tiles, built on the crude run's turn: the robot reads its
own hand, so you don't name it, and it plays until a win or the wall runs out. Every tile is found by its saved position.

```
python scripts/play_face_down.py                          # even-hand13-fwd, the wall at L2 of wall-stations-fwd: you check the hand once, then each drawn tile
python scripts/play_face_down.py --unattended             # the reader's names are taken: you lay the hand and feed the wall, nothing else
python scripts/play_face_down.py --unattended --reveal    # the quick start: lay the 13 face up, check the names once, turn them over; then only the wall
python scripts/play_face_down.py --policy scripted_pick   # the pick with no learning, a hand on Esc: the overhead camera looks before each pick
python scripts/play_face_down.py --resume                 # carry on the latest hand from its last finished turn (one that stopped
                                                          # part-way: you're told how to put the table right first)
python scripts/play_face_down.py --end-check              # the end check of a finished hand that never got it (the script stopped there): no arm
python scripts/base_cam_review.py --play                  # afterwards: check the photos it saved (nothing trains on them before)
python scripts/play_face_down.py --report                 # then: every read against your review, and the discards a wrong read changed
python scripts/play_face_down.py --sim                    # simulated arm and cameras
```

1. **Lay the hand and the wall.** A RealSense window outlines the 13 slots in green, the wall's station in blue (`WALL`, `--station`,
   default `L2`) and the drop zone in orange (keep it clear). Lay any 13 tiles GREEN side up on the outlines, and the wall:
   `--wall-stacks` (4) stacks of 2 from the station, running away from the robot. Space/Enter when done.
2. **The arm reads the hand.** Each slot in turn: it picks up the tile, holds it up to the base camera ([which pose](#the-pose-a-tile-is-read-at)), and puts it back
   on its slot (aimed as a return is). A slot it can't pick is yours to leave in place, and you're asked its name.
3. **You check the hand once.** A window shows each slot's photo with the name and the reader's confidence, low ones outlined red.
   Enter if all 13 are right, or the wrong ones as `S3=5C S9=EW`, in that window or the terminal. A hand with five of a tile isn't taken.
4. **The turns.** Whenever the station is empty (every other turn, with a wall two high) you're asked to push the wall's next stack onto it (`e`, in that window or the terminal: the wall's
   empty, end the hand). The arm draws the top tile, then the bottom one, shows it, and you confirm its name in the photo window
   with the tile still in the jaws (Enter, a name, or `X` for a face it didn't see: the arm sets it on the drop zone, picks it up
   again, shows it again and sets it back, and you're asked about the new photos; after that one more look you name it by lifting it).
   `game.py` chooses the discard: the drawn tile straight from the jaws to the container, or set on the drop zone while a hand
   tile goes to the container, then into its slot. If the photos can't name it for you (or with `--no-view`), it's set on the
   drop zone first, for you to look at. After each turn: Enter, a correction (`S3=5C`),
   `end` (the wall's empty), `q`, or a note of anything that went wrong (a bump, a bad landing).
   Every stack is taken to be two high. **One that's only one tile high** costs one empty close: the scripted pick shuts its jaws on nothing at the top
   tile's height, says so, looks again and goes down for the tile, and the next stack is asked for after it. With a policy, or where the camera
   couldn't place the stack, you're asked instead: `1` = the stack is only one tile high. After a top tile you drew by hand it asks whether one is left there.
5. **The end check.** Turn the 13 over and say which the robot had wrong (`S3=5C`), or Enter if none, or `s` to skip it. A tile it
   had wrong without anyone noticing is a silent error. After a win, the tile it won on is on the drop zone: say it as `ZONE=5C`
   if it's wrong. The hand is graded as play's are (`session_report.py`): pressing Enter on
   a read isn't a question, a correction is (`name_corrected`), and so is anything the arm stops to ask you mid-hand: about the wall, a tile it can't place,
   a miss or the camera (`fd_asked`). A step done by hand is a rescue (`fd_by_hand`).

**`--reveal`** skips step 2, the arm picking up all 13 to read them. It replaces steps 1-3, the same with `--unattended`:

1. Lay the 13 **face up** on the green outlines, and the wall face down as usual. Space/Enter.
2. The overhead camera names all 13 at once (3 scans, voted together). A slot with no tile, or one lying green side up, is asked about;
   a tile it can't name you type.
3. A window shows the names on the mat, the doubtful ones picked out. Enter if all 13 are right, or the wrong ones as
   `S3=5C S9=EW`, in that window or the terminal. This is asked with `--unattended` too, since you're there to turn the tiles over anyway.
4. Turn the 13 over where they lie, one at a time (two swapped would be a wrong hand), and press Space/Enter. A scan
   checks that every slot shows a back within 12 mm of its place before the arm moves; if one doesn't, put it right and press Enter, or `g` to go on as it is.

Then the turns start. The wall is still yours to feed whenever the station is empty, a step the arm couldn't do is still asked about, and the end check
stays. A name you correct counts as a question in the grade, as in the usual hand check. No photos of the starting 13 are saved, so there is less to
review and the reader learns only from the draws. The tally lists such a hand as "hand revealed at the start" and counts it in a series of
its own, apart from the hands the arm read itself. The pictures are in the session folder (`reveal.jpg`, `flipped.jpg`). Not with
`--resume`, which needs no hand laid. Its first run on the arm is still to come.

Every tile it sets down (back on its slot, on the drop zone, or into the hand) goes where the bench would put it: on its spot, turned as the
spot is, or beside it if its neighbours have drifted ("Returns go home", in the bench's section). It looks while the tile is held up to the base camera;
if a neighbour seems out of place the arm goes to rest and looks again first. With no room it asks you to straighten them, `--unattended`
too. `crude_run.py` and `base_cam_collect.py` do the same. With `--no-view` there's no RealSense, so it goes by where tiles were last put.

**`--policy scripted_pick`** picks with the [script](#the-scripted-pick-on-the-arm-scriptsrun_scriptedpy) instead of a policy, on the default layouts only. It can't see, so the
overhead camera finds each tile first, with the arm parked: once for the whole hand before it's read, then at the start of each turn
(the wall's stack and the hand), and again for a tile just set on the drop zone. It goes where the tile lies, up to 16 mm off its place and
turned up to 45 degrees. The drop zone's tile is looked for up to 28 mm off, so one that landed close to S5's or S9's is still found, and looked for twice before you're asked. If the tile beside
it leaves the jaws no room (they need about 9 mm on the S5 side, 19 mm on the S9 side), it says which one is in the way. The picture it asked you about is kept in the session folder (`unread_*.jpg`). A tile it can't place is asked about before the arm goes: lay it
straight and press Enter, `g` goes to its saved place anyway, `h` you do it, `q` quits. A miss on the mat is looked for again and tried
once more without asking; after Esc you're asked, and at the wall too unless the stack turns out one tile high (step 4).
If the camera can't read how far forward or back the wall's stack stands, it looks once more and then the default policy (`status.py`) picks that tile instead of the script, without asking; its `attempt` event
names the policy. So the policy is loaded at the start too: without a GPU it prints a warning and you're asked instead. One whose place isn't read at all is looked at twice, and then picked that way too if a tile does show on the station. You're still asked about a stack it can't find, one too far off, or a wall with another stack nearer the robot. The tally counts these hands as their own setup, by that policy. `crude_run.py` and `play_match.py` do the same. `--no-look` goes by the saved places. No `--dagger-dataset` or `--top-back-mm`.

**Has the overhead camera moved?** Before the hand is laid, the script compares the camera's picture of the parked robot with the setup reference (as `setup_check.py` does). Over 2 mm off, or
turned 1.5 degrees or more, it stops and says which way: nudge it back and press Enter to look again, `g` goes on anyway, `q` quits (then line it up in a window with
`setup_check.py --skip-tiles`). With no reference, or one from another calibration, it prints a warning and goes on. With the scripted pick, 3 different tiles in a row that the wrist camera reads as gripped more than 4 mm off the
same way (too far out, say) stop it before the next pick, `--unattended` too: it checks the overhead camera again and asks. It never changes the aim by itself. `wall_test.py` does both, and so do `crude_run.py` and
`base_cam_collect.py` with the scripted pick; the bench (`run_scripted.py`, or `--policy scripted_pick` in `bench.py`, `run_student.py` and `play.py`) checks the camera at the start and prints the warning about the grips. Events: `camera_check`, `grip_drift`.

**A read the reader isn't sure of is no name**, with or without `--unattended`: under `--reshow-below` (0.6) the arm sets the tile down
(its slot, or the drop zone for a drawn one), picks it up again and shows it again, once. A tile gripped badly can have its back to
the camera, and the reader still answers with some tile. Still unsure after that, a window shows you the last look's photos: type the name there (for the starting 13, once all are
read), and leave the tile where it is. Those photos are saved for training like any other hold's, once you've reviewed them. If they don't show the face, `X`: they're dropped, and
you're asked to lift the tile and look, as you are with `--no-view`. The earlier looks stay in the session's pickup folders (`base_*.jpg`).

`--unattended` takes the reader's name otherwise, even when it makes a fifth copy (logged as `fd_conflict`). It still asks for the wall's feed,
for a tile it can't read after another try, and for a step the arm couldn't do (a pick missed twice, a tile lost), since only a person can put a tile right. It needs a reader. Wrong names
can get in silently by design, so they are caught after the hand: an unattended hand counts toward play-ready (target: 8 of 10
consecutive hands clean, 0 silent errors; clean allows up to 3 fixes by hand, which `status.py` doesn't count yet; `docs/autonomy_plan.md`) once every hold is reviewed (`base_cam_review.py --play`, then
`--report`) and the end check matched. A wrong name found there is a silent error and stops play.

**Every hold is saved as the reader's training photos**, filed under the name the hand used (yours, or unattended the reader's),
and kept out of training and the counts until you review them: `base_cam_review.py --play`, where the caption says who named
each one. Space marks a page ok, a right-click renames (`X`: no tile visible, a hold whose tile slipped out of view). `--report [SESSION]` (no arm) then scores every read against your review,
discards too, and lists the discards a wrong read changed. Other options: `--top-back-mm` (0 since 2026-12-27, was 10: a top tile's hover nearer the
robot), `--layout` (`even-hand13-fwd`), `--policy`, `--no-view`, `--record-desk` (a desk video, as `play.py`'s; it opens the
RealSense even with `--no-view`), `--via-rest` (rest between every move, as `crude_run.py`'s: by default the arm goes straight from
one move to the next and rests only to ask you something, unattended not at all mid-turn), `--dagger-dataset REPO` ([Taking over mid-pickup](#taking-over-mid-pickup---dagger-dataset)).
`--end-check [SESSION]` (no arm, default: the latest hand) is for a hand that was won, or ran out of wall, but stopped before its
end check was answered: with the tiles still where the hand left them, it asks step 5's question and writes the summary into
the same session. It refuses a hand still in play (`--resume`) and one that already has its end. If the tiles can't be checked
any more, `--end-check --on-my-word "why"` takes the hand as right without asking: the log, the session report and
`status.py` say it rests on your word, and its photos still need reviewing before it counts (a wrong name found there is a
silent error all the same, and the session report stops calling the win verified). With no `SESSION` it takes the latest
real hand (`--sim`: the latest simulated one), and asks you to name it if a newer hand stopped before it could be
checkpointed. A bare `--resume` picks the same way.
`--resume [SESSION]` starts from the last finished turn, with the tiles where they were: nothing is laid or read again. A drop zone
the bench hasn't checked is a warning, not a refusal as in `play.py`: scans can't check a face-down carry. Results:
`sessions/<time>_play_fd/` (the crude run's events, `fd_*` events, `holdup_shot` events and `photos/`, `checkpoint.json`,
`play_fd_summary.json`). It needs a discard pose, a taught drop zone and the [reading pose](#the-pose-a-tile-is-read-at). Run `setup_check.py` first,
and from the main checkout.

`wall_test.py` (moves the arm: asks a person to run it; `docs/face_down_plan.md`, "The wall: one station"): v8 draws face-down tiles from one saved spot, a station, while
you feed the wall by hand. The default is `L2` of the layout `wall-stations-fwd`, on the hand's left: moved as `even-hand14-fwd` was, parallel to its rows and level with the near one. Lay a tile face up to green with
`layout.py --name wall-stations-fwd`, tape around it, then flip it, and start with `--hover-check`. `record.py --wall-station`, `crude_run.py` and `play_face_down.py` use the same layout (`--wall-layout`); for flat face-down
picks there, `record.py --layout wall-stations-fwd --face-down`. The stations from before the arm moved (2026-12-10) are in `wall-stations`: `F` in front of the hand, `F2` 5mm further out, `L` on its left, `L2` 10mm further
left. Name both to use one: `--layout wall-stations --stations F`. `--report` keeps the two layouts' `L2`s apart.
The layout `wall-alone-fwd` has nine places for one stack each, to draw more without pushing the wall (2026-12-29, not yet run on the arm): `L3`, the next stack out from `L2` and 8mm nearer the hand, `R2`, right of S14 as
`L2` is left of S2, and a row 50mm beyond S1, S3 ... S13, left to right `F4`, `F5`, `F6`, `F7`, `F8`, `F9`, `F3`. All run parallel to the hand's rows. `--sim` refuses `R2` as out of reach (its arm places tiles further out than the real one). Lay the hand too: the tiles beside them are what the jaws have to miss. `L3` has little room: a stack over 4mm further out than its outline is for you to move. Clear `L2` when testing `L3`: their stacks would touch. A pick the arm refuses (out of reach) isn't scored: it asks you to straighten the stack and runs it again (`s`: no more of these at that station).

```
python scripts/wall_test.py --hover-check                  # 1. no policy: is the hover centred on a face-up tile?
python scripts/wall_test.py --push-check --trials 10         # 2. no arm: does a pushed row land in the same place?
python scripts/wall_test.py --cases control,flat --trials 5    # 3. face up against face down, alternating
python scripts/wall_test.py --cases strip --trials 10        # 4. tiles touching end to end (then top, then bottom)
python scripts/wall_test.py --cases cycle --trials 12        # 7. the real thing: top, bottom, you feed, and so on
python scripts/wall_test.py --policy scripted_pick --cases top --trials 5     # the scripted pick, no learning: a top tile, then --cases bottom
python scripts/wall_test.py --policy scripted_pick --cases cycle --trials 12  # the same, top, bottom, you feed
python scripts/wall_test.py --policy scripted_pick --layout wall-alone-fwd --stations F4,F5,F6,F7,F8,F9,F3,R2 --cases alone,flat --trials 2  # one stack at each place around the hand: its top tile, then a tile by itself (32 picks)
python scripts/wall_test.py --report                                      # every real session so far, scored
python scripts/wall_test.py --sim --cases flat --trials 2  # simulated arm and cameras
```

With `--policy scripted_pick` the overhead camera looks where a face-down stack or tile stands before each draw, and prints it. At `L2` and `L3` the arm swings aside for the picture (about 4 seconds), as folded at rest it covers the stack's near end.
- **Sideways**: up to 4 mm off `L2` it goes to `L2`, from 4 to 8 mm it aims at the stack.
- **Forward and back**: up to 3 mm it goes to `L2`, from 3 to 10 mm it aims at the stack, to keep the jaws off the next column. If it can't read the stack's near end the default policy takes that pick, with no second look (`play_face_down.py`, `play_match.py` and `crude_run.py` with the scripted pick); with no policy to take it, it looks once more, then asks (Enter looks again, `g` goes by the station that way, `q` quits). At every station. In play the default policy picks that one instead of asking; here it asks, since the test scores one policy.
- **A flat tile** (`--cases flat`) at the stations around the hand is aimed at 5 mm nearer the robot than it lies, as the jaws closed about 6 mm too far out on those. It expects nothing touching it: for one tile with a stack behind it, use `--cases bottom`.
- **Further off, or a stack it can't read**: it says how far to move the wall and which way, and asks (Enter looks again, `g` goes anyway, `q` quits). It looks up to about 45 mm to each side, and 22 mm forward and back.

Laying a stack: the window outlines the bottom tile in green and the top one in yellow, as the camera sees them. Match each tile to its own.

It can't tell whether the top tile is already gone. `--no-look` turns it off.

`--cases`: `control` (face up), `flat`, `strip` (a tile touching its far end), `alone` (the top of one stack, nothing touching it), `top` (the hover one tile higher, the next stack behind), `bottom` (the next stack behind), or `cycle` alone at one station, where
`--trials` counts draws. Each attempt: a RealSense frame with the arm at rest, the policy, one base-camera photo if the jaws read held, the tile into the discard container, another RealSense frame, then one key from you, worst first:
`t` a person touched it, `2` lifted two tiles, `w` took the wrong tile, `k` knocked the top tile off, `n` moved the next stack, `p` pushed its own tile, `d` dropped it on the way, `a` closed on air, `c` clean (`q` quits). Enter isn't an answer. A cycle's non-clean
draw asks you to put the wall right. `--push-check` wants the wall laid with the lead stack's top tile face up, and passes if the worst push is within 3mm of where pushes usually land.
`--hover-back-mm N` starts every pick N mm nearer the robot than the station (up to 20; negative is further out), to test whether a pick landing too far out is an aiming error, e.g.
`--cases top --trials 5 --hover-back-mm 10`; `--report` keeps shifted tries apart from unshifted ones. Leave the mat alone until the outcome keys appear, since the photo after each try is taken just before them.
`--top-back-mm N` shifts top tiles only and leaves bottom tiles at the regular hover, which is what worked at F: `--cases cycle --trials 12 --top-back-mm 10`. `--top-raise-mm N` starts top tiles
N mm higher than the one tile they always get (0-20), for a policy that closes low and lifts the tile underneath too; the two go together: `--cases top --trials 5 --top-back-mm 10 --top-raise-mm 10`. The close rises by less than the start
does, and `--report` scores raised tries apart (`up mm`). Not with `--dagger-dataset`: corrections start at the usual height. A run that wasn't the test it was logged as (a wall laid another way, say)
is left out of `--report` with `--exclude-session SESSION --why "..."`; its files stay.
Other options: `--layout`, `--policy`, `--dagger-dataset REPO` (A takes over a pick going wrong; [Taking over mid-pickup](#taking-over-mid-pickup---dagger-dataset)). Sessions: `sessions/<time>_wall/` (`wall_attempt` events; per attempt `wrist.mp4`, `table_before_after.jpg`, `base.jpg`; `wall_summary.json`), `_wall_push`, `_wall_hover`. It needs a discard pose (`bench.py`'s teach-discard) and the [reading pose](#the-pose-a-tile-is-read-at). Run `setup_check.py` first, and from the main checkout.

`base_cam_collect.py` (moves the arm: asks a person to run it; face-down plan, tests 1b and 2): the arm picks up a face-down tile you laid
on a layout spot, holds it up to the base camera at the [reading pose](#the-pose-a-tile-is-read-at), saves frames and sets it back down.

```
python scripts/base_cam_collect.py --empty                       # first: visit the reading pose with nothing in the jaws, one Enter each
python scripts/base_cam_collect.py                               # collect what is short: every tile name, 6 holds per way up
python scripts/base_cam_collect.py --tiles 1B,EW,7C --spots S5,S9 --rounds 3      # at most 3 pickups of each, each way up
python scripts/base_cam_collect.py --policy scripted_pick        # the pick with no learning, on the default layout; it asks about a tile the camera can't place
python scripts/base_cam_collect.py --sim                         # simulated arm and cameras
python scripts/base_cam_collect.py --dagger-dataset Yewy/mahjong_facedown_dagger_v10   # A on the gamepad takes over a pick going wrong
```

`--empty` writes `sessions/<time>_holdup_dry/` with a base and a wrist frame per pose (`dry_run/`, `dry_run_sheet.jpg`) and prints each
pose's height above the table (flagged under 30mm), reach and nearest joint limit. A collecting run counts the holds already in every
real, interleaved `*_holdup` session (earlier ones, by hand or a tile at a time, let the scene name the tile, so they don't count) and has you lay every tile that's short at once,
one per spot: up to 14, and with more a second lot when the first is done. Each round
picks every tile still short once (pick, rest, every pose with a small nudge, `--jitter-deg` 2 or 0 = as taught, rest, set it back down), so
holds of different tiles alternate. **You lay the tiles once and turn them round once**: one window shows where each goes,
with one Enter when all are down, and when one way up has its holds another asks you to turn 180° where they are the tiles short of the other. (Tiles used to move to every spot too. The reader's
crop at the current poses ends above the mat, so that's gone.) No tile is collected alone (when only one is still short, another is picked up in between): collected a tile at a time, the light and the room named the tile
(2026-11-06; `base_cam_train.py`'s control checks for it). Several tiles need two or more spots.
Before each pickup the overhead camera reads where the tile lies, and the arm sets it back on its outline from there. You're asked to
straighten one only if it's over 8 mm off, turned over 10° or the camera can't find it; with `--no-view` there's no camera, so after every two pickups.
If every tile laid but one is skipped or given up, the lot stops there: a tile on its own isn't collected.
A tile is laid one of two ways: face
down where the layout's face-up tile would lie (flipped sideways about its long edge, the top of its picture at the same end), or
that turned 180° on the mat. Which way up the camera sees each depends on the poses, so after the session's first hold it shows that photo
and asks whether the picture reads right way up (`u`, recorded as `upright`) or upside down (`d`, `turned`), and labels every later hold
from the answer (`u` or `d`, then Enter). A miss, a drop or an unreachable spot stops that tile and asks you.
Where to lay the tiles comes up as a live RealSense window, as in `layout.py`: every tile's outline with its name in it, and the short
end where the top of its picture goes drawn thick in yellow (`--layout-top far|near` says which end of a spot a face-up layout
tile's picture points to; `far` = away from the robot, which is a guess until you check it on one tile). The detector can't see a
face-down tile, so nothing turns green: line it up by eye. Space/Enter = all laid, `s` skips the lot (leave one tile out with `--tiles`), `q` quits; the window closes before the arm
moves. After a miss, or a tile lost on the way to a pose, a window opens for just that tile and laying (its end marked TOP) to put
it back by hand: Space/Enter tries again, `s` skips the tile, `q` quits. `--no-view` (and `--sim`) use a terminal prompt instead
and don't open the RealSense. Other options: `--tiles` (default every tile name, flowers too; a name that isn't one fails at once), `--target-holds` (6), `--layout` (`even-hand14-fwd`),
`--hover-lower-mm` (as `bench.py`'s, for a spot where the policy closes high), `--spots` (which spots, filled in the order given; default all of the layout's, the far row first), `--max-misses` (2: that many misses in a row on a spot and
it sits out the rest of its lot, instead of asking forever), `--rounds` (at most this many pickups of each tile each way up in this run; default all that are short), `--poses A,B` (saved poses to use instead of the reading pose), `--frames` per pose (3), `--settle-s`, `--gap-s`, `--seed`, `--policy`. Photos and
`holdup_shot` events (with `source: arm` and each frame's pose) go to `sessions/<time>_holdup/`, which `base_cam_train.py` reads. A
run of every tile is 3 lots of up to 14: quit with `q` whenever, and the next run carries on from what's saved.

**Counting and checking the base camera photos** (`base_cam_review.py`, no arm, no GPU). A hold's name is the tile you said you
laid on that spot, so a tile laid on the wrong spot, or one that slipped out of view, would teach the reader a wrong answer.

```
python scripts/base_cam_review.py --counts           # per tile: holds each way up, photos, sessions, light, reviewed, short of 6
python scripts/base_cam_review.py                    # review every name's photos not yet reviewed
python scripts/base_cam_review.py --name 3C --only   # one name
python scripts/base_cam_review.py --all              # reviewed ones too (a photo marked wrong with no name shows under its filed name)
python scripts/base_cam_review.py --play             # only the holds face-down play saved, which wait for this before training
python scripts/base_cam_review.py --wrong            # only the photos marked wrong with no name, to name them
```

Holds from `play_face_down.py` are filed under the name the hand used: yours, or, unattended, the reader's own read (the caption
says "reader's read"). None of them is trained on or counted until it has a verdict here. `--counts` shows the reviewed ones as
`play` (way up unknown, so not in `short`) and the rest as `waiting`.

`--counts` lists the playable tiles fewest holds first (a tile never collected at the top), then the flowers (collected, never
played), and names the sessions from before interleaving it leaves out. Daylight is in holds: `b` bright, `d` dim, `n` none.
`--target-holds` (6) sets what "short" counts against. The window shows one name at a time, one row per tile laid on one spot in one
arrangement (each hold there, every pose, cropped to the pose's tile box as the reader sees it). Click a photo to mark it wrong,
click a row's label for the whole row (a wrong tile laid is wrong in all of them), right-click to give it its right name (type it in the
window and Enter; nothing typed: just wrong; `X`: no tile visible, for a hold whose tile slipped out of view, which can't be named;
Esc: never mind), Shift+click for the whole frame. Space marks the page's unmarked photos ok and moves on; `p` back, `]` `[` change
name, `q` quits. Past the last page, the window goes on to just the photos you marked wrong with no name, so you can mark quickly and
name them after (`q` leaves them for `--wrong`). A hold marked no tile visible ends its hand as not verified in `status.py` (never clean,
and it can't be voided): whether its name was right can't be told from its photos, and no rename can fix that. A verdict on a pose's photo goes for its other frames. Way up isn't reviewed (the reader learns names only).
`--all-sessions` adds the sessions from before interleaving (nothing trains on them). Each verdict is a line in
`data/holdup_review.jsonl` (it merges by union; push it with `python scripts/push_session_data.py`, which the window's end reminds
you of while verdicts aren't committed), and `base_cam_train.py` and `base_cam_collect.py`'s counts read the photos
through it: a renamed hold counts under its right name, a photo marked wrong without one is left out. The window and the log are
shared with `wrist_review.py` (`mahjong/photo_review.py`).

### A hand against the robot: `scripts/play_match.py`

The robot plays its hand face down as `play_face_down.py` does (`scripts/match_arm.py`, which isn't run by itself; same slots, wall station and drop zone); you play yours
from your own wall. Run on the arm once (2027-01-01); the arm drawing in your turn and the moving drop zone only on the simulated one. Before the first hand: `play_face_down.py` runs, and the drop zone and discard pose are taught.

```
python scripts/play_match.py                        # on the arm, the default policy: opens the page
python scripts/play_match.py --policy scripted_pick # the pick with no learning (--no-look: without the overhead camera's reading)
python scripts/play_match.py --resume               # carry on the latest stopped hand, from the start of the step it was in
python scripts/play_match.py --sim                  # no hardware: the computer deals, and the page shows you your tiles
python scripts/play_match.py --sim --misread 0.05   # the robot reads 1 tile in 20 wrong (--unread 0.05: can't read it)
```

- **Laying the robot's tiles roughly** (the menu's "Laying the robot's tiles", only with `--policy scripted_pick` and its look; the default is still one tile on each outline).
  Put 13 down green side up in the light blue outline, long side more or less away from the robot, two fingers between tiles side by side and one between their ends, and press the
  button. The overhead camera counts them, and says which it can't read or the arm can't reach (tiles turned over 30 degrees, and at the robot's left any turned far clockwise). Then the arm takes each to a slot near it,
  reading it on the way, and looks at the table again before every one, while you build the walls and your hand **on your own side**. At the end the page asks you to lay any it couldn't
  get at (on average about 1 hand in 10, in a simulation of the plan), then for the robot's wall, which stands beside S1 and S2, so not before. **Not run on the arm yet.** To try the
  sorting alone: press Stop at "Build the robot's wall"; the terminal says how far off the slots the tiles landed.
- **Tiles the robot can't use** (from a suit left out, or unread) are swapped in one go: the page names their slots.
- **Discards, on the table** (the menu's default; "In a container" works as in `play_face_down.py`). The robot drops its discard, from about 7 cm up, on its own spot in the
  discard area (the page's live picture outlines both). The page names it as soon as it's chosen, so you can answer while the arm brings it. Once the arm has folded, turn it face up
  and move it off the spot, wherever you like out of the arm's way: it needn't stay in the area. Nothing checks that you did: the next one is dropped there all the same, and may land on it.
  Don't let three pile up there: the arm lets go only about 7 cm up.
- **Your turn.** Draw from your own wall, lay your discard face up in that area, off the robot's spot, take your hands away and press "I've discarded": the overhead camera
  names it, and asks only if it can't tell, or isn't sure and the robot would take that tile. What it took yours for is on the page with the robot's next discard, and "My 5D is another tile" puts it right. Only the newest has to be there: older ones can go anywhere out of the arm's way, and the new one can lie where your last one was.
  It asks about a kind already thrown when the earlier one is out of view or lay in the same place. Keep your melds and your wall out of the area. A discard it named wrong: "Name my discard myself", or "My discard isn't 5C" once the robot takes it.
- **The arm moves during your turn**: it draws the robot's next tile while you play, and the page says so. Keep your hands on your side and in the discard area, clear of the robot's
  tiles and its wall (which is on your side if you sit at its left); Stop (or Esc) stops it. The robot doesn't go by that tile until its turn: it decides on your discard first. When its wall needs the next stack, the same page asks: lay it and take your hands away. **The arm moves
  by itself** once the camera has seen the stack stand there for 1.5 s with nothing moving round the wall (it can't see a hand that holds still). "The robot's stack is laid" does the same, and is the only way if you sit at its left.
  Leave it and the arm draws after your turn. With a discard container it always waits for your turn to end: you'd be reaching where the arm goes.
- **The drop zone moves.** A tile the robot keeps stays where it was set down, and the place its discard came from is the next drop zone. The page's map and outlines follow.
- **The robot takes your discard.** The page marks which of its tiles to turn up, on a map drawn from where you sit: you or the operator turn them face up
  and check them (they stay there). The arm throws a tile, and you lay yours face up in the gap it leaves (the page marks it). A kong's fourth tile you put aside.
- **When the arm needs a hand** (a miss, the next stack on the wall) the page says what to do, over the live picture from above with the outlines.
- **Stop** (or Esc) stops the arm where it is, sets a held tile down (a drawn one on the drop zone, any other where it was), and folds it. `--resume` says how the table should be first.
- **Which tiles.** Leave out characters, dots, bamboo or honours for a shorter game; at least two of the four stay. With two suits' tiles out each wall is much
  shorter (55 tiles each with everything, 19 with one suit and the honours). Take those tiles out of the set before you shuffle.
- **At the end** you turn up the robot's tiles and say which it had wrong. Every tile it read is filed for `base_cam_review.py --play`.
- **The page** says whose turn it is, who has to do what, and has the buttons for it. There's only this one; it never gets the robot's tiles.
- **Table.** "You and the robot": nothing on the page or in the terminal gives its tiles away, and a tile it can't read is discarded for you to name. "With an operator":
  someone at the terminal, out of the player's sight, checks every tile the robot reads, the starting 13 first (the game waits for that): Enter if it's right, or its name
  (`S3=5C S9=EW` for the hand; the photos are in the session's `hand_check.jpg`, a drawn tile's in `tile_check.jpg`). `q` there stops the hand. Don't open those, `session.log`, `checkpoint.json` or `events.jsonl` mid-hand if you're playing.
- **Rules.** Chicken hand: any complete hand wins. Hong Kong: a minimum of faan (points, 1 to start with), chow and seven pairs on or off. No flowers. `mahjong/rules.py` says what scores.
- **The robot's five-pairs rule** (in the menu, on unless you turn it off): it goes for seven pairs only once it holds five pairs, as that hand can't claim your discards. Off, it goes for
  seven pairs whenever that looks closest. With a minimum of 3 faan it's off either way: seven pairs is then one of its few ways to win. It changes only how the robot plays, not what wins: your seven pairs still count.
- **Each robot discard waits for you**: Pass, Chow, Pong, Kong or Win. Under "Something wrong?", "It isn't 7C" puts its name right, and the other button does that for any tile thrown before and for your melds.
- **A claim or win by the robot is checked by you**: say which tile is another one, and the claim is undone. Those count as its silent errors.
- **Stop** (or Esc) stops the hand. `--port N` fixes the page's address, `--no-browser` only prints it, `--seed N` deals the same tiles again.

The page works on this computer only. `events.jsonl` and `checkpoint.json` in `sessions/<time>_match/` have the robot's tiles in them.

### Blurring faces in the base camera's photos

The base camera looks out over the room, so a person near it is in the photos. Everything the base camera saves is blurred as it is
saved (`mahjong/privacy.py`: the hold-up photos, `view_check.jpg`, the dry run's base frames, `teleop_view.py`'s base captures), with
a pose model in `assets/yolo11n-pose.pt` (Ultralytics' public yolo11n-pose weights, 6 MB, CPU). The scripts stop before touching
hardware if the file is missing and print the `curl` that fetches it. For photos already on disk:

```
python scripts/blur_faces.py                          # dry run over every session: counts, and a sheet of what would change
python scripts/blur_faces.py --apply                  # rewrite them blurred (the originals are not kept)
python scripts/blur_faces.py sessions/<time>_holdup --sheet /tmp/faces.jpg
```

`blur_faces.py` covers `photos/**`, `view_check.jpg`, `dry_run/*_base.jpg` and `captures/*_base.jpg` of each session; it changes nothing
without `--apply` and always writes a sheet of the photos it flagged, as they would look. Look through it, and through some photos it
did not flag: it lowers the chance of a face in a photo, it doesn't rule it out. A person anywhere near the camera is found, even
turned away or half out of the frame, and where too little of the head shows the top of their box is blurred. A "person" covering more
than 65% of the frame is ignored, because the held tile seen close up passes for one (it was blurred whole on the first try).
Haar face detection, tried first, blurred the printing on the tile and still missed faces.

## The tile detector: photos, labels, exam, retraining

The RealSense finds tiles with a YOLO detector (`assets/tile_detector.pt`). It was trained in July on
a different table and room, so it sometimes misses a tile or gives it the wrong name. Improving it is
a loop:

```
capture_frames.py / bench.py  →  mine_frames.py  →  Roboflow  →  train_detector.py  →  detector_eval.py
 save what it saw                 pick + pre-label     correct      fine-tune             score on the exam
```

**1. Photos.** Every bench scan saves its 5 frames, the depth image and every box YOLO found (down to
0.25 confidence) in `sessions/<session>/scans/<n>_<label>/`. `capture_frames.py` does the same without
the arm: a live view with the detector's boxes (green at or above the 0.5 cut, amber below), space
takes a scan, `l` says the lighting changed, `q` quits. The keys and what to change before each scan
are on screen, and under the view a panel counts every tile name scanned so far (as the detector read
it): red none yet, amber below `--target` (default 3), green there. A scan whose tiles barely moved
since the last one is flagged in amber: move or swap 5-8 tiles before the next.

```
python scripts/capture_frames.py             # photos to train on
python scripts/capture_frames.py --exam      # photos for the exam (one session per lighting)
python scripts/capture_frames.py --target 5  # aim for 5 of each name
```

Good captures: 12-15 face-up tiles from several suits across the whole mat (edges and corners too),
one or two scans per arrangement, and a changed scene before every scan (move or swap tiles, turn a
few, push some together). Many scans of one unchanged scene add little: they're near copies.

**2. The exam.** A fixed set of labelled photos of the current scene that is **never trained on**, so
scores mean something. Its sessions are listed in `data/detector_exam.json` (commit it). Take one
`--exam` session per lighting (daylight, lamp, ceiling lights), about 40-60 scans in all, with tile
arrangements of their own. Export them with `mine_frames.py --exam`, drag the whole export folder
(with its `data.yaml`) into a **separate** Roboflow project, label them, and download that as a YOLO
export with no augmentation and no resize (e.g. to `data/detector/exam_labelled/`).
Score the live detector first: that's the baseline.

```
python scripts/detector_eval.py --exam-dir data/detector/exam_labelled                # the live detector
python scripts/detector_eval.py --exam-dir data/detector/exam_labelled --by lighting     # or --by session
python scripts/detector_eval.py --exam-dir data/detector/exam_labelled --ignore flowers   # tiles that matter for play
python scripts/detector_eval.py --exam-dir data/detector/exam_labelled --weights outputs/detector/v2/weights/best.pt --against assets/tile_detector.pt
```

It reports **found** (labelled tiles it put a box on), **named right** (of those found), **right
overall** (found and named right: the tile accuracy), missed tiles, extra boxes on nothing, and its
commonest mix-ups (e.g. `4D->5D x6`; `--mixups N` prints N, default 8). `--ignore flowers` (or names, e.g. `flowers,EW`) leaves those
tiles out: boxes on them count for nothing, while another tile read as one is still a mix-up. A label
drawn twice on one tile is merged and listed, so you can delete the copy in Roboflow. **Wrong names**
says how many found tiles it named wrong and the highest wrong-name rate the exam can't rule out (95%):
0 of 99 still allows 3%, so showing under 0.3% (what autonomous play needs) takes ~1000 exam tiles.
Scores are per frame and go in `data/detector_eval/` (`_without_<names>` when some are left out). Frames in the
folder that aren't from an exam session are left out.

Baseline (2026-10-27, live detector, exam v4: 15 frames, dim + lamp + ceiling lights): without
flowers 102 tiles, 85.3% found, 80.5% named right, **68.6% right overall**, no extra boxes. Mostly
neighbouring numbers within a suit (6/7C, 2/3C, 5/8C, 3D/5D, 2/3/4B).

Current exam (Roboflow v7, downloaded to `data/detector/exam_v7`): 103 frames over 4 capture sessions, 48 of them on the
standard mat, where the live detector gets 80.9% right overall (`--by session` shows it).

To check a labelled set by eye, `label_sheets.py` makes one picture per tile name, of every box labelled with it. A wrong label is
the odd one out, and `lists.txt` beside the sheets names each crop's file so you can fix it in Roboflow:

```
python scripts/label_sheets.py data/detector/exam_20261104_mat_all             # into <folder>_sheets/
python scripts/label_sheets.py data/detector/exam_20261104_mat_all --names 2C,3C --out /tmp/sheets
```

**3. Mining and retraining.** `mine_frames.py` picks the frames worth labelling: a tile whose name
changed across a scan's 5 frames (flicker), a tile seen in some frames and not others (dropout), a
tile below 0.7 confidence (low), or a scan you called a detection glitch at the bench. `--all` adds a
plain frame from every other scan (up to `--per-session`, default 15), since the detector has never
seen this scene at all. Exam and simulated sessions are never exported for training.

```
python scripts/mine_frames.py --list                    # what it would take
python scripts/mine_frames.py --all --since 20261027    # export to data/detector/mined_<time>/
python scripts/mine_frames.py --all 20261027_213821_capture   # one session, by folder or name
```

An export is laid out as Roboflow's own YOLO export: `data.yaml` (the label map Roboflow asks for) and
`train/images/` + `train/labels/` (`test/` for the exam), the labels being the detector's own boxes
as a start (one box per tile: where the detector read a tile as two names, only the surer one). **Drag
the whole export folder into Roboflow's upload, not just the images**, for the training project (the
July project, "Mahjong tiles on table"). Why each frame was picked is in `<export>_manifest.csv` beside
the folder. Correct the boxes, make a new dataset version (no augmentation: the training adds its
own), and download it as a YOLO export.

Then re-split it by scene. Roboflow splits frame by frame, and the July frames were each shot at 4
exposures, so the same scene sat in train and valid (134 of v4's 182 valid frames): the valid score
then says nothing and `best.pt` is picked on it. `split_by_scene.py` pools the export's splits, groups
frames by their labels (same names in the same places), and deals whole scenes to valid (`--valid`,
default 20%, for the July frames and the session frames apart). It also keeps only the 38 tile names
(`aruco_marker` would change the model's head), merges a label drawn twice, and leaves out (and lists)
any frame with two names on one tile, for you to fix in Roboflow.

```
python scripts/split_by_scene.py --data "data/detector/<download>/data.yaml" --out data/detector/train_v5 --list
python scripts/split_by_scene.py --data "data/detector/<download>/data.yaml" --out data/detector/train_v5
python scripts/train_detector.py --data data/detector/train_v5/data.yaml --name v5 --dry-run   # counts, exam check
python scripts/train_detector.py --data data/detector/train_v5/data.yaml --name v5             # GPU
# --start WEIGHTS (default: the live ones), --epochs N (default 40), --batch N (default 6, GPU memory at imgsz 1280)
python scripts/detector_eval.py --exam-dir data/detector/exam_labelled --weights outputs/detector/v5/weights/best.pt --against assets/tile_detector.pt
```

v4 (2026-10-27: the July frames + 21 of the current scene, split by Roboflow) lost to the live detector
on the exam, 52.4% vs 66.7% right overall: it named 93% of what it found right but found only 56%,
less sure of the current scene the longer it trained (95% of its frames were July ones).

backs_v4 (2026-12-29, live since: `tile_detector@a2d607bd`): backs_v3's start + 62 frames of turned backs (38 from the scripted runs of
2026-12-27, 24 captured in daylight, dim daylight and lamp light; Roboflow training v11, split with `--seed 3` so the three captures
stay in train). On the exam (test project v10, 141 frames): turned backs called back **95.0% under the lamp (backs_v3: 20.0%) and 98.4%
in daylight (60.3%)**, all backs 98.8% (80.9%), 0.01 false backs per face-up frame. Face tiles 96.7% right overall (95.7%), without
flowers **98.0%** (97.2%); 1F read as 3F more often (7 vs 2). It names some tiles in the discard container. Not yet run on the arm.

backs_v3 (2026-11-16, live until backs_v4: `tile_detector@f4392437`): v8's start + the face-down captures of 2026-11-14 (Roboflow training
v10), with the `back` class. On the exam (test project v9): backs called back 98.9% on the standard mat and 97.4% on green paper, 0
false backs, back centres within 1mm of face centres. Face tiles **96.1% right overall vs v8's 97.1%** (without flowers 97.7% vs
98.7%): the owner took that drop to see backs (2026-11-16), to be won back with hard examples from play. Worst: 7C, 1F, 3C, 5C, 3D, 7D.

v8 (2026-11-04, live until backs_v3: `tile_detector@47bbd02d`): v7x3's training set + 93 frames of a played hand (`hand_frames.py --onto`, no
repeats: they're near copies already). On the exam, without flowers: **98.8% right overall** (v7x3: 97.6%), **98.3% on the standard
mat** (v7x3: 96.8%). Box centres moved a median 0.16 px, at most 0.76. Not yet run on the arm.

v7x3 (2026-11-04, live until v8: `tile_detector@24a163b4`): v6's frames + 61 of the standard mat (Roboflow training v7, split by
scene, session frames repeated 3× in train). On the current exam, without flowers: **97.6% right overall** (v6x3: 86.2%), and
**96.8% on the standard mat** (v6x3: 80.9%). Box centres moved a median 0.1-0.15 px. Not yet run on the arm.

v6x3 (2026-10-28, live until v7x3: `tile_detector@0c4b15eb`): v6 = the July frames + 190 session frames
(capture and bench scans), split by scene, with the session frames repeated 3× in train. Without
flowers 97.1% found, 100% named right, **97.1% right overall** (was 68.6%); with flowers 94.4% (was
66.7%). v6 without the repeats: 95.1% / 90.5% (its misses were 1F/3F). No training frame shares more
than 17% of an exam frame's tiles, so this isn't a leak. Box centres moved < 0.1 px against the old
weights (the hover correction holds).

The exam scores Roboflow's re-encoded copies of the frames: on the session's own frames (what the
robot sees) the old weights got 81% right, not 69%, so absolute numbers undersell every detector; the
comparisons hold, since both score on the same copies.

`train_detector.py` starts from the live weights with their July recipe (1280 px, no mirror flips: a
mirrored tile face isn't a real tile) and refuses a dataset with any exam frame in it. Ship the new
weights only if they beat the old ones on the exam: copy `best.pt` to `assets/tile_detector.pt` and
commit it with the scores. Exports and downloads under `data/detector/` aren't in git; Roboflow keeps
the labels.

**Frames a person already named.** `scripts/hand_frames.py` labels a played hand's or a bench's frames from a person's answers
(names) and the detector's boxes, so they don't need correcting in Roboflow (`mahjong/hand_truth.py`):

```
python scripts/hand_frames.py 20261104_183142_play                                     # per tile: right, wrong, missed
python scripts/hand_frames.py 20261104_183142_play --out data/detector/train_v8 --onto data/detector/train_v7x3
python scripts/hand_frames.py 20261104_150542_bench --weights NEW.pt --against assets/tile_detector.pt
# --sessions-dir DIR (from a worktree), --per-arrangement N (default 2), --per-hard-name N (default 40)
```

### Teaching the detector tile backs

The live weights box no tile backs, even at 1% confidence, so face-down scripts aim at saved positions and nothing sees a back
move or land. A 39th class, `back` (`config.BACK`), fixes that: a back box says a tile is there and which way up, never which
tile (play and the name ledger give it no votes). With it, `bench.py --face-down` finds each back, checks landings, and runs
`--unattended`. A back box under 3mm above the table is mat pattern and dropped (`config.BACK_MIN_HEIGHT_M`).

1. **Capture** (RealSense only, no arm): lay `even-hand14` GREEN side up to the layout's outlines (`layout.py` shows them face up;
   place, then flip) and `capture_frames.py`: 2-3 arrangements per light, some spots left face up, some backs turned or nudged,
   a short wall. Then one more session with `--exam` and arrangements of its own, plus a few frames of the empty mat.
2. **Export pre-labelled**: each scan's frame 0, with a back box at every spot that has no face box on it. Scans saved before
   2026-11-13 lack the camera this needs and are refused.
   ```
   python scripts/mine_frames.py 20261113_101500_capture --backs-layout even-hand14
   python scripts/mine_frames.py 20261113_104000_capture --backs-layout even-hand14 --exam
   ```
   Correct the boxes in Roboflow (a back you nudged off its spot; an empty spot that got a box): training frames to the training
   project, the exam to its own. List the exam session in `data/detector_exam.json` as usual.
3. **Split and train** with the class kept (`--with-backs`; without it the back labels are dropped). The new head has one more
   class than the live weights; the rest carries over from `--start`. Face-down frames are split by capture session, a share to valid like the other frames, and
   `train_detector.py` refuses a split that leaves a class with no training boxes.
   ```
   python scripts/split_by_scene.py --data "data/detector/<download>/data.yaml" --out data/detector/train_backs --with-backs
   python scripts/train_detector.py --data data/detector/train_backs/data.yaml --name backs_v1 --dry-run
   ```
4. **The gate, set before training**: on the face-down exam at least 95% of backs found; on the face-up exam no more than 1 false
   back per 5 frames and right overall no worse than the live weights (`detector_eval.py --against`). Only then copy `best.pt`
   to `assets/tile_detector.pt`. `detector_eval.py` prints both numbers per group with pass/FAIL (`backs`: labelled, boxed,
   called back, false backs per frame), the face tiles scored alone (`faces only`, so the live weights compare fairly), and,
   for tiles scanned face up and then flipped in place a scan apart, how far the back box's centre sits from the face box's
   on the table (median within 2mm along x and y, as seen in the exam sessions not marked `"tiles_moved": true` in `data/detector_exam.json` (mark one whose tiles you moved between scans), and over all of them with the hand's own move taken out, and 90% of tiles within 4mm once that move,
   read from the labels, is taken out, over at least 8 tiles in unmarked sessions; each tile counted once). From a worktree, pass
   `--sessions-dir` (the main checkout's `sessions/`): the check needs each scan's saved camera. Passing that last check is what lets the bench
   fit face-down hover and return samples (saved as `data/detector_eval/weights@<hash>_back_centres.json`).
   ```
   python scripts/detector_eval.py --exam-dir data/detector/<exam download> --weights outputs/detector/backs_v1/weights/best.pt --against assets/tile_detector.pt --by session
   ```
5. **On the arm**: one attended `bench.py --face-down --layout even-hand14 --trials 2`, then `bump_report.py`: the scans' calls should
   agree with yours. Then `--unattended`.

**4. Wrist-camera photos (for a name check at the hover).** The wrist camera sees a tile from ~4 cm at
the hover, far sharper than the RealSense. `wrist_capture.py` collects photos to train a check there:
it scans the mat, lists the tiles left to right with the detector's names (numbered on the RealSense
view) for you to confirm, then hovers over each one `--views` times (default 8): the first centred at
40 mm, the rest moved by up to `--jitter-mm` (8), at heights cycled from `--clearances-mm` (40,55,70)
and the wrist rolled by up to `--roll-deg` (15). It never touches a tile. When the set is done the arm
rests, the terminal rings (plus a desktop notification), and it prints every name's wrist views at the
hover from all sources (its own sessions, bench attempts' first frames and hover photos, recorded episodes) and which
are still below `--target` (10); put down a new set and press Enter. A wrist camera that stops giving
frames is reopened and the view taken again (as the bench and record.py do).

```
python scripts/wrist_capture.py                      # until you press q at a set change
python scripts/wrist_capture.py --views 12 --sets 3
python scripts/wrist_capture.py --sim --sets 1       # no hardware
```

Also `--frames N` (wrist frames saved per view, default 2), `--seed N` (the jitter and roll), `--no-view`
(no RealSense / wrist windows), `--empty LAYOUT` (the same hovers over the layout's bare spots, for the back check: lay
face-down tiles on some spots and leave the rest bare; the scan lists spots with no tile within 35mm, `-S3` leaves one out,
and the photos go in `wrist_empty/`, never in the name check's `wrist/`).

At the names prompt: Enter starts, `3=2C` renames tile 3, `-3` leaves it out, `r` scans again, `q`
quits. Photos land in `sessions/<time>_wrist/wrist/<NAME>/` (one folder per name), with a `wrist_view`
event per view. A view takes ~8 s, so 8 views of 13 tiles is ~15 minutes a set. As of 2026-10-28 the
recordings and bench runs had no wrist views of 1-5C, 7-9C, the flowers, 1B or 5B: put those down first.

**Checking the wrist photos.** A photo's name came from the detector (you confirm it in wrist_capture,
not at the bench), so a misdetected tile's photos can slip in under the wrong name. `wrist_review.py`
shows each name's photos, one row per physical tile (all its views), with the bench attempts' hover
frames packed by session. Click a photo to mark it wrong, click a row's label for the whole tile,
right-click to give it its right name (typed in the window, Enter: a 2C filed as 3C becomes a 2C photo; `X`: no tile visible),
Shift+click to see it at full size (several tiles are in view; the one between the jaws is the one).
Space marks the page's unmarked photos ok and moves on; `p` back, `]` `[` change name, `q` quits.

```
python scripts/wrist_review.py                  # every name, what isn't reviewed yet
python scripts/wrist_review.py --name 3C --only
python scripts/wrist_review.py --all            # reviewed photos too
python scripts/wrist_review.py --wrong          # only the photos marked wrong with no name, to name them
```

Nothing is moved or deleted: the photos stay in their sessions (the record), and each verdict is a
line in `data/wrist_review.jsonl` (it merges by union; push it with `python scripts/push_session_data.py`, which the window's end
reminds you of while verdicts aren't committed). The counts in wrist_capture.py and
any training set read the photos through it (`mahjong/wrist_photos.py`): a renamed photo counts under
its right name, one marked wrong without a name doesn't count.

## Where things stand: `scripts/status.py`

Reads the state from the files that decide it, so it can't go stale the way a doc does:

```
python scripts/status.py
python scripts/status.py --set-default pickup_mat_cl_v5 --evidence "sessions/20261101_100000_bench: hand14 paired with v4, 40/40 vs 38/40" --why "fewer S12 misses"
```

It prints this checkout against origin/main (and warns if it's behind or has uncommitted code), the default
policy with the evidence it was chosen on, every registered policy's bench total over all real sessions (`--sim` runs left out), the eval
sets and detector exam, the layouts and their notes, the drop zone and whether the bench has checked a pickup
there, the worst-read tiles on the standard surface (`name_report.py`), and how many merged branches are waiting to be
closed.

**Changing the default policy**: on a branch, never on `main`, always with `--set-default ID --evidence ...` (and `--why`;
`--since YYYY-MM-DD` for a decision made earlier). It writes a `default_note` next to the default in `data/policies.json`; a
test fails if the default changes without one. It then lists what still names the old default: this file's policy list's
`(default: ...)`, `record.py --policy` DAgger examples in this file and CLAUDE.md, and ROADMAP.md's status table. The
pre-commit tests fail until all agree, so change them in the same branch, commit them with `data/policies.json`, and merge
the PR with `merge_pr.py`. Changed alone on `main` (2026-11-06), the default could be neither committed (the docs tests) nor
pulled past (merge_pr.py stops on uncommitted changes to a file the PR also changes).

Every hardware session also warns at its start if the checkout is behind origin/main (as last fetched), has
uncommitted code, or is a worktree, and logs that in `session_start`.

**Owed and overdue** (`mahjong/owed.py`), in `status.py` and as `OWED:` lines at the start of every real hardware session: the
default policy if it hasn't passed a scorecard check on the standard setup since it became the default; a policy registered after
the default that ROADMAP.md doesn't name, or a status table dated before the default changed; merged branches not closed; and how
many invariants still say "Unconfirmed". They're reminders, never blocks: written down once, these went unseen for days.

## Approving merges: `scripts/merge_pr.py`

Branches (usually Claude's, each in a worktree) come back as draft PRs. You approve each one from the main
checkout:

```
python scripts/merge_pr.py              # open PRs, and merged branches/worktrees not cleaned up yet
python scripts/merge_pr.py 34           # check PR 34, ask, merge, pull main, test, clean up its branch
python scripts/merge_pr.py 34 --slow    # also the GPU tests on the merged tree (automatic if policy.py/dataset.py changed)
python scripts/merge_pr.py --close      # clean up every merged branch (asks first)
python scripts/merge_pr.py --review     # start the post-merge review of what's merged since the last one
```

What `merge_pr.py 34` shows you before it asks:
1. The PR's description, and which of its sections are missing: **What changed**, **Files**, **Overlaps**,
   **Unverified on the arm** (what to try on hardware after merging), and **Review** if the PR changes play, bench,
   the arm or policy (`REVIEW_FILES`): what `/code-review` found and what was done. Without one it asks before going on.
2. Files both `main` and the branch changed since the branch started, and any function, constant or option
   added on **both** sides. Git merges those without a conflict, and that's how duplicate options and
   helpers broke `record.py` on 2026-10-23. If it lists one, ask Claude to reconcile before you say yes.
3. The tests on `main` + the branch merged together, in a scratch folder. If they fail, or the merge
   conflicts, it stops: ask Claude to merge `main` into the branch and fix it.

On `y` it merges on GitHub, pulls `main` into this checkout (hardware runs here), reruns the fast tests on
it, and cleans up: the branch's worktree's `sessions/` are moved into this checkout's, then the worktree,
the local branch and the GitHub branch are deleted. A worktree that needs something from you first is left alone, with the reason: uncommitted changes, a session
folder already here under the same name, or a lock (a Claude session keeps its worktree locked until it's ended, even
when its work is finished; the message gives the `git worktree unlock` command). `--close` does the same for anything merged
earlier, going past the ones it leaves, and asks separately about branches whose PR was closed without merging (printing
the commit they can be recovered from).

Don't merge on GitHub's page: it runs no tests, and this checkout stays behind.

If it stops after the merge on GitHub (the pull failed, say), run the same `merge_pr.py N` again: it picks up from the pull,
tests `main`, closes the branch, and says so once there's nothing left to do.
A PR built on another PR's branch (stacked) is refused until that one merges: merged first, it would land on that branch, not `main`.

It stops before asking, with nothing changed, if the pull after the merge would fail: `main` here has commits GitHub doesn't, or
the PR changes a data file with uncommitted changes here. Uncommitted data the PR doesn't touch is fine.

### The merge queue: `merge_pr.py --auto`

Claude sessions merge their own PRs through the queue once their checks pass (`/hand-back`); a person merges only decisions.

```
python scripts/merge_pr.py --auto          # every open, ready PR, oldest first; asks nothing
python scripts/merge_pr.py --auto 34       # just PR 34 (exit 1 if it didn't merge, with why)
```

For each PR, in order, each a refusal rather than a warning:
1. **A decision waits for you**: a change to `data/eval_split.json`, `data/detector_exam.json`, `data/name_check_exam.json`,
   `data/standard_setup.json`, `docs/scorecard.md`, `mahjong/scorecard.py`, installed weights (`assets/*.pt`) or the default policy in
   `data/policies.json` (registering one is fine), or a PR labelled `owner`. It gets the `needs-owner` label; `status.py` lists those,
   and you merge them with `merge_pr.py N` as before.
2. **The description is finished**: every section has something under it (a template comment doesn't count), and a PR changing play,
   bench, the arm or policy (`REVIEW_FILES`) has `## Review` saying what `/code-review` found and what was done.
3. **Nothing was added on both sides** (the same function, constant or option on `main` and the branch).
4. **The merged tree passes**: `main` + the branch in a scratch worktree, the fast tests (the slow ones too if `policy.py` or
   `dataset.py` changed), then `bench.py --sim --unattended` and `play.py --sim`. Every simulated arm command in all of them goes
   through the motion watchdog (`mahjong/motion_watch.py`).
5. **It merges the head it tested** (`--match-head-commit`), and if `main` moved while it tested, it tests the new `main` again.

A PR that fails a check gets the output as a comment and goes back to draft. One queue runs at a time (a lock in the git dir).
After a merge it pulls this checkout, unless an arm script is running here: then it leaves it, the checkout's warnings say it's
behind, and the next run pulls. When a batch that merged something leaves nothing ready, it starts the post-merge review in the
background, on your claude.ai login (no API key, so no extra cost; it uses your plan's limits, ~150 calls).

Closing a branch first moves any PR built on it onto `main` (GitHub closed #109 when #80's branch was deleted under it).

### Reviewing a batch of merges

Tests catch breakage, and the bugs that cost time passed them. So a batch of merges gets a review in a fresh context, before the next
hardware session. Once no PR is left open, `merge_pr.py N` offers to start it. Until a review merges, `status.py` and every hardware session
say how many merged PRs it hasn't seen.

```
python scripts/merge_pr.py --review                 # start it in the background; `claude agents` shows it, and it ends in a draft PR
/post-merge-review                                  # the same from inside Claude Code; add "findings only" to change nothing
python scripts/review_brief.py                      # what it starts from: merges, overlaps, ruff, copied functions, tests, sim runs
python scripts/review_brief.py --range A..B --no-run  # any range, without the tests and sim runs
```

It's approved like any PR. It fixes what's clearly a bug or a copy, and lists anything needing your judgement (thresholds, gates, the default policy)
without changing it. Merging its PR is what marks the range reviewed (`data/post_merge_reviews.jsonl`).

**Is the reviewer any good?** `scripts/review_backtest.py` runs it on old merges whose real bugs are known, in a copy of the repo as it stood then.

```
python scripts/review_backtest.py run consolidation-10-28   # one case; --model sonnet uses far less of your plan
python scripts/review_backtest.py score               # a separate model grades new runs against data/review_backtest/cases.json
python scripts/review_backtest.py table               # every run: hits, partials, extras, minutes, calls
```

**It uses your Claude plan's limits, and each run is as big as a real review (~150 calls), so it isn't a routine check.** It never bills an API key (nor does `--review`). Run one case when you want the number, not all three. Unplug the LeKiwi board's USB cable first and leave it out until the run ends: the old code may lack today's arm check, so `run` won't start with it plugged in. A real bug a later review finds goes in as a new case.

### Data files and merging

The arm's scripts append to files in `data/` as they run, so this checkout is often "dirty" with data. That's normal.

| What | Where it goes | When |
|---|---|---|
| Code, docs, anything a person reviews | a branch and a PR, merged with `merge_pr.py` | when it's ready |
| Samples the scripts log (`hover_corrections.jsonl`, `return_corrections.jsonl`, reviews) | straight to `main`, in one step below | after a hardware session |
| A decision (the default policy, exam lists, scores, new weights) | a PR, with its evidence; commit an exam list the session it's added, so no training can pick those frames up | when it's made |

Save a session's samples in one step, so a commit never sits on `main` here without being on GitHub. `scripts/push_session_data.py`
does it, from the main checkout after a hardware session:

```
python scripts/push_session_data.py               # shows the changed sample files, asks, commits "Samples from <latest session>", pulls, pushes
python scripts/push_session_data.py --dry-run     # only shows them
python scripts/push_session_data.py --session 20261113_100710_bench   # name another session in the message
```

The sample files are the ones `.gitattributes` merges by union, less `data/post_merge_reviews.jsonl` (a review's PR writes it); it
never adds anything else. `status.py` and each hardware session say when samples are waiting. By hand, the same is:

```
git add data/hover_corrections.jsonl data/return_corrections.jsonl data/wrist_review.jsonl data/holdup_review.jsonl
git commit -m "Samples from 20261104_150542_bench"
git pull --rebase --autostash origin main && git push origin main
```

Name only the files you mean to save, and don't start a merge between those commands. Branches don't carry samples: they reach
`main` from this checkout, where the hardware runs, and these files merge by union if two ever meet.

## Asking the local model: `piq`

`piq` is pi with a local Ollama model (gemma4 12B) and read-only tools, for quick questions about the docs, scripts and options that don't need Claude Code.
It can't run, edit or move anything. Run it from any checkout or worktree; it uses that checkout's `piq/` folder. What each file there is for, and how to install it:
`piq/README.md`.

```
piq                          # interactive
piq -p "what does --carry do in bench.py?" </dev/null     # one answer, then exit (the </dev/null matters when a tool has stdin open)
piq-check                    # is the setup on this machine still what it was verified as? (Ollama's limits, model and pi versions)
piq-check --ask              # re-run the model's regression questions (about 3 minutes, needs Ollama); stamps the setup as verified
```

`piq` prints a warning at launch if something drifted. Its prompt, skills and regression questions are in the repo and `tests/test_piq.py` keeps them true:
the script options and menu commands it tells the model about are generated from the code at every launch, so a new flag needs nothing; a doc heading or file
that `piq/` cites needs updating in the same branch, and `/hand-back` runs `piq-check --ask` when a branch changes `piq/`.

## Tests

```
python -m pytest -m "not slow" -n 8   # fast: motion, kinematics, correction, dataset trims, bench, docs (~11 s)
python -m pytest -m "not slow"        # the same without pytest-xdist (~45 s)
python -m pytest                      # everything; slow tests load policies and need the GPU
```

Git hooks run the fast tests on every commit and every merge (in parallel when pytest-xdist is installed:
`pip install pytest-xdist` in the lerobot env), so a broken invariant, or two branches that break each
other, can't be committed. Turn them on once per clone: `git config core.hooksPath scripts/hooks`.
`tests/test_piq.py` checks `piq/` (the local model's prompt, skills and questions) against the scripts and docs they cite.
`tests/test_docs.py` checks this file, README.md, CLAUDE.md and `.claude/rules/` against `data/` and the scripts: every option they
mention exists, every script has a section, the default policy and every registered one are named right.
`tests/test_code_health.py` runs ruff (`pip install ruff` in the lerobot env; rules in `ruff.toml`) and looks for functions copied whole between files. A
false alarm gets `# noqa: <rule>` with the reason on that line.
Merging worktrees: `merge_pr.py` above, and `.claude/rules/merging.md`.

Run the fast tests before calling a change hardware-ready (and the slow ones too if `policy.py` or
`dataset.py` changed). See `.claude/rules/` for the rules the code follows and why.
