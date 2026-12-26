# Next techniques to try (paused 2026-12-26: no compute to train)

Five ways to get past what ACT needs today (new demos after every change of setup), in the order to try them, and what was
learned offline about the first. To resume, start at "When compute is free". The default policy and bench totals are in
`python scripts/status.py`; the state of this plan is its row in ROADMAP.md.

## The finding: gripper motion survives the arm move better than joint motion

ACT predicts **joint deltas**: how far each joint turns from the hover. On 2026-12-10 the arm was moved forward on the base, and v13
went 11/28: the same joint deltas from a different arm shape brought the tip down less (`docs/invariant_notes.md`). A
**tool-relative** action says how the gripper moves from the hover ("down 35mm, out 5mm, roll 3 degrees"), and inverse kinematics
(IK, the maths from a gripper position to joint angles) finds the joints for the arm's shape that day.

**Test** (offline, nothing trained): moves recorded at the old position were replayed from the forward position's hovers both ways,
then compared with where the forward demos (`Yewy/mahjong_facedown_fwd`) closed. The pass mark, set before looking: the median height
error at least halves, and the 95% range of the ratio excludes 1.

| Old-position moves | Height error, joint | Height error, tool-relative | Ratio (95%) | With the 12-03 joint offsets |
|---|---|---|---|---|
| `Yewy/mahjong_facedown_daytime`, 49 demos | 11.5mm | 4.1mm | 0.36 (0.24-0.58) | 0.50 (0.40-0.63) |
| v13's successful bench picks | 11.2mm | 5.0mm | 0.44 (0.35-0.54) | 0.57 (0.48-0.64) |

- **It passes with the bench's arm model.** With the joint offsets measured on 2026-12-03 (elbow -7.7 degrees) it is still clearly
  better, but the second row misses the halving.
- **v13's 11/28 run** (`20261210_123822_bench`): its old moves replayed from those hovers close at a median 14.7mm as joint deltas
  (it really closed at about 15) and 6.8mm as tool-relative. Under 13mm: 9 of 28 against 28 of 28. Its picks there closed at a
  median 12.7mm and its misses at 16.3. That is height only, not a forecast of 28/28.
- **Use the version level with the mat** (down is down, turned with the jaws). The gripper's own tilted frame was slightly worse.

### The hover pictures: the same rule works at both positions, if the action is gripper motion

The first wrist picture of each demo (46 old, 63 forward) says where the tile starts: the middle, height and width of its far edge. A
simple linear rule from those three numbers to the move was learned on the old demos and used on the forward ones:

| Old demos' rule, on forward pictures | Height error | Sideways error | Forward demos' own rule, for comparison |
|---|---|---|---|
| Joint deltas, no picture | 9.4mm | 22.0mm | |
| Joint deltas, with the picture | 6.8mm | 10.1mm | 7.5mm high, 8.2mm sideways |
| Tool-relative, no picture | 6.9mm | 16.3mm | |
| **Tool-relative, with the picture** | **1.7mm** | **8.2mm** | 2.9mm high, 6.5mm sideways |

- **Tool-relative over joint, with the picture: 0.24** (95% 0.15-0.56). The 12-03 joint offsets don't change it (0.23).
- **The hover isn't in the same place over the tile.** The tile is about 10% smaller at the forward position (the camera is further
  from it) and up to 45px off at some spots, in different directions. At the close it's in nearly the same place in both.
- **S1 and S2 are explained**: 13-16mm high above, within about 1mm here. The hover sat differently over the tile there.
- **The tile's size carries the height.** Without it the height error is 5.6mm, so don't crop or scale pictures in a way that hides it.
- The rule sees only the tile. ACT sees the whole picture, so it can also tell the row from the surroundings, which helps joint deltas on
  one setup and is a cue that changes when the arm moves.
- **The look differs a lot, and this test skips that**: the forward pictures are much darker (brightness 92 against 154), the jaws are a
  different colour and shape, and the green mat's edge shows. A real network has to cope with all three.

**What it doesn't show or fix:**

- No network was trained: it's the geometry that carries over. Only training and the bench can show a policy doing it.
- **Sideways error without the picture barely improves** (16.5 to 13.7mm in the replay test). The camera has to do that part.
- **Only the end of the move agrees better.** Halfway down both ways are about 10mm off: the two sets were driven differently.
- The jaw was replaced and the light differed between the sets, so what's left isn't all the arm move.

**For whoever builds it:** joints to gripper pose and back is exact on recorded frames, and one solve takes about 0.4ms (5ms at worst)
of the 33ms step. Take joint limits from the arm (`Arm.joint_limits`), not `kinematics.JOINT_LIMITS_DEG`: recordings reach 98
degrees of `wrist_flex` and the model stops at 95. Keep the table floor and joint limits on the final joint command.

## The five steps

### 1. ACT with tool-relative actions (targets: the arm or its mount moved)

**Built 2026-12-26, nothing trained**: `make_policy.py` has an `--actions tool` option (branch `worktree-tool-relative-actions`). Train
**one** policy, v13's datasets and options with tool-relative actions, and bench it against v13 itself in pairs at the forward spots: v13
is the joint half of the comparison already. If tool-relative wins, add the forward demos and compare it with the best forward policy
of the day.

- Not quite like for like: 29 of v13's near-row corrections have been dropped since it was trained (`data/dropped_episodes.json`).
- It starts from v13's hover, opening 20.6. Leave `mahjong_facedown_daytime` (27.2) out: mixing openings made v18 close early.
- The dry run says about 91,000 frames and 125,000 steps, 7.5 hours at 4.6 steps a second.
- **Bench it face up**: v13's 11/28 at the forward spots, the 40% in the table below, was face up. The offline test used face-down demos,
  so face down is a second question, with no v13 rate to plan from.
- **When the forward demos go in, the hover opening changes**: they start at 27.2, and `make_policy.py` registers the source's opening
  (20.6). v18 was trained on that mix and went 0/4 at 20.6, 4/4 at 26.8. Register the combined policy at 26.8 before judging it.
- A joint moves at most 2 degrees a command with these policies, since a small error in gripper motion can be a large one at a joint.
- Light and jaws: old-position data has mostly the old jaws, and `mahjong_facedown_fwd` is all evening light. Bench the pair in bright light, so a
  failure points at the action and not the dark, and keep the colour jitter on. If both fail alike, suspect the look and go to step 3.
- **28 pairs is too few.** The chance of a significant result (p < 0.05):

| True pick rates | 28 pairs | 42 pairs | 56 pairs |
|---|---|---|---|
| 40% and 80% | 82% | 95% | 99% |
| 40% and 70% | 50% | 73% | 85% |
| 40% and 60% | 24% | 35% | 47% |

  Plan 42 pairs (3 a spot). A small gain won't show at any size worth running.
- Stop if tool-relative doesn't win: the geometry wasn't the limit, or the policy can't use it.

### 2. SmolVLA against ACT (targets: too many demos needed)

SmolVLA is a small **VLA** (vision-language-action model: pictures and an instruction in, arm actions out), pretrained on community
SO100 recordings. The question is whether that saves demos, so train both on the same 20, 40 and 70 forward demos and bench 20 first.
Stop if it has no clear lead at 20 or 40. Use step 1's winning action for both.

- Evidence is mixed. Its authors: 78% against ACT's 48% on SO100 (arXiv 2506.01844). An independent SO-101 test with 100 demos a task:
  32.5% against 33.75%, and pi0.5 56% (arXiv 2606.08881). A single-task study in simulation: the default recipe matched ACT, and
  training the vision encoder too helped on one task of two (arXiv 2612.05650).
- Against it here: one task, so language adds little, and recent recordings are wrist-only while it was mostly shown a top view too.
- That study measured 263ms a prediction on an RTX 4060 laptop, so it must run several actions per prediction where ACT replans every
  33ms. Not timed on our GPU. Training the encoder took 14.8GB at batch 32.
- Holding out forward demos (`data/eval_split.json`) leaves 56 to train on; decide then whether 70 means 56.

### 3. ACT with a stronger pretrained vision encoder (targets: new light or surface)

The encoder turns the picture into numbers the rest of ACT uses. Ours is ResNet18, pretrained on ImageNet. Swap only that for a newer
one (DINOv2 style), fine-tuned rather than frozen, and bench on a surface neither policy trained on. In one simulation study
freezing the encoder cost 20 points and an ImageNet ResNet-34 scored 74.5% against 97% (arXiv 2610.08183). LeRobot's ACT only takes
ResNets, so it needs code, and the step must stay under 33ms.

### 4. Learning from outcomes (targets: the last few misses)

Either weight training toward the cleanest picks (LeRobot has reward-weighted training, RA-BC), or carry on with the residual RL already
started (ACT drives, a second policy nudges it; its ROADMAP row). About 2,300 bench attempts have a logged outcome, about 300 of them
misses. Only once the base policy is reliable at the current position: this doesn't fix a moved arm.

### 5. The sim-trained student (targets: variety nobody can record)

It has its own gated plan (its ROADMAP row and `docs/sim_rl_pickup.md`): 0/2 on the arm on 2026-12-26, and no more training before its
next gates pass. Nothing to add here, except that step 1's action could suit it too.

## Raspberry Pi 5 on the robot, NUC for inference

Good for running untethered; it won't improve picking. LeRobot has a policy server and robot client. Keep the control loop, limits,
table floor, stop key and "hold still if the network drops" on the Pi: LeRobot's LeKiwi watchdog stops only the base, not the arm. Send
chunks of actions, log each picture's age, start on Ethernet, and move an existing policy over first, so policy and hardware
never change together. RealSense on a Pi 5 is unchecked.

## Without the arm or a GPU

Done 2026-12-26: the tests above, the hover pictures, exact conversion and its speed, attempts needed, and the data count below. Still possible, most useful first:

1. **Sort logged picks into clean, centred ones** for step 4, from the grip labels and scorecard marks.
2. **Pi 5 on its own** (no arm): camera frames to the NUC and back, measuring delay and dropped frames.

## Usable episodes (2026-12-26)

Dropped and held-out episodes and pickups the policy finished alone are left out. Corrections count only from the takeover on.

| Dataset | Arm | Episodes | Opening | In v13 |
|---|---|---|---|---|
| `mahjong_mat_pickup_jitter_v3` | old | 93 demos | 27.2 | yes |
| `mahjong_surfaces_mat_v1` | old | 71 demos | 27.2 | yes |
| `mahjong_surfaces_standard_mat_v1` | old | 37 demos | 21.0 | yes |
| `mahjong_wall_dagger_v8` | old | 80 corrections | 20.6 | yes |
| `mahjong_facedown_dagger_v9`, `_v10`, `_v11` | old | 78, 14, 13 corrections | 20.6 | yes |
| `mahjong_facedown_daytime` | old | 57 demos | 27.2 | no |
| `mahjong_facedown_dagger_v13`, `_v14`, `_v16` | old | 43, 30, 31 corrections | 20.6 | no |
| `mahjong_mat_dagger_v3c`, `_v4` | old | 52, 30 corrections | 26.8, 26.7 | no |
| `mahjong_facedown_fwd` | forward | 56 demos (14 held out) | 27.2 | no |
| `mahjong_wall_dagger_v18` | forward | 40 corrections (wall) | 26.8 | no |

## When compute is free

1. Read this page's row in ROADMAP.md and `python scripts/status.py`: a newer forward policy may have changed what to compare against.
2. Merge the tool-relative branch if it isn't merged: the training machine trains from `main`.
3. Dry-run, then train (`train_remote.py` takes the same options), then bench 42 pairs against v13 at `even-hand14-fwd`, tiles face up:

```
python scripts/make_policy.py --source mahjong_surfaces_standard_mat_v1 --add Yewy/mahjong_surfaces_mat_v1 \
    --add Yewy/mahjong_mat_pickup_jitter_v3 --add Yewy/mahjong_wall_dagger_v8 --add Yewy/mahjong_facedown_dagger_v9 \
    --add Yewy/mahjong_facedown_dagger_v10 --add Yewy/mahjong_facedown_dagger_v11 \
    --augment --replace-mat 0.7 --actions tool --version v13t --dry-run
```

The scripts and full output are in `sessions/20261226_195122_toolrel/` in the main checkout (not in git).
