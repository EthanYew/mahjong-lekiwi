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

**What it doesn't show or fix:**

- It compares typical moves, not a policy steering from pictures. Only training and the bench can show that.
- **Sideways error barely improves** (16.5 to 13.7mm). Where the jaws closed over the tile differs by about 6mm between the two sets, so
  part of it is not the hover's place, which the camera could correct. Detection and arm-model errors are in that figure too.
- **Only the end of the move agrees better.** Halfway down both ways are about 10mm off: the two sets were driven differently.
- **S1 and S2 still end 13-16mm high.** Reach and side of the mat don't explain it. Open.
- The jaw was replaced and the light differed between the sets, so what's left isn't all the arm move.

**For whoever builds it:** joints to gripper pose and back is exact on recorded frames, and one solve takes about 0.4ms (5ms at worst)
of the 33ms step. Take joint limits from the arm (`Arm.joint_limits`), not `kinematics.JOINT_LIMITS_DEG`: recordings reach 98
degrees of `wrist_flex` and the model stops at 95. Keep the table floor and joint limits on the final joint command.

## The five steps

### 1. ACT with tool-relative actions (targets: the arm or its mount moved)

Train two ACT policies on **old-position data only**, the same except for the action, and bench them in pairs at the forward spots. If
tool-relative wins, add the forward demos and compare it with the best forward policy of the day.

- Data: v13's datasets plus `mahjong_facedown_daytime`. Openings are mixed (20.6 and 27.2), which made v18 close early until its hover
  was set to 26.8: settle the opening before training.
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

Done 2026-12-26: the test above, exact conversion and its speed, S1/S2 (unexplained), the sideways split, attempts needed, and the data
count below. Still possible, most useful first:

1. **Build step 1's code**: the dataset conversion and the policy's output to joints, with sim tests. Then training is one command.
2. **Compare hover pictures** of the two positions at the same tile offset: if the tile sits elsewhere in the picture, a policy will be
   off sideways whatever its actions are.
3. **Find why S1 and S2 differ**, from the wrist videos at the close.
4. **Sort logged picks into clean, centred ones** for step 4, from the grip labels and scorecard marks.
5. **Pi 5 on its own** (no arm): camera frames to the NUC and back, measuring delay and dropped frames.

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
2. Build step 1's code if it isn't built, and settle the hover opening.
3. Train the joint and tool-relative pair on old-position data, then bench 42 pairs at `even-hand14-fwd`.

The scripts and full output are in `sessions/20261226_195122_toolrel/` in the main checkout (not in git).
