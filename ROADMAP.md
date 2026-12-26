# Roadmap

## Status

The one place for what's done and what's next: one row per item, each with its evidence. Update the row in
the branch that changes it. Live numbers (the default policy and why, bench totals per policy, layouts, the
drop zone) come from `python scripts/status.py`, which reads `data/`; `tests/test_docs.py` checks this table
names the current default. Sections below hold the reasoning.

| Item | State (2026-11-17) | Evidence | Next |
|---|---|---|---|
| Default policy | **`pickup_mat_cl_v13`** (2026-11-17, the owner's decision: v11's data + 44 face-down DAgger corrections of v11. In its first clean paired run against v11, face down on even-hand14 (`20261117_093921_bench`), it went 27/28 clean against v11's 25/28 and 28/28 picked against 26/28 (v11 missed once each at S6 and S10; 2 attempts a spot, within noise); the scorecard reads EXTEND (3-1 clean pairs, p 0.62), so it doesn't show a difference, face down isn't a counted result, and offline the close-timing gate fails v13 against v11). Before it, **`pickup_mat_cl_v11`** (2026-11-16, the owner's decision: v10's data + 39 face-down DAgger corrections of v10). In its first clean paired run, face down on even-hand14 with backs found by the scans (`20261116_213816_bench`, ceiling light, no daylight), it went 25/28 clean against v10's 23/28: S10 2/2 where v10 went 0/2, a close at all 28 attempts, median 8.8s of ACT against 10.9s. The scorecard reads EXTEND (3-1 clean pairs, p 0.62), so it doesn't show a difference, and face down isn't a counted result. Both policies went 1/2 at S8 and S14, and the near row had most of the 'gripped high' keys (S6, S8, S10, S14). **Face down, the near row closes high in all four face-down sessions on even-hand14, in any light:** median 10.0-13.6mm at S2, S6, S8, S10 and S14 against 1-7mm face up, while the far row barely moves; face-down picks there 6/15 at S8, 6/13 at S10, against 24/29 and 23/25 face up. Not the camera or tripod: the setup check's camera test passed (1.2mm), and close height comes from the arm's joints. Candidates: no white faces anywhere in view (the pattern noted for v8 below), and back boxes 4-10mm toward the robot on the near row in the 2026-11-16 benches Before it, **`pickup_mat_cl_v10`** (2026-11-12, the owner's decision, for the face-down turn: v9's data + 80 face-down DAgger corrections). Its first crude run held 14/14 picks (`20261112_092401_crude`, one slight bump); no standard-setup bench yet, so the iteration and play-ready checks (`docs/scorecard.md`) are still owed. Before it, **`pickup_mat_cl_v8`** (2026-11-05, the owner's decision, on the assumption that it is the best policy trained; first set by hand, its note rewritten with `status.py --set-default` on 2026-11-06 with the evidence below). It scored play-ready 42/42 and has played a hand since (`20261105_142843_play`: 14 pickups, 14 picked, closing 5.7mm median). v7 was the default on 2026-11-04 (chosen after v6 failed badly in the last real hand; it led v6 4/14 to 2/14 clean paired on the standard mat at 21%, an iteration Ahead, no strict verdict) and played 29/30 clean over 2 hands. **Open: v8 closes 21-28mm high and misses at S8 (3 of 3 face down, 4 of 4 face up, 2026-11-05, a lone tile on an empty mat); in earlier benches the same spot picked 6/6 at 5-9mm, from the identical hover pose, among a full hand's tiles. Lowering the hover 4mm moved the close down only 2-3mm. Hypothesis, untested: v8 reads its neighbours, and an isolated tile closes high (S5 and S7 isolated today closed 15-21mm vs 10mm in full layouts). 2026-11-09: light isn't the main cause (lights on 13.0mm, off 14.4mm, same tiles); across sessions it closes about 8mm with white face-up tiles near the target and 13-18mm without, green backs alone not helping (a pattern, not a deliberate test; all still held)** | `data/policies.json` default_note; `20261117_093921_bench` (v11 vs v13); `data/offline_eval/pickup_mat_cl_v13*`; `20261116_213816_bench` (v10 vs v11); `20261112_202418_bench`, `20261113_090637_bench`, `20261116_200001_bench` (face down); `20261112_092401_crude`, `20261112_091817_bench` (v10); `20261104_150542_bench` (v8); `20261105_142843_play` (v8); `20261105_211427_holdup` and `20261105_215520_bench` (v8 at S8); `20261103_121112_bench`; `20261104_220329_play`, `20261104_231918_play` (v7) | The play-ready check for v13 on the face-up standard setup (`bench.py --policy pickup_mat_cl_v13 --layout even-hand14 --trials 2`), and the near-row high closes face down, still open (S8, S10, S14, in dim light); DAgger on v13 where it still closes high or misses (`record.py --dataset Yewy/mahjong_facedown_dagger_v13 --policy pickup_mat_cl_v13 --layout even-hand14 --face-down`). Bench v8 at S8 with a full hand around it (neighbours on S6, S7, S9, S10 and the rest): picks at 5-9mm means it needs neighbours, and isolated tiles need demos; still high means something else changed. `docs/retrospectives/2026-11-04_first_hands.md` |
| Steering vs memorised move (1) | **Not solved.** Jittered data cut it but not to ~0: v3 x +1.26 / y +0.91 mm per mm, v3b +1.57 / +0.38, v3c +0.56 / +0.37 (another v3b run +1.19 / +0.27) | `20261027_160415`, `20261027_192340`, `20261028_084359`, `20261028_092447` (bench `--hover-perturb-mm`, 4D) | The test on v4, and at an x ≥ 0.21 tile. Hover A/B (1, Next 3) waits for a slope near 0 |
| Golden eval set (2) | Recorded and registered: `Yewy/mahjong_mat_eval_v1`; layouts `eval_familiar`, `eval_new`, `eval_tilt` | `7ed5e58`, `905f35a`; `data/eval_split.json` | Score v4 on it (`offline_eval.py --policy pickup_mat_cl_v4 --against pickup_mat_cl_v3c`); check v2 does worse on `jitter` (sequence step 4, not found in `data/offline_eval/`) |
| Do the evals predict the bench? (2) | **Teacher-forced scores don't rank working policies:** v6 and v7 tied on 53 unseen demos, bench 6/14 vs 11/14; v10/v11/v13 tied again (0.64/0.62/0.61°) while paired face down they went 23/25/27 of 28 clean. Close height on the arm held out of sample (473 attempts since 11-04: under 13mm 92-96% picked, 13-16mm 66%) but doesn't rank policies. **Revised 2026-11-17 (owner's choices):** the offline timing gates (descent lag, close timing) are printed, not gated, after failing every working policy; face down on the standard mat counts as a second setup, and a face-down default owes a face-up round; `20261113_100710_bench` (torn frames) voided; odds restated at 90% clean | `docs/retrospectives/2026-11-03_eval_validity.md`; `docs/retrospectives/2026-11-17_scorecard_refresh.md`; `20261116_213816_bench`, `20261117_093921_bench` | Record ~15 face-down eval demos (`record.py --slice facedown`); v13's face-up round |
| v2n / v3 / v3b / v3c (7) | Trained, scored offline, benched. v2n vs v3 paired 10/10 vs 9/10 | `20261027_161356_bench`; `data/offline_eval/`; `python scripts/status.py` | Retire from the bench once v4 holds up |
| DAgger (9) | **Since v8, all face-down and wall rounds:** wall picks at station F on v8 → v9 (2026-11-10); face-down corrections of v9 at the hand's spots and station L → v10 (default 2026-11-12); 39 face-down corrections of v10 at station L2 and even-hand14 spots → v11 (default 2026-11-16, `facedown_dagger_v10`); 44 face-down corrections of v11 (`facedown_dagger_v11`, 32 with a takeover) → v13 (default 2026-11-17); 73 face-down corrections of v13 (`facedown_dagger_v13`, 58 with a takeover) → v14 (registered 2026-11-20); 48 on v14 (`facedown_dagger_v14`, 30 with a takeover) → v15 (registered 2026-11-27). Earlier: round 1 on v3c → v4 (shipped). Round 2 on v4 (`Yewy/mahjong_mat_dagger_v4`, episodes 20, 25 dropped) → `pickup_mat_cl_v5` (default 2026-10-29), then v5's data + green-mat demos with augmentation → **`pickup_mat_cl_v6`**, the default since 2026-10-30 | `0957a61`, `b6e2095`; `20261029_111756_record`, `20261029_115104_record`; `data/offline_eval/pickup_mat_cl_v5@*` | Next round: corrections of v16 (its row). v16 drops 44 of these corrections, near-row ones that start from a forward-tilted wrist |
| v14 (registered 2026-11-20) | Trained on v13's recipe + `Yewy/mahjong_facedown_dagger_v13` (73 episodes after v13 missed tiles face down: near row, corners, recovery from shallow/low grips); 109185 frames, 149000 steps, ~4.9 h on the PC. Registered, **benched against v13, not the default**. All five sessions are paired on even-hand14; each is read on its own, and face up and face down are never added together. **Face down** (`20261120_181225_bench`, ceiling light, no daylight, 2 attempts a spot): v14 28/28 clean, v13 27/28; both picked 28/28; EXTEND (1-0 clean pairs, p 1.00: no difference shown); iteration check Ahead; both reach the play-ready count (26 of 28), but no setup check was run that day (the one before, 11-19, read WARN). Near row (even spots) clean 14/14 against 13/14, corners (S1, S2, S13, S14) 8/8 against 7/8; 'gripped low' 0 marks against 4, 'gripped high' 2 against 0. v14 closed higher: median 9.4mm against 8.0, 6 closes at 13mm or more against none (spot medians over 13mm: S1, S3, S7, far row). Median ACT 9.6s against 10.6s. v13 missed nothing here, so fewer misses isn't shown. v13's one unclean attempt is a bump marked by key (005). First read as 25/28: the scans also called knocks at 012 and 053, which the owner judged false on 2026-11-27 (`scan_verdict` events in the session) after the frames showed neither tile moved during the attempt blamed: the detector had missed each for a scan or two. Fixed for later sessions (`MatWatch`, `.claude/rules/bench.md`). **Face up** (2026-11-23): in the morning, bright (`20261123_085733_bench`), v14 13/28 clean and 22/28 picked against v13's 16/28 and 24/28; EXTEND (1-4, p 0.38), iteration check **Drop**; v14 missed all 6 attempts at S11, S13 and S14, v13 4 of 6. The cause isn't known. v13's misses didn't return that afternoon with either set of tiles, in sessions v14 wasn't in; the ceiling light had also been raised from its lowest setting after this session (the note on `20261123_100152_bench`). Three partial evening sessions, none with the 20 pairs the strict rule needs, none with a missed pick: `224453` v14 16/19 clean against v13's 13/17, 17 pairs, enough for the iteration check, which read **Ahead** (1-0); `231808` 3/3 each; `232729` (new wrist cable) 12/12 against 11/12. The wrist camera dropped out in the first two (those attempts voided), and spots were skipped: `224453` has nothing at S9, S10, S13 or S14 and only part of S6, S8 and S11; the later two cover S9 to S11, S13 and S14 in small numbers. The scorecard asks a face-down candidate for a face-up round that doesn't end in Drop: the full round ended Drop, the later partial one didn't, and whether that one counts is the owner's call. Offline screen vs v13 is a tie, as expected (it never ranks working policies): arm error 0.60 vs 0.61° held-out, 0.80 vs 0.78 familiar, 4.16 vs 4.02 tilt; never-closes 1 vs 2 held-out, otherwise unchanged; no freezes either. It has no slice for the new near-row/corner recordings | `20261120_181225_bench`, `20261123_085733_bench`, `20261123_224453_bench`, `20261123_231808_bench`, `20261123_232729_bench`, `20261119_125805_setup`; `docs/retrospectives/2026-11-23_v13_grip_and_wrist_calibration.md`; `data/offline_eval/pickup_mat_cl_v14@*.json`; `python scripts/offline_eval.py --policy pickup_mat_cl_v14 --against pickup_mat_cl_v13` | If v14 is a candidate for the default: a passing `setup_check.py`, then one full face-up round against v13 in one session. Its corrections have since gone into v15 (the v15 row) |
| v15 (registered 2026-11-27) | Trained on v14's recipe + `Yewy/mahjong_facedown_dagger_v14` (48 episodes recorded with v14 driving, which isn't the default: the owner's choice; reviewed, none dropped; only the 30 with a takeover are trained on, from the takeover on). Kept on the owner's word: picks of tiles lying with the long side along y, as missed pickups leave them (episodes 41-44, about 90°, at S8, S10 and S13 only; 38 and 39 are turned about 30-35°). 116732 frames, 159000 steps, 9h43m of training on the local machine (not the PC). Registered, **bench pending**, not the default. Offline gates pass against v13, no freezes. Arm error v15 / v14 / v13: 0.60 / 0.60 / 0.61° held-out, 0.77 / 0.80 / 0.78 familiar. On the tilt slice (13 face-up eval episodes of turned tiles, up to 45°) it's lower: arm error 2.80 / 4.16 / 4.02°, roll error 13.0 / 21.6 / 21.8°; most of that gap is the two T1 episodes (without them: arm 1.58 / 1.90 / 1.78°, roll 4.3 / 6.4 / 6.6°), and v15's plan still never closes on 8 of the 13 (v13: 9). The cause isn't shown, and offline scores never rank working policies. Nothing offline covers a 90° turn | `data/offline_eval/pickup_mat_cl_v15@*.json`; `python scripts/offline_eval.py --policy pickup_mat_cl_v15 --against pickup_mat_cl_v13` | Paired face-down bench v15 vs v13 on even-hand14; turned tiles (long side along y) counted separately |
| v16 (registered 2026-11-28) | v15's recipe + `Yewy/mahjong_facedown_daytime` (56 full face-down demos the owner drove, no policy: bright daylight, ceiling and lamp off, 4 at each even-hand14 spot, including isolated and turned tiles by the owner's word; the log doesn't mark which), with **44 face-down corrections dropped** (`data/dropped_episodes.json`: dagger_v9 2, v10 8, v11 19, v13 15). Why: on `20261127_112000_bench` (face down, bright, ceiling off) v15 and v13 were each marked gripped high 6 times at S6/S8/S10. The bench traces show the policy tilting the wrist forward before the descent at the near row since v10 (2026-11-12; v8/v9 about -4°, v10/v11 -10 to -14°), with the close landing past the usual place. In the v10, v11 and v13 correction rounds (and 2 of v9's, at S10) the takeover came after that tilt (wrist -7.5 / -11.1 / -13.8° at the takeover, near-row median), so each round taught the next policy to tilt; the 44 are near-row corrections at -7° or more at the takeover or -8° at the descent. The v14 round's corrections start level (-1.4°) and are kept; the daytime demos start their descent level (-3 to +1°). For v13 the tilt is strongest in bright daylight with the ceiling off (-8.3 / -7.5°, 11-17 and 11-27) and small in the evening with it on (-1.3 / -2.4°, 11-18 and 11-20), and no face-down episode before this recording was made in daylight: a pattern across 4 sessions, not a test. Each drop's reason has its measured angles. Rebuilding v10-v15 from their recipes now leaves these 44 out too. Near-row middle episodes after the drops: S6 15, S8 17, S10 14. 122009 frames, 166000 steps on the PC. Registered, **not the default**. Offline at the final checkpoint, arm error v16 / v15: held-out 0.57 / 0.60°, familiar 0.74 / 0.77°, tilt 2.45 / 2.80°, no freezes (offline scores don't rank working policies). **Benched 2026-11-28, face down on even-hand14; read each session on its own** (the sixth with attempts, `20261128_101756_bench`, is one interrupted attempt, picked): 28/28 picked with no daylight (`20261128_000028_bench`) and in bright daylight with the ceiling light on (`20261128_101859_bench`), 25/28 in dim daylight with the lamp on (`20261128_104010_bench`). **In bright daylight, lamp and ceiling off, it fell behind v13:** paired at S1-S4 it picked 1/7 to v13's 7/7, closing a median 15.7mm up against 9.4mm (`20261128_095939_bench`), then 8/10 alone at S5-S14 (`20261128_101006_bench`). That paired run covers S1-S4 only, so light and spot are only partly separated. v16's median close per session: at S1 15.5-16.5mm in the three full-layout runs against 24.3mm in the paired one (`095939`, bright daylight, lamp and ceiling off); S2 7.7-15.9mm against 14.8mm; S3 12.5-15.7mm against 16.6mm; S4 3.3-5.8mm against 10.5mm, one attempt. So S1 closes high in all four runs, highest in `095939`. The near-row failure the drops aimed at: no 'gripped high' key at S6, S8 or S10 in any 11-28 session (only S1 in `095939` and S12 in `104010`), unpaired against v13 at those spots. Of the daytime demos, the wrist roll marks 8 as sideways (29, 31, 37, 39, 43, 45, 49, 55). Also, during `20261127_112000_bench`, Isaac Sim ran on this machine 11:35-11:40, slowing the bench's loop to about 13-17 Hz for attempts 022-026 (v15's one miss, at S6, among them), so that session's S6 pairs aren't a fair read | `20261127_112000_bench`, `20261127_134719_record`, `20261127_142916_record`; `data/dropped_episodes.json`; `data/offline_eval/pickup_mat_cl_v16@*.json`; the `20261128_*_bench` sessions named here | DAgger corrections of v16 at S1-S3 and S8, mostly in morning daylight, keying `e` on early closes; then v17 (v16's recipe + them) paired against v13 across all of even-hand14 in daylight with the lights off. The paired run planned for v16 covered only S1-S4: v16 against v13 at the near row's S6, S8 and S10 is still unread, as is the rerun of `20261127_112000_bench`'s S6 and S7 pairs |
| Gripped low (2026-11-23) | **A filter for the demos that teach it, no new data.** v13 often grips short of the tile's middle, toward the robot (the bench's `d`), and drifted tiles in play may make that a miss or a bump. `quality_report.py --grip-reach` measures each demo's close against the bench attempts not marked low (4mm short caught 68% of 214 marked-low attempts and flagged 16% of 187 unmarked). Over v13's datasets it proposes 48 episodes: 25 in `jitter_v3` (the whole set leans 3.5mm short), 10 standard mat, 6 surfaces, 7 face-down DAgger. It would empty S8, S11 and S13 of standard-mat demos. Nothing dropped yet | `docs/retrospectives/2026-11-23_v13_grip_and_wrist_calibration.md`; `python scripts/quality_report.py --grip-reach --recipe pickup_mat_cl_v13 --calibration` (main checkout) | The owner looks at each proposed close in the wrist video and runs the `--drop`s that look low. Then a new version without them (rerun `--grip-reach` on the default's recipe first; `make_policy.py --dry-run`, `/train-policy`), a paired face-up bench against the default counting `d` marks, and the drift test (2D at S14 moved out 0/5/10mm, neighbours in place) |
| Returns (8) | Aim at home (3mm median at 6C); let go at the grasp's own height (#33) | `docs/retrospectives/2026-10-28_return_homes.md`; `bf75394` | #33's release height unconfirmed on the arm: check `session_report` "return release" on the next bench. The fit chose grip+position on 2026-11-17's data (`python -m mahjong.return_correction` says which it uses now) (S1/S2 face down landed +8mm y, predicted +3mm: `docs/invariant_notes.md`), unconfirmed on the arm: face-down even-hand14 bench |
| Autonomous play (8) | **2 real hands won, none clean.** First on v6: 34 turns, rescued, 62 questions, the first placed tile hit its neighbours. Latest on v7: 19 turns, attended, 22/22 clean, 5 questions, no touch; only 3 slots picked, and no 5C or 3C in the hand. Carried tiles now land a median 4mm off (7 landings), from 17mm. Direct moves (#71) merged after it, not yet on the arm | `20261104_183142_play`; `20261104_220329_play`; `20261104_231918_play`; `docs/retrospectives/2026-11-04_first_hands.md` | `setup_check.py`; `bench.py --layout even-hand14 --trials 2 --carry S13,S1` on v7; a hand on current `main` with 5C, 3C, 2C, 9C and S8; then ten hands in a row |
| Drawing from the wall | **Started 2026-11-05.** A face-down tile drawn from a short wall and read by the base camera, for a v1 demo on the NUC. Test 1b on hand-held photos: 81-94% on 4 tiles (optimistic, one session). Four poses taught; the arm picked face-down tiles with v8 at S5 (4/4) and S7 (4/5) and collected 84 photos of 7C; S8 fails (the default policy row). Base camera photos are face-blurred on save. 2026-11-06: the first clean pass of test 1b on the arm's photos: 100% on held-out holds of 6 tiles, the greyed-out control 0% (each tile tested at a spot it never had in training); trained on that evening, 96-99% on daytime 1B and 7C (one room, 2 tiles). 2026-11-09: scored on a whole session it never trained on (bright daylight, lights off, white paper behind the poses): 97.0% on 6 tiles; the reverse (trained on white only, scored on the cluttered evening) 97.5%. v8 held 90 of 90 that day but closed higher (about 13mm median vs 7.6mm): not the light (the default policy row). Test 0 done (cameras named by USB port, right after a restart). Test 3 done: the detector boxes no tile backs. Wall tried by gamepad: the owner's view is challenging but doable (no session logged). 2026-11-09, v8 at one station fed by hand: at F (in front of the hand) flat 5/5, two touching 10/10, the bottom of a stack 10/10, **the top of a stack 0/3, taking the next column's tile each time** (about 9mm too far out); at L (left) flat 4/5, closing 7-10mm lower, stacks untried; a hand push strayed 7.2mm against a 3mm limit. With the hover 10mm nearer the robot, top tiles at F went 8/8 and bottom tiles 0/2, so only top tiles get the shift; top tiles at L went 0/5 with it. A wall turned 90° failed 2 of 2 and is parked. Top shifted and bottom regular in one cycle: 7 of 17 clean. **2026-11-10/11, the crude run (test 8) on v9, wall one high at F: drawn 8/8 (v8 0/7 on 11-09), read 5/5 on the reader's tiles (an 8D outside its set read 1B at 0.87), but picked back off the drop zone 2/8, closing 12-17mm high and right of the tile; the drawn tile was discarded every turn, so the steps from the hand haven't run.** Face up, S12-S14 (beside the zone) missed for both v8 (2/5) and v9 (0/5) since 11-10, where v8 was 9/9 on 11-04; v8 and v9 level on the rest (61/62). Table setup check FAIL since 11-11, but its tilt reading wanders with nothing moved and the wrist tile test passes; the jaw reading drift was likely a cracked gripper, now glued. **2026-11-12 to 11-16:** v10 (face-down DAgger of v9) held 14/14 picks over 6 crude turns (`20261112_092401_crude`) and became the default; v11 followed (the Default policy row). The base camera's reader: 9 capture sessions on 2026-11-14 and 2424 photos reviewed (`base_cam_review.py`). The detector now sees backs (the 'Seeing tile backs' row), but only `bench.py` aims at back boxes: `wall_test.py` and `crude_run.py` still go by saved positions 2026-12-25: recording, the crude run and face-down play draw from `wall-stations-fwd` L2, moved with the arm; computed, not run on the arm (`docs/face_down_plan.md`). 2026-12-26: 76 corrections of v18 recorded (`Yewy/mahjong_wall_dagger_v18`): 0-39 at that L2 are for v20; 40-75, stacks at the hand's spots, are held back, not bad (`docs/invariant_notes.md`, "Stacks at the hand's spots, held back from v20"). | `20261112_092401_crude`; `data/holdup_review.jsonl`; `docs/retrospectives/2026-11-17_face_down_play.md`; `docs/retrospectives/2026-11-11_crude_run_zone.md`; `20261110_111307_crude`, `20261111_161703_crude`, `20261110_114601_bench`, `20261110_121346_bench`, `20261111_160421_setup`; `docs/face_down_plan.md`; `docs/retrospectives/2026-11-05_arm_collects_base_camera_photos.md`; `docs/retrospectives/2026-11-09_face_down_progress.md`; `20261105_152608_holdup`, `20261105_211427_holdup`, `20261106_195636_holdup`, `20261109_100829_holdup`, `20261109_122910_holdup`, `20261109_152013_wall_push`, `20261109_154119_wall`, `20261109_160213_wall`, `20261109_161634_wall`, `20261109_162040_wall`, `20261109_165958_wall`, `20261109_173158_wall`, `20261109_173835_wall`, `20261109_205645_wall`, `20261109_211759_wall`, `20261109_212052_wall` | **Face-down hand target set 2026-11-20 (owner): 8 of 10 consecutive hands clean (up to 3 fixes by hand a hand, decided later that day; `hand_tally.py` still grades it with none), 0 silent errors, unattended hands count once every hold is reviewed and the end check matched (`docs/autonomy_plan.md`, 'Face-down hands'). Evidence so far: 2 won hands (`20261117_200555_play_fd`, `20261119_142253_play_fd`), 0 of the 10 counted. A face-down hand: `play_face_down.py` (built 2026-11-17)**: the arm reads its own hand, you check it once and each draw, the wall at L2 two high, until a win or the wall runs out. Run it attended on the arm first, then `--unattended`, and review its photos with `base_cam_review.py --play` before any training on them. Make `wall_test.py` and `crude_run.py` aim at back boxes, with a short wall's top tiles scored in the exam first; DAgger v9 at the drop zone and the hand's right end (`record.py --wall-station zone --wall-layers flat`; `record.py --layout even-hand14 --face-down`), the crude hand laid green side up, and train on it; the table check's tilt wanders -2.7 to +3.3mm per 10cm with nothing moved, so decide how it's graded; meanwhile a crude run `--stacked` with a hand that keeps draws (`1B,1B,2C,2C,3C,5C,5C,5C,7C,7C,9C,9C,9C`); count wrist camera dropouts since the cable slack (0 in 13 so far); v9 as the default is the owner's call; a held-out session in the demo room (it's in another room, and the white paper stays here), adding backgrounds only if it fails; choose the demo wall's tiles, which sets how much more capture there is |
| Seeing tile backs (face-down bench unattended) | **Trained and installed 2026-11-16 (owner's call against one gate).** `backs_v3` (`best@f4392437`, from Roboflow versions 10 (training) and 9 (exam), labels corrected by the owner) passes both back gates and the centre check: backs called back 98.9% on exam A (standard mat, 94/95) and 97.4% on exam B (green paper, no training session on it), 0 false backs in 129 frames, back centres -0.9mm x / +0.1mm y from face centres over 49 tiles flipped in place (90% within 2.9mm once the hand's move is taken out). It **fails 'face names no worse'**: 96.1% right overall vs the live weights' 97.1% (flowers left out: 97.7% vs 98.7%, 16 wrong names vs 10 on the same 1034 tiles). That is the second model scored on this exam: `backs_v2` (96.3%) came first, and the split that made it was then fixed (all face-down frames had been one scene; one 69-frame scene filled valid to 42%). The first split put every back in valid (`backs_v1`, never scored). The owner installed it anyway (2026-11-16): backs matter more now, and face names are to be won back with hard examples caught in play. Its first bench, unattended on v10 before it was installed: 28/37 picked up, 27 clean, 3 self-reported knocks unchecked, S8 and S10 0/3, 4 spots skipped when their back went unseen, and 22 back detections that later scans settled (backs flicker in bright daylight with the ceiling light on, a light no training session had on the standard mat). `detector_eval.py` now prints the gate's numbers and the centre check itself, and the bench fits back samples once the installed weights pass that check | `data/detector_eval/best@f4392437*.json`, `data/detector_eval/best@44025c23*.json`, `data/detector_eval/tile_detector@47bbd02d*.json`; `20261116_200001_bench`, `20261116_195925_setup`; exam sessions `20261116_103337_capture`, `20261116_103851_capture` | **The wrist look's back shape asked a person in 4 of 5 looks on the arm** (`20261118_221723_bench`; 79% of 1,092 face-down first frames offline, `docs/invariant_notes.md`), so a trained back check is built (`mahjong/back_check.py`, not yet trained): take ~500 empty-spot photos with `wrist_capture.py --empty even-hand14` in two sessions (dim, and bright with the ceiling light), add one to `data/back_check_exam.json`, `train_back_check.py`, and install only if it passes (0 false backs, 97% of backs); then an attended face-down bench counting questions against 4 of 5; check the trial's 3 bumps (`bump_report.py 20261116_200001_bench`) and S8/S10's misses; an attended face-down bench now that it's live (back samples now join the fits); capture face-down frames in bright daylight with the ceiling light on, where backs flickered; mine hard face examples from play (7C, 1F, 3C, 5C, 3D, 7D lost most) |
| Wrist camera USB | **Fixed 2026-11-13 by moving it off the NUC's port 3-8** (to 3-5): the 94 logged losses, the `-71` errors and the 'EMI?' disables were that one receptacle. Torn frames, which ran one session 25 minutes with both policies closing 35-78mm in the air, now stop a pickup (`camera.torn`). Since the move: 93 attempts on 2026-11-16, 0 losses, 0 torn. **Back on 3-8 on trial since 2026-11-25** (new, shorter cable): one 28-minute face-down hand, 46/46 picked, 0 torn, 0 kernel lines (`20261125_214715_play_fd`); one unexplained disconnect between runs that evening | `.claude/rules/perception.md`; `docs/invariant_notes.md`; `20261113_100710_bench` (torn); `20261116_200001_bench`, `20261116_213816_bench` | A few more sessions, with `wrist_usb_watch.py --kernel-only` beside one; any drop or torn frames, back to 3-5 (rule and `config.WRIST_USB_PORT`) |
| Black top (v5, v6, v7) | v6 ran there on 2026-10-30: picked 99/108 but clean 72/108, knocks traced to the open jaws on tight spacing. v7 (registered, not the default) 14/14 picked, 8/14 clean, unpaired | `20261030_142320_bench` (v5 vs v6, close-hand14: clean 9/28 vs 14/28), `20261030_174042_bench` (v6, 21% hover, even-hand14: clean 11/14), `20261030_175235_bench` (v7); `docs/retrospectives/2026-10-30_close_layout_bumps.md` | Retired as the benchmark on 2026-11-03. One generalisation walk per play-ready policy, never blocking |
| Scorecard (4) | Adopted 2026-11-03: an iteration check, a play-ready check, and the strict paired rule for claims. Used on real standard-setup sessions: v7 Ahead of v6, v8 play-ready | `docs/scorecard.md`; `mahjong/scorecard.py`; `20261103_121112_bench`; `20261104_150542_bench` | Add the hover and control-code cards when one is needed |
| Arm moved forward on the base (2026-12-10) | **Benched once: v13 11/28, closing shallow.** `20261210_123822_bench` (face up, bright daylight): 17 misses all closed on nothing, median close 15.0mm against ~10.7mm before; S6-S10, S13, S14 0/2. Offline, v13 makes the same joint changes as on `even-hand14`, but from the new hovers' arm shape they drop the tip a median 5.8mm less (near row 9-10mm): the move, not the policy, so it needs data from the new hovers (`docs/invariant_notes.md`). Held tiles hit the base's wheel at rest: a tile now rests at `HELD_REST`, the wrist 20° up (FK, unchecked on the arm). Testing whether the far spots (S1, S13, S3, S11) get easier with less stretch. Arm about 110mm further forward on the LeKiwi plate (ruler), RealSense also nudged; new camera transform from the arm check, new layouts `even-hand14-fwd`/`even-hand13-fwd` with spots 40mm closer to the arm (not 110, which put the near row almost under it; the originals stay), the straight lift now also rises near the shoulder from under 50mm, `TABLE_Z0` 3.5mm lower (computed, not touched). Bench scores from before are not directly comparable | `20261203_204604_jointcheck` against `20261210_100223_jointcheck` (25 common poses, 0.74 and 0.64px); `20261210_123822_bench` | Check by eye that a held tile at `HELD_REST` clears the wheel (one bench pickup). Then DAgger corrections of v13 on `even-hand14-fwd`, near row and S13/S14 first, keying `s` on shallow closes. Before any discard, hold-up or play: re-teach the discard pose and camera poses (joint angles, moved with the arm), check the base-camera reader there, teach the drop zone again |
| Returns turned to the tile's lay (2026-12-25) | **Built, not yet run on the arm.** Tiles came back ~8° clockwise on `even-hand14-fwd`. Returns now turn to the spot's yaw + 5°; `bench.py --turn-hover` does the same at the hover, off by default | `20261224_234908_bench`, `20261225_000612_bench`; `docs/invariant_notes.md`, "Returned tiles lie clockwise" | A few watched returns to check the 5°, then v18 against v19 again: the second of a pair had been getting a turned tile |
| Hover turned to the tile's lay (2026-12-26) | **Built, off by default, not yet run on the arm.** `record.py --turn-hover` starts each demo with the jaws lined up with the tile, so the wrist needn't be rolled by hand (a median 7° over the 70 saved demos of 2026-12-22). A policy trained on it carries `turned` in its hover and every script follows it. The owner wants it as the default if it works | `20261222_205126_record`; `.claude/rules/policy_data.md` | Check the 5° on the arm (`bench.py --turn-hover`), then record a turned set, train on it alone and bench it against v18/v19. Before it's the default: the old recordings can't be mixed in unless they're re-anchored (not built), the eval sets are all unturned, and `face_down_rig.set_down` leaves tiles unturned at the drop zone |
| v19 (registered 2026-12-24) | **Trained on the forward position alone; picked 8/8 in two short evening benches, not the default.** Only `Yewy/mahjong_facedown_fwd` (70 face-down demos of 2026-12-22, 5 at each `even-hand14-fwd` spot, evening light, no hover jitter), leaving out all of v13's datasets on purpose: they were recorded at the old arm position with the old jaws, and reach almost nothing under 140mm from the arm, where the new near row needs about 24° of shoulder lift to their 16°. 21234 frames, 29000 steps, hover gripper 26.8 (as measured in the demos). Its offline arm and grasp gates fail (heldout 1.63°, grasp point 10.0mm) with 0 freezes: those eval episodes are all from the old position, so they don't judge it at this one. v18 (v13's recipe plus the same demos) is its comparison. **On the arm** (S6, S7, S8, S10 once each a session, face down): 4/4 in each, clean 2/4 and 3/4. It grips the near row high: at S8 it pulls back about 3.5mm from the hover before closing, the demos about 8mm | `20261224_234908_bench`, `20261225_000612_bench`; `data/offline_eval/pickup_mat_cl_v19@*.json`; `data/policies.json` | Bench all 14 spots, evening light then daylight, paired with v18 (next row). **That pair differs in more than the data**: the mat swap (v18 in 70% of episodes, v19 none: it only repaints the old black top) and the steps (29000 to 153000), so read it as one whole recipe against another, not a counted one-change comparison (`docs/scorecard.md`). Then near-row demos with hover jitter, opening 27.2. Risk to watch: a memorised move per spot, as v2 had (`bench.py --hover-perturb-mm`) |
| v18 (registered 2026-12-24) | **v13's recipe plus the forward-position demos; 0/4 at its first opening, 4/4 at 26.8, not the default.** v13's datasets and options + `Yewy/mahjong_facedown_fwd` (21234 of its 111976 frames), less the 29 near-row face-down corrections dropped since v13 was trained (`data/dropped_episodes.json`, 2026-11-27 for v16: dagger_v9 2, v10 8, v11 19), so v18 against v13 is two changes, both felt at the near row; 153000 steps. **Its hover opening was the fault**: registered at 20.6 from its source, it closed early and pushed the tile at S6, S7, S8 and S10 (0/4), having learned the forward demos' narrowing of about 10 points before the descent, which from 20.6 leaves about 10% open against a tile's 11%. Started at 26.8 it picked the same spots 4/4, clean 4/4, so that is its registered opening since 2026-12-25 (the owner). Every gated offline check passes, level with v13 (heldout 0.59° to 0.61°, grasp point 3.5 to 4.1mm, 0 freezes), so the old position wasn't lost; those episodes say nothing about the forward one. It also grips the near row high, less than v19 (one pick a spot) | `20261224_234908_bench` (20.6), `20261225_000612_bench` (26.8); `data/offline_eval/pickup_mat_cl_v18@*.json`; `data/policies.json` | Bench it with v19 on all 14 spots; the v19 row says how to read the pair. At the old arm position 26.8 is untested for it |
| Standard setup | **Locked 2026-11-03:** the owner's coloured or patterned mat, `even-hand14`. Reference saved 2026-11-03. Since 2026-11-10 only the mat height fails: +6.5mm vs the reference on 2026-11-16 morning (FAIL), +3.0mm that evening (WARN), with nothing moved and the camera test passing (robot within 1-2mm in the image) | `data/standard_setup.json`; `data/setup_reference/`; `docs/retrospectives/2026-11-02_week3_skills_assessment.md` ("Changed 2026-11-03"); `20261104_145214_setup`; `20261116_102248_setup`, `20261116_195925_setup` | **Decided 2026-11-25 (owner): the mat height is shown, not graded** (the RealSense's depth drifts: `docs/invariant_notes.md`). `setup_check.py` to a pass before the next counted run. Open: place tiles from the table plane instead of depth (needs a bench comparison) |
| v8, the standard mat (2026-11-03) | **Trained, benched (78/84 clean on the standard setup; play-ready 42/42 in `20261104_150542_bench`, on a setup check that read WARN), hover 20.6%, the default since 2026-11-05 (the owner's decision), one hand played (`20261105_142843_play`).** 37 standard-mat demos + 71 other surfaces + 93 black top, `--trim-narrowing --augment --replace-mat 0.7`; DAgger sets left out because their deltas tighten the jaws from a 21% hover | `docs/retrospectives/2026-11-03_standard_mat_data_review.md`; `20261103_152342_record`, `20261103_162338_record`; v6 vs v7 `20261103_121112_bench` | Why it closes high at S8 (the Default policy row); `docs/retrospectives/2026-11-04_first_hands.md` |
| Tile detector (10) | **`backs_v3` live since 2026-11-16** (`f4392437`, with the `back` class; the owner's call against the face-name gate, 96.1% vs 97.1%: the 'Seeing tile backs' row). Before it, v8 (`47bbd02d`): v7x3's frames + 93 from a played hand, named by the person playing. 98.3% right on the standard mat (v7x3 96.8%; 587 tiles), 98.8% on the whole exam without flowers (v7x3 97.6%; 961 tiles; wrong names 9 vs 17, up to 1.6% at 95%, play needs under 0.3%). In the hand, v7x3 read a 5C as 9C in 97% of frames and a 3C as 2C in 72%; never-trained `20261104_164541_play` went from 2/25 to 25/25 on that 5C and 7/25 to 25/25 on a 3C. On the arm in `20261104_231918_play`, never trained on: 99.9% of 5,810 tiles (v7x3 99.1% on the same frames), but no 5C, 3C, 2C or 9C in that hand. With flowers (not played) 96.9% vs 96.7%, more of them missed | `20261104_183142_play`; `docs/retrospectives/2026-11-04_hand_labelled_detector.md`; `data/detector_eval/best@47bbd02d_without_1F-2F-3F-4F.json`; `docs/retrospectives/evidence/2026-11-04_first_hands/detector_v8_vs_v7x3.txt` | A real hand with those four tiles in it. An `--exam` session in dim light of upright 5C, 9C, 3C, 2C, other copies too: the exam has none of the failure this fixes. Bench the other names with `setup_check.py` passing. record.py's scans don't save frames yet. With backs_v3: mine hard face examples from play, where it lost most (7C, 1F, 3C, 5C, 3D, 7D) |
| Tile name data | Standard built: placements, every play decision logged, discards in the audit, `name_report.py`. First backfill: 5 wrong names accepted in 199 placements, 4 of them on the standard mat (8C x2, 2B, 2C). Bench data replayed, no real hand yet | `docs/name_data.md`; `docs/retrospectives/evidence/2026-11-04_name_data/` | Stopgap in play: asks on 7 read names (2C added: v7x3 read 3C as it) and under 0.80 confidence until a second read passes. Set the bands' thresholds; the first real hand tests the play half |
| Name check (second read) | Built, in play as ask-only: agreement changes nothing, disagreement asks (`name_check@61340cce`), except that on a registered read from the ask list agreement moves the question into the hand check before the first draw (`worktree-play-hand-confirm`, `--sim` only). First exam session: 42/42 right, but the detector was too, so it tested no catches. Held out on 3 wrist sessions: flagged 24 of 24 wrong detector reads, 0 wrong accepted in 164 agreements, 21% asks. Not passed: the gate is ~1000 reads. In real hands: 97 checks, 91 agreed, 81 of those with a person's word, 0 agreed on a wrong name, 1 false alarm | `docs/name_check_plan.md`; `data/name_check_eval/`; `docs/retrospectives/evidence/2026-11-04_name_check_build/`; `20261104_150542_bench`; `docs/retrospectives/evidence/2026-11-04_first_hands/hand_facts.txt` | Timing `--read-hand`. More exam sessions: other 20 names, other light. Agreement removing a question stays the owner's call, after the gate |
| Harness (6) | **2026-11-17:** `/hand-back` runs on Sonnet with one medium review a round and at most 2 low reviews of the fixes (it was 22% of usage: about 3 Opus medium reviews per hand-back). Its reviews now run on Sonnet too, so the review behind `REVIEW_FILES` is weaker and cheaper. **2026-11-13:** a merge queue (`merge_pr.py --auto`, decisions held for the owner), `/hand-back`, a motion watchdog over every simulated arm command, an arm gate that asks only on real arm runs, `save_samples.py` (now `push_session_data.py`), and `status.py` listing what's owed. Earlier: fast tests 96 → 11 s; `merge_pr.py` (merged-tree tests, closing step), `status.py`, `test_docs.py`, checkout warnings | this table's branch (`worktree-harness-docs-merge`); `hand-back-cheaper`, `docs/retrospectives/evidence/2026-11-17_hand_back_usage/` | `merge_pr.py --close` for the 35 merged branches left over |
| Post-merge review | Built: ruff and a copied-function check in the fast tests, `merge-reviewer`, `review_brief.py`, an offer at the end of a batch. **Not scored:** the first 3 backtest runs stopped on an empty API balance after ~5 minutes each ($4.57), so nothing says yet that it finds bugs. Backtests are now optional and on the plan's limits, never an API key | `data/review_backtest/cases.json` (answers committed before any run; method frozen at `3ce2794`) | Judge it on the next real review's reproduced findings; `review_backtest.py run consolidation-10-28` only if the writeup needs a score |
| Sim twin of the face-down bench | **Co-training gate (2026-12-10): fails, no spot passes.** With the camera now measured on the gripper, v13 was shown real and twin frames of the same 280 moments (`sim_twin/paired.py`). Its planned jaw position differs by a median 4-6 mm at the hover and descent and 10-11 mm at the close and lift, against about 1 mm for brightness changes. Not colour, exposure or tile placement; the visible differences are white tile sides, the base under the jaws, shadows and the tape then on the fingertips. Round 2 (2026-12-11; white tile body, the LeKiwi's front, each session's light): better at the lift (11.4 → 3.4 / 10.8 → 7.7 mm), mixed before it, still no spot passing. No sim data is in training; what to do next is the owner's decision (`sim_twin/README.md`, "Real against twin"). **Step 5 round 2 (2026-12-04): the twin now picks as v13 does, and the gate still fails.** After five fixes (a servo deadband fitted to the arm's traces, the mat's stripes lined up, rounded tiles, tiles put back between attempts, jaw centre minus tile in the report), one run: 20 of 28 clean (95% 53-85%, overlapping both real sessions), the jaws closing on the tile (median y +0.8 mm against the arm's +0.9 to +2.3; round 1: +12.5). Close height per spot still ranks against the arm's (Spearman -0.61 / -0.68, gate +0.7); S11, S12 and S14 close over the tile and S2 pinches off centre. Stopped after the one run, as agreed. Before that, **step 5, v13 closed loop: the gate fails, stopped by the kill rule after 4 iterations (2026-12-04).** The real bench, hover correction and v13 run against the twin (`bench.py --sim --twin`). The twin's close heights per spot run against the real ones (Spearman −0.49 to −0.71 against both reference sessions, gate +0.7), and it is clean on 1-4 of about 20 attempts against 27/28 and 23/28 on the arm: **Diagnosis corrected the same day (`docs/sim_twin_step5_findings.md`, `sim_twin/probe.py`, no Isaac):** v13 doesn't close high. It turns the pan from its first step (−3° by 1 s against ~0 on the arm), closes 10-12 mm beside the tile, pinches its edge, drops it and regrasps to the 16 s cap. Three causes add up. The twin's arm follows v13's first small commands at once where the real readings stay still ~7 steps; modelling that halves the drift. The twin's mat doubles the drift under real tiles; real tiles on plain black don't drift. The twin's tiles are the largest part, not yet explained: not their colour or place, likely their shape and look. Ruled out: the camera's place (it predicts real tile motion within ~10-20%) and the readings' constant offsets. Before that, **step 4, replays: the gate fails, 6 of 10 (needs 8)** after two rounds (2026-12-03). v13's attempts replayed along their measured joints in `20261129_100338_bench` and `20261118_221723_bench` (not tuned on): the sim touches a neighbour in 3 of 5 real bumps and 7 of 23 other daylight attempts, and 4 of 28 in the evening session, so it separates the sessions but can't call single attempts; what's left turns on a few mm of where each tile lay. Round 2 fixed the sim arm's lag (now within 0.9° in daylight, 1.9° evening), the wrist's limit and the jaws' sides (`kinematics.pincer_tip` lies on the moving jaw's side, not the fixed jaw's as documented: unchecked on the arm, bench unchanged). Replays stop here. Before that, **step 3, the wrist camera, rough but working**, offline, Isaac Lab 3.0, separate from HIL-SERL. Plan: a twin of face-down even-hand14, then the real hover and v13 in it through `bench.py`'s sim hooks. It is judged per spot against `20261118_221723_bench` (evening, ceiling light) and `20261129_100338_bench` (bright daylight, lights off). The test is close height per spot, Spearman 0.7 or more after a constant offset (real against real is 0.84-0.89, 1.6-2.0 mm apart), not a clean rate within 10 points (both sessions picked 28/28, and their own 95% ranges are wider). Done: the tile (35 × 26 × 20 mm, 40 g, face down) and the mat (the owner's photo at 9.55 px/mm, by a ruler photo). The Isaac arm matches `mahjong.kinematics` to 0.6 mm once its root is turned 90° and shifted 41 mm. All 14 tiles dropped from 20 mm land flat and still. The overview, rendered with OVRTX from the RealSense's pose, puts the tile rows where a real overview has them. Wrist camera: a model fitted to 64 checkerboard frames at bench poses (`20261203_*_gridcal`) scores 4.5 px median, 5.7-9.7 px on each held-out board placement; rendered at 15 real attempts' joints, tiles land within about 10-30 px of the real frames, with the real jaws pasted on. Lerobot's joint zero is off the arm model's, confirmed on the arm (`20261203_204604_jointcheck`: elbow −7.7°, held out 0.95 px against 3.70 for the plain model; the tip ~22 mm further out and ~11 mm higher than FK); the bench is unchanged, and whether to correct it is the owner's decision | `docs/sim_twin_step5_findings.md`; `sim_twin/README.md` ("Closed loop", "Replays", "Wrist camera"); `sessions/20261204_*_bench` (twin runs, main checkout; round 2: `20261204_131543_bench`); `sim_twin.twin`, `sim_twin.replay`, `sim_twin.fit_wrist_camera` | Stopped after round 2. Open, if picked up again: why close height per spot ranks backwards (reach-dependent height error is one unchecked guess); S11/S12/S14 closing high; the tiles' grey sides. Owner: check on the arm which jaw `pincer_tip` is. Changing the bench for the joint zeros is a `needs-owner` change after Saturday |
| Sim-trained pickup (`docs/sim_rl_pickup.md`) | **2026-12-22: the first arm run (`sessions/20261222_164202_student`, S7) swung erratically, stopped with Esc. Offline (`sessions/20261222_200000_simrl_swing_causes`): the start matched the twin, the swing came after; not stale, repeated or torn frames or the pan's speed; the real servos act 1-2 steps late at other rates, and the frames smear 5-9 px. The twin's policies step 3-5x the demos' pace and lift by folding back over the LeKiwi (`sessions/20261222_230000_simrl_clips_current`). A demo-paced retrain is trained (2026-12-25, `sessions/20261225_000117_simrl_demo_student`, `sim_twin/rl/README.md` "Trained (2026-12-25)"): the student picks 95.4-97.3% clean on three seeds and doesn't reverse, but misses the height band at 9-11 spots, moves at 1.12° a step (demos 0.62-0.97) and barely corrects roll (24-29% of a crooked start; on held-out real frames 2 of 7 the demo's way). Not run on the arm.** Earlier: **Built and trained in simulation only, 2026-12-11/12. Over main's remounted table the camera student passes every mark of the sim evaluation on three seeds.** A PPO teacher on the tiles' true poses, then a wrist-camera student distilled from it, in the Isaac twin under the spec's randomisation, 128 held-out episodes a spot from the hover. **Student** (`model_avg2400-2796`, the average of its last five checkpoints): clean 97.5-98.5%, the close band (0-5 mm by the bench's measure) at least 91.4% at every spot, within 10 points of the teacher everywhere, clean picks with a shove at most 4.0% at a spot (seed 2002; 3.2% on the others). **Teacher** (`model_1148_lower3mm`): clean 98.7-99.2%, passes on seeds 1001 and 3003, spot 13 at 88.2% on 2002. **The evaluation's draws are the owner's (2026-12-12)**: joint offsets within ±0.3° of the post-remount arm check and the true table within ±1 mm (training keeps ±1° and ±3 mm), because at the spec's ±3 mm no close, scripted ones included, could pass the band at near spots 4 and 6. The pass assumed a touch test would put the remounted table within 1 mm; **the touch test (2026-12-21, motors on, `sessions/20261221_212946_touchtest`) put the real mat 2-18 mm off the twin's table in its own measure (1-13 mm above config's in the bench's), tilted 0.18 along x, far outside training's ±3 mm and ±0.01, so the pass no longer says how the student does on the arm** (`docs/sim_rl_pickup.md`, "The touch test of the remounted table"; `sim_twin/assets/touched_table.json`). Owner (2026-12-21): config's table stays for the bench and ACT; the twin and the student take the mat from the touches. **On that mat in the twin (`evaluate.py --mat touched`, `sessions/20261221_221720_simrl_touched_mat`, 3 seeds) the teacher picks 47.2% clean (98.8% over config's) and the student 33.4-34.6% (95.7-96.0%), mostly pressing the table: the sim pass doesn't carry over.** **Retrained there (owner, 2026-12-22; `sessions/20261222_113657_simrl_retrain_touched`), the policy measuring its height from the touched mat: teacher 98.9% clean, student 94.9-95.2% (exported `sessions/20261222_113657_simrl_retrain_touched/student_avg.student.pt`, which carries the mat to the arm); both fail the close band at spots 4, 5, 6 and 8, where the twin's two fits of the touches disagree by 1-2.5 mm (`sim_twin/rl/README.md`, "Retrained on the touched mat"). Owner (2026-12-22): the band is scored by the true height (`evaluate.BAND_MEASURE`); re-scored so (`sim_twin/rl/rescore.py`) the fails move to spots 1, 2 and 11-14, where the reading sits under the truth.** Before the remount the student (`model_1599`) passed under the spec's own draws. The band is scored in the bench's measure (FK of the readings), my reading of the spec, not an owner decision | `sim_twin/rl/README.md` (every run, "Over main's table"); `docs/sim_rl_pickup.md` "As built"; main checkout `sessions/20261212_121756_simrl_eval_student`, `_121941_`, `_122239_` (student, seeds 1001/2002/3003), `20261212_095800_simrl_eval_random`, `_100450_`, `_122054_` (teacher), `20261211_2150_simrl_reel/reel.mp4` | Watched `run_student.py` attempts with `sessions/20261225_000117_simrl_demo_student/student_up0.03.student.pt` on `even-hand14-fwd` (`docs/usage.md`). A roll reward for the next teacher. In the twin: a mat that agrees with the readings plane at the closing poses, so the band can pass by either measure. Face-up pickups (the spec's "Next: face-up tiles"), a follow-on branch. Owner: whether the band stays in the bench's measure. Step 3 (the student on real frames, no arm) started 2026-12-12 (`sessions/20261212_145051_simrl_realframes`, 112 face-down attempts from before the remount): the real picture steers it (on a flat grey one it rises; on the real frames it goes down at 109 of 112 hovers); the side-by-side (the same moments drawn by the student's own sim camera) found it goes the same way on the real and the sim picture of a moment, but about half as far toward the tile (gap 15-20 mm a step against 3-4 between training's looks, 4-6 for a 5 mm tile misplacement). The swap test (2026-12-15, `sim_twin/rl/README.md` "The swap test"): the teacher sides with the sim picture's answer (the real one falls short); the real mat and tiles together close about nine tenths of the gap, the mat's stripes the larger part at the hover and descent (over half at the hover), the tiles near the close; the jaws, colour and sharpness close almost nothing. The drawn tiles were about 4 mm out of place, the side-by-side's own error, fixed 2026-12-15: the gap is the same without it (16-21 mm a step; `sessions/20261215_142325_simrl_swap`, `20261215_141013_simrl_tile_offset`). The printed mat and a varied light are built (`sim_twin/rl/look.py`) and checked before training (`sessions/20261215_165909_simrl_look`): the student moves short on any print and hard light it hasn't seen, wrong ones too, and picks 84-90% clean in the sim under training's random looks (two seeds) against 97.4% plain. Round 1 on them (`sessions/20261215_201850_simrl_looks_round1`): its move on real pictures is 0.90 / 0.91 of the drawn ones' at hover / descent (0.61 / 0.53 before, mark 0.8), but it misses two gates: spots 4 and 6 close slightly high in the sim (96-97% clean overall), and on a blank picture it now descends slowly. 400 more slow iterations (`sessions/20261216_103928_simrl_looks_round1b`) left all three about the same. The close 0.25 mm lower (`sessions/20261216_120624_simrl_lower025`, three new seeds) cut the height misses from 11 to 2 of 84; 2 of 6 evaluations pass (0 before), and every mark is met with the seeds pooled, which wasn't the rule beforehand but which the owner counted as the sim pass (2026-12-16). A blank wrist picture now stops a pickup (`camera.blank`; replayed over 3,369 recorded videos it stops the 4 black ones of 2026-12-04 and no other). A way to run it on the arm is built (2026-12-21, `scripts/run_student.py`: the bench with the student in ACT's place in `policy.run`, through that check, sessions `*_student`). Its inputs match `real_frames.py`'s exactly on 3,416 recorded steps; on the toy `--sim` it runs every even-hand14 spot with no motion-rule broken, picks nothing on the cartoon picture, and its steps flip back and forth there (steady on real pictures). Nothing has run on the arm. The touch test is done (2026-12-21, above); the new jaw and the camera re-sweep too (gripper readings unchanged, the camera turned ~1.2° on the gripper, inside training's ±3°; `sessions/20261221_163821_jawsweep`). Training's gripper is rolled 2.8 degrees off the real one at the same reading; scored with that taken out, the student does as well (97.8% clean against 97.9%, `20261215_154831_simrl_roll`). |
| HIL-SERL pickup policy for the problem spots | **Building, offline only** (2026-11-30). Priority spots S1, S2, S3, S6, S8, S10, face down. Done: the held-tile grip measure and its band (owner's decision, now 242-285: with the bench overriding, 10 of 30 low or high marks inside it, 9 of them demo frames; against blind marks alone, 48 of 75), one reward per pickup, and demos converted into tip-step actions (0.5% of steps cut; x/y/z within 3mm and 5° at the close on 56% of 350 episodes, 96% with wrist roll). On 183 past v13 pickups the scans caught none of 11 keyed bumps | `data/grip_labels.jsonl`, `data/grip_reward.json`; `python scripts/grip_report.py`, `python scripts/rl_data_report.py` | Wrist roll added (owner, 2026-11-30): 96%. Built since, simulation only: the environment (guards off the table and the neighbours, takeover, scripted lift), and the learner's starting data, which LeRobot's learner loads and trains on. Later 2026-11-30: the bench's keys now override blind low / high marks (owner), so fine is 242-285, and the data takes every face-down recording: 268 demos, 84 at the priority spots (was 49 and 7). `grpcio` installed. The training script (`scripts/rl_train.py`) runs on the simulated arm against LeRobot's real learner (takeover, keys, reward, returns); that found two more motion faults, fixed (a joint swinging near full reach, a held tile dragged). Code reviewed 2026-11-30, with its findings fixed (old wrist frames, held tiles scored as misses, low swings at S6 and S8, a learner that died unnoticed). Then (2026-11-30) `scripts/rl_learner.py`, because LeRobot's own learner starts the policy from random when resumed and doesn't save when stopped: saving, resuming and reconnecting are tested against the real learner on made-up data. Starting data built (`mahjong_rl_prior_v3`). First check-in on the arm (`20261130_164824_rl`, 3 attempts, all stopped with Esc): the untrained policy moved erratically and knocked a neighbour at S1; the guards held (no step over 4.5° or under the table floor but the scripted lift). Since: the learner learns the demos before the arm drives (copying error 0.20 to 0.05, spread 1.08 to 0.15), runs under a memory limit after an out-of-memory logout, and A takes over in a check-in. Second check-in on the warmed policy (`20261130_205331_rl`): calmer, but it never came down (47mm above the table at its lowest), rising in 4 of 5; both picks were the person's. Then: starting data without idle steps and with 1 demo in 10 held out (`mahjong_rl_prior_v4`), the pretrained ResNet-10, a wrist window, and a check before the arm that fails both known-bad policies (the one that hovered reached the closing depth on 28% of held-out demos replayed; an untrained one headed their way at 0.49 and 0.32 in two draws of its random weights; scores rerun with `docs/retrospectives/evidence/2026-11-30_hil_serl/check_scores.py`, main checkout only, as retrospectives aren't published). The v4 warm-up fails it: 44% at 5000 updates, 32% at 20000. **The RL policy is not ready for the arm.** 2026-12-01, the owner's call: **a residual on ACT** (v13 drives, RL adds a correction of at most 8mm / 5mm / 10 degrees to its aim; a person can nudge the correction or take the arm). Built, simulation only: the residual environment (`mahjong/rl_residual.py`): a zero correction sends v13's commands exactly, and v13 plus a correction takes 5.1ms of a 33ms frame at the 95th percentile, after capping torch at 8 threads (on 24, v13's step alone was 28.6ms, the same actions either way). Then the residual's starting data (`scripts/rl_residual_prior.py`, dry run 2026-12-01): 83 of v13's own face-down attempts at the six spots, scored with a graded reward (1 in the band, to 0 over 20px outside it); mean S1 0.28, S2 0.61, S3 0.97, S6 0.70, S8 0.59, S10 0.71. With the correction at zero the residual's guards would have cut none of v13's 18,292 commands. Then the learner's side (`mahjong/rl_residual_check.py`, offline): a new correction policy starts at zero, its warm-up trains the critics alone, a leash (1.0 x the correction's squared size) is added to the actor's loss, a person's steps past the limit are left out, and a check on the held-out attempts (median correction at most 3mm, at most 10% at the limit, toward the tile's middle at the close in each half) runs as it starts and every 10 minutes, written for the arm's check-in. The starting data now holds out 1 attempt in 3 (owner): 54 to learn from, 29 held out (13 at S6-S10). On those it fails random weights (3 of 3 draws), LeRobot's untrained policy (3 of 3) and a constant +3mm, and passes the zero start. Then the training script, simulation only (`scripts/rl_train.py --residual`): A nudges the correction (10mm/s at most, held where left; the window shows it in mm), the full takeover is another button (304, not yet pressed on the pad), `x` drops an attempt, attempts are scored with the graded reward, a guard-cut step costs 0.01, `--check` and `--compare` act on the policy's mean and wait for the learner's check, `--correction off` is ACT in the same wrapper, and `--compare` alternates off and on at each spot for the eval. On the arm 2026-12-01: the wrapper check (`20261201_150310_rl`, `--correction off`, 12 attempts: 6 picked, the guards cut none of ACT's steps) and a second run of it (`20261201_151903_rl`); then training (`20261201_152934_rl`, `20261201_153513_rl`: 20 attempts, 17 sent, mean reward 0.59 on the second). In training the arm jerked and rolled its wrist on the way down: LeRobot samples a fresh correction every 0.1s (wrist roll's speed changing 1.7 degrees a step against 0.04 with it off; bumps on 4 of 18 against 1 of 12). The exploring now drifts over about a second, capped at the starting spread, half on the roll (`rl_residual.SmoothNoise`; simulation and a replay only). Next, on the arm: training with the smooth noise, then a check-in (`--check`, which since 2026-12-04 refuses a correction that doesn't yet point the right way) and the eval. |

**The sequence decided 2026-10-23** (v2n baseline → hover jitter → golden set → check the eval on v2 → v3 →
DAgger → hover A/B) ran to DAgger in six days. Two steps didn't come out as planned: the eval was never
checked on v2's `jitter` slice (step 4), and v3's perturbation slope isn't ~0 (step 5). Both are rows above.

## 1. Every bench run improves the hover

Each attempt logs the detection, the hover target (`hover_xy`) and where ACT closed the gripper
(`grasp_xy`). On 2026-10-23 ACT moved +6 to +10 mm in x and +1 to +11 mm in y from the hover before
grasping. That looked like a drifted hover against the demos' *overall* median (0 / +3.5 mm), but
compared **position by position** it isn't: the demos were recorded from the same correction
(`affine/23`) and moved the same way at the same places (near 4D: demos +11/+11, bench +9/+9).
The affine correction misses by ~12 mm RMS, in a pattern that depends on where the tile is on the mat,
and the operator corrected for it in every demo, so ACT learned to as well.

**Would a better hover confuse v2?** The policy only learns where it started from the wrist image
(its state input is relative to the hover). If it steers by the tile in the image, a better hover just
means a smaller move. But in the demos, the correction goes with mat position, so it may have learned
"here, move +13 mm" from the background instead. Then it would overshoot exactly where the hover improves most.
Trimming can't fix that (the offset is in every frame, unlike the gripper narrowing in 7); the cure is
a new dataset recorded with deliberate hover jitter.

Done (2026-10-23):
- Correction samples carry a `source` (gamepad / demo / bench); `data/hover_model.json` says which the
  live hover is fitted from (gamepad only). The check behind a fit leaves out a whole position at a
  time, so repeated attempts at one tile can't vouch for each other.
- `scripts/hover_samples.py` imported the 104 v2 demos and the 9 bench grasps; the bench saves a sample
  per success itself. `python -m mahjong.hover_correction --sources gamepad,demo,bench` shows the
  candidate, its change from the live hover (up to ~9 mm at the corners), and what the live hover misses
  per position and source. No drift between demo and bench so far.
- The hover settle logs sag (measured − commanded tool point) at each step.
- Caveat: where the operator didn't steer (x ≥ 0.21 in the demos: exactly 0/0), a demo sample only says
  "close enough", so it pulls a refit toward the current hover. Weight demos below bench.

**Sensitivity test result (2026-10-23 12:35, `20261023_123549_bench`): v2 repeats a fixed move.**
At 4D it moved ~+10/+10 mm from the hover whatever the hover offset; the grasp followed the hover at
1.26 (x) / 0.88 (y) mm per mm. It went 15/15 only because the jaws tolerate ±6 mm. So for v2 the live
hover stays as it is, and bench samples are circular (grasp = hover + fixed move): don't fit them.
Write-up: `docs/retrospectives/2026-10-23_hover_learning.md`.

Next:
1. The same test at an x ≥ 0.21 tile. Returns now go to the tile's home (2026-10-28, below in 8), so
   a perturbed hover no longer drifts the tile into its neighbours.
2. A jittered dataset (7; `record.py --hover-jitter-mm` built 2026-10-23). Rerun this test on the
   policy trained from it; expect a slope near 0.
3. Only then a **paired A/B** of a better hover vs the live one (`--correction a,b`, the same
   alternation as `--policy a,b` in 5), judged by the hover→grasp shift in mm as well as success,
   and **switching** by editing `data/hover_model.json` in one commit that cites the A/B session.
4. ~~Bench attempts across the mat~~: done, `--layout` walks (eval_new, hand14: 75 attempts over 13 spots
   on 2026-10-29). The perturbation tests are still all at 4D.

## 2. An offline evaluation set

**Built 2026-10-23** (`mahjong/offline_eval.py`, `scripts/offline_eval.py`, `mahjong/layout.py`,
`scripts/layout.py`); **`Yewy/mahjong_mat_eval_v1` recorded and registered 2026-10-27** (`7ed5e58`; layouts
`905f35a`). Still open: v2 on the `jitter` slice (the 2026-10-23 sequence's step 4, in Status), and v4's scores. Write-up:
`docs/retrospectives/2026-10-23_offline_eval.md`.

- **Split.** `data/eval_split.json` holds out 15 of v2's 104 episodes, one per spot with ≥ 3 episodes
  (seeded). `make_policy` leaves them out of training. v1 and v2 trained on all 104, so scores on them
  check the plumbing, not true quality. **Only a fresh recording can compare v2 with v3 fairly.**
- **Calibration** on those 15 episodes:

  | | freezes | descent lag | close timing | arm error | grasp point |
  |---|---|---|---|---|---|
  | v2 (9/9 on the arm) | 0 | +1 step | 0.06 s | 0.21° | 0.9 mm |
  | v1 (froze 3/5) | 4 | +21 steps | 0.37 s | 0.22° | 1.4 mm |

  Teacher-forced arm error, today's "replay error", can't tell them apart: fed the demo's state, a
  policy that waits is only the command-to-position lag off. The gates are therefore freezes, a mean descent lag ≤ 10
  steps, and close timing ≤ 0.25 s, plus "not much worse than the reference" on arm error and grasp point.
- **The eval recording** (eval-only, ~48 episodes, 90 % hover so trimming the narrowing also scores a
  narrowed-hover policy like v2n). Spend episodes on spots, not repeats: one offline score already averages ~200 frames.

  | `--slice` | spots | conditions | episodes |
  |---|---|---|---|
  | familiar | 4 spots v2 trained on (row 1 and row 2) | bright, square | 4 × 2 |
  | new | 6 new spots: between row-1 spots, row 2 left/right, reachable edges | bright, square | 6 × 2 |
  | dim | the 4 familiar spots | evening, lamp off, ceiling off (the freeze condition) | 4 × 2 |
  | tilt | 2 familiar spots, ±15° and ±30° | bright | 2 × 4 (reported, not gated) |
  | jitter | the 6 new spots | bright, square, hover moved `--hover-offsets-mm 6x,-6y` | 6 × 2 |

  Why a jitter slice: offline scores compare predictions with the demo. From a clean hover, v2's
  memorised per-position move *is* the demo's move, so it scores well there. Only a demo that had to
  steer from an offset hover can tell "steers to the tile" from "repeats a move". The offsets are a
  fixed list, not random, so the slice can be recorded again identically.

  Steps:
  1. ~~Measure a tile's top face~~: 35 × 26 mm, confirmed 2026-10-23; teach and view checked on hardware.
  2. Teach the layouts: `layout.py --name eval_familiar --teach` (d detects, t saves), then
     `--add T1 --like S2 --yaw 15` for the tilted spots. Commit `data/layouts.json` (the spots); the ghost
     photos in `data/layouts/` stay local. (The scratch `angle_check` grid was dropped 2026-10-23.)
  3. Record: `record.py --dataset Yewy/mahjong_mat_eval_v1 --slice familiar --layout eval_familiar`;
     the jitter slice: `--slice jitter --layout eval_new --hover-offsets-mm 6x,-6y`.
  4. Register it: `offline_eval.py --add-eval-set Yewy/mahjong_mat_eval_v1`.
  5. Check the dim slice predicts the hardware freeze: v2 should start descending late there.

Not yet: **bench attempts as regression cases.** Every attempt now saves `wrist.mp4` (5), so a new
policy can be replayed on the same frames, open loop. There's no ground truth (these are the old
policy's own actions), but a big difference from the old policy on an attempt that *succeeded* is
worth flagging. The limits of offline scores (compounding error) are in `mahjong/offline_eval.py`.

## 3. Logged interventions

Each time a person steps in, it should be an event, not a memory. **Done (2026-10-23):**
`mahjong/interventions.py`, which bench, record and collect_corrections log into.
`session_report.py` lists them.

Only one class measures the policy, so each intervention has a class:

- **rescue**: unplanned; something went wrong and a person fixed it. *The scorecard number:
  rescues per 10 attempts* (and attempts per rescue).
- **reset**: part of the protocol (tiles put back after a discard, the mat rearranged). It measures
  how far autonomous play (8) is, not the policy.
- **override**: a person's verdict against the gripper's (the success prompt). That's the success
  check's error.
- **failure**: a knocked neighbour. Not a step-in, but someone has to fix it.
- **observation**: listed, not counted.

A person is asked only when something happened. The rest is derived from what's logged anyway.

| Intervention | Class | Captured by |
|---|---|---|
| Esc abort (+ why) | rescue | `stop_reason`; one question afterwards |
| **→ during ACT** (a mark: the policy carries on) | from the answer: touched the tile / held the arm or base / caught a drop / other → rescue; "just look" → observation; Enter → `unspecified` rescue | `marks_s`; asked after the attempt, or at the end of a batch of trials |
| Neighbour knocked | failure | `detections` scans before/after each pickup and return, matched by position |
| Tiles put back / moved by hand | reset (straightened, if it was a knocked tile: rescue) | scans while idle at the menu |
| Discard missed the container | rescue | "in the container?" after a discard |
| Tile not found / unreachable | rescue (cancelled: observation) | `attempt_skipped` |
| Ctrl-C mid-command, crash, killed | rescue | `intervention`, `session_end.reason`, no `session_end` |
| Hover rejected in `record.py` (←) | rescue (of the hover) | `intervention` |
| Success overridden | override | `gripper_says_held` ≠ `success` |
| Arm not at rest at connect | observation | `connect` |
| Anything else | as chosen | bench `note` command |

A success with a rescue-class mark is **assisted**, reported apart from clean successes. Teaching
the discard pose is setup, not an intervention. A lamp switched on mid-session is the bench `setup`
command.

The 2026-10-23 log, read again with this: the 7B pickup (far corner) knocked 8D. Its detection
moved 6.4 mm, and it sits rotated in `overview_after.jpg`. Nobody noticed. Untouched tiles move
1-1.5 mm scan to scan, so the knock threshold is 5 mm. Tiles were also put back by hand after every
discard; that session had no after-scans, so it can't show them.

Not yet:
- A pre-ACT gamepad nudge. It would be a correction sample (1) *and* make the attempt
  non-autonomous, so it would need its own field and scorecard column.
- A contact signal from `act_trace` (measured vs commanded beyond the sag band: a hand on the arm).
  It can be derived offline from saved traces.

Checked on the arm 2026-10-23 (test sessions run from the interventions worktree, not kept): the knock
detection and the confirm-at-the-bench flow work; marking "touched tile" on a descent that needed no
help is what led to the separate `collided` mark. Still to check: one session that does each row above
on purpose, and `KNOCK_M` against that session's scan jitter.

## 4. A scorecard for ship or revert

**Built 2026-11-02 for policy changes: `docs/scorecard.md`.** What follows is the original reasoning.

A fixed protocol, so numbers compare across sessions and policies.

- **Standard eval:** for example 4 positions (first-row left, centre, right; second-row centre) × 5
  attempts, with the same lighting conditions recorded each time. ~10 min with early stop.
- **Scorecard per policy:** success by position, mean ACT seconds, stalls, slips, tip-floor steps,
  interventions per 10 attempts, the offline gates (2), and the hover→grasp shift (1).
- **Decision rule (draft):**
  - *ship* if the offline gates pass, no position gets worse by more than noise, and there's no new
    failure type;
  - *revert* if success falls on any position or interventions rise.
- **Be honest about sample size** (exact binomial, 95 %). 9/9 → true rate 66-100 %; 19/20 → 75-100 %;
  48/50 → 86-100 %. Against a fixed bar, 20 attempts of a 95 % policy clear "> 70 %" only 74 % of the
  time (50 attempts: always). Comparing two policies is harder: at 20 attempts each, a real 95 % vs
  70 % difference is detected 45 % of the time (40 each: 82 %), and 95 % vs 90 % is out of reach
  (2 %; 41 % even at 200 each). So use the bench to catch big regressions and failure modes, not
  small gains; compare policies **paired**, alternating them on the same positions in one session
  (5), so lighting and battery are the same for both.
- `session_report.py --all` is the start. It would grow into a per-policy table over all sessions.
- **Draft format (2026-10-23):** a scorecard page with a rationale per criterion and a glossary
  (EXTEND renamed RETEST; guardrails split into hard and soft), drafted outside the repo (plan
  `~/.claude/plans/reviewing-item-4-in-soft-blanket.md`). Not yet in the repo: write it up as
  `docs/scorecard.md` once settled, then build it into `session_report.py`.

## 5. Bench features those need

**Done (2026-10-23)**, checked in `--sim` only; still needs a session on the arm:
- `--policy a,b`: trials run in rounds, each policy once per round from the same hover offset and
  its own hover, alternating order (a b, b a) so a drift over the session doesn't favour one.
  `--trials N` counts rounds: N × policies × spots pickups with `--layout`.
- `--layout NAME` (instead of `--positions`): trials walk the spots of a layout taught with
  `scripts/layout.py`, picking the tile detected nearest each spot. An empty spot is skipped (an
  observation) and the walk goes on. `session_report.py` prints success per spot x policy.
- `wrist.mp4` per attempt: every frame `policy.run` saw (for replaying a new policy, 2). Check on the
  arm that encoding keeps the loop at 30 Hz.
- Re-detect: already the case. Every trial scans before choosing, and the scans around it flag moved
  tiles (3).

Return accuracy, moved to 8, is done (2026-10-28): returns go to the tile's home.

## 6. Housekeeping

- ~~A pre-commit hook that runs the fast tests~~ Done: `scripts/hooks/pre-commit` (~20 s), on with
  `git config core.hooksPath scripts/hooks`; `pre-merge-commit` runs it on merges too.
- ~~Review the merged state after the 2026-10-23 worktree merges~~ Done (8 commits): the `record.py`
  save crash, one copy of each duplicated helper/constant (episode-log reader, gripper thresholds,
  held check, `grasp_point`, default hover), `bench.parse_args` for tests, `--help` and docs vs code.
  How to avoid a repeat is in CLAUDE.md "Worktrees and merging" (`data/hover_corrections.jsonl` now
  merges by union).
- End-to-end sim tests for the user-run scripts that have none (they're what catch a merge that's
  clean but broken): `layout.py` teach/view/capture, `make_policy.py` (a `--skip-build/--skip-train`
  path), `offline_eval.py` main and `--make-split/--add-eval-set`, `quality_report.py`, `mine_frames.py`.
  (collect_corrections and `mahjong/quality.py` have theirs.)
- ~~Review the scripts against each other after the 2026-10-23..28 worktrees~~ Done 2026-10-29 (the
  consolidate-* branches): record.py returns to homes and logs return samples, the gamepad deadzone and off-centre
  warning at every handoff, play reviews marked pickups, one copy of each shared helper.
- ~~Docs that go stale, merges that skip the tests, branches never closed~~ Done 2026-10-29: `tests/test_docs.py`
  (docs vs `data/` and the scripts' options), `scripts/status.py` (state from `data/`; the default changes with
  its evidence), `scripts/merge_pr.py` (tests the merged tree, then pulls main and closes the branch), session
  warnings when the checkout is behind origin/main, and the fast tests 96 → 11 s (FK without `np.block`,
  pytest-xdist in the hook).
- The face-down scripts, part done 2026-11-12 (`worktree-bench-face-down`): one copy each of the discard (`Arm.discard`), the
  discard pose (`config.discard_pose`), the zone as a spot (`markers.zone_spot`), a saved position as a target
  (`layout.saved_target`) and the set-down (`Rig.set_down`). Left, largest first:
  - **The wrist-camera retry around a pick.** `wall_test.py` (`attempt`), `base_cam_collect.py` (`do_placement`) and
    `crude_run.py` (`Run.pick`) each catch a lost camera, reopen it (`hardware.reopen_wrist_camera`) and pick again. A
    `Rig.pick` that retries would cover all three. bench, record, setup_check, collect_corrections and wrist_capture have
    their own loops, each tied to what they log, so leave those.
  - **One hover adjustment.** The hover raise for a top tile, the shift nearer the robot (`--top-back-mm` /
    `--wall-top-back-mm`) and `--hover-lower-mm` are each applied separately in `Rig.pick`, `Bench.hover_of` and record.py's
    hover. One helper, e.g. `kinematics`/`hover_correction`: (xy, raise, back, lower) → hover xy, offset and clearance.
  - **The shallow-grip question** (`crude_run.maybe_shallow`): jaws shut too narrow for `holds_tile`, which only a
    person can settle. Bench `--face-down` counts that as a miss. Worth sharing once a session shows it there.
  - Other scripts that pick by detection only: play's zone pickup already goes by the saved zone. `collect_corrections`
    and `setup_check` have no face-down case, and none is needed yet.
- Optional: a Claude Code skill / slash command, "review the latest session". It runs `session_report`, reads
  the contact sheet and compares the run with `--all`. Less needed now that `session_report` covers
  interventions and the CLAUDE.md says to run it first.

## 7. The next dataset

- Hover with the jaws narrowed (v2n: 27.2 %) instead of 90 % (skips ~3.5 s of narrowing per episode). The hover is
  per policy, so this is a data change. Because the narrowing is a time prefix, trimming the v2
  episodes (`trim_narrowing`) and retraining also works without new recordings. A/B it against v2
  at the current hover before changing the hover too.
  **Done since (2026-10-27/28):** v3 (88 jittered demos, `Yewy/mahjong_mat_pickup_jitter_v3`), v3b and v3c
  (95 demos) trained from v2n's narrowed hover, scored offline and benched; v3c was the default until v4 (9).
  The rest of this item is the v2n history.
  **2026-10-23:** `pickup_mat_cl_v2n` (`make_policy.py --source
  Yewy/mahjong_mat_pickup_lekiwi_cl_hover --version v2n --trim-narrowing`): 89 episodes, the 15 eval
  episodes left out, so unlike v2 its offline scores are honest. It is the baseline for v3. If it does
  worse than v2, record v3 at 90 % instead.
  **Offline (2026-10-23 18:00):** 0 freezes, lag −3 steps, close 0.18 s, grasp 1.8 mm: pass. Arm error
  0.70° vs v2's 0.21°: FAIL. v2 on the same post-narrowing frames is 0.25° and v2n on its own training
  episodes 0.23°, so the gap is mostly that v2 trained on the 15 eval episodes. The "not much worse
  than the reference" gates can't judge a policy against v2 until the golden set exists (neither has
  trained on it). Worst spot 21,+13: grasp 12 mm, plan descends 48 steps early. The bench decides it:
  paired v2n vs v2 at a few spots.
- Record with deliberate random hover jitter (±~6 mm), so the policy has to find the tile in
  the image rather than in the mat position. Hover improvements (1) are then safe without a retrain.
  **Built 2026-10-23:** `record.py --hover-jitter-mm R` (uniform over the disc, `--jitter-zero-fraction`
  0.2 kept clean, `--jitter-seed`); an episode keeps its offset through ← and discards. Each log row
  has `hover_jitter_xy`. Jittered demos stay valid hover-correction samples (grasp − detection).
  Record from v2n's hover (`--hover-gripper 27.2`); `make_policy.py --version v3` registers
  `pickup_mat_cl_v3`.
  Open: how many of v2's clean episodes to mix in; they carry the memorised per-position move.
- More episodes at the edges and on the second row. No pauses mid-episode.
- Consider an absolute gripper value instead of a delta (CLAUDE.md, Open items).
- Leave the eval split (2) out from the start.

## 8. Autonomous play

Detect → pick → place / discard as a loop on top of the bench's pieces (hover, `policy.run`,
place, discard). Do this after 4, so it builds on a policy the scorecard has shipped. The bench's
`--layout` walk is the same loop shape.

**Return accuracy (from 5): done 2026-10-28.** Every bench return aims at the tile's home (where it was
first seen this session) through `mahjong/return_correction.py`, a fit of where a set-down tile lands
given how off-centre the jaws held it. Each after-return scan logs the landing. 15 rounds at 6C landed
3 mm from home (median, worst 4 mm), vs 11 mm the day before
(`docs/retrospectives/2026-10-28_return_homes.md`). The play loop should place with
`ReturnCorrection.target(home, detection, grasp)`. Still to check: other spots, the reach's edge, a
`--layout` walk.

**Plan (2026-10-28): `docs/autonomy_plan.md`**: a review of MahjongBot's `mahjong_autonomous_play.py`,
what a clean hand means (a person only puts drawn tiles down; ~23 pickups, 23 set-downs and 27 name reads
a hand, so each must work ~99.7% of the time for 8 in 10 hands to be clean), no silent wrong tiles as a
gate, and the targets and guardrails. Decided: ArUco marker under the drawn tile (move it beside the zone
if zone pickups fall below the mat's ~95% or the detector reads its edge), a 2-row hand, no calls,
copies left tracked with ukeire.

**Built (2026-10-28), checked in `--sim` only:** `scripts/play.py` (docs/usage.md, "Autonomous play") on the
bench's pieces; `mahjong/game.py` (our own shanten, checked against the `mahjong` library, which this
package's name shadows; the discard choice; the hand checks); `mahjong/identity.py` (name votes per slot
over every scan, reset when a tile moves; reads the scans' per-frame `votes`);
`mahjong/markers.py` (the drop zone); the `ask` intervention class and `interventions.hand_grade`;
`session_report.py` prints a hand, `--all` every hand; `detector_eval.py` prints the wrong-name bound.

Next, on the arm:
1. ~~Teach `hand13`~~ (done) and the drop zone. `hand14` is the bench's version of the hand: hand13's slots
   plus S13 (WW, (0.223, −0.158), at the edge of the reach), where the drawn tile goes. Benched 2026-10-29
   (`20261029_094543_bench`, 73/75; S13 6/6). Lay the marker on S13 to teach the zone (only teaching reads it): `play.py` won't start until a bench
   session has picked up and returned a tile within 25mm of the taught zone (`markers.zone_test`). Then
   paired pickups on the marker vs a mat spot (the marker's pivot trigger).
2. A scripted hand: a fixed wall set out by hand, so it can be played again identically.
3. Set `identity.py`'s bars from the exam (they're guesses), after more exam sessions (one per
   lighting, ~1000 tiles: section 8 of the plan).
4. The soak: 10 hands across the lighting conditions, battery full to low. Target: 8 of 10 clean, no
   silent errors.
5. Not built yet: the drop-zone reading station and its self-labelling capture, battery / servo-temperature /
   brightness health checks each turn. The wrist name check is built as ask-only (`docs/name_check_plan.md`); removing a
   question because it agrees waits for its exam, except that agreement on a registered hand tile moves its question into the hand check.

A person now checks all 13 before the first draw (`Player.confirm_hand`), so "a person only puts drawn tiles down" no longer
quite describes a clean hand, and a wrong starting name now shows as a correction (attended), not a silent error at the end. The soak's
numbers should be read that way, and whether that check stays in the soak is the owner's call.

## 9. DAgger: corrections on the policy's own mistakes

Comes after v3 (sequence step 6), not before 8: DAgger fixes the situations the *deployed* policy gets
itself into, so doing it on v2 would teach fixes for a policy that's being replaced. Today → only marks
a moment and ACT carries on; DAgger needs a **takeover**: the operator takes the gamepad mid-pickup, and
the frames from then on are recorded with the operator's actions as labels. Constraints:

- Seed the gamepad from `Arm.commanded()`, never the measured pose (the takeover drop).
- Hold the policy's gripper command until the operator changes it.
- Store deltas from the attempt's hover (its first frame), not the takeover frame, or the labels mean
  something different from every other episode. The pre-takeover frames are the policy's own and
  shouldn't be trained on as demos (keep them, flagged).
- Log each takeover as a rescue (3), so the scorecard still counts it.
- DAgger data never goes into the eval set; the golden set (2) judges v4 against v3.

**Built (2026-10-28):** `record.py --policy ID` (docs/usage.md, DAgger). The policy drives until the first
press of A (`GamepadTeleop.takeover_pressed`; any touch took over at t=0 from stick drift), then the gamepad starts from `Arm.commanded()`.
Every frame is recorded, with `policy` / `takeover_frame` in the episode-log row and a `takeover`
rescue in the session. `dataset.build` keeps the frames from the takeover on, anchored at the hover
(frame 0), and leaves out episodes with no takeover. `make_policy.py --add REPO` trains on such a
dataset next to the main one.

**Round 1 done (2026-10-28/29):** corrections on v3c (`Yewy/mahjong_mat_dagger_v3c`) → `pickup_mat_cl_v4`
(34195 frames, 47000 steps), default since 2026-10-29 after the hand14 paired run (Status). **Round 2:**
`Yewy/mahjong_mat_dagger_v4`, corrections on v4 → `pickup_mat_cl_v5` (both DAgger sets, registered 2026-10-29,
`b6e2095`), default since 2026-10-29 after the paired bench against v4 (Status). Still worth targeting: the far spots, where v3b and v3c descended ~13mm deeper
than the demos (FK heights drift with reach, `.claude/rules/motion.md`), and S12 (7D), the only hand14 misses.

## 10. The tile detector

The YOLO detector (`assets/tile_detector.pt`) misses tiles now and then and often names one wrong. It
was trained on 2026-07-21 on 495 RealSense frames of another table and room, with tiles scattered and
turned. Since 2026-10-20 the camera is on the rear tripod over this mat, with rows of tiles, a
keyboard, a person and the discard bin in view: a scene it has never trained on. A tile is ~24×18 px
in the 848×480 frame, so similar faces (2/3, 7/8 of a suit) are close calls. Inference already runs
at 1280 px like training (no scale mismatch to fix).

**Built (2026-10-27): photos → exam → mining → retraining** (docs/usage.md, "The tile detector"):
- Every bench scan saves its 5 frames, depth and every box down to 0.25 confidence
  (`sessions/*/scans/`); `scripts/capture_frames.py` takes scans without the arm.
- The exam: whole `--exam` capture sessions listed in `data/detector_exam.json`, labelled in their own
  Roboflow project, never trained on. `scripts/detector_eval.py` scores found / named right / missed /
  extra and the mix-ups, by lighting.
- `scripts/mine_frames.py` exports the frames it struggled with (flicker, dropout, low confidence,
  glitch answers) and plain current-scene frames, pre-labelled for Roboflow. `scripts/train_detector.py`
  fine-tunes from the live weights with their July recipe, and refuses exam frames.

**Shipped 2026-10-28: v6x3** (`2fee0eb`): 97.1% right overall on the exam without flowers (the live
detector was 68.6%), docs/usage.md "The tile detector".

**Baseline on the standard mat (2026-11-04):** two more exam sessions, 48 frames, took the exam to 103 frames (Roboflow
v7). Without flowers the live detector got 80.9% of the mat's 587 tiles right: 93.2% found, and 72 of the 547 found named
wrong. The commonest mix-ups, whole exam: 3D->5D x14, 3B->4B x8, 7B->6B x8, 7C->6C x6, 2B->4B x6. Upright rows and turned
tiles scored the same (80.7%, 81.1%), and October's same-lighting session got 93.4% on another surface, so the mat looks
like the cause; arrangements differ too, so that isn't proven. Labels were read from enlarged crops and checked as one
complete set per frame; no person has spot-checked them.

**Shipped 2026-11-04: v7x3** (`24a163b4`): 61 labelled standard-mat frames (20 from bench scans, one per arrangement; 41 of
17 confusable tiles, `20261104_110459_capture`) on top of v6's, session frames repeated 3× in train. 96.8% right on the mat
(was 80.9%), 97.6% on the whole exam without flowers (was 86.2%), 96.7% with them (was 86.1%). No training frame shares more
than a third of an exam frame's tiles; box centres moved a median 0.1-0.15 px, so the hover correction should hold. What's
left is confident: a clear 3C read as 2C at up to 0.96, six times. The same person's reading (Claude's, from crops) labelled
the exam and most new training frames, so a shared misreading wouldn't show. Only lamp-on capture frames were added.

**v8 (2026-11-04, `47bbd02d`):** the first real hand (`20261104_183142_play`) showed what the exam couldn't: upright tiles in dim
light on this mat, 5C read as 9C and 3C as 2C, confidently, on faces a person reads at a glance. Its frames are labelled from the
person's names (`scripts/hand_frames.py`), not from crops. Numbers and limits: `docs/retrospectives/2026-11-04_hand_labelled_detector.md`.

**Next, on the hardware:**
1. Bench it on the standard mat, then `name_report.py`: a person's names are the check on the labels that the exam can't be.
2. More exam sessions for the lightings and arrangements still missing (dim, tiles pushed together, flowers on this
   mat), for the wrong-name bound (showing under 0.3% takes ~1000 tiles with almost none wrong). A new session changes the exam: score both detectors on it again.
3. Not yet: `record.py`'s scans don't save their frames (the bench and capture do). Add it in its own
   change (record.py is shared with other work), then recording sessions feed mining too.

**Ideas for later (plan steps 4-6), only if the exam still shows the problem they solve:**

- *Depth tile candidates (missed tiles).* The table plane is already fitted (`config.table_z`), so
  depth needs no per-frame RANSAC: project the scan's depth (now saved as `depth.npz`) into the base
  frame, subtract the plane, keep 10-30 mm (a tile is 20 mm tall; depth noise is ~2-3 mm at 0.82 m),
  and mask to the mat (the arm, base, bin, keyboard and a hand stand above the plane too). Split
  touching tiles by the 35×26 mm face. Then each blob without a YOLO box is a missed tile (a mining
  trigger, and a crop to classify), and a box with no blob is likely a false detection. **Keep aiming at
  the box centre**: the hover correction and v2's memorised move are fitted to `detection_xy`, and a
  blob centroid would shift it systematically. Depth edges blur by 2-4 px on a 24 px tile: fine for a
  crop, not an exact box. On the dark desk `layout.find_tile` (white face on dark) does much of this
  from colour already; depth adds robustness to light and to a light background. Test on synthetic
  depth (plane + raised blocks, a touching pair, a tall object) and on saved scans.
- *A crop classifier (wrong names).* Re-running the full-scene YOLO on an upscaled 24 px crop of the
  same frame gives it no new pixels and an input unlike its training. Better: a small 38-class
  classifier (e.g. YOLO-cls nano on ~64 px crops) trained on crops cut from the labelled boxes, run on
  *every* tile, its vote combined with YOLO's. `merge_tiles` takes the single most confident read
  today; voting across the 5 frames (and both models) would steady flicker too. Only worth it if the
  exam's mix-up list is still long after retraining.
- *More pixels per tile.* Stream colour at 1280×720 or 1920×1080 (depth aligned to it): ~1.5-2.3× the
  pixels on each face. It changes the detector's input, so it means a new capture and labelling round:
  decide before step 2's big labelling round if the mix-ups are between near-identical faces. The
  sharpest view of all is the wrist camera at the hover (~4 cm above the tile): a name check there,
  before ACT starts, would catch a wrong tile before the arm commits to it.

## Open items

- Far corners (e.g. 7B) are out of reach after correction.
- RealSense recalibration at table height across the workspace would shrink the correction needed.
- Recording/deploying at servo I=8 would remove most sag; needs a new dataset and corrections.
