---
paths:
  - "mahjong/policy.py"
  - "mahjong/dataset.py"
  - "mahjong/quality.py"
  - "mahjong/offline_eval.py"
  - "scripts/record.py"
  - "scripts/make_policy.py"
  - "mahjong/recipe.py"
  - "scripts/quality_report.py"
  - "scripts/offline_eval.py"
  - "scripts/spot_novelty.py"
  - "data/policies.json"
  - "data/eval_split.json"
  - "mahjong/takeover.py"
  - "scripts/train_remote.py"
---
Recording, datasets, training and scoring a policy. Evidence in `docs/invariant_notes.md`.

- DAgger (on the default policy; wall picks add `--wall-station L2`): `record.py --dataset Yewy/<new> --policy pickup_mat_cl_v13`. The policy drives, and a press of A
  (the rightmost face button, `gamepad.TAKEOVER_KEY`) hands you the arm. Training uses only the frames from the takeover on, as deltas from
  the hover: `make_policy.py --source <main> --add <dagger>`. The same from wherever a pickup fails in `bench.py`, `base_cam_collect.py`,
  `wall_test.py` or `crude_run.py`: `--dagger-dataset Yewy/<new>` (`mahjong/takeover.py`; A again saves, Esc throws away; a takeover is a
  rescue, so the attempt isn't clean).
- Training recordings: `record.py --hover-jitter-mm 6`, so the policy finds the tile in the image (v2
  learned a fixed move per position). Eval recordings have no random jitter; the golden set's `jitter`
  slice uses a fixed list (`--hover-offsets-mm 6x,-6y`) so it can be recorded again identically.
- A pickup stops itself once the tile is held and lifted for 1.5s (`policy.py`), capped at 16s.
- Score a policy offline (GPU, minutes): `python scripts/offline_eval.py --policy pickup_mat_cl --against
  pickup_mat_cl_v1 [--by spot|lighting]`; tables per slice and the gates.
- **Datasets store joint deltas from each episode's first frame** (gripper too). A policy only works from
  the hover its episodes started at — that hover is stored per policy in `data/policies.json` and the
  bench uses it. Changing the hover (e.g. gripper 90% → 27.2, v2n) means a new dataset, or trimming old
  episodes to match (`dataset.build(trim_narrowing=True)`). Two policies compare one change only if they
  start from the same hover (v3 vs v2n: record v3 at `--hover-gripper 27.2`). `--hover-gripper` below a policy's own
  hover closes the jaws that much further on the way down: v6 and v7 at 21% commanded 12-15%, a tile reads ~11%, and 22 of
  28 attempts pushed the tile (2026-11-03, the likely cause, not proven). Mixing recordings needs their gripper deltas to
  agree; deltas start from the measured reading, which lags the command. v18 (2026-12-24) mixed 27.2 demos into 20.6 data and
  took its source's 20.6: jaws ~10% on the way down, 0/4; at 26.8, 4/4. `make_policy.py` registers the source's opening, so check it against the new recording's. `docs/retrospectives/2026-11-03_standard_mat_data_review.md`.
- **A turned hover is part of the hover** (`"turned": true` in its record; `record.py --turn-hover`, 2026-12-26): the jaws start lined up with
  the tile (`layout.hover_heading`), not ~8° clockwise on the `-fwd` layouts. Deltas from the two starts differ by that roll, so they never mix
  (`dataset.check_turned`, `takeover.same_hover`), and a policy keeps its own kind everywhere it runs: **a new loop that hovers for a policy
  passes `heading_deg=layout.hover_heading(hover, spot)`**. The wrist look stays unturned (its thresholds were measured there). Unconfirmed on the arm.
- **Joint deltas also tie a policy to where the arm is mounted; `make_policy.py --actions tool` is the untried way round it** (2026-12-26,
  offline only). State and action become gripper motion from the hover (`mahjong/tool_actions.py`), worked back into joints inside
  `Policy`, so everything downstream still sees joint deltas. Whatever calls `step` or `plan` itself must call `anchor_at(hover joints)` first
  (`next_command` does). Recordings stay joint deltas; only the built dataset differs. It doesn't loosen the hover rule above: openings
  still have to match. A small error in gripper motion can be a leap at a joint (18° at old S13, near full reach), so `next_command` caps these
  policies at 2° a joint per command (`tool_actions.MAX_COMMAND_DEG`; real pickups stay under 1.6°), the jaws' closing held back with the arm. The solve starts from the last command sent, never from the
  policy's own last answer, which can be another arm shape. The residual RL refuses these policies. Unconfirmed on the arm. Don't zoom or crop the pictures in training: the tile's size is what says how high the hover is.
- **Idle frames teach waiting.** A policy has no clock; still frames all look the same, so it learns to
  wait at the hover forever (v1). Training datasets drop idle frames (`dataset.build`); new
  recordings should avoid pauses before the descent.
- **Torch on all 24 threads made ACT's step 28.6ms of a 33ms frame**, almost all of it the wrist image's resize. On 8 it is
  4.1ms, with the same actions to the last digit (2026-12-01). `policy.Policy` caps the threads (`policy.TORCH_THREADS`).
- **Lighting is part of the policy's input.** v2 was recorded with the lamp behind the robot on and
  froze on the first row in a dim evening room without it — but went 9/9 in daylight with the lamp
  off (2026-10-23). What matters is enough light on the mat, not the lamp itself. Every session
  records daylight / lamp / ceiling lights as structured `conditions`
  (`config.SETUP_QUESTIONS`); compare across sessions with `session_report.py --all`.
- **So is the surface under the tiles.** v5, trained only on the black top, closed its jaws 45mm in the air on a
  green grid mat. `make_policy.py --augment --replace-mat 0.7` helps, but the swap is fixed in the image, so also record a
  few real episodes on each new surface and score on ones never trained on (`offline_eval.py --by surface`). Each session
  records its surface (`config.SETUP_QUESTIONS`). Run `setup_check.py` on a new surface first, and check it lies flat.
  Evidence: `docs/invariant_notes.md`.
- **v2 repeats a memorised x/y move instead of steering to the tile.** Success rate hides this, since the jaws
  tolerate ±6mm; check a policy with `bench.py --hover-perturb-mm`. For v2: don't change the live hover
  (`data/hover_model.json`) or fit bench samples. Compare bench and demo shifts per position, never against a mat-wide
  median. Evidence: `docs/invariant_notes.md`.
- **Closing high is what a miss looks like, and only the arm shows it.** Tip under 10mm above the grasp point as the
  jaws close: 127/130 picked; 20mm or more: 3/25 (295 real attempts, `grasp_clearance_m`; `session_report.py` prints it).
  It held on the 473 attempts after it was chosen (2026-11-04 to 11-17): under 13mm 92-96% picked, 13-16mm 66%, mostly
  face down. **It is one miss type, not the only one:** in `20261123_085733_bench` (v13 vs v14, face up) all 10 misses, at S11, S13 and S14,
  closed at 1-6mm with the jaws shut on nothing, as 40 of 46 picks closed under 10mm; the same v13 had picked 28/28 face up on 2026-11-18. Closing
  low is normal (S12 and S14 closed at or below 0mm and picked 4/4 on 11-12 and 11-18). `session_report.py`'s misses section says
  when height doesn't explain a miss; then look at the wrist video, not the height. It explains an attempt; it doesn't rank policies (v13 closed 13mm+ 5 times to v11's 1 and picked more).
  Teacher-forced scores don't see it: v6 and v7 tied on arm, grasp and timing error over 53 demos they never trained on,
  while the bench had them at 6/14 vs 11/14, and v10/v11/v13 tied again while the bench had them 23/25/27 of 28 clean. The
  offline gates are freezes and, against a reference, arm error and grasp point; descent lag and close timing failed
  working policies, so they're printed only. Evidence: `docs/retrospectives/2026-11-03_eval_validity.md`,
  `docs/retrospectives/2026-11-17_scorecard_refresh.md`.
- New recordings go to a new dataset name (`record.py --dataset`, required); never append to one recorded
  from a different hover (record.py refuses different features). One eval set holds all its slices and
  tile layouts: each episode's log row records its slice, layout spot and hover offset.
- Dataset → policy: `scripts/make_policy.py` (settle its options with `--dry-run` first; training takes
  hours). Uploads are public under `Yewy/` unless `--private`. **A new version is the default's datasets and options plus the
  new recording**: v12 (2026-11-17) was started from a one-dataset example, trained on 15k frames where v11 had 88k, and was
  thrown away. `mahjong/recipe.py` (used by `make_policy.py` and `train_remote.py`) stops a run that leaves out one of the default's datasets (`--leave-out REPO` to mean it),
  and the dry run prints the default's frames and steps beside the new run's.
- **Eval episodes are never trained on**: held-out episodes and eval-only recordings in
  `data/eval_split.json` (`make_policy` leaves them out; `--slice` other than `train` marks eval recordings).
  Folding an eval set into training retires it: record the next one. Don't change an existing split
  (scores stop comparing). Offline scores screen; the bench decides what ships. Face-down eval demos:
  `record.py --slice facedown --layout even-hand14 --face-down` to a new eval dataset (none recorded yet), then
  `offline_eval.py --add-eval-set REPO` before any `make_policy.py` run: until it's in `eval_sets`, `make_policy.py` trains on
  it and nothing scores it.
  The slice isn't gated until it has a baseline.
- **A lone tile closes higher than one in a full layout, and S8 is where it crosses the line** (partly confirmed, 2026-11-05). What seems to matter is white
  face-up tiles near the target: about 8mm with them, 13-18mm with none or only green backs, and turning the lights on doesn't close the gap (a pattern across 4
  sessions, not a deliberate test: `docs/retrospectives/2026-11-09_face_down_progress.md`).
  v8 at S8, from the same hover pose and 41mm hover as when it picked 6/6 at 5-9mm among a full hand, closed 21-28mm up on a lone
  tile and missed 7/7, face down and face up; with neighbours around it, 14-16mm and 1 of 2 completed picked. A hover 4mm lower
  closed only 2-3mm lower, so the hover isn't the lever. Bench and collect near-row spots with their neighbours in place, and
  record demos on isolated tiles. Evidence: `docs/retrospectives/2026-11-05_arm_collects_base_camera_photos.md`.
- **"Gripped low" (short of the tile's middle, toward the robot) is measured, and the neighbours are part of it** (2026-11-23).
  Where the close landed in x less the tile's x, against the bench attempts not marked `d` at that position: marked-low
  attempts sit a median 5.5mm short, unmarked ones 0.1mm. `quality_report.py --grip-reach` finds demos that teach it. v13
  at S14 with no neighbours steered about 10mm further out, closed about 12mm high, and picked 4 of 10, so some short grips
  may be keeping clear of the next tile out. Drop short demos only where the spot keeps enough of them (the report warns),
  and bench a filtered policy with its neighbours in place. Evidence: `docs/retrospectives/2026-11-23_v13_grip_and_wrist_calibration.md`.
- **A sideways tile looks like a bad demo to every score fitted on upright ones** (2026-11-28). The 8 sideways episodes of
  `mahjong_facedown_daytime` (wrist roll 90-103° at the close) were all 8 of its slowest, and 7 of them looked 10-16mm
  "short" to `--grip-reach`. Face-down backs log no angle, so `quality.tile_turn` reads it from the roll: sideways episodes
  are marked and never flagged or proposed. Before dropping a demo on a score, check its `turn` column.
