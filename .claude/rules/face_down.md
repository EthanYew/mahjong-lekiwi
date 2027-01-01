---
paths:
  - "mahjong/face_down_rig.py"
  - "mahjong/scripted_aim.py"
  - "mahjong/wall_test.py"
  - "scripts/wall_test.py"
  - "mahjong/crude_run.py"
  - "scripts/crude_run.py"
  - "mahjong/face_down_play.py"
  - "scripts/play_face_down.py"
  - "tests/test_play_face_down.py"
  - "mahjong/base_cam.py"
  - "scripts/base_cam_train.py"
  - "mahjong/base_cam_collect.py"
  - "scripts/base_cam_collect.py"
  - "mahjong/camera_poses.py"
  - "scripts/teleop_view.py"
  - "mahjong/privacy.py"
  - "scripts/blur_faces.py"
  - "mahjong/photo_review.py"
  - "scripts/base_cam_review.py"
  - "data/camera_poses.json"
---
Face-down tiles: drawing from the wall station, the base camera's reader, the crude turn, face-down play. Plan and evidence in
`docs/face_down_plan.md`.

- **Face-down play asks a person to confirm every read, unless `--unattended`** (`scripts/play_face_down.py`). The base camera's reader
  has passed no exam, and its two wrong reads in its first crude run came at 41% and 61% (`20261117_140038_crude`). So a person checks
  the 13 once and each drawn tile. `--unattended` takes the reader's names at the owner's request (2026-11-17): wrong names can get in
  silently, so the gate is checked after the hand instead: **an unattended hand counts toward play-ready** (the owner's decision,
  2026-11-20) only once every hold's photo has a verdict (`base_cam_review.py --play`, then `play_face_down.py --report`) and the
  end check matched. One wrong name found there is a silent error: it stops play, as play.md says. An end check taken on the owner's word
  (`--end-check --on-my-word`, their call, 2026-11-25) stands in for a matched one, and the tally says so; the review still applies. **The face-down target is 8 of 10
  consecutive hands clean, 0 silent errors** (clean allows up to 3 fixes since 2026-11-20; the tally doesn't count that yet) (`docs/autonomy_plan.md`, "Face-down hands"). A hand not yet reviewed counts for nothing.
- **An unsure read is no name** (`--reshow-below` 0.6, the owner's ask, 2026-12-29). The reader always answers with some tile: one that had swung round
  in the jaws, its back to the camera, was taken as a 2B at 12% (S10, `20261120_071428_play_fd`), and the jaws read a normal 9.5. So the tile is set down,
  picked up and shown again once, attended too (`Player.read_or_regrip`, `crude_run.REGRIPS`: 1 since 2026-12-30, the owner's call), then a person names it from the last look's photos, which are kept as a hold: unsure isn't faceless
  (`20261229_224836_play_fd`, S10: a 6C plain in all 9 photos, dropped, and the person had to lift it), and only `X` drops them. A second look in the same grip never
  changed an answer (4 of 4). Of 185 reviewed holds the 178 right were 0.64 up; 3 of the 7 wrong were over 0.6 (a 7D read 6D at 89%), so this doesn't
  catch every wrong name. Unconfirmed on the arm.
- **`--reveal`: the starting 13 are named from above, face up, and a person checks them even with `--unattended`** (2026-12-27, the owner's ask: less time a test
  hand). They're there to turn the tiles over, so the check costs one Enter and no starting name is only the detector's, which misreads some tiles
  steadily (`identity.ALWAYS_ASK_READS`). Then every slot has to show a back in a scan (`not_flipped`) before the arm goes near. Nothing sees two tiles
  swapped while they're turned: only the end check does. It's counted apart in the tally (`hand_tally.lines`), as the robot didn't pick, read or
  set back those 13. Unconfirmed on the arm.
- **A tile is shown only at `base_cam_collect.READ_POSES`, not every saved `base_view_*`.** Moving the arm ~110mm forward (2026-12-10)
  left poses 1-4 unfit to read from; `base_view_5` was taught there (2026-12-27), 6 and 7 on 2026-12-29 for more angles: the reader's confidence
  is added up over the poses that have a box, and `unused_poses` names the ones that don't. `--reshow-below` was set on one-pose reads, so
  poses that disagree bring more regrips. The installed reader, never trained on these poses, named 54 of 54 photos right at each of the three, at 0.95
  (`20261227_224716_holdup`, `20261229_203858_holdup`: EW, 1B and 7C only, lamp light); whether three beat one on hard tiles is unmeasured. A pose with no tile box can't be read: a box is
  drawn from photos at that pose, never copied from another.
  A direct swing to 5 dips to 72mm commanded over the hand's right side, about 1mm inside the margin `test_arm.py` holds it to,
  and the real mat was touched 1-13mm above config's plane: a carried tile clears flat tiles by about 1mm if every error is at its
  worst. 6 and 7 stay higher (86 and 77mm), and 18 holds went there clean via the rest, not by the direct swing play uses. Watch S9-S14 on the first run. Unconfirmed on the arm.
- **A face-down turn doesn't go to rest between moves**, only before a question, the RealSense window, after a miss and at the end
  (`Rig.direct`, `--via-rest` for the old way). motion.md has the detail.
- **The drawn tile stays in the jaws through its read** (`Run.in_jaws`, 2026-11-26), so a thrown one never touches the drop zone. Its
  face is underneath there, so anything that has a person look at the tile (X, no frames, `--no-view`, no read) sets it down first
  (`Run.onto_zone`), and so does a win, for the end check. Unconfirmed on the arm.
- **The end check comes after the arm is closed, so it asks with the bare `input`, not `Player.ask`** (which rests the arm first). Every
  finished hand crashed there until 2026-11-25 (`20261125_214715_play_fd`), unseen in the sim because a disconnected `SimRobot` still
  answered; now it raises. `--end-check` finishes a hand that stopped there.
- **A hold saved in play trains nothing until a person has reviewed it** (the owner's rule, 2026-11-17). Unattended, its name is the
  reader's own, and training on that teaches the reader its mistakes. Every hold is `review_first`, and `base_cam.rows` is the one check,
  so training, `base_cam_collect`'s counts and `--counts` all leave it out until `data/holdup_review.jsonl` has a verdict
  (`base_cam_review.py --play`).

- **A green hand in the wrist view pulls v8 back at station F.** The jaws moved about 5mm further out on an empty mat and 2-8mm back with the hand laid, closing short (2026-11-09), so a wall result counts only with the hand in place. Evidence: `docs/face_down_plan.md`.
- **A two-high stack behind the target pulls v8 forward, and a top tile gets the next column's** (station F, 2026-11-09; 3 top tries). The jaw tips moved 9.4-9.7mm out from the hover with a stack
  behind, 4.8mm beside flat tiles, and a raised hover starts ~4mm further out. Top tiles 0/3, closing at a fine height: the error is forward, not height. A hover 10mm nearer the robot fixed the top tile (8/8) and broke the bottom one (0/2, closing early and shallow, against 10/10 at the regular hover), so
  only top tiles got it (`--top-back-mm`). **No script shifts by default since 2026-12-27**: it was for v8 at F; v18 stopped short with it at L2, and v20 was clean on 5/5 top tiles there without it. Evidence: `docs/face_down_plan.md`.
- **The wall is read along as well as across, off its near end, with the arm swung aside** (`lay.near_end`, `Arm.step_aside`, scripted pick only, 2026-12-29).
  At every station (`lay.WALL_ALONG_AT`), but the arm swings aside only at L2 and L3 (`WALL_ASIDE_AT`): aside, it's over the stations beyond the hand, which it's clear of when folded. At rest it covers L2's end, and then the outline's place along the wall is up to 25 mm out: never aim by `read`'s. The next stack's near end looks the same 35 mm on, so with anything
  hidden before it nothing is read. After the picture the arm goes back to `RAISED_REST`, so the hover comes in from the side away from the hand, as ever.
  **Not read, it looks once more, then the default policy picks that tile** (`Rig.learned`, `play_face_down.py`, `crude_run.py` and `play_match.py`; the owner's ask, 2027-01-01), or a person is asked (`wall_test.py`, which scores one policy, or no GPU). Never the script: gone for by the station, a stack 9 mm nearer the robot was gripped off its middle and the next one moved
  (`20261229_201014_wall`, draw 5; the other 5 were read and clean). The asking and the policy's pick are unconfirmed on the arm, and so is aiming by it anywhere but L2.
- **A flat tile around the hand is aimed at 5 mm nearer than it lies** (`lay.FLAT_NEARER_M`, 2026-12-29): on 10 of them the jaws closed about 6 mm too far out, and not on tiles from stacks, so it isn't
  the front row's reach, and one with nothing near it was as far out, so it isn't a neighbour. **Likely the overhead camera, which had moved about 10 mm by then** (next item): measure it again before keeping it. A stack's bottom tile isn't shifted: L2's three were 1 mm out, none has been tried around the hand. Unconfirmed on the arm.
- **Grips off the same way mean something moved, and the overhead camera is asked first** (`mahjong/drift_guard.py`, 2026-12-29). It had shifted about 7 px (10 mm by
  `setup_check.py`) since the runs of 12-27 and nothing said so: 17 of 17 flat tiles gripped 4-8 mm too far out (`20261229_224836_play_fd`); lined up again, the next hand's 17 looks were
  1.4 mm out (median, `20261229_231039_play_fd`; 2 mm in at S1-S3 to 3 mm out at S13, which fits a 0.88 degree turn: `setup_check.py` read the camera 0.92 degrees round from the 12-27 run's, inside its pass line). So the scripts with a RealSense check it against the setup reference before the hand is laid (`camera_ok`), and 3 wrist looks in a row over 4 mm
  the same way stop to ask (`wrist_shadow.Drift`, `grips_ok`; one tile picked again counts once). It asks and never shifts the aim: a shift learned from a moved camera is wrong once it's put back, so
  **don't fit an aim to a session whose `camera_check` isn't ok**. The reference is a file of the checkout's: from another calibration it's not checked, only said. The asking is unconfirmed on the arm.
- **A stack is laid by two outlines, the bottom tile's and the top one's** (`guide_frame(stacked=True)`). The camera sees the top tile of two 5 mm off at the front row: lined up on a one-high outline, stacks stood that much too near the robot.
- **The base camera sees the room, so what it saves is face-blurred.** A pose model (`assets/yolo11n-pose.pt`), not Haar cascades,
  which blurred the tile's printing; the held tile close to the camera is seen as a person, so a "person" over 65% of the frame is
  ignored (`mahjong/privacy.py`). The blur lowers the chance of a face in a photo; it doesn't rule it out.
- **A classifier learns whatever separates the tiles, the scene included.** Each tile's base-camera holds taken in a row, a classifier with the tile
  blacked out still scored 99% (2026-11-06). So tiles are collected interleaved, never one alone, `base_cam_train.py` runs a greyed-out control,
  and a score counts on a session never trained on. Collected that way and cropped to the tile, a reader trained on either the cluttered room or a blank white
  background read the other at 97% (6 tiles, 2026-11-09). Another room is untested.
  They aren't moved between spots since 2026-12-30: the crops at `READ_POSES` end above the mat, and with the tile greyed out named the spot 22 times of 54 (18 by chance).
  A pose that sees the mat needs the moving back. So a tile is picked from one spot many times in a row, and each return is aimed from where the overhead camera reads it
  (`base_cam_collect.py`'s `find_tile`): by memory the errors would add up. Unconfirmed on the arm.
- **The photo review asks nothing in the terminal.** A right-click rename asked there, and the window looked frozen while it waited;
  with OpenCV's Qt build a right-click also opened Qt's own menu, which held the window until closed (2026-11-26). So the name is typed
  in the window (`photo_review.Reviewer.type_key`) and it opens with `WINDOW_GUI_NORMAL`. `X` there is no tile visible (`NO_TILE`): such
  a hold can't be named, so its hand is not verified (`hand_tally.blind`): never clean, since whether its name was right is unknown,
  and not waiting, since no review can ever settle it.
- **`X` at an attended draw has the arm pick the tile off the drop zone again** and show it again (`crude_run.REGRIPS`), and the
  hold saved is the new look's: a faceless hold teaches the reader nothing. After the last regrip, `X` drops the photos and the
  person names the tile by looking; no hold is saved. Unconfirmed on the arm.
- **The scripted pick in face-down play is told where each tile lies by a look with the arm parked** (`scripted_aim.Aims`, `crude_run.py`'s too; `--policy scripted_pick`, 2026-12-27):
  the arm hides the mat, and a tile it set down itself lies up to 9mm off, where the script, which can't see, starts to miss (6mm across: 85% in the simulator).
  A picture is good only for tiles not touched since (`Aims.view`, `moved`), so anything new that moves a tile there has to say so. Of 2,600 saved
  readings of backs in the hand's slots 1 wasn't placed, so an unread tile is asked about, not gone for blind. Never retried by itself after an Esc, or at the
  wall, but for a stack found one tile high (next). Unconfirmed on the arm.
- **A stack is taken to be two high until a draw finds it isn't** (`Run.pick`, `Player.shows_one_high`, 2026-12-29, the owner's ask). Draws went top, bottom, feed by the turn's
  number, so on a wall laid one high the script closed on nothing (`20261229_231039_play_fd`, turn 1). Now the scripted pick shutting its jaws on nothing at the top tile's height,
  where the camera had placed the stack, is taken as proof, and it looks again and goes for the tile on the mat. The jaws must have met nothing on the way
  (`scripted_pick.met_nothing`: 6 steps from 15 to 4 in all 3 empty closes; on a tile they slow at 10 and stop at 7), or a top tile squeezed out would pass for none.
  Anything less (a policy, `g`, no reading, Esc) asks a person (`1`).
  What's fed next goes by the tiles left on the station (`Player.wall_left`, in the checkpoint), never the turn's number. **Never start low on a guess**: a wrong "two" costs one
  empty close, a wrong "one" can lift two tiles. The camera's depth isn't used: at L2 stacks read 6-19 mm over the hand's tiles (17 scans, 12-27) and single tiles -2 to 4
  (10 scans, 12-29), too near each other with one tile misread. Unconfirmed on the arm.
- **The drop zone's tile is looked for further out than a slot's, never on top of the tiles beside it** (`lay.ZONE_REACH_M` with `taken`, 2026-12-29). A tile
  carried there from the wall landed an estimated 14-18 mm off, past the 16 mm looked for, and all 5 looks that placed nothing were there. On cases cut from real scans: 20-25 mm off,
  1 of 96 read before and 95 now; 10-15 mm clear of the tile beside it (pasted there), 57 of 99 and 92; no wrong place in 456, and nothing found on 179 empty ones. At `lay.FAR_SCORE` 0.6 all
  were read, but a tile was found once where there was none. The wide look needs `taken`: without it a neighbour is in reach.
  The slot just emptied isn't in it once a later picture is taken (`Player.view_emptied`), and is again once it's filled.
  The jaws need about 9 mm on the S5 side and 19 on the S9 side (`return_place.JAWS`, off the meshes): with less, a person is asked, named the tile in the way
  (`Player.no_room_for_jaws`). Unconfirmed on the arm.
