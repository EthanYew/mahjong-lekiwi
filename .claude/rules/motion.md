---
paths:
  - "mahjong/arm.py"
  - "mahjong/kinematics.py"
  - "mahjong/config.py"
  - "mahjong/hardware.py"
  - "mahjong/sim.py"
  - "mahjong/hover_correction.py"
  - "scripts/bench.py"
  - "scripts/record.py"
  - "scripts/play.py"
  - "scripts/collect_corrections.py"
  - "scripts/hover_samples.py"
  - "scripts/response_test.py"
  - "tests/test_arm.py"
  - "mahjong/motion_watch.py"
  - "mahjong/rl_env.py"
  - "tests/test_motion_watch.py"
---
What must stay true of anything that moves the arm. Each cost a debugging round on hardware; evidence in `docs/invariant_notes.md`.

- **Never start motion from the measured pose.** The servos (lerobot's I=0) sit 5-13mm below their
  command; re-commanding the measured pose makes the arm drop again. Interpolate from `Goal_Position`
  (`Arm.move_to`), seed teleop from `Arm.commanded()`. `tests/test_arm.py` catches a regression.
- **A mid-run reconnect reopens the serial port and nothing else** (`Arm.reopen`): `robot.connect()` switches the motors'
  torque off and on and `Arm.connect` commands the measured pose. A silent arm is retried, then a person is asked
  (`hardware.recover_arm`); it carries on only with every motor powered and holding the last command. Motors left
  powered need the port closed (`Arm.leave_powered`): lerobot's destructor otherwise switches them off at exit. A script
  closes down through `hardware.shut_down` and `put_arm_away`, never bare cleanup calls: on 2026-11-27 a cleanup died on
  the same read and left the session open. Unconfirmed on the arm. Evidence: `docs/invariant_notes.md`.
- **Nothing measured counts across a lost arm**: the bench and `wall_test.py` void the whole pickup, held tile or not,
  `record.py` the episode, `collect_corrections.py` the line-up, each by `Arm.recoveries` around the whole of it
  (`Rig.pick`: `arm_lost`, kept apart from the stop reason, which a camera stop owns). A face-down hand and photo
  collection carry on with a tile they hold.
- **An exception to "never start motion from the measured pose": the sim-trained student's first step starts from the reading** (`mahjong/student.py`), because the
  sim it was trained in resets its command to the reading (`sim_twin/rl/mdp.py`). Under the servo fit to the real arm's
  traces (`sim_twin/assets/servo.json`: lift lean 3.0 over a 2.6 band, elbow 1.5 inside 1.8) that moves the lift about 0.4°
  at the hover, as it does in the sim; starting from the hover's command instead would show the student a few degrees of
  command it never trained on, at its first step. Unconfirmed on the arm: watch the first step of the first attempts.
- **Arrive at hover heights from above** — a P-only servo holding against gravity stops further short
  arriving from below. `Arm._settle` handles it.
- **Hold the gripper's commanded value** until a release. Policies grip by commanding 0 (jaws stall at
  ~11 on a tile); commanding any fixed "closed" value or the measured reading loosens or opens them.
- **Heights are above the grasp point** (`config.grasp_z`, table + 5mm); the tile top is ~15mm higher.
- **Rest is where the unpowered arm settles** (`config.REST_POSE`, from `sessions/parked_pose.json`). The old
  folded rest sagged ~8° onto the stops at every disconnect, and each connect then lifted the arm via
  `RAISED_REST` and folded it back before doing anything. Re-measure it if the arm or its stops change.
  **With a tile in the jaws, rest is `HELD_REST`**: the wrist flexed up 20° (`HELD_REST_WRIST_UP_DEG`), the tile's end ~38mm
  higher by FK. With the arm 110mm forward (2026-12-10) a tile held at `REST_POSE` hit the base's wheel and a shallow grip lost
  it. `is_at_rest` counts both. The angle is from FK, not measured against the wheel. Unconfirmed on the arm.
- **Moves between rest and the table go via `RAISED_REST`** so the gripper clears the LeKiwi base.
- **In play, a held tile goes straight from its pickup to where it's set down; everything else goes via rest** (`Bench.direct`, `Arm.travel`;
  `play.py --via-rest` for the old way; the bench always rests, but for a pickup right after a wrist look at that tile: `Bench.look_at_home`
  leaves the arm over it, with the overhead pictures taken before it went, and rests if a person was asked, the camera was reopened, the arm recovered or the hover is called off. Unconfirmed on the arm). The RealSense can't scan with the arm out: at the discard pose it covers S7-S9. So
  that pickup has no scan of its own, and the scan after the release answers for it: `handled_xy` on an after-return scan, or an `after_pickup` scan
  marked `released` for a discard (`interventions.handled_points`), so what it handled isn't taken for a person's doing. A miss or a key pressed goes to
  rest and scans at once. The return model was measured arriving from rest, so the move to a slot turns the pan past and comes back the same way
  (`TRAVEL_PAN_BACK_DEG`, reasoned from the height invariant, not measured). Unconfirmed on the arm.
- **Face-down play goes from move to move and rests only to ask** (`Rig.direct`; `crude_run.py` and `play_face_down.py`, `--via-rest`
  for the old way; `base_cam_collect` and `wall_test` always rest). Nothing scans the mat mid-turn, so the rests were only travel: 5 trips
  a sim turn, now 2. It rests before every question (`crude_run.Run.resting`: a person may reach in, and an arm held out while they type
  only heats the servos), before the RealSense guide window (`face_down_rig.prompt`), after a miss, an abort or a takeover, and at the
  end. `hover(direct)`, `place(direct, rest_after=False)`, `discard(direct, rest_after=False)` and `go_to_pose(direct)` (which lifts
  first) are the pieces. The swings to and from the base camera's poses go straight too (the owner's call, 2026-11-26): the poses
  are in front of the LeKiwi base (jaws ~200mm out, 85mm+ over the table, pan ~-6°), like the wall, the zone and the container. The
  old way past `RAISED_REST` turned the pan to -91° and back, taking the jaws to x=69mm beside the base, where the straight swing
  stays at x≥147mm and no lower than its ends (FK of the commands; nothing models the base, so the watchdog can't check it). The
  drawn tile stays in the jaws through its read, so a thrown one goes to the container and never touches the zone (`Run.in_jaws`;
  on the arm the photo window rests first, as every question does, so it goes from rest; straight from the poses only with no
  window: unattended, the sim); a kept one still waits on the zone while its slot is emptied. Held through the window for at most
  `crude_run.HELD_WAIT_S` (20s) with nothing typed, then set on the zone (the gripper stalls on a held tile), and a stop or quit
  while it's held sets it on the zone before the rig closes (`Run.put_down_held`: closing turns the torque off). The container's direct moves are the path face-up
  play has run since 2026-11-05. A sim turn that throws moves ~27s (was ~50s), one that keeps ~59s (was ~66s). Unconfirmed on the arm.
- **Every move off the table rises straight up first** (`Arm.lift`, called by `rest`, `hover` and `place`, so
  bench, record and every other script share it): 5mm steps keeping the jaws' tilt and roll
  (`kinematics.straight_up`), up to 80mm. The old lift was one joint-space move to the IK's pose, which curved
  through the tiles, and it was skipped when the wrist had been tilted more than 30° from that pose: a discarded
  teleop then swung to rest from the mat. **Within `LIFT_MIN_RADIUS_M` (0.14m) of the pan it lifts only from under `LIFT_LOW_M`
  (50mm)**: the radius guards the folded rest (0.131m, tip 73mm up), and without the height test it took in tile spots, so
  after a miss or a discarded teleop there the swing to rest started at the mat (even-hand14's S4, S6, S8, simulated,
  2026-11-30; four of the `-fwd` spots, 2026-12-10). `rl_env` passes `near_shoulder=True`. Unconfirmed on the arm.
- **A learning policy needs guards a trained one doesn't** (`mahjong/rl_env.py`, simulated, 2026-11-30): random actions inside
  the RL action box put the jaws on a neighbouring tile in 39 of 280 episodes, and driving to a corner of the box and down did
  at every spot, so a step is cut short where it would take the jaws low over a neighbour, and the commanded tip stays 3mm
  above the table (the demos' lowest was 6.6mm; ACT's floor is 5mm under it). The guard sees the jaws' centre and fixed tip
  only, not the moving jaw, and the tile being picked is not guarded (93 of 280 random episodes pressed on it). Two more
  came from running the untrained policy against LeRobot's learner on the sim: near full reach a 6mm step swung the elbow
  6.2 degrees in one command (up to 31 per step at S13), so a step is shortened until no joint moves over 4.5 degrees, the
  demos' fastest; and with the jaws narrowed on a tile it dragged it into the next one, so below an opening of 12 it may
  only go straight up until clearly open (1% of demos moved otherwise). Every way an episode ends lifts straight up near
  the shoulder too (Esc, a lost camera, and Ctrl-C when the session closes), since the bench's way to rest doesn't there. It
  reads a wrist frame after each command and past any queued ones: a read per step would show the policy frames left in the
  camera's buffer, about 0.3s old. Unconfirmed on the arm.
- **A learning policy's exploring must drift, not jump each step** (`rl_residual.SmoothNoise`, 2026-12-01): LeRobot draws a
  fresh sample every 0.1s, and on the arm the residual's correction re-rolled by up to its rate limit each step: the arm
  jerked on the way down and the wrist rolled back and forth (`20261201_153513_rl`), with bumps on 4 of 18 attempts against
  1 of 12 with the correction off. The rate limit didn't help, being about the size of the jumps. Detail:
  `docs/invariant_notes.md`.
- **Wrist roll runs out at the left edge.** The hover turns the roll to keep the jaws square to the mat:
  ~−147° at (13, +19) cm, 23° from the −170° command limit. A tile turned clockwise more than ~20° there
  is only reachable by rolling ~+150° the other way, jaws flipped and the wrist image upside down from
  every other demo (golden set T1, 2026-10-26). Expect any policy to fail it; don't place training tiles so.
- **Computed heights drift with reach: far spots are ~10-15mm lower than the FK says.** The settle and the tip floor
  both use FK, so neither sees it; likely flex under load or a tilted table plane. The joint zeros are off too (elbow ~−8°, arm check 2026-12-03),
  but that puts the tip higher, so it doesn't explain this. FK is left as it is. **Measured powered, 2026-12-21**: over
  `even-hand14-fwd` the jaws meet the mat with the FK tip 1-13 mm above `config.table_z` (the far column 8-13), and a
  plane fits it to 0.75 mm rms; touched with the motors off the same places read 7-12 mm lower, so a table checked by hand
  doesn't describe the powered arm. config's table stays (owner, 2026-12-21): clearances over it are 1-13 mm more than
  the jaws have over the mat there. Evidence: `docs/invariant_notes.md`.
- **The far row is at the arm's full reach, not past what the servos can hold.** Pushing past the gamepad's reach
  limit does nothing, and lowering slides the gripper back along the reach circle, which looks like a sag.
  `gamepad.warn_if_at_reach` says so after the hover. Tilt the jaws forward (L/R), or keep tiles inside base r ~0.27m
  (`layout.py`'s `r` shows it). Evidence: `docs/invariant_notes.md`.
- The hover correction, the return correction and the table plane are tied to `assets/T_cam_to_base.npy`;
  recalibrating the RealSense invalidates both corrections (records are set aside automatically; returns
  then aim at home + the grasp's offset until new returns are logged) and may move the plane.
- **A held tile's jaw reading can drift under `holds_tile`'s margin.** It fell from 9.5 to 3.0 over 2026-11-09 with the command at 0 and empty jaws still at 0.6-0.9. Below 5 a good pick reads as not held, runs to the 16s cap, and a retry opens the jaws. Likely cause: the plastic gripper was found cracked and was superglued (owner, reported 2026-11-11); held tiles read 10.9-11.0 again afterwards (`20261111_161703_crude`). A held reading falling over a session is a sign to check the jaws for cracks. Evidence: `docs/face_down_plan.md`.
- **Every simulated arm command is checked against these rules** (`mahjong/motion_watch.py`, called by `SimRobot.send_action`;
  `tests/conftest.py` fails any test whose sim arm broke one), so every end-to-end sim test is also a trajectory test: joint limits
  (widened to `REST_POSE` and the poses taught on the arm), the wrist roll's ±170°, a jump between two commands (a move not started
  from the commanded pose), jaw tips under the table, open jaws onto a tile that isn't the target, a held tile set onto another.
  It doesn't check clearing the LeKiwi base (no model of it; `tests/test_arm.py` covers the moves from rest). It found, on its first run,
  that `bench.py --sim` hovered with the real arm's correction over tiles laid where they're detected, so play's sim hands picked the
  neighbour and set tiles down on others (2026-11-13). A test that sends a bad command on purpose is `@pytest.mark.motion_unwatched`.
