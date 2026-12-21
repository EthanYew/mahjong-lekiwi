---
paths:
  - "mahjong/gamepad.py"
  - "mahjong/handoff_trace.py"
  - "scripts/collect_corrections.py"
  - "scripts/handoff_report.py"
  - "scripts/record.py"
  - "scripts/touch_test.py"
---
Teleop and what the sticks do. Evidence in `docs/invariant_notes.md`.

- **The right stick moves height or wrist roll, never both** (`gamepad.EXCLUSIVE_AXES`): a pull down leaked
  into roll past XLeRobot's 25° snap and turned the wrist mid-descent (2026-10-27, 7B).
- **Hand corrections record the commanded tool point, not where the jaws were — and that's fine.** A
  settled hover sags the same way the lined-up arm does, so the commanded fit already carries it (a refit on
  the measured point moves the hover only 0-4mm); the noise is the lining up (~9mm RMS, same tile twice).
  Every gamepad handoff uses a 0.35 deadzone (`gamepad.DEADZONE`) and warns of a stick off centre
  (`gamepad.warn_off_centre`): a resting thumb past XLeRobot's 0.15 pulled the arm 87mm. Teleop is traced
  (`mahjong/handoff_trace.py`, `scripts/handoff_report.py`). Evidence: `docs/invariant_notes.md`.
- **A locked wrist roll turns the jaws with the pan.** In `collect_corrections.py` the roll was set once at the hover, so a
  line-up that panned 12.5° ended with the jaws 12.5° off square (2026-12-10, first hovers 44mm off after a remount). There
  the roll now follows the pan (`roll_follows_pan`) and the right stick trims it. A trimmed line-up isn't how the bench
  hovers (the jaws' midpoint moves with roll), so it's recorded (`roll_trim_deg`). Unconfirmed on the arm.
- **Stick speed is capped at the jaws, by scaling the stick's whole travel** (`gamepad.cap_sticks`: left stick 30mm/s,
  height 50). XLeRobot gives pan a fixed deg/s, ~130mm/s at the jaws at full reach and 0.5x, so the left stick lurched
  once past the deadzone. Clipping the top would keep that steep start. Demos descend at 50, so that cap costs them
  nothing. The L/R tilt buttons (~92mm/s at the tool point) and wrist roll aren't capped. Unconfirmed on the arm.
- **Training the residual policy, A nudges and another button takes over** (`rl_train.py --residual`, `gamepad.Nudger`,
  `FULL_TAKEOVER_KEY`): A hands a person the correction, not the arm, so ACT keeps driving. The sticks then move the
  correction the way teleop moves the jaws (left up = out, lx = pan's way, right up = higher, rx = roll as teleop turns it),
  through the same deadzone and commit, at most 10mm/s (`rl_residual.NUDGE_RATE`), held where they're left. The full
  takeover moves to the bottom face button (304, BTN_SOUTH, which `test_gamepad` calls B on this pad), not probed by a
  press yet (`--takeover-button`). Unconfirmed on the arm.
- **The touch test's gamepad drives the hover's IK, not XLeRobot's teleop** (`touch_test.Probe`): every command is
  `kinematics.hover_command` at one tilt, so a move can't change the lean (by hand they leaned 4-11° and that explained most
  of the scatter, `20261221_180539_touchtest`). **A fixed command still leans as measured**: the lift and elbow sag under
  it and tipped the jaws 3.4° toward the base at S13 (`20261221_202558_touchtest`), so `Probe.settle` turns the tilt until
  the measured lean is under 0.5°. Contact is the measured tip stopping short of where the sag puts it under the command,
  against a baseline taken after arriving from above (on arrival and after each sideways move: the sag changes with reach).
  **The settle goes up and comes down the same 30 mm**: the servos' slack is ~15 mm at the tip, and a settle that went up
  20 and came back 10 took its baseline mid-slack, so the rest of the way down read as 4.3 mm of contact 35 mm in the air
  (same session). From the top of the slack, going up and down again can't read as contact. Descent stops 4 mm into it, or
  at the sag if less, so the command never passes the mat, **when the meter sees the mat: it can miss it**. At S14
  (`20261221_210701_touchtest`) its baseline drifted ~3 mm over a 30 mm descent and the arm's give let the FK tip go on past
  the mat with no signal. So a paper strip under the jaws decides contact (`docs/usage.md`), and the command's floor is
  the last touch test's mat less 5 mm where it measured (`sim_twin/assets/touched_table.json`), config's table less 10 mm
  elsewhere: the 25 mm under config it was came from the motors-off arm, which reads the mat 7-12 mm low. Height 10 mm/s,
  sideways 20. The levelling worked on the arm (the jaws within 2.8° of level, most within 2), the meter only at some spots.
