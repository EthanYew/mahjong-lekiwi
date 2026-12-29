# Invariant notes: the full evidence

The invariants in `.claude/rules/` load with the code they cover, so the longest keep the rule, the reason and the
names to look for, and their full measurements live here (moved verbatim on 2026-10-29). Add to these when a
rule's evidence grows; keep the rule's line to what someone changing the code needs.

## Returns aim at the tile's home, never where the jaws closed

Returning to each grasp point carried every return's error into the next pickup: tiles walked 77mm (4D, 9
rounds) and 100mm (6C, 10 rounds) toward the edge of the reach on 2026-10-27. Over 95 bench returns a pick +
return moved a tile 5.7mm (median), leaning +2.8mm in y; the jaws pull a tile only partway to their centre
(55-65% of its offset in the jaws stays with it), so where it lands depends on that grasp, which the return
model (`mahjong/return_correction.py`) takes as input (landing error 10.5mm → 6.8mm RMS,
leave-one-position-out). On the arm (`20261028_102732_bench`, 15 rounds at 6C, v3c) returns landed 3mm from
home (median; worst 4mm) with no build-up, vs 11mm (worst 17mm) at 6C the day before; other spots unchecked.
Homes last the session, by spot or tile name: a tile moved on purpose less than `HOME_RADIUS_M` (40mm) is put
back at its old home. The fit pools every policy; one that grips differently may need its own
(`docs/retrospectives/2026-10-28_return_homes.md`). record.py kept returning to the grasp point until
2026-10-28 (tiles walked 25-31mm in one recording, `20261028_225113_record`); it now shares the homes and
landing check (`return_correction.Homes`, `check_landing`), and its teleop returns are logged as `policy`
"teleop", `source` "record".

**On a layout, home is the spot (2026-12-27).** `20261227_213628_scripted` had backs laid turned and off centre on purpose: first-seen
homes set S6 back 15mm off its spot, S7 21mm, S10 13mm, every round, and most of the face-up tiles round them sat 8-15mm off too. Over
about 750 first pickups on the even-hand layouts, first seen and spot agree to 3mm (median), so aiming at the spot moves nothing that
was laid right. Replaying that session's scans through `return_place`: S6, S8 and S10 exactly on their spots, S7 2mm off (S9 had
drifted 10mm). The jaws' footprint is the SO-101 meshes' at five places on the mat, at the opening a return lets go with: 22mm from the
tile's middle on the fixed jaw's side, 32mm on the moving one's. Not yet run on the arm.

Face-down play's set-downs (`Rig.set_down`) took the same rules the same day. Can it look while a tile is held up? Off the desk videos of
`20261126_204627_play_fd` and `20261119_142253_play_fd`, at 4 and 6s after each pick of the hand's read: 4 to 12 of the 13 tiles seen, none
seen where there was none (the arm and the held tile included). Tiles half under the arm had boxes centred up to 8px (~10mm) off. Those were
the hold poses of before the arm was moved forward; `base_view_5` itself is unchecked.

## A tile carried across the mat is aimed from its destination

Full account: `docs/retrospectives/2026-11-04_first_play_return.md`. All 5 tiles placed in `20261104_183142_play` aimed 12-22mm
too far in +y against bench returns at the same spots; the 4 measured landed 15-18mm off in y. With the destination's aim and
the stray's share, those landings are predicted at 6.1mm RMS (from 16.9mm), not yet measured on the arm. The "55-65% stays"
above, and a later "x 0.69, y 0.85", mixed a close's stray with the mat-wide gap; with the position trend removed it's 70% in
x, 52% in y (738 returns).

**From the wall (2026-12-29).** The owner saw drawn tiles land near S5 and too far out, one bumping S5's. L2 (y +0.2005) is 50mm past
the farthest measured landing (+0.151), and the usual close there, held at the edge plus 30mm, comes out at (+28, -2)mm. The
scripted pick's close at L2, worked out from its path and the servos' gaps, is about (+35 to +39, +11 to +22)mm, so 15-27mm was
taken for a stray and up to 13mm of it aimed for: a landing 11-16mm out and 10-17mm toward S5, against 8 returns at S7 itself. A
pickup outside the measured area now adds nothing for its close; the aim is then within 4mm of what those 8 needed. That play
session's own aims weren't checked (its log is on the owner's machine), and the fix hasn't run on the arm. If wall tiles held
off-centre land off by it, the answer is measured carries from L2, not a wider extrapolation.

## A return to the same place needs position, and a landing past 30mm is no sample (2026-11-17)

On even-hand14, returns at S1/S2 landed left of home (+y, toward the wall). Mean landed - home y over S1-S6: face up
-1.8 to +2.5mm (11-10..11-13), face down +2.6mm (`20261116_213816_bench`), face down +7.9mm (`20261117_093921_bench`, S2
+11.7 to +15.2mm). S7-S12 stayed about +1 to +2mm. Not face-down as such: face-up S2 landed +5.7 to +8.6mm on 11-12.

- **What changed was the policy's move after the hover.** Hover - detection at S2 was about +1mm y every session; grasp -
  hover at S2 went from +10mm (11-12, 11-16) to +18.6mm (11-17, v11 and v13), and at S1 from +5 to +15mm.
- **The `grip` model aimed with that offset as if the tile kept it.** Its y coefficient said the tile keeps ~88% of the jaws'
  y offset, but most of the spread in grasp - detection is the gap across the mat (+9mm left, +24mm right), not a stray; a real
  stray keeps ~50% (the carried-tile section above found the same mix-up). On the left, its y residual grew with grasp -
  detection: slope +0.66 face down, +0.36 face up.
- **`grip+position` was held back by neighbours taken for landings.** 22 fitted records had landed 44-50mm from home (9 face
  down, 11-16/11-17), the spot pitch; nothing real had landed past 24mm (1061 under 25mm). With `LANDED_WITHIN_M` at 50mm,
  a return the scan didn't see took the next spot's tile: face up through the misread fallback (any name; e.g. 6C and 5C
  "landed" on 1B, `20261030_155453_bench`), face down by the shared name "back". Without them, leave-one-position-out: grip 5.35mm,
  grip+position 4.72mm (12%, past `MIN_GAIN`). Cutting the search radius to 30mm instead would have left a tile landing
  30-50mm off unreset, so the search stays at 50mm and only the fit leaves them out (`SAMPLE_WITHIN_M`,
  `far_landing`): they stay in the file. Still open: an unseen tile's reset prompt and `session_report`'s landing stats act on
  the neighbour; fixing that needs the matcher to know the other spots' homes (bench.py, record.py).
- **Fitted without each session, landings at S1-S6** (predicted against measured; not a re-run): 20261117 grip +8.1mm y, RMS
  9.2mm, against grip+position +3.1mm, 4.6mm; 20261116 +2.3mm, 4.3mm against -0.2mm, 3.8mm; 20261112 +2.4mm, 4.7mm against
  +1.5mm, 3.8mm. For 11-17's grasps the aim moves 7.4mm -y at S2, 5.6mm at S1, 4.2mm at S3, and under 3mm elsewhere.

The policy still closes 15-19mm +y of the hover at S1/S2, which brings the jaws nearer the wall at the pick; that's for its data.

## Hand corrections record the commanded tool point, not where the jaws were — and that's fine

In the 23 gamepad corrections of 2026-10-22 the measured tool point at → sat ~11mm short in reach (median; up
to 17mm far out), 2-18mm low, and up to ±12mm toward the centre line (−7mm for +y tiles, +6mm for −y: the pan
stopping short of its command). A settled hover sags the same way (41 bench hovers: x −11 to −12, y −7 left /
+8 right), so the commanded fit already carries it. Refit offline on the measured point (2026-10-28):
leave-one-position-out 9.0mm vs 10.6mm, and the hover would move only 0-4mm once its own sag is compensated —
not worth an x/y settle loop. The noise is the lining up: the same tile aligned twice differs by ~9mm (RMS, 8
pairs), commanded or measured. The arm also drops and drifts after the gamepad takes over: collect_corrections
traces every teleop step (`mahjong/handoff_trace.py`, `scripts/handoff_report.py`) to tell sinking servos from
a moving command or XLeRobot's IK easing on the first push. The first trace (`20261028_195346_corrections`,
5D) was none of them: the arm held still for 5s, then a thumb resting on the left stick (0.22-0.44 of its
travel, past XLeRobot's 0.15 deadzone) pulled it 87mm toward the base over 8s, the servos lagging up to 12mm
low while it moved. Every gamepad handoff now uses a 0.35 deadzone (`gamepad.DEADZONE`; collect_corrections,
record incl. DAgger takeovers, bench's teach-discard) and warns of a stick off centre
(`gamepad.warn_off_centre`); collect_corrections and record show the stick readings in the wrist window while
you drive (`gamepad.draw_input`).

## A tile the detector missed and then finds is no knock (2026-11-27)

`20261120_181225_bench` (face down, v14 against v13) read v13 25/28 clean. Two of its three unclean attempts were knocks only
the scans called; the frames show neither tile moving during the attempt blamed (no shift measured by template match, under
about 2mm), and the owner judged both false.

- **012** (the tile at S6): missed at scan 34, where a faint box showed it still there, and again at 35. `MatWatch` had
  remembered it for one scan, so at 36, 0.2mm from where it was, it "appeared".
- **053** (the tile at S13): the return before, 052, set it about 11mm off home. Scans 160 and 161 missed it, and its first
  sighting, at 162, was counted against 053.

The fix is gated on `interventions.SCAN_MEMORY`, logged by scans from 2026-11-27. A first version without the gate, and
applied between attempts too, was replayed over the 211 sessions that had scans: knocks went from 272 to 261, and answers
people had given ("put tiles back") disappeared. With the gate, every older session derives as before. The two verdicts are
`scan_verdict` events in the session.

A second version put the remembered tiles back into the previous scan, with their last box, until seen again. Replayed on
this session with the marker added, it proposed three false "turned" changes (scans 42, 47, 50) on a flickering tile, from a
box that had been a one-off. So only places are remembered (`MatWatch.waiting`), for `SETTLE_SCANS` (3) scans: 012 and 053
each needed 2. What that leaves uncounted, from reading the code and not seen in a session: a tile that turned in place
while missed, and one knocked onto a waiting place whose departure no scan showed (it had been seen only faintly). Still
counted as before: a set-down tile first seen between attempts is a `tile_reset`. Not yet run on the arm.

## An arm that stops answering is asked about, and the port reopened alone (2026-11-27)

`20261126_224156_record`, `20261127_133828_record` and `20261127_133858_record` each connected, then failed on the first
servo reads of the run (`Failed to sync read 'Goal_Position' ... after 1 tries`, "There is no status packet" or
"Incorrect status packet"). lerobot reads once, nothing in this repo caught it, and `record.py`'s cleanup read the arm
again, raised, and skipped the disconnect, the camera releases and the session's end. The retry prompt existed only at
connect. The cause is unknown: the kernel log around the 11-27 runs shows no drop of the arm's serial port, and the next
run each time connected and worked. Whether retries alone would have saved them is unknown (two reads failed in each).

Reconnecting through `robot.connect()` is wrong mid-run: lerobot's `configure()` switches torque off and on, and
`Arm.connect` then commands the measured pose. So `Arm.reopen` closes and opens the serial port only, and carries on only
if every motor reads torque on and holding the last command sent (within 2 deg). None of it has met a real dropout yet.

## The wrist camera can drop out mid-session

2026-10-28: from the 3rd of 10 v3c trials every read failed, and the policy ran blind to the 16s cap, so 8
misses were scored that said nothing about v3c. No frames for `camera.LOST_S` (1s) means it's lost, in every
script: `policy.run` stops (`stop_reason` "camera") and the bench records `attempt_void` and runs it again;
record.py discards the episode ("wrist camera lost"); wrist_capture.py and setup_check take the view again;
collect_corrections reopens it and restarts the gamepad from the held pose. Each reopens it with
`hardware.reopen_wrist_camera` (retry / quit if it won't open): use that in any new script.

2026-11-05, why it drops (kernel log of every boot since 2026-10-08, every session's events and logs):

- **It's the USB link, not the driver.** On port 3-8 the log has `error -71`, `disabled by hub (EMI?)`, `Cannot enable. Maybe
  the USB cable is bad?` and fallbacks to full speed. 22 of 24 voided attempts had a USB disconnect in the 30s before them.
  Nothing else on the controller shows this: no `-71` on the arm's board, the LifeCam on the next port or the RealSense, and
  no over-current on 3-8.
- **It started at once**: 0 disconnects in 446 picks and episodes, 10-23 to 10-27, then the first at 08:41 on 10-28, on the
  same kernel. The cause of that step is unknown. Candidates: cable strain from the wrist-roll incident of 10-27 (a guess from
  the date). Ruled out: the LifeCam (first seen 3 hours after the first drop), RealSense resets (1 of 96 within 10s of one).
- **Two kinds of drop**: 82 plain disconnects (median 0.42s back, 64 under 1s), and 14 `EMI?` port disables (25s to hours).
  **The slow times can't show whether waiting helps**: they include how fast a person replugged (the owner's point). Only
  sub-second returns are clearly unaided. That's why each recovery now logs its outcome, and the wait is short.
- **Drops lean to the right** (6.5% of attempts, against 1.3% centre, 2.4% left; 25 events, on the right in 6 of the 10 sessions with
  voids, last known position before each). A lead for cable tension, not proof. A 10-minute stream with no arm script running had 0 drops, but
  the long-run rate predicts only 0.7 there, so that's weak evidence.
- **Online fixes that don't apply**: `modprobe -r uvcvideo` acts above the failure, and the RealSense shares the driver.
  `nodrop=1` is already the value on this kernel. `quirks=0x80` is `UVC_QUIRK_FIX_BANDWIDTH`, not a memory setting, and the logs
  show no bandwidth problem. `usbreset` needs a device still on the bus; no log had one connected but silent **until
  2026-11-13, which did** (below), so that is the one case it fits. Resetting the controller would take the arm and RealSense
  with it.

2026-11-13, `20261113_110111_holdup` (base camera collect; kernel log, session events, pipewire/bluez journal):

- **The wait earns its keep, the power cycle does not: 0 for 9.** Over 94 logged losses, 85 came back by themselves (median
  1.55s, range 1.55-5.23s) and 2 were quit at the prompt. The power cycle ran 9 times — every one still ended with a person
  (7, median 66s) or a quit (2). It only runs after the 10s wait has already failed, i.e. on the hard cases, and on this
  evidence those need hands. So it buys nothing and delays the prompt by `AFTER_CYCLE_WAIT_S` (10s). This answers the open
  question in `mahjong/wrist_usb.py`'s docstring. Whether it does harm is not shown: on 2026-11-13 the port was already
  failing to enumerate before our cycle ran (`unable to enumerate` at 12:14:39, cycle at ~12:14:55), so the 2.5 minutes of
  dead port after it can't be pinned on it.
- **Connected but silent.** The port flapped from 11:51, hard from 12:13:12 (`error -71`, `Device not responding to setup
  address`, ~10 cycles), then `disabled by hub (EMI?)` at 12:14:34 and `Cannot enable. Maybe the USB cable is bad?` at
  12:17:28. A replug at 12:17:29 enumerated it as device 123 — and then every control transfer timed out with `-110` for just
  under 3 minutes (~35 queries at 5s each). `uvcvideo` logged "UVC non compliance: permanently disabling control" for
  Saturation, auto White Balance, Gamma, Gain and Power Line Frequency; `v4l2-ctl --list-ctrls` still showed them missing
  afterwards, with `exposure_time_absolute` and `white_balance_temperature` `inactive`, and a 30s open-and-read hung and had
  to be killed. The script was at the person prompt throughout and the terminal looked hung because each query blocks in the
  kernel; the Ctrl-C landed at 12:20:25 and it exited cleanly with its 50 holds, parking the arm.
- **78 re-enumerations of 3-8 in one boot** (08:33-12:51, ~19/h), accelerating: 21 in the ten minutes from 11:50, 11 more
  from 12:10. The same link had produced the torn frames of `20261113_100710_bench` earlier the same morning. Two failure
  modes from one cause, a few hours apart.
- **It's a one-way regime change, not damage per replug.** Grouping every kernel line by enumeration: 61 of the 78 came up
  clean (high speed, UVC found, no errors), and before 12:17 the failures were all `-71` or a UVC device never found — the
  link dropped, but when it came up it worked. From 12:17:29 on, all three successful enumerations came up deaf (`-110`).
  Their counts of permanently disabled controls were 5, then 1, then 7 — **not monotonic**, so a replug costing more
  controls each time is not supported; which controls fail depends on where the timeouts land. The `-110` totals (45, 54,
  142) mostly track how long each instance sat being probed, including by pipewire and by checks run while debugging, so
  they don't measure damage either. What the data supports is that replugging stopped fixing it after 12:17, not that it
  made it worse.
- **A fallback to low or full speed is a retry, not a separate fault.** At 12:50 the ladder was high (failed) → low
  (failed, `-71`) → full (failed) → high (up, deaf): the kernel stepping down speeds after a failed enumeration. It is a
  symptom of a bad link, as the 2026-11-05 notes already had it, but it doesn't localise the fault to a conductor.
- **Camera board or cable was open on the log alone.** Every symptom here belongs to the whole path (host port, cable, the
  camera's own USB interface), so the log couldn't separate them. What leaned cable/connector: drops track arm position (6.5%
  right vs 1.3% centre), the step change of 2026-10-28 followed a mechanical event with 446 clean picks before it, and the
  slack change of 2026-11-10 moved the rate (0 in 13 runs, though 1 in 7 by chance). The host was ruled out — no `-71` on the
  arm's board, the LifeCam or the RealSense. The port swap below then answered it, and the answer was neither.

### 2026-11-13, the port swap: the fault is the NUC's receptacle 3-8

The owner moved the wrist camera to a different USB socket on the NUC, with the same camera and the same cable. That is a
one-variable test the log couldn't do, and it is decisive.

- **On 3-8 it enumerates and then can't stream.** Two attempts after the deaf regime had lifted — the camera came up clean
  both times, no `-71`, no `EMI?`, high speed, `uvcvideo ... Found UVC 1.00 device`:

  | | 14:31:59 on 3-8 | 14:35:42 on 3-8 | 14:36:34 on 3-5 |
  |---|---|---|---|
  | enumerated | clean | clean | clean |
  | control `-110` | 1 (Exposure Time disabled) | 1 (White Balance disabled) | **0** |
  | `Failed to set UVC probe control` | 3 | 1 | **0** |
  | streamed | no | no | **yes** |

  The probe control is the format negotiation `VIDIOC_STREAMON` does, so a `-110` there is exactly "Cheese opens the camera
  and then errors". It is not a driver state: `uvcvideo` disables a control per device instance and that resets on every
  re-enumeration, and both instances above were fresh.

- **On 3-5 it just works.** 267 frames in 10s at 26.7fps, 0 failed reads, worst gap 40ms (one frame period), and not one
  kernel line about the port during the run. First try, no coaxing.

- **What that rules out.** The camera board: it streamed within seconds of the move. The cable: the same cable carried that
  stream. The controller and the software stack: 3-5 and 3-8 are both ports of the same xHCI root hub (`usb3`, 16 ports,
  `0000:80:14.0`) with the same `uvcvideo`. What is left is the receptacle on 3-8 and its short path to the root hub —
  contacts sprung or dirty, or a cracked joint at the connector. A marginal contact fits the signature: enough margin for the
  short, retried descriptor reads of enumeration, not enough for correct signalling afterwards.

- **It also explains the old evidence better than the cable did.** Arm motion tugs the cable, and the tug lands at the
  connector, so a marginal receptacle gives the same position-correlated drop rate; the mechanical event of 2026-10-27 would
  have levered the plug in that socket; and adding slack reduces the tug, which is why 2026-11-10 looked promising.

- **Replugging over the day probably did make it worse, but not the way first claimed.** The mechanism is insertion-cycle
  wear on a receptacle already marginal, not controls accumulating: the per-enumeration counts of permanently disabled
  controls were 5, 1, 7 — not monotonic (above). Moot either way now: the port is retired.

- **Moving it breaks `/dev/wristcam`.** The udev rule matches `KERNELS=="3-8"`, so after the move the symlink was simply
  absent and every script stopped at `hardware.connect` with "no wrist camera at /dev/wristcam" — which reads like the camera
  is still broken. The rule and `config.WRIST_USB_PORT` both have to move with the cable.

- **Still unmeasured.** Whether another device also fails on 3-8 (that would separate a worn receptacle from a worn plug end
  that happens to seat well in 3-5), and whether 3-5 holds up over a real session with the arm moving. One disconnect at
  14:38:32 on 3-5 was the owner replugging, not a drop.
- **2026-11-25: back on 3-8, on trial.** The owner changed to a shorter cable that can't reach 3-5 without hitting the
  tripod. On 3-8 it streamed 1183 frames in 45s (26.3fps, 0 failed reads, 0 torn, no kernel lines for the port; one 0.5s
  gap), arm still. That differs from 11-13, when it couldn't stream there, but cable and insertion both changed since, and
  still-arm watches never caught a drop. Then with the arm moving: `20261125_214715_play_fd` (21:47-22:15), 46 of 46
  picked, 0 torn frames, no camera events and no kernel line for 3-8 (the old rate was ~19 disconnects an hour). Before
  it, 3-8 logged a disconnect at 21:44:38, 15s after `20261125_214243_play_fd` ended, and the camera came back at
  21:45:23 with no error lines; whether a person replugged it isn't recorded. Go back to 3-5 on any drop, `-71` / `-110`
  or torn frames.
- **Bluetooth audio shares the root hub.** `lsusb -t` puts the camera on bus 3 port 8 and `btusb` on bus 3 port 14. At
  12:19:10 wireplumber logged `Failure in Bluetooth audio transport /org/bluez/hci0/dev_*/sep1/fd0` and the bluez output node
  went `running -> error`; at 12:20:24 `pipewire-pulse` gave client `[Firefox]` `error:25 (Input/output error)`, which is
  what the owner saw as Spotify hanging. bluetoothd recovered at 12:21:43. pipewire was also probing `/dev/video0` and
  blocking on the same timeouts (`spa.v4l2: VIDIOC_QUERYCTRL: Connection timed out`), since it re-probes on every hotplug.
  Ruled out as causes of the desktop symptoms: the `i915_flip` kworker (it alternates between PIDs — normal page-flip work,
  not a stall) and Firefox's NVIDIA apparmor denials (every ~3 minutes all boot, routine).
- **Why the watch script catches nothing.** All 4 watches to date total 16 minutes and are `still` (arm idle) or `by-hand`
  (motors off), both controls, and all show 0 drops. The failures track powered arm motion, and `--kernel-only` — made for a
  second terminal during a real run — has never been used. A 10-minute kernel-only watch during a bench should expect ~3
  disconnects at the rate above.

### 2026-12-16, a blank picture: four real attempts ran on black frames

Looking for what a check on blank pictures should never fire on, every recorded wrist video up to the first hold was scored
(3,369 videos, 656,579 frames; `sessions/20261216_152305_blank_check`: `measure.py`, `blanks.py`, `replay.py`).

- **Four attempts were black throughout** (brightest pixel 0 or 1 of 255): 20261204_161210/001, 20261204_161452/001 and 002 (v13) and
  20261204_161846/001 (v6), a "downstairs room" set-up with the ceiling light on. The policies shut the jaws 38-67mm above the grasp point in
  the first seconds, rose to 91-110mm and ran to the 16s cap. `torn_frames` was 0 and they were logged as attempts, so as misses.
  The next session, 20261204_162652, had a picture and v13 picked 2 of 2. What made it black isn't in the logs. The owner voided the three
  sessions on 2026-12-16 (`data/void_sessions.json`).
- **The measure** is `camera.detail`: the 95th percentile of the edge slope on an 80x60 copy. Everything else recorded: lowest 17.6, 1st
  percentile 25.8, median 48. Flat grey, black or white with noise 0.6; a red glow round a covered lens 1.5. The line is 8.
- **Made from 200 real frames, what still passes:** darkened to 0.3 (1% stopped) or 0.2 (4%), blur up to sigma 20px, a haze of 0.8 (4%).
  Darkened to 0.1 or a haze of 0.9, 93% are stopped. So it catches a picture with nothing in it, not a poor one.
- **Replayed over the recordings** with the shipped function: those four stop at frame 5, none of the other 3,365 has one blank frame.
  The line was set on the same recordings, at under half the lowest. 0.14ms a frame. Frames with nothing held after a first hold
  (14,208 more, `after_hold.py`) are as clear of it: the check runs on those too. With a tile held the lowest of 321,142 is 10.0 (`held.py`),
  nearer the line: only a takeover counts blanks there, and none of those would have counted.

## The wrist look finds a back by its shape, not a face (2026-11-16)

The look measured how much of a disc between the jaws is pale face. Over a green back that reads ~0, so all 36 looks at
backs in `20261116_200001_bench` and `20261116_213816_bench` said "not there", with the back between the jaws (e.g.
`20261116_213816_bench/wrist_checks/scan004_004_back.jpg`), and `look_at_home` skipped face-down spots outright (4 in the
first trial). Back colour (HSV hue 26-50, saturation 60+, brightness up to 160) alone doesn't work: on 388 face-up first frames
of the standard mat a disc of it shows up in ~1 of 100 places, the olive stripe in a dim room
(`20261103_214640_bench/005_214922_4C`, at (180, 145)). A back is a squarish block of it and a stripe a long band, so
`wrist_check.back_blob` opens the mask (25px), keeps blobs of 6-30k px with aspect up to 2.0 and fill 0.65+, within 70px of
the expected point. On the standard mat's bench frames, 2026-11-12 to 11-16: 36 of 37 looks at backs; 143 of 177 first
frames at the hover (misses mostly `20261112_202418_bench`, no daylight and no lamp, the arm's shadow across the tile; 41 of
48 in bright daylight with the ceiling light, `20261116_200001_bench`); 1 false back in 38,024 places on the face-up frames.

On the arm, 2026-11-18 (`20261118_221723_bench`, face down, standard mat): 5 looks, 1 found by shape, 4 with no back's shape in
any of 3 frames and 86-100% of the disc in the back's green, so each asked a person, who said "there" every time. Re-measured
on the saved frames: in 3 the back between the jaws is a patch of 4,775-6,245px, just under or on the 6,000px floor (the jaw
tips and their shadow cover part of it); in 1 (`scan006_007`) there's no patch near the jaws at all, the shadow taking it out
of the colour range. Over every face-down session to that day (holdup, wall, crude, play_fd and face-down benches' `_back`
attempts), the shape found the back in 859 of 1,092 first frames at the hover (79%): wall 0-60% a session, crude 0-80%,
`20261117_200555_play_fd` 55%, holdup 60-100%. Thresholds tuned on one week's light don't carry over, hence the trained back
check (`mahjong/back_check.py`). Its gap is "empty" photos: the arm hovers only where a tile is, so to 2026-11-18 there were 2
(looks a person answered "gone") against 1,162 backs.

## Torch on 24 threads made ACT's step most of a frame (2026-12-01)

Found timing the residual wrapper (`mahjong/rl_residual.py`) with v13 on the GPU, on the simulated arm.
- **v13's step on 24 threads:** a median of 27.0ms of the 33ms frame (p95 29.9ms).
- **Where the time went:** building the observation took 20.6ms, the network 3.4ms, the postprocess 0.1ms. Almost all of
  the 20.6ms is the resize of the 640x480 wrist image to 224x224 (`torchvision` `F.resize` with antialias, on the CPU).
- **The resize alone, by thread count:** 24.0ms on 24 threads, 0.7ms on 8, 0.8ms on 4, 0.6ms on the GPU (which differs
  from the CPU's result by 4e-6).
- **The same actions either way:** the first 60 frames of `20261130_101646_bench/001_101649_7C` (its wrist video and
  states), through `Policy.step` from a reset, gave identical joint commands on 24 threads and on 8 (largest difference 0),
  at 28.6ms against 4.1ms a step.
- **With the cap** (`policy.TORCH_THREADS`), v13 plus the correction's IK takes 5.1ms of the frame at the 95th percentile.
  ACT used 0.23GB of the GPU.

The bench has run v13 this way since it became the default, so its 30 frames a second had little slack. Nothing points to a
missed frame on the arm (the trace's timing is counted in frames, not measured), but the headroom is now there. The learner's
loader was slow on 24 threads too: 58-951 steps a second against 2,400 on 4 (`docs/retrospectives/2026-11-30_hil_serl.md`).

## Moved from CLAUDE.md on 2026-11-02, verbatim

The bullets below were shortened in CLAUDE.md (now `.claude/rules/`), to keep what loads small.

- Interventions (`mahjong/interventions.py` has the classes and why, ROADMAP 3): keys pressed while the arm
  picks up or returns (read from the bench's own terminal, `mahjong/terminal_keys.py`: a global listener logged
  ~70 keystrokes typed in another tab on 2026-10-30; a `keys_void` appended to a session discounts noise found
  afterwards) say what happened as it happens (`b` bumped another tile, `p` pushed its own, `r`
  I moved a tile by hand, `d` / `u` gripped low / high (precarious, counted, the attempt stands), `l` look; `interventions.KEYS`, printed as each pickup and return starts), → marks a moment such as a hand
  on the tile (asked right after, unless a key said it). The RealSense scans around each attempt catch knocked or replaced
  tiles: a neighbour that moved or turned is a knock if `b` was pressed, else asked then; every other change
  (far tiles, gone / appeared) is settled by the next scans (`interventions.ChangeWatch`: undone = YOLO
  flicker, still there 3 scans on = real), not asked. No questions wait for the end of a batch. Whatever a
  person did by hand (`r`, the "I did, by hand" answer, a `note`, a reset the bench asked for) is theirs:
  straightened if it starts where a knock left a tile, else a reset; a watched knock undone then is a knock put
  back, not a glitch (`Bench.hands_on`, `ChangeWatch.update(by_hand=)`). Bumping the camera or the table, which
  moves every tile at once, still reads as many moves. "Touched the tile to help" is a rescue
  (the success becomes assisted); "the arm bumped a tile, no one helped" is a failure that leaves a
  success clean. The scorecard number is rescues per 10 attempts.

- **A return lets go where that tile's jaws closed, not at a fixed height.** Grasps close with the measured tip
  6-8mm above the grasp point near the base and 12-14mm at full reach (flex), v4 5mm lower than v3c, and once
  at -0.2 to 2mm (7D/4D, 2026-10-29). The fixed 10mm release let go of v4's tiles a median 3.3mm above where
  they were held (6-9mm that day): they dropped, tilted, and landed further from home (3.4mm under a 3mm drop,
  6.2mm at 6mm+; 137 returns). `Arm.place` now descends (only down, `_set_down`) to 1mm above the grasp's
  own height (`kinematics.grasp_clearance`, from the pickup's measured joints). Unconfirmed on the arm.

- **So is the surface under the tiles.** Every recording through v5 is on the black table top. On a green cutting mat
  with a white grid (2026-10-29, `20261029_180643_bench`) v5 closed its jaws 45mm up in the air once and bumped
  a neighbour the next time. `make_policy.py --augment --replace-mat 0.7` trains on colour jitter and on frames
  whose mat is swapped for other surfaces (`dataset.surface_keep` keeps faces, green backs and the jaws; faces in
  the dim recordings are found by growing from their lit part). The swap is fixed in the image, while a real mat
  moves with the camera, so record a few real episodes on each new surface as well, and score on ones never
  trained on. Each session records the surface (`config.SETUP_QUESTIONS`, earlier ones are the black top) and
  `offline_eval.py --by surface` scores per surface. Run `setup_check.py` on a new surface first: on the
  green mat (~2mm thick) the table plane read 4.1mm higher and tilted 4.4mm per 10cm in x
  (`20261029_191321_setup`), more than its thickness, so check it lies flat.

- **v2 repeats a memorised x/y move instead of steering to the tile** (measured at 4D on 2026-10-23:
  the grasp followed a deliberately offset hover at ~1 mm per mm). The demos' hover→grasp move is
  systematic per position (affine/23 misses ~12mm RMS in a pattern), and v2 learned it per position. So
  for v2: don't change the live hover (`data/hover_model.json`), and don't fit bench samples (grasp =
  hover + fixed move). Success rate hides this, since the jaws tolerate ±6mm; check a policy with
  `bench.py --hover-perturb-mm`. Compare bench and demo shifts per position, never against a mat-wide median.

- **Computed heights drift with reach: far spots are ~10-15mm lower than the FK says.** Same settled hover
  (tip 40mm above the grasp point by FK): a ruler showed 10-15mm above the tile top at far spots, 20mm+
  near (2026-10-28). The demos agree: their lowest FK tip rises from +10mm (r 0.15-0.18m) to +25mm
  (r 0.24-0.30m) while the jaws grip the tile at the same depth. The settle and the tip floor both use
  FK, so neither sees it; likely link/gear flex under load or a tilted table plane. At (0.19, +0.19) both
  v3b and v3c then went 13mm deeper than the demos there and bumped a neighbour once.
  **Joint zeros (arm check, 2026-12-03, `20261203_204604_jointcheck`):** lerobot's degrees read 0° at the middle of the
  range swept during servo calibration, not at the arm model's zero. A marker on the gripper watched by the RealSense
  at 28 hovers fits offsets of shoulder lift +1.8°, elbow −7.7°, wrist flex −0.1° (held out 0.95 px, against 3.70 for
  the plain model and 1.67 for the calibration file's +2.5, −8.1, −2.7). They also explain most of how the hover
  correction changes across the mat. They put the tip ~22 mm further out and ~11 mm **higher** than FK, so they are not
  why far spots sit low. `mahjong/kinematics.py` is unchanged. Detail: `sim_twin/README.md`, "Wrist camera".

- **The far row is at the arm's full reach, not past what the servos can hold.** Held 10s at the 1D hover
  (base r 0.287m) the shoulder and elbow loaded 8% and 13% (overload trips at 80% for 2s), the tip
  steady (2026-10-28). But the wrist is 3mm from the gamepad's reach limit at 1D's grasp point, and
  past it at WW (0.291m). Pushing out there does nothing, and lowering slides the gripper back toward
  the base along the reach circle, which looks like a sag. `gamepad.warn_if_at_reach` says so after
  the hover (record, collect_corrections). Reach such tiles by tilting the jaws forward (L/R), or keep
  tiles inside base r ~0.27m. `layout.py`'s `r` shows that boundary on the mat (`layout.reach_band`): on
  hand14 1D and WW are at the edge, and both v4 and v5 missed WW with a neighbour beside it (2026-10-29).

- **The wrist look sees a tile face, not which tile.** Between the jaw tips at a policy's hover, the hovered tile's
  face fills a fixed disc of the wrist image (`wrist_check.EXPECTED_PX`; fill >= 0.73 on 103 black-top frames, 0
  without). A tile knocked to within 30mm of a lost one's spot fills it too (3D for 1B, 2026-10-30), so the bench
  doesn't look there (`wrist_check.CROWDED_M`). A pale surface fills it with no tile at all: bare white stripe reads
  0.72 (`20261103_120259_setup`), so with too little dark surface in view (`wrist_check.MIN_DARK_SHARE`: >= 0.31 on
  171 black-top frames, >= 0.29 on the green mat, <= 0.12 on the stripes, <= 0.09 on paper) it asks a person. All 11
  looks in `20261103_121112_bench` did see a tile, but under a name it didn't have: 2B as "4B" and "NW", 1B as "EW", 3C
  as "WW". Of those, "NW" and "WW" are the spots' labels in `even-hand14`, not reads; the detector misread 2B as 4B and
  1B as EW, and misses 3C at S13 in 45 of 46 scans. So a look can't be made safe by matching the lost tile's name. On a pale
  surface it compares the view with an earlier look at that place (`wrist_check.SAME_VIEW_SCORE`: 0.96-1.00 on 8 looks,
  another place at most 0.81, bare stripe at most 0.70; `wrist_check.PlaceViews`). A rule that stopped looking at a place
  after 3 confirmations was removed before it reached the arm: it could hide a real loss, and the faint boxes below
  answer all 11 looks anyway.

- **Whether a tile is there and which tile it is are separate questions** (`20261103_121112_bench`). 11 lost-tile events
  came from 3 of 14 tiles the detector does box, just under its cut. Over a scan's 5 frames, in at least 2, at 0.1: all 14
  tiles in all 46 scans. At 31 spots just emptied by a pickup (17 on the mat, 14 on the black top, `20261030_175235_bench`):
  none. On the mat at no tile: 0 in 74 scans; 2 in 42 on the black top. Offline, with the plane rather than depth for
  position. Names need retraining: 2B reads as 4B in 45 of 46 frames, so no vote fixes it.

- **A tile's white face can't be found by colour on a pale mat.** On the striped mat, face and white stripe overlap in
  brightness (face median ~225, stripe up to ~240) and match in colour (Lab `a` ~133). Of 950 colour reads at real
  tiles (`20261103_121112_bench`), 713 found nothing, 231 were stripe slices, 5 were tile-shaped but ~9mm off, 1 was
  right; with no tile there it reported slices of stripe as F2 and F6, so a hover could follow one. So the RealSense's
  find goes by the detector's box (a colour read only refines it, and gives the only yaw reading, so on this mat there
  is none), and the setup check's wrist view matches the reference's own picture of the tile
  (`setup_check.match_tile`: same tile 0.82-0.96 on 14 pairs, no tile 0.68 on one frame; it can't tell which tile,
  another reached 0.84). The cutoff comes from one session's light and hasn't run on the arm.
  It proved marginal across light: from 2026-11-11 to 11-23 every "no tile" on the standard mat (12 frames, the tile
  plainly in view) matched 0.67-0.77 within 15px of the reference's place, against a reference from 2026-11-03, while
  passes scored 0.78-0.82 at F2 and F3. So a match from `MATCH_ASK_SCORE` (0.6) up is shown to a person rather than
  looped as "no tile". The tile detector is no help in the wrist view: it boxed nothing in the reference frames or any
  of those (best 0.55, a tile cut by the image edge); it was trained on the RealSense's view from 0.87m.
  **Swapped camera cables** (2026-11-25, `20261125_201151_setup`): both cameras replugged at 20:08, the base camera's
  into the wrist's port 3-5, so the tile test hovered F2 five times over a tile the base camera couldn't see (match
  0.36). The udev rule was right; only the port tells the two apart. The base camera's frames across those hovers were
  0.94-1.00 alike (`setup_check.view_similarity`), real wrist frames 0.00-0.52 between spots (61 pairs), so a wrist
  view that stays 0.75 alike from rest to the hover stops the tile test.

- **The RealSense's depth reading drifts** (analysed 2026-11-25 from the `depth.npz` saved with each scan; the setup
  check's own `table_fit` run on every one). Over 1881 bench and play scans from 2026-11-13 to 11-23 (8+ confident
  tiles; `20261118_234045_bench` left out, its tiles read 39mm up) the mat read +3.4 / +5.5 / +10.8mm vs `config.table_z`
  (p5 / median / p95); the 11-03 reference reads ~0. Tile tops moved with it (1.0-1.3mm per mm), though a tile's thickness
  can't change. Against the colour image (ORB features, scale of a similarity fit; a real vertical move rescales it):

  | Compared | Depth moved | Image scale seen | A real move predicts | Features |
  |---|---|---|---|---|
  | `20261116_200001_bench`, start → end | +2.2mm | +0.04% | +0.26% | 1515 |
  | `20261118_105159_bench`, start → end | +3.3mm | +0.03% | +0.39% | 1862 |
  | `20261118_153155_bench`, start → end | +1.0mm | +0.01% | +0.12% | 1828 |
  | `20261123_224453_bench`, start → end | +2.4mm | +0.01% | +0.28% | 2293 |
  | `20261123_203643_bench` → `205508` | +3.0mm | +0.02% | +0.36% | 1876 |
  | `20261123_161326_bench` → `203643` | -6.6mm | -0.02% | -0.78% | 118 |
  | `20261123_085733_bench` → `203643` | -11.2mm | -0.49% | -1.32% | 63 |

  The last row doesn't fit as cleanly: few features match and the image also shifted 1.4px, so something may have moved
  between that morning and evening. A `116_200001` → `123_085733` pair (+5.9mm) was inconclusive (±0.17%, 59 features).
  The cause is unknown: the climb within sessions looks like warm-up, but `20261125_203948_setup` read +9.6mm seconds
  after the RealSense was replugged. Effect on scans, which place tiles from this depth: against the same box on the flat
  table plane, x moves -0.22 to -0.25mm per mm of drift, y ~0.05. The setup check's tile test uses the flat plane, so it
  says nothing about this. Face-up tile tops read as low as ~6mm on 11-23 evening, and face-down scans dropped back
  boxes under 8mm (`BACK_MIN_HEIGHT_M`): see "Backs lost to the height cutoff".

- **The wrist camera can drop out mid-session** (2026-10-28: 8 blind misses scored against v3c). No frames
  for `camera.LOST_S` (1s) means it's lost in every script: `policy.run` stops (`stop_reason` "camera"), the
  bench voids and reruns the attempt, record.py discards the episode. Reopen with
  `hardware.reopen_wrist_camera` in any new script. Evidence: `docs/invariant_notes.md`. It can also fall off
  USB altogether (`/dev/wristcam` gone, 2026-10-30 `20261030_115706_bench`, 3 dropouts in 5 min first): only a
  replug brought it back, and the bench waits at "Fix that, then Enter".

## The residual's exploring jerked the arm (2026-12-01)

Found on the first training session of the residual policy (`20261201_153513_rl`, 18 attempts, v13 with the correction on).
- **What the owner saw:** erratic movement on the way to the tile, the wrist jerking and rolling unpredictably.
- **In the commands** (how much each joint's speed changed between steps, averaged over the attempts' `act_trace.npz`):
  shoulder and elbow 0.81 degrees with the correction on against 0.15 off (`20261201_150310_rl`, `20261201_151903_rl`);
  wrist roll 1.7 against 0.04 (95th percentile 4.9 against 0.09).
- **The cause:** LeRobot's `select_action` samples the policy's Gaussian afresh every 0.1s, so the correction asked for
  jumped each step; the residual's rate limit (2mm, 2.5 degrees a step) is about the size of the jumps, so the arm followed
  them. The spread was also larger than a new run's 0.15 (in action units, 1 = the limit): 0.88 at the first checkpoint
  after the warm-up, 0.26-0.39 by the session, 0.18 after it (median over the 29 held-out attempts).
- **Replayed** on one held-out attempt with the weights of step 12,938: the correction asked for changed by 5.0mm and 6.7
  degrees a step with LeRobot's sample, 0.4mm and 0.3 degrees with `SmoothNoise` (a 1s time constant, capped at 0.15, the
  roll at half).
- Bumps: 4 of 18 attempts with the correction on, 1 of 12 off. Too few to pin on the jerking, and one bumped attempt wasn't
  nudged.

## Table height when the arm is moved (2026-12-10)

The arm was moved about 110mm forward on its plate. The arm check fitted before and after (`20261203_204604_jointcheck`,
`20261210_100223_jointcheck`; elbow -8.2 deg, +/-0.3) puts the table, which `config.table_z` gives an x slope of -0.143,
at a slope of -0.031 in the arm frame with fitted joint offsets. So most of the slope belongs to the arm model, and a
straight 110mm move changes the model-frame table height by an estimated 3.5mm everywhere, not slope times the move
(16mm). Assumes the arm kept its height and heading on the plate. Touch-tested 2026-12-21: not borne out (1-13 mm above
config's in the bench's measure, slope x +0.035 in the arm check's); "The table, touched with the motors on and off" below.

## Corrections: the wrist roll locked at the hover's (2026-12-10)

`20261210_111028_corrections`, the first after the arm was moved: with no correction for the new camera transform the first
hover was 44mm off. The roll was locked at the hover's, so panning to the tile turned the jaws with the arm: 12.5 degrees off
square at → on 6D, against 1.2 and 0.3 on the two later tiles, whose hovers were within 5mm. Those three records were removed
(lined up on a different reading of the instructions). The roll now follows the pan there.

## The forward mount closes shallow: same joint deltas, a different arm shape (2026-12-10)

`20261210_123822_bench`, v13 on `even-hand14-fwd`, face up, bright daylight: 11/28 picked, all 17 misses closed on nothing,
median close 15.0mm over the grasp point (picked 12.7, missed 16.3) against v13's ~10.7mm before the move; 23 attempts keyed
gripped shallow. S6-S10, S13 and S14 went 0/2. The hover was 41mm, as before.

The policy predicts joint deltas from its hover (`policy_data.md`). Read from the act traces (offline, FK): at each spot v13's
joint change from hover to close is the same size as on 154 earlier v13 attempts on `even-hand14` (6 sessions, e.g. S6 21.0 vs
20.6 degrees), but the commanded tip drops less: S6 32.4 → 23.4mm, S8 29.7 → 22.6mm, S10 34.2 → 22.7mm. Replaying those 154
successful closes' deltas from the new session's hovers at the same spot gives a median 5.8mm less drop (S6 9.5, S8 8.8, S10
9.6, S1 2.4mm), and the replayed drops match what v13 did on the arm (S6 23.1 replayed, 23.4 commanded). The new hovers sit
in a different arm shape (S6 shoulder_lift 12.7 → -0.7, elbow 43.5 → 63.5, wrist_flex 39.7 → 32.0), where the same deltas
move the tip less downward. So the policy is doing what it learned, in joint space; the move made it shallow. The cure is
data from the new hovers (DAgger corrections, or demos), not a hover or threshold change. The script is not in the repo:
it reads `act_trace.npz` (`anchor`, `action` at `kinematics.grasp_frame`) and `kinematics.pincer_tip`.

The same session: tiles held at `REST_POSE` hit the base's wheel, and shallow grips lost them there; hence `HELD_REST`.

## The table, touched with the motors on and off (2026-12-21)

The remounted table, touched at the `even-hand14-fwd` spots after the new jaw, the jaw sweep and a setup check that passed.

- **By hand, motors off** (`20261221_180539_touchtest`, 25 touches, 14 at the spots then 11 along an arc at full reach):
  the mat is level side to side (the arc, every joint but the pan held, read -103.3 to -104.0 mm at every pan from -75 to
  +64 degrees), and the FK tip falls ~11 mm per 100 mm of reach. The jaws leaned 4-11 degrees off the hover's angle; the
  lean explained most of the scatter (correlation 0.78, ~0.5 mm a degree).
- **By gamepad, motors on** (`20261221_212946_touchtest`, 26 touches, each spot twice, levelled jaws, a paper strip as
  the feeler): 1.4-13.0 mm above config's table, a plane to 0.75 mm rms (z0 -0.0838, slope x -0.015, slope y +0.027).
  Repeats within 0.55 mm (median).
- **The two disagree by 7-12 mm** at the same places (near S13: -91 powered against -102 to -104 by hand), growing with
  reach: the powered arm bends under its own load, so its readings put the tip higher than it is. Taken as the bench's
  truth, since it runs powered.
- **Two earlier gamepad runs** found the script's problems: the sag tipped a straight-down command 3.4 degrees toward the
  base (`20261221_202558_touchtest`), so it now levels the jaws as measured; a settle that went up 20 mm and back 10
  took its contact baseline mid-slack and read "on the mat" 35 mm up (same session), so it goes up and back 30; and at
  S14 (`20261221_210701_touchtest`) the contact baseline drifted ~3 mm over a 30 mm descent and the arm's give let the
  FK tip go on past the mat with no signal, so the paper strip, not the meter, decides contact.
- **In the twin's terms** (readings + the arm check's offsets): 2-18 mm above the twin's table, slope x +0.035 against
  config's -0.143. `sim_twin/assets/touched_table.json`; `docs/sim_rl_pickup.md`, "The touch test of the remounted table".

## Returned tiles lie clockwise (2026-12-25)

The owner saw the hover and the returns angled to the right on `even-hand14-fwd`. Angles are to the arm's x axis, + anticlockwise.

- **Returns** (RealSense crops, `20261224_234908_bench` and `20261225_000612_bench`): the mat's stripes at +2.8, tiles as laid about
  +3 to +5 where the outline fitted, the same tiles after a return -3.8 to -11.7 (median -5.4, 9 clean reads; all lean right by eye).
- **Before the arm was moved** returned tiles lay at -2.3 (`20261129_100338_bench`, 46 returns), near the -2.8 FK gives for
  `wrist_roll = pan - 90`. So about 3 of the 5 is the arm model's, and the rest came with the move (cause not found).
- **By hand**, 2026-12-10, before the layout was turned: 26 gamepad line-ups trimmed the wrist +2.3 to +12.0, median +7.4.
- **Hover**: the wrist camera's angle from jaws to stripes went from ~6 (2026-11-30) to ~11; most of the 6 is a fixed camera offset.
- **Pairs**: at S6, S7 and S8 of the second session v18 went first, on tiles as laid, and v19 got them as v18's return left them
  (-4 to -9). v18 turned the jaws +2.7 to +9.4 before closing, v19 -0.7 to +0.7: not a fair comparison of the two.
- An outline read is good to 1-2 degrees, and misses when an olive stripe touches the tile. The scripts weren't kept.

## Stacks at the hand's spots, held back from v20 (2026-12-26)

`Yewy/mahjong_wall_dagger_v18` (v18 driving, 76 episodes, bright daylight, lamp and ceiling off) is two recordings. 0-39 are the wall
station (`wall-stations-fwd` L2), for v20. **40-75 are good demos held back on purpose** (`data/dropped_episodes.json`): face-down
tiles two high, or in short stacked walls, at `even-hand14-fwd` spots (all but S13; S1-S5 four each, the rest two), the top one picked.

- **Why held back.** They start from the ordinary 40mm hover, not a top tile's raised one, so they close about 20mm down (median 21mm
  above the grasp point: right for a second layer, not "high") where `mahjong_facedown_fwd`'s flat tiles at the same spots take about
  37mm. All are in daylight and all of `mahjong_facedown_fwd` is without it, so a policy could learn "daylight: close high" at the hand's
  spots, where v18 and v19 already grip the near row high. Play never stacks hand tiles. The harm is a judgement, not measured.
- **What they're worth.** A top tile from two hover heights is what makes a policy read the height from the image instead of learning
  one fixed descent (0-39 descend about 42mm for both layers). Asked for its plan 60 frames before each demo's close, v18 would have
  closed a median 6mm lower than the demo (28 of the 33 episodes checked, where its plan closed), the same direction as its misses on
  top tiles at L2 (8-16mm low, `20261225_010158_wall` to `_095131_wall`).
- **When to use them.** If v20 still closes low on top tiles, or tiles must be picked from stacks away from the station. First record
  about 28 flat face-down demos in daylight, two at each `even-hand14-fwd` spot, so lighting doesn't tell flat from stacked. Then take
  40-75 off the list (`mahjong.quality.undrop_episodes`) and bench flat hand tiles in daylight beside the wall. 67 is already marked to have its gripper
  closed to 0 (`data/episode_fixes.json`: the command stopped at 6.1).
- 37 and 38 have their `wall_layer` swapped in the log (37 is a top tile, 38 a bottom one); training doesn't read it.

## Backs lost to the height cutoff (2026-12-26)

Face-down benches kept losing tiles that hadn't moved, each costing a wrist look. The detector had boxed them: `perception.plausible`
dropped the boxes as mat pattern, from the named tiles and the faint ones alike. Measured on the saved scans (boxes from before the
filter; height from the one depth frame a scan keeps, so per-frame heights are approximate):

- **Heights.** Sure back boxes (0.5+) at a layout spot read a median 14.7mm in November (20,724 boxes, against that time's
  `TABLE_Z0`, -0.0678) and ~10mm since the arm moved on 2026-12-10 (2,310 boxes, lowest 1% 3.8mm). Under 8mm: 3.9% (up to 12% on a
  day), then 20.4%. Under 3mm: 0.01%, then 0.5%. The camera's depth and `table_z` no longer line up as well; why isn't proven.
- **Replay**, 211 scans of the face-down benches 2026-12-22 to 12-26: of 60 tiles a wrist look found still there, the scan finds 9 at
  8mm and 56 at 3mm. Every tile it adds is within 25mm of a layout spot.
- **Emptied spots**: after 568 successful pickups (58 since 12-22, 510 from 11-16 to 11-30, when the mat itself read high), no box at
  the spot at either cutoff, named or faint (down to 0.1).
- **What 3mm lets in**, on those 510 November scans, away from the layout's spots: 141 tiles against 140, 204 faint boxes against 196.
  The one clear mat patch (far edge, `20261118_221723_bench`) read 2-7mm: 8mm dropped it, 3mm keeps some of it, and one scan was sure
  enough to count as a tile.
- If backs flicker again, look at `height_m` before retraining. The height over the mat right around the tile would ignore drift and
  moves of the arm; not built.

### After the 3mm cutoff: sure backs still read at table height, and looks at the tile about to be picked (2026-12-27)

The 3mm cutoff took wrist looks from 83 (19% of the time of the sessions that had any, 2026-12-22 to 12-26 and the one 12-27 run on
the old code) to 8 (3%). All 8 were at the spot picked up next, and the tile was there each time.

- **3 were a height misread at one corner** (S1 of `even-hand14-fwd`, x 145 y +145mm, bright daylight): the detector was 0.91-0.93
  sure in all 5 frames and the depth put the top 1.1-2.8mm above the table; other scans there read down to -5.5mm. A lower cutoff
  can't follow that, and neither can the mat beside the tile (it read 2-5mm, so the tile came out below it). So a box like this answers
  only for a back found there earlier in the session and not picked up since (`perception.low_backs`, `Bench.had_back`).
- **Replay of `low_backs`** on the face-down benches' scans from 2026-12-10 and the November ones after a pickup or with a look: it
  answers 2 of those 3 looks (at the third no scan had seen the tile yet, so one look is right); no low back at any of 709 spots just emptied by a successful pickup (512 in November, 197 in December).
  Its place is 0.4-2.9mm from where the last sure scan had the tile (11 boxes with one to compare).
- **5 had no box at all**: backs turned on purpose beside face-up tiles, 4 at S6 and 1 at S8, in the evening. A lower confidence, a
  larger image or a rotated one doesn't bring them back reliably: the detector needs turned backs to learn from.
- **The look then goes on to the pickup** (`Bench.look_at_home`), where it used to rest in between: ~10s from parked to the pickup's hover, not ~18s (simulated, 4 spots). Not run on the arm.

## The wall read forward and back (2026-12-29)

The owner saw wall picks run close to the next column. The jaws are about 20 mm wide along a 35 mm tile, so centred they leave 7.5 mm at each end, and pushes strayed
up to 7.2 mm from where they usually land (push check, 2026-11). Only the stray across was used. Two-high walls were drawn on the saved picture of the real mat
(`data/setup_reference/realsense.png`, with noise, 0.55-1.1 of its brightness, up to 13 mm off along and 7 across, 40 a row; green over white blocks, their proportions a guess):

| Near end | Place along, by the whole outline | By the near end alone |
|---|---|---|
| In view | 5-95%: -2.3 to +0.7 mm | -2.1 to -0.5 mm, at most 2.2 out; 6 of 80 not read |
| Under the arm | up to 25 mm out | never read (0 of 80) |

The steady 1-1.5 mm toward the robot is the end's own green side showing under the top. It's left in: it leans away from the next column. By FK the folded arm's jaw tips are about 40 px from L2's near corner,
before the jaws' own width; at pan -30 (`Arm.step_aside`) no part of the arm's line is within 70 px of it. 

**On the arm the same evening** (`20261229_201014_wall`, 6 draws at L2, two high, lamp off): the near end was read in 5 (+8.3, +5.7, 0.0, -5.0, -9.5 mm), all clean, and the outline drawn
at each reading sat on the tile in the saved photo. Draw 5's score was 0.39 against the 0.45 it needs, so it went by the station; by its photo the stack stood about 9 mm nearer the
robot, the tile hung about 6 mm further off in the jaws than in draws 1-4 (which were within 1 mm of each other), and the next stack moved. So an unread stack is looked at again, then a
person is asked. The limit wasn't lowered: at 0.35 that photo reads -12 mm, 3 mm out.

**The stations around the hand** (`20261229_221602_wall`, F4-F9, F3, R2, a stack's top tile and a flat one at each, F3 and R2 twice, on `main`: no forward and back reading). 18 of 20 clean; the
flat tiles at F6 and F7 moved the next stack. Replayed on each try's saved photo:
- **The reading** works in all 20, its outline on the tile in each, once the mat's stripes aren't taken for the arm: blue beside teal is wide enough to be, and 7 tries weren't read for that, 6 of
  8 at F3 and R2. The folded arm is nowhere near these stations. The tiles stood -7.9 to +5.0 mm from the station.
- **Laying them**: the window drew one outline, a flat tile's. Filled by a stack's top, the stack stands 5.2 mm too near the robot at the front row (3 at L2 and R2). F5 to F7's stacks stood 2.5-5.7 mm too near; from F8 the
  owner laid the bottom tile by the outline first, and they stood 1.0-5.0 mm the other way.
- **The grip**, by how far the tile's lower end hung in the base camera's photo, against where it stood less the aim (26 picks with L2's 6): 4.0 px a mm, 8 px of scatter (2 mm). The flat tiles were gripped
  5.9 mm (standard error 0.9) further out than the others; being at the front row made no difference (1.0, standard error 0.9). By the joints the jaws ended 1.6 mm past their aim on flat tiles and 0.4 short on tops, so
  most of it isn't the arm missing its aim. A flat tile with nothing near it (F3, try 19) was as far out as those with a stack behind. The cause isn't known. Zero is L2's good picks, not a measured middle. The
  aim moves 5 mm, a little less than measured.
- `above_own_level_m` reads 13-15 mm at the front row and 0 at R2. It's that measure: the scripted pick's own height was 2-3 mm over the grasp point on flat tiles, as at L2.
