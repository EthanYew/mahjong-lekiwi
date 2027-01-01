---
paths:
  - "scripts/play.py"
  - "mahjong/game.py"
  - "mahjong/match.py"
  - "mahjong/sort_hand.py"
  - "mahjong/rules.py"
  - "mahjong/match_screen.py"
  - "scripts/play_match.py"
  - "scripts/match_arm.py"
  - "mahjong/identity.py"
  - "mahjong/markers.py"
  - "mahjong/hand_view.py"
  - "mahjong/name_check.py"
  - "mahjong/name_ledger.py"
  - "mahjong/placements.py"
  - "mahjong/hand_truth.py"
  - "scripts/name_report.py"
  - "scripts/train_name_check.py"
  - "scripts/name_check_eval.py"
  - "tests/test_play*.py"
---
Autonomous play: names, questions, the window and the drop zone. Evidence in `docs/invariant_notes.md`, `docs/name_data.md`.

- Autonomous play: `python scripts/play.py --layout even-hand13-fwd` (`--sim` without hardware). One session is one
  hand; it asks instead of guessing a tile name, and the hand grades clean / attended / rescued / silent
  error (`interventions.hand_grade`). Silent wrong tiles are a gate, not a target: one stops play. Bench the
  hand with `bench.py --layout even-hand14-fwd` (even-hand13-fwd + the drop zone's spot): play won't start until the zone is.
  Face-down hands are `scripts/play_face_down.py`, with their own rules in face_down.md (its `--unattended` is the exception to this gate).
- **Only a hand stopped by something other than the robot is voided** (`status.py --void`, the owner's call, 2026-11-25). A hand
  that ran to its end stays, and a wrong name counts even in a voided hand: voiding mustn't be able to hide a silent error. An end
  check taken on the owner's word (`play_face_down.py --end-check --on-my-word`) is logged and reported as that, never as tiles seen.
- **Both kinds of play log a hand the same way, through `mahjong/play_log.py`**, and every report reads it there. Face-down play once
  logged its own event names, so the game video showed "0 of 0 pickups" and no turns for a 15-turn win, its picks never reached the
  grade (an Esc wasn't a rescue), and the session report printed slot ids for tiles (`20261119_142253_play_fd`). A pickup is an
  `attempt` (`pickup_fields`); a turn `discard_chosen` then `turn_done`; a win `win`; the end `hand_end`, with what the end check
  covered. A new play mode, or a new field one mode logs, goes there. A win counts as verified only when a person vouched for all 14
  names (`play_log.verdict`).
- **A stricter rule for a problem tile has to go on the name read, not the tile.** The robot never sees "8C", only the "7C"
  it reads, so real 7Cs pay too (`identity.ALWAYS_ASK_READS`, a stopgap in play). Confidence alone isn't enough: wrong EW and
  7C reads overlap real ones. Evidence: `docs/name_data.md`.
- **A second read may only add questions until it passes its exam.** Agreement changes nothing and disagreement asks
  (`name_check`, `play.py`): the two together can still agree on a wrong name, and the gate is 0 of those towards ~1000 reads.
  One exception, at the owner's request: registering the hand, agreement on a read from `identity.ALWAYS_ASK_READS` moves its
  question into the hand check a person does on all 13 before the first draw. A drawn tile has no such check, so it's still asked.
- **The votes can be sure of a wrong name, and nothing asks.** A 5C read as 9C at 0.91 of the votes (S9, `20261104_164541_play`), and
  the only way to say so was to stop the hand. So a person checks the hand before the first draw (`Player.confirm_hand`) and can
  correct a tile at any draw prompt. Enter isn't graded; a correction is a `recount`, and counts as a wrong name in the ledger.
- **A read a person overruled is no news until the tile moves.** The detector's wrong reads are steady, not flicker: S9 read 9C in 201 of
  202 scans, the name a person gave outvoted within 2-3 scans, and 53 re-asks in one hand changed no answer (`20261104_183142_play`). So a
  person's word, the hand check's Enter too, holds against scans until the tile moves past `interventions.KNOCK_M` (`Player.word_holds`). The most
  a re-asked tile had moved was 2.9mm. It doesn't hold against the wrist camera at the hover. Unconfirmed on the arm.
- **Play's RealSense frames are taken with the arm at rest.** A frame with the arm hovering shows it across the tiles, and its hole
  pattern looks like a dotted tile (the owner saw one in play's window, 2026-11-04; no logged scan has one). `PlayBench.scan` rests the arm first and keeps
  that frame, and the window shows it whenever the arm is off rest (`Player.mat_view`). Unconfirmed on the arm.
- **Play's window has its own process** (`mahjong/hand_view.py`). The main thread sits in the policy loop and `input()`, and an OpenCV
  window nobody pumps gets marked "not responding". It draws on a zoom of the tiles: on the real layout a tile is ~30px of the frame, and
  labels on the whole frame overprint each other (only seen rendering a real frame; the tests pass either way).
  Questions during a pickup need the key listener stopped first (`keys.stop()`): it holds the terminal in cbreak and eats the answer.
- **The drop zone is a saved position; the marker only teaches it.** Once taught, hands carry `data/drop_zone.json` over and nothing
  reads the marker, unless `play.py --teach-zone` or a recalibrated RealSense asks. Reading it every turn stopped `20261104_220329_play` when
  the marker itself was moved 6mm (it had read 0.4-2.1mm off in 37 checks), and a marker can't tell that from a moved camera. So a moved
  camera or base no longer stops a hand: that's `setup_check.py`, before it. A turn goes on only once a scan sees a tile on the zone,
  a faint box included, and a box proves a tile, never its name. Unconfirmed on the arm. Its turn (`yaw_deg`) is the nearest
  hand slot's, saved with it: at 0 a tile set there lay 2.7 degrees off the rows (2026-12-29).
- **The drop zone is benched before play.** Play reaches the drawn tile's spot only mid-hand. `even-hand14-fwd` is `even-hand13-fwd` + that spot (S7: moved there from S13 on 2026-11-20, mid-row picks being the reliable ones and draws and discards most of a hand's picks); `play.py` refuses to start until a
  bench session has picked up and returned a tile within 25mm of the taught zone (`markers.zone_test`), on that layout: a bench from before the arm
  moved was at another place on the mat (93 attempts on `even-hand14` counted at the moved S7 until 2026-12-26).
- **Against a person, nothing shown may depend on the robot's concealed tiles** (`match.py`, the owner's call, 2026-12-30). Solitaire's prompts name them
  ("5C at S3 wasn't picked"), so they can't be reused as they are. What goes on the screen comes from `Match.public_view`, an event's `public` half or a
  `NotAllowed` message; the rest is for the log and the operator. A refusal counts too: "that would make five 5Cs" gives a tile away if the robot's hand was in the count.
  On the arm, `match_arm.py` blots tile names out of face-down play's questions
  and terminal lines unless there's an operator (`Masked`): a new print or `ask` is covered only if it goes through `ArmTable.tell`/`ask`.
  `tests/test_match.py` swaps the concealed tiles at every step of whole hands and compares what's shown: a new step goes in its list.
- **In a match the robot draws its next tile during the person's turn** (`ArmTable.draw_ahead`, the owner's call, 2027-01-01), so the arm moves with their hands about: the page says so first, and every move of it stays 4 cm+ short of `AREA`
  (`tests/test_match_arm.py`, FK on the simulated arm). Between the rest and a far slot the jaws swing out to x 0.27, so until the robot's turn they go past the base camera's pose, both ways (`Arm.fold_by`). The robot's wall is at its left: a person sitting there is told to keep clear of it. A new move in the person's turn goes in that test. **The tile's name stays out of the match until the robot's turn**: a claim decided knowing its next draw would be cheating.
- **The drop zone isn't a fixed place in a match**: a kept tile stays where it was set down and the slot its discard left is the next zone (`ArmTable.trade`; the carry between took 25-38 s in `20270101_114413_match`). Go by `spot_of` and `self.zone`, never a slot's layout place. The checkpoint keeps the places.
- **A question can go up before it can be waited for** (`Screen.post`, `collect`), so the person answers while the arm works: 64% of that hand's 38.5 min was spent on their side. `page_asked` / `page_answered` log each one's wait.
- **Without a container the arm drops its discard from about 70 mm up, in the discard area** (`match_arm.PILE`, `DROP_M`; the owner's call, 2027-01-01): no set-down, no look for
  room, and it reaches x 0.33 there where a set-down stops at 0.24. Where it rolls isn't known. Its discards needn't stay in view, only leave the spot. The drop isn't tried on the arm. A
  person's discard is found as the one new face-up tile in `AREA` since their turn began, so the "before" scan is taken once a turn. Only the newest has to be
  in view (the owner, 2027-01-01: the area is small and discards sprawl past it): an older one gone, whoever's, is no doubt unless the names match (an old GD the first scan missed
  was taken for the new tile), and another tile where one lay is the new one, unless the old read was unsure. Before that, on the arm (`20270101_114413_match`, 14 discards) it named 4 without asking and asked about 10.
- **In a match, don't ask for a click that changes nothing** (the owner, 2027-01-01, after `20270101_194027_match`: 125 questions in 31 turns). Nobody is asked to clear the robot's spot: its next discard drops on whatever
  lies there (three high would reach the falling tile). A question that only needs a click keeps the drawn tile in the jaws (`Play.ask`'s `hold`, up to `HELD_WAIT_S`): set down and picked up again it cost about 40 s on 11 turns.
  The camera's unsure name for a discard is asked about only if the robot would take it (`Match.robot_wants`) or it may be another tile (`must_ask`): such names were right 11 of 11 times there, but 5 of 8 with the
  sure ones in `20270101_114413_match`, so the page always says the name and has a button to put it right. That one question does depend on the robot's tiles: after a misread it tells the person which tile it could have used. The price of asking less; nothing else may. Unconfirmed on the arm.
- **The arm draws from a new stack once the camera sees it** (`ArmTable.stack_seen`): green on the station (`lay.stands`) and nothing moving round the wall for `STILL_S`. A hand holding still isn't seen, so the page says first that the
  arm moves by itself, and with the person beside that wall, or a container, it waits for the button (`by_itself`). Checked on 51 saved pictures (the numbers are at `lay.STANDS`), not on the arm.
- **Sorting tiles laid roughly goes by a new look before every move, never by where a tile was sent** (`sort_hand.HandSort`, 2027-01-01). Tiles put back where they came from landed 4 mm
  off (median of 12), but ones carried from the wall to the drop zone 17 mm (5), and a slot leaves the jaws 6 mm: by memory one bad landing would be closed on. The arm folds before each look, which
  costs its travel. A tile on a slot that may have moved unseen loses its name and is read again: two swapped would be a silent wrong name. So does one shown but not yet on a slot; and a slot no look has seen its tile on goes to the person. One landing over `STRAY_M` off is set down again, once.
  The robot's wall goes in after, since it stands beside S1 and S2 and the person's hands would be in the arm's way. Not shown in the simulator: tiles lying under about 8 mm apart end to end
  (the sim's jaws are out by more than that), and how far a tile carried across the mat lands. Unconfirmed on the arm.
