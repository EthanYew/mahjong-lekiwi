---
paths:
  - "scripts/bench.py"
  - "scripts/rl_train.py"
  - "scripts/session_report.py"
  - "scripts/bump_report.py"
  - "scripts/status.py"
  - "mahjong/interventions.py"
  - "mahjong/scorecard.py"
  - "mahjong/session.py"
  - "mahjong/bump_report.py"
  - "tests/test_bench.py"
  - "tests/test_bump_report.py"
  - "tests/test_arm_connect_check.py"
---
Running and counting the bench, what a person did, what a session records.

- No-hardware run of the whole bench: `python scripts/bench.py --sim --trials 3 --tile 8D` (without
  `--tile` it asks which tile). Paired comparison across the mat: `--policy a,b --layout NAME --trials N`
  (`--trials` counts rounds: N at every spot, each policy once per round, alternating a b / b a from the
  same hover offset, so N × 2 × spots pickups; each attempt saves `wrist.mp4`).
- Hardware sessions write `sessions/<time>_<kind>/`; read one with `python scripts/session_report.py
  [folder]` (setup, success per tile/policy, stalls, clearances, ACT seconds, interventions, how far
  returns landed from home, contact sheet) before asking what happened; `--all` compares every bench session with its setup conditions.
  Run hardware scripts from the main checkout: `sessions/` is per-checkout and gitignored, so a
  worktree's sessions go with it.
- Interventions (`mahjong/interventions.py` has the classes and why, ROADMAP 3): keys pressed in the bench's own
  terminal while the arm picks up or returns say what happened (`interventions.KEYS`, printed as each starts: `b`
  bumped another tile, `p` pushed its own, `e` closed too early, `r` moved by hand, `d` / `u` / `s` gripped low / high / shallow (jaw tips only), `l` look; → marks a moment). The report's "where to record
  more" puts misses, these keys, high closes and camera losses per spot.
  Scans around each attempt catch the rest: a neighbour that moved is a knock if `b` was pressed, else asked then; other
  changes are settled by the next scans. No questions wait for the end of a batch. "Touched the tile" is a rescue; "the
  arm bumped a tile, no one helped" is a failure. The scorecard's numbers: `docs/scorecard.md`. Rules and cases:
  `docs/invariant_notes.md`.
- **A tile the detector missed and then finds is no knock.** On 2026-11-20 two of v13's face-down knocks were that
  (`20261120_181225_bench`, attempts 012 and 053): a faint box showed one tile still there but was remembered for only
  one scan, and a returned tile first seen two scans later read as new. `MatWatch.waiting` holds both places for 3 scans,
  only on scans that log `interventions.SCAN_MEMORY`: a wider first version, replayed on the older sessions, changed
  counts in over 20, answers people had given among them. A new script that logs `detections` logs it too. Don't put
  remembered tiles into the scans to compare with: their old boxes read as turns. Correct an old session with
  `bump_report.py` verdicts. Unconfirmed on the arm.
- **A script that runs the bench with something else driving** (`scripts/rl_train.py`, sessions `*_rl`, never counted as a
  bench) overrides `Bench.load_policies` / `sim_policies`; whatever it drives returns `policy.run`'s summary and saves
  `wrist.mp4` with the lifted frame last. Its reward reads the same events the reports do (`mahjong/rl_reward.py`).
- **The scripted pick can't see, so whatever runs it says where the tile lies** (`run_scripted.Scripted`; the face-down rig refuses a pick it wasn't told about).
  With no `--layout` the scan's tiles are the spots and `lay.any_turn` reads their turn: with no layout's angle behind it a near tie is left alone, never guessed (on saved
  pictures of 2026-12-10 to 12-27, 154 backs and 64 faces, it took 2 faces for lying crosswise, both near ties). Unconfirmed on the arm.
- Unattended: `bench.py --unattended --layout NAME --trials N` asks nothing once the trials start. A neighbour the scans
  see move is a self-reported bump (settled by later scans; counts as a knock); a person checks them afterwards with
  `python scripts/bump_report.py`, whose verdicts (`scan_verdict` events) `interventions.derive` applies. `docs/usage.md` has what
  replaces each question. A new question in the bench's trials path needs an unattended answer: `tests/test_bump_report.py`
  fails any `input()`.
- **A question about where tiles go is asked with `window_input.ask` inside `window_input.showing(layout.live_view(...))`** (`Bench.laying`,
  `face_down_rig.laying`), never a bare `input()`, and a loop on a window's keys takes them from `window_input.keys`: until 2026-12-31 some
  windows heard only their own keys and the other questions only the terminal, and the person kept moving the focus. Unconfirmed on the arm.
- Hardware scripts connect everything first (`mahjong/hardware.py`: retry / quit if something's
  unplugged), then ask the setup questions, then create the session folder.
- **A power cut damages only the end of a session**: on 2026-11-18 `20261118_230033_wrist`'s `events.jsonl` ended in 566 zero
  bytes and its last 9 photos were 0-byte files, and every script that lists sessions stopped on the log. So read logs with
  `session.read_jsonl` (it leaves out a zero-filled or cut-off tail and says so, but raises on damage before the last whole
  line), append with `session.append_jsonl` (it moves a damaged tail to `<name>.cut` first, or the next record merges with
  the cut line and is lost), and list photos with `wrist_photos.written` (whole JPEGs only); never a hand-rolled loop.
- **Counted bench results run on the standard setup** (`data/standard_setup.json`: one mat, one layout), with a passing
  `setup_check.py` and one hover opening within a comparison. Other surfaces are generalisation checks and never block.
  Which check answers which question: `docs/scorecard.md`. Don't change the setup to explain away a result.
- **Claude opens the real arm only when a person said so**: `Arm.connect` stops if `CLAUDECODE` is set (Claude's shells) without
  `ARM_RUN_OK=1`, and `.claude/settings.json` prompts on that text. All motion opens the arm there, so keep it the only place
  that builds the robot (`tests/test_arm_connect_check.py`). It replaced a hook that guessed from the command's text: of the
  28 prompts logged from 2026-11-25 to 12-26, none was clearly a real run, and a warning that's usually wrong gets approved unread.
