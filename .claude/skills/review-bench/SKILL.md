---
name: review-bench
description: Review a bench session on the arm. Use when the user says they ran the bench or asks what happened in a session, what failed, or to review the latest data.
context: fork
model: sonnet
---

Report what the session shows and what it can't. The session, and what the user said about it: $ARGUMENTS

1. Run `python scripts/session_report.py [folder]`, from the main checkout (sessions are per-checkout). No folder means the latest.
2. Lead with the scorecard: clean attempts and their 95% range, then picked. A session pairing two policies has a verdict.
3. Read the `misses` section before the close-height table. Close height explains a miss only when it closed high. If `misses` says height does NOT explain them, say so once and name the next thing to look at (the wrist video, `act_trace.npz`, other sessions of the same policy). Don't try to reconcile the close-height table with the rules, and don't re-derive it: one pass, then move on.
4. Open the contact sheet it names, and look at the attempts tagged KNOCK, HIT or RESCUE. Group failures by cause and spot, and name the attempt folders.
5. Compare only within paired sessions. Use `session_report.py --all` to spot a change in setup (light, surface, layout), not to rank policies.
6. Check what the user said against the logs. If they differ, or a press looks wrong, say so; a person can misremember a batch.

7. Search `.claude/rules/` for "Unconfirmed". List each such line this session settled, with its evidence, and propose the change to the rule. Most sessions settle none: say so in a line.

Stop once every numbered step has an answer. End with the single next step and what it would tell us. Update `ROADMAP.md` only if the state changed, and only in a branch.
