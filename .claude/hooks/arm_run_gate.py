"""Does nothing. The arm-run hook was replaced on 2026-12-26 by a check in mahjong/arm.py (refuse_unasked_claude_run).
Sessions that were open then may still call this path, and a missing file would block all their commands. Delete it once they're closed."""
