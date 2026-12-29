"""What the wrist look would have done about each scripted pick, had it been let (mahjong/wrist_shadow.py), beside how the pick went. Reads saved
sessions, moves nothing, writes nothing. A pick that wasn't logged as it ran is worked out from its video.

    python scripts/wrist_shadow.py                                    # the latest scripted session
    python scripts/wrist_shadow.py sessions/20261227_2*_scripted      # several, added up
    python scripts/wrist_shadow.py --again sessions/<folder>          # work it out again, whatever was logged (after changing its limits)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mahjong import config, wrist_shadow  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sessions", nargs="*", type=Path, help="session folders (default: the latest scripted one)")
    p.add_argument("--again", action="store_true", help="work every look out again from the video, whatever was logged")
    args = p.parse_args(argv)
    folders = args.sessions or sorted(config.SESSIONS.glob("*_scripted"))[-1:]
    if not folders:
        raise SystemExit(f"no scripted sessions in {config.SESSIONS}")
    rows = [r for folder in folders for r in wrist_shadow.picks(folder, again=args.again)]
    if not rows:
        raise SystemExit("no scripted picks in " + ", ".join(f.name for f in folders))
    print("\n".join(wrist_shadow.report(rows)))


if __name__ == "__main__":
    main()
