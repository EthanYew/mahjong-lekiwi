"""Score saved evaluations again, by the close band measured either way: no simulator, the repo's env.

    python -m sim_twin.rl.rescore sessions/<run>/*/evaluation.json [--band-measure true|reading]

Every evaluation.json keeps each episode's close height both ways (the tip's true height over the grasp point, and the
policy's reading of it), so a change of measure (evaluate.BAND_MEASURE, the owner's, 2026-12-22) needs no new runs. A
student's file is held to the teacher's clean rates it kept, under the pass marks it was scored with. Writes nothing.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_twin.rl import evaluate  # noqa: E402


def rescore(path, measure=evaluate.BAND_MEASURE):
    """(spots, overall) of an evaluation.json with the band scored by `measure`."""
    d = json.loads(Path(path).read_text())
    outcomes = list(d["spots"][0]["endings"])
    teacher = None
    if d.get("teacher_result"):                     # the teacher's clean rates as the file was held to them
        teacher = [{"clean_rate": s.get("teacher_clean_rate")} for s in d["spots"]]
        if any(t["clean_rate"] is None for t in teacher):
            raise SystemExit(f"{path}: scored against a teacher whose clean rates it didn't keep")
    return evaluate.summarise(d["episodes"], outcomes, tuple(d["marks"]["band_m"]), d["marks"]["shove_free_m"],
                              len(d["spots"]), teacher, measure, d["marks"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--band-measure", choices=list(evaluate.BAND_MEASURES), default=evaluate.BAND_MEASURE)
    a = p.parse_args(argv)
    for f in a.files:
        spots, overall = rescore(f, a.band_measure)
        fails = "; ".join(f"{s['spot']}: {', '.join(s['fails'])}" for s in spots if s["fails"])
        print(f"{f.parent.name}: clean {overall['clean_rate']}, {'PASSES' if overall['passes'] else 'fails ' + fails}")


if __name__ == "__main__":
    main()
