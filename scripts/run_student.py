"""The sim-trained student on the arm: the bench (scripts/bench.py), with the student picking up in ACT's place.

    python scripts/run_student.py --student FILE [bench options]
    python scripts/run_student.py --student FILE --layout even-hand14 --spots S6,S7 --trials 1 --face-down   # a few, watched
    python scripts/run_student.py --student FILE --policy student,pickup_mat_cl_v13 --layout even-hand14 --trials 2 --face-down
    python scripts/run_student.py --student FILE --sim --trials 2 --tile 8D        # no hardware

FILE is an exported student (`sim_twin/rl/export_student.py`, run once in Isaac's venv on a training checkpoint; it
writes `<checkpoint>.student.pt` beside it). Every other option is bench.py's, and so are the menu, the keys (b, p, e,
d, u, s ..., → marks, Esc stops) and the scans. In --policy, `student` names the student, and any other id a registered
ACT policy, so `student,pickup_mat_cl_v13` takes turns with v13 from the same hover offset, as bench.py's paired runs do.

What drives is mahjong/student.py through policy.run: the wrist camera's stops (lost, torn, and five blank pictures with
nothing held, on none of which the arm is sent anything), the table floor, the joint limits, the stop once the tile is held
and lifted for 1.5 s, the 16 s cap and the gamepad's A (--dagger-dataset) are ACT's. It hovers at v13's hover, which it
was trained from. Each attempt's folder also has student_trace.npz (its actions) and student.json (which export drove).

The session is `sessions/<time>_student/`, which nothing that counts bench sessions reads: whether its attempts count as
bench results is the owner's to decide. Its grasps are no samples for the hover or return models: those stay in the
session folder. Read it with `python scripts/session_report.py sessions/<time>_student`.

Before the arm (docs/sim_rl_pickup.md, Evaluation step 4): the new jaw, a camera re-sweep, and the remounted table touch-tested.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

STUDENT = "student"


class StudentBench(bench.Bench):
    SESSION_KIND = "student"            # counted by nothing that reads *_bench sessions

    def __init__(self, args, student_path):
        self.student_path = student_path
        super().__init__(args)
        # an unproven policy's grasps aren't samples for the hover or return models: kept with the session
        self.samples_path = self.session.dir / "hover_corrections.jsonl"
        self.returns_path = self.session.dir / "return_corrections.jsonl"
        if args.sim:                    # a policy that moves the sim arm itself needs the jaws to take hold of a tile
            self.arm.robot.grasps = True

    def make(self, policy_id):
        from mahjong.policy import Policy
        from mahjong.student import Student
        return Student(self.student_path) if policy_id == STUDENT else Policy(policy_id)

    def load_policies(self, ids):
        return [self.make(i) for i in ids]

    def sim_policies(self, ids):
        return [self.make(i) for i in ids]          # the student drives the sim arm itself, ACT too


def parse_args(argv=None):
    """(the bench's args, the export's path). --policy defaults to the student alone."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--student", type=Path, required=True, metavar="FILE",
                   help="an exported student (sim_twin/rl/export_student.py writes <checkpoint>.student.pt)")
    bench.add_arguments(p)
    p.set_defaults(policy=STUDENT)
    args = bench.check_args(p, p.parse_args(argv))
    if STUDENT not in bench.parse_policies(args.policy):
        p.error(f"--policy {args.policy}: name the student ({STUDENT}) among them, or run bench.py")
    student = args.student
    del args.student
    return args, student


def main(argv=None):
    args, student = parse_args(argv)
    def make(a):
        if not bench.runs_script(a):
            return StudentBench(a, student)
        from run_scripted import Scripted, camera_checked
        return camera_checked(type("ScriptedStudentBench", (Scripted, StudentBench), {})(a, student))
    bench.main(args=args, make=make)


if __name__ == "__main__":
    main()
