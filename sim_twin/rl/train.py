"""Train the pickup's teacher or student in a session folder of the main checkout.

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.train STAGE [isaaclab train options]

Set SIMTWIN_MAT=touched (and SIMTWIN_POLICY_TABLE=touched) in the environment to train on the touched mat, and
SIMTWIN_PACE=demo to train at the demos' pace (sim_twin/spec.py); run.json records all three, and the step
(kin.STEP): the demo pace's has changed, and an action is a share of it.

STAGE is `nominal` (the teacher, nominal scene), `random` (the teacher under randomisation; pass --checkpoint the
nominal model to start from it), `student` (distilled from the wrist camera; --checkpoint the teacher) or `student_looks`
(the same under look.py's random prints and lights; --checkpoint a student carries on from it). Everything
after STAGE goes to Isaac Lab's RSL-RL trainer (--num_envs, --max_iterations, --checkpoint, --video ...).

The run lands in `~/Projects/mahjong-lekiwi/sessions/<time>_simrl_<stage>/`: `run.json` (the command, the git commit
and whether the tree had changes), `train.log`, and the trainer's own `logs/rsl_rl/<experiment>/<run>/` (checkpoints,
the env and agent configs, tensorboard). Sessions go to the main checkout because a worktree's are deleted with it.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SESSIONS = Path(os.environ.get("SIMRL_SESSIONS", Path.home() / "Projects" / "mahjong-lekiwi" / "sessions"))
TASKS = {"nominal": "Mahjong-Pickup-FaceDown-SO101-Nominal", "random": "Mahjong-Pickup-FaceDown-SO101",
         "student": "Mahjong-Pickup-FaceDown-SO101-Camera",
         "student_looks": "Mahjong-Pickup-FaceDown-SO101-Camera-Looks"}


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in TASKS:
        sys.exit(f"usage: python -m sim_twin.rl.train {{{'|'.join(TASKS)}}} [isaaclab train options]")
    stage, rest = sys.argv[1], sys.argv[2:]
    # a checkpoint given relative to where the command was typed still points there after the move
    for i, a in enumerate(rest[:-1]):
        if a == "--checkpoint" and not os.path.isabs(rest[i + 1]):
            rest[i + 1] = str(Path(rest[i + 1]).resolve())
    folder = SESSIONS / f"{time.strftime('%Y%m%d_%H%M%S')}_simrl_{stage}"
    folder.mkdir(parents=True)
    argv = ["--task", TASKS[stage], "--visualizer", "none", *rest]
    sys.path.insert(0, str(REPO))
    from sim_twin.rl import kin      # torch and mahjong only: no Isaac before its launcher
    (folder / "run.json").write_text(json.dumps({
        "stage": stage, "argv": argv, "commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "uncommitted": git("status", "--porcelain", "--", "sim_twin", "mahjong", "assets"),
        "mat": os.environ.get("SIMTWIN_MAT"), "policy_table": os.environ.get("SIMTWIN_POLICY_TABLE"),
        "servo": os.environ.get("SIMTWIN_SERVO") or None, "stick": float(os.environ.get("SIMTWIN_STICK") or 0) or None, "pace": os.environ.get("SIMTWIN_PACE") or None, "step": list(kin.STEP),
        "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))
    print(f"session: {folder}", flush=True)
    os.chdir(folder)
    log = open(folder / "train.log", "w", buffering=1)

    class Tee:
        def __init__(self, stream):
            self.stream = stream

        def write(self, s):
            self.stream.write(s)
            log.write(s)

        def flush(self):
            self.stream.flush()

        def __getattr__(self, name):
            return getattr(self.stream, name)

    sys.stdout = Tee(sys.stdout)
    import sim_twin.rl.tasks  # noqa: F401  (registers the tasks)
    from isaaclab_rl.entrypoints.backends import train_rsl_rl
    if stage.startswith("student"):
        # the wrist camera renders only with the launcher's enable_cameras, which Isaac Lab 3's trainer sets for
        # --video alone (it takes no --enable_cameras option)
        for_video = train_rsl_rl.enable_cameras_for_video

        def enable_cameras(args_cli):
            for_video(args_cli)
            args_cli.enable_cameras = True

        train_rsl_rl.enable_cameras_for_video = enable_cameras
    train_rsl_rl.run(argv)


if __name__ == "__main__":
    main()
