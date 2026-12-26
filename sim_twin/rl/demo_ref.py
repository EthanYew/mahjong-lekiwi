"""How the ACT demos move, measured one way on demos, twin rollouts and real arm traces (the demo pace's gate 1).

    python -m sim_twin.rl.demo_ref build [--dataset Yewy/mahjong_facedown_fwd]     # writes sim_twin/assets/demo_ref.json
    python -m sim_twin.rl.demo_ref compare SOURCE [SOURCE ...]                      # each against demo_ref.json
    python -m sim_twin.rl.demo_ref screen SOURCE [SOURCE ...]                       # each attempt: erratic or not

A SOURCE is a dataset repo id (its local copy), an evaluation's joints.npz (evaluate.py --log-joints) or a session
folder of bench or student attempts (each attempt's act_trace.npz). An episode is measured from its first step to the
close (kinematics.grasp_frame: the first command with the gripper shut) and for LIFT_S after it:

- close_s: seconds to the close;
- pan_deg, roll_deg: how far the pan and roll commands moved to the close (the demos correct a hover with 2-5 deg);
- pan_step_deg: the largest pan command step, to the end of the lift window;
- reversals: arm-joint command steps over REVERSAL_DEG that turn back, per 10 steps, to the end of the lift window;
- speed_deg: the readings' p90 move a step, summed over the 5 arm joints, to the end of the lift window;
- lift_up_mm, lift_out_mm: the tip's rise and its move away from the base (FK of the readings) LIFT_S after the close
  (negative out: toward the base, the twin's teacher folding the tile back over the LeKiwi).

screen judges each attempt on its own, over its whole trace and with the gripper in it (compare's reversals are the arm's
only, which is how the 2026-12-25 student's jaws, reversed 26 times a second on the arm, passed). SCREEN's limits sit between
the runs that failed (2026-12-22, 2026-12-26) and v18/v19's 16 forward picks; it says how an attempt moved, not that it picked.

build keeps the dataset's training episodes (data/eval_split.json's held-out ones left out, never trained on or used as
a reference) and writes each metric's p10, p50 and p90. compare prints every source's medians beside them and, for a
twin or real source, which metrics fall outside the demos' p10-p90 (gate 1 of the plan, sim_twin/rl/README.md).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from mahjong import config, kinematics  # noqa: E402

REF = REPO / "sim_twin" / "assets" / "demo_ref.json"
EVAL_SPLIT = REPO / "data" / "eval_split.json"
FPS = config.FPS
LIFT_S = 1.5
REVERSAL_DEG = 0.3
METRICS = ("close_s", "pan_deg", "roll_deg", "pan_step_deg", "reversals", "speed_deg", "lift_up_mm", "lift_out_mm")
JOINTS = list(config.JOINTS)


def measure(readings, commands, fps=FPS):
    """The metrics of one episode (steps x config.JOINTS readings and commands, absolute), or None without a close."""
    readings, commands = np.asarray(readings, float), np.asarray(commands, float)
    g = kinematics.grasp_frame(commands)
    if g is None or g < 2:
        return None
    pan, roll = JOINTS.index("shoulder_pan"), JOINTS.index("wrist_roll")
    end = min(len(readings) - 1, g + int(LIFT_S * fps))
    # the motion through the lift, not only to the close: a policy can shut the jaws at its second step (the arm's
    # student on 2026-12-22) and swing after
    steps = np.diff(commands[:end + 1, :5], axis=0)
    turned = (np.sign(steps[1:]) * np.sign(steps[:-1]) < 0) & (np.abs(steps[1:]) > REVERSAL_DEG)
    moved = np.abs(np.diff(readings[:end + 1, :5], axis=0)).sum(1)
    tip = np.array([kinematics.pincer_tip(dict(zip(JOINTS, q))) for q in readings])
    out_r = np.hypot(tip[:, 0], tip[:, 1])
    return {"close_s": g / fps,
            "pan_deg": float(abs(commands[g, pan] - commands[0, pan])),
            "roll_deg": float(abs(commands[g, roll] - commands[0, roll])),
            "pan_step_deg": float(np.abs(steps[:, pan]).max()) if len(steps) else 0.0,
            "reversals": float(turned.sum() / max(1, len(steps)) * 10),
            "speed_deg": float(np.percentile(moved, 90)) if len(moved) else 0.0,
            "lift_up_mm": float((tip[end, 2] - tip[g, 2]) * 1000),
            "lift_out_mm": float((out_r[end] - out_r[g]) * 1000)}


# {metric: the most a sound attempt has}. grip_travel_pts: all the gripper's commanded movement (one close from 27 is 23-31 on
# the 16 picks; 195 in 2.6 s on 2026-12-22, 2700-2980 in 16 s on 2026-12-26). The rest are turns back a second.
SCREEN = {"grip_travel_pts": 80.0, "grip_reversals_s": 1.0, "arm_reversals_s": 3.0}
GRIP_REVERSAL_PTS = 0.5


def screen(commands, fps=FPS):
    """{metric: value} for SCREEN over an attempt's commands (steps x config.JOINTS)."""
    steps = np.diff(np.asarray(commands, float), axis=0)
    seconds = max(len(steps), 1) / fps

    def turns(d, least):                    # sign changes between moves over `least`, a pause between them or not
        d = np.sign(d[np.abs(d) > least])
        return int((d[1:] * d[:-1] < 0).sum())
    return {"grip_travel_pts": float(np.abs(steps[:, 5]).sum()),
            "grip_reversals_s": turns(steps[:, 5], GRIP_REVERSAL_PTS) / seconds,
            "arm_reversals_s": max(turns(steps[:, j], REVERSAL_DEG) for j in range(5)) / seconds}


def erratic(commands, fps=FPS):
    """The SCREEN metrics an attempt is over, with their values: {} for a sound one."""
    return {k: v for k, v in screen(commands, fps).items() if v > SCREEN[k]}


def heldout(repo_id, path=None):
    """The dataset's held-out episodes in data/eval_split.json (none if it has no entry)."""
    path = path or EVAL_SPLIT
    if not Path(path).exists():
        return set()
    return set(json.loads(Path(path).read_text()).get("heldout", {}).get(repo_id, []))


def dataset_root(repo_id):
    from mahjong.quality import dataset_root as root
    return root(repo_id)


def dataset_episodes(repo_id, root=None, skip=()):
    """[(episode index, readings, commands)] from a LeRobot dataset's local copy (observation.state_raw, action_raw)."""
    import pandas as pd
    root = Path(root) if root else dataset_root(repo_id)
    files = sorted(glob.glob(str(root / "data" / "*" / "*.parquet")))
    if not files:
        raise SystemExit(f"{repo_id}: no local copy at {root}")
    d = pd.concat([pd.read_parquet(f, columns=["observation.state_raw", "action_raw", "episode_index"]) for f in files])
    return [(int(i), np.stack(e["observation.state_raw"].values), np.stack(e["action_raw"].values))
            for i, e in d.groupby("episode_index") if int(i) not in skip]


def joints_episodes(path):
    """[(copy, readings, commands)] from evaluate.py --log-joints' joints.npz: each copy's whole episodes."""
    z = np.load(path, allow_pickle=True)
    reading, command, start = z["reading"], z["command"], z["episode_start"].astype(bool)
    out = []
    for k in range(reading.shape[1]):
        edges = list(np.nonzero(start[:, k])[0]) + [reading.shape[0]]
        for a, b in zip(edges[:-1], edges[1:]):
            if b - a > 2 and b < reading.shape[0]:          # the last, cut off by the run's end, left out
                out.append((k, reading[a:b, k], command[a:b, k]))
    return out


def session_episodes(folder):
    """{who drove: [(attempt, readings, commands)]} from a session's attempts (act_trace.npz: state, action): "student"
    where the attempt has a student.json, else "policy" (a paired session has both). One a person took over is left
    out: the rows after takeover_step are theirs."""
    out = {}
    for f in sorted(Path(folder).glob("*/act_trace.npz")):
        z = np.load(f, allow_pickle=True)
        if "takeover_step" in z.files and int(z["takeover_step"]) >= 0:
            print(f"{f.parent.name}: a person took over, left out")
            continue
        who = "student" if (f.parent / "student.json").exists() else "policy"
        out.setdefault(who, []).append((f.parent.name, z["state"], z["action"]))
    return out


def episodes_of(source):
    """[(kind, episodes)]: one group, or one per driver for a session folder."""
    p = Path(source)
    if p.suffix == ".npz":
        return [("twin", joints_episodes(p))]
    if p.is_dir():
        return list(session_episodes(p).items())
    return [("demos", dataset_episodes(source, skip=heldout(source)))]


def summary(rows):
    """{metric: [p10, p50, p90]} over the episodes' measures, and how many."""
    rows = [r for r in rows if r]
    return {"episodes": len(rows),
            **{m: [round(float(np.percentile([r[m] for r in rows], q)), 2) for q in (10, 50, 90)] for m in METRICS}} \
        if rows else {"episodes": 0}


def outside(ref, measured):
    """The metrics whose median sits outside the reference's p10-p90."""
    return [m for m in METRICS if measured.get(m) and not ref[m][0] <= measured[m][1] <= ref[m][2]]


def build(repo_id, out=REF):
    rows = [measure(r, c) for _, r, c in dataset_episodes(repo_id, skip=heldout(repo_id))]
    ref = {"dataset": repo_id, "heldout_left_out": sorted(heldout(repo_id)), "lift_s": LIFT_S,
           "reversal_deg": REVERSAL_DEG, **summary(rows)}
    Path(out).write_text(json.dumps(ref, indent=1) + "\n")
    print(f"{out}: {ref['episodes']} episodes of {repo_id}")
    return ref


def compare(sources, ref_path=REF):
    ref = json.loads(Path(ref_path).read_text())
    print(f"{'':34s}" + "".join(f"{m:>13s}" for m in METRICS))
    print(f"{'demos p10-p90 (' + ref['dataset'].split('/')[-1] + ')':34s}"
          + "".join(f"{str(ref[m][0]) + '-' + str(ref[m][2]):>13s}" for m in METRICS))
    verdicts = {}
    for s, kind, eps in ((s, kind, eps) for s in sources for kind, eps in episodes_of(s)):
        got = summary([measure(r, c) for _, r, c in eps])
        name = f"{Path(s).parent.name if kind == 'twin' else Path(s).name} ({kind}, {got['episodes']})"
        if not got["episodes"]:
            print(f"{name[:34]:34s} no episode closed")
            continue
        print(f"{name[:34]:34s}" + "".join(f"{got[m][1]:>13}" for m in METRICS))
        if kind != "demos":
            verdicts[s if kind == "twin" else f"{s} ({kind})"] = out = outside(ref, got)
            print(f"{'':34s}outside the demos' p10-p90: {', '.join(out) or 'none'}")
    return verdicts


def report_screen(sources):
    for source in sources:
        for kind, episodes in episodes_of(source):
            bad = [(name, erratic(c)) for name, _, c in episodes]
            flagged = [(n, b) for n, b in bad if b]
            print(f"{source} ({kind}): {len(flagged)} of {len(bad)} erratic")
            for name, b in flagged[:5]:
                print(f"  {name}: " + ", ".join(f"{k} {v:.1f} (at most {SCREEN[k]:g})" for k, v in b.items()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write sim_twin/assets/demo_ref.json from a dataset's training episodes")
    b.add_argument("--dataset", default="Yewy/mahjong_facedown_fwd")
    c = sub.add_parser("compare", help="measure sources against demo_ref.json")
    c.add_argument("sources", nargs="+", help="dataset repo ids, joints.npz files or session folders")
    e = sub.add_parser("screen", help="each attempt of the sources: erratic or not, by its whole trace, the gripper included")
    e.add_argument("sources", nargs="+", help="dataset repo ids, joints.npz files or session folders")
    args = p.parse_args(argv)
    if args.cmd == "build":
        build(args.dataset)
    elif args.cmd == "screen":
        report_screen(args.sources)
    else:
        compare(args.sources)


if __name__ == "__main__":
    main()
