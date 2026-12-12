"""Step 3 of docs/sim_rl_pickup.md: the sim-trained student on real wrist frames, open loop. No arm moves.

    python -m sim_twin.rl.real_frames prepare OUT [--sessions S ...] [--sessions-dir D]   # repo env: the inputs
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_frames act OUT --checkpoint MODEL.pt   # Isaac's env, no sim
    python -m sim_twin.rl.real_frames report OUT                              # repo env: the tables and a picture sheet

Each sample is one step of a real attempt at the bench, up to the step its own policy (v13 or v17) commanded the jaws
shut. The student gets what it would have had there, built as the sim builds it (`kin.joint_inputs`): the frame and the
one before it (640 x 480 shrunk to 128 x 96, RGB, 0-1), the readings, the hover's readings (the gripper's at the
policy's hover opening, as the sim's anchor has it), the command before the step, the tip's height over the grasp point as the bench measures it (`kinematics.tip_clearance`), and as its last
action the bench's last command change in action units (clipped to ±1, the most an action moves a command).
Only bench sessions, and only attempts the policy drove to its close: one a person took over is left out. What it would do next is read as the tip's move over one step
(FK of the command, the bench's) and compared with:
- the student on the same frames 20% darker and 20% brighter, inside the exposure it trained under (0.7-1.3): how much
  its answer moves for nothing that matters;
- the student on another attempt's frames at the same point of that attempt's descent, everything else unchanged: if
  that moves its answer no more than the brightness does, the picture isn't telling it about this tile;
- the student on a flat grey picture (the sim's background grey), everything else unchanged: what it does seeing
  nothing.
- what the attempt's own policy did there, for reference only. It drove the arm, so every input but the picture is its
  trajectory, and the two command differently: in sim the student commands well ahead of the slow servo model (its
  last actions there spread 0.3-0.7 of a step), where ACT's commands sit near the readings. A gap to it says little.
Open loop can't say where the student would close: each of its narrowing steps lands on the other policy's opening.

First run (2026-12-12, `sessions/20261212_145051_simrl_realframes`): the picture steers it (another attempt's frames
move its answer 3-7 times as much as the brightness does; on a flat grey picture it goes up in every attempt at the
hover, on the real frames down in 109 of 112), and the open-loop numbers can't say more. The next piece is paired.py's: the student's own camera rendered at each real moment, so the same
student can be run on the real and the sim picture of one state (sim_twin/rl/README.md).

A diagnostic, as the spec says: a moment or a spot far off says where to look; it blocks nothing.

The sessions are face-down bench sessions on even-hand14: paired.py's two, bright daylight (2026-11-29) and the
ceiling light (2026-11-20). They're from before the 2026-12-10 remount, the only face-down ones the bench has: every
session after it laid tiles face up, which the student never saw. So:
- each session's tip height is over the table config had at the session's own commit (3.5 mm higher than now), as the
  bench measured it then; training drew the bench's table ±5 mm;
- the tiles sat 40-75 mm farther from the arm than the twin's even-hand14 spots (FK of the hovers' readings), inside
  the training starts' reach (a fifth of them are at x >= 0.22 m) but not where the evaluation's spots are;
- the joint offsets were the pre-remount fit, within 0.7 deg of the one trained around.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong import config, kinematics  # noqa: E402

FACE_DOWN = ("20261129_100338_bench", "20261120_181225_bench")
FACE_UP_AFTER_REMOUNT = ("20261210_123822_bench", "20261211_093609_bench", "20261211_094157_bench")  # the face-up branch's
SIZE = (128, 96)                    # width, height: the student's picture (camera_env_cfg.POLICY_SIZE)
BRIGHTNESS = (0.8, 1.2)
GREY = 90                           # the flat picture: camera_env_cfg's background, 0.35 of white
PHASES = {"hover": (0.0, 0.1), "descent": (0.45, 0.55), "preclose": (0.85, 1.0)}   # shares of the way to the close
# rows of the student's input, as the sim lays them out (camera_env_cfg.ProprioceptionCfg): joint_inputs, last_action
PROPRIO = 6 * 3 + 1 + 6


# --- inputs (repo env) -------------------------------------------------------------------------------------------

def sessions_dir():
    """The main checkout's sessions/ (per-checkout, gitignored: hardware runs are made from the main checkout)."""
    import subprocess
    common = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--path-format=absolute",
                             "--git-common-dir"], capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent / "sessions"


def hover_opening(policy):
    """The gripper opening a policy hovers at (data/policies.json), or None."""
    entry = json.loads(config.POLICIES.read_text())["policies"].get(policy or "", {})
    return entry.get("hover", {}).get("gripper")


def picture(frame_bgr):
    """One recorded wrist frame (BGR, as cv2 reads it) as the student's picture: SIZE, RGB, uint8."""
    import cv2
    small = cv2.resize(frame_bgr, SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def step_vector():
    from sim_twin.rl import kin
    return np.asarray(kin.STEP, dtype=np.float32)


def commands_before(state, command):
    """The command before each step's decision: the bench's previous command, and at step 0 the start's reading, as
    the sim's command starts there (mdp.ServoJointAction.reset). The bench's own was the hover command, which the trace
    doesn't keep: step 0's command input and step 1's last action are the sim's convention, not the bench's."""
    return np.concatenate([state[:1], command[:-1]]).astype(np.float32)


def last_actions(state, command):
    """Each step's last action as the student would see it: the command change before that step, in action units
    (an action of 1 moves a command one STEP). Zero at the first step, as after a reset."""
    before = commands_before(state, command)
    out = np.zeros_like(before)
    out[1:] = (before[1:] - before[:-1]) / step_vector()
    return np.clip(out, -1.0, 1.0)


def table_plane(commit):
    """(z0, slope x, slope y) of config's table at a commit (a session's own; '-dirty' ignored), or now's."""
    import re
    import subprocess
    now = (config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y)
    if not commit:
        return now
    text = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "show",
                           f"{commit.removesuffix('-dirty')}:mahjong/config.py"], capture_output=True, text=True).stdout
    m = re.search(r"^TABLE_Z0, TABLE_SLOPE_X, TABLE_SLOPE_Y = (\S+), (\S+), (\S+)", text, re.M)
    if not m:
        print(f"  no table plane at {commit}: config's now")
        return now
    return tuple(float(v) for v in m.groups())


def clearances(state, plane=None):
    """The tip's height over the grasp point at each step's readings, as the bench measures it (m), over `plane`
    (config's table now if None: kinematics.tip_clearance)."""
    z0, sx, sy = plane or (config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y)
    out = []
    for s in state:
        x, y, z = kinematics.pincer_tip(dict(zip(config.JOINTS, s.tolist(), strict=True)))
        out.append(z - (z0 + sx * x + sy * y) - config.GRASP_POINT_ABOVE_TABLE_M)
    return np.array(out, dtype=np.float32)


def proprioception(state, command, anchor, plane=None):
    """The student's 25 joint inputs at every step of an attempt (rows: steps)."""
    import torch

    from sim_twin.rl import kin
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
    joints = kin.joint_inputs(t(state), t(anchor).expand(len(state), 6), t(commands_before(state, command)),
                              t(clearances(state, plane))).numpy()
    return np.concatenate([joints, last_actions(state, command)], 1).astype(np.float32)


def close_step(command):
    """The first step its policy commanded the jaws shut (kinematics.grasp_frame), or None."""
    return kinematics.grasp_frame(command)


def prepare(out, sessions, root=None):
    import cv2
    root = Path(root) if root else sessions_dir()
    rows, planes = [], {}
    for name in sessions:
        sdir = root / name
        events = [json.loads(line) for line in open(sdir / "events.jsonl")]
        if events[0].get("kind") != "bench":
            print(f"{name}: not a bench session ({events[0].get('kind')}), left out")
            continue
        commit = None
        for e in events:
            if e.get("type") in ("session_start", "session_reopened"):
                commit = e.get("commit")         # the code in force from here on: a reopening may have moved the table
                continue
            if e.get("type") != "attempt":
                continue
            plane = planes.setdefault(commit, table_plane(commit))
            adir = sdir / e["attempt_dir"]
            if not (adir / "act_trace.npz").exists() or not (adir / "wrist.mp4").exists():
                continue
            tr = np.load(adir / "act_trace.npz")
            if "takeover_step" in tr.files and int(tr["takeover_step"]) >= 0:
                print(f"{name}/{e['attempt_dir']}: a person took over at step {int(tr['takeover_step'])}, left out")
                continue
            state, command, anchor = tr["state"], tr["action"].astype(np.float32), tr["anchor"].astype(np.float32)
            opening = hover_opening(e.get("policy"))
            if opening is not None:
                anchor = anchor.copy()
                anchor[config.GRIPPER] = opening   # the sim's anchor holds the hover opening commanded, not a reading
            k = close_step(command)
            if k is None or k < 10:
                print(f"{name}/{e['attempt_dir']}: no close (or one at once), left out")
                continue
            cap, frames = cv2.VideoCapture(str(adir / "wrist.mp4")), []
            while len(frames) <= k:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(picture(frame))
            if len(frames) <= k:
                print(f"{name}/{e['attempt_dir']}: {len(frames)} frames for a close at {k}, left out")
                continue
            key = f"{name}/{e['attempt_dir']}"
            np.savez_compressed(out / f"{name}__{e['attempt_dir']}.npz", frames=np.stack(frames[:k + 1]),
                                proprio=proprioception(state[:k + 1], command[:k + 1], anchor, plane),
                                plane=np.asarray(plane),
                                state=state[:k + 1], command=command[:k + 1], before=commands_before(state, command)[:k + 1])
            rows.append({"key": key, "file": f"{name}__{e['attempt_dir']}.npz", "session": name, "spot": e.get("spot"),
                         "policy": e.get("policy"), "picked": bool(e.get("success")), "close_step": int(k),
                         "layout": e.get("layout")})
    (out / "samples.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} attempts from {len(sessions)} sessions -> {out}")


# --- the student (Isaac's env: rsl_rl and torch, no simulator) --------------------------------------------------

def load_student(checkpoint):
    """The distilled student from a checkpoint, as agents.StudentDistillationCfg builds it."""
    import torch
    from rsl_rl.models import CNNModel
    from tensordict import TensorDict
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    probe = TensorDict({"wrist_rgb": torch.zeros(1, 6, SIZE[1], SIZE[0]), "proprioception": torch.zeros(1, PROPRIO)},
                       batch_size=[1])
    model = CNNModel(probe, {"student": ["wrist_rgb", "proprioception"]}, "student", 6, hidden_dims=[256, 128],
                     activation="elu", obs_normalization=True,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.05, "std_type": "log"},
                     cnn_cfg={"output_channels": [16, 32, 32], "kernel_size": [5, 3, 3], "stride": [2, 2, 2],
                              "activation": "elu"})
    model.load_state_dict(ck["student_state_dict"], strict=True)
    return model.eval()


def stacked(frames, idx=None):
    """Each step's picture with the one before it, oldest first (the sim's history of 2; a reset repeats the first),
    channel-first floats 0-1: steps x 6 x H x W. idx: the frames to take (default all, in order); each is paired
    with its own frame before it, so the history is always one real step."""
    idx = np.arange(len(frames)) if idx is None else np.asarray(idx)
    f = frames.astype(np.float32) / 255.0
    return np.concatenate([f[np.maximum(idx - 1, 0)], f[idx]], -1).transpose(0, 3, 1, 2)


def matched(frames, n):
    """Indices of another attempt's frames at the same shares of its way to the close, for n steps."""
    return np.round(np.linspace(0, len(frames) - 1, n)).astype(int)


def act(out, checkpoint, batch=256):
    import torch
    from tensordict import TensorDict
    model = load_student(checkpoint)
    rows = json.loads((out / "samples.json").read_text())
    data = {r["key"]: np.load(out / r["file"]) for r in rows}

    def run(pictures, proprio):
        acts = []
        with torch.no_grad():
            for i in range(0, len(proprio), batch):
                obs = TensorDict({"wrist_rgb": torch.as_tensor(pictures[i:i + batch]),
                                  "proprioception": torch.as_tensor(proprio[i:i + batch])},
                                 batch_size=[len(proprio[i:i + batch])])
                acts.append(model(obs).numpy())
        return np.concatenate(acts)

    for i, r in enumerate(rows):
        d = data[r["key"]]
        frames, proprio = d["frames"], d["proprio"]
        # the next attempt in the list at another spot (paired.py's "other spot"), its frames matched by progress
        other = next((o for o in rows[i + 1:] + rows[:i] if o["spot"] != r["spot"]), None)
        pictures = stacked(frames)
        result = {"real": run(pictures, proprio)}
        for b in BRIGHTNESS:
            result[f"bright_{b}"] = run(np.clip(pictures * b, 0, 1), proprio)   # exposure on 0-1, as the sim's
        if other is not None:
            theirs = data[other["key"]]["frames"]
            result["other"] = run(stacked(theirs, matched(theirs, len(frames))), proprio)
        result["grey"] = run(stacked(np.full_like(frames, GREY)), proprio)
        np.savez(out / f"act__{r['file']}", **result)
        print(f"{r['key']}: {len(frames)} steps")
    (out / "act.json").write_text(json.dumps({"checkpoint": str(Path(checkpoint).resolve())}, indent=1) + "\n")


# --- report (repo env) -----------------------------------------------------------------------------------------

def tip(cmd):
    return kinematics.pincer_tip(dict(zip(config.JOINTS, [float(v) for v in cmd], strict=True)))


def commanded(before, action):
    """The command an action makes from the one before (clipped to the limits; the table floor left out)."""
    from sim_twin.rl import kin
    lo = np.array([kin.COMMAND_LIMITS[j][0] for j in config.JOINTS])
    hi = np.array([kin.COMMAND_LIMITS[j][1] for j in config.JOINTS])
    return np.clip(before + np.clip(action, -1, 1) * step_vector(), lo, hi)


def tip_moves(before, after):
    """The tip's move from each command to the next (mm, steps x 3)."""
    return np.array([(tip(a) - tip(b)) * 1000 for b, a in zip(before, after, strict=True)])


def attempt_table(d, acts):
    """Per step: the tip's move (mm) by the student on each picture, and by the attempt's own policy."""
    before = d["before"]
    moves = {k: tip_moves(before, commanded(before, a)) for k, a in acts.items()}
    moves["policy"] = tip_moves(before, d["command"])
    return moves


def phase_rows(rows, out):
    by_phase = {p: [] for p in PHASES}
    for r in rows:
        d = np.load(out / r["file"])
        acts = dict(np.load(out / f"act__{r['file']}"))
        m = attempt_table(d, acts)
        n = len(d["before"])
        clear = clearances(d["state"], tuple(d["plane"])) * 1000
        for p, (a, b) in PHASES.items():
            sl = slice(int(a * (n - 1)), max(int(b * (n - 1)), int(a * (n - 1)) + 1))
            real = m["real"][sl]
            jitter = np.mean([np.linalg.norm(m[f"bright_{x}"][sl] - real, axis=1) for x in BRIGHTNESS], 0)
            other = np.linalg.norm(m["other"][sl] - real, axis=1) if "other" in m else np.full(len(real), np.nan)
            by_phase[p].append({"spot": r["spot"], "picked": r["picked"],
                                "down": float(np.median(real[:, 2])), "policy_down": float(np.median(m["policy"][sl][:, 2])),
                                "grey_down": float(np.median(m["grey"][sl][:, 2])) if "grey" in m else float("nan"),
                                "went_down": bool(np.median(real[:, 2]) < 0),
                                "grey_went_down": bool("grey" in m and np.median(m["grey"][sl][:, 2]) < 0),
                                "to_policy": float(np.median(np.linalg.norm(real - m["policy"][sl], axis=1))),
                                "jitter": float(np.median(jitter)), "other": float(np.median(other)),
                                "height": float(np.median(clear[sl]))})
    return by_phase


def report(out):
    rows = json.loads((out / "samples.json").read_text())
    by_phase = phase_rows(rows, out)
    med = lambda xs: float(np.nanmedian(xs)) if len(xs) else float("nan")  # noqa: E731
    print(f"{len(rows)} attempts. mm a step, medians over attempts of each attempt's median in the phase.\n")
    print(f"{'phase':9s} {'height':>6s} {'down':>6s} {'grey':>6s} {'policy':>7s} {'gap':>6s} {'bright':>7s} {'other':>6s}"
          f"  other/bright  goes down: real, grey")
    summary = {}
    for p, xs in by_phase.items():
        s = {k: med([x[k] for x in xs]) for k in ("height", "down", "grey_down", "policy_down", "to_policy", "jitter",
                                                    "other")}
        s["went_down"] = sum(x["went_down"] for x in xs)
        s["grey_went_down"] = sum(x["grey_went_down"] for x in xs)
        summary[p] = s
        print(f"{p:9s} {s['height']:6.1f} {s['down']:6.2f} {s['grey_down']:6.2f} {s['policy_down']:7.2f} "
              f"{s['to_policy']:6.2f} {s['jitter']:7.2f} {s['other']:6.2f}  {s['other'] / max(s['jitter'], 1e-6):12.1f}"
              f"  {s['went_down']}/{len(xs)}, {s['grey_went_down']}/{len(xs)}")
    print("\nheight: the tip over the grasp point (bench measure); down: the student's vertical move (negative = down);"
          "\ngrey: the same on a flat grey picture; policy: the attempt's own (reference only: it drove); gap: student to policy;"
          "\nbright: student, 20% darker/brighter frames; other: student on another attempt's frames."
          "\nother/bright well over 1: the picture is steering it.")
    (out / "report.json").write_text(json.dumps({"phases": summary, "by_phase": by_phase}, indent=1) + "\n")
    sheet(rows, out)


def sheet(rows, out, per=6):
    """The student's own picture at the three moments for a few attempts, enlarged: what it saw."""
    import cv2
    tiles = []
    for r in rows[:: max(1, len(rows) // per)][:per]:
        f = np.load(out / r["file"])["frames"]
        n = len(f)
        cells = [cv2.resize(cv2.cvtColor(f[min(int(a * (n - 1)), n - 1)], cv2.COLOR_RGB2BGR), (256, 192),
                            interpolation=cv2.INTER_NEAREST) for a, _ in PHASES.values()]
        row = np.concatenate(cells, 1)
        cv2.putText(row, f"{r['spot']} {'pick' if r['picked'] else 'miss'}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
        tiles.append(row)
    if tiles:
        cv2.imwrite(str(out / "sheet.png"), np.concatenate(tiles, 0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("prepare", "act", "report"))
    p.add_argument("out")
    p.add_argument("--sessions", nargs="+", default=list(FACE_DOWN))
    p.add_argument("--sessions-dir", help="where the sessions are (default: the main checkout's sessions/)")
    p.add_argument("--checkpoint")
    a = p.parse_args()
    out = Path(a.out)
    if a.what == "prepare":
        out.mkdir(parents=True, exist_ok=True)
        prepare(out, a.sessions, a.sessions_dir)
    elif a.what == "act":
        if not a.checkpoint:
            p.error("act needs --checkpoint")
        act(out, a.checkpoint)
    else:
        report(out)


if __name__ == "__main__":
    main()
