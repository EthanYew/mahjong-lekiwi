"""How the real arm's readings answer its commands, step by step: a deadband per joint, fitted to v13's real traces.

    python -m sim_twin.servo fit [--sessions DIR]      # lerobot env; writes assets/servo.json

Why: in step 5 the twin's arm moved at once with v13's first small commands, where the real readings stay still. v13 saw
itself turning, planned to turn further, and the drift fed on itself (docs/sim_twin_step5_findings.md). The real servos
are P-only with a deadband: a joint moves only once its command is past the band from its reading (~1 degree on the
pan, wrist flex and roll, ~3.5 on the elbow, 2026-12-04), and then stops at the band's edge. Lift and elbow hold
against gravity, so their band leans one way: that is the "sag" the twin added on top of every command before, which
double-counted it at the anchor (a measured pose, so already sagged).

The model, per joint and per 30 Hz step, from reading r and command c:
    e = (c + lean) - r;  if |e| > band: r += rate * (e - sign(e) * band)
so the reading stays put inside the band and otherwise closes `rate` of the way to the band's edge. The gripper isn't
modelled (the twin keeps its own servo: its squeeze on a tile is what holds it).

Fitted on 20261129_100338_bench (daylight), checked on 20261118_221723_bench (evening): each attempt from its first
reading, driven by its logged commands, against its logged readings. A grid search per joint, the joints being
independent here.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mahjong import config  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
SERVO_JSON = ASSETS / "servo.json"
FIT_ON, CHECK_ON = "20261129_100338_bench", "20261118_221723_bench"
POLICY = "pickup_mat_cl_v13"
JOINTS = list(config.ARM_JOINTS)
LEANS = ("shoulder_lift", "elbow_flex")         # the joints holding against gravity
BANDS = np.round(np.arange(0.0, 4.01, 0.1), 2)
LEAN_GRID = np.round(np.arange(-4.0, 4.01, 0.25), 2)
RATES = (0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)


class Servo:
    """The arm's readings for a stream of commands. params: {joint: {band, lean, rate}} (degrees, fraction per step)."""

    def __init__(self, params, reading):
        self.params = params
        self.reading = {j: float(v) for j, v in reading.items()}

    def step(self, command):
        """One 30 Hz step toward command (a lerobot pose); returns the reading after it (joints not modelled read
        their command)."""
        out = {}
        for j, c in command.items():
            p = self.params.get(j)
            if p is None:
                out[j] = float(c)
                continue
            r = self.reading.get(j, float(c))
            e = float(c) + p["lean"] - r
            if abs(e) > p["band"]:
                r += p["rate"] * (e - np.sign(e) * p["band"])
            out[j] = r
        self.reading = out
        return dict(out)


def simulate(commands, first, band, lean, rate):
    """Readings (steps x n) for each of n attempts and every grid point at once. commands: (steps, n) with NaN past an
    attempt's end; first: (n,). band, lean, rate: (g,) arrays. Returns (steps, g, n): the reading before each command."""
    steps, n = commands.shape
    r = np.broadcast_to(first, (len(band), n)).astype(float).copy()
    b, lean, rate = band[:, None], lean[:, None], rate[:, None]
    out = np.empty((steps, len(band), n))
    for k in range(steps):
        out[k] = r
        c = commands[k]
        e = np.where(np.isnan(c), 0.0, c + lean - r)
        move = np.abs(e) > b
        r = r + np.where(move, rate * (e - np.sign(e) * b), 0.0)
    return out


def traces(session_dir, policy=POLICY):
    """[(state, action)] of every policy attempt in a session (both steps x 6, lerobot degrees)."""
    out = []
    for line in (session_dir / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        path = session_dir / e.get("attempt_dir", "") / "act_trace.npz"
        if e.get("type") == "attempt" and e.get("policy") == policy and path.exists():
            t = np.load(path)
            out.append((t["state"].astype(float), t["action"].astype(float)))
    return out


def stacked(rows, joint):
    """(commands (steps, n) NaN-padded, readings (steps, n) NaN-padded, first readings (n,)) for one joint."""
    j = config.JOINTS.index(joint)
    steps = max(len(s) for s, _ in rows)
    cmd = np.full((steps, len(rows)), np.nan)
    read = np.full((steps, len(rows)), np.nan)
    for i, (s, a) in enumerate(rows):
        cmd[: len(a), i], read[: len(s), i] = a[:, j], s[:, j]
    return cmd, read, read[0].copy()


def error(sim, read):
    """Mean |model - real| per grid point over every step after the first (deg)."""
    return np.nanmean(np.abs(sim[1:] - read[1:, None, :]), axis=(0, 2))


def first_moves(readings, threshold=0.3):
    """The step each attempt's reading first moves past threshold from where it started (or its length)."""
    out = []
    for col in readings.T:
        col = col[~np.isnan(col)]
        moved = np.abs(col - col[0]) > threshold
        out.append(int(np.argmax(moved)) if moved.any() else len(col))
    return out


def fit_joint(rows, joint):
    cmd, read, first = stacked(rows, joint)
    leans = LEAN_GRID if joint in LEANS else np.array([0.0])
    grid = np.array([(b, lean, r) for b in BANDS for lean in leans for r in RATES])
    errs = error(simulate(cmd, first, grid[:, 0], grid[:, 1], grid[:, 2]), read)
    b, lean, r = grid[int(np.argmin(errs))]
    return {"band": float(b), "lean": float(lean), "rate": float(r)}, float(errs.min())


def baselines(rows, joint, sag=0.0, follow=0.3, lag=6):
    """Mean |model - real| for the probe's two stand-ins: `follow` (0.3 of the way to command plus sag each step, as
    the twin's arm did) and `lag6` (the same, on the command of 6 steps before)."""
    cmd, read, first = stacked(rows, joint)
    out = {}
    for name, delay in (("follow", 0), ("lag6", lag)):
        r, sim = first.copy(), np.empty_like(read)
        for k in range(len(cmd)):
            sim[k] = r
            c = cmd[k - delay] if k >= delay else np.full_like(r, np.nan)
            r = np.where(np.isnan(c), r, r + follow * (c + sag - r))
        out[name] = float(np.nanmean(np.abs(sim[1:] - read[1:])))
    return out


def check(rows, params, joint, sag=0.0):
    """{model error, baselines, first steps the readings move: real against the model} on held-out attempts."""
    cmd, read, first = stacked(rows, joint)
    p = params[joint]
    sim = simulate(cmd, first, np.array([p["band"]]), np.array([p["lean"]]), np.array([p["rate"]]))[:, 0, :]
    sim[np.isnan(read)] = np.nan
    return {"servo": float(np.nanmean(np.abs(sim[1:] - read[1:]))), **baselines(rows, joint, sag),
            "first_move_real": float(np.median(first_moves(read))), "first_move_servo": float(np.median(first_moves(sim)))}


def measured_sag(rows, joint):
    """What the reading sits past the command a step earlier, median over the session (twin.sag's measure): the sag the
    step-5 twin added, and so what the `follow` and `lag6` stand-ins are given."""
    j = config.JOINTS.index(joint)
    return float(np.median(np.concatenate([s[1:, j] - a[:-1, j] for s, a in rows])))


def fit(sessions, fit_on=FIT_ON, check_on=CHECK_ON):
    train, held = traces(sessions / fit_on), traces(sessions / check_on)
    params, report = {}, {}
    for joint in JOINTS:
        params[joint], err = fit_joint(train, joint)
        sag = measured_sag(train, joint) if joint in LEANS else 0.0
        report[joint] = {"fit_error_deg": round(err, 3),
                         **{k: round(v, 3) for k, v in check(held, params, joint, sag).items()}}
    return params, report


def load(path=SERVO_JSON):
    return json.loads(Path(path).read_text())["params"]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=["fit"])
    p.add_argument("--sessions", type=Path, default=Path.home() / "Projects/mahjong-lekiwi/sessions",
                   help="the main checkout's sessions/ (default %(default)s)")
    args = p.parse_args()
    params, report = fit(args.sessions)
    print(f"Fitted on {FIT_ON}, checked on {CHECK_ON} (mean |model - real| per step, degrees; the step a reading "
          f"first moves 0.3 degrees, median)")
    for j in JOINTS:
        q, r = params[j], report[j]
        print(f"  {j:14} band {q['band']:.1f} lean {q['lean']:+.2f} rate {q['rate']:.2f}  |  held out: servo "
              f"{r['servo']:.2f}, follow {r['follow']:.2f}, lag6 {r['lag6']:.2f}; first move real "
              f"{r['first_move_real']:.0f}, servo {r['first_move_servo']:.0f}")
    SERVO_JSON.write_text(json.dumps({"params": params, "check": report, "fit_on": FIT_ON, "check_on": CHECK_ON,
                                      "note": "sim_twin/servo.py fit: the real arm's readings for its commands"},
                                     indent=1) + "\n")
    print(f"wrote {SERVO_JSON}")


if __name__ == "__main__":
    main()
