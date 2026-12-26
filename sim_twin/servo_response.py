"""How the arm's motors answer their commands, measured: a fit to a scripts/response_test.py session.

    python -m sim_twin.servo_response SESSION      # the repo's env; writes assets/servo_measured.json

Per motor, from reading r and the command c sent `delay` seconds ago:
    e = c + lean - r;  if |e| > band: r moves toward the band's edge at `rate` (1/s) of what's left, at most `top` a second
In readings' units (degrees, gripper percent). servo.py's older fit has no dead time of its own and no gripper: it came from
v13's traces, which log one reading a step.

Fitted on each move's first go and checked on its second. The lift and elbow are fitted together over the three places the test
goes to, from four starts: their lean and their dead time stand in for each other, and one start settled wrong.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mahjong import config

ASSET = Path(__file__).resolve().parent / "assets" / "servo_measured.json"
PARAMS = ("delay", "band", "lean", "rate", "top")
LEANS = ("shoulder_lift", "elbow_flex")
DT, NO_TOP = 0.005, 1e4


def table(path=ASSET):
    """{param: [config.JOINTS' values]}"""
    motors = json.loads(path.read_text())["motors"]
    return {k: [motors[j][k] for j in config.JOINTS] for k in PARAMS}


def simulate(t_command, command, start, seconds, p):
    """(times, readings) of one motor from `start`, its command held between sends. p: PARAMS' values."""
    delay, band, lean, rate, top = p
    t = np.arange(0, seconds, DT)
    acting = command[np.clip(np.searchsorted(t_command, t - delay, side="right") - 1, 0, len(command) - 1)] + lean
    share, most, r, out = 1 - np.exp(-rate * DT), top * DT, float(start), np.empty(len(t))
    for i, c in enumerate(acting):
        gap = max(abs(c - r) - band, 0.0) * np.sign(c - r)
        r += min(max(share * gap, -most), most)
        out[i] = r
    return t, out


def errors(moves, p):
    out = []
    for tc, c, tr, r in moves:
        t, s = simulate(tc, c, r[0], tr[-1] + 0.02, p)
        out.append(np.interp(tr, t, s) - r)
    return np.concatenate(out)


def load(session, joint, rep):
    """That motor's own moves in the session: [(t_command, command, t_reading, reading)]."""
    k, out = config.JOINTS.index(joint), []
    for line in (session / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        part = "jaws" if joint == "gripper" else "joints"
        if e["type"] == "response" and e["part"] == part and e["rep"] == rep and e.get("joint", joint) == joint:
            with np.load(session / e["file"]) as z:
                out.append((z["t_command"], z["commands"][:, k], z["t_reading"], z["readings"][:, k]))
    return out


def fit(moves, joint):
    from scipy.optimize import minimize
    lean = joint in LEANS
    starts = ([(5, b, v, 1.5, None) for v in (-1, 1, 2, 3.5) for b in (1, 2.5)] if lean
              else [(d, 0.8, 0, r, 1.0) for d in (2, 5) for r in (0.8, 2.5)])

    def params(q):
        return abs(q[0]) / 100, abs(q[1]), q[2], abs(q[3]) * 10, NO_TOP if lean else abs(q[4]) * 100
    best = min((minimize(lambda q: np.sqrt(np.mean(errors(moves, params(q)) ** 2)), [v for v in s if v is not None],
                         method="Nelder-Mead", options={"maxiter": 220, "xatol": 0.01, "fatol": 1e-4}) for s in starts),
               key=lambda r: r.fun)
    return params(best.x)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    session = parser.parse_args().session
    motors = {}
    for j in config.JOINTS:
        p = fit(load(session, j, 0), j)
        off = np.abs(errors(load(session, j, 1), p))
        motors[j] = {**{k: round(float(v), 4) for k, v in zip(PARAMS, p, strict=True)},
                     "check": {"median": round(float(np.median(off)), 2), "p95": round(float(np.percentile(off, 95)), 2)}}
        print(j, motors[j], flush=True)
    ASSET.write_text(json.dumps({"what": "sim_twin/servo_response.py, in readings' units and seconds; check: against each move's second go",
                                 "session": session.name, "motors": motors}, indent=1) + "\n")


if __name__ == "__main__":
    main()
