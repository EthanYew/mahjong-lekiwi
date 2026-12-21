"""Touch test: is the table where the arm thinks it is? The arm's motors are switched off and nothing is ever sent to it; you
guide the closed jaws down onto the mat by hand, and each touch's height is compared with config's table.

    python scripts/touch_test.py                      # on the arm: set the jaws on the mat, Space to capture, q when done
    python scripts/touch_test.py --layout even-hand14   # label touches by another layout's spots (default even-hand14-fwd)
    python scripts/touch_test.py --report sessions/<time>_touchtest      # the summary of a saved run again, no hardware
    python scripts/touch_test.py --sim                # a simulated hand touching each spot

Why: the arm moved 110 mm forward on its plate on 2026-12-10 and config's table (TABLE_Z0) was lowered 3.5 mm by
calculation, never measured. The sim-trained student's evaluation drew the true table within 1 mm of config's, so its pass
rests on this (docs/sim_rl_pickup.md). The last touch test was 2026-10-20, with MahjongBot's probe_table_height.py, the same way.

How: connect, then with you holding the arm, its motors go off (Enter first). Take your time to orient it: nothing is
captured until you say. Hold the jaws shut and pointing straight down as at a hover, and lower them until the tips rest on
the mat without pressing (the mat gives; the LeKiwi lifts if you push). Then press Space (or Enter) and keep still for
CAPTURE_S: the readings over that half second are the touch. One that moved more than STILL_DEG, or whose tip is more than
TOUCH_NEAR_M over config's table (not on the mat), is refused and says why: press again. `u` takes back the last touch, `q`
(or Esc, or Ctrl-C) ends. Touch every spot you can, spots 4 and 6 at least (the closest calls in the sim), and the
corners; the same spot again shows the spread. The line under the readout shows the tip's height over config's table as
you go, and the nearest spot (where the bench hovers for it).

Each touch: the pincer tip by FK of the readings (kinematics.pincer_tip, the point the table floor and every clearance use)
against config.table_z there. Above zero: the mat is higher than config says. At the end: each touch, the spread per spot,
a plane fitted through them, and the verdict against TOUCH_TOLERANCE_M. It changes nothing: a new TABLE_Z0 is suggested,
for a person to decide (and the sim's evaluation to be run again over it).

Saved in sessions/<time>_touchtest/: `touch` events (numbered), `touch_undone` for any taken back, and the `touch_summary`.
Put the arm back at rest by hand before q: the motors stay off at the end.
"""
import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mahjong import config, kinematics, layout
from mahjong.session import Session, read_events

STILL_DEG = 0.5                 # the most any joint may move over a capture
CAPTURE_S = 0.5                 # a capture: the readings this long after the key
TOUCH_NEAR_M = 0.030            # a tip further than this over config's table isn't on the mat: the capture is refused
SPOT_RADIUS_M = 0.030           # a touch this close to a spot's hover point is that spot's
TOUCH_TOLERANCE_M = 0.001       # the sim's evaluation drew the true table within 1 mm of config's (owner, 2026-12-12)
POLL_S = 0.1
LAYOUT = "even-hand14-fwd"      # what's on the mat since the arm moved (2026-12-10); --layout for another
CAPTURE_KEYS, UNDO_KEYS, END_KEYS = (" ", "\n", "\r"), ("u",), ("q",)


def tip_and_table(joints):
    """(pincer tip x, y, z; config's table z under it) for joint readings {joint: deg}."""
    tip = kinematics.pincer_tip(joints)
    return tip, config.table_z(tip[0], tip[1])


class Touches:
    """The touches a person captured: each from the readings over CAPTURE_S after their key."""

    def __init__(self, spots=()):
        self.spots, self.touches, self.count = list(spots), [], 0

    def nearest_spot(self, xy):
        best = min(self.spots, key=lambda s: math.dist(s["xy"], xy), default=None)
        return best["id"] if best is not None and math.dist(best["xy"], xy) <= SPOT_RADIUS_M else None

    def capture(self, readings):
        """(touch {n, xy, tip_z, table_z, above_table_mm, spot, joints}, None), or (None, why it's refused). readings:
        joints dicts over the capture, the mean of which is the touch."""
        if not readings:
            return None, "no readings"
        q = np.array([[r[j] for j in config.JOINTS] for r in readings])
        span = float(np.ptp(q[:, :5], axis=0).max())
        if span > STILL_DEG:
            return None, f"the arm moved {span:.1f} deg during it: hold still for {CAPTURE_S:.1f} s after the key"
        joints = dict(zip(config.JOINTS, q.mean(0).tolist(), strict=True))
        tip, table = tip_and_table(joints)
        above = tip[2] - table
        if above > TOUCH_NEAR_M:
            return None, (f"the tip is {above * 1000:.0f} mm over config's table, not on the mat: lower the jaws until "
                          "they rest on it")
        self.count += 1
        tool = kinematics.tool_point(joints)
        touch = {"n": self.count, "xy": [round(float(tip[0]), 4), round(float(tip[1]), 4)], "tip_z": round(float(tip[2]), 5),
                 "table_z": round(float(table), 5), "above_table_mm": round(float(above) * 1000, 2),
                 "spot": self.nearest_spot(tool[:2]),         # the bench puts the tool point over a spot, not the tip
                 "joints": {j: round(float(v), 2) for j, v in joints.items()}}
        self.touches.append(touch)
        return touch, None

    def undo(self):
        """The last touch, taken back (None if there's none)."""
        return self.touches.pop() if self.touches else None


def summarize(touches, tolerance_m=TOUCH_TOLERANCE_M):
    """What the touches say about config's table: per spot, a plane through them, the verdict and a suggested TABLE_Z0."""
    if not touches:
        return {"touches": 0, "verdict": "no touches"}
    above = np.array([t["above_table_mm"] for t in touches])
    per_spot = {}
    for t in touches:
        per_spot.setdefault(t["spot"] or "between spots", []).append(t["above_table_mm"])
    out = {"touches": len(touches), "median_mm": round(float(np.median(above)), 2), "mean_mm": round(float(above.mean()), 2),
           "min_mm": round(float(above.min()), 2), "max_mm": round(float(above.max()), 2),
           "per_spot_mm": {k: [round(float(np.median(v)), 2), len(v)] for k, v in sorted(per_spot.items())},
           "tolerance_mm": tolerance_m * 1000}
    xy = np.array([t["xy"] for t in touches])
    if len(touches) >= 4 and np.ptp(xy[:, 0]) > 0.03 and np.ptp(xy[:, 1]) > 0.03:     # spread in both directions: a plane
        A = np.c_[np.ones(len(xy)), xy]
        coef = np.linalg.lstsq(A, [t["tip_z"] for t in touches], rcond=None)[0]
        out["plane"] = {"z0": round(float(coef[0]), 5), "slope_x": round(float(coef[1]), 4), "slope_y": round(float(coef[2]), 4),
                        "residual_mm": round(float(np.abs(A @ coef - [t["tip_z"] for t in touches]).max()) * 1000, 2)}
    within = bool(np.all(np.abs(above) <= tolerance_m * 1000))
    out["within_tolerance"] = within
    # the same slopes, config's z0 moved by the median: a person's call, as is running the sim's evaluation over it
    out["suggested_table_z0"] = round(config.TABLE_Z0 + float(np.median(above)) / 1000, 5)
    out["verdict"] = (f"every touch within {tolerance_m * 1000:.0f} mm of config's table: the sim evaluation's assumption holds"
                      if within else f"touches {out['min_mm']:+.1f} to {out['max_mm']:+.1f} mm from config's table, past "
                      f"{tolerance_m * 1000:.0f} mm: config.TABLE_Z0 {config.TABLE_Z0} -> {out['suggested_table_z0']} would centre "
                      f"them (a person decides; then the sim's evaluation again)")
    return out


def print_summary(summary, touches):
    print(f"\n{len(touches)} touch(es)." + ("" if touches else " Nothing to say."))
    for i, t in enumerate(touches, 1):
        print(f"  {i:2d} {t['spot'] or '-':>4} at ({t['xy'][0]:.3f}, {t['xy'][1]:+.3f}) m: {t['above_table_mm']:+5.1f} mm")
    if not touches:
        return
    print("Per spot (median mm over config's table, touches): " +
          ", ".join(f"{k} {v[0]:+.1f} ({v[1]})" for k, v in summary["per_spot_mm"].items()))
    if "plane" in summary:
        p = summary["plane"]
        print(f"Plane through them: z0 {p['z0']:+.4f}, slopes {p['slope_x']:+.3f} x, {p['slope_y']:+.3f} y (worst miss {p['residual_mm']} mm); "
              f"config's: {config.TABLE_Z0:+.4f}, {config.TABLE_SLOPE_X:+.3f}, {config.TABLE_SLOPE_Y:+.3f}")
    print(summary["verdict"])


def spot_points(sim, name=LAYOUT):
    """A layout's spots where the arm goes for them (hover-corrected, as the bench does; the sim's are uncorrected)."""
    from mahjong.hover_correction import HoverCorrection
    spots = layout.load(name)["spots"]
    correction = HoverCorrection([]) if sim else HoverCorrection.load()
    return [{"id": s["id"], "xy": list(correction.apply(*s["xy"], log=lambda *a: None))} for s in spots]


class SimHand:
    """--sim: a person's hand on the simulated arm, touching each spot in turn `table_mm` above config's table: down, the
    capture key, still for the capture, up."""

    def __init__(self, arm, spots, table_mm):
        self.arm, self.plan, self.keys = arm, [], []
        # a limp arm held by a hand doesn't sag below its "command" the way a powered servo does (SimRobot's model of that)
        arm.robot._band = lambda: {"shoulder_lift": (0.0, 0.0), "elbow_flex": (0.0, 0.0)}
        hold = int(CAPTURE_S / POLL_S) + 2
        for s in spots:
            down, _ = kinematics.hover_command(*s["xy"], table_mm / 1000 - config.GRASP_POINT_ABOVE_TABLE_M, 0.0)
            up, _ = kinematics.hover_command(*s["xy"], 0.040, 0.0)
            if down is not None and up is not None:
                self.plan += [(up, 1, None), (down, 2, None), (down, 1, " "), (down, hold, None), (up, 1, None)]
        self.plan.append((None, 1, "q"))
        self.step = 0

    def move(self):
        """The hand's next place, and the key it presses there."""
        while self.plan and self.step >= self.plan[0][1]:
            self.plan.pop(0)
            self.step = 0
        if not self.plan:
            return
        target, _, key = self.plan[0]
        if self.step == 0 and target is not None:
            self.arm.move_to(target, 0.5)
        if self.step == 0 and key:
            self.keys.append(key)
        self.step += 1

    def pressed(self):
        keys, self.keys = self.keys, []
        return keys


def run(arm, session, spots, pressed, clock=time.monotonic, sleep=time.sleep, hand=None, log=print):
    """Capture touches on the keys `pressed()` returns until an end key. hand: --sim's, moved each poll."""
    touches = Touches(spots)
    last_print, pending = 0.0, None          # pending: (when the capture ends, readings so far)
    try:
        while True:
            if hand is not None:
                hand.move()
            now = clock()
            joints = arm.measured()
            keys = pressed()
            if any(k in END_KEYS for k in keys):
                break
            if pending is not None:
                pending[1].append(joints)
                if now >= pending[0]:
                    touch, why = touches.capture(pending[1])
                    pending = None
                    if touch is None:
                        log(f"\a\n  not captured: {why}. Press Space again.")
                    else:
                        log(f"\n  touch {touch['n']}: {touch['spot'] or 'between spots'} at ({touch['xy'][0]:.3f}, "
                            f"{touch['xy'][1]:+.3f}): {touch['above_table_mm']:+.1f} mm from config's table. "
                            "u takes it back; lift, then the next.")
                        session.event("touch", **touch)
            elif any(k in CAPTURE_KEYS for k in keys):
                pending = (now + CAPTURE_S, [joints])
                log("\n  capturing: keep still...")
            elif any(k in UNDO_KEYS for k in keys):
                gone = touches.undo()
                log(f"\n  touch {gone['n']} taken back" if gone else "\n  no touch to take back")
                if gone:
                    session.event("touch_undone", n=gone["n"])
            if hand is None and pending is None and now - last_print >= 0.5:
                tip, table = tip_and_table(joints)
                spot = touches.nearest_spot(kinematics.tool_point(joints)[:2])
                print(f"\r  tip {1000 * (tip[2] - table):+6.1f} mm over config's table at ({tip[0]:.3f}, {tip[1]:+.3f})"
                      f"{' near ' + spot if spot else ''}   [Space capture, u undo, q end]   ", end="", flush=True)
                last_print = now
            sleep(POLL_S)
    except KeyboardInterrupt:
        pass
    summary = summarize(touches.touches)
    session.event("touch_summary", **summary)
    print_summary(summary, touches.touches)
    return summary


def report(folder):
    events = read_events(Path(folder))
    undone = {e["n"] for e in events if e["type"] == "touch_undone"}
    touches = [{k: v for k, v in e.items() if k not in ("type", "t")} for e in events
               if e["type"] == "touch" and e.get("n") not in undone]
    summary = summarize(touches)
    print_summary(summary, touches)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", type=Path, default=None, metavar="SESSION", help="summarise a saved run again; no hardware")
    p.add_argument("--layout", default=LAYOUT, help=f"the layout whose spots label the touches (default {LAYOUT}: what's on the mat)")
    p.add_argument("--sim", action="store_true", help="a simulated arm, touched at each spot by a scripted hand")
    p.add_argument("--sim-table-mm", type=float, default=0.0, metavar="MM",
                   help="--sim: where the simulated mat is against config's table (e.g. 2: 2 mm higher)")
    return p.parse_args(argv)


def main(argv=None, ask=input):
    args = parse_args(argv)
    if args.report:
        return report(args.report)
    spots = spot_points(args.sim, args.layout)
    if args.sim:
        from mahjong import sim
        arm = sim.connect(tiles=[])["arm"]
        session = Session("touchtest", ask_setup=False, sim=True, layout=args.layout)
        try:
            hand = SimHand(arm, spots, args.sim_table_mm)
            return run(arm, session, spots, hand.pressed, clock=lambda: run.t, sleep=lambda s: setattr(run, "t", run.t + s),
                       hand=hand, log=lambda *a: None)
        finally:
            session.close()
    from mahjong import hardware
    from mahjong.terminal_keys import TerminalKeys, new_events
    queued, events = [], new_events()
    terminal = TerminalKeys(events, on_char=queued.append)
    if not terminal.available:          # before connecting: with no keys there's no capture and no q
        raise SystemExit("touch_test.py captures each touch on a key: run it in a terminal (stdin isn't one here)")
    arm = hardware.connect(["arm"])["arm"]
    arm.on_lost = None              # motors off on purpose: a reconnect's "the motors lost power" would be wrong here
    session = Session("touchtest", ask_setup=False, sim=False, layout=args.layout)

    def pressed():
        keys = queued[:]
        del queued[:len(keys)]
        return keys + (["q"] if events["stop_recording"] else [])      # Esc ends too
    try:
        ask("Hold the arm: its motors go off now and it will drop if it's not at rest. Enter when you have it ")
        arm.robot.bus.disable_torque()
        session.event("torque_off")
        print("Motors off; nothing will be sent to the arm, and nothing is captured until you press Space.\n"
              "Set the closed jaws on the mat, pointing down, then Space and keep still for half a second. u takes the last "
              "touch back. Put the arm back at rest by hand, then q.")
        terminal.start()
        return run(arm, session, spots, pressed)
    finally:
        terminal.stop()
        arm.disconnect(settled=False)       # torque's off already; wherever a hand left it isn't where it parks
        session.close()


run.t = 0.0             # --sim's clock


if __name__ == "__main__":
    main()
