"""Touch test: is the table where the arm thinks it is? The closed jaws are lowered onto the mat at each spot, and each
touch's height by the arm's own readings is compared with config's table.

    python scripts/touch_test.py                      # on the arm, by gamepad: L/R spot, right stick / D-pad down, A captures
    python scripts/touch_test.py --by-hand            # motors off, the jaws set on the mat by hand, Space captures
    python scripts/touch_test.py --layout even-hand14   # the spots of another layout (default even-hand14-fwd)
    python scripts/touch_test.py --report sessions/<time>_touchtest      # the summary of a saved run again, no hardware
    python scripts/touch_test.py --sim [--by-hand]    # a scripted gamepad (or hand) on the simulated arm

Why: the arm moved 110 mm forward on its plate on 2026-12-10 and config's table (TABLE_Z0) was lowered 3.5 mm by
calculation, never measured. The sim-trained student's evaluation drew the true table within 1 mm of config's, so its pass
rests on this (docs/sim_rl_pickup.md). The last touch test was 2026-10-20, with MahjongBot's probe_table_height.py, the same way.

By gamepad (the default): the motors stay on and the arm goes to each of the layout's spots as the bench does (lift, arrive
from above, settle), the jaws shut, PROBE_HOVER_M over the grasp point, then levels them: up and down SETTLE_RISE_M and the
wrist turned until the jaws as measured lean less than LEVEL_WITHIN_DEG (the sag tips a straight-down command). Every
command after that is the hover's IK at that tilt, so a move can't change the lean (Probe). Right stick: up and down, at most HEIGHT_MM_S; D-pad up/down:
FINE_STEP_M a press; left stick: sideways (up = away from the shoulder, right = the robot's right), only with the tip
MOVE_ABOVE_M up, settling again once let go; R / L (or n / p): the next / previous spot. "ON THE MAT" shows once the
jaws have stopped and the command hasn't (Probe's contact): then press A (or Space) and take your hands off for
CAPTURE_S. Judge contact with a paper strip under the jaws (A at the first press that pins it): the meter is a guide,
and at S14 it drifted 3 mm on the way down and missed the mat (20261221_210701_touchtest). Lower in D-pad steps from a few
mm up, and capture as soon as it shows: at STOP_M (or the sag, if less: the
command never passes the mat) it won't go further down.
q (or Esc, or Ctrl-C) ends; the arm goes back to rest.

By hand (--by-hand, the first way, 2026-12-21; it reads the mat 7-12 mm lower than the powered arm does, which bends under
its own load, so its numbers don't describe the bench): connect, then with you holding the arm, its motors go off (Enter first).
Hold the jaws shut and pointing straight down as at a hover, lower them until the tips rest on the mat without pressing
(the mat gives; the LeKiwi lifts if you push), press Space (or Enter) and keep still for CAPTURE_S. Put the arm back at rest
by hand before q: the motors stay off at the end.

Either way a capture is refused, and says why, if a joint moved more than STILL_DEG during it, the tip is more than
TOUCH_NEAR_M over config's table (not on the mat), or the jaws lean more than LEAN_MAX_DEG off the hover's angle. `u` takes
back the last touch. Touch every spot, spots 4 and 6 at least (the closest calls in the sim); the same spot again shows the
spread.

Each touch: the pincer tip by FK of the readings (kinematics.pincer_tip, the point the table floor and every clearance use)
against config.table_z there. Above zero: the mat is higher than config says. At the end: each touch, the spread per spot,
a plane fitted through them, and the verdict against TOUCH_TOLERANCE_M. It changes nothing: a new TABLE_Z0 is suggested,
for a person to decide (and the sim's evaluation to be run again over it).

Saved in sessions/<time>_touchtest/: `touch` events (numbered; by gamepad with the contact and the target height),
`touch_undone` for any taken back, and the `touch_summary`.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mahjong import config, kinematics, layout, markers
from mahjong.session import Session, read_events

STILL_DEG = 0.5                 # the most any joint may move over a capture
CAPTURE_S = 0.5                 # a capture: the readings this long after the key
TOUCH_NEAR_M = 0.030            # a tip further than this over config's table isn't on the mat: the capture is refused
SPOT_RADIUS_M = 0.030           # a touch this close to a spot's hover point is that spot's
TOUCH_TOLERANCE_M = 0.001       # the sim's evaluation drew the true table within 1 mm of config's (owner, 2026-12-12)
POLL_S = 0.1
LEAN_MAX_DEG = 3.0              # a capture with the jaws leaning more than this off the hover's angle is refused: 0.5 mm/deg
                                # (20261221_180539_touchtest: leaning explained most of the scatter, correlation 0.78)
# --- the gamepad (on the arm by default; --by-hand for the motors off) ---
PROBE_HZ = 20
PROBE_HOVER_M = 0.030           # each spot is reached by Arm.hover, the tip this far over the grasp point
HEIGHT_MM_S = 10.0              # the right stick's full travel, up or down (a fifth of teleop's cap)
FINE_STEP_M = 0.0005            # one D-pad press
MOVE_MM_S = 20.0                # the left stick's full travel, sideways
MOVE_ABOVE_M = 0.020            # the left stick moves the jaws only with the tip this far over config's table
LOWEST_M = 0.010                # the target never goes further under config's table (powered touches: 1.4 mm over it at the
                                # least, 20261221_212946_touchtest; the 16 mm under it once used here was the motors-off arm)
UNDER_TOUCHED_M = 0.005         # nor, where the last touch test measured, further under its mat than this: the meter can
                                # miss the mat (S14, 20261221_210701_touchtest), and this bounds the push if it does
TOUCHED_MARGIN_M = 0.020        # "where it measured": its region, widened this much
TOUCHED_TABLE = Path(__file__).resolve().parents[1] / "sim_twin" / "assets" / "touched_table.json"   # the arm's only:
                                # --sim's mat is wherever --sim-table-mm puts it
CONTACT_M = 0.002               # the measured tip this far above where it would be in free air: on the mat (free descents
                                # read within 1 mm of the baseline, 20261221_202558_touchtest)
STOP_M = 0.004                  # and this far, or the sag if less: no further down, so the command stays over the mat
PROBE_MARGIN_DEG = 5.0          # every joint this far inside its limits (the hover keeps 10; low and sideways may need more room)
SETTLE_RISE_M = 0.030           # a settle goes this far up and back: the servos' slack is ~15 mm at the tip, and 10 mm back
                                # down left the baseline 4 mm short (20261221_202558_touchtest: "on the mat" 35 mm up)
LEVEL_WITHIN_DEG = 0.5          # a settle turns the wrist until the jaws lean less than this, as measured (the servos'
LEVEL_TRIES = 3                 # sag tipped them 3.4 deg toward the base at S13, 20261221_202558_touchtest)
CAPTURE_BUTTON = 305            # A (gamepad.TAKEOVER_KEY, the rightmost face button)
LAYOUT = markers.ZONE_TEST_LAYOUT + markers.MOVED_SUFFIX      # what's on the mat since the arm moved (2026-12-10); --layout for another
CAPTURE_KEYS, UNDO_KEYS, END_KEYS = (" ", "\n", "\r"), ("u",), ("q",)


def tip_and_table(joints):
    """(pincer tip x, y, z; config's table z under it) for joint readings {joint: deg}."""
    tip = kinematics.pincer_tip(joints)
    return tip, config.table_z(tip[0], tip[1])


def lean_deg(joints, tilt_deg=0):
    """How far the jaws lean from the hover's angle at the same point, degrees, + with the tips further out from the
    shoulder than the hover's; None where the hover can't reach. The hover's angle is at tilt_deg, 0 unless given: one
    fixed reference (the bench's hover is at 0 at every -fwd spot), not the IK's smallest reachable tilt, which can step
    from one height to the next and make a lean of jaws that didn't move."""
    position, rotation = kinematics.forward(joints)
    tip = kinematics.pincer_tip(joints)
    hover, _ = kinematics.hover_command(position[0], position[1], tip[2] - config.grasp_z(position[0], position[1]), 0.0,
                                        tilt_deg=tilt_deg, min_margin_deg=0)
    if hover is None:
        return None
    axis, hover_axis = rotation[:, 0], kinematics.forward(hover)[1][:, 0]
    angle = math.degrees(math.acos(float(np.clip(axis @ hover_axis, -1.0, 1.0))))
    out = np.array([position[0] - kinematics.SHOULDER_PAN_X, position[1]])
    return round(angle * (1.0 if (axis - hover_axis)[:2] @ out >= 0 else -1.0), 2)


class Touches:
    """The touches a person captured: each from the readings over CAPTURE_S after their key."""

    def __init__(self, spots=()):
        self.spots, self.touches, self.count = list(spots), [], 0

    def nearest_spot(self, xy):
        best = min(self.spots, key=lambda s: math.dist(s["xy"], xy), default=None)
        return best["id"] if best is not None and math.dist(best["xy"], xy) <= SPOT_RADIUS_M else None

    def capture(self, readings, extra=None, tilt_deg=0):
        """(touch {n, xy, tip_z, table_z, above_table_mm, spot, lean_deg, joints, **extra}, None), or (None, why it's
        refused). readings: joints dicts over the capture, the mean of which is the touch. tilt_deg: the hover's tilt the lean
        is measured from (lean_deg's; the gamepad levels the jaws to the same one)."""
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
        lean = lean_deg(joints, tilt_deg)
        if lean is not None and abs(lean) > LEAN_MAX_DEG:
            return None, (f"the jaws lean {lean:+.1f} deg from the hover's angle (at most {LEAN_MAX_DEG:.0f}): the tip isn't "
                          "what touches the mat")
        self.count += 1
        tool = kinematics.tool_point(joints)
        touch = {"n": self.count, "xy": [round(float(tip[0]), 4), round(float(tip[1]), 4)], "tip_z": round(float(tip[2]), 5),
                 "table_z": round(float(table), 5), "above_table_mm": round(float(above) * 1000, 2),
                 "spot": self.nearest_spot(tool[:2]),         # the bench puts the tool point over a spot, not the tip
                 "lean_deg": lean, "joints": {j: round(float(v), 2) for j, v in joints.items()}, **(extra or {})}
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
    return finish(session, touches)


class Probe:
    """Where the gamepad holds the jaws: the tool point over (x, y), the pincer tip `offset` over the grasp point there,
    at a fixed tilt. Every command is the hover's IK at that tilt, so no step changes the lean. The tilt is set by `settle`
    so that the jaws as measured point as the hover means them to: the lift and elbow sag under their commands (servo.json:
    3.0 and 1.5 deg), which tips the commanded jaws toward the base.

    On the mat: the servos sit below their command in free air (motion.md), so the measured tip is a steady `baseline`
    under the commanded one, measured once the arm has arrived from above. When the mat stops the jaws and the command
    keeps going down, that gap closes: `contact` is how far. The command is then still over the mat, the arm resting on
    it rather than pushing, and at STOP_M no further down is allowed."""

    def __init__(self, x, y, offset, tilt, baseline, touched=None):
        self.x, self.y, self.offset, self.tilt, self.baseline, self.lean = x, y, offset, tilt, baseline, None
        self.touched = touched      # the last touch test's mat (touched_plane), for the floor; None: config's alone

    @staticmethod
    def gap(measured, commanded):
        return float(kinematics.pincer_tip(measured)[2] - kinematics.pincer_tip(commanded)[2])

    def contact(self, measured, commanded):
        return self.gap(measured, commanded) - self.baseline

    def command(self, x=None, y=None, offset=None):
        q, _ = kinematics.hover_command(self.x if x is None else x, self.y if y is None else y,
                                        self.offset if offset is None else offset, 0.0, tilt_deg=self.tilt,
                                        min_margin_deg=PROBE_MARGIN_DEG)
        return q

    def stop_m(self):
        """Contact at which descent stops: STOP_M, or less where the sag is smaller, so the command can't pass the mat (it
        reaches the mat when the contact equals the sag), but never under CONTACT_M, which must show first."""
        return max(CONTACT_M, min(STOP_M, -self.baseline))

    def move(self, dz, dxy=(0.0, 0.0), contact=0.0):
        """(command, None) for the new target, or (None, why not)."""
        if dz < 0 and contact >= self.stop_m():
            return None, f"on the mat ({contact * 1000:.1f} mm of contact): no further down"
        x, y = self.x + dxy[0], self.y + dxy[1]
        offset = max(self.offset + dz, floor_z(x, y, self.touched) - config.grasp_z(x, y))
        q = self.command(x, y, offset)
        if q is None:
            return None, "out of reach there"
        self.x, self.y, self.offset = x, y, offset
        return q, None

    def settle(self, arm):
        """Level the jaws and take the baseline, at the target, in free air (on arrival, and after a sideways move, which
        only goes with the tip MOVE_ABOVE_M up). Up SETTLE_RISE_M and back down to the target, so the servos come to it
        through all their slack from above; the jaws' lean as measured; if past LEVEL_WITHIN_DEG, the tilt that cancels it
        and down again from above; at most LEVEL_TRIES times. Then the baseline. Arriving from above puts the servos at the
        top of their deadband, the closest they sit to the command in free air, so going up and down again afterwards
        only ever reads less than the baseline until the mat stops the jaws. Returns the lean left, degrees."""
        from mahjong.arm import ADJUST_TIME_S, SETTLE_S
        lean = None
        for attempt in range(LEVEL_TRIES):
            above, target = self.command(offset=self.offset + SETTLE_RISE_M), self.command()
            if target is None:              # the caller only settles where it holds a command: nothing to settle to
                break
            if above is not None:
                arm.move_to(above, ADJUST_TIME_S)
            arm.move_to(target, ADJUST_TIME_S)
            arm.sleep(SETTLE_S)
            lean = lean_deg(arm.measured())
            if lean is None or abs(lean) <= LEVEL_WITHIN_DEG or attempt == LEVEL_TRIES - 1:
                break
            tilt = self.level_tilt(lean)
            if tilt is None:
                break
            self.tilt = tilt
        self.baseline = self.gap(arm.measured(), arm.commanded())
        self.lean = lean
        return lean

    def level_tilt(self, lean):
        """The tilt that would turn the jaws back by `lean` (measured), or None: the IK's tilt doesn't turn the jaws a
        degree a degree (about half, at S13), so its rate is measured on the commands here."""
        now = self.command()
        side = next((d for d in (-1, 1) if self.command_at_tilt(self.tilt + d) is not None), None)
        if now is None or side is None:
            return None
        leans = lean_deg(self.command_at_tilt(self.tilt + side)), lean_deg(now)
        if None in leans:
            return None
        rate = (leans[0] - leans[1]) / side
        if abs(rate) < 0.1:
            return None
        tilt = min(max(self.tilt - lean / rate, -15.0), 15.0)
        return tilt if self.command_at_tilt(tilt) is not None else None

    def command_at_tilt(self, tilt):
        q, _ = kinematics.hover_command(self.x, self.y, self.offset, 0.0, tilt_deg=tilt, min_margin_deg=PROBE_MARGIN_DEG)
        return q


def touched_plane(path=TOUCHED_TABLE):
    """The last touch test's mat in the bench's measure: ((z0, slope x, slope y), (x range, y range)), or None."""
    try:
        data = json.loads(Path(path).read_text())
        plane, region = data["readings_plane"], data["region_base_m"]
    except (OSError, ValueError, KeyError):
        return None
    return (plane["z0"], plane["slope_x"], plane["slope_y"]), (region["x"], region["y"])


def floor_z(x, y, touched=None):
    """The lowest the probe's tip may be sent at (x, y): LOWEST_M under config's table, and within the last touch test's
    region (TOUCHED_MARGIN_M wider) no more than UNDER_TOUCHED_M under the mat it measured (`touched`), if that's higher."""
    floor = config.table_z(x, y) - LOWEST_M
    if touched:
        (z0, sx, sy), (xs, ys) = touched
        if xs[0] - TOUCHED_MARGIN_M <= x <= xs[1] + TOUCHED_MARGIN_M and ys[0] - TOUCHED_MARGIN_M <= y <= ys[1] + TOUCHED_MARGIN_M:
            floor = max(floor, z0 + sx * x + sy * y - UNDER_TOUCHED_M)
    return floor


def arrive(arm, spot, log=print, touched=None):
    """Hover over a spot as the bench does (lift, arrive from above, settle) and hand it to a Probe; None if unreachable."""
    x, y = spot["xy"]
    hover = arm.hover(x, y, PROBE_HOVER_M, PROBE_HOVER_M, 0.0, log=lambda *a: None, direct=True)
    if hover is None:
        log(f"\n  {spot['id']} is out of reach")
        return None
    commanded = arm.commanded()
    tilt = arrival_tilt(x, y, hover["offset_m"], commanded)
    if tilt is None:
        log(f"\n  {spot['id']}: the hover's tilt isn't one the probe can hold")
        return None
    probe = Probe(x, y, hover["offset_m"], tilt, Probe.gap(arm.measured(), commanded), touched)
    if probe.command() is None:
        log(f"\n  {spot['id']}: too near a joint's limit for the probe ({PROBE_MARGIN_DEG:.0f} deg)")
        return None
    lean = probe.settle(arm)
    log(f"\n  over {spot['id']}: jaws level to {lean or 0:+.1f} deg. Lower with the right stick, the D-pad for 0.5 mm, A to capture")
    return probe


def arrival_tilt(x, y, offset, commanded, tolerance_deg=0.2):
    """The tilt whose hover command is the arm's command now (not Arm.hover's tilt_deg: its `or` gives the first command's
    tilt when the settle's last was 0), or None."""
    for tilt in [0] + [s * m for m in range(1, 16) for s in (-1, 1)]:
        q, _ = kinematics.hover_command(x, y, offset, 0.0, tilt_deg=tilt, min_margin_deg=0)
        if q is not None and max(abs(q[j] - commanded[j]) for j in config.ARM_JOINTS) <= tolerance_deg:
            return tilt
    return None


class PadInput:
    """The gamepad, read once a step: the sticks through the teleop's deadzone and commit, D-pad and button presses."""

    def __init__(self, teleop):
        self.teleop, self.last_dpad = teleop, (0, 0)
        teleop.pad.just_pressed(teleop.pad.pressed())      # held while waiting isn't a press
        teleop.arm_takeover()

    def read(self, dt):
        t = self.teleop
        t.sticks.tick(dt)
        new = t.pad.just_pressed(t.pad.pressed())
        dpad = tuple(t.pad.dpad())
        fine = dpad[1] if dpad[1] != self.last_dpad[1] else 0
        self.last_dpad = dpad
        return {"lx": t.sticks.stick("lx"), "ly": t.sticks.stick("ly"), "ry": t.sticks.stick("ry"), "fine": fine,
                "next": "r" in new, "previous": "l" in new, "capture": t.takeover_pressed()}


NO_INPUT = {"lx": 0.0, "ly": 0.0, "ry": 0.0, "fine": 0, "next": False, "previous": False, "capture": False}


def run_pad(arm, session, spots, pad, pressed, clock=time.monotonic, sleep=time.sleep, log=print, status=None, live=True,
            touched=None):
    """The arm powered, driven by the gamepad from spot to spot; touches captured on A (or Space). status: updated each
    step for --sim's scripted pad. touched: the last touch test's mat, for the descent's floor (floor_z)."""
    touches, status = Touches(spots), {} if status is None else status
    dt, index, pending, moved, last_print, said = 1.0 / PROBE_HZ, 0, None, False, 0.0, None
    arm.rest()
    probe = None
    for index in range(len(spots)):
        probe = arrive(arm, spots[index], log, touched)
        if probe is not None:
            break
    if probe is None:
        log("No spot is in reach.")
    try:
        while probe is not None:
            now = clock()
            measured, commanded = arm.measured(), arm.commanded()
            contact = probe.contact(measured, commanded)
            tip, table = tip_and_table(measured)
            status.update(contact_m=contact, above_m=float(tip[2] - table), index=index, capturing=pending is not None,
                          xy=(probe.x, probe.y))
            inp, keys = {**NO_INPUT, **pad.read(dt)}, pressed()
            if any(k in END_KEYS for k in keys):
                break
            step = {"next": 1, "previous": -1}
            go = next((v for k, v in step.items() if inp[k]), 0) or (1 if "n" in keys else -1 if "p" in keys else 0)
            if pending is not None:
                pending[1].append(measured)
                if now >= pending[0]:
                    touch, why = touches.capture(pending[1], {
                        "mode": "gamepad", "contact_mm": round(contact * 1000, 2),
                        "target_mm": round((probe.offset + config.GRASP_POINT_ABOVE_TABLE_M) * 1000, 2),
                        "tilt": round(probe.tilt, 2), "level_lean_deg": probe.lean})
                    pending = None
                    if touch is None:
                        log(f"\a\n  not captured: {why}. Press A again.")
                        session.event("touch_refused", why=why, spot=spots[index]["id"], contact_mm=round(contact * 1000, 2),
                                      lean_deg=lean_deg(measured), joints={j: round(v, 2) for j, v in measured.items()})
                    else:
                        if contact < CONTACT_M:
                            log("\n  (no contact seen: were the jaws on the mat?)")
                        log(f"\n  touch {touch['n']}: {touch['spot'] or 'between spots'} at ({touch['xy'][0]:.3f}, "
                            f"{touch['xy'][1]:+.3f}): {touch['above_table_mm']:+.1f} mm from config's table. "
                            "u takes it back; R for the next spot.")
                        session.event("touch", **touch)
            elif inp["capture"] or any(k in CAPTURE_KEYS for k in keys):
                pending = (now + CAPTURE_S, [measured])
                log("\n  capturing: hands off...")
            elif any(k in UNDO_KEYS for k in keys):
                gone = touches.undo()
                log(f"\n  touch {gone['n']} taken back" if gone else "\n  no touch to take back")
                if gone:
                    session.event("touch_undone", n=gone["n"])
            elif go:
                for k in range(1, len(spots) + 1):          # the next reachable one that way
                    candidate = (index + go * k) % len(spots)
                    arrived = arrive(arm, spots[candidate], log, touched)
                    if arrived is not None:
                        index, probe, moved = candidate, arrived, False
                        break
            else:
                dz = inp["ry"] * HEIGHT_MM_S / 1000 * dt + inp["fine"] * FINE_STEP_M
                dxy, why = (0.0, 0.0), None
                if inp["lx"] or inp["ly"]:
                    if tip[2] - table < MOVE_ABOVE_M:
                        why = f"raise the jaws {MOVE_ABOVE_M * 1000:.0f} mm off the table to move them sideways"
                    else:
                        out = np.array([probe.x - kinematics.SHOULDER_PAN_X, probe.y])
                        out /= np.linalg.norm(out)
                        right = np.array([out[1], -out[0]])                 # the robot's right: the pan's positive way
                        dxy = tuple((inp["ly"] * out + inp["lx"] * right) * MOVE_MM_S / 1000 * dt)
                q = None
                if moved and not (inp["lx"] or inp["ly"]):
                    probe.settle(arm)               # the left stick let go after a sideways move, whatever the right does
                    moved = False
                    dz = 0.0                        # the step after it starts from the fresh baseline
                    measured, commanded = arm.measured(), arm.commanded()
                    contact = probe.contact(measured, commanded)
                if dz or any(dxy):
                    q, refused = probe.move(dz, dxy, contact)
                    why = why or refused
                if q is not None:
                    arm.send(q)
                    moved = moved or any(dxy)
                    why = None
                if why and why != said:
                    log(f"\n  {why}")
                said = why
            if live and pending is None and now - last_print >= 0.5:
                spot = touches.nearest_spot(kinematics.tool_point(measured)[:2])
                lean = lean_deg(measured)
                print(f"\r  {spots[index]['id']}: tip {1000 * (tip[2] - table):+6.1f} mm over config's table"
                      f"{'  ON THE MAT' if contact >= CONTACT_M else ''} (contact {1000 * contact:+.1f} mm, lean "
                      f"{lean if lean is not None else 0:+.1f} deg)"
                      f"{' near ' + spot if spot else ''}   [A capture, u undo, L/R spot, q end]   ", end="", flush=True)
                last_print = now
            sleep(dt)
    except KeyboardInterrupt:
        pass
    return finish(session, touches)


def finish(session, touches):
    summary = summarize(touches.touches)
    session.event("touch_summary", **summary)
    print_summary(summary, touches.touches)
    return summary


class SimPad:
    """--sim: a person at the gamepad, at each spot in turn: down at full stick until 8 mm over the mat, then the D-pad
    until the probe says it's on the mat, A, and R for the next; q after the last."""

    def __init__(self, status, spots, table_mm):
        self.status, self.left, self.mat_m, self.tick, self.state = status, len(spots), table_mm / 1000, 0, "down"

    def read(self, dt):
        s, self.tick = self.status, self.tick + 1
        if self.state == "down":
            if s["contact_m"] >= CONTACT_M:
                self.state = "capture"
            elif s["above_m"] > self.mat_m + 0.008:
                return {"ry": -1.0}
            else:
                return {"fine": -1 if self.tick % 2 else 0}
        if self.state == "capture":
            self.state = "wait"
            return {"capture": True}
        if self.state == "wait" and not s["capturing"]:
            self.left -= 1
            self.state = "down" if self.left else "done"
            return {"next": bool(self.left)}
        return {}

    def pressed(self):
        return ["q"] if self.state == "done" else []


def sim_mat(arm, table_mm):
    """--sim: a mat `table_mm` over config's table that the simulated jaws rest on: a reading whose tip would be under it
    reads as the hover's pose at the mat, where the command's tool point is."""
    robot = arm.robot
    read = robot._read

    def resting(register):
        measured = read(register)
        tip = kinematics.pincer_tip(measured) if register == "Present_Position" else None
        if tip is None or tip[2] >= config.table_z(tip[0], tip[1]) + table_mm / 1000:
            return measured
        tool = kinematics.tool_point(measured)
        q, _ = kinematics.hover_command(tool[0], tool[1], table_mm / 1000 - config.GRASP_POINT_ABOVE_TABLE_M,
                                        measured["gripper"])
        return measured if q is None else {**measured, **q}
    robot._read = robot.bus.sync_read = resting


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
    p.add_argument("--layout", default=LAYOUT, help=f"the layout whose spots it goes to and labels touches by (default {LAYOUT}: what's on the mat)")
    p.add_argument("--by-hand", action="store_true", help="motors off, the jaws guided onto the mat by hand (the gamepad otherwise)")
    p.add_argument("--sim", action="store_true", help="a simulated arm and a scripted gamepad (or hand, with --by-hand)")
    p.add_argument("--sim-table-mm", type=float, default=0.0, metavar="MM",
                   help="--sim: where the simulated mat is against config's table (e.g. 2: 2 mm higher)")
    return p.parse_args(argv)


def terminal_keys():
    """(TerminalKeys, pressed()): this terminal's keys, refused before anything connects if there's no terminal."""
    from mahjong.terminal_keys import TerminalKeys, new_events
    queued, events = [], new_events()
    terminal = TerminalKeys(events, on_char=queued.append)
    if not terminal.available:          # with no keys there's no capture and no q
        raise SystemExit("touch_test.py captures each touch on a key: run it in a terminal (stdin isn't one here)")

    def pressed():
        keys = queued[:]
        del queued[:len(keys)]
        return keys + (["q"] if events["stop_recording"] else [])      # Esc ends too
    return terminal, pressed


def main(argv=None, ask=input):
    args = parse_args(argv)
    if args.report:
        return report(args.report)
    spots = spot_points(args.sim, args.layout)
    mode = "hand" if args.by_hand else "gamepad"
    if args.sim:
        from mahjong import sim
        arm = sim.connect(tiles=[])["arm"]
        session = Session("touchtest", ask_setup=False, sim=True, layout=args.layout, mode=mode)
        clock, sleep = (lambda: run.t), (lambda s: setattr(run, "t", run.t + s))
        try:
            if args.by_hand:
                hand = SimHand(arm, spots, args.sim_table_mm)
                return run(arm, session, spots, hand.pressed, clock=clock, sleep=sleep, hand=hand, log=lambda *a: None)
            sim_mat(arm, args.sim_table_mm)
            status = {}
            pad = SimPad(status, spots, args.sim_table_mm)
            return run_pad(arm, session, spots, pad, pad.pressed, clock=clock, sleep=sleep, log=lambda *a: None,
                           status=status, live=False)
        finally:
            session.close()
    from mahjong import hardware
    terminal, pressed = terminal_keys()
    if not args.by_hand:
        from mahjong.gamepad import warn_off_centre
        devices = hardware.connect(["arm", "gamepad"])
        arm, teleop = devices["arm"], devices["gamepad"]
        session = Session("touchtest", ask_setup=False, sim=False, layout=args.layout, mode=mode)
        try:
            print(f"Gamepad: {teleop.name}. The arm goes to rest, then over {spots[0]['id']}.")
            warn_off_centre(teleop, session, None)
            terminal.start()
            touched = touched_plane()
            if touched is None:
                print(f"No touch test to bound the descent by ({TOUCHED_TABLE.name}): {LOWEST_M * 1000:.0f} mm under "
                      "config's table. Judge contact with the paper strip.")
            return run_pad(arm, session, spots, PadInput(teleop), pressed, touched=touched)
        finally:
            hardware.shut_down(terminal.stop, lambda: hardware.put_arm_away(arm), teleop.close, session.close)
    arm = hardware.connect(["arm"])["arm"]
    arm.on_lost = None              # motors off on purpose: a reconnect's "the motors lost power" would be wrong here
    session = Session("touchtest", ask_setup=False, sim=False, layout=args.layout, mode=mode)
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
