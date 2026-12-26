"""Response test: how the real jaws and joints answer their commands, with times, so the sim twin's can be fitted to them.

    python scripts/response_test.py                       # on the arm: jaws, joints, camera, then one tile by gamepad
    python scripts/response_test.py --parts jaws,joints   # only these (jaws, joints, camera, tile), e.g. over two sessions
    python scripts/response_test.py --report sessions/<time>_response    # the summary of a saved run again, no hardware
    python scripts/response_test.py --sim                 # the simulated arm and a scripted gamepad

Why: the sim-trained student opened and shut the gripper 26 times a second on the arm (2026-12-26). The twin's gripper was never
fitted to the real one, and the traces policies leave have no times, so neither its delay nor the arm's can be read from them.

What moves, all over a mat with no tiles until the last part:
- jaws: 60 mm up over the middle spot, the gripper alone: single steps shut and open, small moves (the least that moves it),
  and slow closes. Never faster than one turn back in HOLD_S.
- joints: about 100 mm up over a near, the middle and a far spot, one joint at a time: steps of STEPS_DEG each way, then a
  RAMP_DEG ramp at the demo pace and back, the way that raises the jaws.
- camera: the pan stepped CAMERA_STEP_DEG, the wrist camera read throughout: how late a picture shows a move.
- tile: one tile on the middle spot. You steer the open jaws over it by gamepad (as touch_test.py) and press A: it closes
  CLOSES times at the policies' force (command 0), lifts 30 mm on the last, holds, sets it back and opens.

Every plan is made whole and checked before anything is sent (check_plan): joint limits, no step over MAX_JOINT_STEP_DEG,
the commanded tip never under CLEAR_M over the grasp point (the tile part's descent is touch_test.Probe's, with its floor).
Esc or q stops at the next command, in the moves between places too, and the arm lifts and rests (a tile in the jaws is set
down first). A part the arm was lost during is void.

Each move is made REPS times: the first to fit on, the second to check on, and their difference is the best any fit can do.

Saved in sessions/<time>_response/: moves/<n>.npz (t_command, commands, t_reading, readings, load, current; seconds from the
move's start), a `response` event for each with what was asked, and the `response_summary`.
"""
import argparse
import contextlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import touch_test

from mahjong import config, kinematics, layout
from mahjong.arm import holds_tile
from mahjong.session import Session, read_events

PARTS = ("jaws", "joints", "camera", "tile")
HZ = 30                         # the rate policies command at
REPS = 2
LAYOUT = touch_test.LAYOUT
MIDDLE, PLACES = "S7", ("S2", "S7", "S13")      # near, middle and far: the lift and elbow lean more with reach
OPEN = 26.8                     # the hover's opening for v13-v19 (data/policies.json)
HOLD_S = 0.8                    # after each jaw step, and the least time between two moves of the gripper
JAW_STEPS = (20.0, 14.0, 0.0)   # from OPEN, and back
JAW_FROM, JAW_SMALL = 18.0, (0.5, 1.0, 2.0, 3.0)        # small moves about JAW_FROM: which of them move it at all
JAW_RATES = (60.0, 30.0)        # percent a second: 2 a step, about the demos' close, and half that
JAWS_UP_M = 0.060
JOINTS_UP_M = (0.100, 0.080, 0.060)     # the first of these in reach
STEPS_DEG = (0.5, 1.0, 2.0, 4.0)
JOINT_HOLD_S = 0.5
RAMP_DEG, RAMP_DEG_S = 10.0, 15.0       # 0.5 deg a step: the student's cap
CAMERA_STEP_DEG, CAMERA_STEPS, CAMERA_HOLD_S = 3.0, 8, 1.0
CLEAR_M = 0.030                 # the commanded tip stays this far over the grasp point (tile tops are 15 mm over it)
MAX_JOINT_STEP_DEG = 4.5        # rl_env's, the demos' fastest
CLOSES = ((60.0, False), (30.0, False), (60.0, True))   # on the tile: (percent a second, then lift)
CLOSE_HOLD_S = 1.5
TILE_LIFT_M = 0.030
TILE_SIDEWAYS_M = 0.035         # open jaws reach 7-9 mm under the tip: no moving sideways with them among tile tops
MOVED_DEG = 0.15                # a reading this far from where it was, the way it was sent, has moved (the encoder: 0.09)


class Stopped(Exception):
    """Esc or q."""


# --- plans: a list of commands, one every 1 / HZ s, and the moves in it ---

class Plan:
    """Commands from `start` on (a pose, config.JOINTS), and `moves`: {joint, from, to, rate, at, end}, command indices."""

    def __init__(self, start):
        self.commands, self.moves = [dict(start)], []

    def hold(self, seconds):
        self.commands += [dict(self.commands[-1])] * round(seconds * HZ)
        if self.moves:
            self.moves[-1]["end"] = len(self.commands)
        return self

    def go(self, joint, to, hold_s, rate=None):
        """`joint` to `to`: in one command, or at `rate` a second; then held."""
        start = self.commands[-1][joint]
        steps = 1 if rate is None else max(1, round(abs(to - start) / rate * HZ))
        self.moves.append({"joint": joint, "from": start, "to": float(to), "rate": rate, "at": len(self.commands)})
        self.commands += [{**self.commands[-1], joint: start + (to - start) * k / steps} for k in range(1, steps)]
        self.commands.append({**self.commands[-1], joint: float(to)})       # exactly: rounding under 0 is out of the limits
        return self.hold(hold_s)


def jaws_plan(start):
    p = Plan({**start, "gripper": OPEN}).hold(HOLD_S)
    for to in JAW_STEPS:
        p.go("gripper", to, HOLD_S).go("gripper", OPEN, HOLD_S)
    p.go("gripper", JAW_FROM, HOLD_S)
    for d in JAW_SMALL:
        p.go("gripper", JAW_FROM - d, HOLD_S).go("gripper", JAW_FROM, HOLD_S).go("gripper", JAW_FROM + d, HOLD_S)
        p.go("gripper", JAW_FROM, HOLD_S)
    p.go("gripper", OPEN, HOLD_S)
    for rate in JAW_RATES:
        p.go("gripper", 0.0, HOLD_S, rate).go("gripper", OPEN, HOLD_S, rate)
    return p


def raising(pose, joint):
    """+1 or -1: the way `joint` turns to raise the pincer tip (+1 for one that doesn't move it up or down)."""
    up = [kinematics.pincer_tip({**pose, joint: pose[joint] + s})[2] for s in (1.0, -1.0)]
    return 1.0 if up[0] >= up[1] - 1e-6 else -1.0


def joint_plan(start, joint):
    p, at, way = Plan(start).hold(JOINT_HOLD_S), start[joint], raising(start, joint)
    for d in STEPS_DEG:
        for to in (at + way * d, at, at - way * d, at):
            p.go(joint, to, JOINT_HOLD_S)
    return p.go(joint, at + way * RAMP_DEG, JOINT_HOLD_S, RAMP_DEG_S).go(joint, at, JOINT_HOLD_S, RAMP_DEG_S)


def camera_plan(start):
    p, at = Plan(start).hold(CAMERA_HOLD_S), start["shoulder_pan"]
    for k in range(CAMERA_STEPS):
        p.go("shoulder_pan", at if k % 2 else at + CAMERA_STEP_DEG, CAMERA_HOLD_S)
    return p


def check_plan(commands, limits, clear_m=CLEAR_M):
    """Why this list of commands can't be sent, or None."""
    for before, now in zip([commands[0], *commands[:-1]], commands, strict=True):
        for j in config.JOINTS:
            lo, hi = limits[j]
            if now[j] != before[j] and not lo <= now[j] <= hi:
                return f"{j} {now[j]:.1f} is outside its limits ({lo:.0f} to {hi:.0f})"
            if j != "gripper" and abs(now[j] - before[j]) > MAX_JOINT_STEP_DEG:
                return f"{j} would turn {abs(now[j] - before[j]):.1f} deg in one command"
        if clear_m is not None and kinematics.tip_clearance(now) < clear_m:
            return f"the jaws would come within {clear_m * 1000:.0f} mm of the grasp point"
    return None


# --- playing one and reading the arm through it ---

class Runner:
    """Sends plans and saves what came back. clock, sleep: --sim's advance its own time, read_s for each read."""

    def __init__(self, arm, session, stop=lambda: False, clock=time.monotonic, sleep=time.sleep, read_s=0.0, log=print):
        self.arm, self.session, self.stop, self.clock, self.sleep, self.read_s, self.log = arm, session, stop, clock, sleep, read_s, log
        self.count, self.stopping = 0, False
        (session.dir / "moves").mkdir(exist_ok=True)

    def look(self):
        """Raise Stopped if Esc or q was pressed, once: what puts the arm away after it moves the arm too."""
        if not self.stopping and self.stop():
            self.stopping = True
            raise Stopped

    @contextlib.contextmanager
    def stoppable(self):
        """Every move Arm makes in here (hovers, travel, settling) looks for a stop between its commands, through its sleep."""
        wait = self.arm.sleep

        def look_and_wait(seconds):
            self.look()
            wait(seconds)
        self.arm.sleep = look_and_wait
        try:
            yield
        finally:
            self.arm.sleep = wait

    def gripper_effort(self):
        """(load, current) of the gripper's servo, raw; NaN where the bus has none (the sim)."""
        out = []
        for register in ("Present_Load", "Present_Current"):
            try:
                out.append(float(self.arm._io(register, lambda r=register: self.arm.robot.bus.sync_read(
                    r, ["gripper"], normalize=False))["gripper"]))
            except (TypeError, KeyError):
                out.append(float("nan"))
        return out

    def play(self, plan, part, clear_m=CLEAR_M, camera=None, **about):
        """Send the plan, reading the joints as fast as the bus answers. Returns the saved record, None if the arm was lost
        during it or the plan was refused. Raises Stopped on Esc."""
        why = check_plan(plan.commands, self.arm.joint_limits(), clear_m)
        if why:
            self.log(f"  skipped ({part} {about}): {why}")
            self.session.event("response_skipped", part=part, why=why, **about)
            return None
        recoveries, effort = self.arm.recoveries, part in ("jaws", "tile")
        t_command, t_reading, readings, efforts, t_frame, frames = [], [], [], [], [], []
        start = self.clock()
        for k, command in enumerate(plan.commands):
            self.look()
            if k and command == plan.commands[k - 1]:
                t_command.append(self.clock() - start)          # held: the servos have it already
            else:
                before = self.clock()
                self.arm.send(command)
                t_command.append((before + self.clock()) / 2 - start)
            while True:
                before = self.clock()
                measured = self.arm.measured()
                self.sleep(self.read_s)
                t_reading.append((before + self.clock()) / 2 - start)
                readings.append([measured[j] for j in config.JOINTS])
                if effort:
                    efforts.append(self.gripper_effort())
                if camera is not None:
                    ok, frame = camera.read()
                    if ok:
                        t_frame.append(self.clock() - start)
                        frames.append(small(frame))
                if self.clock() - start >= (k + 1) / HZ:
                    break
        if self.arm.recoveries != recoveries:
            self.log("  the arm was lost during that move: it doesn't count")
            self.session.event("response_void", part=part, **about)
            return None
        self.count += 1
        record = {"t_command": np.array(t_command), "commands": np.array([[c[j] for j in config.JOINTS] for c in plan.commands]),
                  "t_reading": np.array(t_reading), "readings": np.array(readings)}
        if effort:
            record["load"], record["current"] = np.array(efforts).T
        if frames:
            record["t_frame"], record["frames"] = np.array(t_frame), np.array(frames, np.uint8)
        name = f"moves/{self.count:03d}.npz"
        np.savez_compressed(self.session.dir / name, **record)
        self.session.event("response", part=part, file=name, moves=plan.moves, **about)
        return record


def small(frame):
    import cv2
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA)


def go_over(arm, spot, heights, gripper, log=print):
    """Hover over a spot as the bench does, at the first of `heights` in reach. True if it got there."""
    for h in heights:
        if arm.hover(*spot["xy"], h, h, gripper, log=lambda *a: None, direct=True) is not None:
            log(f"  over {spot['id']}, {h * 1000:.0f} mm up")
            return True
    log(f"  {spot['id']} is out of reach")
    return False


def run_jaws(runner, spots):
    if go_over(runner.arm, spots[MIDDLE], (JAWS_UP_M,), OPEN, runner.log):
        for rep in range(REPS):
            runner.play(jaws_plan(runner.arm.commanded()), "jaws", rep=rep, spot=MIDDLE)


def run_joints(runner, spots):
    for place in PLACES:
        if not go_over(runner.arm, spots[place], JOINTS_UP_M, OPEN, runner.log):
            continue
        for rep in range(REPS):
            for joint in config.ARM_JOINTS:
                runner.play(joint_plan(runner.arm.commanded(), joint), "joints", rep=rep, spot=place, joint=joint)


def run_camera(runner, spots, camera):
    if go_over(runner.arm, spots[MIDDLE], (JAWS_UP_M,), OPEN, runner.log):
        camera.flush()
        runner.play(camera_plan(runner.arm.commanded()), "camera", camera=camera, rep=0, spot=MIDDLE)


# --- the tile ---

class OpenProbe(touch_test.Probe):
    """touch_test's probe with the jaws open and turned to the tile's lay."""
    gripper, heading = OPEN, 0.0

    def command(self, x=None, y=None, offset=None):
        return self.at(self.tilt, x, y, offset)

    def command_at_tilt(self, tilt):
        return self.at(tilt)

    def at(self, tilt, x=None, y=None, offset=None):
        q, _ = kinematics.hover_command(self.x if x is None else x, self.y if y is None else y,
                                        self.offset if offset is None else offset, self.gripper, tilt_deg=tilt,
                                        min_margin_deg=touch_test.PROBE_MARGIN_DEG, heading_deg=self.heading)
        return q


def over_tile(arm, spot, touched):
    """The open jaws over the tile at the bench's hover, turned to it, as an OpenProbe; None if it can't be reached."""
    heading = layout.jaw_heading(spot)
    hover = arm.hover(*spot["xy"], 0.045, 0.040, OPEN, log=lambda *a: None, direct=True, heading_deg=heading)
    if hover is None:
        return None
    probe = OpenProbe(*spot["xy"], hover["offset_m"], hover["tilt_deg"] or 0, 0.0, touched)
    probe.heading = heading
    if probe.command() is None:
        return None
    arm.move_to(probe.command(), 0.5)           # the probe's own command for this place, before any stick moves it
    probe.settle(arm)
    return probe


def close_on_tile(runner, probe, spot):
    """The closes at the place the jaws are in. The last one lifts, holds and sets the tile back. However it ends (a stop,
    Ctrl-C, the arm lost and back), the tile is on the mat and let go of before anything else moves."""
    arm, held, at = runner.arm, [], runner.arm.commanded()

    def let_go():
        """Back down to where the jaws closed, then open: just past the tile's reading first (returns.md)."""
        arm.move_to({**at, "gripper": arm.commanded()["gripper"]}, 1.5)
        arm.set_gripper(min(OPEN, max(arm.measured()["gripper"], arm.commanded()["gripper"], 0.0) + 6.0))
        arm.move_to({"gripper": OPEN}, 0.5)
    try:
        for n, (rate, lift) in enumerate(CLOSES):
            record = runner.play(Plan(at).hold(0.3).go("gripper", 0.0, CLOSE_HOLD_S, rate), "tile", clear_m=None, spot=spot["id"],
                                 close=n, tip_mm=round(1000 * arm.tip_clearance()[0], 1))
            if record is None:
                let_go()
                return held
            reading = float(np.median(record["readings"][-10:, 5]))
            held.append(reading)
            gripped = holds_tile(0.0, reading)
            runner.log(f"  close {n + 1} of {len(CLOSES)}: the jaws read {reading:.1f} ({'on the tile' if gripped else 'on nothing'})")
            up = probe.command(offset=probe.offset + TILE_LIFT_M) if lift and gripped else None
            if up is not None:
                arm.move_to({**up, "gripper": 0.0}, 1.0)
                runner.play(Plan(arm.commanded()).hold(CLOSE_HOLD_S), "tile_held", clear_m=None, spot=spot["id"], close=n)
            let_go()
            arm.sleep(HOLD_S)
        return held
    except (Stopped, KeyboardInterrupt):
        runner.stopping = True              # the stop is being answered: let the tile down without stopping again
        let_go()
        raise


def run_tile(runner, spots, pad, pressed, touched, ask=input, status=None):
    """One tile, by gamepad: over it, down around it, A closes on it; again as often as wanted, q ends."""
    arm, spot, dt = runner.arm, spots[MIDDLE], 1.0 / touch_test.PROBE_HZ
    arm.rest()
    ask(f"Put one tile face down on {MIDDLE}, nothing within 60 mm of it, and take your hands away. Enter when ready ")
    probe = over_tile(arm, spot, touched)
    if probe is None:
        runner.log(f"  can't get the open jaws over {MIDDLE}")
        return
    runner.log("Left stick over the tile (only while high), right stick or D-pad down until the jaws are around it, then A: it "
               "closes three times and lifts once. Centred and low first, then 4-6 mm higher, then 10 mm toward the tile's far and near "
               "ends. Nothing stops the jaws at the mat: watch them. q ends.")
    moved, said = False, None
    while True:
        if "q" in pressed() or runner.stop():
            return
        inp = {**touch_test.NO_INPUT, **pad.read(dt)}
        measured = arm.measured()
        tip, table = touch_test.tip_and_table(measured)
        if status is not None:
            status.update(above_m=float(tip[2] - table))
        why = None
        if inp["capture"]:
            runner.log(f"  closing with the tip {(tip[2] - table) * 1000:.0f} mm over the table")
            close_on_tile(runner, probe, spot)
            runner.log("  A closes again, q ends")
        else:
            dz = inp["ry"] * touch_test.HEIGHT_MM_S / 1000 * dt + inp["fine"] * touch_test.FINE_STEP_M
            dxy = (0.0, 0.0)
            if inp["lx"] or inp["ly"]:
                if tip[2] - table < TILE_SIDEWAYS_M:
                    why = f"raise the jaws {TILE_SIDEWAYS_M * 1000:.0f} mm off the table to move them sideways"
                else:
                    out = np.array([probe.x - kinematics.SHOULDER_PAN_X, probe.y])
                    out /= np.linalg.norm(out)
                    dxy = tuple((inp["ly"] * out + inp["lx"] * np.array([out[1], -out[0]])) * touch_test.MOVE_MM_S / 1000 * dt)
            elif moved:
                probe.settle(arm)
                moved, dz = False, 0.0
            if dz or any(dxy):
                # never "on the mat" from the servos' sag, as touch_test tells it: that read 2.4 mm of contact high in the air
                # after a raise and a sideways move, and stopped the way down (20261226_210428_response). The person watches;
                # floor_z still bounds the command.
                q, refused = probe.move(dz, dxy)
                why = why or refused
                if q is not None:
                    arm.send(q)
                    moved = moved or any(dxy)
        if why and why != said:
            runner.log(f"  {why}")
        said = why
        runner.sleep(dt)


# --- what it says ---

def answer(record, move):
    """One move's answer: delay_ms (command to the reading's first move; None if it never moved), moved (reading's change),
    left (command less reading at the end), and for a ramp the speed it reached and how far behind it ran."""
    j = config.JOINTS.index(move["joint"])
    tc, t, r = record["t_command"], record["t_reading"], record["readings"][:, j]
    t0, t1 = tc[move["at"]], tc[min(move["end"], len(tc)) - 1]
    before, after = r[(t < t0) & (t > t0 - 0.2)], r[(t > t1 - 0.15) & (t <= t1 + 0.05)]
    if not len(before) or not len(after):
        return None
    base, way = float(np.median(before)), np.sign(move["to"] - move["from"])
    during = (t >= t0) & (t <= t1)
    gone = way * (r[during] - base) > MOVED_DEG
    out = {"delay_ms": round(1000 * float(t[during][np.argmax(gone)] - t0), 1) if gone.any() else None,
           "moved": round(float(np.median(after)) - base, 2), "left": round(move["to"] - float(np.median(after)), 2)}
    if move["rate"]:
        ramp_end = t0 + abs(move["to"] - move["from"]) / move["rate"]
        mid = (t > t0 + 0.4 * (ramp_end - t0)) & (t < t0 + 0.9 * (ramp_end - t0))
        if mid.sum() > 3:
            out["speed"] = round(float(abs(np.polyfit(t[mid], r[mid], 1)[0])), 1)
            asked = np.interp(t[mid], tc, record["commands"][:, j])
            out["behind"] = round(float(np.median(way * (asked - r[mid]))), 2)
    return out


def camera_delay_ms(record, moves):
    """How much later than the joint reading the picture shows a pan step, ms, each step; the picture has changed once it
    differs from the one before the step by half of what it will."""
    if "frames" not in record:
        return []
    frames, tf, out = record["frames"].astype(np.int16), record["t_frame"], []
    for m in moves:
        t0, t1 = record["t_command"][m["at"]], record["t_command"][min(m["end"], len(record["t_command"])) - 1]
        before, during = np.flatnonzero(tf < t0), np.flatnonzero((tf >= t0) & (tf <= t1))
        if not len(before) or len(during) < 5:
            continue
        change = np.abs(frames[during] - frames[before[-1]]).mean((1, 2))
        reading = record["readings"][:, 0]
        inside = (record["t_reading"] >= t0) & (record["t_reading"] <= t1)
        start = reading[record["t_reading"] < t0][-1]
        turned = np.abs(reading[inside] - start)
        if change.max() < 2.0 or turned.max() < 1.0:       # nothing to see (a blank picture, or it didn't turn)
            continue
        out.append(1000 * float(tf[during][np.argmax(change > change[-3:].mean() / 2)]
                                - record["t_reading"][inside][np.argmax(turned > turned[-3:].mean() / 2)]))
    return out


def summarize(folder):
    rows, camera, held = [], [], []
    for e in read_events(Path(folder)):
        if e["type"] != "response":
            continue
        with np.load(Path(folder) / e["file"]) as data:
            record = dict(data)
        if e["part"] == "camera":
            camera += camera_delay_ms(record, e["moves"])
            continue
        if e["part"] == "tile":
            held.append({"tip_mm": e["tip_mm"], "reads": round(float(np.median(record["readings"][-10:, 5])), 1),
                         **{k: _mid(v[np.isfinite(v)]) for k, v in (("load", np.abs(record["load"][-10:])),
                                                                          ("current", np.abs(record["current"][-10:])))}})
        for n, m in enumerate(e["moves"]):
            a = answer(record, m)
            if a is not None and e["part"] in ("jaws", "joints"):
                rows.append({"part": e["part"], "spot": e["spot"], "rep": e["rep"], "n": n, **m, **a})
    joints = {}
    for joint in config.JOINTS:
        mine = [r for r in rows if r["joint"] == joint]
        if not mine:
            continue
        steps, sizes = [r for r in mine if not r["rate"]], {}
        for r in steps:
            sizes.setdefault(round(abs(r["to"] - r["from"]), 1), []).append(abs(r["moved"]) / abs(r["to"] - r["from"]))
        pairs = {}
        for r in mine:
            pairs.setdefault((r["spot"], r["n"]), []).append(r["moved"])
        gaps = [abs(p[0] - p[1]) for p in pairs.values() if len(p) == 2]
        big = [r["delay_ms"] for r in steps if abs(r["to"] - r["from"]) >= 2.0 and r["delay_ms"] is not None]
        joints[joint] = {"delay_ms": _mid(big), "answered": {str(s): _mid(v, 2) for s, v in sorted(sizes.items())},
                         "ramps": [{k: r.get(k) for k in ("spot", "rep", "from", "to", "rate", "speed", "behind")} for r in mine if r["rate"]],
                         "repeats_within": _mid(gaps, 2)}
    return {"joints": joints, "camera_delay_ms": _mid(camera), "camera_steps": len(camera), "tile": held}


def _mid(values, places=1):
    return round(float(np.median(values)), places) if len(values) else None


def print_summary(s):
    print("\nEach joint: the time from a command to its first move, and how much of a step of each size it made")
    for joint, d in s["joints"].items():
        late = f"{d['delay_ms']:.0f} ms" if d["delay_ms"] is not None else "never moved"
        print(f"  {joint:14s} {late:>11s}   " + "  ".join(f"{k}: {100 * v:.0f}%" for k, v in d["answered"].items())
              + (f"   (repeats within {d['repeats_within']})" if d["repeats_within"] is not None else ""))
        speeds = [r for r in d["ramps"] if r["speed"] is not None]
        if speeds:
            print(" " * 17 + "ramps: " + ", ".join(sorted({f"{r['rate']:.0f}/s asked" for r in speeds})) + ", median "
                  f"{np.median([r['speed'] / r['rate'] for r in speeds]) * 100:.0f}% of that reached, "
                  f"{np.median([r['behind'] for r in speeds]):.1f} behind")
    if s["camera_delay_ms"] is not None:
        print(f"  the wrist picture shows a move {s['camera_delay_ms']:.0f} ms after the reading does ({s['camera_steps']} steps)")
    for h in s["tile"]:
        print(f"  on the tile, tip {h['tip_mm']:+.1f} mm: reads {h['reads']}, load {h['load']}, current {h['current']} (raw)")


def report(folder):
    summary = summarize(folder)
    print_summary(summary)
    return summary


# --- running it ---

class SimPad:
    """--sim: down until the jaws are around the tile, A once."""

    def __init__(self, status):
        self.status, self.state, self.done = status, "down", False

    def read(self, dt):
        if self.state == "down":
            if self.status and self.status["above_m"] < 0.010:
                self.state = "closed"
                return {"capture": True}
            return {"ry": -1.0}
        self.done = True
        return {}

    def pressed(self):
        return ["q"] if self.done else []


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parts", default=",".join(PARTS), help=f"which to run, comma separated, in this order (default {','.join(PARTS)})")
    p.add_argument("--layout", default=LAYOUT, help=f"the layout whose {', '.join(PLACES)} it goes over (default {LAYOUT})")
    p.add_argument("--report", type=Path, default=None, metavar="SESSION", help="summarise a saved run again; no hardware")
    p.add_argument("--sim", action="store_true", help="a simulated arm and a scripted gamepad")
    args = p.parse_args(argv)
    chosen = [s.strip() for s in args.parts.split(",") if s.strip()]
    if not chosen or set(chosen) - set(PARTS):
        p.error(f"--parts wants some of {', '.join(PARTS)}")
    args.parts = [part for part in PARTS if part in chosen]
    return args


def run(args, runner, spots, camera=None, pad=None, pressed=lambda: [], touched=None, ask=input, status=None):
    runner.arm.rest()
    if set(args.parts) - {"tile"}:
        ask("Clear every tile off the mat: the arm moves over it by itself for a few minutes. Hand on Esc, then Enter ")
    try:
        with runner.stoppable():
            for part in args.parts:
                runner.log(f"\n{part}:")
                if part == "jaws":
                    run_jaws(runner, spots)
                elif part == "joints":
                    run_joints(runner, spots)
                elif part == "camera":
                    run_camera(runner, spots, camera)
                else:
                    run_tile(runner, spots, pad, pressed, touched, ask, status)
    except (Stopped, KeyboardInterrupt):
        runner.log("\nStopped: what was finished is saved.")
        runner.session.event("response_stopped")
    summary = summarize(runner.session.dir)
    runner.session.event("response_summary", **summary)
    print_summary(summary)
    return summary


def servo_settings(arm):
    """The gripper servo's own limits and state, raw, for the record: what stops it squeezing harder."""
    out = {}
    for register in ("P_Coefficient", "Max_Torque_Limit", "Torque_Limit", "Protection_Current", "Overload_Torque", "Present_Voltage",
                     "Present_Temperature"):
        out[register] = arm._io(register, lambda r=register: arm.robot.bus.sync_read(r, normalize=False))
    return out


def main(argv=None, ask=input):
    args = parse_args(argv)
    if args.report:
        return report(args.report)
    lay = {s["id"]: s for s in layout.load(args.layout)["spots"]}
    spots = {p["id"]: {**lay[p["id"]], "xy": p["xy"]} for p in touch_test.spot_points(args.sim, args.layout)}
    if args.sim:
        from mahjong import sim
        devices = sim.connect(tiles=[("8D", *spots[MIDDLE]["xy"])] if "tile" in args.parts else [])
        arm, now, status = devices["arm"], [0.0], {}
        arm.robot.mat, arm.robot.grasps = devices["realsense"], True
        session = Session("response", ask_setup=False, sim=True, layout=args.layout, parts=args.parts)

        def sleep(s):
            now[0] += s
        try:
            pad = SimPad(status)
            runner = Runner(arm, session, clock=lambda: now[0], sleep=sleep, read_s=0.008, log=lambda *a: None)
            return run(args, runner, spots, devices["wrist_camera"], pad, pad.pressed, ask=lambda *a: "", status=status)
        finally:
            session.close()
    from mahjong import hardware
    terminal, pressed = touch_test.terminal_keys()
    needed = ["arm"] + (["wrist_camera"] if "camera" in args.parts else []) + (["gamepad"] if "tile" in args.parts else [])
    devices = hardware.connect(needed)
    arm, teleop, camera = devices["arm"], devices.get("gamepad"), devices.get("wrist_camera")
    session = Session("response", ask_setup=False, sim=False, layout=args.layout, parts=args.parts)
    keys = []

    def stop():
        """Esc or q since the last look; a q the tile part is waiting for is read by its own pressed()."""
        keys.extend(pressed())
        return "q" in keys

    def asked(question):
        """The arm is at rest: the terminal reads a line, then keys again."""
        terminal.stop()
        try:
            return ask(question)
        finally:
            terminal.start()
    try:
        session.event("servo_settings", **servo_settings(arm))
        if teleop is not None:
            from mahjong.gamepad import warn_off_centre
            warn_off_centre(teleop, session, None)
        terminal.start()
        runner = Runner(arm, session, stop)
        return run(args, runner, spots, camera, touch_test.PadInput(teleop) if teleop is not None else None, lambda: [],
                   touch_test.touched_plane(), asked)
    finally:
        hardware.shut_down(terminal.stop, lambda: hardware.put_arm_away(arm), *([teleop.close] if teleop is not None else []),
                           *([camera.release] if camera is not None else []), session.close)


if __name__ == "__main__":
    main()
