"""Gamepad Cartesian teleop, from XLeRobot's examples (gamepad_utils.py, 10_so101_gamepad_ee_control.py),
imported from that checkout so control-mapping changes made there carry over.

Controls (Switch labels): left stick reach / pan, right stick height / wrist roll, L/R pitch,
ZL/ZR gripper close/open, -/+ speed, HOME (hold) back to where teleop started. The right stick moves
height or roll, never both: pulling it down leaked into rx past XLeRobot's 25° snap (2026-10-27). The sticks are capped
in mm/s at the jaws (cap_sticks), so + past 0.5x changes little; L/R pitch and HOME are buttons and aren't capped.
"""
import importlib.util
import math
import sys
import types

from . import config, kinematics
from .motion_watch import ROLL_LIMIT_DEG


# Fastest the sticks may move the jaws (mm/s). Past the deadzone a push reaches the arm 0.1s late and all at once:
# pan at the default 0.5x is 30 deg/s, ~130mm/s at the jaws at full reach, and it peaked at 102mm/s while lining up
# (2026-10-28 traces) against a median of 11-19mm/s when panning in demos. Demos' horizontal moves are at most 22-30
# in 9 frames of 10, and a 30 ceiling would have added at most ~3% to any of three recent recordings' episodes. Height
# is 50 because demos descend at full stick at 0.5x (half of all moving frames): it holds that, and stops + doubling it.
LEFT_STICK_MAX_MM_S = 30.0
HEIGHT_MAX_MM_S = 50.0


def cap_sticks(values, level, radius_m, ee, left_mm_s=LEFT_STICK_MAX_MM_S, height_mm_s=HEIGHT_MAX_MM_S):
    """The sticks scaled so full travel moves the jaws at the cap, and a push moves them that fraction of it. Scaling
    the whole travel, not clipping its top: a clip keeps the steep climb just past the deadzone, the part that jerks.
    Pan and reach share the left stick's cap, so a diagonal doesn't add up past it. level: XLeRobot's speed multiplier;
    radius_m: jaws from the pan axis, since a degree of pan moves them further at full reach. left_mm_s 0: no left cap.
    Wrist roll isn't scaled: it turns the jaws on the spot."""
    reach = ee.EE_SPEED * level * 1000
    full = {"lx": math.radians(ee.JOINT_SPEED * level) * radius_m * 1000, "ly": reach, "ry": reach}
    caps = {"ry": height_mm_s, **({"lx": left_mm_s, "ly": left_mm_s} if left_mm_s else {})}
    out = dict(values)
    for name, cap in caps.items():
        if name in out and full[name] > cap:
            out[name] *= cap / full[name]
    if left_mm_s:
        speed = math.hypot(out.get("lx", 0.0) * full["lx"], out.get("ly", 0.0) * full["ly"])
        if speed > left_mm_s:
            for name in ("lx", "ly"):
                if name in out:
                    out[name] *= left_mm_s / speed
    return out


def _load_xlerobot():
    for path in (config.XLEROBOT_EXAMPLES, config.XLEROBOT_MODEL):
        if not path.is_dir():
            raise RuntimeError(f"XLeRobot gamepad code not found at {path} (config.XLEROBOT_EXAMPLES)")
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import gamepad_utils
    spec = importlib.util.spec_from_file_location(
        "so101_gamepad_ee_control", config.XLEROBOT_EXAMPLES / "10_so101_gamepad_ee_control.py")
    ee_control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ee_control)
    return gamepad_utils, ee_control


class CommittedSticks:
    """A stick moves the arm only after being held the same way for commit_s, then fades in over the
    next commit_s: flicks and quickly corrected wrong-way starts never reach the arm (a low-pass
    only spreads a flick out — same distance travelled). Release still stops at once. Sticks in
    `disabled` read 0. In each `exclusive` pair only one axis moves at a time: the first to move (the
    larger, if both start together) keeps the stick until it is back at centre. Buttons pass through."""

    def __init__(self, gamepad, commit_s, stick_names, disabled=(), exclusive=()):
        self.gamepad, self.commit_s = gamepad, commit_s
        self.stick_names, self.disabled = list(stick_names), set(disabled)
        self.exclusive = [tuple(pair) for pair in exclusive]
        self.reset()

    def reset(self):
        self._held, self._values, self._owner = {}, {}, {}

    def _read(self):
        raw = {name: 0.0 if name in self.disabled else self.gamepad.stick(name) for name in self.stick_names}
        for pair in self.exclusive:
            if not any(raw.get(name) for name in pair):
                self._owner.pop(pair, None)          # back at centre: either axis may take it next
                continue
            owner = self._owner.setdefault(pair, max(pair, key=lambda name: abs(raw.get(name, 0.0))))
            for name in pair:
                if name != owner and name in raw:
                    raw[name] = 0.0
        return raw

    def tick(self, dt):
        values = self._read()
        for name in self.stick_names:
            raw = values[name]
            sign = (raw > 0) - (raw < 0)
            prev_sign, held = self._held.get(name, (0, 0.0))
            held = 0.0 if sign == 0 else (held + dt if sign == prev_sign else dt)
            self._held[name] = (sign, held)
            gain = 1.0 if self.commit_s <= 0 else min(max((held - self.commit_s) / self.commit_s, 0.0), 1.0)
            self._values[name] = raw * gain

    def stick(self, name):
        return self._values.get(name, 0.0)

    def __getattr__(self, attr):
        return getattr(self.gamepad, attr)


class DeadzonePad:
    """The pad with its sticks shaped by XLeRobot's shape_stick at another deadzone (its own is 0.15). 2026-10-28:
    lining up a correction, a thumb resting on the left stick read 0.22-0.44 of full travel for 8s and pulled the
    arm 87mm back toward the base; it looked like the arm sagging."""

    def __init__(self, pad, shape_stick, deadzone):
        self.pad, self.shape_stick, self.deadzone = pad, shape_stick, deadzone

    def stick(self, name):
        side = name[0]
        x, y = self.shape_stick(self.pad._raw_axis(f"{side}x"), self.pad._raw_axis(f"{side}y"), deadzone=self.deadzone)
        return y if name[1] == "y" else x

    def __getattr__(self, attr):
        return getattr(self.pad, attr)


def raw_stick(pad, name):
    """A stick axis before any deadzone, in [-1, 1] (a pad without raw axes: its shaped value)."""
    raw = getattr(pad, "_raw_axis", None)
    return float(raw(name) if raw else pad.stick(name))


def input_text(last):
    """One line for a window: the sticks as they reach the arm, raw in brackets, and buttons held."""
    sticks, raw = last.get("sticks", {}), last.get("raw", {})
    parts = []
    for side, label in (("l", "L"), ("r", "R")):
        x, y = sticks.get(f"{side}x", 0.0), sticks.get(f"{side}y", 0.0)
        rx, ry = raw.get(f"{side}x", 0.0), raw.get(f"{side}y", 0.0)
        parts.append(f"{label} {x:+.2f},{y:+.2f} (raw {rx:+.2f},{ry:+.2f})")
    return "  ".join(parts) + (f"  {'+'.join(last['buttons'])}" if last.get("buttons") else "")


def moving(last):
    """Whether this step's input moves the arm (a stick past the deadzone, or a button)."""
    return any(last.get("sticks", {}).values()) or bool(last.get("buttons"))


def draw_input(frame, last):
    """input_text along the bottom of a wrist frame, red while the input moves the arm."""
    import cv2
    colour = (0, 0, 255) if moving(last) else (0, 200, 0)
    cv2.putText(frame, input_text(last), (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)


def warn_off_centre(gamepad, session, tile_name):
    """Say so if a stick rests off centre as the gamepad takes over: a thumb on it, or drift, moves the arm."""
    off = gamepad.off_centre() if hasattr(gamepad, "off_centre") else {}
    for side, (x, y) in off.items():
        print(f"  {side} stick reads ({x:+.2f}, {y:+.2f}) untouched? — let go of it, or raise --deadzone if it drifts")
    if off:
        session.event("stick_off_centre", tile=tile_name, sticks=off)


# 2026-10-28: a resting thumb read 0.22-0.44 of full travel (median 0.37) and XLeRobot's 0.15 let it pull the
# arm 87mm; at 0.35 that is 11mm. Deliberate gentle pushes read 0.35-0.40 too, so no deadzone separates them:
# the window's input line (draw_input) and the off-centre warning are what show it. Every script that hands
# over the gamepad uses it (collect_corrections, record, bench's teach-discard); --deadzone where offered.
DEADZONE = 0.35
EXCLUSIVE_AXES = [("rx", "ry")]       # wrist roll / height
TAKEOVER_KEY = 305                    # evdev BTN_EAST: the rightmost face button (A), probed on the ZhiXu pad
# The residual policy's full takeover (scripts/rl_train.py --residual), where A nudges instead: evdev BTN_SOUTH, the bottom
# face button (B on the Switch layout) as Linux names Nintendo-layout pads. Not probed on the ZhiXu pad yet:
# rl_train.py --takeover-button takes another code (XLeRobot's teleop scripts' --probe prints what a press sends)
FULL_TAKEOVER_KEY = 304

# 2026-10-28: at the far row the wrist is within a few mm of XLeRobot's reach limit (l1 + l2 less its
# margin, in the arm's plane) at the tile, WW past it. Pushing out there does nothing, and lowering at
# the limit slides the gripper back toward the base along the reach circle: it looked like a sag.
REACH_WARNING_M = 0.008


def reach_left_m(x, y):
    """How far the wrist can still reach out (m, in XLeRobot's arm plane) with the jaws pointing straight
    down at the grasp point over (x, y); negative past the gamepad's reach, None if the IK refuses."""
    q, _ = kinematics.hover_command(x, y, 0.0, 0.0)
    if q is None:
        return None
    _, ee = _load_xlerobot()
    kin = ee.SO101Kinematics()
    px, py = kin.forward_kinematics(q["shoulder_lift"], q["elbow_flex"])
    return kin.l1 + kin.l2 - ee.REACH_MARGIN - math.hypot(px, py)


def warn_if_at_reach(x, y, log=print):
    """A line saying how to work a tile at the edge of the gamepad's reach, if it's there."""
    left = reach_left_m(x, y)
    if left is not None and left < REACH_WARNING_M:
        log(f"  at the edge of the gamepad's reach ({left * 1000:+.0f}mm left at the tile): tilt the jaws forward "
            f"with L/R rather than pushing out; at full reach, lowering slides the arm back toward the base")


class GamepadTeleop:
    """Drives an Arm from the gamepad. start() seeds from the arm's *commanded* pose — seeding from
    the measured (sagged) pose re-commands the arm lower and it drops at takeover."""

    deadzone = None             # None: XLeRobot's (0.15)
    takeover_key = TAKEOVER_KEY
    left_stick_max_mm_s = LEFT_STICK_MAX_MM_S
    roll_follows_pan = False

    def __init__(self, device=None, commit_s=0.1, locked_sticks=(), locked_buttons=(), deadzone=DEADZONE,
                 left_stick_max_mm_s=LEFT_STICK_MAX_MM_S, takeover_key=TAKEOVER_KEY, roll_follows_pan=False):
        """deadzone: of the sticks' travel (0-1), round, as XLeRobot shapes it; None keeps XLeRobot's.
        left_stick_max_mm_s: the left stick's top speed at the jaws, 0 for none (cap_sticks). takeover_key: the evdev code
        of the button that takes the arm (A; the residual policy's training moves it, A nudging there). roll_follows_pan: the
        wrist turns back as the arm pans, so the jaws keep their heading over the mat, as the hover's IK holds it."""
        self.roll_follows_pan = roll_follows_pan
        self.left_stick_max_mm_s = left_stick_max_mm_s
        self.takeover_key = takeover_key
        self.utils, self.ee = _load_xlerobot()
        self.pad = self.utils.Gamepad(self.utils.find_gamepad(device))
        self.deadzone = deadzone
        if deadzone is not None:
            self.pad = DeadzonePad(self.pad, self.utils.shape_stick, deadzone)
        self.sticks = CommittedSticks(self.pad, commit_s, self.utils.STICK_CODES, disabled=locked_sticks,
                                      exclusive=EXCLUSIVE_AXES)
        self.locked_buttons = set(locked_buttons)
        self.speed_index = self.ee.DEFAULT_SPEED_INDEX
        self.teleop = None

    @property
    def name(self):
        return f"{self.pad.device.name} ({self.pad.device.path})"

    def start(self, arm):
        self.teleop = self.ee.EETeleop(self.ee.SO101Kinematics(), arm.commanded(), arm.joint_limits())
        self.sticks.reset()
        self.pad.just_pressed(self.pad.pressed())     # a button held while waiting isn't a new press
        self.roll_start = (self.teleop.targets["wrist_roll"], self.teleop.targets["shoulder_pan"])
        self.roll_trim = 0.0

    def arm_takeover(self):
        """Before a DAgger episode: a takeover button already held now (e.g. since the hover) won't count."""
        self._takeover_held = self.takeover_down()

    def takeover_down(self):
        return self.takeover_key in self.pad.device.active_keys()

    def takeover_pressed(self):
        """A fresh press of the takeover button (the pad's rightmost face button, A on this layout, unless takeover_key). Only
        that: on 2026-10-28 "any stick or key" took over at t=0 again and again, the sticks drifting past
        the deadzone or a key reading held, and A/B/X/Y aren't teleop controls, so A can't move the arm."""
        down = self.takeover_down()
        pressed = down and not getattr(self, "_takeover_held", False)
        self._takeover_held = down
        return pressed

    def step(self, arm, dt):
        """Read the pad, send the next command, return it."""
        self.sticks.tick(dt)
        buttons = self.pad.pressed() - self.locked_buttons
        new = self.pad.just_pressed(buttons)
        if "plus" in new or "minus" in new:
            self.speed_index = min(max(self.speed_index + ("plus" in new) - ("minus" in new), 0),
                                   len(self.ee.SPEED_LEVELS) - 1)
            print(f"  speed {self.ee.SPEED_LEVELS[self.speed_index]:.2f}x (at the jaws, at most: left stick "
                  f"{self.left_stick_max_mm_s or 'uncapped'} mm/s, height {HEIGHT_MAX_MM_S:.0f} mm/s)")
        measured = arm.measured()
        level = self.ee.SPEED_LEVELS[self.speed_index]
        tool = kinematics.tool_point(self.teleop.targets)
        sticks = cap_sticks({name: self.sticks.stick(name) for name in self.sticks.stick_names}, level,
                            math.hypot(tool[0] - kinematics.SHOULDER_PAN_X, tool[1]), self.ee,
                            left_mm_s=self.left_stick_max_mm_s)
        roll = self.teleop.targets["wrist_roll"]
        targets = self.teleop.update(measured, types.SimpleNamespace(stick=sticks.__getitem__), buttons, level, dt)
        if self.roll_follows_pan:
            targets["wrist_roll"] = self._followed_roll(arm, targets, roll, measured, "home" in buttons)
        command = {j: float(v) for j, v in targets.items()}
        arm.send(command)
        # what this step read, for handoff_trace: the sticks as they reached the arm (after the commit delay and
        # the speed cap), and raw, before the deadzone (how far off centre a resting thumb or a drifting stick sits)
        self.last = {"measured": measured, "buttons": sorted(buttons), "sticks": sticks, "raw": self.raw_sticks()}
        return command

    def _followed_roll(self, arm, targets, before, measured, home):
        """The roll that keeps the jaws' heading: the start's, turned by the pan since, plus the stick's trim. Worked out
        from the start each step, so what a limit holds back is still there when the pan comes back."""
        start_roll, start_pan = self.roll_start
        followed = start_roll + targets["shoulder_pan"] - start_pan
        if home:            # home walks pan and roll back together itself
            self.roll_trim = targets["wrist_roll"] - followed
            return targets["wrist_roll"]
        stick = targets["wrist_roll"] - before                # what the stick turned it by, this step
        self.roll_trim += stick
        low, high = arm.joint_limits()["wrist_roll"]
        low, high = max(low, -ROLL_LIMIT_DEG), min(high, ROLL_LIMIT_DEG)
        roll = min(max(followed + self.roll_trim, min(low, start_roll)), max(high, start_roll))
        lead = self.ee.MAX_TARGET_LEAD      # no further ahead of the wrist than XLeRobot lets a command run
        roll = min(max(roll, measured["wrist_roll"] - lead), measured["wrist_roll"] + lead)
        # the stick's turn that a clamp threw away isn't banked, or reversing would do nothing until it unwound; what the
        # pan's turn lost stays owed
        lost = followed + self.roll_trim - roll
        if lost * stick > 0:
            self.roll_trim -= math.copysign(min(abs(lost), abs(stick)), stick)
        return roll

    def raw_sticks(self):
        return {name: raw_stick(self.pad, name) for name in self.sticks.stick_names if name not in self.sticks.disabled}

    def off_centre(self, fraction=0.5):
        """Sticks resting at least `fraction` of the deadzone off centre: {"left"/"right": (x, y) raw}. Said at the
        handoff, so a thumb on a stick (or a drifting one) is known before it moves the arm."""
        deadzone = self.deadzone if self.deadzone is not None else self.utils.STICK_DEADZONE
        raw = self.raw_sticks()
        out = {}
        for side, name in (("l", "left"), ("r", "right")):
            x, y = raw.get(f"{side}x", 0.0), raw.get(f"{side}y", 0.0)
            if (x or y) and (x * x + y * y) ** 0.5 >= fraction * deadzone:
                out[name] = (round(x, 2), round(y, 2))
        return out

    def close(self):
        self.pad.device.close()


def nudge_change(sticks, rate, dt):
    """What the sticks move the residual policy's correction by in dt (m, m, m, deg), from the person's place behind the
    arm, as teleop's sticks move the jaws: left stick up further out (+x), right to the arm's right (-y; +y is its left);
    right stick up higher, sideways the wrist's roll (as teleop turns it). A full push moves it `rate` per second (m/s, m/s,
    m/s, deg/s), a lighter one that fraction: the sticks are already past the deadzone and committed."""
    import numpy as np
    push = np.array([sticks.get("ly", 0.0), -sticks.get("lx", 0.0), sticks.get("ry", 0.0), -sticks.get("rx", 0.0)])
    return np.clip(push, -1.0, 1.0) * np.asarray(rate, float) * dt


class Nudger:
    """A on the pad as the residual policy's nudge (mahjong/rl_residual.py's `nudger`): ACT keeps driving and the sticks move
    the correction, slowly (`rate`: rl_residual.NUDGE_RATE, 10mm/s at the jaws), held where they leave it. The sticks are
    `teleop`'s: the 0.35 deadzone, the 0.1s commit, height or roll and never both. teleop: a GamepadTeleop whose own
    takeover button isn't A."""

    def __init__(self, teleop, rate, key=TAKEOVER_KEY):
        if teleop.takeover_key == key:
            raise ValueError("the nudge and the full takeover need different buttons")
        self.teleop, self.rate, self.key = teleop, rate, key
        self.last = {}
        self._held, self._fresh = False, True

    def arm_takeover(self):
        """As the episode starts: A already held isn't a press. The sticks start from rest."""
        self._held = self.key in self.teleop.pad.device.active_keys()
        self._fresh = True

    def toggle_pressed(self):
        """A fresh press of A: nudging starts, or hands the correction back."""
        down = self.key in self.teleop.pad.device.active_keys()
        pressed = down and not self._held
        self._held = down
        if pressed:
            # a stick held before the press counts from the nudge's first frame. Not here: an A during a full takeover is
            # asked too (and ignored), and resetting the sticks then would pause the person's drive
            self._fresh = True
        return pressed

    def change(self, dt):
        """What the sticks move the correction by this frame (m, m, m, deg)."""
        sticks = self.teleop.sticks
        if self._fresh:
            self._fresh = False
            sticks.reset()
            for side, (x, y) in self.teleop.off_centre().items():
                print(f"  {side} stick reads ({x:+.2f}, {y:+.2f}) untouched? — let go of it")
        sticks.tick(dt)
        values = {name: sticks.stick(name) for name in sticks.stick_names}
        self.last = {"sticks": values, "raw": self.teleop.raw_sticks(), "buttons": []}
        return nudge_change(values, self.rate, dt)
