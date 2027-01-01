"""A scripted pick of one face-down tile: line up over it, straight down, close once, lift. No learning (Gate 2).

The same Picker drives the simulator (sim_twin/rl/scripted.py) and, through ScriptedPick, the arm. It knows what the arm knows: where the
scan saw the tile, and its own joint readings. Its order can't be changed by anything it reads:

    line up -> settle -> down -> feel -> ease -> close -> check -> lift -> hold     (or, closed on nothing: lift and give up)

- The jaws close once and never open again: there is no way back from `close`.
- It closes low: the arm loses tiles gripped more than 5 mm up (sim_twin/rl/README.md, Gate 1). The last few mm are slow, until its readings say
  CLOSE_UP_M or stop following (it's on something), then the push is eased off. Stopped over CLOSE_MOST_M it goes down again: twice at one height is the mat,
  and anything else sends it back up without closing.
- A tile on another (level_m) is the same pick a tile's thickness higher, and every height here is over the level it lies on. There's no mat under its
  jaws, only the tile it lies on beside them: it stops by its readings alone, and never closes low enough to take both. Beside a higher stack
  (beside_m) it lines up over that.
- Heights and places are the jaws' own (real_hovers.jaws: true joints over the mat as the jaws touch it), not the pincer tip's by FK.

The servos stop short of their commands by an amount that depends on the joint and the way it came (servo_response.py), so the command carries
that gap: taken at the hover, corrected from the readings once over the tile; the feel goes on until the readings, not the command, are low.
"""
import json
from pathlib import Path

import numpy as np

from . import config, kinematics
from .motion_watch import ROLL_LIMIT_DEG

J = config.JOINTS
CLOSE_UP_M, CLOSE_MOST_M = 0.003, 0.004     # where it closes; the most it accepts (5 mm is where the arm starts losing tiles)
NARROW = 18.5                   # the jaws' reading on the way down: the wide end of v18/v19's in 38 good picks (15-19), so they pass between the neighbours
OVER_M = 0.034                  # it lines up at least this high: open jaws clear the tile tops
ASIDE_M = -0.004                # toward the moving jaw from the tile's middle: open, the fixed jaw's face is where the tile's side will be, so the
                                # jaws go down this far the other way, and the close slides the tile onto it
ARM_ASIDE_M = 0.0               # the same on the arm, whose tiles are known by where the jaws closed on them (scan_map), after that slide. 37 good
                                # picks went down 2 mm toward the moving jaw of the scanned tile (p10-90: 4 to -1), 8 misses 4 mm (7 to 1)
TURNED_ASIDE_M = 0.003          # scan_map has that slide in it, across the demos' tiles as they lay: fixed to the mat, where it should turn with the jaws. Unturned
                                # nothing changes; turned, the jaws' aim moves by this much of the difference (turned_shift). 19 turned and straight picks of
                                # 2026-12-27 fit 4.3 mm, ASIDE_M is 4; 3 is the owner's, to try first. 0: off
TOP_UP_M = 0.0045               # where it closes on a tile lying on another
TOP_FEEL_MM_S, TOP_LAG_S = 20.0, 0.05       # no mat to feel for: it keeps its pace, as a joint that slows down catches, and stops this much time ahead
TOP_LOW_M = 0.003               # this far under that, by the readings, it comes back up first: a joint that caught lets go and drops the jaws a few mm more,
RAISE_MOST_M = 0.012            # which the mat stops and a stack doesn't. At most this much more command in a pick
LOW_MOST_M = 0.0015             # a tile on another: lower than this under its grasp point the jaws are beside the one under it too, and take both (v18 did
                                # at 7-10 mm under, v20 never at 0-5 over: the L2 draws of 2026-12-25 and 12-26)
LIFT_M = 0.085                  # over the mat, whatever the tile lay on. The bench wants 60 mm (policy.LIFTED_M) by its own measure, which reads up to 10 mm less than this one
ALIGN_MM_S, DOWN_MM_S, LIFT_MM_S = 30.0, 28.0, 60.0
ALIGN_DEG_S = 15.0
SETTLE_STEPS, SETTLES = 8, 7    # wait this long at each correction, at most this many
OFF_MOST_M = 0.005              # still further off the line down than this after them: it doesn't go down
NEAR_UP_M, TOP_NEAR_UP_M = 0.001, 0.002     # so far over where it closes it still does; on a tile lying on another it stops a little ahead
OVER_NEAR_M, OVER_NEAR_UP_M = 0.003, 0.004   # over the tile: its height there matters little, and joints that catch shake it off again if it fusses
FEEL_FROM_M, FEEL_MM_S, FEEL_PAST_M = 0.006, 10.0, 0.010    # slow from this far over the close, by the command; at most this far under it: 7 mm
                                                            # under the mat, about the deepest command of the 37 good picks (6.6)
FELL_M = 0.0004                 # less than this is no movement
PUSH_LOW_M, PUSH_HIGH_M = 0.003, 0.006      # on something: the command (with _follow's push) went this much lower and the readings nowhere. By the mat; and
                                # higher up, where a stuck joint is likely (they catch for up to 1.5 deg: 5 of the arm's first 8 picks stopped 5-14 mm up,
                                # sessions/20261227_003026_scripted)
BEGUN_M = 0.0015                # the jaws are on their way down once the readings have fallen this far
OFF_MAT_M = 0.010               # higher than this they can't be on the mat
AGAIN_M = 0.001                 # the push after a stop goes this far past the last one, no more: it may be a tile's top
AIR_M, PUSH_AIR_M = 0.025, 0.018        # higher than this nothing on a flat mat can be under the jaws (a tile's top is at 12-22 mm): a joint is stuck, and it
                                # takes this much before the script believes otherwise
# A moving joint's command less its reading, going up and going down (degrees; the medians of 36 picks on the arm, 2026-12-27). The gap between the
# two is what a joint has to be led across before it turns: 3.7 deg for the lift, which hangs back at the hover as often as not
RUN_UP = np.array([0.1, -0.35, 0.2, 1.5, 1.7])
RUN_DOWN = np.array([-0.95, -4.05, -1.9, -0.9, -0.9])
TURNS_DEG = 0.3                 # a joint that moves less than this over a phase keeps the lead it has
LEAD_DEG_S, LEAD_S = 12.0, 0.3  # how fast the lead changes over; before going down the command waits this long for it
FOLLOW, FOLLOW_MOST_DEG, FOLLOW_LAG = 0.10, 2.0, 3      # a joint still behind its path gets this share of the miss more each step, up to this
FOLLOW_WHILE_M = 0.002          # only while the jaws are going down: within this much command of their last fall
EASE_M, EASE_STALLED_M, EASE_STEPS = 0.0008, 0.003, 8
MAT_AGREE_M, MAT_MOST_M = 0.001, 0.0065      # stopped twice within this of each other, no higher than this by the readings: that's the mat, whatever
                                            # they say (they can be 4 mm out; the next thing it could be on is a tile's top, 15 mm up)
FEELS = 3                       # it goes on down this often if it stopped too high: the joints stick for a moment, and that isn't the mat
MET_FROM, MET_TO, MET_STEPS = 15.0, 4.0, 7      # met_nothing: the jaws' readings, and the most steps between them
CLOSE_PCT_S, CHECK_STEPS = 60.0, 12
ON_TILE_PCT, LET_GO_PCT = 14.0, 2.0      # the jaws read 11-13 on a tile; this much wider than the most of that, they've let go
MOST_STEP_DEG = 1.5             # no joint's command moves more than this in a step


def along(true):
    """Which way the jaws' faces run over the mat, degrees: a held tile's long side. They close across it, along the tool's z."""
    y = kinematics.forward(true)[1][:2, 1]
    return float((np.degrees(np.arctan2(y[1], y[0])) + 90) % 180 - 90)


def path_to(read, xy, up, heading):
    """The joint readings with the jaws' centre over xy (the simulator's frame, the arm's true one), `up` over the grasp point on the mat, turned
    by heading_deg; None out of reach. read: unused start, for the gripper."""
    from sim_twin.rl import real_hovers as rh
    aim, tip, turn = np.array(xy, dtype=float), up + 0.003, heading
    for _ in range(8):
        q, _ = kinematics.hover_command(float(aim[0]), float(aim[1]), float(tip), float(read[5]), heading_deg=turn)
        if q is None:
            return None
        q = np.array([q[j] for j in J])
        true = rh.true_joints(q)
        centre, height = rh.jaws(true)
        miss, skew = np.asarray(xy) - centre, heading - along(true)
        if np.hypot(*miss) < 0.0004 and abs(up - height) < 0.0004 and abs(skew) < 0.3:
            return q
        aim, tip, turn = aim + miss, tip + up - height, turn + skew
    return None


def scan_map():
    """(R, t, degrees): the scan's xy (the layouts' frame) to the simulator's, and how far it turns: the layout's spots against where the
    demos' closes put them (real_hovers.json), moved as one piece."""
    from sim_twin import spec
    from sim_twin.replay import rigid_fit
    real = json.loads(spec.REAL_HOVERS.read_text())
    layouts = json.loads(config.LAYOUTS.read_text())            # not layout.load: it needs cv2, which Isaac's venv has not
    spots = {s["id"]: s["xy"] for s in layouts[real["layout"]]["spots"]}
    names = sorted(spots)
    R, t = rigid_fit(np.array([spots[n] for n in names]), np.array([real["spots"][n] for n in names]))
    return R, t, float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def turned_shift(deg):
    """How far (x, y, m, the simulator's frame) the jaws' aim moves for a tile lying at `deg` there, for the slide scan_map holds fixed to the mat:
    taken out as the demos' tiles lay, put back as this one does. The moving jaw (the tool's +z) is on the right of the way the tile points."""
    def moving_jaw(d):
        return np.array([np.sin(np.radians(d)), -np.cos(np.radians(d))])
    from sim_twin import spec
    laid = json.loads(spec.REAL_HOVERS.read_text())["yaw_deg"]
    return TURNED_ASIDE_M * (moving_jaw(laid) - moving_jaw(deg))


def met_nothing(readings):
    """Whether the jaws shut without a tile between them at any moment, by their readings through a pick (in order). Empty, they went from MET_FROM to MET_TO
    in 6 steps (3 of 3 on the arm); on a tile they slow at about 10 and stop at 7 (245 closes), so one squeezed out of them takes longer, or shows a pause."""
    shut = np.asarray(readings, dtype=float)
    end = np.flatnonzero(shut < MET_TO)
    if not len(end):
        return False
    wide = np.flatnonzero(shut[:end[0]] >= MET_FROM)
    return bool(len(wide) and end[0] - wide[-1] - 1 <= MET_STEPS)


class Picker:
    """One pick. start() once at the hover, then step() 30 times a second: the readings in, the command out (config.JOINTS order)."""

    def __init__(self, tile_xy, tile_deg, close_up_m=None, aside_m=ASIDE_M, narrow=NARROW, level_m=0.0, beside_m=0.0):
        """level_m: how far over the mat the tile lies (on another: its thickness); beside_m: how far the tiles around it stand over its own top."""
        self.tile, self.deg, self.close_up = np.array(tile_xy, dtype=float), float(tile_deg), (TOP_UP_M if level_m else CLOSE_UP_M) if close_up_m is None else close_up_m
        self.aside, self.narrow, self.level, self.beside = aside_m, narrow, level_m, beside_m
        self.phase, self.why = "new", None

    def start(self, reading, command):
        """The path, from this hover. False if some of it is out of reach."""
        from sim_twin.rl import real_hovers as rh
        reading, command = np.array(reading, dtype=float), np.array(command, dtype=float)
        self.gap = command - reading                    # what the servos hang short by, kept on every command
        self.gap[5] = 0.0
        self.push = np.zeros(5)
        self.sent, self.open = command, float(command[5])
        across = np.radians(self.deg + 90.0)
        side = np.array([np.cos(across), np.sin(across)])
        q = rh.true_joints(reading)
        centre, height = rh.jaws(q)[0], self._height(reading)
        side = side if side @ kinematics.forward(q)[1][:2, 2] > 0 else -side       # toward the moving jaw: the tool's +z
        want, over = self.tile + self.aside * side, max(OVER_M + self.beside, height)

        def at(up, xy=want):
            return path_to(command, xy, up + self.level, self.deg)
        self.over = at(over)
        n = int(np.ceil((over - self.close_up) / 0.006))
        self.down = [at(u) for u in np.linspace(over, self.close_up + FEEL_FROM_M, n + 1)]
        low = np.linspace(self.close_up + FEEL_FROM_M, self.close_up - FEEL_PAST_M, 7)
        self.low = self.down + [at(u) for u in low[1:]]         # every height from over the tile to the deepest command
        self.low_up = np.append(np.linspace(over, low[0], n + 1), low[1:])
        self.up_m = np.linspace(self.close_up, LIFT_M - self.level, 8)
        self.up = [at(u) for u in self.up_m]
        if self.over is None or any(p is None for p in self.down + self.low + self.up):
            self.phase, self.why = "gave up", "out of reach"
            return False
        roll = max((p[4] + self.gap[4] for p in [self.over, *self.low, *self.up]), key=abs)
        if abs(roll) > ROLL_LIMIT_DEG:          # it would be cut short there, and the jaws go down crooked
            self.phase, self.why = "gave up", f"the wrist would have to roll to {roll:.0f} degrees, past its {ROLL_LIMIT_DEG:.0f}: straighten the tile"
            return False
        self.want_xy = want
        turn = np.abs(self.over[:5] - reading[:5]).max()
        self._go("align", [reading, self.over], max(1000 * np.hypot(*(want - centre)) / ALIGN_MM_S, 1000 * abs(over - height) / ALIGN_MM_S,
                                                    turn / ALIGN_DEG_S, 0.4))
        self.over_m = over
        return True

    def _lead(self, points, i):
        """Turn each joint's lead (gap) toward what it takes going the way the path goes next from point i."""
        ahead = np.array(points[min(i + 1, len(points) - 1)])[:5] - np.array(points[min(i, len(points) - 2)])[:5]
        ahead = np.where(np.abs(np.array(points[-1])[:5] - np.array(points[0])[:5]) < TURNS_DEG, 0.0, ahead)
        want = np.where(ahead > 0.02, RUN_UP, np.where(ahead < -0.02, RUN_DOWN, self.gap[:5]))
        self.gap[:5] += np.clip(want - self.gap[:5], -LEAD_DEG_S / config.FPS, LEAD_DEG_S / config.FPS)
        self.run = want

    def _go(self, phase, points, seconds):
        self.phase, self.points, self.steps, self.k = phase, np.array(points), max(int(round(seconds * config.FPS)), 1), 0
        self.target = self.points[0]

    def _lift(self, reading, why=None):
        """Straight up from where it is: never down to the close's height first."""
        self.why = why or self.why
        h = self._height(reading)
        self._go("lift", [self.target] + [q for u, q in zip(self.up_m, self.up, strict=True) if u > h + 0.002 or u == self.up_m[-1]],
                 1000 * max(self.up_m[-1] - h, 0.02) / LIFT_MM_S)

    def _follow(self, reading, joints):
        """More push for the joints that lag their path by more than the servos' own delay."""
        self.asked.append(self.target[:5].copy())
        asked = self._asked_up()
        if len(self.asked) > FOLLOW_LAG and self.falling and (self.lowest_at - asked < FOLLOW_WHILE_M or not self.begun) and asked > self.close_up - FEEL_PAST_M:
            # held by something, or as deep as it may go, more push would only build up
            miss = self.asked[-1 - FOLLOW_LAG] - reading[:5]
            for i in joints:
                if abs(miss[i]) > 0.3:
                    self.push[i] = np.clip(self.push[i] + FOLLOW * np.clip(miss[i], -1.5, 1.5), -FOLLOW_MOST_DEG, FOLLOW_MOST_DEG)

    def _asked_up(self):
        """Where the last command would put the jaws with nothing in the way: less each joint's lead."""
        return self._height(np.append(self.sent[:5] - self.run, self.sent[5]))

    def _most(self, up):
        """How much lower the command goes with the jaws staying at `up` before they're on something."""
        if up > AIR_M + self.beside:
            return PUSH_AIR_M
        return PUSH_LOW_M if up < MAT_MOST_M and self.phase != "down" and not self.level else PUSH_HIGH_M

    def _on_something(self, reading):
        """The command has gone that much lower since the readings last fell."""
        up, asked = self._height(reading), self._asked_up()
        if self.lowest is None:         # the way down starts here
            self.lowest, self.lowest_at, self.begun, self.most = up, asked, False, self._most(up)
        elif up < self.lowest - (FELL_M if self.begun else BEGUN_M):
            self.lowest, self.lowest_at, self.falling, self.begun, self.most = up, asked, True, True, self._most(up)
        return self.lowest_at - asked > self.most        # chosen at the last fall: creeping over a boundary doesn't change it

    def _stop(self, reading, stalled):
        """Low enough, or on something (stalled): ease the push off, then decide."""
        up = self._height(reading)
        self.felt, self.phase, self.k = stalled, "ease", 0
        self.stops += [up] if stalled else []
        self.stopped_at = self._asked_up()
        # on something high the command has run on well under it: most of that comes off too
        self.ease = max(EASE_STALLED_M, up - 0.004 - self.stopped_at) if stalled else 0.0 if self.level else EASE_M

    def _settle(self, phase, up):
        self.phase, self.k, self.tries, self.settle_up = phase, 0, 0, up

    def _missed(self, reading):
        from sim_twin.rl import real_hovers as rh
        centre, height = rh.jaws(rh.true_joints(reading))
        return float(np.hypot(*(self.want_xy - centre))), height - self.level - self.settle_up

    def _height(self, reading):
        from sim_twin.rl import real_hovers as rh
        return rh.jaws(rh.true_joints(reading))[1] - self.level

    def _low(self):
        """The target at command height at_m, between the low points."""
        self.target = np.array([np.interp(-self.at_m, -self.low_up, [p[i] for p in self.low]) for i in range(6)])

    def step(self, reading):
        reading = np.asarray(reading, dtype=float)
        grip, self.k = self.sent[5], self.k + 1
        if self.phase in ("align", "down", "lift"):
            x = min(max(self.k, 0) / self.steps, 1.0)
            on = self.phase == "down" and self.level        # doesn't slow down at the end: it goes on at that pace
            s = (1 - np.cos(np.pi * x / 2) if on else (1 - np.cos(np.pi * x)) / 2) * (len(self.points) - 1)
            i = min(int(s), len(self.points) - 2)
            self.target = self.points[i] + (s - i) * (self.points[i + 1] - self.points[i])
            if self.phase != "align":
                self._lead(self.points, i)
            if self.k >= self.steps:
                if self.phase == "align":
                    grip = min(grip, self.narrow)
                    self._settle("settle over", self.over_m)
                elif self.phase == "down":
                    self.phase, self.k, self.at_m = "feel", 0, self.close_up + FEEL_FROM_M
                else:
                    self.phase = "hold" if self.why is None else "gave up"
            if self.phase == "down" and self.k >= 0:            # led; the readings stop while the command goes on: on a tile, or a neighbour
                self.at_m = float(np.interp(s, range(len(self.points)), self.low_up[:len(self.points)]))        # _stop eases from it
                if self._on_something(reading):
                    self._stop(reading, True)
                else:
                    self._follow(reading, range(5))
            if self.phase == "lift":            # it was for the way down
                self.push *= 0.9
            if self.phase == "align":           # narrowed by the time it's over the tile, never wider than it came
                grip = min(grip, self.open + (self.narrow - self.open) * min(self.k / self.steps, 1.0))
        elif self.phase == "settle over":
            if self.k >= SETTLE_STEPS:
                off, high = self._missed(reading)
                if (off > OVER_NEAR_M or abs(high) > OVER_NEAR_UP_M) and self.tries < SETTLES:
                    self.gap[:5] += np.clip(self.target[:5] - reading[:5], -2.0, 2.0)
                    self.tries, self.k = self.tries + 1, 0
                elif off > OFF_MOST_M:
                    self._lift(reading, f"still {1000 * off:.0f} mm off the tile after lining up: not going down")
                else:
                    self.asked, self.stops, self.feels, self.raises, self.raise_to, self.push, self.lowest = [], [], 1, 0, None, np.zeros(5), None
                    self.falling = True
                    self._go("down", self.down, 1000 * (self.over_m - self.close_up) / DOWN_MM_S)
                    self.k = -int(LEAD_S * config.FPS)
        elif self.phase == "feel":
            up = self._height(reading)
            stalled = self._on_something(reading)
            deepest = min(self._asked_up(), self.at_m) <= self.close_up - FEEL_PAST_M       # as deep as it may push
            pace = TOP_FEEL_MM_S if self.level and self.feels == 1 else FEEL_MM_S
            low = up <= self.close_up + (TOP_LAG_S * pace / 1000 if self.level else 0.0)
            if low or stalled or deepest:
                self._stop(reading, not low)
            else:
                self.at_m -= pace / 1000 / config.FPS
                self._low()
                self._lead(self.low, max(int(np.searchsorted(-self.low_up, -self.at_m)) - 1, 0))
                self._follow(reading, range(5) if up > OFF_MAT_M or self.level else (0, 2, 3, 4))      # near the mat the lift is what feels for it
        elif self.phase == "ease":
            if self.k <= EASE_STEPS // 2:
                self.at_m += self.ease / (EASE_STEPS // 2)
                self._low()
            elif self.k >= EASE_STEPS:
                up = self._height(reading)
                twice = len(self.stops) > 1 and abs(self.stops[-1] - self.stops[-2]) < MAT_AGREE_M
                mat = twice and self.stops[-1] < MAT_MOST_M and not self.level
                if self.level and up < self.close_up - TOP_LOW_M and self.raises < FEELS:
                    self.phase, self.raises = "raise", self.raises + 1
                    self.raise_to = self.raise_to or self.at_m + RAISE_MOST_M
                elif self.level and up < LOW_MOST_M:
                    self._lift(reading, f"{-1000 * up:.1f} mm too low: it would take the tile underneath as well")
                elif up <= max(CLOSE_MOST_M, self.close_up + (TOP_NEAR_UP_M if self.level else NEAR_UP_M)) or mat:
                    self.phase, self.k = "close", 0
                elif self.feels < FEELS and not twice:
                    self.phase, self.feels = "feel", self.feels + 1
                    self.lowest, self.lowest_at = up, self.stopped_at + self._most(up) - AGAIN_M
                    self.most = self._most(up)
                    self.asked, self.falling, self.begun = [], False, True
                else:
                    self._lift(reading, f"stopped {1000 * up:.1f} mm up: too high to close")
        elif self.phase == "raise":
            if self._height(reading) >= self.close_up - TOP_LOW_M / 2 or self.at_m >= self.raise_to:
                self.phase, self.k, self.ease = "ease", 0, 0.0
            else:
                self.at_m += FEEL_MM_S / 1000 / config.FPS
                self._low()
                self._lead(self.low[::-1], max(int(np.searchsorted(self.low_up[::-1], self.at_m)) - 1, 0))
        elif self.phase == "close":
            grip = max(grip - CLOSE_PCT_S / config.FPS, 0.0)
            if grip == 0.0:
                self.phase, self.k = "check", 0
        elif self.phase == "check" and self.k >= CHECK_STEPS:
            if reading[5] <= config.HOLDING_MARGIN:
                self.why = f"closed on nothing (the jaws read {reading[5]:.1f})"
            self._lift(reading)
        aim = np.append(self.target[:5] + self.gap[:5] + self.push, grip)
        aim[:5] = self.sent[:5] + np.clip(aim[:5] - self.sent[:5], -MOST_STEP_DEG, MOST_STEP_DEG)
        self.sent = aim
        return aim

    @property
    def ended(self):
        """It gave up, and is back up."""
        return self.phase == "gave up"


ROLL_ROOM_DEG = 2.0             # cant_reach: what the wrist hangs short by isn't known before the hover
TURN_BACK_DEG = 82.0            # a tile looks the same turned round: past this the jaws take it the other way about, where the wrist has more roll left


def jaws_yaw(yaw_deg):
    """The turn the jaws take a tile at, lying anywhere at yaw_deg (lay.any_turn)."""
    return yaw_deg - 180.0 if yaw_deg > TURN_BACK_DEG else yaw_deg


def refused_by(run):
    """Why the script never left its hover in this run (policy.run's result), or None. It's no attempt then, unless a person took over."""
    return run.get("refused") if run.get("takeover_step") is None else None


class ScriptedPick:
    """A Picker in a policy's place in policy.run: the camera's stops, the joint limits, the stop once held and lifted, Esc and the cap are ACT's.
    aim() names the tile before each pickup (scripts/run_scripted.py). The wrist picture isn't steered by, only
    looked at once the pick is over (wrist_shadow.py)."""
    kind, id = "script", "scripted_pick"
    HOVER_POLICY = "pickup_mat_cl_v19"          # starts from its hover: the opening and height the simulator's starts are drawn around

    def __init__(self, sim=False):
        from .policy import spec
        self.spec = {"repo": "mahjong/scripted_pick.py", "kind": self.kind, "hover": dict(spec(self.HOVER_POLICY)[1]["hover"])}
        self.sim, self.tile, self.picker, self.stack, self.shift = sim, None, None, {}, np.zeros(2)
        from .wrist_shadow import Drift
        self.drift = Drift()            # this run's grips, for drift_guard.grips_ok
        self.refusal = None             # why the last pick never left its hover. Kept past reset: policy.run resets as it ends
        self.hover["turned"] = False

    @property
    def hover(self):
        return self.spec["hover"]

    def aim(self, scan_xy, yaw_deg, level_m=0.0, beside_m=0.0):
        """The tile the scan saw (its xy in the layouts' frame) and how it lies (the layout's yaw there); level_m, beside_m: Picker's."""
        self.stack, self.shift, self.refusal = {"level_m": level_m, "beside_m": beside_m}, np.zeros(2), None
        if self.sim:            # the bench's sim arm has no gap between what the camera and the arm take for a place
            from sim_twin.rl import real_hovers as rh
            q, _ = kinematics.hover_command(*scan_xy, 0.0, 26.8, heading_deg=yaw_deg)       # where it closes
            if q is None:       # Picker.start says so
                self.tile = scan_xy, yaw_deg
                return
            self.tile = rh.jaws(rh.true_joints([q[j] for j in J]))[0], yaw_deg
        else:
            R, t, turn = scan_map()
            deg = yaw_deg + turn
            self.shift = turned_shift(deg)
            self.tile = R @ np.array(scan_xy) + t + self.shift, deg

    def cant_reach(self, scan_xy, yaw_deg):
        """Why it wouldn't go down on a tile lying flat there, or "": Picker.start's two refusals, worked out without the arm over it (ROLL_ROOM_DEG sooner)."""
        kept = self.tile, self.stack, self.shift, self.refusal
        self.aim(scan_xy, yaw_deg)
        (xy, deg), (self.tile, self.stack, self.shift, self.refusal) = self.tile, kept
        path = [path_to([0.0] * 5 + [self.hover["gripper"]], xy, up, deg) for up in (OVER_M, CLOSE_UP_M - FEEL_PAST_M, LIFT_M)]
        if any(q is None for q in path):
            return "out of the arm's reach"
        return "turned too far for its wrist" if max(abs(q[4]) for q in path) > ROLL_LIMIT_DEG - ROLL_ROOM_DEG else ""

    def reset(self):
        self.picker = None

    @property
    def ended(self):
        return self.picker is not None and self.picker.ended

    @property
    def refused(self):
        """The last pick never left its hover: out of reach, or past the wrist's roll. Another try would say the same."""
        return self.refusal is not None

    def next_command(self, frame, state, anchor_vec, limits, last_safe):
        from .policy import tip_floor
        if self.picker is None:
            self.picker = Picker(*self.tile, aside_m=ARM_ASIDE_M, **self.stack)
            if not self.picker.start(state, [last_safe[j] for j in J]):
                self.refusal = self.picker.why
                print(f"  script: {self.picker.why}; the arm stays at the hover")
        if not hasattr(self.picker, "points"):
            return dict(last_safe), False
        was = self.picker.why
        command = self.picker.step(state)
        if self.picker.why != was:
            print(f"  script: {self.picker.why}: lifting, without another try")
        sent, floored = tip_floor({j: float(np.clip(command[i], *limits[j])) for i, j in enumerate(J)}, last_safe)       # ACT's floor
        self.picker.sent = np.array([sent[j] for j in J])
        return sent, floored

    def step(self, frame_bgr, state_delta):
        raise NotImplementedError("the script commands from its last command, not the hover: policy.run asks next_command")

    def run(self, arm, camera, trace_dir, **kwargs):
        from . import wrist_shadow
        from .policy import run
        result = run(self, arm, camera, trace_dir, **kwargs)
        seen = wrist_shadow.log(trace_dir, aimed_deg=round(float(self.tile[1]), 1), turned_aside_mm=0.0 if self.sim else 1000 * TURNED_ASIDE_M,
                                **{k: self.stack.get(k, 0.0) for k in ("level_m", "beside_m")})
        if seen["would"] not in ("nothing", "can't tell"):
            print(wrist_shadow.said(seen))
        drifted = self.drift.add(seen, self.tile[0])
        if drifted:
            print(f"  WARNING: {drifted['text']}")
        mine = result.get("takeover_step") is None or self.kept_grip(trace_dir, result["takeover_step"])
        if self.refused:        # not an attempt (refused_by)
            result = {**result, "refused": self.refusal}
        return {**result, "turned_shift_xy": [float(v) for v in self.shift] if mine else [0.0, 0.0]}      # a return takes it out (grip_for_return)

    @staticmethod
    def kept_grip(trace_dir, taken):
        """Whether the grip is still the script's after a person took over at row `taken`: its jaws were on the tile, and never let go of it since. By
        the readings: a tile stops the jaws at 11-13 before the command is down to 5, and holds them there if it comes up a little."""
        with np.load(Path(trace_dir) / "act_trace.npz") as z:
            jaws = z["state"].reshape(-1, 6)[:, 5]        # nothing recorded yet: a flat, empty array
        return bool(taken and jaws[taken - 1] <= ON_TILE_PCT and (jaws[taken:] <= ON_TILE_PCT + LET_GO_PCT).all())
