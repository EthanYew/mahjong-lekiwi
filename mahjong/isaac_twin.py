"""The sim twin's arm, wrist camera and mat for `bench.py --sim --twin LAYOUT`: the bench and a real ACT policy, unchanged,
against the Isaac Lab scene that `sim_twin/scene.py --serve LAYOUT` runs in its own process (Isaac Lab has its own venv).

The two talk over a local socket (multiprocessing.connection). This side speaks lerobot degrees, as the real bus does; the
server adds the arm check's joint offsets and the gripper's shift (both in LAYOUT, from sim_twin/twin.py) before driving
the simulated joints, and takes them off what it reads back, so the bench sees readings like the real arm's.

The clock is the simulation's: `Arm.sleep` steps it. A sleep shorter than one policy step (a step whose inference and
render ran over 1/30 s on the wall) still advances one step, so the policy runs at 30 Hz of simulated time however slow
the render is, and the bench's 50 Hz moves run at 30 Hz (a little slower than on the arm).

Where things are: the layout gives each spot's tile its place in the sim (the arm as measured), and a rigid map from
where the RealSense saw the session's tiles to there (`realsense_to_sim`). The mat reports each tile where the RealSense
would see it, through that map's inverse, and the bench applies the real hover correction (in a --twin run, unlike
--sim), so it hovers where the real bench did: the correction then is the one the reference sessions ran with.
"""
import json
import math
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

from . import config, kinematics, motion_watch
from .arm import Arm, holds_tile
from .sim import GRASP_REACH_M, SimPerception, SimRobot

ADDRESS = ("127.0.0.1", 6011)
AUTHKEY = b"mahjong-twin"
TICK_S = 1 / config.FPS
HELD_ABOVE_M = 0.015        # a tile this far above its resting height is in the jaws: no scan sees it on the mat
MOVED_M, TURNED_DEG = 0.005, 5.0        # a neighbour moved further than this was bumped (step 5's "clean")
ROSE_M = 0.003          # a neighbour that rose further than this was bumped too: lifted on the jaws, or tipped
FLAT_M = 0.002          # a tile further than this above or below its rest isn't lying flat
REST_WITHIN_DEG = 3.0


class TwinClient:
    """One connection to the server: call(op, arg) sends a request and returns its reply (raises the server's error)."""

    def __init__(self, address=ADDRESS, authkey=AUTHKEY, connection=None):
        self.conn = connection if connection is not None else Client(address, authkey=authkey)

    def call(self, op, arg=None):
        self.conn.send((op, arg))
        reply = self.conn.recv()
        if isinstance(reply, dict) and "error" in reply:
            raise RuntimeError(f"sim twin server, {op}: {reply['error']}")
        return reply

    def close(self):
        try:
            self.conn.close()
        except OSError:
            pass


class IsaacRobot(SimRobot):
    """A SimRobot whose joints are the Isaac scene's: same bus shape, and the same motion watchdog on every command."""

    def __init__(self, client, mat=None):
        super().__init__(mat=mat)
        self.client = client
        self.command = {j: float(v) for j, v in client.call("read")["goal"].items()}

    def _read(self, register):
        self._require_connected()
        if register == "Goal_Position":
            return dict(self.command)
        return {j: float(v) for j, v in self.client.call("read")["present"].items()}

    def send_action(self, action):
        self._require_connected()
        previous = dict(self.command)
        for key, value in action.items():
            self.command[key.removesuffix(".pos")] = float(value)
        self.client.call("send", dict(self.command))
        self.holding = holds_tile(self.command["gripper"], self._read("Present_Position")["gripper"])
        self.sent.append(dict(self.command))
        if SimRobot.watching:
            self._watch(previous)
        return action

    def _watch(self, previous):
        """SimRobot's watchdog, against the tiles on the mat now (the sim's, where the RealSense would see them): the
        mat's last scan still has a tile the jaws have since taken, which the simple sim takes off at the grasp."""
        tiles = [self.mat.seen_at(t["xy"]) for t in self.client.call("tiles") if t["above_rest_m"] < HELD_ABOVE_M]
        tool = kinematics.tool_point(self.command)
        if self.holding and tiles:      # the one in the jaws, whatever its height (it is set down near the table)
            tiles.remove(min(tiles, key=lambda xy: math.dist(xy, tool[:2])))
        target = None
        if not self.holding and tiles:
            near = min(tiles, key=lambda xy: math.dist(xy, tool[:2]))
            target = near if math.dist(near, tool[:2]) <= GRASP_REACH_M else None
        for kind, detail in motion_watch.check(previous, self.command, self.holding, tiles, target):
            self.violations.append((kind, detail, len(self.sent) - 1))

    def advance(self, seconds):
        """Arm.sleep: step the simulation, at least one policy step (see the module's note on the clock)."""
        self.client.call("step", max(float(seconds), TICK_S))

    def disconnect(self):
        self.connected = False


class IsaacWristCamera:
    """The wrist camera's frame rendered by the server: 640x480 BGR through the real lens, the real jaws pasted on."""
    simulated = True

    def __init__(self, client):
        self.client = client

    def read(self):
        return True, self.client.call("render")

    def flush(self, frames=10):
        pass

    def release(self):
        pass


class TwinPerception(SimPerception):
    """The RealSense of the twin: every tile on the mat read right, at the place the real bench aimed at for it (see the
    module's note), from the sim's true tile poses at each scan."""

    def __init__(self, client, layout):
        self.client, self.layout = client, layout
        self.robot = None           # connect() sets it: the arm must be out of the way to put tiles back
        self.restore_due = False    # before_pickup() sets it; the next scan puts knocked tiles back
        self.put_back = []          # indices put back since the last attempt (TwinPolicy writes them into twin_truth)
        m = layout["realsense_to_sim"]
        self.R, self.t = np.array(m["R"], float), np.array(m["t"], float)
        super().__init__([(config.BACK, *self.seen_at(s["true_xy"])) for s in layout["spots"]], sees_backs=True)

    def seen_at(self, sim_xy):
        """Where the RealSense would see a tile the sim has at sim_xy."""
        return [float(v) for v in self.R.T @ (np.asarray(sim_xy, float) - self.t)]

    def before_pickup(self):
        """The bench's next scan is the one a pickup aims from (Bench.choose)."""
        self.restore_due = True

    def detect_tiles(self, n_frames=None):
        """A scan. The one before a pickup first puts back the tiles knocked off their spots (the arm at rest, its jaws
        empty), as a person tends the real bench between attempts. Only that one: the scans after a return, a miss or a
        discard see the mat as the arm left it, so landings and knocks are the bench's to judge."""
        rest = self.client.call("tiles")
        if self.restore_due:
            self.restore_due = False
            if self.robot is not None and not self.robot.holding and at_rest(self.robot.command):
                off = off_their_spots(rest, self.layout)
                if off:
                    self.client.call("restore", off)
                    self.put_back += off
                    rest = self.client.call("tiles")
        self.tiles = [{"tile_name": config.BACK, "xy": self.seen_at(t["xy"]), "yaw_deg": t["yaw_deg"]}
                      for t in rest if t["above_rest_m"] < HELD_ABOVE_M]
        return super().detect_tiles(n_frames)

    def grasp(self, tile):          # the sim's physics takes and lets go of tiles
        pass

    def release(self, xy, clearance_m):
        pass


class TwinPolicy:
    """A policy run with the sim's ground truth around it: the tiles' poses before and after, written beside its trace as
    twin_truth.json (which tile rose, and how far each other one moved and turned). Everything else is the policy's."""

    def __init__(self, policy, client, offsets_deg=None, mat=None):
        self.policy, self.client, self.offsets, self.mat = policy, client, offsets_deg or {}, mat

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def run(self, arm, camera, trace_dir, **kwargs):
        before = self.client.call("tiles")
        q = arm.measured()
        tool = kinematics.tool_point({j: v + self.offsets.get(j, 0.0) for j, v in q.items()})[:2]    # in the sim's frame
        self.client.call("mark", {"attempt": Path(trace_dir).name, "at": "start"})
        summary = self.policy.run(arm, camera, trace_dir, **kwargs)
        self.client.call("mark", {"attempt": Path(trace_dir).name, "at": "end"})
        truth = judge_truth(before, self.client.call("tiles"), tool)
        if self.mat is not None:        # tiles put back on their spots before this attempt
            truth["put_back"], self.mat.put_back = sorted(set(self.mat.put_back)), []
        (Path(trace_dir) / "twin_truth.json").write_text(json.dumps(truth) + "\n")
        return summary


def judge_truth(before, after, hover_xy=None):
    """{target, target_xy (the sim's frame, before), lifted_mm, own_moved_mm, neighbours [{index, moved_mm, turned_deg,
    rose_mm}], bumped (any moved past MOVED_M, turned past TURNED_DEG or rose past ROSE_M)} from two `tiles` replies. The target is the tile nearest the jaws at the hover (hover_xy, the
    sim's frame), or without it the one that rose most."""
    rise = [a["above_rest_m"] - b["above_rest_m"] for b, a in zip(before, after, strict=True)]
    target = int(np.argmax(rise)) if hover_xy is None else \
        min(range(len(before)), key=lambda i: math.dist(before[i]["xy"], hover_xy))
    neighbours = []
    for i, (b, a) in enumerate(zip(before, after, strict=True)):
        if i == target:
            continue
        turned = abs((a["yaw_deg"] - b["yaw_deg"] + 180) % 360 - 180)
        neighbours.append({"index": i, "moved_mm": round(math.dist(a["xy"], b["xy"]) * 1000, 2), "turned_deg": round(turned, 2),
                           "rose_mm": round(rise[i] * 1000, 2)})
    bumped = [n["index"] for n in neighbours
              if n["moved_mm"] > MOVED_M * 1000 or n["turned_deg"] > TURNED_DEG or n["rose_mm"] > ROSE_M * 1000]
    return {"target": target, "target_xy": [float(v) for v in before[target]["xy"]], "lifted_mm": round(rise[target] * 1000, 1),
            "own_moved_mm": round(math.dist(before[target]["xy"], after[target]["xy"]) * 1000, 2),
            "neighbours": neighbours, "bumped": bumped}


def off_their_spots(tiles, layout):
    """Indices of the tiles a person would put back before the next pickup, from a `tiles` reply: moved past MOVED_M or
    turned past TURNED_DEG from their spot in the layout, or not lying flat (tipped, or on another). The bench sets a
    picked tile down itself, but one dropped or knocked stayed where it fell in step 5's runs, and later attempts at its
    spot hovered over the wrong place or were skipped."""
    out = []
    for i, (t, s) in enumerate(zip(tiles, layout["spots"], strict=True)):
        turned = abs((t["yaw_deg"] - s["yaw_deg"] + 90) % 180 - 90)    # a face-down tile looks the same turned 180
        if math.dist(t["xy"], s["true_xy"]) > MOVED_M or turned > TURNED_DEG or abs(t["above_rest_m"]) > FLAT_M:
            out.append(i)
    return out


def at_rest(command, within_deg=REST_WITHIN_DEG):
    """Whether a command is at rest or raised rest: where the bench scans the mat before a pickup."""
    return any(max(abs(command[j] - pose[j]) for j in config.ARM_JOINTS) <= within_deg
               for pose in (config.REST_POSE, config.RAISED_REST))


def sag_at(q, layout, nearest=3):
    """{joint: degrees} the real arm reads past command q (lerobot degrees): sim_twin/twin.py's per-spot sag, weighted by
    inverse squared distance from q's tool point to the nearest spots' hovers; the session's one number without it."""
    spots = layout.get("sag_by_spot")
    if not spots:
        return dict(layout.get("sag_deg", {}))
    tool = kinematics.tool_point(q)[:2]
    near = sorted(spots, key=lambda s: math.dist(s["xy"], tool))[:nearest]
    w = np.array([1.0 / (math.dist(s["xy"], tool) ** 2 + 1e-4) for s in near])
    return {j: float(np.dot(w, [s[j] for s in near]) / w.sum()) for j in near[0] if j not in ("spot", "xy")}


def load_layout(path):
    return json.loads(Path(path).read_text())


def connect(layout_path, client=None):
    """sim.connect's counterpart for the twin: the server's arm (put at rest, the tiles back on their spots), its wrist
    camera and a mat of its tiles. Also returns the client, for TwinPolicy."""
    layout = load_layout(layout_path)
    client = client or TwinClient()
    client.call("reset")
    mat = TwinPerception(client, layout)
    robot = IsaacRobot(client, mat=mat)
    mat.robot = robot
    return {"arm": Arm(robot, sleep=robot.advance), "wrist_camera": IsaacWristCamera(client), "realsense": mat,
            "client": client}
