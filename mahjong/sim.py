"""A simulated follower arm for tests and `bench.py --sim`: same bus/action interface as lerobot's
SOFollower, with the sag behaviour seen on this arm.

Sag: shoulder_lift and elbow_flex settle below their command by an amount growing with reach, and
hold anywhere inside a friction band — the smaller sag when the command arrived from above, up to
twice that when it arrived from below — moving only when the command pushes them out of the band.
That reproduces both effects measured on hardware (2026-10-22): ~5-13mm of droop, and a raise that
ends lower than the hover it started from. The gripper stalls at GRIP_ON_TILE while holding a tile
and commanded tighter.
"""
import math
import types

import numpy as np

from . import config, kinematics, motion_watch

SAG_DEG_AT_REACH = 1.6        # lift droop arriving from above, at 0.19m reach (~first row)
SAG_UP_FACTOR = 2.0
GRIP_ON_TILE = 11.0


class SimRobot:
    live = []           # every SimRobot made since tests/conftest.py last cleared it: the motion watchdog reads their violations
    watching = False    # tests/conftest.py turns the watchdog on; a user's --sim run neither keeps robots nor checks commands

    def __init__(self, start=None, holding=False, on_release=None, mat=None):
        """on_release(tool xy, measured tip clearance m): called when the jaws open on a held tile. mat: the SimPerception whose
        tiles the watchdog checks the jaws against (taken from on_release when that's a mat's release)."""
        self.command = dict(start or config.REST_POSE)
        self.connected = True
        self.mat = mat if mat is not None else getattr(on_release, "__self__", None) if isinstance(
            getattr(on_release, "__self__", None), SimPerception) else None
        self.violations = []    # (kind, detail, command index) from mahjong.motion_watch.check
        if SimRobot.watching:
            SimRobot.live.append(self)
        self.holding = holding
        self.on_release = on_release
        self.level_m = 0.0          # how far over the mat the tile to take lies (on another: face_down_rig.Rig.pick sets it)
        self.grasps = False         # jaws shut low over a tile of `mat` take it (SimPolicy sets holding itself)
        self.leads = False          # its commands run ahead of the jaws to take out the sag (the scripted pick): _watch goes by the jaws
        self.gripped_off = np.zeros(2)      # how far past the tile the command was as the jaws took it, with `leads`: it's that far short at the release
        self.gripped_deg = 0.0      # how the jaws were turned then, with `leads`
        self._measured_offset = None
        self.sent = []          # every command sent, in order
        self.clearances = []    # measured pincer-tip clearance (mm above the grasp point) after each
        self.bus = types.SimpleNamespace(sync_read=self._read)

    def _band(self):
        tip = kinematics.pincer_tip(self.command)
        lo = SAG_DEG_AT_REACH * (np.hypot(tip[0] - kinematics.SHOULDER_PAN_X, tip[1]) / 0.19) ** 2
        return {"shoulder_lift": (lo, SAG_UP_FACTOR * lo), "elbow_flex": (0.5 * lo, 0.5 * SAG_UP_FACTOR * lo)}

    def _settle(self):
        band = self._band()
        previous = self._measured_offset or {j: lo for j, (lo, _) in band.items()}
        self._measured_offset = {j: min(max(previous[j], lo), hi) for j, (lo, hi) in band.items()}

    def _require_connected(self):
        """The real bus refuses reads and writes once disconnected, so this does too: with a sim that still answered, face-down
        play asked its end check through a question that rests the arm, after closing it, and only the arm found out."""
        if not self.connected:
            raise ConnectionError("SimRobot is disconnected")

    def _read(self, register):
        self._require_connected()
        if register == "Torque_Enable":
            return {j: 1 for j in self.command}
        if register == "Goal_Position":
            return dict(self.command)
        if self._measured_offset is None:
            self._settle()
        measured = dict(self.command)
        for joint, offset in self._measured_offset.items():
            measured[joint] += offset
        if self.holding and measured["gripper"] < GRIP_ON_TILE:
            measured["gripper"] = GRIP_ON_TILE
        return measured

    def send_action(self, action):
        self._require_connected()
        previous_command = dict(self.command)
        previous_measured = self._read("Present_Position")
        for key, value in action.items():
            self.command[key.removesuffix(".pos")] = float(value)
        # The measured pose stays put inside the band; express that as an offset from the new command.
        self._measured_offset = {j: previous_measured[j] - self.command[j] for j in ("shoulder_lift", "elbow_flex")}
        self._settle()
        if self.holding and self.command["gripper"] > GRIP_ON_TILE + 5:
            self.holding = False
            if self.leads and self.mat is not None and "yaw_deg" in (self.mat.held or {}):       # it turned with the jaws. A set-down's heading has the real jaws' slant in it, a pick's hasn't
                held = self.mat.held
                held["yaw_deg"] = (held["yaw_deg"] + self._heading_deg() - config.JAW_OFFSET_DEG - self.gripped_deg + 90.0) % 180.0 - 90.0
            if self.on_release:
                self.on_release([float(v) for v in kinematics.tool_point(self.command)[:2] - self.gripped_off],
                                self.measured_clearance_mm() / 1000)
        if self.grasps and not self.holding and self.mat is not None \
                and previous_command["gripper"] >= GRIP_ON_TILE > self.command["gripper"]:
            self._grasp()
        self.sent.append(dict(self.command))
        self.clearances.append(self.measured_clearance_mm())
        if SimRobot.watching:
            self._watch(previous_command)
        return action

    def _heading_deg(self):
        """How far the jaws are turned over the mat (kinematics.inverse)."""
        return self.command["wrist_roll"] - self.command["shoulder_pan"] + 90.0

    def _grasp(self):
        """The jaws came shut: with the tool point over a tile and the tip below its top, they hold it."""
        # where the jaws are, not where they were told to go: a command that allows for the sag is ~20mm past the tile
        tile = self.mat.nearest(*kinematics.tool_point(self._read("Present_Position"))[:2], within_m=GRASP_CLOSE_M)
        if tile is not None and self.measured_clearance_mm() / 1000 - self.level_m < config.TILE_THICKNESS_M - config.GRASP_POINT_ABOVE_TABLE_M:
            if self.leads:
                self.gripped_deg = self._heading_deg()
                self.gripped_off = kinematics.tool_point(self.command)[:2] - self.mat.in_arm_frame(tile["xy"])
            self.mat.grasp(tile)
            self.holding = True

    def _watch(self, previous):
        tiles, target = [], None
        jaws = self._read("Present_Position") if self.leads else None
        if self.mat is not None:
            tiles = [self.mat.in_arm_frame(t["xy"]) for t in self.mat.tiles]
            if not self.holding and tiles:      # open jaws: the tile nearest the tool point is the one they may reach
                tool = kinematics.tool_point(jaws or self.command)
                near = min(tiles, key=lambda xy: math.dist(xy, tool[:2]))
                target = near if math.dist(near, tool[:2]) <= GRASP_REACH_M else None
        for kind, detail in motion_watch.check(previous, self.command, self.holding, tiles, target, jaws):
            self.violations.append((kind, detail, len(self.sent) - 1))

    def get_observation(self):
        return {f"{j}.pos": v for j, v in self._read("Present_Position").items()}

    def connect(self, calibrate=False):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def measured_clearance_mm(self):
        tip = kinematics.pincer_tip(self._read("Present_Position"))
        return (tip[2] - config.grasp_z(tip[0], tip[1])) * 1000


# --- stand-ins for the rest of the hardware, for `bench.py --sim` ---

SIM_TILES = [("9D", 0.140, 0.200), ("3B", 0.151, 0.018), ("8D", 0.160, -0.165)]
LANDS_ON_MAT_BELOW_M = 0.03     # a tile let go lower than this lands where the jaws opened; higher, it's off the mat
GRASP_REACH_M = 0.06            # SimPolicy closes on the nearest tile this close to its hover
GRASP_CLOSE_M = 0.015           # SimRobot.grasps: how far off a tile's centre shutting jaws still take it


class SimPerception:
    """A mat that changes: SimPolicy takes the tile it grasps off it, a release near the table puts it
    back where the jaws opened (one higher up, e.g. over the discard container, doesn't), and tests can
    nudge() tiles as a knock or a person would, or flicker() one: left out of the next scans while still there."""
    intrinsics = {"fx": 590.0, "fy": 590.0, "ppx": 424.0, "ppy": 244.0}   # fitted to a real overview frame
    lands_below_m = LANDS_ON_MAT_BELOW_M    # match_arm raises it: it drops its discards on the mat
    tile_boxes = None       # no detector on a rendered frame: layout.find_tile reads the colour alone

    def __init__(self, tiles=SIM_TILES, sees_backs=True):
        self.tiles = [{"tile_name": n, "xy": [x, y]} for n, x, y in tiles]
        self.held = None
        self.hidden = {}            # {tile name: scans it's still left out of} (flicker)
        self.hidden_at = []         # [[xy, scans it's still left out of]] (flicker_at: one of many tiles with one name, a back)
        self.T_cam_to_base = np.load(config.T_CAM_TO_BASE)
        self.T_render = self.T_cam_to_base      # where the camera really is: a test moves it to fake a knocked tripod
        self.last_frames = []       # the latest scan's frames and boxes, like RealSense's
        self.faint = []             # like RealSense's: tiles too unsure to name (a test sets them)
        self.low_backs = []         # ...and sure back boxes at table height (a test sets them)
        # xy -> (dx, dy): where the arm must go to reach what the camera sees at xy, as on the real mat (it varies with
        # position, which is what a carried tile's aim has to get right). None: the two agree.
        self.arm_offset = None
        from .detector import TILE_NAMES
        # tiles named config.BACK lie green side up: boxed as backs by weights with the class, unseen by older ones (a mat
        # with no backs keeps the deployed weights' classes, which exports and label maps are checked against)
        self.names = TILE_NAMES + [config.BACK] if sees_backs and any(t["tile_name"] == config.BACK for t in self.tiles) \
            else TILE_NAMES

    def detect_tiles(self, n_frames=None):
        """Every tile, read right; last_frames holds one rendered frame with a box per tile (no depth)."""
        from .layout import table_to_pixel, tile_corners
        boxes, pixels, seen = [], [], [t for t in self.tiles if not self.hidden.get(t["tile_name"])
                                       and not any(np.hypot(t["xy"][0] - x, t["xy"][1] - y) <= 0.005
                                                   for (x, y), _ in self.hidden_at)
                                       and (t["tile_name"] != config.BACK or config.BACK in self.names)]
        self.hidden = {name: n - 1 for name, n in self.hidden.items() if n > 1}
        self.hidden_at = [[xy, n - 1] for xy, n in self.hidden_at if n > 1]
        for t in seen:
            corners = table_to_pixel(tile_corners(*t["xy"], 0.0), self.intrinsics, self.T_cam_to_base)
            (u0, v0), (u1, v1) = corners.min(axis=0), corners.max(axis=0)
            boxes.append({"tile_name": t["tile_name"], "confidence": 0.9,
                          "xyxy": [round(float(c), 1) for c in (u0, v0, u1, v1)]})
            pixels.append((round(float(u0 + u1) / 2), round(float(v0 + v1) / 2)))
        self.last_frames = [{"color": self.snapshot(), "boxes": boxes}]
        return [{"tile_name": t["tile_name"], "confidence": 0.9, "xy": tuple(t["xy"]), "z": config.grasp_z(*t["xy"]),
                 "height_m": config.TILE_THICKNESS_M, "reads": 5, "pixel": pixel} for t, pixel in zip(seen, pixels)]

    def in_arm_frame(self, xy):
        """Where the arm must go to reach what the camera sees at xy (tiles and detections are the camera's)."""
        return list(xy) if self.arm_offset is None else [a + b for a, b in zip(xy, self.arm_offset(xy))]

    def in_camera_frame(self, tool_xy):
        """What the camera sees under the tool point: in_arm_frame's inverse."""
        xy = list(tool_xy)
        for _ in range(5 if self.arm_offset else 0):
            xy = [t - o for t, o in zip(tool_xy, self.arm_offset(xy))]
        return xy

    def nearest(self, x, y, within_m=GRASP_REACH_M):
        """The tile nearest the tool point (x, y)."""
        def distance(t):
            ax, ay = self.in_arm_frame(t["xy"])
            return np.hypot(ax - x, ay - y)
        return min((t for t in self.tiles if distance(t) <= within_m), key=distance, default=None)

    def grasp(self, tile):
        self.tiles.remove(tile)
        self.held = tile

    def release(self, xy, clearance_m):
        if self.held is not None and clearance_m < self.lands_below_m:
            self.tiles.append({**self.held, "xy": self.in_camera_frame(xy)})
        self.held = None

    def flicker(self, name, scans=1):
        """The detector misses `name` for the next `scans` scans; the tile stays (the wrist camera sees it)."""
        self.hidden[name] = scans

    def flicker_at(self, xy, scans=1):
        """flicker() for the tile at xy: the one to miss when others share its name (backs)."""
        self.hidden_at.append([list(xy), scans])

    def nudge(self, name, dx, dy):
        tile = next(t for t in self.tiles if t["tile_name"] == name)
        tile["xy"] = [tile["xy"][0] + dx, tile["xy"][1] + dy]

    def snapshot(self):
        from .layout import render
        image = render([(*t["xy"], t.get("yaw_deg", 0.0)) for t in self.tiles], self.intrinsics, self.T_render, backs=[t.get("back_up_m") for t in self.tiles])
        return draw_robot(image, self.intrinsics, self.T_render)

    def depth_snapshot(self):
        """(colour, depth in metres): the table plane seen from where the camera really is (T_render)."""
        h, w = 480, 848
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        rays = np.stack([(u - self.intrinsics["ppx"]) / self.intrinsics["fx"],
                         (v - self.intrinsics["ppy"]) / self.intrinsics["fy"], np.ones((h, w))], axis=-1) @ self.T_render[:3, :3].T
        o = self.T_render[:3, 3]
        # table_z is linear (Z0 + sx x + sy y): the ray's depth t where it meets it, in one step
        t = ((config.TABLE_Z0 + config.TABLE_SLOPE_X * o[0] + config.TABLE_SLOPE_Y * o[1] - o[2])
             / (rays[..., 2] - config.TABLE_SLOPE_X * rays[..., 0] - config.TABLE_SLOPE_Y * rays[..., 1]))
        return self.snapshot(), np.where(t > 0, t, 0).astype(np.float32)

    def close(self):
        pass


ROBOT_TOP = ((-0.12, 0.05), (-0.15, 0.15), 0.06)     # x range, y range, height above the table: the base's top


def draw_robot(image, intrinsics, T_cam_to_base):
    """Paint a fixed texture where the LeKiwi base would be, so the image has features that move with the
    camera (setup_check's camera check matches them)."""
    import cv2
    from .layout import table_to_pixel
    (x0, x1), (y0, y1), height = ROBOT_TOP
    z = config.table_z(0.0, 0.0) + height
    quad = table_to_pixel([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], intrinsics, T_cam_to_base)
    texture = cv2.resize(np.random.default_rng(7).integers(0, 255, (24, 40), dtype=np.uint8), (400, 240),
                         interpolation=cv2.INTER_NEAREST)
    texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    th, tw = texture.shape[:2]
    H = cv2.getPerspectiveTransform(np.float32([(0, 0), (0, th), (tw, th), (tw, 0)]), np.float32(quad))
    h, w = image.shape[:2]
    warped = cv2.warpPerspective(texture, H, (w, h))
    mask = cv2.warpPerspective(np.full((th, tw), 255, np.uint8), H, (w, h)) > 0
    image[mask] = warped[mask]
    return image


class SimWristCamera:
    """A wrist camera over a SimPerception mat: the tile nearest the jaws as a white face (a back: green) on a dark mat, placed
    by where it really is relative to the tool point (a hovered tile where the real camera shows it,
    wrist_check.EXPECTED_PX) and sized by the jaws' height (4px/mm at the 40mm hover)."""
    simulated = True
    # its picture follows SimRobot, which reaches each command at once: a policy stepping 4.5 degrees a frame (the sim-trained
    # student, mahjong/student.py) moves the drawn tile ~60px between two frames, which policy.run's tear check reads as torn
    jumps = True
    SHAPE, PX_PER_MM_AT_HOVER = (480, 640), 4.0

    def __init__(self, arm, mat):
        self.arm, self.mat = arm, mat

    def read(self):
        import cv2
        from .wrist_check import EXPECTED_PX
        image = np.full((*self.SHAPE, 3), (25, 25, 25), np.uint8)
        x, y, _ = kinematics.tool_point(self.arm.measured())
        tile = self.mat.nearest(x, y, within_m=0.05)
        if tile is not None:
            scale = self.PX_PER_MM_AT_HOVER * config.HOVER_CLEARANCE_M * 1000 / max(self.arm.robot.measured_clearance_mm(), 5.0)
            u, v = EXPECTED_PX
            ax, ay = self.mat.in_arm_frame(tile["xy"])
            centre = (u - (ay - y) * 1000 * scale,     # left in the image = +y
                      v - (ax - x) * 1000 * scale)     # up = +x (away)
            size = (config.TILE_FACE_M[1] * 1000 * scale, config.TILE_FACE_M[0] * 1000 * scale)
            box = cv2.boxPoints((centre, size, -tile.get("yaw_deg", 0.0)))
            if tile["tile_name"] == config.BACK:        # green side up: a back's green as measured at the hover, no symbols
                hsv = np.uint8([[[35, 120, 80]]])
                cv2.fillPoly(image, [np.round(box).astype(np.int32)], [int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]])
                return True, image
            cv2.fillPoly(image, [np.round(box).astype(np.int32)], (225, 235, 240))
            turn = math.radians(-tile.get("yaw_deg", 0.0))
            for dx, dy in ((-0.2, -0.3), (0.1, -0.1), (0.25, 0.2), (-0.1, 0.3)):     # printed symbols, off-centre
                sx, sy = dx * size[0], dy * size[1]
                dot = (int(centre[0] + sx * math.cos(turn) - sy * math.sin(turn)),
                       int(centre[1] + sx * math.sin(turn) + sy * math.cos(turn)))
                cv2.circle(image, dot, 5, (40, 40, 40), -1)
        return True, image

    def flush(self, frames=10):
        pass

    def release(self):
        pass


class SimCamera:
    simulated = True        # hardware.reopen_wrist_camera leaves it be

    def read(self):
        return True, np.zeros((480, 640, 3), dtype=np.uint8)

    def flush(self, frames=10):
        pass

    def release(self):
        pass


class SimBaseCamera:
    """The LeKiwi base camera as noise with a lighter tile-sized patch: enough for scripts that only save its frames."""

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def read(self):
        frame = self.rng.integers(0, 60, (480, 640, 3), dtype=np.uint8)
        frame[160:320, 240:400] = 220
        return True, frame

    def flush(self, frames=10):
        pass

    def release(self):
        pass


SEES_BACKS = True          # whether connect()'s simulated detector boxes backs; a test sets False for the older weights


def connect(tiles=SIM_TILES, wrist_view=False, sees_backs=None):
    """The simulated counterpart of hardware.connect(["arm", "wrist_camera", "realsense"]): a mat of `tiles`
    that a release near the table puts the held tile back on, an arm that doesn't wait, and a wrist camera
    that renders the mat under it (wrist_view) or gives blank frames. sees_backs: whether the simulated detector boxes
    tiles named config.BACK (weights trained on backs) or not (the older ones)."""
    from .arm import Arm
    mat = SimPerception(tiles, sees_backs=SEES_BACKS if sees_backs is None else sees_backs)
    arm = Arm(SimRobot(on_release=mat.release), sleep=lambda s: None)
    return {"arm": arm, "wrist_camera": SimWristCamera(arm, mat) if wrist_view else SimCamera(), "realsense": mat}


class SimPolicy:
    """Stands in for an ACT policy: descend onto the tile, close, lift. Same interface as
    policy.Policy for what bench.py uses. With a SimPerception `mat` it goes to the nearest tile on it
    (as a working policy corrects the hover) and takes it off the mat; a mark set by then is noted at 2s. With a
    `takeover` (mahjong.takeover.Takeover) whose A reads pressed once the descent is done, a person "takes over" there
    (step 2 of 5 kept frames) and finishes the same pickup, so a script's takeover path runs end to end."""
    id = "sim"
    hover = dict(config.DEFAULT_HOVER)

    def __init__(self, mat=None, policy_id="sim"):
        self.mat, self.id = mat, policy_id

    def run(self, arm, camera, trace_dir, abort=None, mark=None, log=print, takeover=None):
        def keep():
            if takeover is not None:
                q = arm.commanded()
                takeover.add(camera.read()[1], [arm.measured()[j] for j in config.JOINTS], q)
        if takeover is not None:
            takeover.begin()
        keep()
        x, y, _ = kinematics.tool_point(arm.commanded())
        tile = self.mat.nearest(x, y) if self.mat is not None else None
        if tile is not None:
            x, y = self.mat.in_arm_frame(tile["xy"])
        down, _ = kinematics.hover_command(x, y, 0.007, arm.commanded()["gripper"])
        arm.move_to(down, 2.0)
        keep()
        taken = None
        if takeover is not None and takeover.pressed():
            taken = 2
            takeover.start(arm, taken)
        marks = []
        if mark is not None and mark.is_set():
            mark.clear()
            marks.append(2.0)
        closed_at = arm.tip_clearance()[0]
        arm.move_to({"gripper": 0.0}, 0.5)
        arm.robot.holding = True
        if tile is not None and self.mat.held is not tile:      # a SimRobot that `grasps` has it already
            self.mat.grasp(tile)
        for height in (0.13, 0.10, 0.08):       # out to the side the IK runs out of height first (the left wall station)
            up, _ = kinematics.hover_command(x, y, height, 0.0)
            if up is not None:
                break
        keep()
        arm.move_to(up, 2.0)
        keep()
        keep()
        person = {} if takeover is None else {"takeover_step": taken} if taken is None else {
            "takeover_step": taken, "takeover_s": taken / config.FPS, "takeover_end": "pressed",
            "policy_grasp_xy": None, "policy_grasp_clearance_m": None}
        return {**person, "steps": 0, "duration_s": 4.5, "stop_reason": "done", "aborted": False, "held_at_s": 3.0,
                "slipped": False, "stall_warning": False, "descended": True, "floored_steps": 0,
                "grasp_step": 0, "grasp_xy": [float(x), float(y)], "grasp_clearance_m": closed_at, "marks_s": marks,
                "torn_frames": 0}       # policy.run's count; session_report reads its absence as a session from before it
