"""What the simulated twin copies from the real bench, in one place: tile size and mass, where the arm's base sits
relative to the table, and where each spot's tile goes.

Both sides import it: the repo's own env (tests, the mat texture) and Isaac Lab's venv (the scene). So it needs only
numpy and `mahjong.config`, which is stdlib-only, and reads data/layouts.json itself rather than through
mahjong.layout (which needs cv2).

Frames:
- base: the arm's base frame, as in mahjong.kinematics and config.table_z. Spots are given in it.
- world: the sim's frame. The table is level at z = 0 and gravity is -z. The base sits where the measured table plane
  says it does (config.TABLE_Z0 and slopes, fitted to RealSense depth and touch-tested 2026-10-20). So the base is
  pitched about 8 degrees relative to the table, as that fit says. See BASE_TILT_NOTE.
"""
import json
import math
import os
from pathlib import Path

import numpy as np

from mahjong import config

LAYOUT = "even-hand14"

# --- the tile (face down: green back up) ---
TILE_SIZE_M = (config.TILE_FACE_M[0], config.TILE_FACE_M[1], config.TILE_THICKNESS_M)   # x (long), y, z
TILE_MASS_KG = 0.040            # the owner's figure, 2026-12-03
BACK_LAYER_M = 0.005            # green back layer: the real tiles show mostly ivory sides under a thin green rim (wrist frames, 2026-12-04; 8 mm read as a thick green band); not measured
BACK_RGB = (100, 115, 60)       # sRGB, between the evening (98,110,77) and daylight (91,91,35) wrist frames
FACE_RGB = (240, 238, 240)      # the body, seen at the sides: neutral white (real sides read R ≈ B, 2026-12-10; ivory rendered yellow-grey), as the reference tile set (mahjong_assets) has it
TILE_EDGE_RADIUS_M = 0.0025      # rounded edges: the README's ~2 mm, a little more as the wrist frames show them
TILE_ROUGHNESS = 0.2            # glossy: the real backs show highlights (step 5's 0.3-0.35 rendered them matt)
TILE_FRICTION = 0.39            # tile on mat: the owner's tilt test, 2026-12-11 (five slides, 18.8-23.3 deg, mean 21.4).
                                # The tile has one material, so its contact with the jaws takes it too (not measured)

# --- the mat (the owner's straight-down photo, 2026-12-03; scaled by a second photo with a ruler) ---
MAT_PHOTO_PX_PER_MM = 9.55      # the ruler photo is 11.44 px/mm; the plain photo matches it at 0.835x by stripe hue
MAT_TEXTURE_PX_PER_MM = 4.0     # the committed texture: the wrist camera sees ~5 px/mm at the hover, at 640x480
MAT_X_RANGE_M = (-0.05, 0.40)   # stripes run along base x, so the texture repeats along x without a visible seam
MAT_Y_CENTRE_M = -0.012         # even-hand14's centre in y; the photo spans ~422 mm across the stripes
MAT_EXTENT_M = ((-0.15, 0.60), (-0.45, 0.45))   # the real mat covers the table: the quad's base x and y range

# --- the LeKiwi body under the arm: collision only, approximate until measured ---
LEKIWI_RADIUS_M = 0.12
LEKIWI_CENTRE_XY = (-0.09, 0.0)

BASE_TILT_NOTE = ("config's table plane slopes 14 mm per 100 mm of x in the base frame. The twin takes that as the "
                  "base's real pitch on the plate. Part of it may be arm sag in the touch test, not tilt: far spots "
                  "sit 10-15 mm below FK (docs/invariant_notes.md). The replays (step 4) show which.")


# The table plane in the base frame (z0, slope x, slope y): config's, fitted to RealSense depth against the bench's arm
# model and touch-tested. The replays drive the arm with the arm check's joint offsets and set their own
# (sim_twin/replay.py, table_plane), so the tip keeps the height above the table the touch-tested model gave it.
TABLE_PLANE = [config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y]

# Where the mat really is in the base frame, against the twin's own arm (true joints = readings + the arm check's
# offsets): what places the base over the level world table. config's plane unless MAT_ENV says "touched", then the
# 2026-12-21 touch test's (assets/touched_table.json, twin_model_plane; owner's option 2: the twin takes the touches,
# the bench keeps config's). TABLE_PLANE stays the bench's view: its floors, clearances and the close band.
MAT_ENV = "SIMTWIN_MAT"
ASSETS = Path(__file__).resolve().parent / "assets"
TOUCHED_TABLE = ASSETS / "touched_table.json"
REAL_HOVERS = ASSETS / "real_hovers.json"               # sim_twin/rl/real_hovers.py: the forward hand's tiles and the real hovers


# "touched" puts the mat at the pincer tip of those touches, "contact" at the lowest point of the twin's own jaws, which is
# what was on the mat: over "touched" the twin's jaws are 2-8 mm inside it at the recorded touches (check.py --touches,
# 2026-12-26). Every policy up to the 2026-12-25 student trained over "touched" or config's.
MAT_PLANES = {"touched": "twin_model_plane", "contact": "jaw_contact_plane"}


def touched_mat_plane(path=TOUCHED_TABLE, source="touched"):
    p = json.loads(Path(path).read_text())[MAT_PLANES[source]]
    return [p["z0"], p["slope_x"], p["slope_y"]]


MAT_SOURCE = os.environ.get(MAT_ENV) or None            # None: config's
if MAT_SOURCE not in (None, *MAT_PLANES):
    raise ValueError(f"{MAT_ENV}={MAT_SOURCE!r}: unset (config's table), 'touched' or 'contact'")
MAT_PLANE = touched_mat_plane(source=MAT_SOURCE) if MAT_SOURCE else list(TABLE_PLANE)

# The table the policy measures its height from (its tip-clearance input, the close band, the floor): config's, as the
# bench's, unless POLICY_TABLE_ENV says "touched", then the touched mat as the arm's readings put it (readings_plane), so
# a policy trained on the touched mat closes over the mat it sees rather than 1-13 mm over config's table (owner,
# 2026-12-22: the student takes the mat from the touches; mahjong/student.py reads it from the export). Only over the
# touched mat. The hover's IK stays config's either way: the bench hovers the student.
POLICY_TABLE_ENV = "SIMTWIN_POLICY_TABLE"


def touched_readings_plane(path=TOUCHED_TABLE):
    p = json.loads(Path(path).read_text())["readings_plane"]
    return [p["z0"], p["slope_x"], p["slope_y"]]


POLICY_TABLE_SOURCE = os.environ.get(POLICY_TABLE_ENV) or None
if POLICY_TABLE_SOURCE not in (None, "touched"):
    raise ValueError(f"{POLICY_TABLE_ENV}={POLICY_TABLE_SOURCE!r}: unset (config's table) or 'touched'")
if POLICY_TABLE_SOURCE and MAT_SOURCE is None:
    raise ValueError(f"{POLICY_TABLE_ENV}=touched needs {MAT_ENV}=touched or contact: the policy's table is that mat's")
if POLICY_TABLE_SOURCE:
    TABLE_PLANE[:] = touched_readings_plane()
POOL_FILE = f"hover_pool_{MAT_SOURCE}.npz" if MAT_SOURCE else "hover_pool.npz"     # sim_twin/rl/hover_pool.py

# The evaluation's starts over the contact mat: "measured" (where the demos' hovers were) or "wide" (anywhere in the range a policy
# is trained on: the owner's requirement, 2026-12-26, is a policy that takes a hover off its tile and at any height).
HOVERS_ENV = "SIMTWIN_HOVERS"
_hovers = os.environ.get(HOVERS_ENV) or "measured"
if _hovers not in ("measured", "wide") or (_hovers == "wide" and MAT_SOURCE != "contact"):
    raise ValueError(f"{HOVERS_ENV}={_hovers!r}: unset, 'measured' or 'wide' (which needs {MAT_ENV}=contact)")
EVAL_HOVERS = "eval_wide" if _hovers == "wide" else "eval"       # hover_pool.py's key
HOVERS = _hovers if MAT_SOURCE == "contact" else None        # what an evaluation records: None over the older mats

# The pickup task's pace (owner, 2026-12-22: move like the ACT demos). Unset: as every policy before it was trained
# (4.5 deg a step on every joint, servo.json's servos, v13's hover opening, the old rewards). "demo": the fwd demos' pace
# and corrections (Yewy/mahjong_facedown_fwd): small steps, pan and roll smaller still, the servos' dead time and rates
# drawn over what the 2026-12-22 arm run showed, the fwd hover's opening, a perturbed hover to correct, and rewards
# against reversing pan or roll, turning them in the lift and lifting toward the base (sim_twin/rl/README.md).
PACE_ENV = "SIMTWIN_PACE"
PACE = os.environ.get(PACE_ENV) or None
if PACE not in (None, "demo"):
    raise ValueError(f"{PACE_ENV}={PACE!r}: unset (the pace every policy so far trained at) or 'demo'")


# SIMTWIN_SERVO=measured: every motor answers as the arm's did in the response test of 2026-12-26 (sim_twin/servo_response.py,
# assets/servo_measured.json): dead time, deadband, lean and speed for the arm's joints and the gripper, stepped with the physics.
# Unset: servo.json's fit to v13's traces for the arm, and the gripper on the asset's own drive, as every policy so far trained.
SERVO_ENV = "SIMTWIN_SERVO"
SERVO = os.environ.get(SERVO_ENV) or None
if SERVO not in (None, "measured"):
    raise ValueError(f"{SERVO_ENV}={SERVO!r}: unset or 'measured'")

# SIMTWIN_STICK=1 (or 2: twice as much), with the measured motors: a joint that has stopped takes STICK_DEG more to start again (config.JOINTS order), and catches as soon as
# it slows, so it goes in starts and stops as the arm's did in the first scripted picks (sessions/20261227_003026_scripted). Read off those 8 picks by eye,
# not fitted: a test of what copes with sticking joints, not a measurement.
STICK_ENV = "SIMTWIN_STICK"
STICK = float(os.environ.get(STICK_ENV) or 0)          # times STICK_DEG
STICK_DEG = (0.2, 1.0, 0.8, 0.6, 0.2, 0.0)
if STICK and SERVO != "measured":
    raise ValueError(f"{STICK_ENV} needs {SERVO_ENV}=measured")


def config_mat_only(what):
    """Refuse SIMTWIN_MAT=touched where the mat isn't kept apart from config's table: so far only the pickup task's env
    (sim_twin/rl: mdp, evaluate, check, clips) lays tiles on MAT_PLANE and reads the bench's measure off TABLE_PLANE."""
    if MAT_SOURCE is not None:
        raise SystemExit(f"{what} lays the mat at config's table (or a session's own plane): unset {MAT_ENV}")


def set_table_plane(z0, slope_x, slope_y):
    """The bench's table and the mat both at this plane (the replays: the plane their session was fitted against)."""
    config_mat_only("set_table_plane")
    TABLE_PLANE[:] = [z0, slope_x, slope_y]
    MAT_PLANE[:] = [z0, slope_x, slope_y]


def table_z(x, y):
    """The policy's table under base xy: config's (the bench's), or the touched mat as readings put it."""
    return TABLE_PLANE[0] + TABLE_PLANE[1] * x + TABLE_PLANE[2] * y


def mat_z(x, y):
    """The mat's top under base xy, as the twin has it (MAT_PLANE)."""
    return MAT_PLANE[0] + MAT_PLANE[1] * x + MAT_PLANE[2] * y


def table_normal_base():
    """The mat's up direction in the base frame (unit vector): the world's +z."""
    n = np.array([-MAT_PLANE[1], -MAT_PLANE[2], 1.0])
    return n / np.linalg.norm(n)


def _rotation_between(a, b):
    """The smallest rotation taking unit vector a to unit vector b (Rodrigues)."""
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def base_rotation():
    """Rotation matrix taking base-frame vectors to the world: the table's normal becomes world +z."""
    return _rotation_between(table_normal_base(), np.array([0.0, 0.0, 1.0]))


def base_position():
    """The base origin in the world: the table's distance below it, straight up from the world origin."""
    height = -MAT_PLANE[0] * table_normal_base()[2]       # point-to-plane distance from the base origin
    return np.array([0.0, 0.0, height])


def base_to_world(p):
    return base_rotation() @ np.asarray(p, float) + base_position()


def quat_wxyz(R):
    """Unit quaternion (w, x, y, z) of a rotation matrix."""
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return (w, x, y, z)


def base_pose_world():
    """(position, quaternion wxyz) of the arm's base in the world."""
    return tuple(base_position().tolist()), quat_wxyz(base_rotation())


def _yaw_world(yaw_deg_base):
    """World yaw of a tile laid at yaw_deg in the base frame: its long axis projected onto the level table."""
    axis = base_rotation() @ np.array([math.cos(math.radians(yaw_deg_base)), math.sin(math.radians(yaw_deg_base)), 0.0])
    return math.atan2(axis[1], axis[0])


def spots(layout=LAYOUT):
    """Each spot of the layout: id, label, base xy, and the resting tile's centre and yaw in the world."""
    if layout == LAYOUT and MAT_SOURCE == "contact":        # the forward hand where the real tiles are (rl/real_hovers.py)
        real = json.loads(REAL_HOVERS.read_text())
        data = {"spots": [{"id": k, "xy": xy, "yaw_deg": real["yaw_deg"]} for k, xy in real["spots"].items()]}
    else:
        data = json.loads((config.DATA / "layouts.json").read_text())[layout]
    out = []
    for spot in data["spots"]:
        x, y = spot["xy"]
        on_table = base_to_world([x, y, mat_z(x, y)])
        centre = on_table + np.array([0.0, 0.0, TILE_SIZE_M[2] / 2])
        out.append({"id": spot["id"], "label": spot.get("label"), "base_xy": [x, y], "yaw_deg": spot["yaw_deg"],
                    "world_pos": centre.tolist(), "world_yaw": _yaw_world(spot["yaw_deg"])})
    return out


def scene_spec(layout=LAYOUT):
    """Everything the Isaac side needs, as plain JSON-able values."""
    pos, quat = base_pose_world()
    return {"layout": layout, "base_pos": pos, "base_quat_wxyz": quat, "spots": spots(layout),
            "tile_size_m": TILE_SIZE_M, "tile_mass_kg": TILE_MASS_KG, "back_layer_m": BACK_LAYER_M,
            "back_rgb": BACK_RGB, "face_rgb": FACE_RGB, "tile_friction": TILE_FRICTION,
            "mat_x_range_m": MAT_X_RANGE_M, "mat_y_centre_m": MAT_Y_CENTRE_M,
            "lekiwi_radius_m": LEKIWI_RADIUS_M, "lekiwi_centre_xy": LEKIWI_CENTRE_XY}
