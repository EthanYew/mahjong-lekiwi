"""What one wrist look before the descent would have said about a scripted pick. It never steers: it's worked out after the pick, from the
video and the readings policy.run saved, so it costs the arm nothing and old sessions can be asked too.

The look: the last frame with the jaws at least LOOK_UP_M up, lined up and about to go down. The far edge of a face-down tile's back is found in it
(the near end is behind the jaws) and laid on the mat through the fitted wrist camera: how far the tile sits along and across the jaws from where
straight, held picks had it, and how crooked it lies between them. The camera's own error is in both, so it goes out in the difference: a place on
the mat is never worked out from it. On drawn tiles it reads a place to about 2 mm and a turn to 3 degrees (tests/test_wrist_shadow.py).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from . import config, kinematics
from .wrist_check import back_mask

NAME = "wrist_shadow.json"      # in the attempt's folder
LOOK_UP_M = 0.028
CENTRE_PX, NEAR_PX = (385, 285), 90             # where a back sits then, and how far off one is still this tile
AREA_PX = (4000, 45000)
CLOSE_PX, OPEN_PX = 9, 51       # the opening cuts off the mat's olive stripes, which have the back's green
EDGE_PX, EDGE_SHARE = 4, 0.5    # the far edge is a line this many px wide, through this share of its columns
EDGE_MM, TWO_MM = (12.0, 24.0), 30.0      # the far edge's length as found, its corners trimmed by the opening: 13-21 on 60 of the 64 saved picks. Shorter, a corner of a
                                # crooked tile; longer, its long side or a stripe joined to it: the place isn't trusted. Past TWO_MM, two tiles touching
TOP_M = 0.020                   # a flat tile's back over the mat
USUAL_MM = (3.4, 5.6)           # along, across: the median of the straight, held picks of 2026-12-27
SAID = ("level_m", "beside_m", "aimed_deg", "turned_aside_mm")     # what the pick adds to its log
OFF_MM, CROOKED_DEG = 5.0, 8.0  # past these it would have moved or turned the jaws
DRIFT_MM, DRIFT_PICKS = 4.0, 3  # this many looks running off by more than this the same way is something that moved, not scatter: it's said at the third pick of
                                # 20261229_224836_play_fd (the camera had moved) and never on the 12 sessions with looks before it. At 3 mm it cried wolf once


def far_edge(image_bgr):
    """(u, v, slope in degrees, width in px) of the middle of the far edge of the back between the jaws, or None."""
    mask = cv2.morphologyEx(back_mask(image_bgr), cv2.MORPH_CLOSE, np.ones((CLOSE_PX, CLOSE_PX), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_PX, OPEN_PX)))
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    off = np.abs(centres - CENTRE_PX)
    near = [j for j in range(1, n) if AREA_PX[0] < stats[j, cv2.CC_STAT_AREA] < AREA_PX[1] and (off[j] < NEAR_PX).all()]
    if not near:
        return None
    j = min(near, key=lambda j: np.hypot(*off[j]))
    x, w = stats[j, cv2.CC_STAT_LEFT], stats[j, cv2.CC_STAT_WIDTH]
    cols = np.arange(int(x + 0.3 * w), int(x + 0.7 * w))
    top = np.argmax(labels[:, cols] == j, axis=0).astype(float)
    keep = np.ones(len(cols), bool)
    for _ in range(4):
        if keep.sum() < 2:
            return None
        line = np.polyfit(cols[keep], top[keep], 1)
        keep = np.abs(top - np.polyval(line, cols)) < EDGE_PX
    if keep.mean() <= EDGE_SHARE:
        return None
    # its middle: of the columns the edge itself runs through. A crooked tile's patch is wider than its far edge
    every = np.arange(x, x + w)
    tops = np.where((labels[:, every] == j).any(axis=0), np.argmax(labels[:, every] == j, axis=0), -1000)
    on = every[np.abs(tops - np.polyval(line, every)) < EDGE_PX]
    u = (on.min() + on.max()) / 2
    return float(u), float(np.polyval(line, u)), float(np.degrees(np.arctan(line[0]))), float(on.max() - on.min())


def on_mat(px, true, up_m, camera):
    """Where the ray through a pixel meets the plane up_m over the mat (x, y), at true joints."""
    from sim_twin import spec
    K, dist, T = camera
    p, R = kinematics.forward(true)
    x, y = cv2.undistortPoints(np.array([[px]], float), K, dist).ravel()
    ray, eye = R @ T[:3, :3] @ np.array([x, y, 1.0]), p + R @ T[:3, 3]
    z0, sx, sy = spec.touched_mat_plane(source="contact")
    n = np.array([-sx, -sy, 1.0])
    return (eye + (z0 + up_m - n @ eye) / (n @ ray) * ray)[:2]


def camera():
    from sim_twin import spec
    fit = json.loads((spec.ASSETS / "wrist_camera.json").read_text())["fits"]["jaws_2026_12_10"]
    return np.array(fit["K"], float), np.array(fit["dist"], float).ravel(), np.array(fit["T_tool_cam"], float)


def measure(image_bgr, reading):
    """{"along_mm", "across_mm", "crooked_deg"} of the tile in a wrist frame at these joint readings, against where held picks had it; {"why"}: not found, or not to be told.
    along_mm and across_mm are None where only the turn can be told: more than about 25 degrees off, whose own size is then rough.
    along: + is further out than the jaws; across: + toward the moving jaw; crooked: + is the tile turned anticlockwise of the jaws, seen from above."""
    from sim_twin.rl import real_hovers as rh
    edge = far_edge(image_bgr)
    if edge is None:
        return {"why": "no back found between the jaws"}
    u, v, slope, wide = edge
    true, cam = rh.true_joints(reading), camera()
    du, dv = wide / 2, wide / 2 * np.tan(np.radians(slope))
    middle, left, right = (on_mat(px, true, TOP_M, cam) for px in ((u, v), (u - du, v - dv), (u + du, v + dv)))
    long_mm = 1000 * float(np.hypot(*(right - left)))
    if long_mm > TWO_MM:
        return {"why": "it touches another back", "edge_mm": round(long_mm, 1)}
    jaws, R = rh.jaws(true)[0], kinematics.forward(true)[1]
    across = R[:2, 2] / np.hypot(*R[:2, 2])         # toward the moving jaw
    along = np.array([-across[1], across[0]])
    along = along if along @ (middle - jaws) > 0 else -along
    e = right - left
    out = np.array([-e[1], e[0]]) / np.hypot(*e)    # square to the far edge: the way the tile points
    out = out if out @ along > 0 else -out
    off = 1000 * (middle - out * config.TILE_FACE_M[0] / 2 - jaws)
    crooked = float(np.degrees(np.arctan2(along[0] * out[1] - along[1] * out[0], along @ out)))
    placed = EDGE_MM[0] <= long_mm <= EDGE_MM[1]
    if not placed and abs(crooked) <= CROOKED_DEG:         # straight by its slope, but that isn't a short side
        why = "it may lie sideways: its far edge is too long for a short side" if long_mm > EDGE_MM[1] else "only part of its far edge was found"
        return {"why": why, "edge_mm": round(long_mm, 1)}
    return {"along_mm": round(float(off @ along - USUAL_MM[0]), 1) if placed else None, "across_mm": round(float(off @ across - USUAL_MM[1]), 1) if placed else None,
            "crooked_deg": round(crooked, 1), "edge_px": [round(v, 1) for v in edge], "edge_mm": round(long_mm, 1)}


def would(seen):
    """What it would have done about it: "nothing", "turn", "shift", "turn and shift", or "can't tell"."""
    if "why" in seen:
        return "can't tell"
    acts = [name for name, on in (("turn", seen["along_mm"] is None or abs(seen["crooked_deg"]) > CROOKED_DEG),
                                 ("shift", seen["along_mm"] is not None and np.hypot(seen["along_mm"], seen["across_mm"]) > OFF_MM)) if on]
    return " and ".join(acts) or "nothing"


def said(seen):
    """The line a run prints when the look would have acted."""
    place = "" if seen["along_mm"] is None else f"{seen['along_mm']:+.0f} mm along, {seen['across_mm']:+.0f} across, "
    return f"  wrist look (only a log, it moved nothing): the tile lay {place}{seen['crooked_deg']:+.0f} degrees from the usual: {seen['would']}"


class Drift:
    """The looks of one run, one after another: a run of them off the same way is something that moved. add() each look; take() what there is to say, once.
    Said again only after a look came out right in between, or a reset(). A look that couldn't tell says nothing either way, and one tile picked again
    (a miss, a read the reader wasn't sure of) is one look, its last."""
    WAYS = {("along_mm", -1): "too far out, near the end away from the robot (high)", ("along_mm", 1): "too near the robot (low)",
            ("across_mm", -1): "off to the fixed jaw's side", ("across_mm", 1): "off to the moving jaw's side"}

    def __init__(self):
        self.due = None
        self.reset()

    def reset(self):
        self.runs, self.said, self.place = {"along_mm": [], "across_mm": []}, set(), None

    def next_tile(self):
        """The tile there now is another one: its look counts, though it lies where the last one did (wall_test.py's tries at a station)."""
        self.place = None

    def add(self, seen, xy=None):
        """The new warning, or None. xy: where the tile lay (m)."""
        same = xy is not None and self.place is not None and np.hypot(*(np.array(xy) - self.place)) < config.TILE_MERGE_RADIUS_M
        if any(seen.get(axis) is not None for axis in self.runs):
            self.place = None if xy is None else np.array(xy, float)
        new = []
        for axis, run in self.runs.items():
            off = seen.get(axis)
            if off is None:
                continue
            run[:] = [*(run[:-1] if same else run), off][-DRIFT_PICKS:]
            way = (axis, 1 if off > 0 else -1)
            self.said = {w for w in self.said if w[0] != axis or w == way and abs(off) > DRIFT_MM}
            if len(run) == DRIFT_PICKS and all(way[1] * v > DRIFT_MM for v in run) and way not in self.said:
                self.said.add(way)
                new.append((axis, float(np.median(run)), list(run), self.WAYS[way]))
        if not new:
            return None
        how = " and ".join(f"about {abs(mm):.0f} mm {words}" for _, mm, _, words in new)
        self.due = {"off": [{"axis": axis, "median_mm": round(mm, 1), "looks_mm": looks} for axis, mm, looks, _ in new],
                    "text": f"The last {DRIFT_PICKS} tiles the wrist camera could read were all gripped {how}: something has moved."}
        return self.due

    def take(self):
        due, self.due = self.due, None
        return due


def look(attempt_dir, stacked=False):
    """stacked: the tile lay on another or beside a higher one, where none of this was measured. The look of a saved pickup (policy.run's act_trace.npz and wrist.mp4): measure's, with "would", "row" and "up_mm"."""
    from sim_twin.rl import real_hovers as rh
    attempt_dir = Path(attempt_dir)
    if stacked:
        return {"why": "a tile in a stack: only measured flat on the mat", "would": would({"why": ""})}
    with np.load(attempt_dir / "act_trace.npz") as z:
        states, actions = z["state"].astype(float), z["action"].astype(float)
        taken = int(z["takeover_step"]) if "takeover_step" in z else -1
    if taken >= 0:                  # from there on it's a person's descent
        states, actions = states[:taken], actions[:taken]
    if not len(actions):
        return {"why": "nothing was recorded" if taken < 0 else "taken over before it moved", "would": would({"why": ""})}
    shut = np.flatnonzero(actions[:, 5] < config.GRIP_CLOSED_BELOW)
    up = np.array([rh.jaws(rh.true_joints(q))[1] for q in states[:shut[0] + 1 if len(shut) else None]])
    up = up[:int(np.argmin(up)) + 1]        # one that never closed goes back up: only the way down
    high = np.flatnonzero(up >= LOOK_UP_M)
    if not len(high) or up[-1] >= LOOK_UP_M:
        seen = {"why": "it never went down"}
    else:
        row = int(high[-1])
        video, frame = cv2.VideoCapture(str(attempt_dir / "wrist.mp4")), None
        for _ in range(row + 1):
            ok, frame = video.read()
            if not ok:
                break
        video.release()
        seen = {"row": row, "up_mm": round(1000 * float(up[row]), 1), **(measure(frame, states[row]) if ok else {"why": "no video that far"})}
    return {**seen, "would": would(seen)}


def log(attempt_dir, **said):
    """look's, saved in the attempt's folder with what else is `said`. It's only a log: whatever goes wrong in it is written down, never raised at the arm."""
    attempt_dir = Path(attempt_dir)
    stacked = bool(said.get("level_m") or said.get("beside_m"))
    try:
        seen = look(attempt_dir, stacked)
    except Exception as e:      # noqa: BLE001
        seen = {"why": f"failed: {type(e).__name__}: {e}", "would": would({"why": ""})}
    try:
        (attempt_dir / NAME).write_text(json.dumps({**seen, **said}))
    except OSError as e:
        print(f"  wrist look: not saved ({e})")
    return seen


def picks(session_dir, again=False):
    """A row per scripted attempt of a session: its spot, how the pick went, the owner's grip marks, and the look."""
    from .session import read_events
    from .scripted_pick import ScriptedPick
    session_dir = Path(session_dir)
    events = read_events(session_dir)
    void = {(k["attempt_dir"], k["during"]) for e in events if e["type"] == "keys_void" for k in e.get("keys", [])}
    marks, turned, rows = {}, None, []
    for e in events:
        if e["type"] == "keys" and (e.get("attempt_dir"), e.get("during")) not in void:
            marks.setdefault(e.get("attempt_dir"), set()).update(p.get("kind") for p in e.get("presses", []))
    for e in events:
        if e["type"] == "lay_check":
            turned = e.get("turned_deg")
        if e["type"] != "attempt" or e.get("policy") != ScriptedPick.id or not e.get("attempt_dir"):
            continue
        folder = session_dir / e["attempt_dir"]
        try:                        # one attempt's damaged files don't hide the rest
            saved = json.loads((folder / NAME).read_text())
        except (OSError, ValueError):
            saved = {}
        if not saved and not session_dir.name.endswith("_scripted"):          # run_scripted.py has no stacks; the others draw from a wall
            saved = {"why": "not logged as it ran: it may have been in a stack", "would": would({"why": ""})}
        elif again or not saved:
            try:
                saved = {**{k: v for k, v in saved.items() if k in SAID}, **look(folder, bool(saved.get("level_m") or saved.get("beside_m")))}
            except Exception as err:        # noqa: BLE001
                saved = {"why": f"can't be read: {type(err).__name__}", "would": would({"why": ""})}
        grip = marks.get(e["attempt_dir"], set())
        rows.append({"session": session_dir.name, "attempt": e["attempt_dir"], "spot": e.get("spot"), "turned_deg": turned or 0.0, "held": bool(e.get("success")), "taken_over": e.get("takeover_step") is not None,
                     "mark": "high" if "grip_high" in grip else "low" if "grip_low" in grip else "", **saved})
        turned = None
    return rows


def report(rows):
    """The lines scripts/wrist_shadow.py prints."""
    lines = [f"{'pick':<44} {'spot':<5}{'turned':>7}  {'went':<11}{'along':>6} {'across':>6} {'crooked':>8}  it would have"]
    for r in rows:
        went = "by hand" if r.get("taken_over") else ("held" if r["held"] else "MISSED") + (f" {r['mark']}" if r["mark"] else "")
        seen = f"{'':>22}" if "why" in r else ("".join(f"{'?' if r[k] is None else format(r[k], '+.1f'):>6} " for k in ("along_mm", "across_mm")) + f"{r['crooked_deg']:>+8.0f}")
        lines.append(f"{r['session'][:15] + ' ' + r['attempt'][:27]:<44} {r['spot'] or '-':<5}{r['turned_deg']:>+7.0f}  {went:<11}{seen}  " + (f"can't tell: {r['why']}" if "why" in r else r["would"]))
    lines += ["", f"mm and degrees from where straight, held picks had the tile {1000 * LOOK_UP_M:.0f} mm up. It moved nothing.", ""]
    acts = [r for r in rows if r["would"] not in ("nothing", "can't tell")]
    for name, group in (("would have acted", acts), ("nothing to do", [r for r in rows if r["would"] == "nothing"]), ("can't tell", [r for r in rows if r["would"] == "can't tell"])):
        if group:
            lines.append(f"{name:<17} {len(group):>3}: {sum(not r['held'] or r.get('taken_over', False) for r in group)} missed or taken over, {sum(r['mark'] == 'high' for r in group)} marked high, {sum(r['mark'] == 'low' for r in group)} low")
    return lines
