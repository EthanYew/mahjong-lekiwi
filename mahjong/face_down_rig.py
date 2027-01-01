"""The arm, its cameras, the policy and the corrections for the face-down work: picking a tile at a layout spot by its saved
position, holding it up to the base camera at the taught poses, and setting it back down where the bench would (return_place).
Shared by scripts/base_cam_collect.py (the base camera's training photos), scripts/wall_test.py and scripts/crude_run.py.

With --dagger-dataset (args.dagger_dataset), A on the gamepad during a pick hands a person the arm, and the recovery is saved
as a DAgger episode (mahjong/takeover.py).

`guide` is the live RealSense window that shows a person where to lay a tile; `close_windows` closes it before the arm moves.
"""
import math

import cv2

from . import base_cam_collect, camera_poses, config, hardware, lay, layout, markers, return_place, takeover, wall_test, window_input
from .camera import grab_frames
from .hover_correction import HoverCorrection
from .return_correction import ReturnCorrection, grip_for_return
from .session import Session
from .terminal_keys import Abort, TerminalKeys, new_events


class Rig:
    """The arm, its cameras, the policy and the corrections: what picking a tile at a spot and showing it needs."""

    def __init__(self, args, spots, pose_list, sim_empty=()):
        """sim_empty: spots the simulated mat starts without a tile on (the drop zone: on the arm it's empty until a draw)."""
        self.args, self.spots, self.pose_list = args, spots, pose_list
        self.realsense = None           # opened only to show where to lay tiles (not --sim, --no-view or --empty)
        from mahjong.scripted_pick import ScriptedPick
        self.scripted = scripted = args.policy == ScriptedPick.id
        if scripted and not getattr(args, "script_ok", False):
            raise SystemExit(f"{ScriptedPick.id} doesn't run here: it can't see, so a script has to tell it what lies under and around the tile (mahjong/scripted_aim.py)")
        # the default policy, for a wall draw the script can't be aimed at (look_at_wall): the play scripts' only (wall_policy), as wall_test.py scores one policy
        self.learned = None
        wall_policy = scripted and getattr(args, "wall_policy", False) and args.look
        self.desk_camera = None         # the RealSense, whatever it was opened for: the above, a desk video (--record-desk) or the scripted pick's look: what look() sees with
        if args.sim:
            from mahjong import sim
            tiles = [("5C", *s["xy"]) for s in spots if s not in sim_empty]
            devices = sim.connect(tiles=tiles, wrist_view=True)
            self.arm, self.wrist, self.mat = devices["arm"], devices["wrist_camera"], devices["realsense"]
            self.desk_camera = self.mat
            self.base = sim.SimBaseCamera()
            self.policy = ScriptedPick(sim=True) if scripted else sim.SimPolicy(mat=self.mat, policy_id=args.policy or "sim")
            if wall_policy:
                self.learned = sim.SimPolicy(mat=self.mat)
            if scripted:                # it moves the sim arm itself: the jaws have to take hold of a tile
                self.arm.robot.grasps = self.arm.robot.leads = True
            self.takeover = takeover.make(getattr(args, "dagger_dataset", None), None)     # nothing to hand over in the sim
        else:
            from mahjong.policy import Policy
            self.policy = ScriptedPick() if scripted else Policy(args.policy)             # before connecting, so a mistyped id fails fast
            layout.check_turnable(self.policy.hover, spots)
            if wall_policy:
                self.learned = self.load_learned(Policy, spots)
            guided = not (args.no_view or args.empty)
            repo = getattr(args, "dagger_dataset", None)
            desk = getattr(args, "record_desk", False) or getattr(args, "reveal", False) or scripted and getattr(args, "look", False)
            devices = hardware.connect(["arm", "wrist_camera", "base_camera"] + (["realsense"] if guided or desk else [])
                                       + takeover.devices(repo), gamepad_kwargs=takeover.gamepad_kwargs())
            self.arm, self.wrist, self.base = devices["arm"], devices["wrist_camera"], devices["base_camera"]
            self.takeover = takeover.make(repo, devices.get("gamepad"))
            if self.takeover:
                self.takeover.expect_hover(self.policy.hover)
            self.realsense = devices.get("realsense") if guided else None
            self.desk_camera = devices.get("realsense")
        self.events = new_events()
        self.terminal = TerminalKeys(self.events)
        self.abort = Abort(self.events)
        self.correction = HoverCorrection([]) if args.sim else HoverCorrection.load()      # the sim's arm and camera agree, as bench.py's
        self.returns = None
        self.session = None
        # face-down play: from one move straight to the next, resting only before a person is asked something (crude_run.Run's
        # ask), the RealSense guide window (prompt), a miss and the end. Off (always via rest) for the collection and wall_test.
        self.direct = False
        self.where = {}                 # {spot id: xy}: where its tile was last seen, or set down since (look, set_down)
        self.beside = {}                # {spot id: xy}: a tile set down beside its spot, for its neighbours' sake: it's picked from there
        self.tiles = []                 # look's last scan
        self.wall_frame = None          # the last picture of the wall with the arm swung aside (wall_pictures)
        self.enough = None              # (frames, poses) -> whether a held tile needn't be shown at the poses left (show); None: every pose
        self.view_map = None            # {laying: upright / turned}, learned from the person's answer on the session's first photo

    @staticmethod
    def load_learned(load, spots):
        """The registry's default policy, or None with a warning when it can't be loaded (no GPU, not downloaded): the script plays without it, and a person is asked."""
        try:
            learned = load(None)
        except Exception as error:
            print(f"WARNING: the default policy didn't load ({error}). A stack the camera can't read forward and back will be asked about.")
            return None
        layout.check_turnable(learned.hover, spots)
        return learned

    def open_session(self, kind, **setup):
        if self.learned:
            setup["wall_policy"] = self.learned.id
        if self.takeover:
            setup["dagger_dataset"] = self.takeover.repo_id
        self.session = Session(kind, ask_setup=False, sim=self.args.sim, policy=self.policy.id, layout=self.args.layout, **setup)
        path = self.session.dir / "return_corrections.jsonl" if self.args.sim else config.RETURN_CORRECTIONS
        self.returns = ReturnCorrection.load(path)     # simulated returns land where they're set down: the real model doesn't apply
        if self.arm.at_connect:
            self.session.event("connect", **self.arm.at_connect)

    def close(self):
        holding = []
        desk = not self.args.sim and self.desk_camera is not None     # the same RealSense as self.realsense when both
        try:
            hardware.shut_down(
                lambda: holding.append(self.arm.holding()[0]),
                lambda: hardware.put_arm_away(self.arm),
                lambda: self.wrist.release(), self.base.release,
                *([self.desk_camera.close] if desk else []),
                *([self.takeover.close] if self.takeover else []))
        finally:
            if any(holding):
                print("WARNING: the jaws still read as holding a tile. Take it from the arm before the next run.")

    # --- where the tiles are ---

    def look(self):
        """Scan the mat for the tiles a set-down has to clear. Nothing without a RealSense: then they're where they were last put. With
        a tile held up to the base camera the arm hides up to 9 of the 13 (20261126_204627_play_fd), so each spot keeps its last sighting from
        rest: one the arm half hides reads up to 10mm off."""
        self.tiles = []
        if self.desk_camera is None:
            return
        try:
            self.tiles = self.desk_camera.detect_tiles()
        except RuntimeError as exc:         # frames that didn't come: not worth stopping with a tile in the jaws
            print(f"  The RealSense gave no picture ({exc}): going by where the tiles were last.")
            return
        if not self.arm.is_at_rest():
            return
        for spot in self.spots:
            seen = layout.nearest_tile(self.tiles, spot["xy"], config.TILE_MERGE_RADIUS_M)
            if seen is not None:
                self.where[spot["id"]] = [float(v) for v in seen["xy"]]
                if spot["id"] in self.beside:       # a person may have straightened it since
                    self.beside[spot["id"]] = self.where[spot["id"]]

    def laid(self, spot_id):
        """A person put (or was asked to put) this spot's tile on its outline."""
        self.where.pop(spot_id, None)
        self.beside.pop(spot_id, None)

    def place_for(self, held, to, ask):
        """The place on spot `to`, or beside it, the held tile goes to (return_place.settle). The look with the arm up is enough while
        nothing's in the way. Something is, or seems to be (a tile the arm half hides reads up to 10mm off): the arm rests and looks
        again before anything is moved for it. With no room at all, `ask`; without it, where there's most."""
        spots = [s for s in self.spots if s["id"] != markers.ZONE_ID or to["id"] == markers.ZONE_ID]       # the zone holds nothing while a tile's carried
        self.look()
        while True:
            rested = self.arm.is_at_rest()
            place = return_place.settle(to, spots, self.tiles, self.desk_camera if rested and self.tiles else None, last_places=self.where,
                                        reachable=lambda xy: return_place.can_put_down(self.arm, self.returns, held, xy))
            if not place["crowded"] and not place["blocked"]:
                break
            if not rested:
                self.arm.rest()
                self.look()
                continue
            if not place["blocked"]:
                break
            what = return_place.no_room("the tile", to["id"])
            if ask is None:
                print(f"  {what}. Going where there's most room.")
                break
            near = [s for s in spots if math.dist(s["xy"], to["xy"]) <= return_place.NEAR_M]
            with laying(self, [s for s in near if s["id"] != to["id"]]):       # the tiles to straighten: its own place stays empty
                answer = ask(f"  {what}. {return_place.STRAIGHTEN}").strip().lower()
            if answer == "g":
                break
            close = [s["id"] for s in near]
            for spot_id in close:
                self.where.pop(spot_id, None)
            self.look()
            for spot_id in close:
                if spot_id not in self.where:       # not seen: where it was asked to be put
                    self.laid(spot_id)
        return_place.say(place, to["id"])
        return place

    # --- one hold ---

    def pick(self, name, spot, raise_m=0.0, back_m=0.0, stack=None, aim_xy=None, yaw_deg=None, learned=False):
        """Hover over the spot (the layout's xy stands for a detection; or where set_down left its tile beside it) and run the policy.
        raise_m: a hover this much higher, for a tile on top of another; back_m: this much nearer the robot along x (wall_test.py).
        stack: for the scripted pick, how high the tile lies and what stands beside it (scripted_pick.Picker's level_m and beside_m);
        aim_xy, yaw_deg: where the camera has it and how it's turned there, if not as the spot has it (lay.wall, lay.flat).
        learned: the default policy makes this pick, not the script (`self.learned`), from a hover over aim_xy.
        Returns {"hover", "run", "attempt", "holding", "policy", ...} or {"unreachable": True}. The arm is left holding at rest, or with
        `direct` lifted clear over the spot (a miss, an abort or a takeover still rests: a person is asked next)."""
        policy = self.learned if learned else self.policy
        if self.scripted and not learned and stack is None:         # it would go where the last tile was
            raise ValueError("the scripted pick has to be told where the tile lies: give stack (mahjong/scripted_aim.py)")
        if (self.direct or self.beside) and self.arm.is_at_rest():       # the arm's out of the picture now, and won't be at the set-down
            self.look()
        x, y = at = [float(v) for v in self.beside.get(spot["id"], spot["xy"])]
        hx, hy = self.correction.apply(*(aim_xy if learned and aim_xy else at))         # the script goes to aim_xy itself; the policy starts over it
        hx -= back_m
        h = dict(policy.hover)
        lower = (self.args.hover_lower_mm or 0.0) / 1000 - raise_m      # bench.py --hover-lower-mm: offset and clearance together
        h["offset_m"] -= lower
        h["clearance_m"] -= lower
        attempt = self.session.attempt_dir(name)
        recoveries = self.arm.recoveries
        self.terminal.start()
        try:
            hover = self.arm.hover(hx, hy, h["offset_m"], h["clearance_m"], h["gripper"], direct=self.direct,
                                   heading_deg=layout.hover_heading(h, spot))
            if hover is None:
                return {"unreachable": True, "attempt": attempt}
            self.abort.clear()
            if stack is not None:
                policy.aim(aim_xy or at, (spot.get("yaw_deg") or 0.0) if yaw_deg is None else yaw_deg, **stack)
                if self.args.sim:
                    self.arm.robot.level_m = stack["level_m"]
            run = policy.run(self.arm, self.wrist, attempt, abort=self.abort,
                                  **({"takeover": self.takeover} if self.takeover else {}))
            squeezed = self.arm.squeeze()
        finally:
            self.terminal.stop()
        if not (self.direct and not run.get("aborted") and run.get("takeover_step") is None and self.arm.holding()[0]
                and self.arm.lift_clear()):
            self.arm.rest()
        lost_in_it = self.arm.recoveries != recoveries      # the squeeze, the lift, the rest too: not trained on
        if self.takeover:       # a recovery a person showed: saved, and logged as a rescue, before anything else is asked
            self.takeover.save({**run, "takeover_end": "arm"} if lost_in_it and run.get("takeover_step") is not None else run, self.session, policy.id, tile_name=name, detection_xy=at,
                               hover=dict(policy.hover), hover_xy=hover["hover_xy"], hover_offset_m=h["offset_m"],
                               hover_clearance_m=hover["clearance_m"], hover_raise_m=raise_m, hover_back_m=back_m,
                               hover_lower_mm=self.args.hover_lower_mm, hover_correction=self.correction.name,
                               attempt_dir=attempt.name, layout=self.args.layout, spot=spot["id"], spot_xy=spot["xy"],
                               face_down=True)
        holding, command, measured = self.arm.holding()
        # lost anywhere from the hover on, not only while the policy drove. Kept apart from the stop reason, since a camera
        # stop stays one (it has to be reopened) even when the arm was lost too
        arm_lost = self.arm.recoveries != recoveries or run["stop_reason"] == "arm"
        if arm_lost and run["stop_reason"] != "camera":
            run = {**run, "stop_reason": "arm"}
        if holding:
            self.beside.pop(spot["id"], None)
        return {"policy": policy.id, "hover": hover, "picked_xy": [float(v) for v in aim_xy or at], "run": run, "attempt": attempt, "holding": holding, "squeezed_from": squeezed,
                "gripper_command": command, "gripper_measured": measured, "offset_m": h["offset_m"], "arm_lost": arm_lost}

    def show(self, rng, still_held=None):
        """Visit every pose with the tile in the jaws; returns (frames, which pose each is from, "" or why it stopped).
        Between poses the arm is checked: a tile that slipped ends the hold. still_held: that check, for a grip Arm.holding can't see.
        With `direct`, the swing in from the mat and the next move out (the drop zone, the container) go straight. The poses
        are in front of the LeKiwi base (jaws ~200mm out, 85mm+ over the table), as the wall, the zone and the container are:
        until 2026-11-26 both swings passed RAISED_REST, which turned the pan to the rest's -91 degrees and back, past the
        base's side, and so further from the poses and nearer the base than the straight swing ever goes."""
        return self._show(rng, still_held)

    def _show(self, rng, still_held):
        still_held = still_held or (lambda: self.arm.holding()[0])
        frames, from_pose = [], []
        limits = self.arm.joint_limits()
        for name in self.pose_list:
            pose = base_cam_collect.jitter(camera_poses.get(name)["pose"], rng, self.args.jitter_deg)
            pose = {j: min(max(v, limits[j][0]), limits[j][1]) for j, v in pose.items()}     # a nudge never passes a joint's limit
            self.arm.go_to_pose(pose, direct=self.direct)
            self.arm.sleep(self.args.settle_s)
            if not still_held():
                return frames, from_pose, f"the tile was lost at {name}"
            got = []
            for i in range(self.args.frames):
                if i:
                    self.arm.sleep(self.args.gap_s)
                got += grab_frames(self.base, 1)
            if not got:
                return frames, from_pose, "the base camera gave no frames"
            frames += got
            from_pose += [name] * len(got)
            if self.enough and name != self.pose_list[-1] and self.enough(frames, from_pose):
                break
        return frames, from_pose, ""

    def set_down(self, pick, picked_from, to=None, layer="flat", ask=None, neighbours=None):
        """Set the held tile on spot `to` (default: back on `picked_from`), or beside it if its neighbours have drifted (place_for), turned
        as the spot has it. Where it was picked (the camera's reading, else its saved place) stands for its detection. A `layer` "top" pick's raise is taken off, so it's let go at the mat and not a tile's height above it.
        ask: a person to straighten the neighbours when they leave no room; None asks nothing. neighbours: how the tiles around it lie (return_place.near's), from a look
        before the pick with the arm folded, to go by instead of looking now. Returns (Arm.place's result, None if out
        of reach; the (x, y) asked; what the event says of the place)."""
        to = to or picked_from
        held = {"detection_xy": pick.get("picked_xy") or [float(v) for v in picked_from["xy"]],
                "grasp_xy": grip_for_return(pick["run"], pick["hover"]["hover_xy"]),
                "approach_offset_m": pick["hover"]["offset_m"] - wall_test.HOVER_RAISE_M[layer],
                "grasp_clearance_m": wall_test.above_own_level_m(pick["run"].get("grasp_clearance_m"), layer),
                "heading_deg": layout.jaw_heading(to)}
        if not self.direct:
            self.arm.rest()
        if neighbours is None:
            place = self.place_for(held, to, ask)
        else:
            place = return_place.choose_beside(to, [s for s in self.spots if s["id"] != markers.ZONE_ID], neighbours,
                                               reachable=lambda xy: return_place.can_put_down(self.arm, self.returns, held, xy))
            return_place.say(place, to["id"])
        placed, asked = return_place.put_down(self.arm, self.returns, held, place["xy"], direct=self.direct, rest_after=not self.direct)
        if placed is not None:
            self.laid(to["id"])
            self.where[to["id"]] = place["xy"]
            if place["off_spot_m"]:
                self.beside[to["id"]] = place["xy"]
            else:
                self.beside.pop(to["id"], None)         # the last tile's there, if a person took it
        return placed, asked, return_place.fields(place, to)


SETTLE_S = 0.5          # the arm still before a picture
GUIDE_WINDOW = "lay the tile (RealSense view)"


def close_windows():
    """Close every OpenCV window now: with the arm moving nothing pumps them, and the desktop marks them 'not responding'."""
    cv2.destroyAllWindows()
    cv2.waitKey(1)


def guide(realsense, placement, spot, sign, show=None, wait_key=None, text=None, overlay=None, keys="", stacked=False):
    """A live RealSense window until the tile is laid, answered in it or in the terminal: the spot's outline, the end where the picture's top goes, the tile's name.
    Returns "" (laid, go), "s" or "q", or one of `keys` (letters the caller answers to, e.g. play_face_down's "e": the wall's
    empty). The caller closes the window before the arm moves (close_windows): nothing pumps it then.
    `text` replaces the default title; `overlay(frame)` draws on each frame (wall_test.py's picture of what to lay).
    stacked: two tiles go there, one on the other (base_cam_collect.guide_frame)."""
    answers = {13: "", 10: "", 32: "", ord("s"): "s", ord("q"): "q", 27: "q", **{ord(k): k for k in keys}}
    show = show or (lambda image: cv2.imshow(GUIDE_WINDOW, image))
    text = text or (f"Lay {placement['tile']} FACE DOWN on {spot['id']}"
                    + (", then turn it 180" if placement["laying"] == "rotated" else ""))
    with window_input.keys(wait_key=wait_key) as wait_key:
        while True:
            out = base_cam_collect.guide_frame(realsense.snapshot(), spot, realsense.intrinsics, realsense.T_cam_to_base, text, sign, stacked=stacked)
            if overlay is not None:
                overlay(out)
            show(out)
            answer = answers.get(wait_key())
            if answer is not None:
                return answer


def laying(rig, spots, by_eye=True, **how):
    """What a question about tiles on `spots` is asked inside, so it shows their outlines on the live mat (window_input.showing). No
    window with --sim, --no-view or --empty: the rig has no `realsense` then. by_eye: False for tiles lying face up, whose outlines turn green once they're right.
    how: layout.live_view's stacked, overlay."""
    table = getattr(rig, "realsense", None)
    return window_input.showing(None if table is None else layout.live_view(table, spots, by_eye=by_eye, **how))


def draw_picture(frame, rows):
    """The step's side view in the window's bottom left: white and green tiles, the one the arm goes for outlined in yellow."""
    tile_w, tile_h, gap, left = 46, 24, 3, 76
    h = frame.shape[0]
    top = h - 40 - len(rows) * (tile_h + gap)
    cv2.rectangle(frame, (0, top - 26), (max(left + 4 * (tile_w + gap), 310), h - 30), (0, 0, 0), -1)
    cv2.putText(frame, "side view, yellow = the tile the arm goes for", (6, top - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(frame, "robot >", (6, top + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if cell is None:
                continue
            x, y = left + c * (tile_w + gap), top + r * (tile_h + gap)
            colour = (255, 255, 255) if "W" in cell else (60, 150, 60)
            cv2.rectangle(frame, (x, y), (x + tile_w, y + tile_h), colour, -1)
            cv2.rectangle(frame, (x, y), (x + tile_w, y + tile_h), (0, 255, 255) if cell.startswith("[") else (130, 130, 130), 3 if cell.startswith("[") else 1)
    return frame


def prompt(rig, station, step, ask, keys=""):
    """Show what to lay, on the live RealSense window (or the terminal). Returns "", "s" or "q", or one of `keys` (guide)."""
    text = wall_test.step_text(step)
    rig.arm.rest()          # a person reaches in, and the RealSense window shows the mat: the arm out of both
    if rig.realsense is None:
        return ask(f"{text}\nEnter when done (s = skip, q = quit): ").strip().lower()
    print(f"{text}\n  (in the RealSense window or here: Space/Enter when done, s skip, q quit)")
    answer = guide(rig.realsense, {"tile": "", "laying": ""}, station, None, text="\n".join(step["lines"]),
                   overlay=lambda frame: draw_picture(frame, step["picture"]), keys=keys,
                   stacked=len(step["picture"]) > 1 and step["picture"][0][0] is not None)
    close_windows()
    return answer


def table_of(rig):
    """The camera over the mat."""
    return rig.realsense if rig.realsense is not None else rig.desk_camera


def wall_pictures(rig, station):
    """The table with the stack's near end in view: the arm swung aside for it at lay.WALL_ASIDE_AT's stations, then back at the raised rest."""
    table, arm = table_of(rig), rig.arm
    if not arm.is_at_rest():
        arm.rest()
    if rig.direct or rig.beside:        # Rig.pick's look for the hand's tiles, which it takes only with the arm at rest
        rig.look()
    if station["id"] not in lay.WALL_ASIDE_AT:
        frames = lay.pictures(table)
        rig.wall_frame = frames[-1]
        return frames
    arm.step_aside()
    arm.sleep(SETTLE_S)
    for _ in range(2):          # one may have been waiting since before the arm was out of it
        table.snapshot()
    frames = lay.pictures(table)
    rig.wall_frame = frames[-1]
    arm.step_back()
    return frames


def wall_moves(seen, station_id):
    """What a person does about a stack too far off, in words."""
    moves, across, along = [], seen["across_m"], seen.get("along_m")
    if abs(across) > lay.WALL_MOST_M or across > lay.WALL_LEFT_MOST_M.get(station_id, lay.WALL_MOST_M):
        moves.append(f"{abs(across) * 1000:.0f} mm to the {'right' if across > 0 else 'left'}")
    if along is not None and abs(along) > lay.WALL_ALONG_MOST_M:
        moves.append(f"{abs(along) * 1000:.0f} mm {'toward' if along > 0 else 'away from'} the robot")
    return " and ".join(moves)


def look_at_wall(rig, station, layer, ask):
    """Where the overhead camera has the stack (lay.wall), a person asked about one that's strayed too far or can't be read; None: quit.
    One that can't be read is looked at once more, and gone for by the default policy if a tile does stand there, and none nearer the robot (lay.alone): in 20270101_194027_match a person was asked
    7 times about one and all 32 draws held, the 3 told to go anyway too. One not read along the wall where it should be (lay.WALL_ALONG_AT) is left to the default policy
    ("learned" in the result, where the rig has one: rig.learned), or without one looked at once more, then asked about: gone for by the station, a stack 9 mm nearer the robot had its next
    column moved (20261229_201014_wall, draw 5)."""
    table, name = table_of(rig), station["id"]
    looked_again = lost = False

    def person(text):       # they reach in: the arm folded first
        rig.arm.rest()
        with laying(rig, [station], stacked=layer == "top"):
            return ask(text).strip().lower()
    while True:
        seen = lay.wall(wall_pictures(rig, station), station, layer, table.intrinsics, table.T_cam_to_base)
        rig.session.event("wall_look", station=name, layer=layer, **seen)
        if seen["across_m"] is None:        # unclear, or so far off that there's no tile where it looks
            if rig.args.sim:                # the drawn tiles have no green backs
                return seen
            if not lost:
                print("  The camera can't read where the stack stands: looking again.")
                lost = True
                continue
            if rig.learned is not None and lay.alone(rig.wall_frame, station, layer, table.intrinsics, table.T_cam_to_base):
                print(f"  Where the stack stands isn't read ({seen['read']['why']}), but one does: {rig.learned.id} picks this one, not the script.")
                return {**seen, "learned": True}
            answer = person(f"The camera can't read where the stack stands ({seen['read']['why']}). Check it's on {name}, then Enter to look again "
                            "(g = go to the station anyway, q = quit): ")
            if answer in ("q", "g"):
                return seen if answer == "g" else None
            looked_again = lost = False
            continue
        across, along = seen["across_m"], seen.get("along_m")
        where = f"{abs(across) * 1000:.0f} mm to the {'left' if across > 0 else 'right'} of {name}"
        where += " (forward and back not read)" if along is None else f" and {abs(along) * 1000:.0f} mm {'further from' if along > 0 else 'nearer'} the robot"
        if not seen["far"] and along is None and name in lay.WALL_ALONG_AT and not rig.args.sim:
            by_policy = rig.learned is not None and not seen["near"].get("nearer")         # a stack pushed too far is a person's to move
            if not looked_again and not by_policy:          # worth its 10 s only before a person is called: it read 3 of 17 (to 2027-01-01)
                print("  The camera can't read how far forward or back the stack stands: looking again.")
                looked_again = True
                continue
            if by_policy:
                print(f"  How far forward or back the stack stands isn't read ({seen['near']['why']}): {rig.learned.id} picks this one, not the script.")
                return {**seen, "learned": True}
            answer = person(f"The camera can't read how far forward or back the stack stands ({seen['near']['why']}). Check the nearest stack is on {name}, "
                            "then Enter to look again (g = go by the station that way, q = quit): ")
            if answer in ("q", "g"):
                return seen if answer == "g" else None
            looked_again = False
            continue
        if not seen["far"]:
            print(f"  The stack stands {where}" + (": aiming there." if abs(across) >= lay.WALL_ACTS_M or along is not None and abs(along) >= lay.WALL_ALONG_ACTS_M else ", near enough."))
            return seen
        answer = person(f"The stack stands about {where}, too far to go for (left and right as from the robot). Move the wall about {wall_moves(seen, name)}, "
                        "then Enter to look again (g = go to the station anyway, q = quit): ")
        if answer == "q":
            return None
        if answer == "g":
            return seen
