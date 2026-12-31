"""Face-down play (scripts/play_face_down.py): the pieces with no hardware in them. The turn plan with no end, the window
that says where to lay the hand and the wall, the sheet a person checks the 13 reads on, and the score of a hand's reads
once a person has reviewed its photos (base_cam_review.py --play).

The hand is read by the arm, not typed in. Each slot's tile is picked, shown to the base camera at the saved poses, set
back, and named by the reader. A person checks all 13 before the first draw, and every drawn tile, unless --unattended.
Unattended, the reader's name is taken. Its photos are saved for training either way, filed under the name the hand used,
and nothing trains on them until a person has reviewed them (base_cam.not_yet_reviewed).

With --reveal the hand isn't read by the arm: a person lays the 13 face up, the overhead camera names them all at once, the person
checks the names and turns the tiles over in place (reveal_lines, at_slots, not_revealed, not_flipped, reveal_frame).
"""
import math

import cv2
import numpy as np

from . import base_cam, base_cam_collect, config, game, hand_view, layout, perception, photo_review, play_log, wall_test
from .session import read_events

PLAY_KIND = base_cam_collect.PLAY_KIND
RESHOW_BELOW = 0.6      # a read under this is no name: the tile is set down, picked up again and shown again. Of 185 reviewed play holds
                        # (to 2026-12-29) the 178 right were 0.64 and up, 4 of the 7 wrong under it: one with its back to the camera at 0.12
REVEAL_SCANS = 3        # --reveal: scans of the 13 lying face up, each config.DETECTION_FRAMES frames, voted together (play.py's REGISTER_SCANS)
OFF_OUTLINE_M = 0.012   # --reveal: a tile turned over further than this from its place is put back first. A judgment: a policy goes to the
                        # saved place, not the tile, and the scripted pick starts to miss between 6 and 16mm
SIM_HAND = ["1C", "2C", "3C", "5C", "5C", "7C", "7C", "9C", "9C", "1B", "1B", "2C", "3C"]      # what --sim --reveal finds laid
END_KEY = "e"           # in the wall's window: the wall's empty, end the hand (a draw)
STATION_COLOUR, ZONE_COLOUR = (255, 170, 0), (0, 165, 255)
FLOW = ("The hand: you lay 13 tiles green side up and the wall, the arm picks each tile up, shows it to the base camera and puts it back.\n"
        "Then each turn it draws from the wall and shows the tile, then throws it in the container or sets it on the drop zone\n"
        "to take a hand tile's place. You feed the wall\n"
        "when asked (e in the window: the wall's empty, end the hand). A line starting 'Noted' goes on the end-of-hand list.")
REVEAL_FLOW = ("The hand: you lay 13 tiles FACE UP and the wall, the overhead camera names all 13, you check the names and turn the\n"
               "tiles over where they lie. The arm doesn't pick any of them up to read it.\n" + FLOW.split("\n", 1)[1])


def next_draw(turn, wall_left):
    """The turn's draw with `wall_left` tiles on the station: the top one of two, the only one, or with none, the next stack is fed onto it first
    and is taken to be two high until the draw finds otherwise (crude_run.Run.pick)."""
    return {"turn": turn, "layer": "bottom" if wall_left == 1 else "top", "feed_before": wall_left == 0}


def wall_left_after(turn):
    """The tiles left on the station after `turn` turns from a wall two high all along: for a checkpoint from before it was saved."""
    return 2 if turn == 0 else turn % 2


def unfinished_turn(events, done, wall_left=None):
    """The turn after `done` (the checkpoint's) if it began moving tiles and stopped before its checkpoint: a quit at its
    read, at a step done by hand, or Ctrl-C. {turn, layer, choice (its play_log.choice, or None before one), drawn (the tile
    left the wall: a draw that held it, one done by hand, or a read, which only follows a tile drawn)}, or None if it never started or
    only reached the feed. A resume can't redo it as it stands once the tile has left the wall, and from the choice on the
    discard may be half done. A draw that only missed left the tile where it was: the turn is redone, the feed not asked again.
    wall_left: the checkpoint's tiles on the station (None: an older one, by the turn). A stack found one high is "bottom": its one tile lies on the mat."""
    turn = done + 1
    if not any(e["type"] == "fd_turn_start" and e.get("turn") == turn for e in events):
        return None
    of_turn = [e for e in events if e.get("turn") == turn]
    if not any(e["type"] in ("crude_pick", "crude_break", "fd_wall_look") for e in of_turn):     # the look at the wall comes after its feed
        return None
    choice = next((play_log.choice(e) for e in reversed(of_turn) if e["type"] in play_log.CHOICES), None)
    drawn = any((e["type"] == "crude_pick" and e.get("step") == "draw" and e.get("held")) or e["type"] in ("crude_read", "crude_drawn_by_hand")
                for e in of_turn)
    layer = next_draw(turn, wall_left_after(done) if wall_left is None else wall_left)["layer"]
    for e in of_turn:               # what was found out about the stack since, the last word standing
        if e["type"] == "fd_one_high":
            layer = "bottom"
        elif e["type"] == "fd_wall_left":
            layer = "top" if e["left"] else "bottom"
    return {"turn": turn, "layer": layer, "choice": choice, "drawn": drawn}


def unfinished_lines(left, station_id):
    """What a person does before a resume carries on from an unfinished turn (unfinished_turn)."""
    c = left["choice"]
    if c is None and not left["drawn"]:     # the draw only missed: nothing to put right
        return []
    if c is None:           # the feed before it, if any, was done: the resume doesn't ask for it again
        where = f"on top of the stack on station {station_id}" if left["layer"] == "top" else f"on station {station_id}"
        return [f"Turn {left['turn']} stopped before its discard. Put the tile it drew (in the jaws or on the drop zone) back "
                f"on the wall, {where}, face down as it was, and clear the drop zone. The turn is drawn again"]
    from_where = f"from {c['slot']}" if c["slot"] else "the drawn tile, from the jaws or the drop zone"
    return [f"Turn {left['turn']} stopped after choosing its discard. Make the table match it: {c['discard']} ({from_where}) "
            "in the discard container" + (f", the drawn {c['drawn']} on {c['slot']}" if c["slot"] else "") + ", the drop zone clear"]


def lay_lines(station_id, stacks, slots):
    return [f"Lay {len(slots)} tiles GREEN side up, one on each green outline ({slots[0]}-{slots[-1]})",
            f"The wall: {stacks} stacks of 2 from WALL ({station_id}, blue), running away from the robot",
            "Keep the drop zone (orange) clear"]


# --- the hand revealed at the start (--reveal) ---

def reveal_lines(station_id, stacks, slots):
    return [f"Lay {len(slots)} tiles FACE UP, one on each green outline ({slots[0]}-{slots[-1]})", *lay_lines(station_id, stacks, slots)[1:]]


def flip_lines(slots):
    return [f"Turn all {len(slots)} over where they lie, GREEN side up, back on their outlines",
            "One at a time: two swapped here would be a wrong hand"]


def at_slots(spots, tiles, faint=()):
    """{slot: the tile a scan saw there, or None}. One too unsure to name (perception.faint_tiles) is still a tile: "faint" is set."""
    seen = {}
    for spot in spots:
        tile = layout.nearest_tile(tiles, spot["xy"])
        if tile is None and (tile := layout.nearest_tile(faint, spot["xy"])) is not None:
            tile = {**tile, "faint": True}
        seen[spot["id"]] = tile
    return seen


def not_revealed(seen):
    """{slot: what's wrong} before the hand can be named: an empty slot, or a tile lying green side up."""
    return {slot: "no tile seen" if tile is None else "green side up" for slot, tile in seen.items()
            if tile is None or perception.is_back(tile)}


def not_flipped(scans, spots, sees_backs):
    """{slot: what's wrong} before the arm goes for a hand just turned over: every slot has to show a back, near its place. scans:
    at_slots' dicts, one or more. A back that one scan leaves out is forgiven; a face that any of them reads isn't. Weights without the
    back class (perception.sees_backs) can only say a face still shows."""
    wrong = {}
    for spot in spots:
        slot = spot["id"]
        tiles = [scan[slot] for scan in scans if scan[slot] is not None]
        backs = [t for t in tiles if perception.is_back(t)]
        faces = [t for t in tiles if not perception.is_back(t) and not t.get("faint")]
        if faces:
            wrong[slot] = f"still face up ({faces[-1]['tile_name']})"
        elif backs:
            off = math.dist(np.median([t["xy"] for t in backs], axis=0), spot["xy"])
            if off > OFF_OUTLINE_M:
                wrong[slot] = f"{off * 1000:.0f} mm off its outline"
        elif sees_backs:
            wrong[slot] = "no back seen"
    return wrong


def problem_text(wrong):
    return ", ".join(f"{slot} {what}" for slot, what in wrong.items())


def reveal_guess(votes, slot):
    """The scans' name for a slot, as base_cam.read_held gives one: {name, confidence (its mean over the scans), votes}. None
    without a name the game can play."""
    name, _, _ = votes.leader(slot)
    if name is None or not game.is_playable(name):
        return None
    reads = votes.confidences[slot].get(name)
    return {"name": name, "confidence": round(sum(reads) / len(reads), 4) if reads else 0.0, "votes": dict(votes.totals[slot])}


def reveal_frame(image, spots, seen, hand, votes, intrinsics, T_cam_to_base):
    """The mat with each tile's name on it, as play.py's hand check shows it: the doubtful ones picked out, with why."""
    tiles = []
    for spot in spots:
        slot, tile = spot["id"], seen[spot["id"]] or {}
        name = hand.get(slot)
        why, could_be = votes.worth_a_look(slot, name) if name else (["the camera can't name it"], [])
        tiles.append({"id": slot, "xy": tile.get("xy", spot["xy"]), "name": name,
                      "box": (*tile["pixel"], *tile["box_px"]) if "pixel" in tile and "box_px" in tile else None,
                      **({"why": "; ".join(why), "could_be": could_be} if why else {})})
    return hand_view.compose(image, tiles, "Check every name against its tile", intrinsics, T_cam_to_base)


def sim_reveal(mat, spots):
    """The sim's hand laid face up: a name on each slot's tile."""
    for spot, name in zip(spots, SIM_HAND):
        mat.nearest(*spot["xy"])["tile_name"] = name


def sim_flip(mat, spots):
    """The sim's hand turned over, on a detector that knows backs."""
    for spot in spots:
        mat.nearest(*spot["xy"])["tile_name"] = config.BACK
    mat.names = [*(n for n in mat.names if n != config.BACK), config.BACK]


def feed_step(station_id):
    step = wall_test.feed_step(station_id)
    return {**step, "lines": [*step["lines"], f"{END_KEY} = the wall's empty: end the hand"]}


def _outline(out, spot, intrinsics, T_cam_to_base, colour, label):
    corners = layout.outline(out, spot, intrinsics, T_cam_to_base, colour, thick=2)
    u = int(corners[:, 0].mean())
    cv2.putText(out, label, (u - 4 * len(label), int(corners[:, 1].max()) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 2)


def mark_wall_and_zone(out, station, zone, intrinsics, T_cam_to_base, stacked=True):
    """The wall's station (blue; the top tile of two in yellow) and the drop zone (orange, to be kept clear) on the frame, told apart from the slots."""
    _outline(out, station, intrinsics, T_cam_to_base, STATION_COLOUR, "WALL: top tile yellow" if stacked else "WALL")
    if stacked:
        layout.outline(out, station, intrinsics, T_cam_to_base, base_cam_collect.TOP_TILE_COLOUR, up_m=config.TILE_THICKNESS_M)
    _outline(out, zone, intrinsics, T_cam_to_base, ZONE_COLOUR, "zone: clear")


def lay_hand_frame(image, hand_spots, station, zone, intrinsics, T_cam_to_base, lines, keys=True):
    """The RealSense frame with the hand's outlines (green, each slot named), the wall's station (blue: the bottom tile, yellow: the top one) and the drop zone
    (orange): where a person lays the hand and the wall. Nothing can see a back, so this is by eye.
    keys: say which keys answer (not on play_match.py's page, which has buttons)."""
    out = layout.draw(image, hand_spots, intrinsics, T_cam_to_base, states={s["id"]: "ok" for s in hand_spots})
    mark_wall_and_zone(out, station, zone, intrinsics, T_cam_to_base)
    if lines:
        cv2.rectangle(out, (0, 0), (out.shape[1], 10 + 26 * len(lines)), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (10, 25 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    if keys:
        cv2.putText(out, "Space/Enter: laid, go    q: quit    (here or in the terminal)", (10, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return out


def tile_photo(frames, from_pose, boxes, size=150):
    """The first photo with a tile box, cropped as the reader sees it; a grey square without one."""
    for frame, pose in zip(frames, from_pose):
        if pose in boxes:
            return cv2.resize(base_cam.tile_frame(frame, boxes[pose]), (size, size))
    return np.full((size, size, 3), 90, np.uint8)


def hand_sheet(slots, photos, hand, guesses, low=RESHOW_BELOW, columns=7, size=150):
    """All 13 reads in one picture: each slot's photo, the name the hand has and the reader's confidence; a read under `low`,
    one a person typed, or none at all is outlined red. photos: {slot: image}; guesses: {slot: read_held's guess or None}."""
    rows = -(-len(slots) // columns)
    cell_h = size + 44
    sheet = np.zeros((40 + rows * cell_h, columns * (size + 8) + 8, 3), np.uint8)
    cv2.putText(sheet, "The robot's hand. Enter if every name is right, or type the wrong ones: S3=5C S9=EW",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for n, slot in enumerate(slots):
        x, y = 8 + (n % columns) * (size + 8), 40 + (n // columns) * cell_h
        sheet[y:y + size, x:x + size] = photos.get(slot, np.full((size, size, 3), 90, np.uint8))
        guess = guesses.get(slot)
        sure = guess is not None and guess["name"] == hand[slot] and guess["confidence"] >= low
        colour = (0, 200, 0) if sure else (40, 40, 230)
        cv2.rectangle(sheet, (x - 2, y - 2), (x + size + 1, y + size + 1), colour, 2)
        said = f"{guess['confidence']:.0%}" if guess is not None and guess["name"] == hand[slot] else ("typed" if guess is None else f"read {guess['name']}")
        cv2.putText(sheet, f"{slot} {hand[slot]}", (x, y + size + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        cv2.putText(sheet, said, (x, y + size + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    return sheet


def bad_names(fixes):
    """The corrections whose name isn't a tile's."""
    return [f"{slot}={name}" for slot, name in fixes.items() if not game.is_playable(name)]


def summary(turns, result, grade, unattended, reads, corrections, by_hand, silent_errors, audited, waiting, on_word=None):
    """What one hand did: how it ended and its grade, the reads and how many a person corrected, steps done by hand, the
    end check (on_word: why it was taken on a person's word instead), and the holds that wait for review."""
    return {"result": result, "turns": turns, "grade": grade, "mode": "unattended" if unattended else "attended",
            "reads": reads, "corrected": corrections, "by_hand": by_hand, "silent_errors": silent_errors,
            "end_check": audited, "holds_waiting_for_review": waiting, **({"end_check_on_word": on_word} if on_word else {})}


def played(events, state):
    """What a finished hand did, from its session's log and checkpoint: the same keys as the running script's Player.played,
    for an end check done afterwards (play_face_down.py --end-check). Counts are this session's own, as the script's are
    after a --resume."""
    of = lambda kind: [e for e in events if e["type"] == kind]
    starts, wins = of("fd_turn_start"), of("win")
    return {"turns": len(of("turn_done")) + len(wins),
            "reads": len(of("fd_register_read")) + len(of("crude_read")),
            "corrected": sum(e["kind"] == "name_corrected" for e in of("intervention")),
            "breaks": [{k: e[k] for k in ("turn", "step", "what", "by_hand")} for e in of("crude_break")],
            "slots": starts[-1]["slots"] if starts else list(state["hand"]),
            "hand": state["hand"], "winning": wins[-1]["drawn"] if wins else None, "discards": state["discards"]}


def break_lines(breaks):
    """Where the hand broke, one line each (the crude run's list, without its reader line: here the reader's names aren't a person's)."""
    return ["Where it broke:"] + [f"  turn {b['turn']} {b['step']}: {b['what']}" + (" (done by hand)" if b["by_hand"] else "")
                                  for b in breaks] if breaks else ["Nothing broke."]


def summary_lines(s):
    mode = "Unattended hand" if s["mode"] == "unattended" else "Hand"
    lines = [f"{mode} over ({s['result']}) after {s['turns']} turn(s): {s['grade'] or 'not graded (it stopped before the end check)'}",
             f"{s['reads']} reads, {s['corrected']} corrected by a person, {s['by_hand']} step(s) done by hand",
             f"End check: taken on a person's word, not done tile by tile: {s['end_check_on_word']}" if s.get("end_check_on_word")
             else f"End check: {s['silent_errors']} tile(s) the robot had wrong" if s["end_check"]
             else "End check skipped: nothing says the hand was right"]
    if s["holds_waiting_for_review"]:
        lines.append(f"{s['holds_waiting_for_review']} hold(s) wait for review before the reader trains on them: python scripts/base_cam_review.py --play")
    return lines


# --- a hand's reads, scored once a person has reviewed its photos ---

def scored_reads(folder, review=None):
    """Every hold of a play session: [{shot, where, turn, guess, confidence, filed (the name the hand used), filed_by,
    truth (the reviewed name; None until reviewed, or when every photo was marked wrong without a name), no_tile (a person
    said a photo of it shows no tile: its name can't be checked from them)}]."""
    review = base_cam.load_review() if review is None else review
    events = read_events(folder)
    truths = {}
    for row in base_cam.rows(folder, review):
        truths.setdefault(row["shot"], []).append(row["truth"])
    out = []
    for e in events:
        if e["type"] != "holdup_shot":
            continue
        names = truths.get(e["shot"], [])
        out.append({"shot": e["shot"], "where": e.get("spot"), "turn": e.get("turn"), "guess": e.get("guess"),
                    "confidence": e.get("guess_confidence"), "filed": e["tile"], "filed_by": e.get("filed_by"),
                    "truth": max(set(names), key=names.count) if names else None,
                    "reviewed": all(k in review for k in _keys(folder, e)),
                    "no_tile": any(photo_review.shows_no_tile(review.get(k)) for k in _keys(folder, e))})
    return out


def _keys(folder, shot):
    """A shot's review keys: its first photo at each pose (base_cam._shots)."""
    first = {}
    for f, pose in zip(shot["files"], shot.get("frame_poses") or [None] * len(shot["files"])):
        first.setdefault(pose, f"{folder.name}/{f}")
    return list(first.values())


def changed_choices(folder, reads):
    """The draws a wrong read changed the discard of: what the hand, as the robot had it, would have thrown with the
    tile's real name. [{turn, read, truth, discarded, would_discard}]."""
    played = play_log.hand(read_events(folder))
    turns = {t["turn"]: t for t in played["turns"]}
    if played["win"]:           # the win's draw threw nothing: a wrong read there is a win that wasn't
        win = played["win"]
        turns[win["turn"]] = {"before": win["before"], "seen": win["seen"], "discard": None}
    out = []
    for r in reads:
        turn = turns.get(r["turn"])
        if r["truth"] is None or r["filed"] == r["truth"] or not str(r["where"]).startswith("draw") or not turn or not turn["before"]:
            continue
        _, candidates = game.choose_discard(turn["before"], r["truth"], turn["seen"])
        would = candidates[0]["tile_name"]
        if would != turn["discard"]:
            out.append({"turn": r["turn"], "read": r["filed"], "truth": r["truth"], "discarded": turn["discard"], "would_discard": would})
    return out


def report_lines(folder, reads, changes):
    done = [r for r in reads if r["reviewed"]]
    waiting = len(reads) - len(done)
    named = [r for r in done if r["truth"] is not None]
    right = [r for r in named if r["guess"] == r["truth"]]
    lines = [f"{folder.name}: {len(reads)} hold(s), {len(done)} reviewed, {waiting} waiting (python scripts/base_cam_review.py --play)"]
    if named:
        lines.append(f"Reader: right on {len(right)} of {len(named)} reviewed reads ({len(right) / len(named):.0%})")
    lines += [f"  {r['where']}: read {r['guess'] or 'nothing'}" + (f" ({r['confidence']:.0%})" if r["confidence"] is not None else "")
              + f", really {r['truth']}" + (", the hand used the reader's name" if r["filed"] != r["truth"] else ", a person corrected it")
              for r in named if r["guess"] != r["truth"]]
    if changes:
        lines.append("Discards a wrong read changed:")
        lines += [f"  turn {c['turn']}: read {c['read']} (really {c['truth']}), threw {c['discarded']}; would have thrown {c['would_discard']}"
                  for c in changes]
    return lines
