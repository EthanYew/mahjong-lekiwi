"""Has something moved? Asked before the arm trusts the overhead camera with a place, and again when its grips all come out off the same way.

On 2026-12-29 the RealSense had shifted by about 10 mm on the mat since the runs its map was checked on, and nothing said so: a whole hand was
gripped 4-8 mm too far out, near the tiles' far edge (20261229_224836_play_fd). Lined up again, the next 11 came out 0.5 mm the other way (median).

- camera_ok: at the start of a run, where the robot is in the picture against setup_check.py's reference.
- grips_ok: before a pick, whether wrist_shadow.Drift has seen a run of tiles off the same way (it's fed by ScriptedPick.run).

A person is asked, never the aim changed: what moved is theirs to put back, and a shift learned from it would be wrong the moment they did.
"""
from . import config
from . import setup_check as sc
from .hover_correction import setup_fingerprint
from .perception import drain_stdin

FIX = "Nudge it back and press Enter to look again, or q and line it up in a window with: python scripts/setup_check.py --skip-tiles"


def camera_now(table, reference):
    """setup_check's camera check on the live picture (the arm has to be at rest), or {"why"} when there's nothing to check it against."""
    if reference is None or reference.get("realsense_image") is None:
        return {"why": "no setup reference is saved (setup_check.py --save-reference)"}
    if reference.get("calibration") != setup_fingerprint():
        return {"why": "the saved setup reference is from another calibration (setup_check.py --save-reference, on a setup that works)"}
    shifts = [sc.image_shift(reference["realsense_image"], table.snapshot(), reference["region"]) for _ in range(sc.GUIDE_FRAMES)]
    return sc.steady_camera(shifts, sc.mm_per_px(table.intrinsics, table.T_cam_to_base))


def moved(result):
    """Off by more than a pick can take. A small turn alone isn't: the 40 of 40 runs of 2026-12-27 stood 0.5 degrees off the reference.
    A robot that can't be found in the picture counts: a big move looks like that."""
    return "shift_mm" not in result or result["shift_mm"] > sc.LIMITS["camera_mm"][0] or sc.grade(result["rotation_deg"], "camera_deg") == "fail"


def answer_to(ask, text):
    """A key pressed while the arm was moving isn't the answer."""
    drain_stdin()
    return ask(text).strip().lower()


def camera_ok(arm, table, ask, session, sim=False, reference=None):
    """Whether the overhead camera is where it was: "ok", "unchecked", "fixed" (it had moved, and was put right), "anyway" (it has, and a person goes on)
    or "quit". Call it with the jaws empty."""
    if sim or table is None:
        return "unchecked"
    reference = reference or sc.load_reference()
    asked = False
    while True:
        arm.rest()
        # exactly the reference's pose, as setup_check.py: rest() leaves an arm found parked up to 3 degrees off, and the folded arm is half of what's matched
        arm.move_to({j: config.REST_POSE[j] for j in config.ARM_JOINTS}, 1.0)
        arm.sleep(1.0)
        for _ in range(2):          # one may have been waiting since before the arm was out of it
            table.snapshot()
        result = camera_now(table, reference)
        checked = "status" in result
        off = checked and moved(result)
        session.event("camera_check", moved=off, **result)
        if not checked:
            print(f"WARNING: the overhead camera's place isn't checked: {result['why']}.")
            return "unchecked"
        text = sc.camera_text(result)
        if not off:
            print(f"Overhead camera: {text}. Near enough.")
            return "fixed" if asked else "ok"
        asked = True
        steps = sc.guide_steps(result, reference["region"], table.intrinsics, table.T_cam_to_base)
        todo = "; ".join(s["text"] for s in steps if s["status"] != "pass")
        answer = answer_to(ask, f"The overhead camera or the robot has moved, so tiles would be gripped off their middle: {text}.\n  The robot: {todo}. If it was the tripod "
                     f"that got knocked, move that the opposite way.\n  {FIX}. (g = go on anyway): ")
        if answer in ("g", "q"):
            session.event("camera_check_answer", answer=answer)
            return "anyway" if answer == "g" else "quit"


def grips_ok(policy, arm, table, ask, session, sim=False, reference=None):
    """False if a person quits over a run of grips off the same way. Call it with the jaws empty: the arm goes to rest to look at the camera."""
    drift = getattr(policy, "drift", None)
    due = drift.take() if drift is not None else None
    if due is None:
        return True
    session.event("grip_drift", **due)
    print(f"WARNING: {due['text']}")
    camera = camera_ok(arm, table, ask, session, sim, reference)
    if camera == "fixed":       # that's likely what it was. If the next grips are off too, it's said again
        drift.reset()
    if camera in ("fixed", "anyway", "quit"):
        return camera != "quit"
    where = "The overhead camera is where it was, so look at the wrist camera's mount and the jaws" if camera == "ok" else "The overhead camera's place couldn't be checked"
    return answer_to(ask, f"{due['text']} {where}. Enter = go on, q = quit: ") != "q"
