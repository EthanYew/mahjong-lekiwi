"""Connect the hardware a script needs before anything else happens.

Every device is tried; anything missing is listed with what to do about it, and you can plug it in
and retry, or quit — before a session folder is created, so a run that never started leaves nothing
behind. (2026-10-23: a bench run with the LeKiwi unplugged died in lerobot's "Full found motor list:
{}" and left an empty session.)

Mid-run, an arm that stops answering gets the same choice (recover_arm), and every script closes down
through shut_down and put_arm_away, so one device failing doesn't keep the others open. (2026-11-27: two
record runs died on a servo read, then again in their own cleanup, and neither closed its session.)
"""
import os
import sys
import time
import traceback
from pathlib import Path

from . import config, wrist_usb


class NotReady(Exception):
    """A device that isn't there or isn't answering, with what to do about it."""


class WrongResolution(NotReady):
    """A camera giving frames of the wrong size on a USB link that reads slow: only a replug fixes that, so the wrist
    camera's reopen asks for one at once (wrist_usb.recover) rather than wait 10s telling the person not to replug."""
    waiting_wont_fix = True


def open_arm():
    from .arm import Arm
    if not Path(config.FOLLOWER_PORT).exists():
        raise NotReady(f"no USB port {config.FOLLOWER_PORT}: plug in the LeKiwi board's USB cable")
    try:
        arm = Arm.connect()
        arm.on_lost = recover_arm
        return arm
    except RuntimeError as e:          # lerobot: the port opened but the motors didn't answer
        raise NotReady("the LeKiwi board is connected but the arm's motors aren't answering: switch the "
                       "LeKiwi on (battery) and check the arm's servo cable") from e
    except ConnectionError as e:
        raise NotReady(f"couldn't open {config.FOLLOWER_PORT} or read the arm ({e}): reseat the USB and servo "
                       "cables, or close another program using it") from e


ARM_PROMPT = ("Check the arm's servo cable, the LeKiwi board's USB cable and its battery, and keep clear: it moves on as soon "
              "as it answers. Enter to try again (q to stop): ")


def recover_arm(arm, error, ask=None):
    """An arm that stopped answering mid-run (Arm._io): ask a person to check it, reopen the port and look. Returns once it
    answers, powered and holding its last command, so what was running can carry on. Raises ArmLost when it can't: a person
    stops; the motors lost power (nothing more is sent: any command would move a limp arm from wherever it fell); or it
    never got the last commands (carrying on could jump, but it can still be rested, which starts from its own command).
    Each one logs how it ended (`arm_recovery`)."""
    from .arm import ArmLost
    from .perception import drain_stdin
    from .session import Session
    from .terminal_keys import line_input
    ask = ask or input
    start = time.monotonic()

    def log(outcome):
        if Session.current is not None:
            Session.current.event("arm_recovery", outcome=outcome, error=str(error),
                                  seconds=round(time.monotonic() - start, 2))
            Session.current.intervention("arm_silent", outcome=outcome)       # a hand with one isn't clean

    print(f"\nThe arm stopped answering: {error}")
    with line_input():
        while True:
            drain_stdin()          # keys pressed while it was moving would answer the prompt
            try:
                answer = ask(ARM_PROMPT).strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = "q"
            if answer in ("q", "quit"):
                arm.lost = True
                log("quit")
                raise ArmLost("Stopped: the arm wasn't answering.")
            try:
                arm.reopen()
                state = arm.since_lost()
                break
            except Exception as problem:
                print(f"Still not answering: {problem}")
    log(state)
    if state == "unpowered":
        arm.lost = True
        raise ArmLost("Stopped: the arm's motors lost power. Check the battery and cables, put the arm at rest and start again.")
    if state == "missed":
        raise ArmLost("Stopped: the arm answers again, but it never got the last commands, so carrying on could make it jump.")
    print("The arm answers and is where it was left: carrying on.")


def shut_down(*steps):
    """Run each step of a script's cleanup in turn, whatever happens to the others. A failure is printed; the steps after
    it run while it's being handled, so a session closing among them records it, and then it's raised: the script doesn't
    report success. Not when the cleanup already runs because of an error: that one stays the one raised."""
    leaving = sys.exc_info()[1] is not None
    for number, step in enumerate(steps, 1):
        try:
            step()
        except BaseException as error:
            if isinstance(error, Exception):
                print("  (closing down: this step failed; going on)")
                traceback.print_exc()
            else:                           # a stop or Ctrl-C
                print(f"  (closing down: {str(error) or type(error).__name__}; going on)")
            if not leaving:
                shut_down(*steps[number:])  # in here, so they see this error
                raise


def put_arm_away(arm, rest=None, ask=None):
    """The arm's part of a cleanup: rest it (`rest`, for a script with more to do there), then disconnect, which switches
    its motors off. If it didn't get to rest that would drop it, so a person is asked to hold it first; without an answer
    the motors are left as they are. A rest that failed is raised once that's done, so the run doesn't end as if nothing
    happened. Otherwise whether it disconnected."""
    from .perception import drain_stdin
    from .terminal_keys import line_input
    if getattr(arm, "lost", False):         # given up on (a person quit, or its motors lost power): nothing more is sent
        print("The arm was given up on, so nothing is sent to it: switch the LeKiwi off before moving the arm by hand.")
        arm.leave_powered()
        return False
    try:
        (rest or arm.rest)()
    except BaseException as error:          # a second Ctrl-C and ArmLost too
        print(f"\nThe arm didn't finish going to rest ({str(error) or type(error).__name__}). Switching its motors off lets "
              "it fall from where it is.")
        try:
            with line_input():
                drain_stdin()
                (ask or input)("Hold the arm, then Enter to switch the motors off: ")
        except BaseException:
            print("Leaving the motors as they are: switch the LeKiwi off before moving the arm by hand.")
            arm.leave_powered()
        else:
            arm.disconnect(settled=False)
        raise
    return arm.disconnect()


def check_resolution(camera, frame, path, sys_bus="/sys/bus/usb/devices"):
    """Raise NotReady (releasing the camera) unless `frame` is config.WRIST_RESOLUTION, which the base camera shares. On
    2026-11-12 a replugged wrist camera came back on a 12 Mbit/s USB link giving 160x120 magenta frames; it opened and read
    fine, so the reopen took it, and the policy ran on them to its time cap (20261112_155318_holdup, 050). WrongResolution
    when the link reads slow (waiting won't fix it); plain NotReady otherwise, as a camera still coming up might be."""
    width, height = config.WRIST_RESOLUTION
    if frame is None or frame.shape[:2] == (height, width):
        return
    camera.release()
    port = wrist_usb.port_of(path)
    speed = wrist_usb.link_speed(port, sys_bus) if port else None
    size = f"the {camera.label} gives {frame.shape[1]}x{frame.shape[0]} frames, not {width}x{height}"
    if speed is not None and speed < 480:
        raise WrongResolution(f"{size}, USB link at {speed:g} Mbit/s instead of 480: unplug it and plug it back in firmly "
                              "(a slow link means the cable or its plug isn't making good contact)")
    raise NotReady(f"{size}: it may still be coming up, so retry; if it stays that size, unplug it and plug it back in firmly")


def open_wrist_camera():
    from .camera import WristCamera
    if not os.path.exists(config.WRIST_CAM):
        raise NotReady(f"no wrist camera at {config.WRIST_CAM}: plug in / replug the wrist camera's USB")
    camera = WristCamera()
    ok, frame = camera.read()
    if not ok:
        camera.release()
        raise NotReady("the wrist camera opened but gives no frames: replug it")
    wrist_usb.remember_port()          # before the size check: a slow camera is still on this port
    check_resolution(camera, frame, config.WRIST_CAM)
    return camera


def open_realsense():
    import pyrealsense2 as rs
    serials = [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
    if config.REALSENSE_SERIAL not in serials:
        raise NotReady(f"RealSense {config.REALSENSE_SERIAL} not found (seen: {serials or 'none'}): plug it in")
    from .perception import RealSense
    return RealSense()


def open_gamepad(**kwargs):
    from .gamepad import GamepadTeleop
    try:
        return GamepadTeleop(**kwargs)
    except RuntimeError as e:
        raise NotReady(f"{e} — switch the controller on / pair it") from e


def open_base_camera():
    from .camera import BaseCamera, read_within
    if not os.path.exists(config.BASE_CAM):
        raise NotReady(f"no base camera at {config.BASE_CAM}: plug it in, and check `ls -l /dev/basecam /dev/wristcam` "
                       "(docs/face_down_plan.md, 'The camera fix')")
    camera = BaseCamera()
    ok, frame = read_within(camera)
    if not ok:
        camera.release()
        raise NotReady("the base camera opened but gives no frames: replug it")
    check_resolution(camera, frame, config.BASE_CAM)
    return camera


OPENERS = {"arm": open_arm, "wrist_camera": open_wrist_camera, "realsense": open_realsense, "gamepad": open_gamepad,
           "base_camera": open_base_camera}
CLOSE = {"arm": lambda a: a.disconnect(), "wrist_camera": lambda c: c.release(), "realsense": lambda r: r.close(),
         "gamepad": lambda g: g.close(), "base_camera": lambda c: c.release()}


def _settled(open_camera):
    """A camera that keeps giving frames for wrist_usb.SETTLE_S: a flapping one opens fine and drops again at once."""
    from .camera import read_within
    camera = open_camera()
    end = time.monotonic() + wrist_usb.SETTLE_S
    while time.monotonic() < end:
        if not read_within(camera)[0]:
            camera.release()
            raise NotReady("the wrist camera dropped again straight away")
    return camera


def _log_recovery(record):
    from .session import Session
    print(f"Wrist camera recovery: {record['outcome']} after {record['seconds']}s.")
    if Session.current is not None:
        Session.current.event("wrist_camera_recovery", **record)


def reopen_wrist_camera(camera, ask=None, openers=None):
    """Release a wrist camera that stopped giving frames (camera.LOST_S) and get it back: give it a moment, then the
    usual retry / quit (connect). No power cycle: it has never recovered one, 0 of 9 (wrist_usb). Each one logs how it
    ended (wrist_usb). Returns the new camera; a simulated one comes back as is."""
    if getattr(camera, "simulated", False):
        return camera
    try:
        camera.release()
    except Exception:
        pass
    print(f"Wrist camera lost: waiting up to {wrist_usb.RETURN_WAIT_S:.0f}s for it to come back. Don't replug it yet.")
    from .perception import drain_stdin
    drain_stdin()          # keys pressed while it was lost would answer connect's retry prompt
    opener = (openers or OPENERS)["wrist_camera"]
    recovered, record = wrist_usb.recover(lambda: _settled(opener))
    if record.get("refused"):
        print(f"The wrist camera came back wrong ({record['refused']}). Replug it now.")
    if recovered is None:
        drain_stdin()      # and so would keys pressed during the wait
        start = time.monotonic()
        try:
            recovered = connect(["wrist_camera"], ask=ask, openers=openers, recover_wrist=False)["wrist_camera"]
        except SystemExit:
            _log_recovery({**record, "outcome": "quit", "seconds": round(record["seconds"] + time.monotonic() - start, 2)})
            raise
        record = {**record, "outcome": "person", "seconds": round(record["seconds"] + time.monotonic() - start, 2)}
    _log_recovery(record)
    return recovered


def connect(needed, gamepad_kwargs=None, ask=None, openers=None, recover_wrist=True):
    """Open every device in `needed` (names from OPENERS). Returns {name: device}. Lists what's missing
    and offers retry (Enter) or quit (q, raises SystemExit after closing whatever did open). A wrist camera that's gone
    from USB gets one port power cycle before that (never one that's there: another program may be using it)."""
    ask = ask or input
    if recover_wrist and openers is None and "wrist_camera" in needed and not os.path.exists(config.WRIST_CAM):
        print(f"No wrist camera at {config.WRIST_CAM}: trying a power cycle of its USB port.")
        camera, _ = wrist_usb.recover(OPENERS["wrist_camera"], wait_s=0)
        if camera is not None:
            camera.release()
    openers = openers or OPENERS
    devices = {}
    while True:
        problems = []
        for name in needed:
            if name in devices:
                continue
            try:
                kwargs = (gamepad_kwargs or {}) if name == "gamepad" else {}
                devices[name] = openers[name](**kwargs)
            except NotReady as e:
                problems.append(f"  {name}: {e}")
            except Exception as e:     # anything unexpected: still offer a retry rather than a traceback
                problems.append(f"  {name}: {type(e).__name__}: {e}")
        if not problems:
            return devices
        print("Not ready:\n" + "\n".join(problems))
        if ask("Fix that, then Enter to retry (q to quit): ").strip().lower() in ("q", "quit"):
            for name, device in devices.items():
                try:
                    CLOSE[name](device)
                except Exception:
                    pass
            raise SystemExit("Quit before starting — no session was created.")
