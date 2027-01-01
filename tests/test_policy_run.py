"""policy.run's stopping rules on the simulated arm, with a scripted stand-in for the policy."""
import threading

import numpy as np
import pytest

from mahjong import config, kinematics
from mahjong.arm import Arm
from mahjong.policy import HOLD_CONFIRM_S, run
from mahjong.sim import SimCamera, SimRobot

X, Y = 0.20, -0.14


class ScriptedPickup:
    """Descend (2s), close on the tile (0.5s), lift (2s), hold — as absolute commands, returned as
    deltas from the anchor run() measures. Optionally lets the tile slip at `slip_step`."""
    id = "scripted"

    def __init__(self, arm, slip_step=None):
        self.arm, self.slip_step = arm, slip_step
        hover = arm.commanded()
        down, _ = kinematics.hover_command(X, Y, 0.007, hover["gripper"])
        up, _ = kinematics.hover_command(X, Y, 0.15, 0.0)
        closed = {**down, "gripper": 0.0}
        self.path = (self._ramp(hover, down, 60) + self._ramp(down, closed, 15) + self._ramp(closed, up, 60))
        self.final = up

    @staticmethod
    def _ramp(a, b, n):
        return [{j: a[j] + (k / n) * (b[j] - a[j]) for j in config.JOINTS} for k in range(1, n + 1)]

    def reset(self):
        self.k = 0
        self.anchor = np.array([self.arm.measured()[j] for j in config.JOINTS])

    def step(self, frame, state_delta):
        target = self.path[self.k] if self.k < len(self.path) else self.final
        if target["gripper"] < 11:
            self.arm.robot.holding = True          # the jaws have closed on the tile
        if self.slip_step is not None and self.k >= self.slip_step:
            self.arm.robot.holding = False         # ...and it slips out
        self.k += 1
        return np.array([target[j] for j in config.JOINTS]) - self.anchor


def hovering_arm():
    hover, _ = kinematics.hover_command(X, Y, 0.045, gripper=90.0)
    return Arm(SimRobot(start=hover), sleep=lambda s: None)


def test_stops_once_the_tile_is_held_and_lifted(tmp_path):
    arm = hovering_arm()
    summary = run(ScriptedPickup(arm), arm, SimCamera(), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "done"
    assert not summary["slipped"]
    # lifted past 60mm partway through the 2s lift, then the 1.5s hold check
    assert 3.5 < summary["duration_s"] < 6.0 < config.ACT_DURATION_S
    assert summary["duration_s"] - summary["held_at_s"] >= HOLD_CONFIRM_S - 0.05
    assert np.allclose(summary["grasp_xy"], (X, Y), atol=0.002)
    assert (tmp_path / "act_trace.npz").exists()


def test_a_policy_may_have_its_own_hold_confirm(tmp_path):
    """match_arm.py shortens the scripted pick's."""
    arm = hovering_arm()
    script = ScriptedPickup(arm)
    script.hold_confirm_s = 0.5
    summary = run(script, arm, SimCamera(), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "done" and 0.45 <= summary["duration_s"] - summary["held_at_s"] < 0.7


def test_a_script_that_gave_up_ends_the_attempt(tmp_path):
    """The scripted pick's misses waited out the 16 s cap (2026-12-27)."""
    class GivesUp(ScriptedPickup):
        ended = property(lambda self: self.k >= 40)

    arm = hovering_arm()
    summary = run(GivesUp(arm), arm, SimCamera(), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "gave up" and summary["steps"] == 40 and not summary["aborted"]


def test_a_script_that_gave_up_leaves_the_time_to_take_over(tmp_path):
    class GivesUp(ScriptedPickup):
        ended = property(lambda self: self.k >= 10)

    arm = hovering_arm()
    summary = run(GivesUp(arm), arm, SimCamera(), tmp_path, log=lambda *a: None, takeover=take(arm, presses=(60,)))
    assert summary["takeover_step"] is not None


def test_a_slip_during_the_hold_check_is_not_done(tmp_path):
    arm = hovering_arm()
    summary = run(ScriptedPickup(arm, slip_step=125), arm, SimCamera(), tmp_path, log=lambda *a: None)
    assert summary["slipped"]
    assert summary["stop_reason"] == "cap"
    assert summary["duration_s"] == config.ACT_DURATION_S


def test_esc_still_aborts(tmp_path):
    arm = hovering_arm()
    abort = threading.Event()
    policy = ScriptedPickup(arm)
    step = policy.step

    def step_then_abort(frame, state_delta):
        if policy.k == 30:
            abort.set()
        return step(frame, state_delta)

    policy.step = step_then_abort
    summary = run(policy, arm, SimCamera(), tmp_path, abort=abort, log=lambda *a: None)
    assert summary["stop_reason"] == "aborted" and summary["aborted"]
    assert summary["duration_s"] < 1.2


def test_a_mark_is_timed_and_the_policy_carries_on(tmp_path):
    arm = hovering_arm()
    mark = threading.Event()
    policy = ScriptedPickup(arm)
    step = policy.step

    def step_and_mark(frame, state_delta):
        if policy.k in (60, 90):          # pressed during the descent, and again while closing
            mark.set()
        return step(frame, state_delta)

    policy.step = step_and_mark
    summary = run(policy, arm, SimCamera(), tmp_path, mark=mark, log=lambda *a: None)
    assert summary["stop_reason"] == "done"
    assert summary["marks_s"] == [pytest.approx(61 / 30, abs=0.01), pytest.approx(91 / 30, abs=0.01)]
    assert not mark.is_set()


def test_unmarked_runs_report_no_marks(tmp_path):
    arm = hovering_arm()
    assert run(ScriptedPickup(arm), arm, SimCamera(), tmp_path, log=lambda *a: None)["marks_s"] == []


def test_every_frame_the_policy_saw_is_saved_as_video(tmp_path):
    import cv2
    arm = hovering_arm()
    summary = run(ScriptedPickup(arm), arm, SimCamera(), tmp_path, log=lambda *a: None)
    video = cv2.VideoCapture(str(tmp_path / "wrist.mp4"))
    frames = 0
    while video.read()[0]:
        frames += 1
    assert frames == summary["steps"] + 1          # + the frame of the done check it stopped on
    assert (tmp_path / "wrist_0000.jpg").exists()



class FailingCamera(SimCamera):
    """A wrist camera whose reads number n (1-based) fail where `fails(n)` (it dropped out, 2026-10-28)."""

    def __init__(self, fails):
        self.reads, self.fails = 0, fails

    def read(self):
        self.reads += 1
        return (False, None) if self.fails(self.reads) else super().read()


def test_a_camera_that_stops_giving_frames_stops_the_attempt(tmp_path):
    arm = hovering_arm()
    camera = FailingCamera(lambda n: n > 40)
    summary = run(ScriptedPickup(arm), arm, camera, tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "camera" and not summary["aborted"]
    assert summary["steps"] == 40
    assert camera.reads == 40 + config.FPS             # a second of failed reads, not the 16s cap


class TearingCamera(SimCamera):
    """A wrist camera that keeps giving frames, torn (bands of noise, as USB data loss leaves them: 20261113_100710_bench)
    on reads n (1-based) where `tears(n)`."""

    def __init__(self, tears):
        self.reads, self.tears, self.rng = 0, tears, np.random.default_rng(0)

    def read(self):
        self.reads += 1
        frame = np.full((480, 640, 3), 120, np.uint8)
        if self.tears(self.reads):
            frame[100:400] = self.rng.integers(0, 255, (300, 640, 3), dtype=np.uint8)
        return True, frame


def test_torn_frames_before_the_hold_stop_the_attempt_as_a_camera_problem(tmp_path):
    from mahjong.camera import TORN_STOP_FRAMES
    arm = hovering_arm()
    camera = TearingCamera(lambda n: n > 30)
    summary = run(ScriptedPickup(arm), arm, camera, tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "camera" and summary["camera_problem"] == "torn"
    assert summary["torn_frames"] == TORN_STOP_FRAMES and summary["steps"] == 30 + TORN_STOP_FRAMES - 1


def test_a_torn_frame_or_two_and_tears_once_the_tile_is_held_carry_on(tmp_path):
    arm = hovering_arm()
    summary = run(ScriptedPickup(arm), arm, TearingCamera(lambda n: n in (20, 21)), tmp_path, log=lambda *a: None)
    # 3: into the tear, between its two frames, and back out of it (a jump either way; what TORN_STOP_FRAMES was set on)
    assert summary["stop_reason"] == "done" and summary["torn_frames"] == 3 and "camera_problem" not in summary
    arm = hovering_arm()        # torn all through the lift: the jaws closed on the tile at ~step 70
    summary = run(ScriptedPickup(arm), arm, TearingCamera(lambda n: n > 90), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "done" and summary["torn_frames"] == 0


class BlankingCamera(SimCamera):
    """A real camera (not `simulated`) on a patterned mat whose picture goes black on the reads `blanks` names."""
    simulated = False

    def __init__(self, blanks):
        self.reads, self.blanks = 0, blanks
        self.mat = np.full((480, 640, 3), 60, np.uint8)
        self.mat[:, (np.arange(640) // 40) % 2 == 0] = 180

    def read(self):
        self.reads += 1
        return True, np.zeros_like(self.mat) if self.blanks(self.reads) else self.mat


def test_a_blank_picture_holds_the_arm_and_stops_the_attempt(tmp_path, monkeypatch):
    from mahjong.camera import BLANK_STOP_FRAMES
    arm, sent = hovering_arm(), []
    send = arm.send
    monkeypatch.setattr(arm, "send", lambda command: (sent.append(dict(command)), send(command)))
    summary = run(ScriptedPickup(arm), arm, BlankingCamera(lambda n: n > 30), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "camera" and summary["camera_problem"] == "blank"
    assert summary["blank_frames"] == BLANK_STOP_FRAMES and summary["steps"] == 30
    assert len(sent) == 30 and arm.commanded() == pytest.approx(sent[-1])          # nothing sent on a blank picture
    assert (tmp_path / "wrist_blank.jpg").exists()


def test_a_picture_black_from_the_start_never_moves_the_arm(tmp_path):
    arm = hovering_arm()
    before = arm.commanded()
    summary = run(ScriptedPickup(arm), arm, BlankingCamera(lambda n: True), tmp_path, log=lambda *a: None)
    assert summary["camera_problem"] == "blank" and summary["steps"] == 0 and not summary["descended"]
    assert arm.commanded() == pytest.approx(before)


def test_a_blank_flicker_and_blanks_once_the_tile_is_held_carry_on(tmp_path):
    arm = hovering_arm()
    summary = run(ScriptedPickup(arm), arm, BlankingCamera(lambda n: n in (20, 21)), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "done" and summary["blank_frames"] == 2 and "camera_problem" not in summary
    arm = hovering_arm()        # the jaws closed on the tile at ~step 70
    summary = run(ScriptedPickup(arm), arm, BlankingCamera(lambda n: n > 90), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "done" and summary["blank_frames"] == 0


def test_jaws_that_read_as_holding_once_do_not_turn_the_blank_check_off(tmp_path):
    arm = hovering_arm()        # they read as holding from ~step 70 to 78, then hold nothing: as jaws lagging a close on air do
    summary = run(ScriptedPickup(arm, slip_step=78), arm, BlankingCamera(lambda n: n > 90), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "camera" and summary["camera_problem"] == "blank" and summary["steps"] == 90


def test_a_dropped_frame_or_two_carries_on(tmp_path):
    arm = hovering_arm()
    summary = run(ScriptedPickup(arm), arm, FailingCamera(lambda n: n in (50, 51)), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "done"


# --- a person takes over (mahjong/takeover.py) ---

class Stuck:
    """A policy that never leaves the hover: the failure a person steps in on."""
    id = "stuck"

    def __init__(self):
        self.calls = 0

    def reset(self):
        pass

    def step(self, frame, state_delta):
        self.calls += 1
        return np.zeros(6)


class Pad:
    """A gamepad whose A reads pressed at its `presses` (calls to takeover_pressed, 1-based), and whose sticks drive the
    scripted pickup from wherever the takeover found the arm."""

    def __init__(self, arm, presses=(10,)):
        self.arm, self.presses, self.calls, self.starts, self.path = arm, set(presses), 0, 0, None

    def arm_takeover(self):
        pass

    def takeover_pressed(self):
        self.calls += 1
        return self.calls in self.presses

    def start(self, arm):
        self.starts += 1
        self.pickup = ScriptedPickup(arm)
        self.pickup.reset()

    def step(self, arm, dt):
        delta = self.pickup.step(None, None)
        command = {j: float(self.pickup.anchor[i] + delta[i]) for i, j in enumerate(config.JOINTS)}
        arm.send(command)
        return command


def take(arm, presses=(10,)):
    from test_record import FakeDataset

    from mahjong.takeover import Takeover
    return Takeover(Pad(arm, presses), "Yewy/test_takeover", dataset=FakeDataset("/nonexistent"), log=lambda *a: None)


def test_a_takeover_hands_the_gamepad_the_arm_and_keeps_every_frame(tmp_path):
    arm = hovering_arm()
    policy, takeover = Stuck(), take(arm)
    summary = run(policy, arm, SimCamera(), tmp_path, takeover=takeover, log=lambda *a: None)
    assert summary["takeover_step"] == 9 and summary["takeover_end"] == "done"     # the 10th check is step 9
    assert summary["stop_reason"] == "done" and takeover.gamepad.starts == 1
    assert policy.calls == 9                       # the policy drove until the takeover, never after
    assert len(takeover.frames) == summary["steps"]
    assert summary["policy_grasp_xy"] is None      # the stuck policy never closed: the grasp is the person's
    assert np.allclose(summary["grasp_xy"], (X, Y), atol=0.002)
    assert int(np.load(tmp_path / "act_trace.npz")["takeover_step"]) == 9


def test_a_takeover_outlasts_the_policys_cap(tmp_path):
    arm = hovering_arm()
    late = int(config.ACT_DURATION_S * config.FPS) - 5          # A just before the 16s cap
    summary = run(Stuck(), arm, SimCamera(), tmp_path, takeover=take(arm, presses=(late,)), log=lambda *a: None)
    assert summary["takeover_end"] == "done" and summary["duration_s"] > config.ACT_DURATION_S


def test_a_again_ends_the_recovery_and_esc_throws_it_away(tmp_path):
    arm = hovering_arm()
    summary = run(Stuck(), arm, SimCamera(), tmp_path, takeover=take(arm, presses=(10, 40)), log=lambda *a: None)
    assert summary["stop_reason"] == summary["takeover_end"] == "pressed" and summary["steps"] == 39

    arm = hovering_arm()
    abort = threading.Event()
    takeover = take(arm)
    step = takeover.step

    def step_then_esc(arm_, dt):
        if len(takeover.frames) == 30:
            abort.set()
        return step(arm_, dt)

    takeover.step = step_then_esc
    summary = run(Stuck(), arm, SimCamera(), tmp_path, abort=abort, takeover=takeover, log=lambda *a: None)
    assert summary["aborted"] and summary["takeover_end"] == "discarded"


def test_no_press_runs_the_policy_as_before(tmp_path):
    arm = hovering_arm()
    summary = run(ScriptedPickup(arm), arm, SimCamera(), tmp_path, takeover=take(arm, presses=()), log=lambda *a: None)
    assert summary["stop_reason"] == "done" and summary["takeover_step"] is None
    assert np.allclose(summary["grasp_xy"], (X, Y), atol=0.002)


def test_a_policy_brings_torch_threads_down_never_up():
    import torch

    from mahjong.policy import limit_threads
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(24)
        assert limit_threads(8) == 8
        torch.set_num_threads(2)
        assert limit_threads(8) == 2
    finally:
        torch.set_num_threads(before)


def test_a_takeover_starts_at_the_persons_first_row_after_blank_frames(tmp_path):
    arm = hovering_arm()
    takeover = take(arm)                # A on the 10th check; 3 of the checks before it saw a blank picture and left no row
    summary = run(Stuck(), arm, BlankingCamera(lambda n: n in (3, 4, 5)), tmp_path, takeover=takeover, log=lambda *a: None)
    assert summary["takeover_step"] == 6 and summary["takeover_end"] == "done" and summary["takeover_blank_frames"] == 0
    assert len(takeover.frames) == summary["steps"]


@pytest.mark.parametrize("blanks", [lambda n: 15 < n <= 30, lambda n: 15 < n <= 45 and n % 2, lambda n: 100 < n <= 115],
                         ids=["before the hold", "flickering", "with the tile held"])
def test_a_person_drives_on_through_blank_pictures_but_the_recovery_is_not_saved(tmp_path, blanks):
    arm = hovering_arm()
    takeover = take(arm)
    summary = run(Stuck(), arm, BlankingCamera(blanks), tmp_path, takeover=takeover, log=lambda *a: None)
    assert summary["stop_reason"] == summary["takeover_end"] == "done" and summary["takeover_blank_frames"] == 15
    assert summary["torn_frames"] == 0
    events = []

    class Log:
        def intervention(self, kind, **fields): pass
        def event(self, kind, **fields): events.append((kind, fields.get("why")))
    assert takeover.save(summary, Log(), "v13") is None
    assert events == [("takeover_discarded", "the wrist picture was blank in 15 of its frames")]
