"""An arm that stops answering mid-run: retried, then a person is asked, and every script still closes down.
(2026-11-27: two record runs died on a servo read, then again in their own cleanup.)"""
import functools
import os
import sys
import types

import pytest

import mahjong.arm
from mahjong import config, hardware, interventions, kinematics
from mahjong.arm import IO_RETRIES, Arm, ArmLost
from mahjong.policy import run
from mahjong.session import read_events
from mahjong.sim import SimCamera, SimRobot
from mahjong.terminal_keys import TerminalKeys, line_input, new_events
from test_policy_run import X, Y, ScriptedPickup
from test_record import FakeGamepad, run_record
from test_record_wall import TWO_EPISODES

FOREVER = 10 ** 9


class FlakyRobot(SimRobot):
    """The sim robot on a bus that can go quiet. silent: reads and writes still to fail. A reopened port answers again if
    `reseated`; `powered` False reads as a power cut (torque off)."""

    def __init__(self, *args, silent=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.silent, self.reseated, self.powered, self.reopened = silent, True, True, 0
        self.port = types.SimpleNamespace(is_open=True, is_using=True, closePort=lambda: setattr(self.port, "is_open", False))
        self.bus = types.SimpleNamespace(sync_read=self.sync_read, port_handler=self.port, connect=self.open_port)

    def open_port(self, handshake=True):
        assert not handshake and not self.port.is_open and not self.port.is_using
        self.port.is_open = True
        self.reopened += 1
        if self.reseated:
            self.silent = 0

    def answer(self):
        if self.silent:
            self.silent -= 1
            raise ConnectionError("There is no status packet!")

    def sync_read(self, register):
        self.answer()
        if register == "Torque_Enable" and not self.powered:
            return {j: 0 for j in config.JOINTS}
        return self._read(register)

    def send_action(self, action):
        self.answer()
        return super().send_action(action)


def asking(*answers):
    """recover_arm answering `answers` in turn; the prompts are collected in .asked."""
    left, asked = list(answers), []

    def ask(prompt):
        asked.append(prompt)
        return left.pop(0)
    recover = functools.partial(hardware.recover_arm, ask=ask)
    recover.asked = asked
    return recover


def hovering(recover=None, **robot_kwargs):
    hover, _ = kinematics.hover_command(X, Y, 0.045, gripper=90.0)
    robot = FlakyRobot(start=hover, **robot_kwargs)
    arm = Arm(robot, sleep=lambda s: None)
    arm.on_lost = recover
    arm.send(hover)
    robot.sent.clear()
    return arm, robot


def test_a_bad_reply_is_tried_again_and_no_one_is_asked():
    recover = asking()
    arm, robot = hovering(recover)
    robot.silent = IO_RETRIES
    assert arm.commanded() == robot.command
    assert recover.asked == [] and arm.recoveries == 0 and robot.reopened == 0


def test_a_silent_arm_asks_until_it_answers_and_sends_nothing_meanwhile():
    recover = asking("", "")
    arm, robot = hovering(recover)
    robot.silent, robot.reseated = FOREVER, False

    ask = recover.keywords["ask"]

    def reseat_on_the_second(prompt):
        answer = ask(prompt)
        robot.reseated = len(recover.asked) == 2
        return answer
    arm.on_lost = functools.partial(hardware.recover_arm, ask=reseat_on_the_second)
    assert arm.commanded() == robot.command
    assert len(recover.asked) == 2 and "cable" in recover.asked[0]
    assert arm.recoveries == 1 and robot.reopened == 2 and robot.sent == []


def test_quitting_stops_the_run_and_nothing_more_is_sent():
    arm, robot = hovering(asking("q"))
    robot.silent = FOREVER
    with pytest.raises(ArmLost):
        arm.measured()
    robot.silent = 0                      # even once it would answer
    with pytest.raises(ArmLost):
        arm.send(config.REST_POSE)
    assert arm.lost and robot.sent == []


def test_a_power_cut_stops_the_run_without_a_command():
    arm, robot = hovering(asking(""))
    robot.silent, robot.powered = FOREVER, False
    with pytest.raises(ArmLost, match="lost power"):
        arm.measured()
    assert arm.lost and robot.sent == []


def test_missed_commands_stop_the_run_but_leave_the_arm_able_to_rest():
    arm, robot = hovering(asking(""))
    robot.command["shoulder_pan"] += 5.0          # the servos never got what was sent after this
    robot.silent = FOREVER
    with pytest.raises(ArmLost, match="never got"):
        arm.measured()
    assert not arm.lost and robot.sent == []
    arm.rest()
    assert arm.is_at_rest()


def test_without_a_recovery_the_error_goes_up():
    arm, robot = hovering()
    robot.silent = FOREVER
    with pytest.raises(ConnectionError):
        arm.measured()


def test_a_script_connecting_gets_the_recovery(monkeypatch):
    arm = Arm(SimRobot(), sleep=lambda s: None)
    monkeypatch.setattr(config, "FOLLOWER_PORT", __file__)       # any path that exists
    monkeypatch.setattr(Arm, "connect", classmethod(lambda cls: arm))
    assert hardware.open_arm().on_lost is hardware.recover_arm


def test_a_policy_pickup_stops_when_the_arm_was_lost_during_it(tmp_path):
    arm, robot = hovering(asking(""))
    policy = ScriptedPickup(arm)
    step, sent_at_loss = policy.step, []

    def lose_it(frame, state_delta):
        if policy.k == 30:
            robot.silent = IO_RETRIES + 1           # the next command fails and is recovered
            sent_at_loss.append(len(robot.sent))
        return step(frame, state_delta)
    policy.step = lose_it
    summary = run(policy, arm, SimCamera(), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "arm" and not summary["aborted"]
    assert len(robot.sent) == sent_at_loss[0] + 1      # the one it was sending; the policy drives no further


def test_put_arm_away_rests_then_disconnects_without_asking():
    arm, robot = hovering()
    assert hardware.put_arm_away(arm, ask=lambda prompt: pytest.fail(prompt)) is True
    assert not robot.connected and robot.command["shoulder_pan"] == pytest.approx(config.REST_POSE["shoulder_pan"])


def test_an_arm_that_cant_rest_is_held_before_its_motors_go_off(monkeypatch):
    arm, robot = hovering()
    robot.silent = FOREVER
    asked, parked = [], []
    robot.bus.disable_torque = lambda: None
    monkeypatch.setattr(mahjong.arm, "save_parked", parked.append)

    def reseat_and_hold(prompt):
        asked.append(prompt)
        robot.silent = 0                    # it answers again, held in mid-air
    with pytest.raises(ConnectionError):    # raised once it's dealt with: the run didn't end well
        hardware.put_arm_away(arm, ask=reseat_and_hold)
    assert "Hold the arm" in asked[0] and not robot.connected
    assert parked == []                     # where a hand held it isn't where it parks


def test_an_arm_given_up_on_is_left_alone_and_no_one_is_asked_to_hold_it(capsys):
    """Its motors lost power, or a person quit at the prompt: any command would move it, and it may be limp already."""
    arm, robot = hovering()
    sent = dict(robot.command)
    arm.lost = True
    assert hardware.put_arm_away(arm, ask=lambda prompt: pytest.fail(prompt)) is False
    assert robot.command == sent and "switch the LeKiwi off" in capsys.readouterr().out
    assert robot.connected and not robot.port.is_open        # torque never switched off; lerobot's destructor can't either


def test_with_no_one_to_hold_it_the_motors_are_left_as_they_are(capsys):
    arm, robot = hovering()
    robot.silent = FOREVER

    def nobody(prompt):
        raise EOFError
    with pytest.raises(ConnectionError):
        hardware.put_arm_away(arm, ask=nobody)
    assert "switch the LeKiwi off" in capsys.readouterr().out
    # the torque was never switched off, and the port is closed, so lerobot's destructor has nothing to disconnect
    assert robot.connected and not robot.port.is_open


def test_disconnecting_a_dead_arm_says_so_and_doesnt_raise(capsys):
    arm, robot = hovering(asking())

    def dead():
        raise ConnectionError("gone")
    robot.disconnect = dead
    assert arm.disconnect() is False
    assert "may still be powered" in capsys.readouterr().out and not robot.port.is_open


def test_shut_down_runs_every_step_whatever_fails(capsys):
    done = []

    def broken():
        raise OSError("unplugged")

    def stopped():
        raise ArmLost("Stopped: no arm")
    seen = []
    with pytest.raises(OSError, match="unplugged"):          # raised once every step has run
        hardware.shut_down(broken, lambda: done.append(1), stopped, lambda: seen.append(sys.exc_info()[1]))
    printed = capsys.readouterr()
    assert done == [1] and "unplugged" in printed.err and "Stopped: no arm" in printed.out
    assert isinstance(seen[0], OSError)          # a session closing as a later step records the first failure


def test_a_stop_during_cleanup_still_ends_the_run_as_stopped():
    done = []

    def stopped():
        raise ArmLost("Stopped: no arm")
    with pytest.raises(ArmLost):
        hardware.shut_down(stopped, lambda: done.append(1))
    assert done == [1]


def test_a_cleanup_failure_doesnt_replace_the_error_that_ended_the_run():
    def broken():
        raise OSError("unplugged")
    with pytest.raises(ValueError, match="the first"):
        try:
            raise ValueError("the first")
        finally:
            hardware.shut_down(broken)


def test_a_read_cut_off_by_ctrl_c_doesnt_read_as_a_lost_arm():
    arm, robot = hovering(asking())
    read = robot.sync_read

    def busy_if_in_use(register):             # as the servo library answers while its port is marked in use
        if robot.port.is_using:
            raise ConnectionError("Port is in use!")
        return read(register)
    robot.sync_read = robot.bus.sync_read = busy_if_in_use
    robot.port.is_using = True
    assert arm.commanded() == robot.command


def test_a_prompt_during_a_pickup_gets_the_terminal_back_and_then_the_keys_again():
    master, slave = os.openpty()
    with os.fdopen(slave) as stream:
        keys = TerminalKeys(new_events(), stream=stream)
        with line_input():
            assert not keys.running.is_set()           # never started: left alone
        assert not keys.running.is_set()
        keys.start()
        try:
            with line_input():
                assert not keys.running.is_set()
            assert keys.running.is_set()
        finally:
            keys.stop()
    os.close(master)


# --- record.py, end to end ---

def flaky_record(monkeypatch, recover, silent=0):
    """record.py on a FlakyRobot (silent from the start for `silent` reads), asking through `recover`. Returns the robots."""
    import mahjong.sim
    robots = []

    class Made(FlakyRobot):             # a class, not a function: SimRobot looks itself up by name
        def __init__(self, *args, **kwargs):
            super().__init__(*args, silent=silent, **kwargs)
            robots.append(self)
    monkeypatch.setattr(mahjong.sim, "SimRobot", Made)
    monkeypatch.setattr(Arm, "on_lost", recover)
    return robots


def test_record_carries_on_after_the_arm_drops_before_the_first_hover(tmp_path, monkeypatch):
    """20261127_133828_record: the first read after connecting failed, and the run was over."""
    recover = asking("")
    flaky_record(monkeypatch, recover, silent=FOREVER)
    dataset, session = run_record(tmp_path, monkeypatch, [], TWO_EPISODES)
    events = read_events(session)
    assert len(recover.asked) == 1 and len(dataset.saved) == 2
    assert [e["outcome"] for e in events if e["type"] == "arm_recovery"] == ["ok"]
    found = interventions.derive(events)
    assert [i["class"] for i in found if i["kind"] == "arm_silent"] == [interventions.RESCUE]
    assert interventions.hand_grade(found) == "rescued"
    assert not [e for e in events if e["type"] == "episode_discarded"]


def test_record_discards_the_episode_the_arm_dropped_out_of_and_goes_on(tmp_path, monkeypatch):
    recover = asking("")
    robots = flaky_record(monkeypatch, recover)

    class DropsOnce(FakeGamepad):
        dropped = False

        def step(self, arm, dt):
            command = super().step(arm, dt)
            if not DropsOnce.dropped:
                DropsOnce.dropped = True
                robots[-1].silent = FOREVER
            return command
    script = [("hover", {}), ("hover", {}), ("rec", {}), ("hover", {}), ("rec", {})]
    dataset, session = run_record(tmp_path, monkeypatch, [], script, gamepad=DropsOnce)
    discarded = [e for e in read_events(session) if e["type"] == "episode_discarded"]
    assert [e["reason"] for e in discarded] == ["arm stopped answering"]     # no question asked
    assert len(dataset.saved) == 2


def test_record_stopped_at_the_prompt_still_closes_everything(tmp_path, monkeypatch):
    flaky_record(monkeypatch, asking("q"), silent=FOREVER)
    released = []

    class Camera(SimCamera):
        def release(self):
            released.append(True)
    with pytest.raises(ArmLost):
        run_record(tmp_path, monkeypatch, [], [], cameras=[Camera()])
    session, = (tmp_path / "sessions").iterdir()
    end = read_events(session)[-1]
    assert released and end["type"] == "session_end" and end["reason"] == "ArmLost"
