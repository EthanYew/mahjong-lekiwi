"""Claude's commands can't open the real arm unless a person has said so (mahjong/arm.py: refuse_unasked_claude_run)."""
import json
import sys
import types
from pathlib import Path

import pytest

from mahjong import config, hardware
from mahjong.arm import Arm, refuse_unasked_claude_run

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import merge_pr


class Opened(Exception):
    """Raised by the fake robot: the check let the call through to the serial port."""


@pytest.fixture(autouse=True)
def fake_robot(monkeypatch):
    def follower(config):
        raise Opened
    module = types.SimpleNamespace(SO101Follower=follower, SO101FollowerConfig=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "lerobot.robots.so_follower", module)
    monkeypatch.delenv("CLAUDECODE", raising=False)
    monkeypatch.delenv("ARM_RUN_OK", raising=False)


def test_claude_is_refused_before_the_port_is_opened(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    with pytest.raises(SystemExit, match="ARM_RUN_OK=1"):
        Arm.connect()


def test_a_person_or_an_approved_run_goes_through(monkeypatch):
    with pytest.raises(Opened):
        Arm.connect()
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("ARM_RUN_OK", "1")
    with pytest.raises(Opened):
        Arm.connect()


def test_only_1_approves():
    for value in ("", "0", "no"):
        with pytest.raises(SystemExit):
            refuse_unasked_claude_run({"CLAUDECODE": "1", "ARM_RUN_OK": value})


def test_hardware_connect_stops_instead_of_offering_a_retry(monkeypatch, tmp_path):
    (tmp_path / "port").touch()
    monkeypatch.setattr(config, "FOLLOWER_PORT", str(tmp_path / "port"))
    monkeypatch.setenv("CLAUDECODE", "1")
    with pytest.raises(SystemExit, match="Not opening the real arm"):
        hardware.connect(["arm"], ask=lambda question: pytest.fail("asked to retry"))


def test_nothing_else_opens_the_arms_robot():
    """The check covers every script only while Arm.connect is the one place that builds the robot."""
    files = [p for folder in ("mahjong", "scripts", "sim_twin") for p in (REPO / folder).rglob("*.py")]
    assert [p.name for p in files if "SO101Follower(" in p.read_text()] == ["arm.py"]


def test_the_approval_prompts_a_person():
    assert "Bash(*ARM_RUN_OK=1*)" in json.loads((REPO / ".claude" / "settings.json").read_text())["permissions"]["ask"]


def test_the_scripts_that_move_the_arm_are_found():
    """merge_pr.py doesn't pull under a live run of one, including those that open the arm through the bench or the rig."""
    assert {"bench", "record", "play", "run_student", "touch_test", "wall_test", "crude_run", "base_cam_collect"} <= set(merge_pr.arm_scripts())
    assert not {"status", "session_report", "layout", "merge_pr"} & set(merge_pr.arm_scripts())
