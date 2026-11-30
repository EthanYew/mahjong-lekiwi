"""The RL policy's actions (mahjong/rl_actions.py), the demo conversion (mahjong/rl_data.py) and its report, on made-up
episodes from the project's own hovers: no datasets, no arm."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rl_data_report                                              # noqa: E402
from mahjong import config, kinematics, layout, rl_actions, rl_data  # noqa: E402

SPOTS = {s["id"]: s["xy"] for s in layout.load_layouts()["even-hand14"]["spots"]}


def hover(spot):
    q, _ = kinematics.hover_command(*SPOTS[spot], config.HOVER_OFFSET_M, 27.0)
    return q


@pytest.mark.parametrize("spot", ["S1", "S3", "S6", "S8", "S14"])
def test_a_target_has_one_answer_that_keeps_the_pitch_and_roll(spot):
    q = hover(spot)
    target = kinematics.tool_point(q) + [0.004, -0.006, -0.025]
    seeds = [q, {**q, "shoulder_pan": q["shoulder_pan"] + 8, "elbow_flex": q["elbow_flex"] - 10}]
    solved = [rl_actions.solve(target, rl_actions.pitch_of(q), q["wrist_roll"], seed) for seed in seeds]
    for s in solved:
        assert np.linalg.norm(kinematics.tool_point(s) - target) < rl_actions.SOLVE_TOLERANCE_M
        assert rl_actions.pitch_of(s) == pytest.approx(rl_actions.pitch_of(q))
        assert s["wrist_roll"] == q["wrist_roll"]
    assert all(solved[0][j] == pytest.approx(solved[1][j], abs=0.01) for j in config.ARM_JOINTS)


def test_a_target_out_of_reach_has_none():
    q = hover("S1")
    assert rl_actions.solve([0.6, 0.0, 0.05], rl_actions.pitch_of(q), q["wrist_roll"], q) is None


def test_an_action_moves_one_step_at_most_and_stays_inside_its_bounds():
    target, jaws = rl_actions.apply([0.2, 0.0, 0.1], 20.0, [1.0, -3.0, 0.5, -1.0])
    assert target == pytest.approx([0.2 + rl_actions.STEP_M, -rl_actions.STEP_M, 0.1 + rl_actions.STEP_M / 2])
    assert jaws == 20.0 - rl_actions.GRIP_STEP
    bounded, jaws = rl_actions.apply([0.2, 0.0, 0.1], 2.0, [1, 1, 1, -1], bounds=([0.19, -0.01, 0.09], [0.203, 0.002, 0.101]))
    assert bounded == pytest.approx([0.203, 0.002, 0.101])
    assert jaws == 0.0


def test_the_action_between_two_commands_says_when_it_was_cut():
    q = hover("S5")
    near = rl_actions.solve(kinematics.tool_point(q) + [0.003, 0, 0], rl_actions.pitch_of(q), q["wrist_roll"], q)
    action, clipped = rl_actions.action_between(q, near)
    assert action[0] == pytest.approx(0.003 / rl_actions.STEP_M, abs=0.01) and not clipped
    action, clipped = rl_actions.action_between(q, {**q, "gripper": 0.0})
    assert action[3] == -1.0 and clipped


def demo(spot="S6", roll_turn=0.0, seconds=3):
    """A demo from the hover: straight down 30mm with the jaws narrowed on the way, then shut, then held for a second."""
    start = hover(spot)
    frames, q = [], dict(start)
    n = seconds * config.FPS
    for i in range(n + config.FPS * 2):
        a = min(1.0, i / n)
        q = rl_actions.solve(kinematics.tool_point(start) + [0.0, 0.0, -0.030 * a], rl_actions.pitch_of(start),
                             start["wrist_roll"] + roll_turn * a, q)
        jaws = 27.0 - 10.0 * min(1.0, i / (n / 2)) if i < n else max(0.0, 17.0 - 5 / 3 * (i - n))
        frames.append([{**q, "gripper": jaws}[j] for j in config.JOINTS])
    return np.array(frames)


def test_a_demo_that_holds_the_wrist_converts_without_loss():
    commands = demo()
    stats = rl_data.episode_stats(commands)
    assert stats["clipped"] == 0 and stats["end_drift_mm"] < 0.1 and stats["narrowing_s"] > 0.5
    tip, angle = rl_data.close_loss(commands)
    assert tip < 0.2 and angle < 0.2


def test_a_turned_wrist_is_lost_unless_the_roll_is_free():
    commands = demo(roll_turn=15.0)
    held, freed = rl_data.close_loss(commands), rl_data.close_loss(commands, free_roll=True)
    assert held[1] > 10 and freed[1] < 0.2


def test_a_jump_too_big_for_one_step_is_caught_up_on_the_next_ones():
    start = hover("S6")
    far = rl_actions.solve(kinematics.tool_point(start) + [0.0, 0.0, -0.02], rl_actions.pitch_of(start), start["wrist_roll"], start)
    commands = np.array([[q[j] for j in config.JOINTS] for q in [start] * 3 + [far] * 18])
    actions, targets, _, clipped = rl_data.convert(commands)
    assert clipped == 3 and np.abs(actions).max() == 1.0
    assert targets[-1] == pytest.approx(kinematics.tool_point(far), abs=1e-4)


def test_the_report_prints_both_tables(capsys):
    rl_data_report.report([demo("S6"), demo("S8", roll_turn=15.0)])
    out = capsys.readouterr().out
    assert "2 episodes" in out and "+ pitch and roll" in out and "narrowed" in out
    with pytest.raises(SystemExit):
        rl_data_report.report([])
