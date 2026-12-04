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


def test_an_action_moves_one_step_at_most():
    aim = rl_actions.Aim(np.array([0.2, 0.0, 0.1]), 10.0, 20.0)
    after = rl_actions.apply(aim, [1.0, -3.0, 0.5, 1.0, -1.0])
    assert after.target == pytest.approx([0.2 + rl_actions.STEP_M, -rl_actions.STEP_M, 0.1 + rl_actions.STEP_M / 2])
    assert after.roll == 10.0 + rl_actions.ROLL_STEP_DEG and after.jaws == 20.0 - rl_actions.GRIP_STEP


def test_the_aim_stays_in_the_box_around_the_hover_and_short_of_the_roll_limit():
    q = hover("S2")                                              # the left edge: roll -146 deg
    aim = rl_actions.aim_of(q)
    bounds = rl_actions.Bounds.around(aim)
    assert bounds.roll[0] == -rl_actions.ROLL_LIMIT_DEG and bounds.roll[1] == pytest.approx(aim.roll + rl_actions.ROLL_REACH_DEG)
    for sign in (1, -1):
        moved = aim
        for _ in range(40):
            moved = rl_actions.apply(moved, [sign] * 5, bounds)
        assert moved.target == pytest.approx(bounds.high if sign > 0 else bounds.low)
        assert moved.roll == pytest.approx(bounds.roll[1] if sign > 0 else bounds.roll[0])
    assert rl_actions.apply(aim, [0, 0, 0, 0, -1], bounds).jaws == aim.jaws - rl_actions.GRIP_STEP


@pytest.mark.parametrize("spot", sorted(SPOTS))
def test_every_spot_can_move_straight_down_to_the_grasp_and_turn(spot):
    q = hover(spot)
    aim = rl_actions.aim_of(q)
    down = rl_actions.Aim(aim.target + [0.0, 0.0, -0.045], aim.roll + 10.0, 0.0)
    command = rl_actions.command_for(down, rl_actions.pitch_of(q), q)
    assert command is not None and command["gripper"] == 0.0
    assert command["wrist_roll"] == pytest.approx(down.roll)


def test_the_action_toward_an_aim_says_when_it_was_cut():
    aim = rl_actions.aim_of(hover("S5"))
    near = rl_actions.Aim(aim.target + [0.003, 0, 0], aim.roll - 1.5, aim.jaws)
    action, clipped = rl_actions.action_to(aim, near)
    assert action == pytest.approx([0.5, 0, 0, -0.5, 0], abs=0.01) and not clipped
    action, clipped = rl_actions.action_to(aim, rl_actions.Aim(aim.target, aim.roll, 0.0))
    assert action[4] == -1.0 and clipped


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
    actions, aims, clipped = rl_data.convert(commands)
    assert clipped == 3 and np.abs(actions).max() == 1.0
    assert aims[-1].target == pytest.approx(kinematics.tool_point(far), abs=1e-4)


def test_a_turn_is_converted_into_the_roll_action():
    actions, aims, clipped = rl_data.convert(demo(roll_turn=15.0))
    assert clipped == 0 and aims[-1].roll - aims[0].roll == pytest.approx(15.0, abs=0.1)
    assert actions[:, rl_actions.ACTION.index("roll")].max() > 0


def test_the_report_prints_both_tables(capsys):
    rl_data_report.report([demo("S6"), demo("S8", roll_turn=15.0)])
    out = capsys.readouterr().out
    assert "2 episodes" in out and "+ pitch and roll" in out and "narrowed" in out
    with pytest.raises(SystemExit):
        rl_data_report.report([])
