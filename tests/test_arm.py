"""Motion invariants on the simulated arm (mahjong/sim.py) — the failure modes found on hardware this
week, each as a test."""
import numpy as np
import pytest

from mahjong import base_cam_collect, camera_poses, config, kinematics, layout, markers, wall_test
from mahjong import arm as arm_module
from mahjong.arm import Arm, PLACE_TIP_CLEARANCE_M, CLEARANCE_TOLERANCE_M
from mahjong.sim import SimRobot

TILES = {"8D row 1 right": (0.200, -0.140), "3B row 1 centre": (0.193, 0.027), "9D row 1 left": (0.172, 0.194),
         "9B row 2 right": (0.272, -0.075), "8D row 2 left": (0.252, 0.140)}
TILE_HANG_M = 0.012           # a held tile's underside below the pincer tip


def make_arm(start=None, holding=False):
    robot = SimRobot(start=start, holding=holding)
    return Arm(robot, sleep=lambda s: None), robot


def grasp_pose(x, y, holding=True):
    """Where an ACT pickup ends: lifted over the tile, gripper commanded shut."""
    command, _ = kinematics.hover_command(x, y, 0.13, gripper=0.0)
    return command


def assert_no_jumps(robot, start, max_step_deg=2.0):
    previous = start
    for command in robot.sent:
        step = max(abs(command[j] - previous[j]) for j in config.JOINTS)
        assert step <= max_step_deg, f"command jumped {step:.1f} deg"
        previous = command


def test_rest_at_rest_sends_nothing():
    arm, robot = make_arm()
    arm.rest()
    assert robot.sent == []


@pytest.mark.parametrize("tile", TILES)
def test_hover_settles_from_above_without_jumps(tile):
    x, y = TILES[tile]
    arm, robot = make_arm()
    result = arm.hover(x, y, config.HOVER_OFFSET_M, config.HOVER_CLEARANCE_M, gripper=90.0, log=lambda *a: None)
    assert result is not None
    assert_no_jumps(robot, config.REST_POSE)
    assert abs(result["clearance_m"] - config.HOVER_CLEARANCE_M) <= CLEARANCE_TOLERANCE_M
    # once the first (higher) hover has arrived, the jaws never go below the target height
    first_arrival = int(1.5 * 50) + int(3.0 * 50)      # raise from rest + move to the first hover
    assert min(robot.clearances[first_arrival:]) >= (config.HOVER_CLEARANCE_M - CLEARANCE_TOLERANCE_M) * 1000


@pytest.mark.parametrize("tile", TILES)
def test_rest_after_pickup_keeps_the_grip_and_clears_the_base(tile):
    x, y = TILES[tile]
    start = grasp_pose(x, y)
    arm, robot = make_arm(start=start, holding=True)
    arm.rest()
    assert_no_jumps(robot, start)
    assert all(c["gripper"] == 0.0 for c in robot.sent)
    assert robot.holding
    assert arm.is_at_rest()
    assert lowest_tile_near_base(robot) > 0.040


def tile_underside(command):
    return kinematics.pincer_tip(command)[2] - TILE_HANG_M


@pytest.mark.parametrize("tile", TILES)
def test_a_held_tile_rests_with_the_wrist_up_clear_of_the_wheel(tile):
    """2026-12-10, the arm 110mm forward on the base: folded to REST_POSE, a held tile hit the wheel below and a shallow grip
    lost it. The fold ends at HELD_REST instead, and nothing on the way in goes lower than the tile sits there."""
    start = grasp_pose(*TILES[tile])
    if start is None:
        pytest.skip("no grasp pose 130mm over this tile: the arm would start at rest")
    arm, robot = make_arm(start=start, holding=True)
    arm.rest()
    assert_no_jumps(robot, start)
    assert arm.commanded() == pytest.approx({**config.HELD_REST, "gripper": 0.0}) and arm.is_at_rest() and robot.holding
    folding = [c for c in robot.sent if abs(c["shoulder_pan"] - config.REST_POSE["shoulder_pan"]) <= 10]
    assert min(tile_underside(c) for c in folding) >= tile_underside(config.HELD_REST) - 0.001
    assert tile_underside(config.HELD_REST) - tile_underside(config.REST_POSE) > 0.030


def test_empty_jaws_rest_where_the_unpowered_arm_settles():
    start = grasp_pose(*TILES["3B row 1 centre"])
    arm, robot = make_arm(start=start)
    arm.rest()
    assert arm.commanded() == pytest.approx({**config.REST_POSE, "gripper": 0.0})


@pytest.mark.parametrize("held, rest", [(True, config.HELD_REST), (False, config.REST_POSE)])
def test_rest_moves_to_the_rest_that_fits_what_the_jaws_hold(held, rest):
    """Found in review: at the other rest pose rest() did nothing, leaving a tile at the wheel, or an empty arm at HELD_REST."""
    other = config.REST_POSE if held else config.HELD_REST
    start = {**other, "gripper": 0.0 if held else 11.0}
    arm, robot = make_arm(start=start, holding=held)
    arm.rest()
    assert arm.commanded() == pytest.approx({**rest, "gripper": start["gripper"]})
    assert_no_jumps(robot, start)
    arm.rest()
    n = len(robot.sent)
    arm.rest()
    assert len(robot.sent) == n         # at the right one: nothing more


def test_a_return_starts_from_the_held_rest():
    start = {**config.HELD_REST, "gripper": 0.0}
    arm, robot = make_arm(start=start, holding=True)
    assert arm.is_at_rest()
    placed = arm.place(*TILES["3B row 1 centre"], approach_offset_m=config.HOVER_OFFSET_M, log=lambda *a: None)
    assert placed is not None
    assert_no_jumps(robot, start)
    assert min(off_raised_rest_deg(c) for c in robot.sent) < 1        # out via the raised rest, as from REST_POSE
    assert arm.commanded() == pytest.approx({**config.REST_POSE, "gripper": placed["release_gripper"]})


@pytest.mark.parametrize("tile", TILES)
def test_return_sets_down_at_grasp_height(tile):
    x, y = TILES[tile]
    start = {**config.REST_POSE, "gripper": 0.0}
    arm, robot = make_arm(start=start, holding=True)
    placed = arm.place(x, y, approach_offset_m=config.HOVER_OFFSET_M, log=lambda *a: None)
    assert placed["released_at_m"] == pytest.approx(PLACE_TIP_CLEARANCE_M, abs=CLEARANCE_TOLERANCE_M)
    assert placed["shift_m"] == 0 and placed["xy"] == pytest.approx([x, y])
    assert_no_jumps(robot, start)
    grips = [c["gripper"] for c in robot.sent]
    release = next(i for i, g in enumerate(grips) if g > 0)
    assert all(g == 0.0 for g in grips[:release])
    # opened just past the jaws' reading on the tile, not to the wide GRIPPER_RELEASE
    assert max(grips) == pytest.approx(placed["release_gripper"])
    assert placed["release_gripper"] <= config.GRIPPER_RELEASE
    # nothing lower than the set-down height before the release
    assert min(robot.clearances[:release]) >= (PLACE_TIP_CLEARANCE_M - CLEARANCE_TOLERANCE_M) * 1000
    assert lowest_tile_near_base(robot) > 0.040
    assert arm.is_at_rest()


def off_raised_rest_deg(command):
    return max(abs(command[j] - config.RAISED_REST[j]) for j in config.ARM_JOINTS)


@pytest.mark.parametrize("pick, put, nxt", [("8D row 1 right", "3B row 1 centre", "9D row 1 left"),
                                            ("3B row 1 centre", "9B row 2 right", "8D row 2 left")])
def test_face_down_play_sets_down_and_hovers_again_without_going_to_rest(pick, put, nxt):
    """place(direct, rest_after=False) then hover(direct): from a pickup over one tile to a set-down on another, then on to
    the next hover, with no trip to rest or the raised rest. The set-down still rises to the swing height before leaving."""
    from mahjong import arm as arm_module
    start = grasp_pose(*TILES[pick])
    arm, robot = make_arm(start=start, holding=True)
    assert arm.lift_clear()
    placed = arm.place(*TILES[put], approach_offset_m=config.HOVER_OFFSET_M, log=lambda *a: None, direct=True, rest_after=False)
    assert placed is not None and not arm.is_at_rest()
    assert placed["rise"]["swing_from_m"] >= arm_module.SWING_CLEARANCE_M - CLEARANCE_TOLERANCE_M
    assert arm.commanded()["gripper"] == pytest.approx(placed["release_gripper"])      # let go, and not closed again
    set_down = len(robot.sent)
    hover = arm.hover(*TILES[nxt], config.HOVER_OFFSET_M, config.HOVER_CLEARANCE_M, gripper=90.0, log=lambda *a: None, direct=True)
    assert hover is not None and abs(hover["clearance_m"] - config.HOVER_CLEARANCE_M) <= CLEARANCE_TOLERANCE_M
    assert_no_jumps(robot, start)
    assert min(off_raised_rest_deg(c) for c in robot.sent) > 10       # never folded in: not even near the raised rest
    assert len(robot.sent) - set_down < int(1.5 * 50) + int(3.0 * 50)   # quicker than the raise from rest and the 3s move


def test_a_discard_can_stay_over_the_container():
    pose = {**config.RAISED_REST, "shoulder_pan": 40.0, "shoulder_lift": -20.0, "elbow_flex": 20.0}
    start = {**config.REST_POSE, "gripper": 0.0}
    arm, robot = make_arm(start=start, holding=True)
    arm.discard(pose, rest_after=False)
    assert arm.commanded()["shoulder_pan"] == pytest.approx(40.0) and arm.commanded()["gripper"] == config.GRIPPER_RELEASE
    arm.discard(pose)
    assert arm.is_at_rest()


@pytest.mark.parametrize("grasp_xy", [(0.249, 0.196), (0.253, 0.200)])
def test_a_grasp_beyond_reach_is_returned_a_little_closer(grasp_xy):
    """2026-10-23: the policy closed on 4D at these points, past the IK's reach; both returns refused."""
    x, y = grasp_xy
    start = {**config.REST_POSE, "gripper": 0.0}
    arm, robot = make_arm(start=start, holding=True)
    placed = arm.place(x, y, approach_offset_m=0.050, log=lambda *a: None)
    assert 0 < placed["shift_m"] <= 0.015
    px, py = placed["xy"]
    assert np.hypot(px - x, py - y) == pytest.approx(placed["shift_m"], abs=1e-6)
    assert np.hypot(px - kinematics.SHOULDER_PAN_X, py) < np.hypot(x - kinematics.SHOULDER_PAN_X, y)
    assert placed["released_at_m"] == pytest.approx(PLACE_TIP_CLEARANCE_M, abs=CLEARANCE_TOLERANCE_M)
    assert_no_jumps(robot, start)
    assert arm.is_at_rest()


def test_a_return_far_out_of_reach_does_not_move():
    start = {**config.REST_POSE, "gripper": 0.0}
    arm, robot = make_arm(start=start, holding=True)
    assert arm.place(0.40, 0.25, approach_offset_m=0.050, log=lambda *a: None) is None
    assert robot.sent == []


def test_rest_does_not_reconfigure_at_the_folded_pose():
    """The startup/exit swing: at rest the tip is 'low' over the extrapolated table, and the IK's lift
    there is a different arm shape. A pose just off rest must go straight back, without a big swing."""
    start = {**config.REST_POSE, "shoulder_pan": config.REST_POSE["shoulder_pan"] + 5}
    arm, robot = make_arm(start=start)
    arm.rest()
    assert_no_jumps(robot, start)
    lifts = [c["shoulder_lift"] for c in robot.sent]
    assert max(lifts) <= config.RAISED_REST["shoulder_lift"] + 1


def lowest_tile_near_base(robot):
    """Lowest held-tile underside (base frame z, m) while the arm swings within 140mm of the pan axis —
    in front of the LeKiwi base, inside the nearest tiles (~150mm+ out)."""
    lowest = np.inf
    for command in robot.sent:
        tip = kinematics.pincer_tip(command)
        swinging = abs(command["shoulder_pan"] - config.REST_POSE["shoulder_pan"]) > 10
        if swinging and np.hypot(tip[0] - kinematics.SHOULDER_PAN_X, tip[1]) < 0.14:
            lowest = min(lowest, tip[2] - TILE_HANG_M)
    return lowest


class ParkingBus:
    """The sim bus plus disable_torque, like the real one, after which the arm sags off REST_POSE."""
    def __init__(self, robot, sag):
        self.robot, self.sag, self.torque = robot, sag, True
        self.sync_read = lambda register: ({**robot.bus_read(register), **self.sag} if not self.torque else robot.bus_read(register))

    def disable_torque(self):
        self.torque = False


def test_moved_while_off_compares_with_where_the_arm_settled_not_rest(tmp_path, monkeypatch):
    """2026-10-26: every session logged 'arm moved while off' at 8°, because the unpowered arm sags off
    REST_POSE onto the same stops each time."""
    from mahjong import arm as arm_module
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    arm, robot = make_arm(start=config.REST_POSE)
    sagged = {"shoulder_lift": config.REST_POSE["shoulder_lift"] + 8.0}
    robot.bus_read = robot.bus.sync_read
    robot.bus = ParkingBus(robot, sagged)
    robot.disconnect = lambda: None
    assert arm_module.connect_state(dict(config.REST_POSE, **sagged))["arm_at_rest"] is False   # no record yet: vs rest
    arm.disconnect()
    parked = arm_module.load_parked()
    assert parked["shoulder_lift"] == pytest.approx(sagged["shoulder_lift"])
    found = arm_module.connect_state(dict(config.REST_POSE, **sagged), parked)
    assert found["arm_at_rest"] is True and found["off_parked_deg"] < 1.0 and found["off_rest_deg"] == pytest.approx(8.0)
    moved = arm_module.connect_state(dict(config.REST_POSE, **sagged, shoulder_pan=config.REST_POSE["shoulder_pan"] + 20), parked)
    assert moved["arm_at_rest"] is False and moved["off_parked_deg"] == pytest.approx(20.0, abs=1.0)


def test_disconnect_without_a_torque_bus_records_nothing(tmp_path, monkeypatch):
    from mahjong import arm as arm_module
    monkeypatch.setattr(config, "SESSIONS", tmp_path)
    arm, robot = make_arm()
    robot.disconnect = lambda: None
    arm.disconnect()
    assert arm_module.load_parked() is None


def test_an_arm_found_where_it_settled_unpowered_doesnt_move_at_startup():
    """2026-10-27: connect held the sagged pose, so the first rest() lifted the arm via RAISED_REST and
    folded it back down. REST_POSE is now where the unpowered arm settles (sessions/parked_pose.json)."""
    settled = {"shoulder_pan": -90.64, "shoulder_lift": -101.89, "elbow_flex": 97.63, "wrist_flex": 67.43,
               "wrist_roll": -99.12, "gripper": 26.76}
    arm, robot = make_arm(start=settled)
    arm.hold_measured()
    robot.sent.clear()
    arm.rest()
    assert robot.sent == []


@pytest.mark.parametrize("tile", TILES)
def test_after_a_release_the_open_jaws_rise_straight_up_clear_of_the_tile(tile):
    """2026-10-27: one joint move from the release to the approach swung the open jaws through the tile."""
    from mahjong.arm import RELEASE_RISE_M
    x, y = TILES[tile]
    arm, robot = make_arm(start={**config.REST_POSE, "gripper": 0.0}, holding=True)
    arm.place(x, y, approach_offset_m=config.HOVER_OFFSET_M, log=lambda *a: None)
    release = next(i for i, c in enumerate(robot.sent) if c["gripper"] > 0)
    tips = [kinematics.pincer_tip(c) for c in robot.sent[release:]]
    clear = next(i for i, t in enumerate(tips) if t[2] - tips[0][2] >= RELEASE_RISE_M - 0.001)
    drift = max(np.hypot(*(t[:2] - tips[0][:2])) for t in tips[:clear + 1])
    assert drift < 0.003, f"the jaws moved {drift * 1000:.1f}mm sideways before clearing the tile"


def test_lift_near_the_shoulder_rises_from_among_the_tiles_and_leaves_a_higher_arm_unless_asked():
    """Spots can lie within LIFT_MIN_RADIUS_M of the pan, which is meant for the folded rest (tip 73mm up)."""
    for height, asked, rises in ((0.003, False, True), (0.003, True, True), (0.060, False, False), (0.060, True, True)):
        low, _ = kinematics.hover_command(0.142, 0.039, height, 0.0)
        arm = Arm(SimRobot(start=low), sleep=lambda s: None)
        before = arm.tip_clearance()[0]
        arm.lift(near_shoulder=asked)
        assert (arm.tip_clearance()[0] - before > 0.015) == rises, (height, asked)


def test_lift_never_lowers_an_arm_already_commanded_higher():
    """After a return's approach (commanded ~95mm) a sagging far-reach arm measures under LIFT_CLEARANCE_M;
    lift() re-commanded 80mm, lowering it before the swing to rest."""
    from mahjong.arm import LIFT_CLEARANCE_M
    q, _ = kinematics.hover_command(0.272, -0.075, 0.095, 17.0)
    arm, robot = make_arm(start=q)
    robot._measured_offset = {j: hi for j, (lo, hi) in robot._band().items()}      # arrived from below
    assert arm.tip_clearance()[0] < LIFT_CLEARANCE_M
    arm.lift()
    assert robot.sent == []


@pytest.mark.parametrize("tile", ["3B row 1 centre", "9B row 2 right"])
def test_a_return_logs_its_rise_and_goes_higher_over_the_tile_before_swinging_if_low(tile, monkeypatch):
    from mahjong import arm as arm_module
    x, y = TILES[tile]
    arm, robot = make_arm(start={**config.REST_POSE, "gripper": 0.0}, holding=True)
    rise = arm.place(x, y, approach_offset_m=config.HOVER_OFFSET_M, log=lambda *a: None)["rise"]
    assert 0.015 < rise["up_m"] <= arm_module.RELEASE_RISE_M + 0.001 and rise["sideways_m"] < 0.01
    assert rise["swing_from_m"] >= arm_module.SWING_CLEARANCE_M

    monkeypatch.setattr(arm_module, "SWING_CLEARANCE_M", rise["swing_from_m"] + 0.01)     # say it's too low
    arm, robot = make_arm(start={**config.REST_POSE, "gripper": 0.0}, holding=True)
    logs = []
    placed = arm.place(x, y, approach_offset_m=config.HOVER_OFFSET_M, log=logs.append)
    assert any("raising before the swing" in line for line in logs)
    assert placed["rise"]["swing_from_m"] >= arm_module.SWING_CLEARANCE_M - CLEARANCE_TOLERANCE_M
    release = next(i for i, c in enumerate(robot.sent) if c["gripper"] > 0)
    swing = next(i for i, c in enumerate(robot.sent) if i > release and
                 np.hypot(*(kinematics.tool_point(c)[:2] - np.array([x, y]))) > 0.003)
    assert robot.clearances[swing - 1] >= (arm_module.SWING_CLEARANCE_M - CLEARANCE_TOLERANCE_M) * 1000


def test_the_release_height_is_just_above_where_the_jaws_closed():
    from mahjong.arm import RELEASE_ABOVE_GRASP_M, RELEASE_MAX_M, RELEASE_MIN_M, release_height
    assert release_height(None) == PLACE_TIP_CLEARANCE_M
    assert release_height(0.004) == pytest.approx(0.004 + RELEASE_ABOVE_GRASP_M)
    assert release_height(-0.01) == RELEASE_MIN_M and release_height(0.05) == RELEASE_MAX_M


def test_grasp_clearance_is_the_measured_tip_as_the_jaws_were_commanded_shut():
    hover, _ = kinematics.hover_command(0.2, 0.0, 0.040, 30.0)
    low, _ = kinematics.hover_command(0.2, 0.0, 0.004, 30.0)
    states = [[hover[j] for j in config.JOINTS], [low[j] for j in config.JOINTS], [low[j] for j in config.JOINTS]]
    actions = [s[:5] + [30.0] for s in states[:2]] + [states[2][:5] + [0.0]]
    assert kinematics.grasp_clearance(states, actions) == pytest.approx(kinematics.tip_clearance(low))
    assert kinematics.grasp_clearance(states, [a[:5] + [30.0] for a in actions]) is None


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("closed_at", [-0.002, 0.001, 0.006, 0.013])
def test_a_tile_is_let_go_just_above_where_its_jaws_closed_never_below(tile, closed_at):
    """2026-10-29: a fixed 10mm release let go of v4's tiles 3-9mm above where they had been held; they dropped
    and tilted. The set-down comes down to the grasp's own height and doesn't overshoot below it."""
    from mahjong.arm import PLACE_TOLERANCE_M, release_height
    x, y = TILES[tile]
    arm, robot = make_arm(start={**config.REST_POSE, "gripper": 0.0}, holding=True)
    placed = arm.place(x, y, approach_offset_m=config.HOVER_OFFSET_M, log=lambda *a: None, grasp_clearance_m=closed_at)
    target = release_height(closed_at)
    assert placed["release_target_m"] == target
    assert target - 0.0002 <= placed["released_at_m"] <= target + PLACE_TOLERANCE_M
    release = next(i for i, c in enumerate(robot.sent) if c["gripper"] > 0)
    assert min(robot.clearances[:release]) >= (target - 0.0002) * 1000          # never under it on the way down
    assert_no_jumps(robot, {**config.REST_POSE, "gripper": 0.0})


@pytest.mark.parametrize("holding", [True, False])
def test_squeeze_shuts_jaws_a_person_stopped_closing_so_holding_tells(holding):
    """2026-10-30: teleop stopped closing once the jaws stalled on the tile (commanded 5-12, reading 11-13) in
    20 of 35 episodes; holds_tile read them as empty and the tile wasn't returned."""
    q, _ = kinematics.hover_command(*TILES["3B row 1 centre"], 0.03, 8.8)
    arm, robot = make_arm(start=q, holding=holding)
    assert not arm.holding()[0]
    assert arm.squeeze() == 8.8
    assert arm.commanded()["gripper"] == 0.0 and arm.holding()[0] == holding


def test_squeeze_leaves_open_or_already_shut_jaws_alone():
    for gripper in (27.2, 0.0):
        q, _ = kinematics.hover_command(*TILES["3B row 1 centre"], 0.03, gripper)
        arm, robot = make_arm(start=q, holding=gripper == 0.0)
        assert arm.squeeze() is None and robot.sent == []


def low_tilted_pose(x, y, tilt_deg, clearance_m=0.012, gripper=8.0):
    """Jaws tilted tilt_deg (L/R on the gamepad), the tip clearance_m above the grasp point at (x, y)."""
    z = config.grasp_z(x, y) + clearance_m
    for _ in range(4):
        try:
            q = kinematics.inverse([x, y, z], tilt_deg)
        except ValueError:
            pytest.skip("out of reach at that tilt")
        z += config.grasp_z(x, y) + clearance_m - kinematics.pincer_tip(q)[2]
    return {**q, "gripper": gripper}


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("tilt_deg", [0.0, 15.0, -15.0, -25.0])
def test_rest_from_low_over_the_table_rises_straight_up_first(tile, tilt_deg):
    """Where a discarded teleop ended: low over the tiles, the jaws maybe tilted. One joint-space move to the
    IK's lift pose curved through the tiles, and was skipped altogether when the wrist was 30 deg+ from the
    IK's pose, so the swing to rest started from the mat."""
    from mahjong.arm import LIFT_CLEARANCE_M
    start = low_tilted_pose(*TILES[tile], tilt_deg)
    arm, robot = make_arm(start=start)
    arm.rest()
    assert_no_jumps(robot, start, max_step_deg=3.0)
    tip0 = kinematics.pincer_tip(start)
    tips = [kinematics.pincer_tip(c) for c in robot.sent]
    clear = next(i for i, t in enumerate(tips) if t[2] - tip0[2] >= 0.040)      # well above every tile
    assert all(t[2] >= tip0[2] - 0.0005 for t in tips[:clear + 1])
    drift = max(np.hypot(*(t[:2] - tip0[:2])) for t in tips[:clear + 1])
    assert drift < 0.002, f"the jaws moved {drift * 1000:.1f}mm sideways before clearing the tiles"
    risen = next(c for c in robot.sent if kinematics.tip_clearance(c) >= LIFT_CLEARANCE_M - 0.001)
    _, r0 = kinematics.forward(start)
    _, r = kinematics.forward(risen)
    assert np.degrees(np.arccos(np.clip(r[:, 0] @ r0[:, 0], -1, 1))) < 10.0      # the jaws' tilt (about) kept


def test_stepping_aside_for_the_wall_picture_stays_high_and_comes_back_the_way_it_went(monkeypatch):
    """Clear of L2's near end in the overhead picture, no lower than the raised rest, and back there before any hover."""
    monkeypatch.setattr(config, "TABLE_Z0", -0.0713)
    arm, robot = make_arm(start={**config.REST_POSE, "gripper": 0.0})
    arm.step_aside()
    aside, joints = arm.commanded(), len(robot.sent)
    K, T = {"fx": 617.7, "fy": 617.9, "ppx": 428.3, "ppy": 242.6}, np.load(config.DATA.parent / "assets" / "T_cam_to_base.npy")
    M, points = np.eye(4), []
    for j in config.ARM_JOINTS:
        M = M @ kinematics.joint_frame(j, aside[j])
        points.append(M[:3, 3])
    points = layout.table_to_pixel(np.array([*points, kinematics.pincer_tip(aside)]), K, T)
    line = np.concatenate([p + np.linspace(0, 1, 20)[:, None] * (q - p) for p, q in zip(points[1:], points[2:])])
    l2 = layout.load(wall_test.MOVED_LAYOUT, config.DATA / "layouts.json")["spots"][0]
    corners = layout.table_to_pixel(layout.tile_corners(*l2["xy"], l2["yaw_deg"]), K, T)
    assert min(np.hypot(*(line - c).T).min() for c in corners) > 70
    arm.step_back()
    assert all(arm.commanded()[j] == pytest.approx(config.RAISED_REST[j]) for j in config.ARM_JOINTS)
    swing = [c for c in robot.sent[:joints] if c["shoulder_pan"] > config.REST_POSE["shoulder_pan"] + 1] + robot.sent[joints:]
    assert min(kinematics.pincer_tip(c)[2] - config.table_z(*kinematics.pincer_tip(c)[:2]) for c in swing) > 0.10
    assert_no_jumps(robot, {**config.REST_POSE, "gripper": 0.0})


def test_a_lift_that_cant_keep_the_tilt_holds_the_wrist_and_still_clears_the_tiles():
    from mahjong.arm import LIFT_CLEARANCE_M
    start = low_tilted_pose(*TILES["3B row 1 centre"], -25.0)
    assert kinematics.straight_up(start, 0.06) is None
    arm, robot = make_arm(start=start)
    arm.lift()
    assert kinematics.tip_clearance(arm.commanded()) >= LIFT_CLEARANCE_M - 0.001
    tool0 = kinematics.tool_point(start)
    assert max(np.hypot(*(kinematics.tool_point(c)[:2] - tool0[:2])) for c in robot.sent) < 0.002


def test_a_straight_swing_between_the_mat_and_the_base_cameras_poses_stays_clear_of_the_base(monkeypatch):
    """Face-down play goes straight between the mat and the base camera's poses (2026-11-26). Nothing models the LeKiwi base, so
    this holds the swing to what its ends already are: no nearer the base than the nearer end. Its height: base_view_5 is nearer
    the arm than the poses before it, and swings to it dip up to 12mm under their lower end, over the hand's right side (72mm
    commanded at the lowest), so they're held to what a carried tile needs: TRAVEL_CLEARANCE_M measured, after the most the arm
    has sagged under a lift (LIFT_CLEARANCE_M commanded, 54mm measured: arm.py)."""
    lowest = arm_module.TRAVEL_CLEARANCE_M + (arm_module.LIFT_CLEARANCE_M - 0.054)
    # the layouts and the table height for where the arm is now, as the pose is (conftest pins the height from before the move)
    monkeypatch.setattr(config, "TABLE_Z0", -0.0713)
    spots = [*layout.load("even-hand13-fwd")["spots"], *layout.load(wall_test.MOVED_LAYOUT)["spots"],
             *layout.load(wall_test.ALONE_LAYOUT, config.DATA / "layouts.json")["spots"], markers.zone_spot()]
    poses = [camera_poses.get(name)["pose"] for name in base_cam_collect.read_poses()]
    assert poses and spots
    swings = []
    for spot in spots:
        over, _ = kinematics.hover_command(*spot["xy"], arm_module.LIFT_CLEARANCE_M, 0.0)
        assert over is not None, spot
        swings += [(spot["id"], over, pose) for pose in poses]
    swings += [("the container", pose, config.discard_pose()) for pose in poses]      # a thrown tile goes from the camera
    swings += [("pose to pose", a, b) for a in poses for b in poses if a is not b]
    for what, start, end in swings:
        tips = np.array([kinematics.pincer_tip({**{j: start[j] + a * (end[j] - start[j]) for j in config.ARM_JOINTS},
                                                "gripper": 0.0}) for a in np.linspace(0, 1, 60)])
        height = tips[:, 2] - np.array([config.table_z(x, y) for x, y in tips[:, :2]])
        assert tips[:, 0].min() >= min(tips[0, 0], tips[-1, 0]) - 0.003, what
        assert height.min() >= lowest, what



@pytest.mark.parametrize("spot", layout.load("even-hand14-fwd", config.DATA / "layouts.json")["spots"], ids=lambda s: s["id"])
def test_a_return_and_a_hover_can_turn_the_jaws_to_the_tile_at_every_forward_spot(spot):
    """2026-12-25: returns set tiles ~8 deg clockwise of how they had lain, with the jaws held square to the arm."""
    turn = layout.jaw_heading(spot)
    arm, robot = make_arm(start={**config.REST_POSE, "gripper": 0.0}, holding=True)
    x, y = spot["xy"]
    placed = arm.place(x, y, approach_offset_m=config.HOVER_OFFSET_M, log=lambda *a: None, heading_deg=turn)
    assert placed["heading_deg"] == turn and placed["shift_m"] == 0.0
    let_go = next(c for c in robot.sent if c["gripper"] > 0)
    assert let_go["wrist_roll"] - let_go["shoulder_pan"] + 90 == pytest.approx(turn, abs=0.01)
    hover = arm.hover(x, y, config.HOVER_OFFSET_M, config.HOVER_CLEARANCE_M, 26.8, log=lambda *a: None, heading_deg=turn)
    assert hover["command"]["wrist_roll"] - hover["command"]["shoulder_pan"] + 90 == pytest.approx(turn, abs=0.01)
    assert_no_jumps(robot, {**config.REST_POSE, "gripper": 0.0})
