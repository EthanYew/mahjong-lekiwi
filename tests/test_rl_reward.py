"""The RL reward (mahjong/rl_reward.py): what makes an attempt 1, 0, or not to be learned from."""
from mahjong import interventions, rl_reward

TARGET, NEXT, FAR = [0.19, 0.04], [0.14, 0.04], [0.19, -0.06]


def tile(xy, box=(24.0, 30.0)):
    return {"tile_name": "back", "xy": list(xy), "confidence": 0.9, "box_px": list(box)}


def test_one_only_for_a_held_fine_grip_that_disturbed_nothing():
    assert rl_reward.score(True, "fine", []).value == 1.0
    for held, grip in ((False, None), (True, "low"), (True, "high")):
        assert rl_reward.score(held, grip, []).value == 0.0
    assert rl_reward.score(True, "fine", ["a moved"]).value == 0.0


def test_a_persons_keys_count_where_the_scans_saw_nothing_but_the_grip_keys_do_not():
    for key in ("collided", "pushed_target", "closed_early"):
        assert rl_reward.score(True, "fine", [], {key}).value == 0.0
    for key in ("grip_low", "grip_high", "grip_shallow", "look"):
        assert rl_reward.score(True, "fine", [], {key}).value == 1.0
    assert rl_reward.score(True, "fine", [], {interventions.BY_HAND, "collided"}).value is None


def test_what_cannot_be_judged_is_not_learned_from_unless_it_already_failed():
    assert rl_reward.score(True, None, []).value is None
    assert rl_reward.score(True, "fine", None).value is None
    assert rl_reward.score(False, None, None).value == 0.0
    assert rl_reward.score(True, None, ["a moved"]).value == 0.0


def test_a_neighbour_that_moved_or_turned_is_seen_and_the_target_and_a_missed_tile_are_not():
    before = [tile(TARGET), tile(NEXT), tile(FAR)]
    assert rl_reward.disturbed(before, [tile(NEXT), tile(FAR)], TARGET) == []                       # the target was picked up
    moved = rl_reward.disturbed(before, [tile([NEXT[0] + 0.008, NEXT[1]]), tile(FAR)], TARGET)
    assert len(moved) == 1 and "moved 8mm" in moved[0]
    turned = rl_reward.disturbed(before, [tile(NEXT, (31.0, 33.0)), tile(FAR)], TARGET)
    assert len(turned) == 1 and "turned" in turned[0]
    assert rl_reward.disturbed(before, [tile(NEXT)], TARGET) == []                                  # the detector lost one
    far = tile(FAR, (31.0, 33.0))                                                       # 10cm off: a flickering box
    assert rl_reward.disturbed(before, [tile(NEXT), far], TARGET) == []


def test_a_persons_answer_about_a_moved_neighbour_counts_over_the_scan():
    attempt = {"attempt_dir": "001", "success": True}
    before = [tile(TARGET), tile(NEXT)]
    after = {"scan": 3, "target_xy": TARGET, "tiles": [tile([NEXT[0] + 0.01, NEXT[1]])]}
    judged = lambda kinds: rl_reward.logged_reward(
        attempt, before, after, set(), "fine",
        [] if kinds is None else [{"type": "scan_review", "scan": 3, "by": "person", "kinds": kinds}]).value
    assert judged(None) == 0.0                      # nobody was asked: the scan stands
    assert judged(["knocked"]) == 0.0
    assert judged(["scan_glitch"]) == 1.0
    assert judged(["tile_reset"]) is None           # "I did, by hand"


def test_a_logged_pickup_takes_the_scan_before_it_and_only_the_pickups_keys():
    events = [
        {"type": "detections", "label": "choose", "tiles": [tile(TARGET), tile(NEXT)]},
        {"type": "keys", "attempt_dir": "001", "during": "pickup", "presses": [{"key": "d", "kind": "grip_low"}]},
        {"type": "detections", "label": "after_pickup", "attempt_dir": "001", "target_xy": TARGET, "tiles": [tile(NEXT)]},
        {"type": "attempt", "attempt_dir": "001", "success": True},
        {"type": "keys", "attempt_dir": "001", "during": "return", "presses": [{"key": "b", "kind": "collided"}]},
        {"type": "attempt", "attempt_dir": "002", "success": True},
    ]
    first, second = rl_reward.logged_attempts(events)
    assert first[3] == {"grip_low"}
    assert rl_reward.logged_reward(*first, grip="fine").value == 1.0
    assert rl_reward.logged_reward(*second, grip="fine").value is None                             # no scans logged


BAND = {"low_px": 242, "high_px": 285}


def test_a_graded_grip_falls_off_outside_the_band_and_everything_else_scores_as_before():
    assert rl_reward.graded(True, 260, [], band=BAND).value == 1.0
    assert rl_reward.graded(True, 285 + 5, [], band=BAND).value == 1 - 5 / rl_reward.GRADE_PX
    assert rl_reward.graded(True, 242 - 10, [], band=BAND).value == 0.5
    assert rl_reward.graded(True, 285 + 40, [], band=BAND).value == 0.0                 # past GRADE_PX
    assert rl_reward.graded(True, 290, [], band=BAND).reasons == ("gripped high",)
    # anything but the grip is still 0, and what couldn't be judged is still None
    assert rl_reward.graded(False, 260, [], band=BAND).value == 0.0
    assert rl_reward.graded(True, 290, ["5D at 0.200, +0.010 moved 7mm"], band=BAND).value == 0.0
    assert rl_reward.graded(True, 290, [], keys={"collided"}, band=BAND).value == 0.0
    assert rl_reward.graded(True, None, [], band=BAND).value is None
    assert rl_reward.graded(True, 260, None, band=BAND).value is None
    assert rl_reward.graded(True, 290, None, band=BAND).value is None             # a near miss with no scans: as fine
    assert rl_reward.graded(False, 290, None, band=BAND).value == 0.0             # a miss is a miss, scans or not


def test_a_logged_pickup_grades_the_same_way():
    attempt = {"type": "attempt", "attempt_dir": "a", "success": True}
    assert rl_reward.logged_graded(attempt, None, None, set(), 260).value is None             # no scans
    after = {"tiles": [], "target_xy": TARGET}
    high = rl_reward.held_tile.settings()["face_down"]["high_px"]
    assert rl_reward.logged_graded(attempt, [], after, set(), high + 10).value == 0.5
