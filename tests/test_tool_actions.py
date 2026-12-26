"""Tool-relative actions (mahjong/tool_actions.py): joints to gripper motion and back, and a policy that predicts it driven
through the real Policy class and policy.run on the simulated arm."""
import numpy as np
import pytest
import torch

from mahjong import config, kinematics, tool_actions
from mahjong.arm import Arm
from mahjong.policy import Policy, next_command, run
from mahjong.sim import SimCamera, SimRobot
from mahjong.tool_actions import decode, encode

LIMITS = {**{j: (-180.0, 180.0) for j in config.JOINTS}, "gripper": (0.0, 100.0)}


def hover(x, y, gripper=27.0, offset=0.045):
    q, _ = kinematics.hover_command(x, y, offset, gripper)
    return np.array([q[j] for j in config.JOINTS])


def tip(q):
    return kinematics.tool_point(dict(zip(config.JOINTS, q, strict=True))) * 1000


@pytest.mark.parametrize("xy", [(0.10, 0.04), (0.19, -0.16), (0.15, 0.14)])
def test_joints_come_back_exactly(xy):
    anchor, rng = hover(*xy), np.random.default_rng(0)
    for _ in range(20):
        q = anchor + np.append(rng.uniform(-15, 15, 5), -20.0)
        assert np.abs(decode(anchor, encode(anchor, q)) - q).max() < 0.01


def test_the_anchor_itself_is_zero():
    anchor = hover(0.15, 0.0)
    assert np.abs(encode(anchor, anchor)).max() < 1e-4
    assert encode(anchor, np.stack([anchor, anchor])).shape == (2, tool_actions.SIZE)


def test_down_is_down_from_any_arm_shape():
    """The point of it: one move, two arm shapes, the same tip motion, where the joint deltas miss."""
    far, near = hover(0.19, 0.04), hover(0.10, 0.04)
    down = hover(0.19, 0.04, offset=0.010)
    move = encode(far, down)
    assert move[2] == pytest.approx(-35, abs=1.5)
    assert np.allclose(tip(decode(near, move)) - tip(near), tip(down) - tip(far), atol=0.3)
    assert abs((tip(near + (down - far)) - tip(near))[2] - (tip(down) - tip(far))[2]) > 3


def test_a_turn_the_arm_cannot_make_keeps_the_position():
    anchor = hover(0.15, 0.05)
    move = encode(anchor, hover(0.15, 0.05, offset=0.02))
    wanted = tip(decode(anchor, move))
    move[3:6] += [3.0, -3.0, 4.0]
    assert np.linalg.norm(tip(decode(anchor, move)) - wanted) < 1.0


def test_joints_stay_in_the_limits_given_and_only_those():
    anchor = hover(0.15, 0.0)
    q = anchor + np.array([0, 0, 0, 12.0, 0, 0])
    q[3] = 98.0                                 # past kinematics' 95, as recordings go
    assert decode(anchor, encode(anchor, q), seed=q)[3] == pytest.approx(98.0, abs=0.01)
    held = decode(anchor, encode(anchor, q), limits={**LIMITS, "wrist_flex": (-95.0, 60.0)})
    assert held[3] <= 60.0


def test_a_bad_number_is_refused():
    with pytest.raises(ValueError, match="finite"):
        decode(hover(0.15, 0.0), [0, 0, np.nan, 0, 0, 0, 0])


# --- a policy that predicts gripper motion ---

def save_policy(path, size):
    """An untrained ACT with `size`-long state and action, saved as training saves one, statistics at mean 0 and std 1."""
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    cfg = ACTConfig(device="cpu", chunk_size=8, n_action_steps=8, dim_model=32, n_heads=2, dim_feedforward=32, n_encoder_layers=1,
                    n_vae_encoder_layers=1, latent_dim=4, pretrained_backbone_weights=None, push_to_hub=False,
                    input_features={"observation.state": PolicyFeature(FeatureType.STATE, (size,)),
                                    "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 224, 224))},
                    output_features={"action": PolicyFeature(FeatureType.ACTION, (size,))})
    stats = {k: {"mean": torch.zeros(n), "std": torch.ones(n)} for k, n in (("observation.state", size), ("action", size))}
    stats["observation.images.wrist"] = {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)}
    ACTPolicy(cfg).save_pretrained(path)
    for processor in make_pre_post_processors(cfg, dataset_stats=stats):
        processor.save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def tool_path(tmp_path_factory):
    return save_policy(tmp_path_factory.mktemp("tool"), tool_actions.SIZE)


def test_the_format_is_read_off_the_network(tool_path, tmp_path):
    assert Policy(source=tool_path, device="cpu").actions == "tool"
    assert Policy(source=save_policy(tmp_path / "joint", 6), device="cpu").actions == "joint"
    with pytest.raises(SystemExit, match="state and action sizes"):
        Policy(source=save_policy(tmp_path / "odd", 5), device="cpu")


def test_a_registry_entry_that_disagrees_is_refused(tool_path, monkeypatch):
    from mahjong import policy
    entry = {"repo": str(tool_path), "hover": dict(config.DEFAULT_HOVER), "options": {"actions": "joint"}}
    monkeypatch.setattr(policy, "spec", lambda policy_id=None: ("t", entry))
    with pytest.raises(SystemExit, match="registered with joint"):
        Policy("t", device="cpu")


def test_it_needs_the_anchor_and_each_pickup_its_own(tool_path):
    policy, frame = Policy(source=tool_path, device="cpu"), np.zeros((480, 640, 3), np.uint8)
    with pytest.raises(RuntimeError, match="anchor_at"):
        policy.step(frame, np.zeros(6))
    policy.anchor_at(hover(0.15, 0.0))
    assert policy.step(frame, np.zeros(6)).shape == (6,)
    assert policy.plan(frame, np.zeros(6)).shape == (8, 6)
    policy.reset()
    with pytest.raises(RuntimeError, match="anchor_at"):
        policy.step(frame, np.zeros(6))


def test_what_the_network_sees_is_gripper_motion(tool_path):
    policy, anchor, now = Policy(source=tool_path, device="cpu"), hover(0.15, 0.05), hover(0.15, 0.05, offset=0.02)
    policy.anchor_at(anchor)
    seen = policy.observation(np.zeros((480, 640, 3), np.uint8), now - anchor)["observation.state"].numpy().ravel()
    assert np.allclose(seen, encode(anchor, now), atol=1e-3)


def test_a_pickup_learned_at_one_spot_is_made_at_another(tool_path, tmp_path, monkeypatch):
    """The network's answers are one pickup's gripper motion, recorded over a far spot. Run over a near one, through the real
    Policy, next_command and run(), it comes down as far, closes, lifts and stops as held."""
    far = [hover(0.19, 0.04), hover(0.19, 0.04, offset=0.007), hover(0.19, 0.04, 0.0, 0.007), hover(0.19, 0.04, 0.0, 0.13)]
    path = np.concatenate([np.linspace(a, b, n) for a, b, n in zip(far, far[1:], (60, 15, 60), strict=False)])
    moves = encode(far[0], path)
    start = dict(zip(config.JOINTS, hover(0.12, -0.04), strict=True))
    arm = Arm(SimRobot(start=start), sleep=lambda s: None)
    policy, k = Policy(source=tool_path, device="cpu"), iter(range(10_000))

    def answer(batch):
        move = moves[min(next(k), len(moves) - 1)]
        if move[6] < -15:
            arm.robot.holding = True
        return torch.as_tensor(move)[None]
    monkeypatch.setattr(policy.act, "select_action", answer)
    summary = run(policy, arm, SimCamera(), tmp_path, log=lambda *a: None)
    assert summary["stop_reason"] == "done" and summary["descended"]
    trace = np.load(tmp_path / "act_trace.npz")
    at = tip(trace["action"][summary["grasp_step"]]) - tip(trace["anchor"])
    assert np.allclose(at, tip(far[1]) - tip(far[0]), atol=1.0)
    assert np.abs(np.diff(trace["action"][:, :5], axis=0)).max() <= tool_actions.MAX_COMMAND_DEG + 1e-4


def test_a_wild_answer_moves_no_joint_fast(tool_path, monkeypatch):
    """Near full reach, where noise of a few mm asks for tens of degrees."""
    anchor, rng = hover(0.225, -0.16), np.random.default_rng(0)
    policy = Policy(source=tool_path, device="cpu")
    monkeypatch.setattr(policy.act, "select_action", lambda batch: torch.as_tensor(rng.normal(0, 8, 7), dtype=torch.float32)[None])
    asked, joints = [], policy._joint_deltas
    monkeypatch.setattr(policy, "_joint_deltas", lambda moves: asked.append(joints(moves)) or asked[-1])
    last = dict(zip(config.JOINTS, anchor, strict=True))
    for _ in range(40):
        command, _ = next_command(policy, np.zeros((480, 640, 3), np.uint8), anchor, anchor, LIMITS, last)
        assert max(abs(command[j] - last[j]) for j in config.ARM_JOINTS) <= tool_actions.MAX_COMMAND_DEG + 1e-6
        last = command
    assert np.abs(np.concatenate(asked))[:, :5].max() > 10


@pytest.mark.parametrize("xy", [(0.225, -0.16), (0.15, 0.0), (0.10, 0.04)])
def test_one_wild_answer_does_not_steer_the_ones_after_it(tool_path, monkeypatch, xy):
    """The next good answer is worked out from the command sent, not from the wild one's joints, which can be another arm shape."""
    anchor, good = hover(*xy), encode(hover(*xy), hover(*xy, offset=0.03))
    wanted, rng, frame = hover(*xy, offset=0.03), np.random.default_rng(0), np.zeros((480, 640, 3), np.uint8)
    policy, answers = Policy(source=tool_path, device="cpu"), []
    monkeypatch.setattr(policy.act, "select_action", lambda batch: torch.as_tensor(answers.pop(0), dtype=torch.float32)[None])
    for _ in range(15):
        last = dict(zip(config.JOINTS, anchor, strict=True))
        answers[:] = [good + np.append(rng.normal(0, 8, 6), 0)] + [good] * 25
        for _ in range(26):
            last, _ = next_command(policy, frame, anchor, anchor, LIMITS, last)
        assert np.abs(np.array([last[j] for j in config.JOINTS]) - wanted).max() < 0.1


@pytest.mark.parametrize("roll", [-103, -80, 80, 103, 150])
def test_a_sideways_tiles_turn_comes_back_from_a_cold_start(roll):
    """plan() solves from the hover, 90-103 deg of roll from where a sideways tile is gripped."""
    anchor = hover(0.15, 0.05)
    q = hover(0.15, 0.05, offset=0.01) + np.array([0, 0, 0, 0, roll, 0])
    assert np.abs(decode(anchor, encode(anchor, q)) - q).max() < 0.01


def test_the_jaws_wait_for_an_arm_held_back():
    last = dict(zip(config.JOINTS, hover(0.15, 0.0), strict=True))
    far = {**last, "shoulder_lift": last["shoulder_lift"] + 8}
    assert tool_actions.eased({**far, "gripper": 0.0}, last)["gripper"] == pytest.approx(27 * 0.75)
    assert tool_actions.eased({**far, "gripper": 60.0}, last)["gripper"] == 60.0


def test_the_residual_refuses_one():
    from types import SimpleNamespace
    from mahjong.rl_residual import ResidualEnv
    arm = Arm(SimRobot(start=dict(zip(config.JOINTS, hover(0.15, 0.0), strict=True))), sleep=lambda s: None)
    with pytest.raises(SystemExit, match="gripper motion"):
        ResidualEnv(arm, SimCamera(), "pick", SimpleNamespace(id="t", actions="tool"))


def test_a_normal_step_is_left_alone():
    last = dict(zip(config.JOINTS, hover(0.15, 0.0), strict=True))
    command = {j: v + 1.6 for j, v in last.items()} | {"gripper": 0.0}
    assert tool_actions.eased(command, last) == command


def test_a_joint_policy_is_not_asked_for_an_anchor():
    class Joint:
        def step(self, frame, delta):
            return np.array([0, 5, 0, 0, 0, 0.0])
    anchor = hover(0.15, 0.0)
    command, floored = next_command(Joint(), None, anchor, anchor, LIMITS, dict(zip(config.JOINTS, anchor, strict=True)))
    assert not floored and command["shoulder_lift"] == pytest.approx(anchor[1] + 5)
