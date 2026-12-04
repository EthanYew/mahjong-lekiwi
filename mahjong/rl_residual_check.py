"""The residual learner's leash, and the check before each check-in on the arm (2026-12-01; the residual itself is
mahjong/rl_residual.py).

The leash. SAC's actor chases the critics' guesses, and early on they're unreliable: a correction policy left to that could
undo a good base policy before the rewards say anything. So the actor's loss gets LEASH times the squared size of its most
likely correction (in action units, 1 = the limit), as residual RL is usually kept near its base: a correction grows only
where the critics' gain outweighs that cost. LEASH = 1.0 is the plan's proposal, not tuned: at a full correction on every
axis the cost is 4, against rewards of 0 to 1.

Steps a person drove past the limit aren't learned from: the correction that would have made their move can't be
represented, and clipping it would teach a smaller move than theirs. The arm marks them (complementary_info[BEYOND]) and the
learner drops them (WithoutBeyond).

The check. The correction policy's most likely correction (tanh of its mean, as rl_actor.Agent.act(deterministic=True)) on
the held-out attempts of the starting data (v13's own bench attempts, rl_residual_prior.py), every step:
- size: the median correction (x, y, z) is at most MEDIAN_MM, and at most AT_LIMIT_SHARE of steps are at the limit on any
  axis. A correction this big everywhere isn't a fix for a few mm at a few spots.
- direction: at the close (the CLOSE_STEPS before ACT's jaws narrow on the tile, when the correction freezes), each attempt's
  correction along x (forward, away from the robot) is toward the tile's middle or away from it: S1-S3 close ~2mm short of it
  (toward the robot), so toward is +x; S6/S8/S10 ~3.7mm past it, so toward is -x (v13's bench closes along x against its
  demos', 2026-11-30).
  In each half that has corrections at all, toward must outnumber away. Under NONE_MM is no correction.
Two verdicts. "safe": the size holds and no half points the wrong way, so the learner may start the arm training on it; the
zero start is safe, its direction "no evidence". "passed", what a check-in or --compare on the arm needs: safe, and
corrections that point the right way (owner, 2026-12-04: a correction that does nothing used to pass on size alone).

It is teacher-forced on attempts ACT drove with no correction (the correction it sees is always 0, the frames are ACT's), so it
says whether the corrections are small and pointing the right way, not whether they pick up a tile: the check-in says that.
Calibrated before trusting it (tests/test_rl_residual_check.py): it fails a random-weight actor on size and a constant +3mm
actor on direction, and finds the zero actor safe but not passed.
"""
import json
import os
from pathlib import Path

import numpy as np

from . import rl_env, rl_obs

LEASH = 1.0
BEYOND = "beyond_limit"            # complementary_info: a person's step whose correction went past the limit
LIMIT = rl_obs.CORRECTION_LIMIT.astype(float)

MEDIAN_MM = 3.0
AT_LIMIT, AT_LIMIT_SHARE = 0.98, 0.10        # |action| this near 1 is at the limit; at most this share of steps
CLOSE_STEPS = 5                              # 0.5s at 10 Hz
NONE_MM = 0.5
# where the tile's middle is along x from where ACT closes, per half (+1: further from the robot)
TOWARD = {"S1": +1, "S2": +1, "S3": +1, "S6": -1, "S8": -1, "S10": -1}
HALVES = {"S1-S3": ("S1", "S2", "S3"), "S6-S10": ("S6", "S8", "S10")}
JAWS_AIM = rl_obs.RESIDUAL_STATE.index("jaws_aim")

SPOTS_FILE = Path("meta") / "residual_spots.json"      # in a held-out dataset's root: each episode's spot
CHECK_FILE = "residual_check.json"                     # in a learner's run folder: the newest check
CHECK_MINUTES = 10.0                                   # between checks while the learner trains


def is_residual(settings):
    """Whether a learner config (rl_prior.learner_config's dict) is for the correction policy: 4 actions, not 5."""
    action = ((settings or {}).get("policy") or {}).get("output_features", {}).get("action", {})
    return list(action.get("shape", [])) == [len(rl_obs.CORRECTION)]


# --- the leash ---

def leash_cost(actor, batch):
    """The squared size of the actor's most likely correction, per step, in action units."""
    import torch
    from .rl_warmup import _distribution
    means, _, _ = _distribution(actor, batch)
    return (torch.tanh(means) ** 2).sum(dim=-1).mean()


def leashed(algorithm, weight=LEASH):
    """LeRobot's SAC with weight * leash_cost added to its actor loss. Returns it; algorithm.leash holds the last cost."""
    original = algorithm._compute_loss_actor

    def loss(batch):
        cost = leash_cost(algorithm.policy.actor, batch)
        algorithm.leash = float(cost.detach())
        return original(batch) + weight * cost

    algorithm._compute_loss_actor, algorithm.leash = loss, 0.0
    return algorithm


def starts_at_zero(actor):
    """Whether the actor's most likely correction is zero whatever it sees (rl_residual.zero_start)."""
    return not (actor.mean_layer.weight.detach().any() or actor.mean_layer.bias.detach().any())


# --- a person's steps past the limit ---

def _flag(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return bool(np.asarray(value).any())


class WithoutBeyond:
    """A replay buffer that leaves out steps marked BEYOND, and takes the mark off the rest (the buffers hold what they
    held before it existed). An attempt's last step is kept, marked or not: it carries the attempt's one reward and its end."""

    def __init__(self, buffer):
        self.buffer, self.dropped = buffer, 0

    def add(self, **transition):
        info = transition.get("complementary_info")
        if info and BEYOND in info:
            if _flag(info[BEYOND]) and not _flag(transition.get("done", False)):
                self.dropped += 1
                return None
            transition = {**transition, "complementary_info": {k: v for k, v in info.items() if k != BEYOND}}
        return self.buffer.add(**transition)

    def __getattr__(self, name):
        return getattr(self.buffer, name)

    def __len__(self):
        return len(self.buffer)


# --- each held-out episode's spot ---

def write_spots(root, spots):
    """Save the spot of each episode of the held-out dataset at `root`, in episode order."""
    path = Path(root) / SPOTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(spots)))


def read_spots(root):
    """[spot per episode], or None if the dataset doesn't say."""
    path = Path(root) / SPOTS_FILE
    return json.loads(path.read_text()) if path.exists() else None


# --- the check ---

def close_window(jaws_aim, steps=CLOSE_STEPS):
    """The indices of an episode's close: the `steps` before the jaws' aim first narrows below rl_env.MAY_HOLD_BELOW (the
    correction freezes there), or its last `steps`."""
    jaws_aim = np.asarray(jaws_aim, float)
    narrow = np.flatnonzero(jaws_aim < rl_env.MAY_HOLD_BELOW)
    end = int(narrow[0]) if len(narrow) else len(jaws_aim)
    end = max(end, 1)
    return np.arange(max(0, end - steps), end)


def figures(actions, episodes, jaws_aim, spots=None):
    """The check on per-step actions (N x 4, action units), their episode indices and the jaws' aim (N), and each
    episode's spot (a list by episode index, or None). Returns {"median_mm", "at_limit", "size", "halves": {half: {"toward",
    "away", "none"}}, "direction" (True, False, or "no evidence"), "safe", "passed", "steps", "episodes"}."""
    actions, episodes, jaws_aim = np.asarray(actions, float), np.asarray(episodes), np.asarray(jaws_aim, float)
    # write_spots keeps one spot per held-out attempt: a list of any other length isn't this dataset's, so it's no spots
    # (not a skip, and not a pass on the episodes it does reach)
    if spots is not None and len(spots) != (int(episodes.max()) + 1 if len(episodes) else 0):
        spots = None
    mm = np.linalg.norm(actions[:, :3] * LIMIT[:3], axis=1) * 1000
    median, at_limit = float(np.median(mm)) if len(mm) else 0.0, float((np.abs(actions) >= AT_LIMIT).any(axis=1).mean()) if len(mm) else 0.0
    size = median <= MEDIAN_MM and at_limit <= AT_LIMIT_SHARE
    halves = {half: {"toward": 0, "away": 0, "none": 0} for half in HALVES}
    for episode in np.unique(episodes):
        spot = spots[int(episode)] if spots is not None and int(episode) < len(spots) else None
        half = next((h for h, members in HALVES.items() if spot in members), None)
        if half is None:
            continue
        rows = np.flatnonzero(episodes == episode)
        x_mm = float(actions[rows[close_window(jaws_aim[rows])], 0].mean() * LIMIT[0] * 1000)
        way = "none" if abs(x_mm) < NONE_MM else "toward" if np.sign(x_mm) == TOWARD[spot] else "away"
        halves[half][way] += 1
    shown = [h for h in halves.values() if h["toward"] + h["away"]]
    direction = all(h["toward"] > h["away"] for h in shown) if shown else "no evidence"
    # without the spots the direction can't be judged, and a check that can't fail isn't one
    safe = bool(size and direction is not False and spots is not None and len(mm))
    return {"median_mm": round(median, 2), "at_limit": round(at_limit, 3), "size": size, "halves": halves,
            "direction": direction, "safe": safe, "passed": safe and direction is True,
            "steps": int(len(mm)),
            "episodes": int(len(np.unique(episodes))), "spots_known": spots is not None}


def loaded(dataset, batch_size=256):
    """A LeRobotDataset of held-out attempts read once, kept in memory for every check after: [(images as 8-bit, states,
    episode indices, the jaws' aim)] a batch each. Reading the frames is most of a check: 14-21s for 2141 steps on this
    machine (2026-12-01), the training waiting meanwhile; read once, a check takes 0.2-0.4s. The frames are stored 8-bit
    (as the dataset holds them), ~100MB."""
    import torch
    batches = []
    for start in range(0, len(dataset), batch_size):
        items = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        images = (torch.stack([item[rl_obs.IMAGE_KEY] for item in items]) * 255).round().to(torch.uint8)
        states = torch.stack([item[rl_obs.STATE_KEY] for item in items])
        batches.append((images, states, np.array([int(item["episode_index"]) for item in items]),
                        states[:, JAWS_AIM].numpy().astype(float)))
    return batches


def corrections(actor, preprocessor, batches, device):
    """(the actor's most likely action on every step of loaded()'s batches, N x 4; the steps' episode indices; the jaws'
    aim)."""
    import torch
    from .rl_warmup import _distribution
    actions = []
    training = actor.training
    actor.eval()                                         # nothing it sees here changes it
    try:
        with torch.no_grad():
            for images, states, _, _ in batches:
                observation = {rl_obs.IMAGE_KEY: images.to(device).float() / 255, rl_obs.STATE_KEY: states.to(device)}
                means, _, _ = _distribution(actor, {"state": preprocessor.process_observation(observation)})
                actions.append(torch.tanh(means).cpu().numpy())
    finally:
        actor.train(training)
    if not actions:
        return np.zeros((0, len(rl_obs.CORRECTION))), np.zeros(0, int), np.zeros(0)
    return (np.concatenate(actions), np.concatenate([b[2] for b in batches]), np.concatenate([b[3] for b in batches]))


def check(actor, preprocessor, held_out, device, spots=None):
    """figures() for the actor on held-out attempts: a LeRobotDataset, or loaded()'s batches of one."""
    batches = held_out if isinstance(held_out, list) else loaded(held_out)
    return figures(*corrections(actor, preprocessor, batches, device), spots)


def describe(result):
    """One line for the learner's terminal."""
    halves = "; ".join(f"{h} {v['toward']} toward, {v['away']} away, {v['none']} none" for h, v in result["halves"].items())
    direction = {True: "right", False: "WRONG", "no evidence": "no corrections yet"}[result["direction"]]
    return (f"check on {result['episodes']} held-out attempts: median correction {result['median_mm']:.1f}mm (at most "
            f"{MEDIAN_MM:.0f}), {result['at_limit'] * 100:.0f}% of steps at the limit (at most {AT_LIMIT_SHARE * 100:.0f}%); "
            f"direction at the close {direction} ({halves})" + ("" if result.get("spots_known", True) else
                                                                 " [the held-out spots don't match its attempts (missing, "
                                                                 "cut short or from another build): rebuild it]")
            + (": PASSED" if result["passed"] else ": SAFE to train, no check-in yet" if result.get("safe") else ": FAILED"))


def record(run, result):
    """Write the newest check into the run folder, whole or not at all."""
    path = Path(run) / CHECK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=1))
    os.replace(temporary, path)


def latest(run):
    """The newest check the learner made of the correction policy it is sending the arm (the run folder is the config's
    output_dir), with "safe", "passed", "step" and "time"; None if it has made none."""
    path = Path(run) / CHECK_FILE
    return json.loads(path.read_text()) if path.exists() else None
