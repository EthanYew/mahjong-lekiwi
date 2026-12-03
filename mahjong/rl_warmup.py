"""The learner's warm-up: the policy learns the starting demos before it ever drives the arm.

LeRobot's learner trains only once LEARN_AFTER steps have come from the arm, so the first attempts are driven by random
weights, sampled with a spread as wide as the action range: on 2026-11-30 the check round's arm "moved around erratically"
(32-55% of its steps turned back on the one before) and knocked a neighbour at S1. Its demos sat in the learner unread.

The warm-up runs before the learner says it's ready, on the demos alone, as many updates as asked:
- the critics (what an action is worth) learn by SAC's own update, as they will online;
- the policy learns to copy the demos: the likelihood of each demo's action under its distribution, at a spread of
  STD_FLOOR, the spread SAC's entropy target asks for; its own spread is trained to STD_FLOOR apart. SAC's own actor update
  would instead chase the untrained critics. (A floor on the spread in the likelihood alone let it fall below the floor in
  1000 updates on the real demos, as the shared layers carried it past.)
  LeRobot's actor calls its std layer's output a standard deviation and hands it to MultivariateNormal as the covariance,
  a variance: the sampled spread is its square root. The spread here is the real one (the untrained policy's was 1.09).
- the temperature (how much SAC pays for randomness) is left as set.
It reports how far the policy's actions are from the demos' on a fixed batch of moving demo steps, before and after: on the
training demos themselves, so it shows the copy took, not that it generalises. (The first version averaged over every
step, and 69% of them barely moved: it read 0.05 for a policy that hovered on the arm.)

`check` is the gate before the arm, on demos the policy never trained on (rl_prior's held-out split), and it has to fail
the policy that hovered on the arm (20261130_205331_rl), or it says nothing. Scores of single steps on the demo's own frames
didn't: that policy came down where the demo did on 99% of steps and headed its way at 0.91, and even an untrained one came
down on 89-100% (the project's offline-eval lesson: teacher-forced scores miss what only the arm shows). So the gate is two
scores: direction fails every untrained draw seen, and reached fails the policy that hovered (and an untrained one in one
draw of two). An untrained policy's scores are a draw of its random weights, so two draws are given:
- reached (`descend`): each demo replayed with the policy driving its own position from the demo's first step, seeing the
  demo's frame at the depth it has reached. The share of demos where it gets down to the demo's closing depth in time. The
  hovering policy: 28%, its median ending above where it started. Untrained: 88% and 12%, by where its random weights drift.
- direction: on the steps where the demo moves, the mean cosine between the policy's direction and the demo's. Untrained:
  0.49 and 0.32, failing both draws; the hovering policy, 0.91.
It says whether it heads down the demo's way, not whether it picks up a tile: the check-in on the arm says that.
"""
import math
import time

WARMUP_UPDATES = 5000
REPORT_EVERY = 500
TARGET_ENTROPY_PER_DIM = -0.5          # SAC's default target, -|A|/2, per action dimension
# A normal's spread with that entropy: 0.5 ln(2 pi e s^2) = -0.5
STD_FLOOR = math.exp(TARGET_ENTROPY_PER_DIM) / math.sqrt(2 * math.pi * math.e)
EDGE = 0.995                           # demo actions at +-1 (a step cut to the limit) are held inside the squash's range
MOVING = 0.2                           # a demo step this much of a full step along x, y or z is a move
DESCENT = 0.2                          # ... and this much down along z is the demo coming down
# Set on the two known policies above, before the new one was scored. reached is noisy: an untrained policy scored 88% and
# 12% in two draws of its random weights, so a trained one near 80% passes or fails partly by chance (25 held-out demos,
# each 4 points).
PASS = {"reached": 0.8, "direction": 0.7}


def _distribution(actor, batch):
    import torch
    from lerobot.policies.gaussian_actor.modeling_gaussian_actor import TanhMultivariateNormalDiag
    encoded = actor.encoder(batch["state"], cache=batch.get("observation_feature"), detach=actor.encoder_is_shared)
    outputs = actor.network(encoded)
    means = actor.mean_layer(outputs)
    variance = torch.exp(actor.std_layer(outputs))              # what LeRobot calls std (see above)
    return means, variance, TanhMultivariateNormalDiag


def demo_loss(actor, batch):
    """How unlikely the demos' actions are under the policy at a spread of STD_FLOOR (negative log-likelihood, per step), and
    how far its own spread is from STD_FLOOR."""
    import torch
    from lerobot.utils.constants import ACTION
    means, variance, dist = _distribution(actor, batch)
    fixed = torch.full_like(means, STD_FLOOR ** 2)
    unlikely = -dist(loc=means, scale_diag=fixed).log_prob(batch[ACTION].clamp(-EDGE, EDGE)).mean()
    return unlikely + ((torch.log(variance) - 2 * math.log(STD_FLOOR)) ** 2).mean()


def copying(actor, batch):
    """(mean distance of the policy's most likely action from the demo's on the steps where the demo moves, in action units
    (1 = a full step), its spread)."""
    import torch
    from lerobot.utils.constants import ACTION
    with torch.no_grad():
        means, variance, _ = _distribution(actor, batch)
        moving = batch[ACTION][:, :3].abs().amax(dim=1) >= MOVING
        if not moving.any():
            moving = torch.ones_like(moving)
        return float((torch.tanh(means) - batch[ACTION])[moving].abs().mean()), float(variance.sqrt().mean())


def agreement(policy_xyz, demo_xyz):
    """{"comes_down", "direction", "moving_steps", "descending_steps"} for arrays of (x, y, z) actions, one row a step."""
    import numpy as np
    policy_xyz, demo_xyz = np.asarray(policy_xyz, float), np.asarray(demo_xyz, float)
    moving = np.abs(demo_xyz).max(axis=1) >= MOVING
    down = demo_xyz[:, 2] <= -DESCENT
    cos = (policy_xyz * demo_xyz).sum(1) / (np.linalg.norm(policy_xyz, axis=1) * np.linalg.norm(demo_xyz, axis=1) + 1e-9)
    return {"comes_down": round(float((policy_xyz[down, 2] < 0).mean()) if down.any() else 0.0, 3),
            "direction": round(float(cos[moving].mean()) if moving.any() else 0.0, 3),
            "moving_steps": int(moving.sum()), "descending_steps": int(down.sum())}


def passed(figures):
    return all(figures.get(k, 0.0) >= v for k, v in PASS.items())


def descend(actor, preprocessor, dataset, device, time_allowed=1.5, near_m=0.005):
    """Each held-out demo replayed with the policy driving its own position: from the demo's first step, the policy's most
    likely action moves the aim; it sees the demo frame at the depth it has reached (the nearest in aim z) and a state with
    its own aim in it. Whether it comes down to within near_m of the depth the demo closed at, in time_allowed times the
    demo's own steps. Returns {"reached": share of demos, "demos", "median_depth": how far down it got, as a share of the
    demo's descent (1: all the way; below 0: it rose)}. The images don't follow its x / y, so this says whether it descends, not where to."""
    import numpy as np
    import torch
    from . import rl_actions, rl_obs
    episodes = np.asarray(dataset.hf_dataset["episode_index"])
    reached, depth = [], []
    for episode in np.unique(episodes):
        rows = np.flatnonzero(episodes == episode)
        items = [dataset[int(i)] for i in rows]
        states = np.stack([item[rl_obs.STATE_KEY].numpy() for item in items])
        close = states[:, 2].min()
        if states[0, 2] - close < near_m:                   # it starts at its close: nothing to descend
            continue
        aim = states[0, :5].astype(np.float64).copy()
        got = False
        for _ in range(int(time_allowed * len(items)) + 1):
            i = int(np.argmin(np.abs(states[:, 2] - aim[2])))
            seen = states[i].copy()
            seen[6:9] += aim[:3] - seen[:3]                  # the measured tip moved with the aim
            seen[:5] = aim
            observation = {rl_obs.IMAGE_KEY: items[i][rl_obs.IMAGE_KEY].unsqueeze(0).to(device),
                           rl_obs.STATE_KEY: torch.from_numpy(seen.astype(np.float32)).unsqueeze(0).to(device)}
            with torch.no_grad():
                means, _, _ = _distribution(actor, {"state": preprocessor.process_observation(observation)})
            action = torch.tanh(means)[0].cpu().numpy()
            aim[:3] = np.clip(aim[:3] + action[:3] * rl_actions.STEP_M, rl_actions.REACH_LOW_M, rl_actions.REACH_HIGH_M)
            aim[3] += action[3] * rl_actions.ROLL_STEP_DEG
            aim[4] = float(np.clip(aim[4] + action[4] * rl_actions.GRIP_STEP, 0.0, 100.0))
            if aim[2] <= close + near_m:
                got = True
                break
        reached.append(got)
        depth.append((states[0, 2] - aim[2]) / (states[0, 2] - close))
    return {"reached": round(float(np.mean(reached)), 3) if reached else 0.0, "demos": len(reached),
            "median_depth": round(float(np.median(depth)), 2) if depth else 0.0}


def check(actor, preprocessor, dataset, device, batch_size=256):
    """The policy on `dataset` (a LeRobotDataset of held-out demos): agreement() on every step, and descend(). Returns their
    figures, with "passed"."""
    import numpy as np
    import torch
    from lerobot.utils.constants import ACTION
    from . import rl_obs
    mine, theirs = [], []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            items = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            observation = {key: torch.stack([item[key] for item in items]).to(device)
                           for key in (rl_obs.IMAGE_KEY, rl_obs.STATE_KEY)}
            means, _, _ = _distribution(actor, {"state": preprocessor.process_observation(observation)})
            mine.append(torch.tanh(means)[:, :3].cpu().numpy())
            theirs.append(torch.stack([item[ACTION] for item in items])[:, :3].numpy())
    figures = {**agreement(np.concatenate(mine), np.concatenate(theirs)),
               **descend(actor, preprocessor, dataset, device), "steps": len(dataset)}
    return {**figures, "passed": passed(figures)}


def warm_up(algorithm, demos, batch_size, preprocessor, updates=WARMUP_UPDATES, stop=lambda: False, log=print,
            copy=True):
    """Train `algorithm` (LeRobot's SAC) on the replay buffer `demos` for `updates` steps. Returns (updates done, figures:
    updates done, the target, and the copying error and spread before and after).
    copy=False: the critics alone learn, the policy isn't touched. The correction policy's (rl_residual.py) starting data is
    ACT's own attempts with no correction: copying them would teach nothing but zero, which is where it starts. Its figures
    are then the critics' loss before and after."""
    if not copy:
        return _critics_only(algorithm, demos, batch_size, preprocessor, updates, stop, log)
    import torch
    if not updates:
        return 0, {}
    if demos is None or len(demos) == 0:
        log("WARNING: no demos to warm up on (the config's dataset is empty or missing): the policy starts untrained")
        return 0, {}
    batches = _batches(algorithm, demos, batch_size, preprocessor)
    actor, clip = algorithm.policy.actor, algorithm.config.grad_clip_norm
    fixed = algorithm._prepare_forward_batch(next(batches), include_complementary_info=False)
    before = copying(actor, fixed)
    log(f"warm-up on the {len(demos)} demo steps, {updates} updates: the policy's actions start "
        f"{before[0]:.2f} from the demos' (spread {before[1]:.2f})")
    started, done = time.time(), 0
    for done in range(1, updates + 1):
        if stop():
            log(f"warm-up stopped after {done - 1} updates")
            done -= 1
            break
        batch = algorithm._prepare_forward_batch(next(batches), include_complementary_info=False)
        critic = algorithm._compute_loss_critic(batch)
        algorithm.optimizers["critic"].zero_grad()
        critic.backward()
        torch.nn.utils.clip_grad_norm_(algorithm.critic_ensemble.parameters(), max_norm=clip)
        algorithm.optimizers["critic"].step()
        copy = demo_loss(actor, batch)
        algorithm.optimizers["actor"].zero_grad()
        copy.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=clip)
        algorithm.optimizers["actor"].step()
        algorithm._update_target_networks()
        if done % REPORT_EVERY == 0:
            now = copying(actor, fixed)
            log(f"  {done}/{updates}: {now[0]:.2f} from the demos (spread {now[1]:.2f}), critic loss "
                f"{critic.item():.3f}, {done / (time.time() - started):.0f} updates/s")
    after = copying(actor, fixed)
    figures = {"updates": done, "target": updates, "error_before": round(before[0], 3), "error_after": round(after[0], 3),
               "spread_before": round(before[1], 3), "spread_after": round(after[1], 3),
               "seconds": round(time.time() - started)}
    log(f"warm-up done: {done} updates in {figures['seconds']}s; the policy's actions are {after[0]:.2f} from the demos' "
        f"(were {before[0]:.2f}), spread {after[1]:.2f} (was {before[1]:.2f})")
    return done, figures


def _batches(algorithm, demos, batch_size, preprocessor):
    from lerobot.rl.data_sources import OnlineOfflineMixer
    from lerobot.rl.trainer import _PreprocessedIterator
    return _PreprocessedIterator(algorithm.configure_data_iterator(
        data_mixer=OnlineOfflineMixer(online_buffer=demos, offline_buffer=None), batch_size=batch_size,
        async_prefetch=False), preprocessor)


def _critics_only(algorithm, demos, batch_size, preprocessor, updates, stop, log):
    import torch
    if not updates:
        return 0, {}
    if demos is None or len(demos) == 0:
        log("WARNING: no starting data to warm up on (the config's dataset is empty or missing): the critics start untrained")
        return 0, {}
    batches = _batches(algorithm, demos, batch_size, preprocessor)
    clip = algorithm.config.grad_clip_norm
    fixed = algorithm._prepare_forward_batch(next(batches), include_complementary_info=False)
    with torch.no_grad():
        before = float(algorithm._compute_loss_critic(fixed))
    log(f"warm-up of the critics alone on the {len(demos)} starting steps, {updates} updates (the policy stays as it is): "
        f"critic loss {before:.3f}")
    started, done = time.time(), 0
    for done in range(1, updates + 1):
        if stop():
            log(f"warm-up stopped after {done - 1} updates")
            done -= 1
            break
        batch = algorithm._prepare_forward_batch(next(batches), include_complementary_info=False)
        critic = algorithm._compute_loss_critic(batch)
        algorithm.optimizers["critic"].zero_grad()
        critic.backward()
        torch.nn.utils.clip_grad_norm_(algorithm.critic_ensemble.parameters(), max_norm=clip)
        algorithm.optimizers["critic"].step()
        algorithm._update_target_networks()
        if done % REPORT_EVERY == 0:
            log(f"  {done}/{updates}: critic loss {critic.item():.3f}, {done / (time.time() - started):.0f} updates/s")
    with torch.no_grad():
        after = float(algorithm._compute_loss_critic(fixed))
    figures = {"updates": done, "target": updates, "critics_only": True, "critic_loss_before": round(before, 4),
               "critic_loss_after": round(after, 4), "seconds": round(time.time() - started)}
    log(f"warm-up done: {done} updates in {figures['seconds']}s; critic loss {after:.3f} (was {before:.3f})")
    return done, figures
