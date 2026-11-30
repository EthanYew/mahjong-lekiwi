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
It reports how far the policy's actions are from the demos' on a fixed batch of them, before and after: on the training
demos themselves, so it shows the copy took, not that it generalises.
"""
import math
import time

WARMUP_UPDATES = 5000
REPORT_EVERY = 500
TARGET_ENTROPY_PER_DIM = -0.5          # SAC's default target, -|A|/2, per action dimension
# A normal's spread with that entropy: 0.5 ln(2 pi e s^2) = -0.5
STD_FLOOR = math.exp(TARGET_ENTROPY_PER_DIM) / math.sqrt(2 * math.pi * math.e)
EDGE = 0.995                           # demo actions at +-1 (a step cut to the limit) are held inside the squash's range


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
    """(mean distance of the policy's most likely action from the demo's, in action units (1 = a full step), its spread)."""
    import torch
    from lerobot.utils.constants import ACTION
    with torch.no_grad():
        means, variance, _ = _distribution(actor, batch)
        return float((torch.tanh(means) - batch[ACTION]).abs().mean()), float(variance.sqrt().mean())


def warm_up(algorithm, demos, batch_size, preprocessor, updates=WARMUP_UPDATES, stop=lambda: False, log=print):
    """Train `algorithm` (LeRobot's SAC) on the replay buffer `demos` for `updates` steps. Returns (updates done, figures:
    updates done, the target, and the copying error and spread before and after)."""
    import torch
    from lerobot.rl.data_sources import OnlineOfflineMixer
    from lerobot.rl.trainer import _PreprocessedIterator
    if not updates:
        return 0, {}
    if demos is None or len(demos) == 0:
        log("WARNING: no demos to warm up on (the config's dataset is empty or missing): the policy starts untrained")
        return 0, {}
    batches = _PreprocessedIterator(algorithm.configure_data_iterator(
        data_mixer=OnlineOfflineMixer(online_buffer=demos, offline_buffer=None), batch_size=batch_size,
        async_prefetch=False), preprocessor)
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
