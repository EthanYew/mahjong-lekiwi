#!/usr/bin/env python
"""Train the HIL-SERL pickup policy on the arm: the bench's face-down rounds with the RL policy driving. MOVES THE ARM.

    # 1. the learner, in a terminal of its own (no arm), with the config scripts/rl_prior.py wrote:
    python scripts/rl_learner.py --config outputs/rl/mahjong_rl_prior_v4.json
    # 2. this, from the main checkout:
    python scripts/rl_train.py --config outputs/rl/mahjong_rl_prior_v4.json --rounds 3
    python scripts/rl_train.py --config outputs/rl/mahjong_rl_prior_v4.json --rounds 2 --check     # a check-in
    python scripts/rl_train.py --config outputs/rl/sim.json --sim     # no hardware; a copy of the config with another
                                                                      # output_dir, so nothing made up joins the real run

Lay a tile green side up on every spot of the layout. Each round visits the spots in turn (default S1, S6, S2, S8, S3, S10, so
the low and the high spots alternate): the bench scans, hovers as v13's demos began, and the policy picks. A on the gamepad
takes the arm, A again hands it back; shut the jaws fully to end the attempt. Press b (bumped another tile) and p (pushed or
turned its own) as they happen: the scans miss light touches, and the reward is only as good as the keys. Esc stops an attempt,
and it isn't learned from. After each attempt the arm lifts, the mat is scanned, the reward is worked out (mahjong/
rl_reward.py) and sent to the learner, and the tile is put back; a tile it can't find is yours to re-lay, as on the bench.

--check: nothing is sent to the learner: how the policy does on its own. A still takes over (2026-11-30: a check-in
with it off left Esc as the only way to stop an erratic arm).

The session folder (sessions/<time>_rl) is a bench session's, with an rl_episode event per attempt.
"""
import argparse
import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench                                                                        # noqa: E402
from mahjong import config, held_tile, rl_actor, rl_env, rl_reward                    # noqa: E402
from mahjong.session import read_events                                             # noqa: E402

ORDER = ("S1", "S6", "S2", "S8", "S3", "S10")
HOVER_OF = "pickup_mat_cl_v13"          # the starting demos begin at its hover (data/policies.json)


class TrainingBench(bench.Bench):
    SESSION_KIND = "rl"                 # counted by nothing that reads *_bench sessions

    def __init__(self, args, pickup, segment):
        self.pickup_policy, self.segment, self.episodes = pickup, segment, []
        self.target_spot = self.target = None
        pickup.neighbours = self.neighbour_points
        super().__init__(args)
        # an untrained policy's grasps, and a person's after a takeover, are no samples for the hover or return models:
        # they're kept with the session (the models still aim from data/)
        self.samples_path = self.session.dir / "hover_corrections.jsonl"
        self.returns_path = self.session.dir / "return_corrections.jsonl"
        if args.sim:                    # a policy that moves the sim arm itself needs the jaws to take hold of a tile
            self.arm.robot.grasps = True

    def window_key(self, key):
        """A key pressed in the wrist window, as if in the bench's terminal: Esc stops the attempt, letters are marks."""
        if key == "esc":
            self.events["stop_recording"] = self.events["exit_early"] = True
        else:
            self.keys.press(key)

    def load_policies(self, ids):
        return [self.pickup_policy]

    def sim_policies(self, ids):
        return [self.pickup_policy]

    def hover_over(self, tile, perturb=(0.0, 0.0)):
        self.target = tile
        return super().hover_over(tile, perturb)

    def at_hover(self, spot, attempt):
        self.target_spot = spot
        return True

    def neighbour_points(self):
        """Where every tile but the one being picked is, as the arm reaches it: each other spot of the layout (all are
        laid) and whatever else the last scan saw, hover-corrected."""
        points = [s["xy"] for s in self.spots if not self.target_spot or s["id"] != self.target_spot["id"]]
        points += [t["xy"] for t in (self.mat.previous or {}).get("tiles", [])
                   if self.target is None or math.dist(t["xy"], self.target["xy"]) > config.TILE_MERGE_RADIUS_M]
        return [self.correction.apply(x, y, log=lambda *a: None) for x, y in points]

    def pickup(self, *args, **kwargs):
        if not self.pickup_policy.check and not self.pickup_policy.link.alive():
            raise SystemExit("the learner has gone (look at its terminal): stopping. Start scripts/rl_learner.py again and "
                             "it carries on from its last save")
        success = super().pickup(*args, **kwargs)           # scans after the lift, and asks what it must
        episode, self.pickup_policy.pending = self.pickup_policy.pending, None
        if episode is not None:
            self.learn(episode)
        return success

    def close(self):
        try:
            if self.pickup_policy.low:      # stopped mid-episode: straight up first, near the shoulder too (S4, S6, S8)
                self.arm.lift(near_shoulder=True)
        finally:
            super().close()

    def learn(self, episode):
        """The attempt's reward from the lifted frame, the scans and the keys; send it; log it."""
        logged = [row for row in rl_reward.logged_attempts(read_events(self.session.dir))
                  if row[0]["attempt_dir"] == episode.attempt_dir]
        if not logged:                  # voided by the bench (the wrist camera): nothing to learn from
            return
        attempt, before, after, keys = logged[-1]
        held = episode.held and bool(attempt.get("success"))
        edge = grip = None
        if held and episode.discard is None:
            edge = held_tile.far_edge(episode.lifted_frame, self.segment)
            grip = held_tile.judge(edge)
        if episode.discard:
            reward = rl_reward.Reward(None, (episode.discard,))
        else:
            reward = rl_reward.logged_reward({**attempt, "success": held}, before, after, keys, grip,
                                             read_events(self.session.dir))
        sent = self.pickup_policy.finish(episode, reward)
        row = {"attempt_dir": episode.attempt_dir, "spot": attempt.get("spot"), "reward": reward.value,
               "reasons": list(reward.reasons), "grip": grip, "far_edge": edge, "steps": len(episode.steps),
               "takeover_steps": episode.takeover_steps, "sent": sent, "check": self.pickup_policy.check}
        self.session.event("rl_episode", **row)
        if episode.takeover_steps:
            self.session.intervention("takeover", attempt_dir=episode.attempt_dir, steps=episode.takeover_steps)
        self.episodes.append(row)
        said = "not judged" if reward.value is None else f"reward {reward.value:.0f}"
        print(f"  {said}" + (f": {'; '.join(reward.reasons)}" if reward.reasons else "")
              + ("" if sent or self.pickup_policy.check else " — not sent to the learner"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="the learner's config (scripts/rl_prior.py writes it), the same file the learner runs")
    p.add_argument("--rounds", type=int, default=1, help="times round the spots")
    p.add_argument("--spots", type=bench.parse_names, default=list(ORDER), metavar="S1,S6,...",
                   help="the spots to train on, in this order (default: the priority spots, low and high alternating)")
    p.add_argument("--layout", default="even-hand14", help="every spot of it holds a tile")
    p.add_argument("--check", action="store_true", help="a check-in: nothing sent to the learner (A still takes over)")
    p.add_argument("--sim", action="store_true", help="simulated arm, cameras and perception; the learner is still real")
    p.add_argument("--device", default=None, help="the actor's device (default: the config's), e.g. cuda or cpu")
    p.add_argument("--gamepad", default=None, help="gamepad evdev path (default: the first found)")
    p.add_argument("--no-view", action="store_true", help="no wrist camera window")
    args = p.parse_args(argv)
    if args.rounds < 1:
        p.error("--rounds is at least 1")
    if not Path(args.config).exists():
        p.error(f"no config at {args.config}: scripts/rl_prior.py writes one")
    return args


class WristWindow:
    """The wrist camera during each attempt, with who is driving (record.py shows the same while recording). A key pressed
    while the window has focus would otherwise go nowhere: it's returned, for the bench's keys."""
    NAME = "rl_train: wrist camera"

    def __call__(self, frame, text):
        import cv2
        frame = frame.copy()
        cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(self.NAME, frame)
        return key_name(cv2.waitKey(1))

    def flush(self):
        """Keys pressed in the window between attempts (nothing reads them then): dropped, not counted in the next."""
        import cv2
        for _ in range(50):
            if cv2.waitKey(1) < 0:
                break

    def close(self):
        import cv2
        cv2.destroyWindow(self.NAME)


def key_name(code):
    """What OpenCV's waitKey returned, as the bench's terminal names keys: "esc", a letter, or None."""
    if code is None or code < 0:
        return None
    code &= 0xFF
    if code == 27:
        return "esc"
    return chr(code) if 32 < code < 127 else None


def open_teleop(args):
    """The gamepad for takeovers, its tilt buttons locked (the actions hold the wrist's pitch). None in the sim."""
    if args.sim:
        return None
    from mahjong import hardware, takeover
    return hardware.connect(["gamepad"], gamepad_kwargs={**takeover.gamepad_kwargs(args.gamepad),
                                                         "locked_buttons": set(rl_env.TAKEOVER_LOCKED_BUTTONS)})["gamepad"]


def main(argv=None, segment=None, teleop=None):
    args = parse_args(argv)
    from mahjong import policy as policies
    hover = policies.spec(HOVER_OF)[1]["hover"]
    bench_args = bench.parse_args(["--policy", HOVER_OF, "--layout", args.layout, "--face-down",
                                   "--spots", ",".join(args.spots), *(["--sim"] if args.sim else [])])
    # everything that can fail without the arm, first: the measure's weights, the learner and its first weights
    segment = segment or held_tile.band_segmenter()
    cfg = rl_actor.load_settings(args.config, args.device)
    agent = rl_actor.Agent(cfg)
    link = rl_actor.Link(cfg)
    pad = training = window = None
    try:
        link.wait_for_weights()
        pad = teleop if teleop is not None else open_teleop(args)
        window = None if args.sim or args.no_view else WristWindow()
        pickup = rl_actor.Pickup(agent, link, hover, policy_id=f"rl:{cfg.job_name}", teleop=pad, check=args.check,
                                 view=window)
        training = TrainingBench(bench_args, pickup, segment)
        pickup.on_key = training.window_key
        if not training.sees_backs:     # no scan could see a neighbour move, and every pickup would pass for a clean one
            raise SystemExit(f"training needs detector weights with the {config.BACK!r} class: the reward goes by the scans")
        training.arm.rest()
        print("Press b the moment it bumps another tile, p the moment it pushes or turns its own: that is how the learner "
              "hears of it.")

        def rounds():
            training.lay_face_down(training.spots)               # every spot, so the neighbours are there
            for n in range(args.rounds):
                print(f"\n##### round {n + 1}/{args.rounds}")
                training.trials(1)

        training.run_command("trials", rounds)                  # Ctrl-C stops the rounds and is logged
    finally:
        try:
            if training is not None:
                print(f"\n{rl_actor.summary_line(training.episodes)}")
                if not (args.check or link.alive()):
                    print("The learner has gone: the last episodes may not have reached it.")
                training.close()
        finally:
            if pad is not None and teleop is None:
                pad.close()
            if window is not None:
                window.close()
            link.close()
    return training


if __name__ == "__main__":
    main()
