#!/usr/bin/env python
"""Train the HIL-SERL pickup policy on the arm: the bench's face-down rounds with the RL policy driving. MOVES THE ARM.

    # 1. the learner, in a terminal of its own (no arm), with the config scripts/rl_prior.py wrote:
    python scripts/rl_learner.py --config outputs/rl/mahjong_rl_prior_v4.json
    # 2. this, from the main checkout:
    python scripts/rl_train.py --config outputs/rl/mahjong_rl_prior_v4.json --rounds 3
    python scripts/rl_train.py --config outputs/rl/mahjong_rl_prior_v4.json --rounds 2 --check     # a check-in
    python scripts/rl_train.py --config outputs/rl/sim.json --sim     # no hardware; a copy of the config with another
                                                                      # output_dir, so nothing made up joins the real run
    # the residual policy (ACT drives, RL corrects), with the config scripts/rl_residual_prior.py wrote:
    python scripts/rl_train.py --config outputs/rl/mahjong_rl_residual_prior_v1.json --residual --rounds 3
    python scripts/rl_train.py --config outputs/rl/mahjong_rl_residual_prior_v1.json --residual --rounds 2 --correction off
    python scripts/rl_train.py --config outputs/rl/mahjong_rl_residual_prior_v1.json --residual --rounds 4 --compare  # the eval

Lay a tile green side up on every spot of the layout. Each round visits the spots in turn (default S1, S6, S2, S8, S3, S10, so
the low and the high spots alternate): the bench scans, hovers as v13's demos began, and the policy picks. A on the gamepad
takes the arm, A again hands it back; shut the jaws fully to end the attempt. Press b (bumped another tile) and p (pushed or
turned its own) as they happen: the scans miss light touches, and the reward is only as good as the keys. Esc stops an attempt,
and it isn't learned from. After each attempt the arm lifts, the mat is scanned, the reward is worked out (mahjong/
rl_reward.py) and sent to the learner, and the tile is put back; a tile it can't find is yours to re-lay, as on the bench.

--check: nothing is sent to the learner: how the policy does on its own. A still takes over (2026-11-30: a check-in
with it off left Esc as the only way to stop an erratic arm).

--residual: the residual policy (mahjong/rl_residual.py): ACT (the base policy scripts/rl_residual_prior.py recorded beside
the config, <config>.base.json) drives every frame and the RL policy corrects where it aims, by a few mm. A on the gamepad
nudges: ACT keeps driving and the left stick moves the correction out / sideways, the right stick up / down or the roll,
slowly (10mm/s at most), held where you leave it; the wrist window shows it in mm. A again hands it back. The full takeover
is the bottom face button (--takeover-button): you drive, as on the bench; it's a rescue. x, any time until the arm is back
at rest, drops the attempt from what the learner gets. --check acts on the policy's most likely correction, not a sample,
with the weights it checked offline before the arm moved (refused unless the check passes; --force-check to go anyway), kept
fixed for the session. --correction off: the wrapper check, ACT
alone in the same wrapper, nothing sent. --compare: an eval, nothing sent: each spot visit has one attempt with the correction off and one with it on,
alternating which goes first (the bench's --policy a,b order).

The session folder (sessions/<time>_rl) is a bench session's, with an rl_episode event per attempt.
"""
import argparse
import math
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench                                                                        # noqa: E402
from mahjong import config, held_tile, interventions, rl_actor, rl_env, rl_reward     # noqa: E402
from mahjong.session import read_events                                             # noqa: E402

ORDER = ("S1", "S6", "S2", "S8", "S3", "S10")
HOVER_OF = "pickup_mat_cl_v13"          # the starting demos begin at its hover (data/policies.json)


class TrainingKeys(bench.KeyMarks):
    """The bench's keys, and x (don't learn from this attempt) during a pickup: interventions.TRAINING_KEYS. x is kept
    apart from the presses the bench logs, so an attempt keyed only x is still unkeyed there (a → in it is still asked
    about). `dropped`: x was pressed since the last pickup started."""
    dropped = False

    def start(self, phase):
        super().start(phase)
        if phase == "pickup":
            self.dropped = False
            print(f"  also: x {interventions.KEY_LABELS['x']}")

    def press(self, char):
        if self.phase == "pickup" and (char or "").lower() in interventions.TRAINING_KEYS:
            if not self.dropped:
                print(f"  [x] {interventions.KEY_LABELS['x']} (noted)")
            self.dropped = True
            return
        super().press(char)

    def window(self):
        """The keys queued in the wrist window since it was last read (TrainingBench sets this; none without a window)."""
        return []

    def stop(self):
        """The bench stops the keys once the arm is back at rest. The wrist window is only read while the policy runs, so
        letters typed there during the lift and the rest are read now, before the stop, and count as from the terminal
        (usage.md: x works until the arm is back at rest). Esc then has no attempt left to stop."""
        if self.phase is not None:
            for key in self.window():
                if key != "esc":
                    self.press(key)
        return super().stop()


class TrainingBench(bench.Bench):
    SESSION_KIND = "rl"                 # counted by nothing that reads *_bench sessions

    def __init__(self, args, pickups, segment):
        """pickups: what drives, one rl_actor.Pickup, or two (--compare: the correction off, then on) that the bench's
        trials take turns with."""
        self.pickups = pickups if isinstance(pickups, list) else [pickups]
        self.segment, self.episodes = segment, []
        self.target_spot = self.target = None
        for pickup in self.pickups:
            pickup.neighbours = self.neighbour_points
        super().__init__(args)
        self.keys = TrainingKeys(self.terminal)     # the terminal's letters reach it through self.keys, as the bench's
        self.keys.window = self.window_pending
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

    def window_pending(self):
        """The keys the running policy's wrist window has queued, if it has a window."""
        return getattr(getattr(self.policy, "view", None), "pending", lambda: [])()

    def load_policies(self, ids):
        return list(self.pickups)

    def sim_policies(self, ids):
        return list(self.pickups)

    def hover_over(self, tile, perturb=(0.0, 0.0), spot=None):
        self.target = tile
        return super().hover_over(tile, perturb, spot)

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
        if not self.policy.check and not self.policy.link.alive():
            raise SystemExit("the learner has gone (look at its terminal): stopping. Start scripts/rl_learner.py again and "
                             "it carries on from its last save")
        # a camera-void rerun calls this override again from inside super().pickup: the inner call learns the rerun and
        # clears pending, so this one finds nothing to learn
        success = super().pickup(*args, **kwargs)           # scans after the lift, and asks what it must
        episode, self.policy.pending = self.policy.pending, None
        if episode is not None:
            self.learn(episode)
        return success

    def leave_the_mat(self):
        if any(p.low for p in self.pickups):    # stopped mid-episode: straight up first, near the shoulder too (S4, S6, S8)
            self.arm.lift(near_shoulder=True)

    def learn(self, episode):
        """The attempt's reward from the lifted frame, the scans and the keys; send it; log it."""
        logged = [row for row in rl_reward.logged_attempts(read_events(self.session.dir))
                  if row[0]["attempt_dir"] == episode.attempt_dir]
        if not logged:                  # voided by the bench (the wrist camera): nothing to learn from
            return
        attempt, before, after, keys = logged[-1]
        if self.keys.dropped:                       # x: unjudged, as rl_reward scores it
            keys = set(keys) | {interventions.DONT_LEARN}
            self.session.event("rl_dont_learn", attempt_dir=episode.attempt_dir)
        held = episode.held and bool(attempt.get("success"))
        edge = grip = None
        if held and episode.discard is None:
            edge = held_tile.far_edge(episode.lifted_frame, self.segment)
            grip = held_tile.judge(edge)
        if episode.discard:
            reward = rl_reward.Reward(None, (episode.discard,))
        elif isinstance(self.policy, rl_actor.ResidualPickup):     # graded, as its starting data (scripts/rl_residual_prior.py)
            reward = rl_reward.logged_graded({**attempt, "success": held}, before, after, keys, edge,
                                             read_events(self.session.dir))
        else:
            reward = rl_reward.logged_reward({**attempt, "success": held}, before, after, keys, grip,
                                             read_events(self.session.dir))
        sent = self.policy.finish(episode, reward)
        drove = sum(episode.drove)
        row = {"attempt_dir": episode.attempt_dir, "spot": attempt.get("spot"), "policy": self.policy.id,
               "reward": reward.value, "reasons": list(reward.reasons), "grip": grip, "far_edge": edge,
               "steps": len(episode.steps), "takeover_steps": episode.takeover_steps, "driven_steps": drove,
               "sent": sent, "check": self.policy.check, **episode.figures}
        self.session.event("rl_episode", **row)
        if drove:                       # a person had the arm: a rescue. A nudge leaves ACT driving, and is in the row
            self.session.intervention("takeover", attempt_dir=episode.attempt_dir, steps=drove)
        self.episodes.append(row)
        said = "not judged" if reward.value is None else f"reward {reward.value:g}"
        print(f"  {said}" + (f": {'; '.join(reward.reasons)}" if reward.reasons else "")
              + ("" if sent or self.policy.check else " — not sent to the learner"))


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
    p.add_argument("--residual", action="store_true",
                   help="the residual policy: ACT drives, the RL policy corrects it (the config's <name>.base.json)")
    p.add_argument("--correction", choices=("on", "off"), default="on",
                   help="--residual: off is ACT alone in the same wrapper, nothing sent to the learner (default on)")
    p.add_argument("--compare", action="store_true",
                   help="--residual: an eval, nothing sent; each spot visit runs the correction off and on, in turn")
    p.add_argument("--takeover-button", type=int, default=None, metavar="CODE",
                   help="--residual: the evdev code of the full takeover's button (default: the bottom face button, "
                        "gamepad.FULL_TAKEOVER_KEY); A nudges")
    p.add_argument("--force-check", action="store_true",
                   help="--residual --check or --compare: go on though the offline check of the weights failed")
    args = p.parse_args(argv)
    if args.rounds < 1:
        p.error("--rounds is at least 1")
    if not Path(args.config).exists():
        p.error(f"no config at {args.config}: scripts/rl_prior.py writes one")
    residual_only = [flag for flag, given in (("--compare", args.compare), ("--correction off", args.correction == "off"),
                                              ("--takeover-button", args.takeover_button is not None),
                                              ("--force-check", args.force_check)) if given]
    if residual_only and not args.residual:
        p.error(f"{', '.join(residual_only)}: only with --residual")
    if args.compare and args.correction == "off":
        p.error("--compare runs the correction both off and on")
    if args.compare:
        args.check = True               # an eval: what the correction does, learned from by nothing
    from mahjong import gamepad
    if args.takeover_button == gamepad.TAKEOVER_KEY:
        p.error(f"--takeover-button {gamepad.TAKEOVER_KEY} is A, the nudge: the full takeover needs another button")
    base = base_path(args.config)
    if args.residual and not base.exists():
        p.error(f"--residual: no {base.name} beside the config: scripts/rl_residual_prior.py writes both")
    if base.exists() and not args.residual:
        p.error(f"{args.config} is a residual run's (there's a {base.name}): add --residual")
    return args


def base_path(config_path):
    """Where scripts/rl_residual_prior.py records the ACT policy a residual run's corrections are learned on."""
    config_path = Path(config_path)
    return config_path.with_name(f"{config_path.stem}.base.json")


def base_policy(config_path):
    """The ACT policy a residual run drives with: refused if its weights are no longer the ones the run was started on."""
    import json
    from mahjong import rl_residual
    saved = json.loads(base_path(config_path).read_text())
    rl_residual.check_base(saved, saved["base_policy"])
    return saved["base_policy"]


def load_base(policy_id, device):
    """The ACT policy, loaded (the GPU, seconds)."""
    from mahjong.policy import Policy
    return Policy(policy_id, device=device or "cuda")


def check_weights(cfg, agent):
    """rl_residual_check's check of the weights the agent holds, on the starting data's held-out attempts: the same check
    the learner runs, on exactly what the arm will drive with (the learner's own newest check may be of older weights).
    {"passed": False, "error": ...} when there's nothing to check on."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from mahjong import rl_prior, rl_residual_check
    root = rl_prior.heldout_root(cfg.dataset.root)
    if not (root / "meta" / "info.json").exists():
        return {"passed": False, "error": f"no held-out attempts at {root} (rl_residual_prior.py builds them)"}
    result = rl_residual_check.check(agent.policy.actor, agent.preprocess,
                                     LeRobotDataset(f"{cfg.dataset.repo_id}_heldout", root=root), agent.device,
                                     rl_residual_check.read_spots(root))
    print(rl_residual_check.describe(result))
    return result


def checked(result, force, log=print):
    """Refuse a residual check-in on weights whose check didn't pass, unless `force`."""
    if result.get("passed"):
        log("The check passed on the weights this check-in drives with; they stay fixed for the session.")
        return
    why = (f"the offline check couldn't run: {result['error']}" if result.get("error")
           else "the weights the learner sent make no correction along x at the close, so nothing shows they help yet"
           if result.get("safe") else "the offline check failed on the weights the learner sent")
    if not force:
        raise SystemExit(f"Not checking in on the arm: {why}. --force-check to go anyway.")
    log(f"WARNING: {why}. Going on (--force-check).")


class WristWindow:
    """The wrist camera during each attempt, with who is driving (record.py shows the same while recording). A key pressed
    while the window has focus would otherwise go nowhere: it's returned, for the bench's keys."""
    NAME = "rl_train: wrist camera"

    def __call__(self, frame, text):
        import cv2
        frame = frame.copy()
        for n, line in enumerate(text.split("\n")):
            cv2.putText(frame, line, (10, 25 + 25 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if n == 0 else 0.55, (0, 0, 255), 2)
        cv2.imshow(self.NAME, frame)
        return key_name(cv2.waitKey(1))

    def pending(self):
        """The keys pressed in the window since it was last read, named as key_name names them."""
        import cv2
        keys = []
        for _ in range(50):
            code = cv2.waitKey(1)
            if code < 0:
                break
            keys.append(key_name(code))
        return [k for k in keys if k]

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
    """The gamepad for takeovers, its tilt buttons locked (the actions hold the wrist's pitch). None in the sim. With
    --residual the takeover is its own button, A being the nudge."""
    if args.sim:
        return None
    from mahjong import gamepad, hardware, takeover
    key = {} if not args.residual else {"takeover_key": args.takeover_button or gamepad.FULL_TAKEOVER_KEY}
    return hardware.connect(["gamepad"], gamepad_kwargs={**takeover.gamepad_kwargs(args.gamepad), **key,
                                                         "locked_buttons": set(rl_env.TAKEOVER_LOCKED_BUTTONS)})["gamepad"]


def sends(args, correction):
    """Whether attempts go to the learner: not a check-in's or --compare's, nor the wrapper check's (--correction off: ACT
    alone, which shows nothing about a correction)."""
    return not (args.check or correction == "off")


def make_pickups(args, cfg, agent, link, pad, window, base_id, base):
    """What drives: the RL policy, or --residual's correction on ACT (both off and on with --compare)."""
    from mahjong import policy as policies
    hover = policies.spec(base_id)[1]["hover"]
    if not args.residual:
        return [rl_actor.Pickup(agent, link, hover, policy_id=f"rl:{cfg.job_name}", teleop=pad, check=args.check,
                                view=window)]
    from mahjong import gamepad, rl_residual
    nudger = None if pad is None else gamepad.Nudger(pad, rl_residual.NUDGE_RATE)
    button = "B" if (args.takeover_button or gamepad.FULL_TAKEOVER_KEY) == gamepad.FULL_TAKEOVER_KEY \
        else f"button {args.takeover_button}"
    corrections = ["off", "on"] if args.compare else [args.correction]
    return [rl_actor.ResidualPickup(agent, link, hover, base, nudger=nudger, correction=c, button=button,
                                    policy_id=f"rl-residual:{cfg.job_name}:{c}", teleop=pad, check=not sends(args, c),
                                    view=window, deterministic=args.check, frozen=args.check) for c in corrections]


def main(argv=None, segment=None, teleop=None):
    args = parse_args(argv)
    base_id = base_policy(args.config) if args.residual else HOVER_OF
    bench_args = bench.parse_args(["--policy", base_id, "--layout", args.layout, "--face-down",
                                   "--spots", ",".join(args.spots), *(["--sim"] if args.sim else []), *(["--no-view"] if args.no_view else [])])
    # everything that can fail without the arm, first: the measure's weights, the learner and its check, ACT, the first weights
    segment = segment or held_tile.band_segmenter()
    cfg = rl_actor.load_settings(args.config, args.device)
    base = load_base(base_id, args.device) if args.residual else None
    agent = rl_actor.Agent(cfg)
    link = rl_actor.Link(cfg)
    pad = training = window = None
    try:
        link.wait_for_weights()
        if args.residual and args.check:        # the weights it checks are the ones it drives with, for the whole session
            agent.load(link)
            if args.correction != "off":        # the wrapper check never applies them: nothing to refuse
                checked(check_weights(cfg, agent), args.force_check)
        pad = teleop if teleop is not None else open_teleop(args)
        window = None if args.sim or args.no_view else WristWindow()
        pickups = make_pickups(args, cfg, agent, link, pad, window, base_id, base)
        training = TrainingBench(bench_args, pickups, segment)
        for pickup in pickups:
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
                # --compare: off then on at each spot, on then off the next round, as the bench's --policy a,b alternates
                training.policies = pickups if n % 2 == 0 else pickups[::-1]
                training.trials(1)

        training.run_command("trials", rounds)                  # Ctrl-C stops the rounds and is logged
    finally:
        try:
            if training is not None:
                for pickup in training.pickups:
                    rows = [r for r in training.episodes if r["policy"] == pickup.id]
                    print(f"\n{pickup.id if len(training.pickups) > 1 else ''}{' ' if len(training.pickups) > 1 else ''}"
                          f"{rl_actor.summary_line(rows)}")
                if sends(args, args.correction) and not link.alive():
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
