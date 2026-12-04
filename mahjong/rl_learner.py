"""The learner's side of HIL-SERL: LeRobot's learner (lerobot.rl.learner), which holds the replay buffers and trains, with
what a run on this arm needs and it lacks. Its training loop is unchanged: its functions are wrapped.

As it stands (LeRobot 0.5.2, tried 2026-11-30):
- resuming silently starts the policy from random: the checkpoint's own config names no pretrained path, so the policy it
  saved is never read (0 of 29 tensors came back);
- it saves only every save_freq training updates (20000 by default) and never on Ctrl-C, and deletes the last saved buffers
  before writing new ones;
- it sends its weights once when it starts, then only while training, so an arm script that connects second, before there's
  enough to train on, gets none;
- a run stopped before it saved leaves a folder it refuses to start in, and one that can't be resumed;
- left to itself, torch reads the buffers on all 24 threads of this machine, fighting itself: on 4 threads about 2,400
  steps a second, on 24 only 951 on a quiet machine and 58 on a loaded one (2026-11-30). Loaded, that was on course for ten
  minutes to load the v3 starting data's 16,682 steps (LeRobot's loader read each twice), where 4 threads took 19 seconds;
- it trains only once steps come from the arm, so an untrained policy drives first (mahjong/rl_warmup.py: it now learns
  the demos before it's ready), and it loads a dataset holding it twice over (mahjong/rl_memory.py);
- settings LeRobot's own guide recommends aren't its defaults: a starting temperature of 0.01 (1.0 "can make human
  interventions ineffective") and weights pushed every 1-2 seconds (4). A config that doesn't set them gets RECOMMENDED.

A config for the correction policy (rl_residual.py: 4 actions) also gets (mahjong/rl_residual_check.py): a new policy that
starts at no correction, a warm-up of the critics alone, the leash on the actor's loss, a person's steps past the limit left
out, and a check on held-out attempts after the warm-up and every rl_residual_check.CHECK_MINUTES, written to the run folder
for the arm's check-in to read.

So a run folder (the config's output_dir) is always usable: `prepare` resumes what was saved, and moves anything else aside.
Nothing here deletes a run. saved.json in the folder names the last save that finished; while the next one is written the old
buffers are kept beside it, and `repair` puts them back if it never finished.
"""
import copy
import fcntl
import json
import os
import shutil
import signal
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from . import rl_memory, rl_prior, rl_residual, rl_residual_check, rl_warmup

SAVED = "saved.json"
BUFFERS = ("dataset", "dataset_offline")        # the folders LeRobot writes the replay buffers to, in the run folder
KEPT = ".save"                                  # <name>.save<n>: what save n held, while the next one is written
# Minutes between saves while it trains (it also saves when stopped). A save of the starting data alone took 54s
# (2026-11-30), training waiting meanwhile, and grows with the arm's steps
SAVE_MINUTES = 20.0
SAVE_CHECK_STEPS = 100                          # training updates between looks at the clock
TORCH_THREADS = 4                               # the training itself is on the GPU
DRAIN_SETTLE_S = 1.0                            # for what the server took just before a stop to reach the queue
# Arm steps kept in the learner's memory (10 a second): about 400 attempts. The buffer holds images as floats, 200KB a step,
# and a resume needs about three times that for a moment: LeRobot's 100000 would not fit this machine's memory
ONLINE_CAPACITY = 30000
MEMORY_CHECK_S = 2.0                            # between looks at the memory limit
RECOMMENDED = {("algorithm", "temperature_init"): 0.01,
               ("policy", "actor_learner_config", "policy_parameters_push_frequency"): 2}


def say(text):
    """To the learner's terminal. A closed terminal, or a Ctrl-C landing inside a print, mustn't stop a save. A signal
    landing inside a print can't print (Python refuses the reentrant call), so that line goes straight to the file."""
    line = f"[rl_learner] {text}\n"
    try:
        print(line, end="", flush=True)
    except RuntimeError:
        try:
            os.write(sys.stdout.fileno(), line.encode())
        except (OSError, ValueError):
            pass
    except (OSError, ValueError):
        pass


# --- the run folder ---

def read_saved(run):
    """saved.json: {"save": n, "checkpoint": name, "step", "arm_steps", "demo_steps", "config"}, or None before the first
    save."""
    path = Path(run) / SAVED
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except ValueError:
        raise SystemExit(f"{path} is damaged: --fresh starts over (the folder is moved aside, not deleted)") from None


def _kept(path, save):
    return path.with_name(f"{path.name}{KEPT}{save}")


def _remove(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _backed_up(run, checkpoint):
    """What a save overwrites: the buffers, and the checkpoint folder where it saves into the same step again."""
    return [run / name for name in BUFFERS] + [run / "checkpoints" / checkpoint]


def repair(run):
    """Put a run folder back to its last save that finished, and return that save (None: there's none). A save that was cut
    off left the old copies under their .save<n> names: they replace whatever it half wrote. Older copies are leftovers."""
    run = Path(run)
    saved = read_saved(run)
    if saved is None:
        return None
    for path in _backed_up(run, saved["checkpoint"]):
        old = _kept(path, saved["save"])
        if old.exists():                    # kept for a save that never wrote saved.json
            _remove(path)
            old.rename(path)
    if saved.get("arm_steps") == 0:         # saved with nothing from the arm, so no online buffer: anything there is half
        _remove(run / "dataset")            # of a later save that never finished
    for folder in (run, run / "checkpoints"):
        for leftover in folder.glob(f"*{KEPT}*"):
            _remove(leftover)
    last = run / "checkpoints" / "last"
    if not (run / "checkpoints" / saved["checkpoint"]).is_dir():
        raise SystemExit(f"{run}: the saved checkpoint {saved['checkpoint']} is gone; --fresh starts over")
    _remove(last)
    last.symlink_to(saved["checkpoint"])
    return saved


def protected_save(run, checkpoint, write, figures):
    """Run write() (LeRobot's save into checkpoints/<checkpoint> and the buffer folders), keeping the last save until it
    has finished. figures: what saved.json records beside the save's number and checkpoint."""
    run = Path(run)
    saved = repair(run)
    number = 1 if saved is None else saved["save"] + 1
    if saved is not None:
        for path in _backed_up(run, checkpoint):
            if path.exists():
                path.rename(_kept(path, saved["save"]))
    write()
    os.sync()                               # on disk before anything old is given up: a power cut must leave one save whole
    new = run / f"{SAVED}.new"
    new.write_text(json.dumps({"save": number, "checkpoint": checkpoint, **figures}) + "\n")
    os.replace(new, run / SAVED)            # from here the new save is the one
    os.sync()
    repair(run)                             # clears the old copies


def prepare(run, fresh=False, now=None):
    """Make the run folder ready to start in: its last save if it has one (to resume), otherwise None, with whatever is
    there moved aside. fresh: start over even if there's a save. Returns saved.json's contents or None."""
    run = Path(run)
    if not run.exists():
        return None
    saved = None if fresh else repair(run)
    if saved is not None:
        return saved
    why = "replaced" if (run / SAVED).exists() else "unsaved"          # not read: it may be what's damaged
    aside = run.with_name(f"{run.name}.{why}-{(now or datetime.now()):%Y%m%d_%H%M%S}")
    run.rename(aside)
    say(f"{'starting over' if why == 'replaced' else 'the last run here never saved'}: its folder is now {aside.name}")
    return None


def differences(before, now, path=""):
    """The settings, as dotted names, that differ between two configs."""
    if isinstance(before, dict) and isinstance(now, dict):
        return [d for k in sorted({*before, *now}) for d in differences(before.get(k), now.get(k), f"{path}.{k}" if path else k)]
    return [] if before == now else [path]


def listening(host, port):
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


def only_one(config_path, settings):
    """Refuse to start while another learner runs: it would have its run folder moved from under it, and gRPC would let both
    listen on one port. Returns the lock file, held until the process ends."""
    where = settings["policy"].get("actor_learner_config") or {}
    host, port = where.get("learner_host", "127.0.0.1"), where.get("learner_port", 50051)
    lock = open(f"{settings['output_dir']}.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"a learner is already running with {config_path}") from None
    if listening(host, port):
        raise SystemExit(f"something is already listening at {host}:{port}: is another learner running?")
    return lock


# --- LeRobot's learner, wrapped ---

class Stop:
    """In place of LeRobot's signal handler, which exits at the second Ctrl-C, in the middle of a save: the first asks it
    to stop (and then it saves), the second only says so, the third quits. A closed terminal asks it to stop too, and what
    it would have printed goes to `log`: LeRobot's save prints, and a write to a dead terminal fails."""
    log = os.devnull

    def __init__(self, use_threads=True, display_pid=False):
        self.shutdown_event, self.counter, self.presses = threading.Event(), 0, 0
        for name in ("SIGINT", "SIGTERM", "SIGHUP"):
            signal.signal(getattr(signal, name), self._asked)

    def _asked(self, signum, frame):
        if signum == signal.SIGHUP:
            self._to_log()
        self.counter += 1
        self.presses += signum == signal.SIGINT
        self.shutdown_event.set()
        if self.presses > 2:
            sys.exit(1)
        if self.counter == 1:
            say("stopping: saving what was learned first, which can take a minute or more. Leave it to finish")
        elif self.presses == 2:
            say("still saving. Press Ctrl-C once more to quit without it (the save before this one is kept)")

    def _to_log(self):
        try:
            target = os.open(self.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        except OSError:
            target = os.open(os.devnull, os.O_WRONLY)
        for stream in (1, 2):
            os.dup2(target, stream)


def newest_only(push, drain, ready=lambda: True):
    """LeRobot's push of the weights, first dropping any still waiting: with no arm script connected nothing takes them,
    and the learner pushes 1.3MB every 4 seconds. None before ready(): the first push is of the untrained policy, before
    the warm-up."""
    def call(parameters_queue, algorithm):
        if not ready():
            return
        drain(parameters_queue, block=False)
        push(parameters_queue=parameters_queue, algorithm=algorithm)
    return call


def unset(settings, path):
    """Whether a config (the JSON) leaves the setting at `path` to LeRobot's default."""
    for key in path:
        if not isinstance(settings, dict) or key not in settings:
            return True
        settings = settings[key]
    return False


def recommended(cfg, settings, log=print):
    """Put RECOMMENDED into a parsed config where its JSON doesn't set them."""
    for path, value in RECOMMENDED.items():
        if unset(settings, path):
            target = cfg
            for key in path[:-1]:
                target = getattr(target, key)
            setattr(target, path[-1], value)
            log(f"{'.'.join(path)} = {value} (LeRobot's guide; the config doesn't set it)")


def reconnecting_service(learner):
    """LeRobot's gRPC service, sending the newest weights to whoever connects, whenever: its own sends each set once and
    only while training, and goes on serving an arm script that has gone."""
    from lerobot.transport import services_pb2
    from lerobot.transport.utils import send_bytes_in_chunks

    class Service(learner.LearnerService):
        newest = None                       # shared: whichever connection takes a set from the queue, all can send it

        def StreamParameters(self, request, context):   # noqa: N802
            sent, sent_at = None, 0.0
            while not self.shutdown_event.is_set() and context.is_active():
                latest = learner_queue.get_last_item_from_queue(self.parameters_queue, block=True,
                                                                timeout=self.queue_get_timeout)
                if latest is not None:
                    Service.newest = latest
                weights = Service.newest
                if weights is None or weights is sent or time.time() - sent_at < self.seconds_between_pushes:
                    self.shutdown_event.wait(0.1)
                    continue
                yield from send_bytes_in_chunks(weights, services_pb2.Parameters, log_prefix="[LEARNER] parameters",
                                                silent=True)
                sent, sent_at = weights, time.time()
            return services_pb2.Empty()

    from lerobot.rl import queue as learner_queue
    return Service


def restored(module, folder):
    """(tensors saved in `folder` that `module` (the policy, or the algorithm's critics) holds, how many were saved)."""
    import torch
    from safetensors.torch import load_file
    saved = load_file(Path(folder) / "model.safetensors")
    state = module.state_dict()
    return sum(k in state and torch.equal(state[k].cpu(), v) for k, v in saved.items()), len(saved)


class Run:
    """One run of the learner: what LeRobot made, kept so that it can be saved when it stops."""

    def __init__(self, saved, save_minutes=SAVE_MINUTES, config=None, warmup=0, skip_check=False):
        self.saved, self.save_minutes, self.last_save = saved, save_minutes, 0.0
        self.config = config            # the settings the run is started with, saved with it
        self.warmup = warmup            # updates on the demos before it's ready, in a new run
        self.warmed = (saved or {}).get("warmup", {})
        self.skip_check, self.check_failed = skip_check, False
        self.guard, self.memory_stop, self.checked_memory = rl_memory.Guard(), False, 0.0
        self.made, self.ready, self.last_message, self.shift = {}, False, None, 0
        self.on_disk = None             # _where() as the run folder holds it
        self.residual = rl_residual_check.is_residual(config)
        self.heldout, self.last_check = None, 0.0     # the correction policy's held-out attempts, and when last checked
        self.without_beyond, self.said_dropped = {}, 0   # the buffers, leaving out a person's steps past the limit

    def wrap(self, learner):
        """Replace the functions of the learner module with ones that do the same and keep what they made."""
        originals = {name: getattr(learner, name) for name in (
            "handle_resume_logic", "make_policy", "make_algorithm", "make_pre_post_processors", "initialize_replay_buffer",
            "initialize_offline_replay_buffer", "load_training_state", "process_interaction_messages",
            "save_training_checkpoint", "LearnerService", "ProcessSignalHandler", "add_actor_information_and_train",
            "process_transitions", "push_actor_policy_to_queue", "ReplayBuffer")}
        self.push = originals["push_actor_policy_to_queue"]
        self.original_save = originals["save_training_checkpoint"]

        def keeping(name, original):
            def call(*args, **kwargs):
                self.made[name] = original(*args, **kwargs)
                return self.made[name]
            return call

        def resume(cfg):
            cfg = originals["handle_resume_logic"](cfg)
            cfg.save_freq, cfg.save_checkpoint = SAVE_CHECK_STEPS, True
            cfg.policy.online_buffer_capacity = min(cfg.policy.online_buffer_capacity, ONLINE_CAPACITY)
            # pinned and hash-checked, on this machine, before LeRobot runs its code
            cfg.policy.vision_encoder_name = rl_prior.resolve_vision(cfg.policy.vision_encoder_name)
            if cfg.resume:          # without this the policy is built from random and the saved one never read
                cfg.policy.pretrained_path = Path(cfg.output_dir) / "checkpoints" / "last" / "pretrained_model"
            else:
                recommended(cfg, self.config or {}, say)
            self.cfg = cfg
            return cfg

        def policy(*args, **kwargs):
            made = keeping("policy", originals["make_policy"])(*args, **kwargs)
            if self.cfg.resume:
                self._check_back("policy", made, self.cfg.policy.pretrained_path)
            elif self.residual:
                if getattr(self.cfg.policy, "pretrained_path", None):
                    raise RuntimeError("a new correction run starts at no correction: it can't also start from "
                                       f"{self.cfg.policy.pretrained_path}")
                rl_residual.zero_start(made.actor)
                if not rl_residual_check.starts_at_zero(made.actor):
                    raise RuntimeError("the new correction policy doesn't start at no correction: not starting")
                say("a new correction policy: it starts at no correction, plain ACT")
            return made

        def algorithm(*args, **kwargs):
            made = keeping("algorithm", originals["make_algorithm"])(*args, **kwargs)
            if self.residual:
                rl_residual_check.leashed(made)
                say(f"the leash: {rl_residual_check.LEASH} x the correction's squared size is added to the actor's loss")
            return made

        def training_state(*args, **kwargs):
            step, interaction = originals["load_training_state"](*args, **kwargs)
            if self.cfg.resume and step is None:       # LeRobot logs this and carries on with fresh optimisers
                raise RuntimeError("the saved training state couldn't be read: not carrying on (--fresh starts over)")
            self.shift = interaction or 0
            if self.cfg.resume:             # the learner sets the algorithm's step after this call
                self._check_back("critics", self.made["algorithm"],       # a missing file is only a warning to LeRobot
                                 Path(self.cfg.output_dir) / "checkpoints" / "last" / learner.ALGORITHM_DIR)
                self.on_disk = (step, *self._where()[1:])
            else:
                self.on_disk = self._where()            # a new run with nothing in it yet: nothing to save
            step = (step or 0) + self._warm_up()
            self.ready, self.last_save = True, time.time()
            if not self._checked():
                self.made["stop"].shutdown_event.set()         # it saves what it learned, sends the arm nothing, and stops
                return step, interaction
            self.push(parameters_queue=self.parameters_queue, algorithm=self.made["algorithm"])
            if self.saved:
                say(f"carrying on from {self.saved['step']} training updates and {self.saved['arm_steps']} arm steps")
            stop = self.made.get("stop")
            if stop is None or not stop.shutdown_event.is_set():
                say("ready: start scripts/rl_train.py. Stop that first, then this one with Ctrl-C")
            return step, interaction

        def messages(*args, **kwargs):
            message = originals["process_interaction_messages"](*args, **kwargs)
            self.last_message = message or self.last_message
            return message

        def train(**kwargs):
            self.parameters_queue = kwargs["parameters_queue"]
            try:
                originals["add_actor_information_and_train"](**kwargs)
            finally:                                    # before LeRobot closes the queues
                self.take_the_rest(originals["process_transitions"], originals["process_interaction_messages"],
                                   kwargs["transition_queue"], kwargs["interaction_message_queue"])

        def transitions(**kwargs):
            originals["process_transitions"](**self._buffers(kwargs))
            self.check_memory()

        def online_buffer(cfg, *args, **kwargs):
            saved_none = (self.saved or {}).get("arm_steps") == 0
            if cfg.resume and (saved_none or not (Path(cfg.output_dir) / "dataset").exists()):   # saved before the arm sent
                cfg = copy.copy(cfg)
                cfg.resume = False
            return keeping("replay_buffer", originals["initialize_replay_buffer"])(cfg, *args, **kwargs)

        from lerobot.rl import queue as learner_queue
        wrapped = {
            "add_actor_information_and_train": train, "process_transitions": transitions,
            "ReplayBuffer": rl_memory._replay_buffer(),
            "push_actor_policy_to_queue": newest_only(originals["push_actor_policy_to_queue"],
                                                      learner_queue.get_last_item_from_queue, lambda: self.ready),
            "handle_resume_logic": resume, "make_policy": policy, "load_training_state": training_state,
            "process_interaction_messages": messages, "save_training_checkpoint": self.save_if_due,
            "make_algorithm": algorithm,
            "make_pre_post_processors": keeping("processors", originals["make_pre_post_processors"]),
            "initialize_replay_buffer": online_buffer,
            "initialize_offline_replay_buffer": keeping("offline", originals["initialize_offline_replay_buffer"]),
            "LearnerService": reconnecting_service(learner), "ProcessSignalHandler": keeping("stop", Stop)}
        for name, function in wrapped.items():
            setattr(learner, name, function)

    def _warm_up(self):
        """A new run's warm-up, or the rest of one a stop cut short: returns the training updates it made (added to the
        step the training loop starts from)."""
        had, target = self.warmed.get("updates", 0), self.warmed.get("target", self.warmed.get("updates", 0))
        if self.cfg.resume:
            if had >= target:
                return 0
            left = target - had
            say(f"the warm-up was stopped after {had} of {target} updates: the rest first")
        elif not self.warmup:
            say("no warm-up (--warmup 0): the policy starts untrained")
            return 0
        else:
            left = target = self.warmup
        stop = self.made.get("stop")
        done, figures = rl_warmup.warm_up(self.made["algorithm"], self.made.get("offline"), self.cfg.batch_size,
                                          self.made["processors"][0], left,
                                          stop=lambda: stop is not None and stop.shutdown_event.is_set(), log=say,
                                          copy=not self.residual)
        if figures:
            first = ("error_before", "spread_before", "critic_loss_before")      # as the warm-up began, before a stop
            self.warmed = {**figures, "updates": had + done, "target": target,
                           **({k: self.warmed[k] for k in first if k in self.warmed} if had else {})}
        return done

    def _checked(self):
        """The held-out check after a warm-up (rl_warmup.check), once per run: whether the arm may have the policy. Not when
        a person has stopped it (it only delays the save) or the warm-up isn't finished (it's judged when it is)."""
        stop = self.made.get("stop")
        if stop is not None and stop.shutdown_event.is_set():
            return True
        if self.residual:
            return self._residual_checked()
        finished = self.warmed.get("updates", 0) >= self.warmed.get("target", 0)
        if "check" not in self.warmed and self.warmed.get("updates") and finished:
            heldout = rl_prior.heldout_root(self.cfg.dataset.root)
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            demos = None
            if (heldout / "meta" / "info.json").exists():
                demos = LeRobotDataset(f"{self.cfg.dataset.repo_id}_heldout", root=heldout)
            if demos is None or demos.num_episodes == 0:
                say(f"no held-out demos ({heldout}): the policy goes to the arm unchecked. rl_prior.py builds them")
                return True
            figures = rl_warmup.check(self.made["policy"].actor, self.made["processors"][0], demos,
                                      self.cfg.policy.device)
            self.warmed = {**self.warmed, "check": figures}
            say(f"check on {figures['demos']} held-out demos: replayed, it comes down to the demo's closing depth on "
                f"{figures['reached'] * 100:.0f}% (needs {rl_warmup.PASS['reached'] * 100:.0f}%), and heads the demo's way "
                f"{figures['direction']:.2f} (needs {rl_warmup.PASS['direction']:.2f}): "
                + ("PASSED" if figures["passed"] else "FAILED"))
        figures = self.warmed.get("check")
        if figures is None or figures["passed"]:
            return True
        if self.skip_check:
            say("--skip-check: the arm gets a policy that failed its check. Keep a hand on A and Esc")
            return True
        self.check_failed = True
        say("the policy failed its check, so the arm gets nothing: it saves and stops. --skip-check sends it anyway "
            "(a longer --warmup did worse on the v4 data: docs/usage.md)")
        return False

    def _residual_checked(self):
        """The correction policy's check as it starts: the arm trains it only if it's safe (or --skip-check); the zero start
        is, though it can't pass a check-in until it corrects the right way. No held-out
        attempts, or a check that breaks, is a fail: a policy unchecked could be anything once trained."""
        try:
            result = self.residual_check()
        except Exception as error:
            say(f"the correction policy's check failed to run ({error!r})")
            result = self._unchecked(repr(error))
        if result["safe"]:
            return True
        if self.skip_check:
            say("--skip-check: the arm gets a correction policy that failed its check. Keep a hand on Esc")
            return True
        self.check_failed = True
        say("the correction policy failed its check, so the arm gets nothing: it saves and stops. --skip-check sends it anyway")
        return False

    def residual_check(self):
        """rl_residual_check.check on the held-out attempts, said and written to the run folder for the arm's check-in.
        Without held-out attempts, a fail saying so."""
        self.last_check = time.time()            # first: held-out data that can't be read isn't retried every update
        if self.heldout is None:
            root = rl_prior.heldout_root(self.cfg.dataset.root)
            if not (root / "meta" / "info.json").exists():
                say(f"no held-out attempts ({root}): the correction policy can't be checked, which counts as a fail. "
                    "rl_residual_prior.py builds them")
                self.heldout = False
            else:
                from lerobot.datasets.lerobot_dataset import LeRobotDataset
                self.heldout = (rl_residual_check.loaded(LeRobotDataset(f"{self.cfg.dataset.repo_id}_heldout", root=root)),
                                rl_residual_check.read_spots(root))
        if not self.heldout:
            return self._unchecked("no held-out attempts")
        dataset, spots = self.heldout
        result = rl_residual_check.check(self.made["policy"].actor, self.made["processors"][0], dataset,
                                         self.cfg.policy.device, spots)
        algorithm = self.made.get("algorithm")
        result = {**result, "step": getattr(algorithm, "optimization_step", 0), "time": datetime.now().isoformat(timespec="seconds")}
        rl_residual_check.record(self.cfg.output_dir, result)
        say(rl_residual_check.describe(result))
        return result

    def _unchecked(self, why):
        """A failed check's record, for when it couldn't be made: the check-in mustn't go by an older pass."""
        result = {"safe": False, "passed": False, "error": why, "time": datetime.now().isoformat(timespec="seconds")}
        rl_residual_check.record(self.cfg.output_dir, result)
        return result

    def _buffers(self, kwargs):
        """process_transitions' arguments, the buffers leaving out a person's steps past the limit (a correction policy's)."""
        if not self.residual:
            return kwargs
        out = dict(kwargs)
        for name in ("replay_buffer", "offline_replay_buffer"):
            buffer = kwargs.get(name)
            if buffer is not None:
                if name not in self.without_beyond or self.without_beyond[name].buffer is not buffer:
                    self.without_beyond[name] = rl_residual_check.WithoutBeyond(buffer)
                out[name] = self.without_beyond[name]
        dropped = self.without_beyond.get("replay_buffer")
        if dropped is not None and dropped.dropped != self.said_dropped:
            self.said_dropped = dropped.dropped
            say(f"{dropped.dropped} of a person's steps past the correction's limit left out so far")
        return out

    def check_memory(self):
        """Save and stop before the memory limit: past it the kernel stops the learner with nothing saved."""
        if self.memory_stop or time.time() - self.checked_memory < MEMORY_CHECK_S:
            return
        self.checked_memory = time.time()
        if self.guard.full():
            self.memory_stop = True
            say(f"MEMORY NEARLY FULL ({self.guard.used() / 1e9:.1f} of {self.guard.limit / 1e9:.1f}GB): saving and stopping. "
                "Stop rl_train.py; started again with more --memory-gb it carries on")
            self.made["stop"].shutdown_event.set()

    def take_the_rest(self, process_transitions, process_messages, transitions, messages):
        """Put what the arm sent that the training loop hasn't taken into the buffers. LeRobot stops reading the moment it's
        asked to stop, so attempts that arrived during a save would be left in the queue."""
        if not self.ready:
            return
        time.sleep(DRAIN_SETTLE_S)
        never = threading.Event()
        try:
            process_transitions(**self._buffers(dict(
                transition_queue=transitions, replay_buffer=self.made["replay_buffer"],
                offline_replay_buffer=self.made.get("offline"), dataset_repo_id=self.cfg.dataset.repo_id,
                shutdown_event=never)))
            self.last_message = process_messages(interaction_message_queue=messages, interaction_step_shift=self.shift,
                                                 wandb_logger=None, shutdown_event=never) or self.last_message
        except Exception as error:
            say(f"couldn't take in the last of what the arm sent ({error!r})")

    def _check_back(self, what, module, folder):
        back, of = restored(module, folder)
        if back != of or not of:
            raise RuntimeError(f"only {back} of the saved {what}' {of} tensors were read back: not carrying on "
                               "(--fresh starts over)")
        say(f"the saved {what} came back ({back} of {of} tensors)")

    def _where(self):
        """What a save would hold: it changes with every training update and every step from the arm."""
        replay = self.made["replay_buffer"]
        return self.made["algorithm"].optimization_step, len(replay), replay.position

    def save_if_due(self, **kwargs):
        """What the training loop calls every SAVE_CHECK_STEPS updates. A correction policy is checked again every
        rl_residual_check.CHECK_MINUTES, the arm's check-in going by the newest."""
        if self.residual and time.time() - self.last_check >= rl_residual_check.CHECK_MINUTES * 60:
            try:
                self.residual_check()
            except Exception as error:          # it mustn't stop the training; the check-in mustn't go by an older pass
                say(f"the correction policy's check failed to run ({error!r})")
                self._unchecked(repr(error))
        if time.time() - self.last_save >= self.save_minutes * 60:
            self.save(**kwargs)

    def save(self, **kwargs):
        """LeRobot's save_training_checkpoint (its arguments), keeping the last save until this one has finished."""
        from lerobot.common.train_utils import get_step_checkpoint_dir
        # the loop passes a message only if one came in that very update: the step count would be saved as 0
        kwargs = {**kwargs, "interaction_message": self.last_message or {"Interaction step": self.shift}}
        run, step = Path(kwargs["cfg"].output_dir), kwargs["optimization_step"]
        offline = kwargs.get("offline_replay_buffer")
        arm_steps, demo_steps = len(kwargs["replay_buffer"]), 0 if offline is None else len(offline)
        checkpoint = get_step_checkpoint_dir(run, kwargs["online_steps"], step).name
        say(f"saving: {step} training updates, {arm_steps} arm steps")
        started = time.time()
        replay = kwargs["replay_buffer"]

        def write():
            if len(replay):
                return self.original_save(**kwargs)
            # nothing from the arm yet (a warm-up): LeRobot refuses to write an empty buffer, and a resume starts it empty
            replay.to_lerobot_dataset = lambda *args, **kw: None
            try:
                return self.original_save(**kwargs)
            finally:
                del replay.to_lerobot_dataset

        protected_save(run, checkpoint, write, {"step": step, "arm_steps": arm_steps, "demo_steps": demo_steps,
                                                "warmup": self.warmed, "config": self.config})
        self.on_disk = (step, arm_steps, kwargs["replay_buffer"].position)
        self.last_save = time.time()
        say(f"saved in {self.last_save - started:.0f}s")

    def save_on_exit(self):
        """What LeRobot doesn't do: save when it has stopped. Returns False only if there was something to save and it
        couldn't be."""
        if not self.ready:
            say("it stopped before it was ready: nothing new to save")
            return True
        replay = self.made["replay_buffer"]
        if self._where() == self.on_disk:
            say("nothing new since the last save")
            return True
        cfg, algorithm = self.cfg, self.made["algorithm"]
        preprocessor, postprocessor = self.made["processors"]
        try:
            self.save(cfg=cfg, optimization_step=algorithm.optimization_step, online_steps=cfg.policy.online_steps,
                      interaction_message=None, policy=self.made["policy"], optimizers=algorithm.get_optimizers(),
                      replay_buffer=replay, algorithm=algorithm, offline_replay_buffer=self.made.get("offline"),
                      dataset_repo_id=cfg.dataset.repo_id, fps=cfg.env.fps, preprocessor=preprocessor,
                      postprocessor=postprocessor)
        except Exception as error:      # said plainly: what's on disk is still the save before
            say(f"SAVING FAILED ({error!r}). The save before this one is untouched")
            return False
        return True

    def asked_to_stop(self):
        """Whether a person stopped it, rather than the training loop failing (LeRobot logs that and returns as if done)."""
        stop = self.made.get("stop")
        return self.memory_stop or (stop is not None and stop.counter > 0)

    def exit_code(self, saved_it):
        if self.check_failed:
            return 2
        return 0 if self.ready and saved_it and self.asked_to_stop() else 1


def main(config_path, fresh=False, save_minutes=SAVE_MINUTES, warmup=rl_warmup.WARMUP_UPDATES,
         memory_gb=rl_memory.MEMORY_GB, skip_check=False):
    """Run LeRobot's learner on the config rl_prior.py wrote, resuming its last save if it has one. Returns an exit code."""
    config_path = Path(config_path).resolve()
    settings = json.loads(config_path.read_text())
    run = Path(settings["output_dir"])
    try:
        before = None if fresh else read_saved(run)
    except SystemExit:
        before = None
    run.parent.mkdir(parents=True, exist_ok=True)     # the lock file goes beside the run folder
    if not os.environ.get(rl_memory.SCOPE_ENV):       # a learner already running says so, not that memory is short
        only_one(config_path, settings).close()
    rl_memory.run_capped(rl_memory.steps_at_start(settings, before), memory_gb, say)      # returns once under a limit
    lock = only_one(config_path, settings)
    saved = prepare(run, fresh)
    if saved and (changed := differences(saved.get("config") or settings, settings)):
        raise SystemExit(f"{config_path.name} has changed since this run began ({', '.join(changed[:5])}), and a resumed run "
                         "goes by the settings it began with: put the config back, or start over with --fresh")
    Stop.log = str(run.parent / f"{run.name}.after-terminal-closed.log")
    if saved is None:
        say(f"a new run, in {run}")
        argv = [f"--config_path={config_path}"]
    else:
        say(f"resuming {run.name}: loading its saved buffers takes a few minutes")
        argv = [f"--config_path={run / 'checkpoints' / 'last' / 'pretrained_model' / 'train_config.json'}", "--resume=true"]
    import torch
    from lerobot.rl import learner
    torch.set_num_threads(TORCH_THREADS)
    state = Run(saved, save_minutes, settings, warmup, skip_check)
    state.wrap(learner)
    sys.argv = [sys.argv[0], *argv]
    try:
        learner.train_cli()
        saved_it = state.save_on_exit()
    finally:
        lock.close()
    if not (state.asked_to_stop() or state.check_failed):
        say("the learner stopped by itself: look above for the error")
    return state.exit_code(saved_it)
