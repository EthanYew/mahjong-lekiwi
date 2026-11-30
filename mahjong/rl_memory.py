"""The learner's memory: what it needs, a limit it runs under, and a loader that doesn't hold the data twice.

On 2026-11-30 the learner, still loading the starting data, and another Python program took this machine's 30GB and its
swap, and Ubuntu's out-of-memory guard (systemd-oomd) killed the desktop to free them. Run alone under a limit, LeRobot's
learner held 13.6GB from the moment it was ready: its loader builds every step of the dataset as a list of transitions,
each image decoded twice (as a step and as the step before it), before copying them into the buffer, and that memory isn't
given back. So:
- `StreamingReplayBuffer` loads a dataset one step at a time, each image decoded once;
- `run_capped` restarts the learner under a memory limit of its own (a systemd scope, no swap): if it goes over, the kernel
  stops the learner and nothing else. It refuses to start without the room the learner needs;
- `Guard` watches the learner against that limit, so it can save and stop before reaching it.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import rl_obs

SCOPE_ENV = "RL_LEARNER_MEMORY_GB"      # set in the restarted learner: the limit it runs under
MEMORY_GB = 20.0                         # the limit asked for; less if there isn't that much free
DESKTOP_GB = 3.0                         # left free for everything else
BASE_GB = 4.0                            # the learner with nothing loaded: Python, torch, CUDA, the networks (measured below)
# One step in a buffer: the image as floats, the state, the action, reward and done
STEP_BYTES = 4 * (3 * rl_obs.IMAGE_SIZE ** 2 + len(rl_obs.STATE) + 8) + 16
GUARD_FRACTION = 0.9                     # of the limit: save and stop here


GIB = 2 ** 30                            # every GB here is a GiB, as systemd's MemoryMax=...M reads it


def need_gb(steps):
    """What the learner needs holding `steps` buffer steps, GB."""
    return BASE_GB + 1.1 * steps * STEP_BYTES / GIB


def available_gb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024 / GIB
    return 0.0


def biggest(n=5):
    """The programs holding the most memory: [(GB, pid, command)]."""
    found = []
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(line.split(":", 1) for line in status.read_text().splitlines() if ":" in line)
            rss = int(fields.get("VmRSS", "0 kB").split()[0]) * 1024 / GIB
            command = (status.parent / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except (OSError, ValueError):
            continue
        found.append((rss, int(status.parent.name), command[:100] or fields.get("Name", "").strip()))
    return sorted(found, reverse=True)[:n]


def steps_at_start(settings, saved):
    """The buffer steps the learner loads as it starts: the starting data, or what the run saved."""
    if saved:
        return saved.get("demo_steps", 0) + saved.get("arm_steps", 0)
    import json
    info = Path(settings["dataset"]["root"]) / "meta" / "info.json"
    return json.loads(info.read_text())["total_frames"] if info.exists() else 0


def limit_for(start_steps, memory_gb=MEMORY_GB, free_gb=None):
    """(the limit to run under, GB, or None, why not). It must hold what's loaded at the start, with room for the arm's."""
    free_gb = available_gb() if free_gb is None else free_gb
    need = need_gb(start_steps)
    limit = min(memory_gb, free_gb - DESKTOP_GB)
    if limit < need:
        if memory_gb <= free_gb - DESKTOP_GB:
            return None, (f"the learner needs about {need:.0f}GB to start ({start_steps} steps to load), over "
                          f"--memory-gb {memory_gb:g}")
        return None, (f"the learner needs about {need:.0f}GB to start ({start_steps} steps to load), and only "
                      f"{max(free_gb, 0):.0f}GB of memory is free, {DESKTOP_GB:.0f}GB of which is kept for everything else")
    return limit, None


def can_limit():
    """Whether systemd will run a scope for this user: over SSH without a user session, in a container, it won't."""
    if not shutil.which("systemd-run"):
        return False
    try:
        return subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "true"], capture_output=True,
                              timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run_capped(start_steps, memory_gb=MEMORY_GB, log=print):
    """Start this program again under a memory limit: returns only if it's already under one, or if systemd-run is missing
    (then it says so and carries on without). Refuses, listing the biggest programs, when there isn't room."""
    if os.environ.get(SCOPE_ENV):
        return
    if not can_limit():
        log("WARNING: systemd can't run it under a memory limit here, so it runs without one: if memory runs out, the "
            "desktop can go with it")
        return
    limit, why = limit_for(start_steps, memory_gb)
    if limit is None:
        raise SystemExit(f"{why}. Biggest programs now:\n" + "\n".join(f"  {gb:5.1f}GB  {pid}  {command}"
                                                                    for gb, pid, command in biggest()))
    log(f"running under a {limit:.0f}GB memory limit: past it only the learner stops, never the desktop")
    os.environ[SCOPE_ENV] = f"{limit:.1f}"
    os.execvp("systemd-run", ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={int(limit * 1024)}M",
                              "-p", "MemorySwapMax=0", "--", sys.executable, *sys.argv])


def own_cgroup():
    try:
        line = next(l for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0::"))
    except (OSError, StopIteration):
        return None
    return Path("/sys/fs/cgroup") / line[3:].lstrip("/")


class Guard:
    """The learner's memory against its limit: memory the kernel can't drop (anon), not the files it has read."""

    def __init__(self, folder=None):
        folder = folder if folder is not None else own_cgroup()
        self.folder = None
        try:
            limit = (folder / "memory.max").read_text().strip() if folder else "max"
            self.limit = None if limit == "max" else int(limit)
            self.folder = folder if self.limit else None
        except OSError:
            self.limit = None

    def used(self):
        """Bytes, or None without a limit to measure against."""
        if self.folder is None:
            return None
        for line in (self.folder / "memory.stat").read_text().splitlines():
            if line.startswith("anon "):
                return int(line.split()[1])
        return None

    def full(self):
        used = self.used()
        return used is not None and used >= GUARD_FRACTION * self.limit


def _replay_buffer():
    from lerobot.rl.buffer import ReplayBuffer
    from lerobot.utils.constants import ACTION, DONE, REWARD

    class StreamingReplayBuffer(ReplayBuffer):
        """LeRobot's ReplayBuffer, loading a dataset a step at a time: the same transitions, in the same order."""

        @classmethod
        def from_lerobot_dataset(cls, lerobot_dataset, device="cuda:0", state_keys=None, capacity=None,
                                 image_augmentation_function=None, use_drq=True, storage_device="cpu",
                                 optimize_memory=False):
            if state_keys is None:
                raise ValueError("State keys must be provided when converting LeRobotDataset to Transitions.")
            n = len(lerobot_dataset)
            capacity = n if capacity is None else capacity
            if capacity < n:
                raise ValueError("The capacity of the ReplayBuffer must be greater than or equal to the length of the "
                                 "LeRobotDataset.")
            buffer = cls(capacity=capacity, device=device, state_keys=state_keys,
                         image_augmentation_function=image_augmentation_function, use_drq=use_drq,
                         storage_device=storage_device, optimize_memory=optimize_memory)
            if not n:
                return buffer
            episodes = [int(e) for e in lerobot_dataset.hf_dataset["episode_index"]]

            def state_of(item):
                return {k: item[k].unsqueeze(0) for k in state_keys}

            current = lerobot_dataset[0]
            has_done = DONE in current
            extras = [k for k in current if k.startswith("complementary_info.")]
            for i in range(n):
                following = lerobot_dataset[i + 1] if i + 1 < n else None
                if has_done:
                    done = bool(current[DONE].item())
                else:
                    done = following is None or episodes[i + 1] != episodes[i]
                state = state_of(current)
                after = state_of(following) if not done and following is not None and episodes[i + 1] == episodes[i] \
                    else state
                info = {k[len("complementary_info."):]: current[k].unsqueeze(0) if hasattr(current[k], "unsqueeze")
                        else current[k] for k in extras} or None
                action = current[ACTION].unsqueeze(0)
                if i == 0:
                    buffer._initialize_storage(state={k: v.to(device) for k, v in state.items()}, action=action.to(device),
                                               complementary_info=None if info is None else
                                               {k: v.to(device) for k, v in info.items()})
                buffer.add(state={k: v.to(storage_device) for k, v in state.items()}, action=action.to(storage_device),
                           reward=float(current[REWARD].item()),
                           next_state={k: v.to(storage_device) for k, v in after.items()}, done=done, truncated=False,
                           complementary_info=info)
                current = following
            return buffer

    return StreamingReplayBuffer
