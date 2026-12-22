"""The sim-trained student (docs/sim_rl_pickup.md) driving the arm through policy.run, in ACT's place.

policy.run runs it as it runs ACT: the same hover, the wrist camera's lost / torn / blank stops (a blank picture sends the
arm nothing), the table floor, the joint limits, the stop once the tile is held and lifted, Esc, marks and the gamepad's
takeover. What differs is how a step becomes a command, which is the sim's (sim_twin/rl/mdp.py ServoJointAction):
- ACT predicts each command as an offset from the hover; the student moves its previous command by its action (each of
  -1..1, times its export's step: kin.STEP_FAST's 4.5 deg a joint, or STEP_DEMO's 0.5-1.5 at the demo pace; 10 points
  the gripper), inside kin.COMMAND_LIMITS. So it is asked for the
  command itself (`next_command`), and its "previous command" is what the arm was last sent: the one the table floor held
  back, if it did, as the sim's is.
- At the first step the previous command is the reading (the gripper: its commanded hover opening), as the sim's reset.
  It breaks motion.md's "never start from the measured pose" on purpose: under the servo fit the sim and the arm share it
  moves the lift ~0.4 deg, where the hover's command would be inputs it never trained on (motion.md has the exception).
- The hover it measures from is the readings there, with the gripper at its commanded opening (mdp.py's anchor).
- Its picture is the wrist frame shrunk to 128 x 96 (cv2 INTER_AREA, RGB, 0-1) beside the frame before it, oldest
  first, and the first frame twice (the sim's history of 2 after a reset; sim_twin/rl/real_frames.py builds it the same
  way). A frame the loop skips (a failed read, a blank one) isn't the frame before.
- Its other inputs are sim_twin.rl.kin.joint_inputs (the one function the sim builds them with) and its last action,
  clipped as the sim's wrapper clips it.

It was trained from v13's hover (45 mm offset, 40 mm clearance, gripper 20.6), so it hovers there; a student trained at
the demo pace from the fwd demos' opening (export's hover_gripper, 27.2).

The network is a TorchScript export (`sim_twin/rl/export_student.py`, run once in Isaac's venv), so the arm's python needs
neither rsl_rl nor Isaac. Loading it reruns the exporter's probes in this torch and refuses a file whose answers moved.
"""
import io
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config, kinematics

FORMAT = 1
TRAINED_HOVER_POLICY = "pickup_mat_cl_v13"     # the sim's hover is this policy's (sim_twin/rl/mdp.py HOVER_GRIPPER)
EXPORT = "~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.export_student CHECKPOINT"


def _kin():
    from sim_twin.rl import kin      # torch and mahjong only: no Isaac
    return kin


def load(path):
    """(scripted network, its student.json) from an export, after checking it against this torch. Raises SystemExit
    with what to do on a file that isn't one."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise SystemExit(f"--student {path}: no such file")
    extra = {"student.json": "", "probe.npz": ""}
    try:
        net = torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
    except RuntimeError:
        raise SystemExit(f"--student {path}: not an exported student. A training checkpoint is exported once with\n"
                         f"  {EXPORT}") from None
    if not extra["student.json"]:
        raise SystemExit(f"--student {path}: no student.json inside: export it with {EXPORT}")
    meta = json.loads(extra["student.json"])
    kin = _kin()
    wanted = {"format": FORMAT, "history": 2}
    for key, value in wanted.items():
        if meta.get(key) != value:
            raise SystemExit(f"--student {path}: {key} is {meta.get(key)}, this code runs {value}")
    # its step is the pace it trained at (sim_twin/spec.py SIMTWIN_PACE): one the twin trains at, or it's refused
    paces = {tuple(float(x) for x in v): k for k, v in kin.PACES.items()}
    step = tuple(float(x) for x in meta.get("step") or ())
    if step not in paces or meta.get("pace") != paces[step]:
        raise SystemExit(f"--student {path}: step {list(step)} at pace {meta.get('pace')}: not a pace the twin trains at "
                         f"({', '.join(str(k) for k in kin.PACES)})")
    probe = np.load(io.BytesIO(extra["probe.npz"]))
    net.eval()
    with torch.no_grad():
        answers = net(torch.as_tensor(probe["proprio"]), [torch.as_tensor(probe["pictures"])]).numpy()
    gap = float(np.abs(answers - probe["actions"]).max())
    if gap > meta["probe_tolerance"]:
        raise SystemExit(f"--student {path}: answers {gap:.2g} away from the ones it was exported with: not run")
    return net, meta


def picture(frame_bgr, size):
    """A wrist frame as the student's picture: size (w, h), RGB, float 0-1, channel first."""
    small = cv2.resize(frame_bgr, tuple(size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB).transpose(2, 0, 1), dtype=np.float32) / 255.0


class Student:
    kind = "student"

    def __init__(self, path, policy_id=None):
        from .policy import limit_threads, spec
        limit_threads()
        self.net, self.meta = load(path)
        self.id = policy_id or f"student_{self.meta['name']}"
        hover = dict(spec(TRAINED_HOVER_POLICY)[1]["hover"])
        if self.meta.get("hover_gripper") is not None:      # the opening it trained from (the demo pace: the fwd demos')
            hover["gripper"] = float(self.meta["hover_gripper"])
        self.spec = {"repo": str(Path(path).expanduser().resolve()), "kind": self.kind,
                     "checkpoint_sha256": self.meta["checkpoint_sha256"], "hover": hover}
        kin = _kin()
        self.step_size = np.asarray(self.meta["step"], dtype=np.float32)
        self.lo = np.array([kin.COMMAND_LIMITS[j][0] for j in config.JOINTS], dtype=np.float32)
        self.hi = np.array([kin.COMMAND_LIMITS[j][1] for j in config.JOINTS], dtype=np.float32)
        self.actions = []
        self.reset()

    @property
    def hover(self):
        return self.spec["hover"]

    def table_z(self, x, y):
        """The table under base (x, y) it trained over: config's, or the export's plane held to its region."""
        plane = self.meta.get("table_plane")
        if not plane:
            return config.table_z(x, y)
        return plane[0] + plane[1] * x + plane[2] * y       # the floor follows the plane as the twin's does, unclamped

    def tip_clearance(self, q):
        """The tip's height over the grasp point on the table it trained over: config's (kinematics.tip_clearance), or
        the export's table_plane (a student trained on the touched mat, sim_twin/assets/touched_table.json)."""
        plane = self.meta.get("table_plane")
        if not plane:
            return kinematics.tip_clearance(q)
        x, y, z = kinematics.pincer_tip(q)
        region = self.meta.get("table_region_m")
        if region:             # past where it was measured (and trained) the plane is extrapolated: held at its edge
            cx, cy = float(np.clip(x, *region["x"])), float(np.clip(y, *region["y"]))
            if (cx, cy) != (x, y) and not getattr(self, "_warned_region", False):
                print(f"  student: the tip at ({x:.3f}, {y:.3f}) is past the touched mat's region: its height there "
                      "is the region's edge's, untested")
                self._warned_region = True
            x, y = cx, cy
        return float(z - (plane[0] + plane[1] * x + plane[2] * y) - config.GRASP_POINT_ABOVE_TABLE_M)

    def reset(self):
        self.anchor = self.previous = None
        self.last_action = np.zeros(len(config.JOINTS), dtype=np.float32)

    def inputs(self, frame, state, command_before):
        """(proprioception 1 x 25, picture 1 x 6 x H x W) for one step. state, command_before: config.JOINTS order."""
        now = picture(frame, self.meta["picture_wh"])
        pictures = np.concatenate([self.previous if self.previous is not None else now, now])[None]
        self.previous = now
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
        clearance = self.tip_clearance(dict(zip(config.JOINTS, state.tolist(), strict=True)))
        joints = _kin().joint_inputs(t(state)[None], t(self.anchor)[None], t(command_before)[None], t([clearance]))
        proprio = torch.cat([joints, t(self.last_action)[None]], -1)
        return proprio, torch.as_tensor(pictures)

    @torch.no_grad()
    def next_command(self, frame, state, anchor_vec, limits, last_safe):
        """One step: (absolute command within the joint limits and above the table floor, whether the floor held it
        back). last_safe: the command the arm was last sent (policy.run's), the student's previous command after the
        first step."""
        from .policy import tip_floor
        sent = np.array([last_safe[j] for j in config.JOINTS], dtype=np.float32)
        if self.anchor is None:         # the sim's reset: from the readings, the gripper at its commanded opening
            self.anchor = np.append(np.asarray(anchor_vec, dtype=np.float32)[:-1], sent[-1])
            before = np.append(np.asarray(state, dtype=np.float32)[:-1], sent[-1])
        else:
            before = sent
        proprio, pictures = self.inputs(frame, np.asarray(state, dtype=np.float32), before)
        action = np.clip(self.net(proprio, [pictures])[0].numpy(), -1.0, 1.0)
        self.last_action = action.astype(np.float32)
        self.actions.append(self.last_action)
        target = np.clip(before + action * self.step_size, self.lo, self.hi)
        command = {j: float(np.clip(target[i], *limits[j])) for i, j in enumerate(config.JOINTS)}
        return tip_floor(command, last_safe, self.table_z if self.meta.get("table_plane") else None)

    def step(self, frame_bgr, state_delta):
        raise NotImplementedError("the student commands from its last command, not the hover: policy.run asks next_command")

    def run(self, arm, camera, trace_dir, **kwargs):
        from .policy import run
        self.actions = []           # every step's action, clipped (policy.run resets the student at its start and end)
        summary = run(self, arm, camera, trace_dir, **kwargs)
        # the actions behind act_trace's commands (a takeover's rows have none), and which student gave them
        np.savez(Path(trace_dir) / "student_trace.npz", action=np.array(self.actions, dtype=np.float32).reshape(-1, 6))
        (Path(trace_dir) / "student.json").write_text(json.dumps({**self.meta, "id": self.id, "file": self.spec["repo"]}, indent=1) + "\n")
        return summary
