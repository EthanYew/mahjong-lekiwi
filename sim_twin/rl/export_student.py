"""The sim-trained student as one file the arm's Python can run: TorchScript, no rsl_rl, no Isaac.

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.export_student CHECKPOINT [--out FILE]

Loads the distilled student from a training checkpoint (real_frames.load_student, as agents.StudentDistillationCfg
builds it), scripts rsl_rl's own export of it (`as_jit`: the proprioception's normaliser, the CNN, the MLP and the
Gaussian's mean, so the deterministic action the evaluation scores), and saves it next to the checkpoint as
`<name>.student.pt` unless --out says where. Nothing is simulated: it needs Isaac's venv only for rsl_rl.

Inside the file, beside the network:
- `student.json`: what mahjong/student.py checks before it drives the arm: the picture's size, the proprioception's
  length, the action's step, the checkpoint's name and sha256;
- `probe.npz`: PROBES random inputs and the rsl_rl model's own answers to them. The loader runs the scripted network on
  the same inputs in the arm's torch and refuses to drive if any answer differs by more than PROBE_TOLERANCE.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_twin import spec  # noqa: E402
from sim_twin.rl import kin, real_frames  # noqa: E402

PROBES = 8
PROBE_TOLERANCE = 1e-4      # action units (1 = a full step); float32 on CPU in both envs differs by ~1e-6
FORMAT = 1


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def probe_inputs(seed=0):
    """PROBES pictures (two frames stacked, 0-1) and proprioception rows a student could meet."""
    rng = np.random.default_rng(seed)
    w, h = real_frames.SIZE
    pictures = rng.random((PROBES, 6, h, w), dtype=np.float32)
    proprio = rng.normal(0.0, 1.0, (PROBES, real_frames.PROPRIO)).astype(np.float32)
    return pictures, proprio


def save(scripted, out, name, checkpoint, probes):
    """Write a scripted student with its student.json and probe.npz. probes: (pictures, proprio, the answers)."""
    import torch
    pictures, proprio, answers = probes
    meta = {"format": FORMAT, "name": name, "checkpoint": str(Path(checkpoint).resolve()),
            "checkpoint_sha256": sha256(checkpoint), "picture_wh": list(real_frames.SIZE), "history": 2,
            "proprio": real_frames.PROPRIO, "step": list(kin.STEP), "probe_tolerance": PROBE_TOLERANCE,
            # the table its height input is measured from: None for config's (as the bench), else the plane it trained
            # over (SIMTWIN_POLICY_TABLE=touched when exporting: the student on the touched mat)
            "table_plane": list(spec.TABLE_PLANE) if spec.POLICY_TABLE_SOURCE else None}
    buf = io.BytesIO()
    np.savez(buf, pictures=pictures, proprio=proprio, actions=answers)
    torch.jit.save(scripted, str(out), _extra_files={"student.json": json.dumps(meta, indent=1), "probe.npz": buf.getvalue()})


def export(checkpoint, out=None):
    import torch
    from tensordict import TensorDict

    checkpoint = Path(checkpoint)
    out = Path(out) if out else checkpoint.with_suffix(".student.pt")
    model = real_frames.load_student(checkpoint)
    scripted = torch.jit.script(model.as_jit().eval())
    pictures, proprio = probe_inputs()
    with torch.no_grad():
        own = model(TensorDict({"wrist_rgb": torch.as_tensor(pictures), "proprioception": torch.as_tensor(proprio)},
                               batch_size=[PROBES])).numpy()
        theirs = scripted(torch.as_tensor(proprio), [torch.as_tensor(pictures)]).numpy()
    gap = float(np.abs(own - theirs).max())
    if gap > PROBE_TOLERANCE:
        raise SystemExit(f"the scripted student answers {gap:.2g} away from rsl_rl's: not exported")
    save(scripted, out, checkpoint.stem, checkpoint, (pictures, proprio, own))
    print(f"{out}: {checkpoint.name}, scripted answers within {gap:.1g} of rsl_rl's on {PROBES} probes")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint", type=Path, help="a student training checkpoint (student_state_dict inside)")
    p.add_argument("--out", type=Path, default=None, help="where to write it (default: next to the checkpoint)")
    args = p.parse_args(argv)
    export(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
