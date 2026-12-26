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


def save(scripted, out, name, checkpoint, probes, table=None):
    """Write a scripted student with its student.json and probe.npz. probes: (pictures, proprio, the answers).
    table: None (config's, as the bench) or "touched" (trained measuring its height from the touched mat)."""
    import torch
    pictures, proprio, answers = probes
    meta = {"format": FORMAT, "name": name, "checkpoint": str(Path(checkpoint).resolve()),
            "checkpoint_sha256": sha256(checkpoint), "picture_wh": list(real_frames.SIZE), "history": 2,
            "proprio": real_frames.PROPRIO, "step": list(kin.STEP), "probe_tolerance": PROBE_TOLERANCE,
            # the pace it trained at (sim_twin/spec.py SIMTWIN_PACE) and the hover opening it starts from
            "pace": spec.PACE, "hover_gripper": kin.HOVER_GRIPPER,
            # the table its height input is measured from: None for config's (as the bench), else the plane it trained
            # over and where that plane was measured (mahjong/student.py keeps to it)
            "table_plane": spec.touched_readings_plane() if table == "touched" else None,
            "table_region_m": _touched_region() if table == "touched" else None}
    buf = io.BytesIO()
    np.savez(buf, pictures=pictures, proprio=proprio, actions=answers)
    torch.jit.save(scripted, str(out), _extra_files={"student.json": json.dumps(meta, indent=1), "probe.npz": buf.getvalue()})


def _touched_region():
    """Where the touched plane was measured, widened as training's targets are (hover_pool.TOUCHED_MARGIN_M)."""
    region = json.loads(spec.TOUCHED_TABLE.read_text())["region_base_m"]
    m = 0.020
    return {"x": [region["x"][0] - m, region["x"][1] + m], "y": [region["y"][0] - m, region["y"][1] + m]}


def training_run(checkpoint):
    """train.py's run.json above the checkpoint, or None (an averaged or edited checkpoint outside a run)."""
    for d in Path(checkpoint).resolve().parents:
        if (d / "run.json").exists():
            run = json.loads((d / "run.json").read_text())
            if "stage" in run:                 # train.py's, not the trainer's own run.json in its log folder
                return run
    return None


def trained_table(checkpoint):
    """The policy table the checkpoint's training run recorded (None or "touched"), or "unknown" without a run.json."""
    run = training_run(checkpoint)
    return "unknown" if run is None else run.get("policy_table")


def check_pace(checkpoint, pace=None):
    """Refuse an export at another pace or step than the checkpoint trained at: its actions are shares of the step, so the
    arm would move another distance for each. pace: "none" or "demo", for a checkpoint with no run.json above it (an
    averaged or edited one), which must say."""
    run, now = training_run(checkpoint), spec.PACE or "none"
    if run is None and pace is None:
        raise SystemExit(f"{checkpoint}: no training run's run.json above it, so say the pace it trained at: --pace none "
                         "(every student before the demo pace) or --pace demo")
    trained = (run.get("pace") or "none") if run is not None else pace
    if pace is not None and pace != trained:
        raise SystemExit(f"{checkpoint} trained at pace {trained}, not --pace {pace}")
    if trained != now:
        raise SystemExit(f"{checkpoint} trained at SIMTWIN_PACE={'(unset)' if trained == 'none' else trained}, this export "
                         f"runs at {spec.PACE or '(unset)'}: set SIMTWIN_PACE as it trained")
    if run is not None and trained == "demo" and run.get("step") != list(kin.STEP):
        raise SystemExit(f"{checkpoint} trained at step {run.get('step') or 'unrecorded'}, the demo pace's is now "
                         f"{list(kin.STEP)}: export it from the commit in its run.json ({run.get('commit')})")


def export(checkpoint, out=None, table=None, pace=None):
    checkpoint = Path(checkpoint)
    trained = trained_table(checkpoint)
    if trained != "unknown" and trained != table:
        raise SystemExit(f"{checkpoint} trained with its table {trained or 'config'}'s, not --table {table or 'config'}")
    check_pace(checkpoint, pace)
    import torch
    from tensordict import TensorDict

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
    save(scripted, out, checkpoint.stem, checkpoint, (pictures, proprio, own), table)
    print(f"{out}: {checkpoint.name}, scripted answers within {gap:.1g} of rsl_rl's on {PROBES} probes")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("checkpoint", type=Path, help="a student training checkpoint (student_state_dict inside)")
    p.add_argument("--out", type=Path, default=None, help="where to write it (default: next to the checkpoint)")
    p.add_argument("--table", choices=("config", "touched"), required=True,
                   help="the table the student measures its height from, as it trained: config's (the bench's) or the "
                        "touched mat (SIMTWIN_POLICY_TABLE=touched); refused if its run.json says otherwise")
    p.add_argument("--pace", choices=("none", "demo"),
                   help="the pace it trained at, needed for a checkpoint outside its training run (an averaged one): none "
                        "(SIMTWIN_PACE unset) or demo; refused if its run.json says otherwise")
    args = p.parse_args(argv)
    export(args.checkpoint, args.out, None if args.table == "config" else "touched", args.pace)


if __name__ == "__main__":
    main()
