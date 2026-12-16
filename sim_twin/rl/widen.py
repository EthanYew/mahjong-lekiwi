"""Change a trained policy's inputs or learning rate without starting over.

    python -m sim_twin.rl.widen IN.pt OUT.pt --at 18 [--count 1]
    python -m sim_twin.rl.widen IN.pt OUT.pt --shift-at 18 --by 0.1
    python -m sim_twin.rl.widen IN.pt OUT.pt --learning-rate 1e-4
    python -m sim_twin.rl.widen STUDENT.pt OUT.pt --teacher TEACHER.pt
    python -m sim_twin.rl.widen STUDENT.pt OUT.pt --average-with A.pt B.pt ...

`--at`: inserts `count` zero-weighted inputs at index `at` into the actor's and the critic's first layer, their
observation normalisers (mean 0, variance 1) and the optimiser's moments. The widened networks act exactly as before
until training gives the new inputs weight. Both groups start with the policy's observation, so the index is the same
in each.

`--shift-at`: the actor acts as if input `shift_at` read `by` more (in observation units), folded into its first
layer's bias; the critic is unchanged. Used to start training again from a policy that stopped short of where its
reward pays most (sim_twin/rl/README.md). In a student's checkpoint the student is shifted, its teacher left as it was:
its first layer takes the joint inputs, in the teacher's order, ahead of the picture's. Input 18 is the tip's height
(/0.05 m); a student also goes by the picture and follows only about 0.4 of a shift (0.012, 0.6 mm, had it close 0.25 mm
lower), so measure what it does.

`--learning-rate`: the rate a run resumed from OUT trains at. rsl_rl restores the optimiser's state on --checkpoint,
its rate with it, so the agent settings' learning_rate doesn't reach a resumed run. Used for the student's last,
slower stage (sim_twin/rl/README.md). Teacher or student.

`--teacher`: the student keeps its weights and optimiser and learns from TEACHER's actor from then on (rsl_rl loads a
student checkpoint's own teacher on resume). Used to carry a trained student over to a retrained teacher.

`--average-with`: the student's weights averaged, input by input, with the other checkpoints' (its normaliser's
statistics too, so its std isn't exactly the root of the averaged variance: the evaluated student was made
so); everything else is IN's. Checkpoints of one run late in its slowest stage swing a few points in the
close band from one to the next; their average held steadier (sim_twin/rl/README.md). Runs in either env (torch only).
"""
import argparse

import torch


def _insert(t, at, count, dim, value=0.0):
    shape = list(t.shape)
    shape[dim] = count
    return torch.cat([t.narrow(dim, 0, at), torch.full(shape, value, dtype=t.dtype, device=t.device),
                      t.narrow(dim, at, t.shape[dim] - at)], dim)


def widen(checkpoint: dict, at: int, count: int = 1) -> dict:
    out = dict(checkpoint)
    first = {}
    for net in ("actor_state_dict", "critic_state_dict"):
        sd = dict(checkpoint[net])
        first[net] = sd["mlp.0.weight"]
        sd["mlp.0.weight"] = _insert(sd["mlp.0.weight"], at, count, 1)
        sd["obs_normalizer._mean"] = _insert(sd["obs_normalizer._mean"], at, count, 1, 0.0)
        sd["obs_normalizer._var"] = _insert(sd["obs_normalizer._var"], at, count, 1, 1.0)
        sd["obs_normalizer._std"] = _insert(sd["obs_normalizer._std"], at, count, 1, 1.0)
        out[net] = sd
    opt = checkpoint.get("optimizer_state_dict")
    if opt is not None:
        state = {}
        for i, s in opt["state"].items():
            s = dict(s)
            # the first layers' moments are the ones shaped like them (the optimiser holds the actor's, then the critic's)
            if any(s["exp_avg"].shape == w.shape for w in first.values()):
                for k in ("exp_avg", "exp_avg_sq"):
                    s[k] = _insert(s[k], at, count, 1)
            state[i] = s
        out["optimizer_state_dict"] = {**opt, "state": state}
    return out


NORMALIZER_EPS = 1e-2       # rsl_rl's EmpiricalNormalization: (x - mean) / (std + eps)


def shift_input(checkpoint: dict, at: int, by: float) -> dict:
    net = "student_state_dict" if "student_state_dict" in checkpoint else "actor_state_dict"
    inputs = checkpoint[net]["obs_normalizer._std"].shape[1]
    if not 0 <= at < inputs:
        raise ValueError(f"input {at}: the network has {inputs} (the picture's can't be shifted)")
    out = dict(checkpoint)
    sd = dict(checkpoint[net])
    w = sd["mlp.0.weight"]
    sd["mlp.0.bias"] = sd["mlp.0.bias"] + w[:, at] * (by / (sd["obs_normalizer._std"][0, at] + NORMALIZER_EPS))
    out[net] = sd
    return out


def set_learning_rate(checkpoint: dict, lr: float) -> dict:
    opt = checkpoint["optimizer_state_dict"]
    return {**checkpoint, "optimizer_state_dict": {**opt, "param_groups": [{**g, "lr": lr} for g in opt["param_groups"]]}}


def _same_shapes(a: dict, b: dict, what: str):
    if {k: tuple(v.shape) for k, v in a.items()} != {k: tuple(v.shape) for k, v in b.items()}:
        raise ValueError(f"{what} doesn't have the same networks' shapes (a widened policy, or another task's?)")


def with_teacher(student: dict, teacher: dict) -> dict:
    _same_shapes(student["teacher_state_dict"], teacher["actor_state_dict"], "the teacher")
    return {**student, "teacher_state_dict": teacher["actor_state_dict"]}


def average(checkpoints: list[dict]) -> dict:
    first = checkpoints[0]["student_state_dict"]
    for c in checkpoints[1:]:
        _same_shapes(first, c["student_state_dict"], "a checkpoint to average")
    sd = {k: (sum(c["student_state_dict"][k] for c in checkpoints) / len(checkpoints) if v.is_floating_point() else v)
          for k, v in first.items()}
    return {**checkpoints[0], "student_state_dict": sd}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--at", type=int)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--shift-at", type=int)
    p.add_argument("--by", type=float)
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--teacher", help="a teacher checkpoint whose actor the student learns from")
    p.add_argument("--average-with", nargs="+", help="checkpoints of the same student to average IN with")
    a = p.parse_args()
    if sum(v is not None for v in (a.at, a.shift_at, a.learning_rate, a.teacher, a.average_with)) != 1:
        p.error("give one of --at, --shift-at, --learning-rate, --teacher or --average-with")
    if (a.shift_at is None) != (a.by is None):
        p.error("--shift-at and --by go together")
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    if a.learning_rate is not None:
        torch.save(set_learning_rate(ck, a.learning_rate), a.dst)
        print(f"{a.src} -> {a.dst}: a run resumed from it trains at {a.learning_rate:g}")
        return
    if a.teacher is not None:
        try:
            out = with_teacher(ck, torch.load(a.teacher, map_location="cpu", weights_only=False))
        except ValueError as e:
            p.error(str(e))
        torch.save(out, a.dst)
        print(f"{a.src} -> {a.dst}: the student learns from {a.teacher}")
        return
    if a.average_with is not None:
        others = [torch.load(f, map_location="cpu", weights_only=False) for f in a.average_with]
        try:
            out = average([ck, *others])
        except ValueError as e:
            p.error(str(e))
        torch.save(out, a.dst)
        print(f"{a.src} -> {a.dst}: the student averaged over {1 + len(others)} checkpoints")
        return
    if a.shift_at is not None:
        try:
            out = shift_input(ck, a.shift_at, a.by)
        except ValueError as e:
            p.error(str(e))
        torch.save(out, a.dst)
        who = "student" if "student_state_dict" in ck else "actor"
        print(f"{a.src} -> {a.dst}: the {who}'s input {a.shift_at} shifted by {a.by}")
        return
    torch.save(widen(ck, a.at, a.count), a.dst)
    print(f"{a.src} -> {a.dst}: {a.count} input(s) at {a.at}; actor "
          f"{tuple(ck['actor_state_dict']['mlp.0.weight'].shape)} -> "
          f"{tuple(torch.load(a.dst, weights_only=False)['actor_state_dict']['mlp.0.weight'].shape)}")


if __name__ == "__main__":
    main()
