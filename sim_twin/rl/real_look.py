"""Does a made look (look.py) move the student as the real picture does? Asked before any training on it.

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_render OUT --looks                        # the simulator
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_look act OUT --checkpoint STUDENT.pt      # no simulator
    python -m sim_twin.rl.real_look report OUT                                                        # repo env

OUT is a real_frames folder with moments.json. Every picture of a moment is the same scene under the same draws; only
the look differs. The student, not trained on any of it, answers each with the real moment's other inputs. A look that
takes its answer from the plain drawn picture's to the real one's has in it what the real picture has; the share of the
gap it closes is real_swap's. Any odd picture may make it move less, so two looks are wrong on purpose, and `alike` asks
moment by moment: the correlation between what the look and what the real picture change in its answer. Under `train`, training's random looks: how far apart they leave the student's answers.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_twin.rl import real_frames, real_swap  # noqa: E402

LOOKS = ("newton", "print", "light", "bench", "wrong print", "wrong light")
WRONG_SHIFT_M = 0.09                        # across the stripes, to other ones


def act(out, checkpoint):
    import torch
    from tensordict import TensorDict
    out = Path(out)
    student = real_frames.load_student(checkpoint)
    z = np.load(out / "drawn_looks.npz")
    jobs = real_swap.jobs_of(out, z, "drawn_looks.npz", "real_render --looks")
    data = {j["file"]: np.load(out / j["file"]) for j in jobs}
    proprio = np.stack([data[j["file"]]["proprio"][j["steps"][1]] for j in jobs]).astype(np.float32)
    frames = {f: d["frames"] for f, d in data.items()}
    real = np.stack([np.concatenate([frames[j["file"]][k] for k in j["steps"]], -1).transpose(2, 0, 1) for j in jobs])

    def answer(pictures):
        obs = TensorDict({"wrist_rgb": torch.as_tensor(pictures.astype(np.float32) / 255.0),
                          "proprioception": torch.as_tensor(proprio)}, batch_size=[len(jobs)])
        with torch.no_grad():
            return student(obs).numpy()

    answers = {"real": answer(real), **{k: answer(z[k]) for k in LOOKS},
               "train": np.stack([answer(z["train"][:, d]) for d in range(z["train"].shape[1])], 1)}
    np.savez(out / "act_looks.npz", **answers, moments=len(jobs), moments_id=z["moments_id"])
    (out / "act_looks.json").write_text(json.dumps({"checkpoint": str(Path(checkpoint).resolve())}, indent=1) + "\n")
    print(f"the student on {len(jobs)} moments: the real picture, {', '.join(LOOKS)} and {z['train'].shape[1]} of training's")


def alike(a, b, *groups):
    """The correlation of two sets of changes (moments x 3), each group's mean taken out: not that both shorten the move,
    but that they do it at the same moments. nan when one doesn't change."""
    a, b = np.array(a, float), np.array(b, float)
    names = np.array(["/".join(g) for g in zip(*groups, strict=True)])
    for g in set(names):
        a[names == g] -= a[names == g].mean(0)
        b[names == g] -= b[names == g].mean(0)
    size = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / size) if size > 1e-9 else float("nan")


def spread(moves):
    """How far apart a moment's moves are: the median distance between pairs (moments x draws x 3 -> moments)."""
    a, b = np.triu_indices(moves.shape[1], 1)
    return np.median(np.linalg.norm(moves[:, a] - moves[:, b], axis=-1), axis=1)


def report(out):
    out = Path(out)
    a = np.load(out / "act_looks.npz")
    jobs = real_swap.jobs_of(out, a, "act_looks.npz", "real_look act")
    before = {j["file"]: np.load(out / j["file"])["before"] for j in jobs}

    def moves(x):
        return np.stack([real_frames.tip_moves(b, real_frames.commanded(b, v[None]))[0] for j, v in zip(jobs, x, strict=True)
                         for b in [before[j["file"]][j["steps"][1]:j["steps"][1] + 1]]])

    m = {k: moves(a[k]) for k in ("real", *LOOKS)}
    train = np.stack([moves(a["train"][:, d]) for d in range(a["train"].shape[1])], 1)
    session = np.array([j["key"].split("/")[0] for j in jobs])
    phase = np.array([j["moment"] for j in jobs])
    table = {}
    for s in ("all", *sorted(set(session))):
        for p in (*real_frames.MOMENTS, "all"):
            i = ((session == s) | (s == "all")) & ((phase == p) | (p == "all"))
            row = {"n": int(i.sum()), "spread_train": float(np.median(spread(train[i]))),
                   "train_x": float(np.median(train[i][..., 0])),
                   "train_to_real": float(np.median(np.linalg.norm(train[i] - m["real"][i][:, None], axis=-1)))}
            for k, v in m.items():
                closed = real_swap.gap_closed(v[i, 0], m["newton"][i, 0], m["real"][i, 0])
                row[k] = {"alike": alike(v[i] - m["newton"][i], m["real"][i] - m["newton"][i], phase[i], session[i]), "x": float(np.median(v[i, 0])), "closed": float(np.nanmedian(closed)),
                          "to_real": float(np.median(np.linalg.norm(v[i] - m["real"][i], axis=1)))}
            table[f"{p} | {s}"] = row
    print("The student's tip move toward the tile (base x, mm a step), the share of the real-to-drawn gap each look closes, "
          "and how far its answer is from the real picture's (mm). Medians.")
    for k, r in table.items():
        print(f"\n{k}: {r['n']} moments; training's looks: x {r['train_x']:.1f}, {r['spread_train']:.1f} mm apart, "
              f"{r['train_to_real']:.1f} from the real")
        for name in ("real", *LOOKS):
            v = r[name]
            print(f"   {name:11s} x {v['x']:6.1f}   closed {v['closed']:5.2f}   to real {v['to_real']:5.1f}   alike {v['alike']:5.2f}")
    (out / "look_report.json").write_text(json.dumps(table, indent=1) + "\n")
    sheet(out, jobs)
    return table


def sheet(out, jobs, per=6, draws=4):
    """look_sheet.png: a few moments' real picture, each look and some of training's."""
    import cv2
    z = np.load(out / "drawn_looks.npz")
    train = z["train"]
    cells = {k: z[k] for k in LOOKS}
    rows = []
    for i in np.linspace(0, len(jobs) - 1, min(per, len(jobs))).astype(int):
        j = jobs[i]
        row = [("real", np.load(out / j["file"])["frames"][j["steps"][1]])]
        row += [(k, v[i, 3:].transpose(1, 2, 0)) for k, v in cells.items()]
        row += [(f"train {d}", train[i, d, 3:].transpose(1, 2, 0)) for d in range(min(draws, train.shape[1]))]
        tiles = []
        for name, p in row:
            c = cv2.resize(cv2.cvtColor(np.ascontiguousarray(p), cv2.COLOR_RGB2BGR), (224, 168), interpolation=cv2.INTER_NEAREST)
            cv2.putText(c, f"{name} {j['spot']} {j['moment']}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
            tiles.append(c)
        rows.append(np.concatenate(tiles, 1))
    cv2.imwrite(str(out / "look_sheet.png"), np.concatenate(rows, 0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("act", "report"))
    p.add_argument("out")
    p.add_argument("--checkpoint", help="act: the student")
    a = p.parse_args()
    if a.what == "act" and not a.checkpoint:
        p.error("act needs --checkpoint")
    act(a.out, a.checkpoint) if a.what == "act" else report(a.out)


if __name__ == "__main__":
    main()
