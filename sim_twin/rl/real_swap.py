"""The swap test (docs/sim_rl_pickup.md, step 3): which part of the real picture halves the student's move?

On the side-by-side (real_render.py) the student goes the same way on a real wrist picture as on the sim's picture of
the same moment, but about half as far toward the tile. Here one part of the picture at a time is taken from the other:
the sim picture with the real mat, jaws or tiles pasted in, and the real picture with the sim's pasted in. The student
answers each with the real moment's other inputs, so only the picture differs. A part whose swap takes its answer from
the sim picture's to the real one's (and whose reverse brings the full move back) is what the gap comes from.

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_render OUT --masks        # the sim's masks, one look
    python -m sim_twin.rl.real_swap build OUT                                         # repo env: the swapped pictures
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_swap act OUT --checkpoint STUDENT.pt   # no simulator
    python -m sim_twin.rl.real_swap report OUT                                        # repo env

OUT is a real_frames folder whose moments.json the masks were drawn for (`real_frames moments`).

The parts, at the student's 128 x 96, for each of the two pictures it sees (the step before and the step):
- jaws: the sim's jaw mask at that step, grown 2 px (the real jaws fall within a few pixels of the sim's, and the
  11-29 session's tips were taped);
- tiles: the sim's tile mask or the real picture's tiles (real_tiles: green tops, grown up over the white side the
  camera sees, and the dark pixels by a drawn tile, for the evening's shadows), off the jaws;
- mat: everything else (mostly the mat; the LeKiwi's edge and the background where they show).

The teacher (its weights are in the student's checkpoint) answers each drawn moment too, from the sim's tile poses
with the real moment's joint inputs and last action: its move says which of the two answers is right for the state.

The measure is the tip's move along base x (toward the tile from the hover, where most of the gap is), mm a step.
"Share of the gap closed": (variant - drawn) / (real - drawn), 0 where the answer stays the drawn picture's, 1 where it
reaches the real one's, over moments whose real and drawn answers are at least MIN_GAP_MM apart.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong import config  # noqa: E402
from sim_twin.arm_asset import ASSET_ROLL_DEG  # noqa: E402
from sim_twin.rl import real_frames  # noqa: E402

JAW, TILE, MAT = 1, 2, 3                    # camera_env_cfg.MASK_CODES (that module needs Isaac)
JAW_GROW_PX = 2
TILE_MIN_PX = 60                            # probe.TILE_MIN_PX at 640 x 480, over 25
SIDE_PX = 5                                 # how far a tile's white side shows above its top: ~4 px (hover) to ~9 (close)
DARK_V = 30                                 # darker than this the colour says nothing: the evening session's shadows
NEAR_PX = 4
FEATHER_PX = 0.7
MIN_GAP_MM = 3.0
# name: (picture to start from, picture to paste from, the part pasted), or a function of (real, drawn, parts)
VARIANTS = ("drawn", "real",
            "drawn + real mat", "drawn + real jaws", "drawn + real tiles", "drawn + real jaws and tiles",
            "drawn + real mat and jaws", "drawn + real mat and tiles", "drawn + real tiles, no real mat",
            "drawn + real mat's pattern", "drawn, real's colour", "drawn, tiles in real tiles' colours",
            "real, mat flattened", "real, blurred")
SINGLES = ("drawn + real mat", "drawn + real jaws", "drawn + real tiles")
# The parts cover the picture once, so the real picture with the sim's X pasted in IS the sim picture with the real
# everything-but-X: one picture, not a second piece of evidence. Each single part's reverse, under that name:
REVERSE = {"drawn + real mat": "drawn + real jaws and tiles", "drawn + real jaws": "drawn + real mat and tiles",
           "drawn + real tiles": "drawn + real mat and jaws"}


# --- pictures (repo env) -----------------------------------------------------------------------------------------

def real_tiles(rgb, near=None):
    """True on the real picture's face-down tiles, at the student's size: the green tops (probe.tile_mask's colours,
    and the warmer, darker green of sunlit tops, which the ochre stripe is too bright for), grown up over the white
    side. `near` (the sim's tiles): dark pixels by one are a tile in shadow, dark ones elsewhere are not."""
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (s > 70) & (v >= DARK_V) & (((h >= 27) & (h <= 50) & (v < 150)) | ((h >= 23) & (h < 27) & (v < 115)))
    if near is not None:
        green |= (v < DARK_V) & cv2.dilate(near.astype(np.uint8), np.ones((2 * NEAR_PX + 1,) * 2, np.uint8)).astype(bool)
    green = cv2.morphologyEx(green.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(green)
    keep = np.isin(labels, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > TILE_MIN_PX])
    out = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
    for up in range(1, SIDE_PX + 1):
        out[:-up] |= keep[up:]
    return out


def parts(mask, real_rgb):
    """{jaws, tiles, mat}: boolean masks that cover the picture once, from the sim's mask and the real picture; and
    the tiles as each picture has them (sim_tiles, real_tiles)."""
    import cv2
    k = 2 * JAW_GROW_PX + 1
    jaws = cv2.dilate((mask == JAW).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    sim_tiles = (mask == TILE) & ~jaws
    real = real_tiles(real_rgb, sim_tiles) & ~jaws
    tiles = sim_tiles | real
    return {"jaws": jaws, "tiles": tiles, "mat": ~(jaws | tiles), "sim_tiles": sim_tiles, "real_tiles": real}


def pasted(onto, source, mask):
    """`onto` with `source`'s pixels where the mask is, the seam feathered (paired.pasted, at the student's size)."""
    import cv2
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), FEATHER_PX)[..., None]
    return np.clip(source * a + onto * (1 - a), 0, 255).astype(np.uint8)


def colour_matched(sim, real):
    """paired.colour_matched: each channel's mean and spread set to the real picture's."""
    s, r = sim.astype(np.float32), real.astype(np.float32)
    out = (s - s.mean((0, 1))) / (s.std((0, 1)) + 1e-6) * r.std((0, 1)) + r.mean((0, 1))
    return np.clip(out, 0, 255).astype(np.uint8)


def pattern_of(onto, source, mask):
    """`onto` with `source`'s pattern where the mask is: source's pixels over their mean there, times onto's mean
    there, so the real mat's stripes at the sim mat's colour."""
    m = mask.astype(bool)
    if not m.any():
        return onto.copy()
    src, dst = source.astype(np.float32), onto.astype(np.float32)
    patterned = src / (src[m].mean(0) + 1e-6) * dst[m].mean(0)
    return pasted(onto, np.clip(patterned, 0, 255), mask)


def recoloured(onto, source, onto_mask, source_mask):
    """`onto` with its own masked pixels' colour mean and spread set to `source`'s masked pixels': the look of a part
    taken without its place."""
    a, b = onto_mask.astype(bool), source_mask.astype(bool)
    if not a.any() or not b.any():
        return onto.copy()
    o, src = onto.astype(np.float32), source.astype(np.float32)
    out = o.copy()
    out[a] = (o[a] - o[a].mean(0)) / (o[a].std(0) + 1e-6) * src[b].std(0) + src[b].mean(0)
    return pasted(onto, np.clip(out, 0, 255), onto_mask)


def flattened(picture, mask):
    """The picture with the mask's pixels made their own median colour (no pattern, the same colour)."""
    m = mask.astype(bool)
    out = picture.copy()
    if m.any():
        out[m] = np.median(picture[m], 0).astype(np.uint8)
    return pasted(picture, out, mask)


def variant(name, real, drawn, p):
    """One picture (H x W x 3, uint8) of VARIANTS from the real and drawn pictures and their parts."""
    import cv2
    if name == "drawn":
        return drawn
    if name == "real":
        return real
    if name == "drawn, real's colour":
        return colour_matched(drawn, real)
    if name == "drawn + real mat's pattern":
        return pattern_of(drawn, real, p["mat"])
    if name == "drawn, tiles in real tiles' colours":
        return recoloured(drawn, real, p["sim_tiles"], p["real_tiles"])
    if name == "real, mat flattened":
        return flattened(real, p["mat"])
    if name == "real, blurred":
        return cv2.GaussianBlur(real, (0, 0), 0.8)
    if name == "drawn + real tiles, no real mat":
        # where only the sim has a tile, the real picture shows its striped mat: there, the sim mat's own colour
        plain = drawn.copy()
        if p["mat"].any():
            plain[p["sim_tiles"]] = np.median(drawn[p["mat"]], 0).astype(np.uint8)
        return pasted(pasted(drawn, plain, p["sim_tiles"]), real, p["real_tiles"])
    which = name.removeprefix("drawn + real ").split(" and ")
    return pasted(drawn, real, np.any([p[x] for x in which], 0))


def jobs_of(out, saved, name, redo):
    """moments.json's rows that `saved` (an npz of this folder) was made for; stops if moments.json changed since."""
    jobs = json.loads((Path(out) / "moments.json").read_text())[: int(saved["moments"])]
    if "moments_id" not in saved or str(saved["moments_id"]) != real_frames.moments_id(jobs):
        raise SystemExit(f"{name} was made for other moments than moments.json has now: run {redo} again")
    return jobs


def build(out):
    """swaps.npz: pictures (moments x variants x 6 x H x W, uint8, oldest first as the student sees them)."""
    out = Path(out)
    m = np.load(out / "drawn_masks.npz")
    drawn, masks = m["pictures"], m["masks"]                 # moments x 6 x H x W; moments x 2 x H x W
    jobs = jobs_of(out, m, "drawn_masks.npz", "real_render --masks")
    frames = {}
    pictures = np.zeros((len(jobs), len(VARIANTS), *drawn.shape[1:]), np.uint8)
    shares = np.zeros((len(jobs), 2, 3), np.float32)
    for i, j in enumerate(jobs):
        if j["file"] not in frames:
            frames[j["file"]] = np.load(out / j["file"])["frames"]
        for w, k in enumerate(j["steps"]):
            real = frames[j["file"]][k]
            sim = np.ascontiguousarray(drawn[i, 3 * w:3 * w + 3].transpose(1, 2, 0))
            p = parts(masks[i, w], real)
            shares[i, w] = [p[x].mean() for x in ("jaws", "tiles", "mat")]
            for v, name in enumerate(VARIANTS):
                pictures[i, v, 3 * w:3 * w + 3] = variant(name, real, sim, p).transpose(2, 0, 1)
    np.savez_compressed(out / "swaps.npz", pictures=pictures, variants=np.array(VARIANTS), part_shares=shares,
                        moments=len(jobs), moments_id=real_frames.moments_id(jobs))
    (out / "act_swap.npz").unlink(missing_ok=True)           # the answers to the pictures before these
    print(f"swaps.npz: {len(jobs)} moments x {len(VARIANTS)} pictures; median share of the picture: jaws "
          f"{np.median(shares[..., 0]):.2f}, tiles {np.median(shares[..., 1]):.2f}, mat {np.median(shares[..., 2]):.2f}")
    sheet(out, jobs, pictures)


def sheet(out, jobs, pictures, per=6):
    """swap_sheet.png: a few moments, each variant's newer picture side by side, labelled."""
    import cv2
    rows = []
    for i in np.linspace(0, len(jobs) - 1, min(per, len(jobs))).astype(int):
        cells = []
        for v, name in enumerate(VARIANTS):
            c = cv2.resize(cv2.cvtColor(np.ascontiguousarray(pictures[i, v, 3:].transpose(1, 2, 0)), cv2.COLOR_RGB2BGR),
                           (192, 144), interpolation=cv2.INTER_NEAREST)
            cv2.putText(c, name, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1)
            cells.append(c)
        row = np.concatenate(cells, 1)
        cv2.putText(row, f"{jobs[i]['spot']} {jobs[i]['moment']}", (3, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1)
        rows.append(row)
    if rows:
        cv2.imwrite(str(Path(out) / "swap_sheet.png"), np.concatenate(rows, 0))


# --- the student and the teacher (Isaac's env, no simulator) -----------------------------------------------------

TEACHER_IN = 74
ROLL_INPUT = config.JOINTS.index("wrist_roll")          # kin.joint_inputs: the readings first, degrees / 90
JOINT_INPUTS = real_frames.PROPRIO - 6      # kin.joint_inputs' rows, first in both the student's and teacher's input


def teacher_inputs(sim_obs, proprio):
    """The teacher's input with the real moment's joint inputs and last action in place of the sim's (env_cfg's
    TeacherObsCfg order: joints, tool, tiles, progress, last action). The roll reading is turned as real_render turns the
    sim's joint, so it agrees with the tool pose beside it, as in training (the hover's turns too: no change from it)."""
    t = np.array(sim_obs, np.float32, copy=True)
    t[:, :JOINT_INPUTS] = proprio[:, :JOINT_INPUTS]
    t[:, ROLL_INPUT] -= ASSET_ROLL_DEG / 90.0
    t[:, -6:] = proprio[:, JOINT_INPUTS:]
    return t


def load_teacher(checkpoint):
    """The teacher the student was distilled from, as agents.StudentDistillationCfg builds it."""
    import torch
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    probe = TensorDict({"policy": torch.zeros(1, TEACHER_IN)}, batch_size=[1])
    model = MLPModel(probe, {"teacher": ["policy"]}, "teacher", 6, hidden_dims=[256, 256, 128], activation="elu",
                     obs_normalization=True,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.05, "std_type": "log"})
    model.load_state_dict(ck["teacher_state_dict"], strict=True)
    return model.eval()


def act(out, checkpoint):
    import torch
    from tensordict import TensorDict
    out = Path(out)
    student, teacher = real_frames.load_student(checkpoint), load_teacher(checkpoint)
    swaps, drawn = np.load(out / "swaps.npz"), np.load(out / "drawn_masks.npz")
    pics, jobs = swaps["pictures"], jobs_of(out, swaps, "swaps.npz", "real_swap build")
    jobs_of(out, drawn, "drawn_masks.npz", "real_render --masks")
    cache = {}
    proprio = []
    for j in jobs:
        if j["file"] not in cache:
            cache[j["file"]] = np.load(out / j["file"])["proprio"]
        proprio.append(cache[j["file"]][j["steps"][1]])
    proprio = np.stack(proprio).astype(np.float32)
    answers = np.zeros((len(jobs), pics.shape[1], 6), np.float32)
    with torch.no_grad():
        for v in range(pics.shape[1]):
            obs = TensorDict({"wrist_rgb": torch.as_tensor(pics[:, v].astype(np.float32) / 255.0),
                              "proprioception": torch.as_tensor(proprio)}, batch_size=[len(jobs)])
            answers[:, v] = student(obs).numpy()
        t_obs = teacher_inputs(drawn["teacher_obs"][: len(jobs)], proprio)
        teach = teacher(TensorDict({"policy": torch.as_tensor(t_obs)}, batch_size=[len(jobs)])).numpy()
    np.savez(out / "act_swap.npz", student=answers, teacher=teach, variants=swaps["variants"], moments=len(jobs),
             moments_id=swaps["moments_id"])
    (out / "act_swap.json").write_text(json.dumps({"checkpoint": str(Path(checkpoint).resolve())}, indent=1) + "\n")
    print(f"the student on {len(jobs)} moments x {pics.shape[1]} pictures; the teacher on each drawn moment")


# --- report (repo env) -------------------------------------------------------------------------------------------

def gap_closed(variant_x, drawn_x, real_x, min_gap=MIN_GAP_MM):
    """(variant - drawn) / (real - drawn) where real and drawn are min_gap apart, else nan."""
    gap = np.asarray(real_x, float) - np.asarray(drawn_x, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.abs(gap) >= min_gap, (np.asarray(variant_x, float) - drawn_x) / gap, np.nan)


def moves(out):
    """moments x variants x 3 (the student's tip move, mm, base frame) and moments x 3 (the teacher's)."""
    out = Path(out)
    a = np.load(out / "act_swap.npz")
    jobs = jobs_of(out, a, "act_swap.npz", "real_swap act")
    cache = {}
    student = np.zeros((*a["student"].shape[:2], 3))
    teacher = np.zeros((len(jobs), 3))
    for i, j in enumerate(jobs):
        if j["file"] not in cache:
            cache[j["file"]] = np.load(out / j["file"])["before"]
        before = cache[j["file"]][j["steps"][1]:j["steps"][1] + 1]
        move = lambda x, b=before: real_frames.tip_moves(b, real_frames.commanded(b, np.asarray(x)[None]))[0]  # noqa: E731
        student[i] = [move(x) for x in a["student"][i]]
        teacher[i] = move(a["teacher"][i])
    return jobs, [str(v) for v in a["variants"]], student, teacher


def summary(jobs, variants, student, teacher):
    """Per moment (and 'all') and session: each variant's median move along x, its share of the gap closed and its
    distance from the real answer; the teacher's move."""
    med = lambda xs: float(np.nanmedian(xs)) if np.isfinite(xs).any() else float("nan")  # noqa: E731
    d, r = variants.index("drawn"), variants.index("real")
    groups = {}
    for i, j in enumerate(jobs):
        session = j["key"].split("/")[0]
        for g in ((j["moment"], "all"), (j["moment"], session), ("all", "all"), ("all", session)):
            groups.setdefault(g, []).append(i)
    out = {}
    for (moment, session), idx in groups.items():
        idx = np.array(idx)
        s, t = student[idx], teacher[idx]
        x = s[..., 0]
        row = {"n": len(idx), "teacher_x": med(t[:, 0]),
               "teacher_to_drawn": med(np.linalg.norm(t - s[:, d], axis=1)),
               "teacher_to_real": med(np.linalg.norm(t - s[:, r], axis=1)),
               "gapped": int(np.sum(np.abs(x[:, r] - x[:, d]) >= MIN_GAP_MM)), "variants": {}}
        for v, name in enumerate(variants):
            row["variants"][name] = {"x": med(x[:, v]), "closed": med(gap_closed(x[:, v], x[:, d], x[:, r])),
                                     "to_real": med(np.linalg.norm(s[:, v] - s[:, r], axis=1)),
                                     "to_drawn": med(np.linalg.norm(s[:, v] - s[:, d], axis=1))}
        out[f"{moment} | {session}"] = row
    return out


def verdict(table):
    """The decision rule written before the run (the plan, 2026-12-15), read off the 'all' rows of each session."""
    sessions = sorted({k.split(" | ")[1] for k in table if k.startswith("all | ") and not k.endswith("| all")})
    rows = [table[f"all | {s}"] for s in sessions]
    lines = []
    whole = table["all | all"]
    if whole["teacher_to_real"] < whole["teacher_to_drawn"]:
        lines.append("The teacher's move is nearer the real picture's answer than the drawn one's: check the side-by-side's "
                     "tile placement before any training.")
    causes = [n for n in SINGLES
              if all(r["variants"][n]["closed"] >= 0.5 for r in rows)
              and all(r["variants"][REVERSE[n]]["closed"] <= 0.5 for r in rows)]
    image = [n for n in ("drawn, real's colour",) if all(r["variants"][n]["closed"] >= 0.5 for r in rows)]
    if causes:
        lines.append(f"Cause: {', '.join(causes)} closes half the gap or more in every session, and its reverse brings "
                     "most of the move back. Part B targets it.")
    elif image:
        lines.append("Colour alone closes most of the gap: part B widens the image augmentation, no scene change.")
    elif any(all(r["variants"][n]["closed"] >= 0.5 for r in rows) for n in REVERSE.values()) \
            and not any(r["variants"][n]["closed"] > 0.3 for r in rows for n in SINGLES):
        lines.append("No part alone closes more than 0.3, but together they do: several parts add up; part B is the broad "
                     "version.")
    else:
        lines.append("No rule's case fits cleanly: read the table.")
    return lines


def report(out):
    out = Path(out)
    jobs, variants, student, teacher = moves(out)
    table = summary(jobs, variants, student, teacher)
    print(f"The swap test: {len(jobs)} moments. The student's tip move toward the tile (base x, mm a step), the share of "
          f"the real-to-drawn gap each picture closes (moments at least {MIN_GAP_MM:g} mm apart), and how far its answer "
          "is from the real picture's (mm). Medians.\n")
    for key, row in table.items():
        print(f"{key}: {row['n']} moments ({row['gapped']} with a gap); the teacher's x {row['teacher_x']:.1f} mm, "
              f"{row['teacher_to_drawn']:.1f} from the drawn answer, {row['teacher_to_real']:.1f} from the real")
        for name, v in row["variants"].items():
            print(f"   {name:28s} x {v['x']:6.1f}   closed {v['closed']:5.2f}   to real {v['to_real']:5.1f}")
    lines = verdict(table)
    print("\n" + "\n".join(lines))
    (out / "swap_report.json").write_text(json.dumps({"table": table, "verdict": lines, "min_gap_mm": MIN_GAP_MM},
                                                     indent=1) + "\n")
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("build", "act", "report"))
    p.add_argument("out")
    p.add_argument("--checkpoint", help="act: the student (its teacher is in the same checkpoint)")
    a = p.parse_args()
    if a.what == "act" and not a.checkpoint:
        p.error("act needs --checkpoint")
    {"build": lambda: build(a.out), "act": lambda: act(a.out, a.checkpoint), "report": lambda: report(a.out)}[a.what]()


if __name__ == "__main__":
    main()
