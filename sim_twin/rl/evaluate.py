"""The sim evaluation of docs/sim_rl_pickup.md ("Evaluation", steps 1 and 2) for a teacher or student checkpoint.

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.evaluate --checkpoint MODEL.pt [--stage random|nominal|student]
        [--per-spot 128] [--seed 1001] [--teacher-result evaluation.json] [--lone]

Every copy is given one of even-hand14's spots and starts from the hover pool's held-out rows (never trained on) with
the even hand laid around it; the reset's draws are seeded with --seed, not the training's. Each copy's first episodes
are kept until every spot has --per-spot of them. The policy acts deterministically (its mean action).

Per spot: the clean rate and the other endings; the close height in the bench's measure (FK of readings) and the true
one; how far off the tile's middle the jaws took it and how deep, and the grip-quality mark; how far the target was
shoved before the jaws began to close.

The pass marks, from the spec:
- clean at least 85% at every spot;
- closes inside the close-height band: 90% of a spot's clean picks closed inside it;
- no spot where success needs a shove: at most 10% of a spot's clean picks shoved the tile past the 3 mm allowed;
- a student: within 10 points of the teacher's clean rate at every spot (--teacher-result, the teacher's file, scored
  with the same seed and draws; another is refused).

The joint offsets are drawn within env_cfg.EVAL_OFFSET_DEG of the arm check's fit (mdp.ARM_CHECK_OFFSETS), as the arm
measured them, and the true table within env_cfg.EVAL_TABLE_DZ_M of config's, as a touch test should put it, where
training draws 1 deg and 3 mm; the file records the draws. Results written before 2026-12-12 drew 1 deg around the
pre-remount fit and 3 mm.

--pace demo evaluates at the demos' pace (SIMTWIN_PACE=demo): a policy trained so, with the servos acting late, the
camera's motion blur and the fwd hover's opening. --log-joints also writes joints.npz (every step's readings, commands and
actions per copy) for sim_twin/rl/demo_ref.py.

--mat touched lays the mat where the 2026-12-21 touch test put it against the twin's arm (spec.MAT_PLANE), the bench's
measure (the close band, clearances) staying over config's table, as on the arm (owner's option 2, 2026-12-21).

Writes `evaluation.json` to --out (default: a new `<time>_simrl_eval_<stage>` session in the main checkout).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
SESSIONS = Path(os.environ.get("SIMRL_SESSIONS", Path.home() / "Projects" / "mahjong-lekiwi" / "sessions"))
TASKS = {"nominal": "Mahjong-Pickup-FaceDown-SO101-Nominal", "random": "Mahjong-Pickup-FaceDown-SO101",
         "student": "Mahjong-Pickup-FaceDown-SO101-Camera"}
CLEAN_MIN = 0.85
BAND_SHARE_MIN = 0.90
SHOVED_SHARE_MAX = 0.10
STUDENT_GAP_MAX = 0.10

if __name__ == "__main__":
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="the model_*.pt to evaluate")
    parser.add_argument("--stage", choices=list(TASKS), default="random",
                        help="which task: random (the teacher's pass, under randomisation), nominal, student")
    parser.add_argument("--per-spot", type=int, default=128, help="episodes kept at each spot")
    parser.add_argument("--copies-per-spot", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1001, help="the reset draws' seed (training's is 42)")
    parser.add_argument("--teacher-result", help="the teacher's evaluation.json, to hold a student to it")
    parser.add_argument("--lone", action="store_true", help="the target alone, its neighbours parked off the table")
    parser.add_argument("--out", help="folder for evaluation.json")
    parser.add_argument("--mat", choices=("touched", "contact"), help="the mat where the 2026-12-21 touch test put it "
                        "(sim_twin/assets/touched_table.json), not config's table; the bench's measure stays config's. contact: at the "
                        "twin's own jaws, with the forward hand and the real hovers (real_hovers.py)")
    parser.add_argument("--hovers", choices=("measured", "wide"), help="with --mat contact: start where the demos' hovers were "
                        "(the default), or anywhere in training's range")
    parser.add_argument("--band-measure", choices=("true", "reading"), default="true",
                        help="score the close band by the tip's true height (the owner's, 2026-12-22) or the policy's "
                        "reading of it, as before")
    parser.add_argument("--policy-table", choices=("touched",), help="the policy measures its height (and the close "
                        "band) from the touched mat as the arm reads it, not config's table: a policy trained so (--mat too)")
    parser.add_argument("--pace", choices=("demo",), help="the demos' pace (SIMTWIN_PACE=demo, sim_twin/spec.py): a "
                        "policy trained so, with the servos' dead time, the camera's blur and the fwd hover")
    parser.add_argument("--log-joints", action="store_true", help="also write joints.npz: every step's readings, "
                        "commands and actions per copy (sim_twin/rl/demo_ref.py compares them with the demos)")
    parser.add_argument("--look", choices=("train", "newton"), help="a student's pictures with the look made again "
                        "(look.py): training's random ones, or as Newton draws them")
    add_launcher_args(parser)
    args = parser.parse_args()
    if getattr(args, "visualizer", None) is None:
        args.visualizer = "none"
    if args.look and args.stage != "student":
        parser.error("--look is the student's")
    if args.stage == "student":
        args.enable_cameras = True
    if args.mat:
        if "sim_twin.spec" in sys.modules:
            sys.exit("--mat must be set before the twin's spec is imported")
        os.environ["SIMTWIN_MAT"] = args.mat
    if args.hovers:
        if args.mat != "contact":
            parser.error("--hovers needs --mat contact")
        os.environ["SIMTWIN_HOVERS"] = args.hovers
    if args.pace:
        if "sim_twin.spec" in sys.modules:
            sys.exit("--pace must be set before the twin's spec is imported")
        os.environ["SIMTWIN_PACE"] = args.pace
    if args.policy_table:
        if not args.mat:
            parser.error("--policy-table touched needs --mat touched or contact")
        os.environ["SIMTWIN_POLICY_TABLE"] = args.policy_table


def wilson_low(k, n, z=1.64):
    """The lower end of the 90% Wilson interval of k in n."""
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def quantiles(values, qs=(0.1, 0.5, 0.9)):
    v = sorted(x for x in values if x == x)
    if not v:
        return [None] * len(qs)
    return [round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 4) for q in qs]


BAND_MEASURES = {"true": "close_clearance_true", "reading": "close_clearance"}
# The close band is scored by the tip's true height over the tile's grasp point, not the policy's reading of it (FK of
# the readings over its table): owner, 2026-12-22. On the touched mat the twin's two fits of the same touches disagree
# by 1-2.5 mm at spots 4-8, so the reading failed closes whose true height matched the passing spots'
# (sim_twin/rl/README.md, "Retrained on the touched mat"). Both heights are kept: rescore.py scores either.
BAND_MEASURE = "true"


def summarise(rows, outcomes, band, shove_free, n_spots, teacher=None, measure=BAND_MEASURE, marks=None):
    """Per-spot figures and the pass marks from the kept episodes (dicts of the tracker's log fields). measure: which
    close height the band is scored by (BAND_MEASURES). marks: a saved evaluation's own pass marks (rescore.py), else
    this module's."""
    key = BAND_MEASURES[measure]
    marks = marks or {}
    clean_min, band_share_min = marks.get("clean_min", CLEAN_MIN), marks.get("band_share_min", BAND_SHARE_MIN)
    shoved_max, gap_max = marks.get("shoved_share_max", SHOVED_SHARE_MAX), marks.get("student_gap_max", STUDENT_GAP_MAX)
    spots, fails = [], []
    for s in range(n_spots):
        mine = [r for r in rows if r["spot"] == s]
        clean = [r for r in mine if outcomes[r["outcome"]] == "clean"]
        n, k = len(mine), len(clean)
        in_band = [band[0] <= r[key] <= band[1] for r in clean]
        shoved = [r["shove"] > shove_free for r in clean]
        spot = {
            "spot": s + 1, "episodes": n, "clean": k, "clean_rate": round(k / n, 4) if n else None,
            "clean_rate_low90": round(wilson_low(k, n), 4),
            "endings": {o: sum(outcomes[r["outcome"]] == o for r in mine) for o in outcomes},
            "close_mm_bench_p10_p50_p90": [None if x is None else round(x * 1000, 1)
                                          for x in quantiles([r["close_clearance"] for r in clean])],
            "close_mm_true_p10_p50_p90": [None if x is None else round(x * 1000, 1)
                                         for x in quantiles([r["close_clearance_true"] for r in clean])],
            "closes_in_band": round(sum(in_band) / k, 4) if k else None,
            "grip_off_middle_mm_p50_p90": [None if x is None else round(x * 1000, 1)
                                          for x in quantiles([r["along"] for r in clean], (0.5, 0.9))],
            "grip_depth_mm_p10_p50": [None if x is None else round(x * 1000, 1)
                                     for x in quantiles([r["depth"] for r in clean], (0.1, 0.5))],
            "grip_quality_mean": round(sum(r["quality"] for r in clean) / k, 3) if k else None,
            "clean_with_shove": round(sum(shoved) / k, 4) if k else None,
            "squeeze_n_p50": quantiles([r["squeeze"] for r in clean], (0.5,))[0],
        }
        why = []
        if not n or spot["clean_rate"] < clean_min:
            why.append(f"clean {spot['clean_rate']} < {clean_min}")
        if not k or spot["closes_in_band"] < band_share_min:
            why.append(f"closes in band {spot['closes_in_band']} < {band_share_min}")
        if k and spot["clean_with_shove"] > shoved_max:
            why.append(f"clean picks with a shove {spot['clean_with_shove']} > {shoved_max}")
        if teacher is not None:
            t = teacher[s]["clean_rate"]
            spot["teacher_clean_rate"] = t
            if n and spot["clean_rate"] < t - gap_max:
                why.append(f"clean {spot['clean_rate']} more than {gap_max} under the teacher's {t}")
        spot["fails"] = why
        if why:
            fails.append(s + 1)
        spots.append(spot)
    total = len(rows)
    clean_rate = round(sum(outcomes[r["outcome"]] == "clean" for r in rows) / total, 4) if total else None
    overall = {"band_measure": measure, "episodes": total, "clean_rate": clean_rate, "spots_failing": fails,
               "passes": not fails}
    return spots, overall


def eval_ranges(ranges: dict | None, offset_deg: float, table_dz_m: float) -> dict:
    """The stage's randomisation as evaluated: each of the offset and table draws narrowed to what the arm is known to
    within, where the stage draws it at all (nominal draws neither). A new dict; the stage's is left alone."""
    out = dict(ranges or {})
    for key, value in (("offset_deg", offset_deg), ("table_dz_m", table_dz_m)):
        if out.get(key):
            out[key] = value
    return out


OFF_TILE_MM, UP_MM = (0, 7, 14, 21, 30), (0, 34, 43, 51, 100)      # the demos' hovers: 1-24 mm off, 34-51 up


def by_hover(rows, outcomes):
    """Clean picks by how far off its tile the hover started and by how high: {"off_tile_mm"|"up_mm": [{from, to, episodes, clean,
    clean_rate}]}. Over the contact mat only, where the start's error is the real hover's (hover_pool.py)."""
    out = {}
    for name, key, edges in (("off_tile_mm", "off_tile", OFF_TILE_MM), ("up_mm", "up", UP_MM)):
        out[name] = []
        for lo, hi in zip(edges, edges[1:], strict=False):
            mine = [outcomes[r["outcome"]] == "clean" for r in rows if lo <= 1000 * r[key] < hi]
            out[name].append({"from": lo, "to": hi, "episodes": len(mine), "clean": sum(mine),
                              "clean_rate": round(sum(mine) / len(mine), 4) if mine else None})
    return out


SAME_AS_TEACHER = ("seed", "lone", "ranges", "offsets_deg", "mat", "policy_table", "pace", "hovers", "servo", "stick")      # and the demo pace's step


def teacher_mismatch(teacher: dict, run: dict) -> list[str]:
    """What a teacher's evaluation.json was scored under that this run isn't: a student is held to its teacher only
    over the same draws. A file from before the evaluation recorded its draws (2026-12-12) has none to compare; one from
    before it recorded the mat (2026-12-21) was over config's table, as "mat": None says. The demo pace's step has changed (kin.STEP_DEMO): one scored at it before the
    evaluation recorded the step (2026-12-25) can't be told from another."""
    bad = [k for k in SAME_AS_TEACHER if teacher.get(k) != run.get(k)]
    if run.get("pace") == "demo" and teacher.get("step") != run.get("step"):
        bad.append("step")
    return bad


def main():
    import gymnasium as gym
    import torch

    import sim_twin.rl.tasks  # noqa: F401  (registers the tasks)
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, \
        handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from sim_twin import spec
    from sim_twin.rl import env_cfg, kin, mdp

    task = TASKS[args.stage]
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(task, "rsl_rl_cfg_entry_point"), check_rsl_rl_version())
    if args.look:
        from sim_twin.rl import camera_env_cfg
        camera_env_cfg.with_look(cfg, args.look)
    n_spots = mdp.N_TILES
    cfg.scene.num_envs = n_spots * args.copies_per_spot
    cfg.events.reset.params["split"] = "eval"
    ranges = eval_ranges(cfg.events.reset.params.get("ranges"), env_cfg.EVAL_OFFSET_DEG, env_cfg.EVAL_TABLE_DZ_M)
    if ranges:
        cfg.events.reset.params["ranges"] = ranges
    cfg.seed = args.seed
    offsets = {"nominal": mdp.ARM_CHECK_OFFSETS, "within": ranges.get("offset_deg", 0.0)}
    teacher = None
    if args.teacher_result:
        t = json.loads(Path(args.teacher_result).read_text())
        # through json, as the teacher's file went, so tuples and lists compare alike
        run = json.loads(json.dumps({"seed": args.seed, "lone": args.lone, "ranges": ranges, "offsets_deg": offsets,
                               "mat": spec.MAT_SOURCE, "hovers": spec.HOVERS, "servo": spec.SERVO, "stick": spec.STICK or None, "policy_table": spec.POLICY_TABLE_SOURCE, "pace": spec.PACE,
                               "step": list(kin.STEP)}))
        if bad := teacher_mismatch(t, run):
            sys.exit(f"{args.teacher_result} was scored under a different {', '.join(bad)}: evaluate the teacher "
                     f"with this run's --seed (and --lone) on this code first")
        teacher = t["spots"]
    with launch_simulation(cfg, args):
        genv = gym.make(task, cfg=cfg)
        env = genv.unwrapped
        term = env.event_manager.get_term_cfg("reset").func
        term.spot_of_env = torch.arange(env.num_envs, device=env.device) % n_spots
        term.lone = args.lone
        term.generator = torch.Generator(device=env.device).manual_seed(args.seed)
        env._pickup_logging = True
        wrapped = RslRlVecEnvWrapper(genv, clip_actions=agent.clip_actions)
        runner = create_rsl_rl_runner(wrapped, agent)
        runner.load(str(Path(args.checkpoint).resolve()))
        policy = runner.get_inference_policy(device=env.device)
        ep = mdp.episode(env)
        ep.log.clear()
        wrapped.reset()       # every copy starts on the seeded eval draws
        ep.log.clear()
        per_copy = math.ceil(args.per_spot / args.copies_per_spot)
        kept, count = [], torch.zeros(env.num_envs, dtype=torch.long)
        obs = wrapped.get_observations()
        t0, steps = time.time(), 0
        log = {"reading": [], "command": [], "action": [], "episode_start": []} if args.log_joints else None
        starting = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        with torch.inference_mode():
            while (count < per_copy).any():
                if log is not None:       # the step's inputs: the readings and command it acts from
                    log["reading"].append(mdp.readings(env).cpu().numpy().astype("float32"))
                    log["command"].append(mdp.action_term(env).command.cpu().numpy().astype("float32"))
                    log["episode_start"].append(starting.cpu().numpy())
                actions = policy(obs)
                if log is not None:
                    log["action"].append(actions.clamp(-1, 1).cpu().numpy().astype("float32"))
                obs, _, dones, _ = wrapped.step(actions)
                starting = dones.bool()
                if hasattr(policy, "reset"):
                    policy.reset(dones)
                steps += 1
                for e in ep.log:
                    for j in range(len(e["env"])):
                        k = int(e["env"][j])
                        if count[k] < per_copy:
                            count[k] += 1
                            kept.append({key: (float(v[j]) if v.dtype.is_floating_point else int(v[j]))
                                         for key, v in e.items()})
                ep.log.clear()
                if steps % 100 == 0:
                    print(f"step {steps}: {int((count >= per_copy).sum())}/{env.num_envs} copies done", flush=True)
        spots, overall = summarise(kept, mdp.OUTCOMES, mdp.CLOSE_BAND_M, mdp.SHOVE_FREE_M, n_spots, teacher,
                                   args.band_measure)
        out = Path(args.out) if args.out else SESSIONS / f"{time.strftime('%Y%m%d_%H%M%S')}_simrl_eval_{args.stage}"
        out.mkdir(parents=True, exist_ok=True)
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        result = {"checkpoint": str(Path(args.checkpoint).resolve()), "stage": args.stage, "task": task,
                  "seed": args.seed, "lone": args.lone, "look": args.look, "per_spot": args.per_spot, "commit": commit.strip(),
                  "offsets_deg": offsets,
                  "mat": spec.MAT_SOURCE, "hovers": spec.HOVERS, "servo": spec.SERVO, "stick": spec.STICK or None, "mat_plane": spec.MAT_PLANE, "policy_table": spec.POLICY_TABLE_SOURCE,
                  "pace": spec.PACE, "step": list(kin.STEP),
                  "bench_table_plane": spec.TABLE_PLANE,
                  "ranges": ranges,
                  "teacher_result": args.teacher_result, "seconds": round(time.time() - t0),
                  "marks": {"clean_min": CLEAN_MIN, "band_m": list(mdp.CLOSE_BAND_M), "band_share_min": BAND_SHARE_MIN,
                            "shove_free_m": mdp.SHOVE_FREE_M, "shoved_share_max": SHOVED_SHARE_MAX,
                            "student_gap_max": STUDENT_GAP_MAX},
                  "overall": overall, "by_hover": by_hover(kept, mdp.OUTCOMES) if spec.HOVERS else None, "spots": spots, "episodes": kept}
        (out / "evaluation.json").write_text(json.dumps(result, indent=1))
        if log is not None:
            import numpy as np
            np.savez_compressed(out / "joints.npz", **{k: np.stack(v) for k, v in log.items()},
                                spot=(np.arange(env.num_envs) % n_spots), joints=np.array(mdp.JOINTS),
                                step=np.asarray(mdp.action_term(env).step.cpu()), pace=str(spec.PACE))
            print(f"written: {out / 'joints.npz'}")
        print(f"\n{'spot':>4} {'clean':>6} {'low90':>6} {'band':>5} {'shove':>5} {'close bench/true mm':>20} "
              f"{'off/depth mm':>13} {'qual':>5}  fails")
        for s in spots:
            close = f"{s['close_mm_bench_p10_p50_p90'][1]}/{s['close_mm_true_p10_p50_p90'][1]}"
            grip = f"{s['grip_off_middle_mm_p50_p90'][0]}/{s['grip_depth_mm_p10_p50'][1]}"
            print(f"{s['spot']:>4} {s['clean_rate']:>6} {s['clean_rate_low90']:>6} {s['closes_in_band']!s:>5} "
                  f"{s['clean_with_shove']!s:>5} {close:>20} {grip:>13} {s['grip_quality_mean']!s:>5}  "
                  f"{'; '.join(s['fails'])}")
        print(f"\noverall clean {overall['clean_rate']} over {overall['episodes']}; "
              f"{'PASSES' if overall['passes'] else 'fails at spots ' + str(overall['spots_failing'])}")
        for name, bins in (result["by_hover"] or {}).items():
            print(f"clean by the hover's {name}: " + ", ".join(
                f"{b['from']}-{b['to']}: {b['clean_rate']} of {b['episodes']}" for b in bins if b["episodes"]))
        print(f"written: {out / 'evaluation.json'}")


if __name__ == "__main__":
    main()
