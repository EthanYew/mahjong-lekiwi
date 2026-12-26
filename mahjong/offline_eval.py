"""Offline evaluation: score a policy on recorded episodes it never trained on, without the arm.

The eval episodes (data/eval_split.json) are held-out episodes of training recordings plus whole
eval-only recordings (record.py --slice familiar/new/dim/tilt/jitter/facedown). Each is built like a training
dataset (dataset.build: 224px, trims, re-anchored deltas), with the narrowing trimmed when the policy's
hover is the narrowed one, so one 90%-hover recording scores both kinds of policy.

Teacher-forced: at every EVAL_STRIDE-th frame the policy gets the demo's real image and state and
plans a chunk (no temporal ensembling); its first action is compared with the demo's. Per episode:
- arm_mae (joints 0-4, deg) and grip_mae (gripper, %): mean absolute error of the first action
- close_err_s: from the plan made GRASP_PROBE_S before the demo closed, when that plan shuts the gripper
  vs when the demo did (+ = later); never_closes = it doesn't within its chunk. (Not teacher-forced: fed
  the demo's state, a policy that just holds its state would "close" one frame behind the demo.)
- onset / demo_onset: from the frame where the demo's narrowing ends (its hover, ready to descend),
  plan steps until the plan's lift/elbow move DESCENT_DEG vs demo frames until the demo's did;
  freeze = the plan never descends within its chunk while the demo did
- grasp_mm / roll_err_deg: from that same plan, where the jaws are when it closes (or at its end) vs where the demo closed (xy, mm) and the wrist roll there vs the demo's — the
  roll is what a tilted tile needs. demo_roll_deg is the demo's own roll at close (a tilt measure).

Limits: teacher forcing can't show errors compounding (a policy 2mm off sees different images from
then on). The offline gates catch freezes and gross regressions; they don't rank policies that work,
and the bench decides what ships.
"""
import hashlib
import json
import math
import random
import re
from datetime import datetime

import numpy as np

from . import config, kinematics
from .dataset import episode_log, narrowing_end, turned

EVAL_STRIDE = 3
DESCENT_DEG = 2.0              # lift/elbow movement that counts as "descending" (as the freeze probe)
GRASP_PROBE_S = 1.0
HELDOUT_FRACTION = 0.10
HELDOUT_MIN_CLUSTER = 3        # a spot needs this many episodes before one is held out
NARROWED_HOVER_BELOW = 50.0    # hover gripper (%) below which a policy starts from the narrowed opening
NOT_GATED = ("tilt", "facedown")   # slices reported but not gated: no dataset has trained on tilt yet; facedown
                                   # until it has a baseline (docs/retrospectives/2026-11-17_scorecard_refresh.md)
# Gates per gated slice: no freezes. Calibrated 2026-10-23 on v2's 15 held-out episodes (both policies
# trained on them): v1, which froze on hardware, had 4 freezes; v2, which didn't, had 0. Descent lag and
# close timing were gates too (limits +10 steps, 0.25s) until 2026-11-17, and are now reported only: they
# failed v6, v10, v11 and v13, which all worked on the arm (close timing 0.25-0.39s on every slice, descent
# +11 to +16 steps on `new`), so they no longer told working policies from failing ones
# (docs/retrospectives/2026-11-17_scorecard_refresh.md). Their arm error (0.22 vs 0.21 deg) and grasp point
# (1.4 vs 0.9mm) did NOT separate v1 and v2 either: teacher-forced error can't see a policy that waits.
# Against a reference policy (e.g. the current default): no gated slice much worse.
GATE_ARM_MAE_RATIO, GATE_ARM_MAE_SLACK = 1.25, 0.1     # fail if arm_mae > ratio * reference + slack
GATE_GRASP_MM_SLACK = 3.0                              # fail if median grasp_mm > reference + slack


# --- metrics on arrays ---

def descent_onset(joints, threshold=DESCENT_DEG):
    """First step where lift or elbow is `threshold` from step 0 (rows of joint values), or None."""
    joints = np.asarray(joints)
    moved = np.abs(joints[:, 1:3] - joints[0, 1:3]).max(axis=1)
    return next((k for k in range(len(joints)) if moved[k] > threshold), None)


def score_episode(plan, frame, states, actions, actions_raw, fps=config.FPS, stride=EVAL_STRIDE):
    """Score one built episode. plan(image, state_delta) -> chunk of deltas (chunk x 6); frame(i) -> the
    episode's i-th wrist image; states/actions: deltas (n x 6); actions_raw: absolute commands."""
    n = len(actions)
    anchor = actions_raw[0] - actions[0]
    chunks = {}

    def chunk_at(i):
        if i not in chunks:
            chunks[i] = np.asarray(plan(frame(i), states[i]))
        return chunks[i]

    evaluated = list(range(0, n, stride))
    first = np.array([chunk_at(i)[0] for i in evaluated])
    target = actions[evaluated]
    arm_mae = float(np.abs(first[:, :5] - target[:, :5]).mean())
    grip_mae = float(np.abs(first[:, 5] - target[:, 5]).mean())

    demo_close, demo_xy = kinematics.grasp_point(actions_raw)

    start = narrowing_end(actions_raw)
    probe = chunk_at(start)
    onset, demo_onset = descent_onset(probe), descent_onset(actions_raw[start:])
    freeze = onset is None and demo_onset is not None and demo_onset < len(probe)

    grasp_mm = roll_err = demo_roll = close_err_s = close_dz_mm = None
    plan_closes = False
    if demo_close is not None:
        p = max(0, demo_close - int(GRASP_PROBE_S * fps))
        grasp_plan = anchor + chunk_at(p)
        c = kinematics.grasp_frame(grasp_plan)
        plan_closes = c is not None
        close_err_s = (p + c - demo_close) / fps if plan_closes else None
        at = grasp_plan[c if plan_closes else -1]
        predicted_tool = kinematics.tool_point(dict(zip(config.JOINTS, at)))
        grasp_mm = float(np.hypot(*(np.asarray(predicted_tool[:2]) - demo_xy)) * 1000)
        roll_err = float(at[4] - actions_raw[demo_close][4])
        # how much higher than the demo the plan has the jaw tip when it shuts (2026-10-27: v3 closed
        # 10-15mm high on the arm, grips high on the tile; none of the other metrics saw it)
        tips = [kinematics.pincer_tip(dict(zip(config.JOINTS, q)))[2] for q in (at, actions_raw[demo_close])]
        close_dz_mm = float((tips[0] - tips[1]) * 1000) if plan_closes else None
        demo_roll = float(actions[demo_close][4])
    return {"frames": n, "arm_mae": arm_mae, "grip_mae": grip_mae, "demo_close_s": None if demo_close is None else demo_close / fps,
            "close_err_s": close_err_s, "never_closes": demo_close is not None and not plan_closes,
            "onset": onset, "demo_onset": demo_onset, "freeze": bool(freeze), "grasp_mm": grasp_mm,
            "plan_closes": plan_closes, "roll_err_deg": roll_err, "demo_roll_deg": demo_roll,
            "close_dz_mm": close_dz_mm}


# --- which episodes ---

def position_clusters(xys, radius_m=config.TILE_MERGE_RADIUS_M):
    """A cluster index per position: positions within radius_m of a cluster's first member share it."""
    seeds, labels = [], []
    for x, y in xys:
        k = next((i for i, (sx, sy) in enumerate(seeds) if math.hypot(x - sx, y - sy) <= radius_m), None)
        if k is None:
            seeds.append((x, y))
            k = len(seeds) - 1
        labels.append(k)
    return labels, seeds


def spot_name(x, y):
    """A readable spot label from a base-frame position: x and y in cm."""
    return f"{x * 100:.0f},{y * 100:+.0f}"


def choose_heldout(records, fraction=HELDOUT_FRACTION, seed=0):
    """Episodes of a training recording to hold out: one at random from every spot with at least
    HELDOUT_MIN_CLUSTER episodes, topped up at random from the biggest spots to `fraction`. Seeded, so the
    same records always give the same split. records: {episode: log record with detection_xy}."""
    episodes = sorted(records)
    labels, _ = position_clusters([records[e]["detection_xy"] for e in episodes])
    by_cluster = {}
    for e, c in zip(episodes, labels):
        by_cluster.setdefault(c, []).append(e)
    rng = random.Random(seed)
    chosen = {c: [rng.choice(eps)] for c, eps in sorted(by_cluster.items()) if len(eps) >= HELDOUT_MIN_CLUSTER}
    target = round(fraction * len(episodes))
    while sum(map(len, chosen.values())) < target:
        c = max((c for c in by_cluster if len(by_cluster[c]) - len(chosen.get(c, [])) >= HELDOUT_MIN_CLUSTER),
                key=lambda c: len(by_cluster[c]) - len(chosen.get(c, [])), default=None)
        if c is None:
            break
        chosen.setdefault(c, []).append(rng.choice([e for e in by_cluster[c] if e not in chosen.get(c, [])]))
    return sorted(e for eps in chosen.values() for e in eps)


def load_split(path=None):
    path = path or config.EVAL_SPLIT
    return json.loads(path.read_text()) if path.exists() else {"heldout": {}, "eval_sets": []}


def save_split(split, path=None):
    (path or config.EVAL_SPLIT).write_text(json.dumps(split, indent=2) + "\n")


def excluded_episodes(src_repo, split=None):
    """Episodes of src_repo that must not be trained on: its held-out ones, or all if it's an eval set."""
    split = split or load_split()
    if src_repo in split.get("eval_sets", []):
        raise SystemExit(f"{src_repo} is an eval set (data/eval_split.json) — it is never trained on")
    return sorted(split.get("heldout", {}).get(src_repo, []))


OTHER_HOVER = "its hovers were turned to the tiles and this policy's aren't, or the reverse (record.py --turn-hover)"


def other_hover(hover, records):
    """Whether an eval set's episodes (episode_log) started from the other kind of hover: its actions are deltas from ~8 deg of
    roll away, so scoring this policy on them measures that, not the policy."""
    return turned(records) is not bool(hover.get("turned"))


def trained_on_anyway(policy_id, src_repo, split):
    """Did this policy train on src_repo before its episodes were held out? v18 and v19 were built from all 70 fwd demos
    while the split that holds 14 out waited on a branch: they'd be scored on frames they learned.
    policy_id is a registered id (@checkpoint or not), or a checkpoint's folder or repo: the version that ends a folder's
    name (before _policy) is the policy's; one earlier in it is its data's (dagger_v18_v20 is v20)."""
    versions = [p.rsplit("_", 1)[-1] for p in split.get("trained_before_heldout", {}).get(src_repo, [])]
    names = [re.sub(r"_policy$", "", part.split("@")[0]) for part in str(policy_id).split("/")]
    return any(name.rsplit("_", 1)[-1] in versions for name in names)


def lighting(conditions):
    """A short label from a session's setup answers, or 'unrecorded'."""
    if not conditions:
        return "unrecorded"
    yn = {True: "on", False: "off"}
    return (f"daylight {conditions.get('daylight', '?')}, lamp {yn.get(conditions.get('lamp'), '?')}, "
            f"ceiling {yn.get(conditions.get('ceiling_lights'), '?')}")


def surface(conditions):
    """The surface under the tiles from a session's setup answers (config.SURFACE_BEFORE_ASKED before it
    was asked)."""
    return (conditions or {}).get("surface", config.SURFACE_BEFORE_ASKED)


def labels(record, default_slice):
    xy = record.get("detection_xy")
    return {"slice": record.get("slice", default_slice) if record.get("slice") != "train" else default_slice,
            "spot": record.get("spot") or (spot_name(*xy) if xy else "?"),
            "lighting": lighting(record.get("conditions")), "surface": surface(record.get("conditions")),
            "tile": record.get("tile_name", "")}


# --- building and running ---

def eval_dataset_name(src_repo, episodes, narrowed):
    digest = hashlib.sha1(json.dumps(sorted(episodes)).encode()).hexdigest()[:8]
    return f"{config.HF_USER}/{src_repo.split('/')[-1]}_eval_{'narrowed' if narrowed else 'full'}_{digest}_224"


def eval_dataset(src_repo, episodes, narrowed, log=print):
    """The built (224, trimmed) version of src_repo's `episodes`, built once and cached locally under a
    name derived from the episodes. Returns (LeRobotDataset, build summary)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import HF_LEROBOT_HOME
    from .dataset import build
    name = eval_dataset_name(src_repo, episodes, narrowed)
    summary_path = HF_LEROBOT_HOME / name / "build_summary.json"
    if not summary_path.exists():
        log(f"  building {name} ({len(episodes)} episodes of {src_repo})")
        summary = build(src_repo, name, trim_narrowing=narrowed, episodes=episodes, log=lambda *_: None)
        summary_path.write_text(json.dumps(summary, indent=2))
    return LeRobotDataset(name), json.loads(summary_path.read_text())


def eval_items(split=None):
    """(source repo, episodes, default slice) for everything in the split."""
    split = split or load_split()
    items = [(src, sorted(eps), "heldout") for src, eps in split.get("heldout", {}).items() if eps]
    for src in split.get("eval_sets", []):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        items.append((src, list(range(LeRobotDataset(src).num_episodes)), "eval"))
    return items


def to_bgr(image):
    """A dataset's wrist image (3 x H x W, 0-1) as the uint8 BGR frame the camera gives the policy."""
    return (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[:, :, ::-1]


def bgr_frame(ds, index):
    return to_bgr(ds[index]["observation.images.wrist"])


def evaluate(policy, split=None, max_episodes=None, stride=EVAL_STRIDE, log=print):
    """Score `policy` (policy.Policy) on every eval episode. Returns a list of rows (labels + metrics)."""
    narrowed = policy.hover["gripper"] < NARROWED_HOVER_BELOW
    rows, split = [], split or load_split()
    for src, episodes, default_slice in eval_items(split):
        if trained_on_anyway(getattr(policy, "id", ""), src, split):
            log(f"  {src.split('/')[-1]}: left out, {policy.id} trained on these episodes before they were held out")
            continue
        records = episode_log(src)
        if other_hover(policy.hover, records):
            log(f"  {src.split('/')[-1]}: left out, {OTHER_HOVER}")
            continue
        ds, summary = eval_dataset(src, episodes, narrowed, log=log)
        h = ds.hf_dataset
        for built_ep, src_ep in enumerate(summary["source_episodes"][:max_episodes]):
            meta = ds.meta.episodes[built_ep]
            a, b = int(meta["dataset_from_index"]), int(meta["dataset_to_index"])
            states, actions, actions_raw = (np.stack(h[k][a:b]) for k in ("observation.state", "action", "action_raw"))
            if hasattr(policy, "anchor_at"):       # what a tool-relative policy turns into joints from
                policy.anchor_at(actions_raw[0] - actions[0])
            metrics = score_episode(policy.plan, lambda i: bgr_frame(ds, a + i), states, actions, actions_raw,  # noqa: B023 used only during this call
                                    fps=ds.fps, stride=stride)
            rows.append({"source": src, "episode": src_ep, **labels(records.get(src_ep, {}), default_slice), **metrics})
            log(f"  {src.split('/')[-1]} ep {src_ep:>3} [{rows[-1]['slice']}/{rows[-1]['spot']}]: arm {metrics['arm_mae']:.2f}° "
                f"grip {metrics['grip_mae']:.1f}%  onset {metrics['onset']} (demo {metrics['demo_onset']})"
                + ("  FREEZE" if metrics["freeze"] else ""))
    return rows


# --- summarising ---

def summarise(rows, by="slice"):
    """{group: aggregate metrics} over rows grouped by a label (slice / spot / lighting)."""
    groups = {}
    for row in rows:
        groups.setdefault(row[by], []).append(row)

    def mean(values, absolute=False):
        values = [abs(v) if absolute else v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    def median(values):
        values = [v for v in values if v is not None]
        return float(np.median(values)) if values else None
    return {g: {"episodes": len(rs), "arm_mae": mean([r["arm_mae"] for r in rs]),
                "grip_mae": mean([r["grip_mae"] for r in rs]),
                "close_err_s": mean([r["close_err_s"] for r in rs], absolute=True),
                "never_closes": sum(r["never_closes"] for r in rs), "freezes": sum(r["freeze"] for r in rs),
                "onset_lag": mean([r["onset"] - r["demo_onset"] for r in rs if r["onset"] is not None and r["demo_onset"] is not None]),
                "grasp_mm": median([r["grasp_mm"] for r in rs]),
                "roll_err_deg": mean([r["roll_err_deg"] for r in rs], absolute=True),
                "close_dz_mm": median([r.get("close_dz_mm") for r in rs])}
            for g, rs in sorted(groups.items())}


def shared_episodes(candidate_rows, reference_rows):
    """The (source, episode) keys both were scored on: what gates() compares them over. Empty: it checks freezes only."""
    def keys(rows):
        return {(r.get("source"), r.get("episode")) for r in rows or []}
    return keys(candidate_rows) & keys(reference_rows)


NOTHING_SHARED = "no eval episode was scored for both, so nothing below compares them: freezes only, and the bench has to judge it"


def gates(candidate_rows, reference_rows=None):
    """[(passed, message)] per gated slice: no freezes; with a reference, arm error and grasp point not much
    worse than its, over the episodes both were scored on (evaluate leaves some out for a policy that learned them).
    Descent lag and close timing are in the table, not gated (see above)."""
    results = []
    candidate = summarise(candidate_rows)
    def key(row):
        return row.get("source"), row.get("episode")
    shared = shared_episodes(candidate_rows, reference_rows)
    compared = summarise([r for r in candidate_rows if key(r) in shared])
    reference = summarise([r for r in reference_rows or [] if key(r) in shared])
    for name, c in candidate.items():
        if name in NOT_GATED:
            continue
        results.append((c["freezes"] == 0, f"{name}: {c['freezes']} freezes"))
        c, r = compared.get(name), reference.get(name)
        if c and r:
            limit = GATE_ARM_MAE_RATIO * r["arm_mae"] + GATE_ARM_MAE_SLACK
            results.append((c["arm_mae"] <= limit, f"{name}: arm error {c['arm_mae']:.2f}° (limit {limit:.2f}°)"))
            if c["grasp_mm"] is not None and r["grasp_mm"] is not None:
                limit = r["grasp_mm"] + GATE_GRASP_MM_SLACK
                results.append((c["grasp_mm"] <= limit, f"{name}: grasp point {c['grasp_mm']:.1f}mm (limit {limit:.1f}mm)"))
    return results


def table(summary, title):
    def f(v, spec):
        return format(v, spec) if v is not None else format("-", f">{spec.split('.')[0]}")
    lines = [title, f"  {'':<28} {'n':>3} {'arm °':>6} {'grip %':>6} {'close s':>7} {'freeze':>6} {'lag':>5} "
                    f"{'grasp mm':>8} {'roll °':>6} {'high mm':>7}"]
    for g, s in summary.items():
        lines.append(f"  {g:<28} {s['episodes']:>3} {f(s['arm_mae'], '6.2f')} {f(s['grip_mae'], '6.1f')} "
                     f"{f(s['close_err_s'], '7.2f')} {s['freezes']:>6} {f(s['onset_lag'], '5.0f')} {f(s['grasp_mm'], '8.1f')} "
                     f"{f(s['roll_err_deg'], '6.1f')} {f(s.get('close_dz_mm'), '7.1f')}")
    return "\n".join(lines)


def save_results(policy_id, rows, split=None):
    """data/offline_eval/<policy>.json: the rows and per-slice summary, with what they were scored on."""
    config.OFFLINE_EVAL.mkdir(parents=True, exist_ok=True)
    from .session import git_commit
    path = config.OFFLINE_EVAL / f"{str(policy_id).strip('/').replace('/', '__')}.json"
    path.write_text(json.dumps({"policy": str(policy_id), "time": datetime.now().isoformat(timespec="seconds"),
                                "commit": git_commit(), "split": split or load_split(),
                                "slices": summarise(rows), "rows": rows}, indent=2, default=float) + "\n")
    return path
