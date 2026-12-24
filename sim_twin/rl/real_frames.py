"""Step 3 of docs/sim_rl_pickup.md: the sim-trained student on real wrist frames, open loop. No arm moves.

    python -m sim_twin.rl.real_frames prepare OUT [--sessions S ...] [--sessions-dir D]   # repo env: the inputs
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_frames act OUT --checkpoint MODEL.pt   # Isaac's env, no sim
    python -m sim_twin.rl.real_frames report OUT                              # repo env: the tables and a picture sheet

The side-by-side (the same moment as the real camera saw it and as the student's own sim camera draws it):

    python -m sim_twin.rl.real_frames moments OUT [--sessions-dir D]          # repo env: the moments to draw
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_render OUT        # Isaac, the simulator: draws them
    then `act` and `report` again: they take the drawn pictures too

Each sample is one step of a real attempt at the bench, up to the step its own policy (v13 or v17) commanded the jaws
shut. The student gets what it would have had there, built as the sim builds it (`kin.joint_inputs`): the frame and the
one before it (640 x 480 shrunk to 128 x 96, RGB, 0-1), the readings, the hover's readings (the gripper's at the
policy's hover opening, as the sim's anchor has it), the command before the step, the tip's height over the grasp point as the bench measures it (`kinematics.tip_clearance`), and as its last
action the bench's last command change in action units (clipped to ±1, the most an action moves a command).
Only bench sessions, and only attempts the policy drove to its close: one a person took over is left out. What it would do next is read as the tip's move over one step
(FK of the command, the bench's) and compared with:
- the student on the same frames 20% darker and 20% brighter, inside the exposure it trained under (0.7-1.3): how much
  its answer moves for nothing that matters;
- the student on another attempt's frames at the same point of that attempt's descent, everything else unchanged: if
  that moves its answer no more than the brightness does, the picture isn't telling it about this tile;
- the student on a flat grey picture (the sim's background grey), everything else unchanged: what it does seeing
  nothing.
- what the attempt's own policy did there, for reference only. It drove the arm, so every input but the picture is its
  trajectory, and the two command differently: in sim the student commands well ahead of the slow servo model (its
  last actions there spread 0.3-0.7 of a step), where ACT's commands sit near the readings. A gap to it says little.
Open loop can't say where the student would close: each of its narrowing steps lands on the other policy's opening.

First run (2026-12-12, `sessions/20261212_145051_simrl_realframes`): the picture steers it (another attempt's frames
move its answer 3-7 times as much as the brightness does; on a flat grey picture it goes up in every attempt at the
hover, on the real frames down in 109 of 112), and the open-loop numbers can't say more. The side-by-side (same
folder): on the real picture the student goes the way it goes on the drawn ones, but about half as far toward the
tile, a gap 3-6 times the spread training's looks give (sim_twin/rl/README.md).

The side-by-side: at three moments of each attempt (MOMENTS) the sim is put where the real arm was (the readings plus
the arm check's offsets of the time), its tiles where the RealSense scan before the attempt found them, carried into
the frame the camera's fit is in by the session's own map (sim_twin/twin.py `layout`: the scan's tiles against where
the arm's closes took them, as paired.py places them; about 5 cm farther out than the RealSense put them), on the table
that map finds, and the student's camera draws it `DRAWS` times, each with another of training's random looks (jaw, mat and
tile colours, lens, exposure, the camera's mount). The student then answers from each drawn picture with the real
moment's other inputs, so only the picture differs. Its answer on the real picture is set against:
- its answers on the drawn pictures of that moment (how far apart, and do they go the same way);
- how far apart the drawn pictures' answers are among themselves: the spread training's looks make;
- the brightness and other-attempt yardsticks above, at the same step.
A real answer as close to the drawn ones as they are to each other: the real picture reads to it as the sim's do.

A diagnostic, as the spec says: a moment or a spot far off says where to look; it blocks nothing.

The sessions are face-down bench sessions on even-hand14: paired.py's two, bright daylight (2026-11-29) and the
ceiling light (2026-11-20). They're from before the 2026-12-10 remount, the only face-down ones the bench has: every
session after it laid tiles face up, which the student never saw. So:
- each session's tip height is over the table config had at the session's own commit (3.5 mm higher than now), as the
  bench measured it then; training drew the bench's table ±5 mm;
- the tiles sat 40-75 mm farther from the arm than the twin's even-hand14 spots (FK of the hovers' readings), inside
  the training starts' reach (a fifth of them are at x >= 0.22 m) but not where the evaluation's spots are;
- the joint offsets were the pre-remount fit, within 0.7 deg of the one trained around.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mahjong import config, kinematics  # noqa: E402

FACE_DOWN = ("20261129_100338_bench", "20261120_181225_bench")
FACE_UP_AFTER_REMOUNT = ("20261210_123822_bench", "20261211_093609_bench", "20261211_094157_bench")  # the face-up branch's
SIZE = (128, 96)                    # width, height: the student's picture (camera_env_cfg.POLICY_SIZE)
BRIGHTNESS = (0.8, 1.2)
GREY = 90                           # the flat picture: camera_env_cfg's background, 0.35 of white
PHASES = {"hover": (0.0, 0.1), "descent": (0.45, 0.55), "preclose": (0.85, 1.0)}   # shares of the way to the close
# rows of the student's input, as the sim lays them out (camera_env_cfg.ProprioceptionCfg): joint_inputs, last_action
PROPRIO = 6 * 3 + 1 + 6
MOMENTS = {"hover": 0.05, "descent": 0.5, "preclose": 0.925}     # the middles of PHASES' windows
DRAWS = 8
LAYOUT = "even-hand14"


# --- inputs (repo env) -------------------------------------------------------------------------------------------

def sessions_dir():
    """The main checkout's sessions/ (per-checkout, gitignored: hardware runs are made from the main checkout)."""
    import subprocess
    common = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "--path-format=absolute",
                             "--git-common-dir"], capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent / "sessions"


def hover_opening(attempt):
    """The gripper opening an attempt hovered at: the one it logged, or for an old one that didn't, its policy's in
    data/policies.json (which can have changed since: v18's did, 2026-12-25), or None."""
    if attempt.get("hover_gripper") is not None:
        return attempt["hover_gripper"]
    entry = json.loads(config.POLICIES.read_text())["policies"].get(attempt.get("policy") or "", {})
    return entry.get("hover", {}).get("gripper")


def picture(frame_bgr):
    """One recorded wrist frame (BGR, as cv2 reads it) as the student's picture: SIZE, RGB, uint8."""
    import cv2
    small = cv2.resize(frame_bgr, SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def step_vector():
    from sim_twin.rl import kin
    return np.asarray(kin.STEP, dtype=np.float32)


def commands_before(state, command):
    """The command before each step's decision: the bench's previous command, and at step 0 the start's reading, as
    the sim's command starts there (mdp.ServoJointAction.reset). The bench's own was the hover command, which the trace
    doesn't keep: step 0's command input and step 1's last action are the sim's convention, not the bench's."""
    return np.concatenate([state[:1], command[:-1]]).astype(np.float32)


def last_actions(state, command):
    """Each step's last action as the student would see it: the command change before that step, in action units
    (an action of 1 moves a command one STEP). Zero at the first step, as after a reset."""
    before = commands_before(state, command)
    out = np.zeros_like(before)
    out[1:] = (before[1:] - before[:-1]) / step_vector()
    return np.clip(out, -1.0, 1.0)


def table_plane(commit):
    """(z0, slope x, slope y) of config's table at a commit (a session's own; '-dirty' ignored), or now's."""
    import re
    import subprocess
    now = (config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y)
    if not commit:
        return now
    text = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "show",
                           f"{commit.removesuffix('-dirty')}:mahjong/config.py"], capture_output=True, text=True).stdout
    m = re.search(r"^TABLE_Z0, TABLE_SLOPE_X, TABLE_SLOPE_Y = (\S+), (\S+), (\S+)", text, re.M)
    if not m:
        print(f"  no table plane at {commit}: config's now")
        return now
    return tuple(float(v) for v in m.groups())


def clearances(state, plane=None):
    """The tip's height over the grasp point at each step's readings, as the bench measures it (m), over `plane`
    (config's table now if None: kinematics.tip_clearance)."""
    z0, sx, sy = plane or (config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y)
    out = []
    for s in state:
        x, y, z = kinematics.pincer_tip(dict(zip(config.JOINTS, s.tolist(), strict=True)))
        out.append(z - (z0 + sx * x + sy * y) - config.GRASP_POINT_ABOVE_TABLE_M)
    return np.array(out, dtype=np.float32)


def proprioception(state, command, anchor, plane=None):
    """The student's 25 joint inputs at every step of an attempt (rows: steps)."""
    import torch

    from sim_twin.rl import kin
    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))  # noqa: E731
    joints = kin.joint_inputs(t(state), t(anchor).expand(len(state), 6), t(commands_before(state, command)),
                              t(clearances(state, plane))).numpy()
    return np.concatenate([joints, last_actions(state, command)], 1).astype(np.float32)


def close_step(command):
    """The first step its policy commanded the jaws shut (kinematics.grasp_frame), or None."""
    return kinematics.grasp_frame(command)


def prepare(out, sessions, root=None, plane=None):
    """plane: the table the height input is measured from, for every attempt (a student trained on the touched mat:
    --table touched); else config's at each session's commit."""
    import cv2
    fixed = plane
    root = Path(root) if root else sessions_dir()
    rows, planes = [], {}
    for name in sessions:
        sdir = root / name
        events = [json.loads(line) for line in open(sdir / "events.jsonl")]
        if events[0].get("kind") != "bench":
            print(f"{name}: not a bench session ({events[0].get('kind')}), left out")
            continue
        commit = None
        for e in events:
            if e.get("type") in ("session_start", "session_reopened"):
                commit = e.get("commit")         # the code in force from here on: a reopening may have moved the table
                continue
            if e.get("type") != "attempt":
                continue
            plane = fixed or planes.setdefault(commit, table_plane(commit))
            adir = sdir / e["attempt_dir"]
            if not (adir / "act_trace.npz").exists() or not (adir / "wrist.mp4").exists():
                continue
            tr = np.load(adir / "act_trace.npz")
            if "takeover_step" in tr.files and int(tr["takeover_step"]) >= 0:
                print(f"{name}/{e['attempt_dir']}: a person took over at step {int(tr['takeover_step'])}, left out")
                continue
            state, command, anchor = tr["state"], tr["action"].astype(np.float32), tr["anchor"].astype(np.float32)
            opening = hover_opening(e)
            if opening is not None:
                anchor = anchor.copy()
                anchor[config.GRIPPER] = opening   # the sim's anchor holds the hover opening commanded, not a reading
            k = close_step(command)
            if k is None or k < 10:
                print(f"{name}/{e['attempt_dir']}: no close (or one at once), left out")
                continue
            cap, frames = cv2.VideoCapture(str(adir / "wrist.mp4")), []
            while len(frames) <= k:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(picture(frame))
            if len(frames) <= k:
                print(f"{name}/{e['attempt_dir']}: {len(frames)} frames for a close at {k}, left out")
                continue
            key = f"{name}/{e['attempt_dir']}"
            np.savez_compressed(out / f"{name}__{e['attempt_dir']}.npz", frames=np.stack(frames[:k + 1]),
                                proprio=proprioception(state[:k + 1], command[:k + 1], anchor, plane),
                                plane=np.asarray(plane),
                                state=state[:k + 1], command=command[:k + 1], before=commands_before(state, command)[:k + 1])
            rows.append({"key": key, "file": f"{name}__{e['attempt_dir']}.npz", "session": name, "spot": e.get("spot"),
                         "policy": e.get("policy"), "picked": bool(e.get("success")), "close_step": int(k),
                         "layout": e.get("layout")})
    (out / "samples.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{len(rows)} attempts from {len(sessions)} sessions -> {out}")


def moment_steps(n):
    """{moment: (step before, step)} for an attempt of n steps up to its close: the student's two pictures."""
    out = {}
    for name, share in MOMENTS.items():
        k = int(round(share * (n - 1)))
        out[name] = (max(k - 1, 0), k)
    return out


def layout_spots(commit, layout=LAYOUT):
    """A layout's spots [(x, y, yaw_deg)] in data/layouts.json at a commit (a session's own; now's if this clone hasn't
    it), or [] if it has no such layout."""
    import subprocess
    text = ""
    if commit:
        text = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]), "show",
                               f"{commit.removesuffix('-dirty')}:data/layouts.json"], capture_output=True, text=True).stdout
        if not text:
            print(f"  no data/layouts.json at {commit}: now's")
    text = text or (config.DATA / "layouts.json").read_text()
    spots = json.loads(text).get(layout, {}).get("spots", [])
    if not spots:
        print(f"  no layout {layout!r}: tiles laid unturned")
    return [(*s["xy"], float(s.get("yaw_deg", 0.0))) for s in spots]


def commits_at_attempts(events):
    """{attempt_dir: the commit in force when it ran} (the last session_start or session_reopened before it)."""
    out, commit = {}, None
    for e in events:
        if e.get("type") in ("session_start", "session_reopened"):
            commit = e.get("commit")
        elif e.get("type") == "attempt":
            out[e.get("attempt_dir")] = commit
    return out


def laid_tiles(scan_xy, target_xy, spots, rs_to_sim=None, n_max=14):
    """The tiles the scan found [x, y, yaw_deg], the one nearest the attempt's target first, then the rest by distance
    from it (at most n_max): each turned as the layout's nearest spot is, then carried by `rs_to_sim` ({R, t}: twin
    layout's realsense_to_sim), if given."""
    scan = np.asarray(scan_xy, float).reshape(-1, 2)
    target = np.asarray(target_xy, float)
    order = np.argsort(np.linalg.norm(scan - target, axis=1))[:n_max]
    sp = np.asarray(spots, float).reshape(-1, 3)
    R, t = (np.asarray(rs_to_sim["R"], float), np.asarray(rs_to_sim["t"], float)) if rs_to_sim else (np.eye(2), np.zeros(2))
    turn = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    out = []
    for xy in scan[order]:
        yaw = sp[np.argmin(np.hypot(sp[:, 0] - xy[0], sp[:, 1] - xy[1])), 2] if len(sp) else 0.0
        out.append([*(R @ xy + t).tolist(), float(yaw + turn)])
    return out


def moments_id(jobs):
    """Which moments a file was made for: a hash of moments.json's rows, saved with whatever pairs to them by place."""
    import hashlib
    return hashlib.sha256(json.dumps(jobs).encode()).hexdigest()[:16]


def moments(out, root=None):
    """moments.json: per prepared attempt and moment, what real_render puts in the sim."""
    from sim_twin import twin
    from sim_twin import wrist_overlay as wo
    root = Path(root) if root else sessions_dir()
    rows = json.loads((out / "samples.json").read_text())
    sessions, jobs, maps, spots_at = {}, [], {}, {}
    for r in rows:
        if r["session"] not in sessions:
            events = [json.loads(line) for line in open(root / r["session"] / "events.jsonl")]
            lay = twin.layout(root, None, session=r["session"])
            sessions[r["session"]] = (events, commits_at_attempts(events), lay)
            maps[r["session"]] = {k: lay[k] for k in ("realsense_to_sim", "map_fit_mm", "table_plane", "arm_offsets_deg",
                                                      "tile_shift_m")}
            print(f"{r['session']}: scan map fits the closes to {lay['map_fit_mm']['median']} mm (median)")
        events, commits, lay = sessions[r["session"]]
        name = r["key"].split("/", 1)[1]
        where = (commits.get(name), r.get("layout") or LAYOUT)
        if where not in spots_at:
            spots_at[where] = layout_spots(*where)
        spots = spots_at[where]
        e = next(e for e in events if e.get("type") == "attempt" and e.get("attempt_dir") == name)
        scan = wo.scan_before(events, name)
        target = e.get("detection_xy") or e.get("spot_xy")
        if not scan or target is None:
            print(f"{r['key']}: no scan or target before it, left out")
            continue
        d = np.load(out / r["file"])
        for moment, (k0, k) in moment_steps(len(d["state"])).items():
            jobs.append({"key": r["key"], "file": r["file"], "spot": r["spot"], "moment": moment, "steps": [k0, k],
                         "readings": [d["state"][k0].tolist(), d["state"][k].tolist()],
                         "tiles": laid_tiles(scan, target, spots, lay["realsense_to_sim"]),
                         "plane": [float(v) for v in lay["table_plane"]], "offsets_deg": lay["arm_offsets_deg"]})
    (out / "moments.json").write_text(json.dumps(jobs) + "\n")
    (out / "moments_maps.json").write_text(json.dumps(maps, indent=1) + "\n")
    print(f"{len(jobs)} moments of {len(rows)} attempts -> {out / 'moments.json'}")


# --- the student (Isaac's env: rsl_rl and torch, no simulator) --------------------------------------------------

def load_student(checkpoint):
    """The distilled student from a checkpoint, as agents.StudentDistillationCfg builds it."""
    import torch
    from rsl_rl.models import CNNModel
    from tensordict import TensorDict
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    probe = TensorDict({"wrist_rgb": torch.zeros(1, 6, SIZE[1], SIZE[0]), "proprioception": torch.zeros(1, PROPRIO)},
                       batch_size=[1])
    model = CNNModel(probe, {"student": ["wrist_rgb", "proprioception"]}, "student", 6, hidden_dims=[256, 128],
                     activation="elu", obs_normalization=True,
                     distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.05, "std_type": "log"},
                     cnn_cfg={"output_channels": [16, 32, 32], "kernel_size": [5, 3, 3], "stride": [2, 2, 2],
                              "activation": "elu"})
    model.load_state_dict(ck["student_state_dict"], strict=True)
    return model.eval()


def stacked(frames, idx=None):
    """Each step's picture with the one before it, oldest first (the sim's history of 2; a reset repeats the first),
    channel-first floats 0-1: steps x 6 x H x W. idx: the frames to take (default all, in order); each is paired
    with its own frame before it, so the history is always one real step."""
    idx = np.arange(len(frames)) if idx is None else np.asarray(idx)
    f = frames.astype(np.float32) / 255.0
    return np.concatenate([f[np.maximum(idx - 1, 0)], f[idx]], -1).transpose(0, 3, 1, 2)


def matched(frames, n):
    """Indices of another attempt's frames at the same shares of its way to the close, for n steps."""
    return np.round(np.linspace(0, len(frames) - 1, n)).astype(int)


def act(out, checkpoint, batch=256):
    import torch
    from tensordict import TensorDict
    model = load_student(checkpoint)
    rows = json.loads((out / "samples.json").read_text())
    data = {r["key"]: np.load(out / r["file"]) for r in rows}

    def run(pictures, proprio):
        acts = []
        with torch.no_grad():
            for i in range(0, len(proprio), batch):
                obs = TensorDict({"wrist_rgb": torch.as_tensor(pictures[i:i + batch]),
                                  "proprioception": torch.as_tensor(proprio[i:i + batch])},
                                 batch_size=[len(proprio[i:i + batch])])
                acts.append(model(obs).numpy())
        return np.concatenate(acts)

    for i, r in enumerate(rows):
        d = data[r["key"]]
        frames, proprio = d["frames"], d["proprio"]
        # the next attempt in the list at another spot (paired.py's "other spot"), its frames matched by progress
        other = next((o for o in rows[i + 1:] + rows[:i] if o["spot"] != r["spot"]), None)
        pictures = stacked(frames)
        result = {"real": run(pictures, proprio)}
        for b in BRIGHTNESS:
            result[f"bright_{b}"] = run(np.clip(pictures * b, 0, 1), proprio)   # exposure on 0-1, as the sim's
        if other is not None:
            theirs = data[other["key"]]["frames"]
            result["other"] = run(stacked(theirs, matched(theirs, len(frames))), proprio)
        result["grey"] = run(stacked(np.full_like(frames, GREY)), proprio)
        np.savez(out / f"act__{r['file']}", **result)
        print(f"{r['key']}: {len(frames)} steps")
    drawn = out / "drawn.npz"
    if drawn.exists():           # real_render's pictures: the student on each, with the real moment's other inputs
        pics = np.load(drawn)["pictures"]                # moments x draws x 6 x H x W, uint8
        jobs = json.loads((out / "moments.json").read_text())[: len(pics)]     # a --limit render drew the first
        proprio = np.stack([data[j["key"]]["proprio"][j["steps"][1]] for j in jobs])

        def answers(pictures):
            out_ = np.zeros((len(jobs), pictures.shape[1], 6), np.float32)
            for d in range(pictures.shape[1]):
                out_[:, d] = run(pictures[:, d].astype(np.float32) / 255.0, proprio)
            return out_

        np.save(out / "act_drawn.npy", answers(pics))
        print(f"the student on {pics.shape[0]} moments x {pics.shape[1]} drawn pictures")
        shifted = out / "drawn_shift.npz"
        (out / "act_drawn_shift.npy").unlink(missing_ok=True)
        if shifted.exists() and np.load(shifted)["pictures"].shape[1] != len(pics):
            print("drawn_shift.npz is from another render (its moments differ): left out")
        elif shifted.exists():
            moved = np.load(shifted)["pictures"]           # 2 (out, in) x moments x draws x ...
            np.save(out / "act_drawn_shift.npy", np.stack([answers(m) for m in moved]))
            print(f"the student on them with the tiles moved: {moved.shape[2]} looks")
    (out / "act.json").write_text(json.dumps({"checkpoint": str(Path(checkpoint).resolve())}, indent=1) + "\n")


# --- report (repo env) -----------------------------------------------------------------------------------------

def tip(cmd):
    return kinematics.pincer_tip(dict(zip(config.JOINTS, [float(v) for v in cmd], strict=True)))


def commanded(before, action):
    """The command an action makes from the one before (clipped to the limits; the table floor left out)."""
    from sim_twin.rl import kin
    lo = np.array([kin.COMMAND_LIMITS[j][0] for j in config.JOINTS])
    hi = np.array([kin.COMMAND_LIMITS[j][1] for j in config.JOINTS])
    return np.clip(before + np.clip(action, -1, 1) * step_vector(), lo, hi)


def tip_moves(before, after):
    """The tip's move from each command to the next (mm, steps x 3)."""
    return np.array([(tip(a) - tip(b)) * 1000 for b, a in zip(before, after, strict=True)])


def attempt_table(d, acts):
    """Per step: the tip's move (mm) by the student on each picture, and by the attempt's own policy."""
    before = d["before"]
    moves = {k: tip_moves(before, commanded(before, a)) for k, a in acts.items()}
    moves["policy"] = tip_moves(before, d["command"])
    return moves


def phase_rows(rows, out):
    by_phase = {p: [] for p in PHASES}
    for r in rows:
        d = np.load(out / r["file"])
        acts = dict(np.load(out / f"act__{r['file']}"))
        m = attempt_table(d, acts)
        n = len(d["before"])
        clear = clearances(d["state"], tuple(d["plane"])) * 1000
        for p, (a, b) in PHASES.items():
            sl = slice(int(a * (n - 1)), max(int(b * (n - 1)), int(a * (n - 1)) + 1))
            real = m["real"][sl]
            jitter = np.mean([np.linalg.norm(m[f"bright_{x}"][sl] - real, axis=1) for x in BRIGHTNESS], 0)
            other = np.linalg.norm(m["other"][sl] - real, axis=1) if "other" in m else np.full(len(real), np.nan)
            by_phase[p].append({"spot": r["spot"], "picked": r["picked"],
                                "down": float(np.median(real[:, 2])), "policy_down": float(np.median(m["policy"][sl][:, 2])),
                                "grey_down": float(np.median(m["grey"][sl][:, 2])) if "grey" in m else float("nan"),
                                "went_down": bool(np.median(real[:, 2]) < 0),
                                "grey_went_down": bool("grey" in m and np.median(m["grey"][sl][:, 2]) < 0),
                                "to_policy": float(np.median(np.linalg.norm(real - m["policy"][sl], axis=1))),
                                "jitter": float(np.median(jitter)), "other": float(np.median(other)),
                                "height": float(np.median(clear[sl]))})
    return by_phase


def paired_rows(out):
    """Per drawn moment: the student's tip move on the real picture against its moves on the drawn ones (mm a step)."""
    answers = np.load(out / "act_drawn.npy")             # moments x draws x 6
    jobs = json.loads((out / "moments.json").read_text())[: len(answers)]
    shift_file = out / "act_drawn_shift.npy"
    shifted = np.load(shift_file) if shift_file.exists() else None    # 2 x moments x draws x 6
    if shifted is not None and shifted.shape[1] != len(answers):
        shifted = None                                    # from another render: not these moments
    cache, rows = {}, []
    for i, (j, drawn) in enumerate(zip(jobs, answers, strict=True)):
        if j["file"] not in cache:
            cache[j["file"]] = (np.load(out / j["file"]), dict(np.load(out / f"act__{j['file']}")))
        d, acts = cache[j["file"]]
        k = j["steps"][1]
        before = d["before"][k:k + 1]
        move = lambda a, b=before: tip_moves(b, commanded(b, np.asarray(a)[None]))[0]  # noqa: E731
        real = move(acts["real"][k])
        sim = np.array([move(a) for a in drawn])
        pairs = [np.linalg.norm(sim[a] - sim[b]) for a in range(len(sim)) for b in range(a + 1, len(sim))]
        # the tiles moved out and in, under the same looks: each against its own look's unmoved answer
        shift = (float(np.mean([np.median([np.linalg.norm(move(shifted[s, i, d]) - sim[d])
                                           for d in range(shifted.shape[2])]) for s in range(2)]))
                 if shifted is not None else float("nan"))
        rows.append({"key": j["key"], "spot": j["spot"], "moment": j["moment"], "step": k,
                     "real_down": float(real[2]), "sim_down": float(np.median(sim[:, 2])),
                     "real_to_sim": float(np.median(np.linalg.norm(sim - real, axis=1))),
                     "sim_spread": float(np.median(pairs)) if pairs else float("nan"), "shift": shift,
                     "bright": float(np.mean([np.linalg.norm(move(acts[f"bright_{b}"][k]) - real) for b in BRIGHTNESS])),
                     "other": float(np.linalg.norm(move(acts["other"][k]) - real)) if "other" in acts else float("nan"),
                     "real_goes_down": bool(real[2] < 0), "sim_goes_down": float(np.mean(sim[:, 2] < 0))})
    return rows


def paired_report(out):
    rows = paired_rows(out)
    med = lambda xs: float(np.nanmedian(xs)) if len(xs) else float("nan")  # noqa: E731
    print(f"\nThe side-by-side: {len(rows)} moments, each drawn by the sim "
          f"{np.load(out / 'act_drawn.npy').shape[1]} times. mm a step, medians over moments.\n")
    print(f"{'moment':9s} {'real down':>9s} {'sim down':>8s} {'real-sim':>8s} {'sim-sim':>7s} {'shift':>6s} {'bright':>6s}"
          f" {'other':>6s}  {'goes down: real, sim (most looks), both'}")
    summary = {}
    for m in MOMENTS:
        xs = [r for r in rows if r["moment"] == m]
        s = {k: med([x[k] for x in xs]) for k in ("real_down", "sim_down", "real_to_sim", "sim_spread", "shift", "bright",
                                                    "other")}
        s["n"] = len(xs)
        s["real_goes_down"] = sum(x["real_goes_down"] for x in xs)
        s["sim_goes_down"] = sum(x["sim_goes_down"] > 0.5 for x in xs)
        s["both_go_down"] = sum(x["real_goes_down"] and x["sim_goes_down"] > 0.5 for x in xs)
        summary[m] = s
        print(f"{m:9s} {s['real_down']:9.2f} {s['sim_down']:8.2f} {s['real_to_sim']:8.2f} {s['sim_spread']:7.2f} "
              f"{s['shift']:6.2f} {s['bright']:6.2f} {s['other']:6.2f}  {s['real_goes_down']}/{len(xs)}, "
              f"{s['sim_goes_down']}/{len(xs)}, "
              f"{s['both_go_down']}/{len(xs)}")
    print("\nreal/sim down: the student's vertical move on the real picture / on the drawn ones (negative = down);"
          "\nreal-sim: how far its move on the real picture is from its moves on the drawn ones; sim-sim: how far apart"
          "\nits moves on the drawn pictures are (training's looks); shift: how far its move goes when every tile is"
          "\nmoved (drawn_shift.npz: out and in along base x), the scan map's error's size; bright, other: as above."
          "\nreal-sim near sim-sim: the real picture reads to it as a drawn one does.")
    (out / "paired_report.json").write_text(json.dumps({"moments": summary, "rows": rows}, indent=1) + "\n")
    pictures = np.load(out / "drawn.npz")["pictures"]
    drawn_sheet(out, json.loads((out / "moments.json").read_text())[: len(pictures)], pictures)
    return summary


def report(out):
    rows = json.loads((out / "samples.json").read_text())
    by_phase = phase_rows(rows, out)
    med = lambda xs: float(np.nanmedian(xs)) if len(xs) else float("nan")  # noqa: E731
    print(f"{len(rows)} attempts. mm a step, medians over attempts of each attempt's median in the phase.\n")
    print(f"{'phase':9s} {'height':>6s} {'down':>6s} {'grey':>6s} {'policy':>7s} {'gap':>6s} {'bright':>7s} {'other':>6s}"
          f"  other/bright  goes down: real, grey")
    summary = {}
    for p, xs in by_phase.items():
        s = {k: med([x[k] for x in xs]) for k in ("height", "down", "grey_down", "policy_down", "to_policy", "jitter",
                                                    "other")}
        s["went_down"] = sum(x["went_down"] for x in xs)
        s["grey_went_down"] = sum(x["grey_went_down"] for x in xs)
        summary[p] = s
        print(f"{p:9s} {s['height']:6.1f} {s['down']:6.2f} {s['grey_down']:6.2f} {s['policy_down']:7.2f} "
              f"{s['to_policy']:6.2f} {s['jitter']:7.2f} {s['other']:6.2f}  {s['other'] / max(s['jitter'], 1e-6):12.1f}"
              f"  {s['went_down']}/{len(xs)}, {s['grey_went_down']}/{len(xs)}")
    print("\nheight: the tip over the grasp point (bench measure); down: the student's vertical move (negative = down);"
          "\ngrey: the same on a flat grey picture; policy: the attempt's own (reference only: it drove); gap: student to policy;"
          "\nbright: student, 20% darker/brighter frames; other: student on another attempt's frames."
          "\nother/bright well over 1: the picture is steering it.")
    (out / "report.json").write_text(json.dumps({"phases": summary, "by_phase": by_phase}, indent=1) + "\n")
    sheet(rows, out)
    if (out / "act_drawn.npy").exists():
        paired_report(out)


def sheet(rows, out, per=6):
    """The student's own picture at the three moments for a few attempts, enlarged: what it saw."""
    import cv2
    tiles = []
    for r in rows[:: max(1, len(rows) // per)][:per]:
        f = np.load(out / r["file"])["frames"]
        n = len(f)
        cells = [cv2.resize(cv2.cvtColor(f[min(int(a * (n - 1)), n - 1)], cv2.COLOR_RGB2BGR), (256, 192),
                            interpolation=cv2.INTER_NEAREST) for a, _ in PHASES.values()]
        row = np.concatenate(cells, 1)
        cv2.putText(row, f"{r['spot']} {'pick' if r['picked'] else 'miss'}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
        tiles.append(row)
    if tiles:
        cv2.imwrite(str(out / "sheet.png"), np.concatenate(tiles, 0))


def drawn_sheet(out, jobs, pictures, per=8, drawn=3):
    """Rows of moments: the real picture, then the first drawn ones of the same moment, enlarged."""
    import cv2
    if not jobs:
        return
    rows = []
    k = len(MOMENTS)
    picks = sorted({min(len(jobs) - 1, (a * max(1, len(jobs) // per)) // k * k + a % k) for a in range(per)})
    for i in picks:                     # attempts spread over the list, the moments taken in turn
        j = jobs[i]
        real = np.load(out / j["file"])["frames"][j["steps"][1]]
        cells = [real] + [pictures[i, d, 3:].transpose(1, 2, 0) for d in range(min(drawn, pictures.shape[1]))]
        row = np.concatenate([cv2.resize(cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_RGB2BGR), (256, 192),
                                         interpolation=cv2.INTER_NEAREST) for c in cells], 1)
        cv2.putText(row, f"{j['spot']} {j['moment']}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        rows.append(row)
    if rows:
        cv2.imwrite(str(out / "drawn_sheet.png"), np.concatenate(rows, 0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("prepare", "moments", "act", "report"))
    p.add_argument("out")
    p.add_argument("--sessions", nargs="+", default=list(FACE_DOWN))
    p.add_argument("--sessions-dir", help="where the sessions are (default: the main checkout's sessions/)")
    p.add_argument("--checkpoint")
    p.add_argument("--table", choices=("config", "touched"), default="config",
                   help="prepare: the height input over config's table at each session's commit, or over the touched mat "
                        "as the arm reads it (sim_twin/assets/touched_table.json), for a student trained there; only "
                        "sessions recorded on the mat as touched on 2026-12-21 match it")
    a = p.parse_args()
    out = Path(a.out)
    if a.what == "prepare":
        out.mkdir(parents=True, exist_ok=True)
        from sim_twin import spec
        prepare(out, a.sessions, a.sessions_dir, tuple(spec.touched_readings_plane()) if a.table == "touched" else None)
    elif a.what == "moments":
        moments(out, a.sessions_dir)
    elif a.what == "act":
        if not a.checkpoint:
            p.error("act needs --checkpoint")
        act(out, a.checkpoint)
    else:
        report(out)


if __name__ == "__main__":
    main()
