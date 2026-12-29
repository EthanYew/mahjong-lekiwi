"""The tile detector's data and scores: the frames each RealSense scan looked at, which of them it
struggled with, pre-labelled exports for Roboflow, and scoring a detector on the exam.

A scan's folder (sessions/<session>/scans/<n>_<label>/, save_scan) holds f0.jpg ... f4.jpg (the colour
frames YOLO saw), depth.npz (the last frame's filtered depth: raw z16 and depth_scale_m) and reads.json
(the class names, the image size, and every box YOLO found in each frame down to
config.DETECTION_SAVE_CONFIDENCE; boxes below config.DETECTION_CONFIDENCE never became tiles).

The exam is labelled frames of the current scene that are never trained on: whole capture sessions
listed in data/detector_exam.json (a scan's 5 frames are near copies, so a session is split as one).
Exported frames are named <session>__<scan>__f<i>.jpg; Roboflow keeps that stem (as
<stem>_jpg.rf.<hash>.jpg), so original_name() finds a labelled frame's session again, and that is how
exam frames are kept out of training. Scores are per frame, while the live scan votes over 5 frames
(perception.merge_tiles), so the exam is harsher than the bench; and Roboflow re-encodes its copies of
the frames, which alone cost the July weights ~8% of their confident boxes (2026-10-28).
"""
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from . import config
from .interventions import SCAN_MEMORY
from .session import is_sim, read_events  # noqa: F401 (is_sim: callers use detector.is_sim)

# the deployed detector's classes (assets/tile_detector.pt), for the sim and tests
TILE_NAMES = ["1B", "1C", "1D", "1F", "2B", "2C", "2D", "2F", "3B", "3C", "3D", "3F", "4B", "4C", "4D", "4F",
              "5B", "5C", "5D", "6B", "6C", "6D", "7B", "7C", "7D", "8B", "8C", "8D", "9B", "9C", "9D",
              "EW", "GD", "NW", "RD", "SW", "WD", "WW"]
LOW_CONFIDENCE = 0.7        # a tile whose best read is below this is worth labelling
CLUSTER_PX = 12             # boxes this close (centres), across a scan's frames, are one tile (~24x18px)
MATCH_IOU = 0.5             # a detection and a labelled tile overlapping this much are the same tile
SEP = "__"                  # <session>__<scan>__f<i>


def weights_id(path=None):
    """<file stem>@<first 8 of its sha256>: which detector ran, as data/detector_eval/ names its scores. None if there's no
    such file."""
    path = Path(path or config.TILE_DETECTOR)
    return f"{path.stem}@{hashlib.sha256(path.read_bytes()).hexdigest()[:8]}" if path.exists() else None


def wrong_rate_bound(wrong, n, confidence=0.95):
    """The exact (Clopper-Pearson) upper bound on a rate seen `wrong` times in `n`: with 0 in n, ~3/n."""
    if wrong >= n:
        return 1.0

    def at_most(p):         # P(X <= wrong) for X ~ Binomial(n, p)
        return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(wrong + 1))
    lo, hi = wrong / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if at_most(mid) > 1 - confidence else (lo, mid)
    return hi


# --- scans ---

def save_scan(folder, frames, names, intrinsics=None, T_cam_to_base=None):
    """Write a scan's frames ([{"color", "boxes", "depth"?, "depth_scale_m"?}]) to `folder`. With the camera's intrinsics and
    hand-eye transform, a point on the table can be found in the frames later (back_labels: pre-labels for a face-down layout)."""
    import cv2
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        cv2.imwrite(str(folder / f"f{i}.jpg"), frame["color"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    depths = [f for f in frames if f.get("depth") is not None]
    if depths:
        np.savez_compressed(folder / "depth.npz", depth=depths[-1]["depth"], depth_scale_m=depths[-1]["depth_scale_m"])
    h, w = frames[0]["color"].shape[:2]
    camera = {**({"intrinsics": dict(intrinsics)} if intrinsics else {}),
              **({"T_cam_to_base": np.asarray(T_cam_to_base).tolist()} if T_cam_to_base is not None else {})}
    (folder / "reads.json").write_text(json.dumps({"names": list(names), "size": [w, h], **camera,
                                                   "frames": [f["boxes"] for f in frames]}) + "\n")


def save_session_scan(realsense, session, scan_n, label):
    """The frames `realsense` just scanned into session/scans/<n>_<label>/. Returns {"frames": that folder,
    relative to the session} for the scan's `detections` event, or {} if it kept none."""
    if not getattr(realsense, "last_frames", None):
        return {}
    folder = session.dir / "scans" / f"{scan_n:03d}_{label}"
    save_scan(folder, realsense.last_frames, realsense.names, getattr(realsense, "intrinsics", None),
              getattr(realsense, "T_cam_to_base", None))
    return {"frames": str(folder.relative_to(session.dir))}


def log_scan(realsense, session, scan_n, label, **fields):
    """Detect tiles, save the scan's frames (save_session_scan) and log it as a `detections` event. Returns
    (tiles, the event)."""
    tiles = realsense.detect_tiles()
    frames = save_session_scan(realsense, session, scan_n, label)
    event = session.event("detections", label=label, scan=scan_n, **fields, **frames, **SCAN_MEMORY,
                          tiles=[{k: t[k] for k in ("tile_name", "xy", "confidence", "reads", "box_px", "pixel", "votes", "frames_seen") if k in t}
                                 for t in tiles], faint=realsense.faint,
                          **({"low_backs": realsense.low_backs} if realsense.low_backs else {}))
    return tiles, event


def load_reads(folder):
    return json.loads((Path(folder) / "reads.json").read_text())


def _centre(xyxy):
    return ((xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2)


def cluster_tiles(frames, radius_px=CLUSTER_PX):
    """One entry per physical tile across a scan's frames: [{"centre", "reads": [(frame, box)]}]. Boxes
    join by centre, whatever their name: one tile read as two names is still one tile."""
    tiles = []
    for i, boxes in enumerate(frames):
        for box in boxes:
            c = _centre(box["xyxy"])
            near = min(tiles, key=lambda t: np.hypot(t["centre"][0] - c[0], t["centre"][1] - c[1]), default=None)
            if near is not None and np.hypot(near["centre"][0] - c[0], near["centre"][1] - c[1]) <= radius_px:
                near["reads"].append((i, box))
            else:
                tiles.append({"centre": c, "reads": [(i, box)]})
    return tiles


def scan_issues(reads, confident=config.DETECTION_CONFIDENCE, low=LOW_CONFIDENCE):
    """What a scan's frames show the detector struggling with: (Counter of issues, frame to label).
    flicker: a tile given more than one name above the cut. dropout: a tile above the cut in some frames
    but not others. low: a tile whose best read is below `low` (below the cut it was never reported).
    The frame to label is where those tiles read lowest together (unseen counts as 0)."""
    frames = reads["frames"]
    issues, totals = Counter(), np.zeros(len(frames))
    for tile in cluster_tiles(frames):
        sure = [(i, b) for i, b in tile["reads"] if b["confidence"] >= confident]
        best = max(b["confidence"] for _, b in tile["reads"])
        found = []
        if len({b["tile_name"] for _, b in sure}) > 1:
            found.append("flicker")
        if sure and len({i for i, _ in sure}) < len(frames):
            found.append("dropout")
        if best < low:
            found.append("low")
        if found:
            issues.update(found)
            totals += [max((b["confidence"] for i, b in tile["reads"] if i == k), default=0.0) for k in range(len(frames))]
    return issues, int(np.argmin(totals)) if issues else 0


# --- names: an exported frame keeps its session through a Roboflow round trip ---

def frame_stem(session, scan, frame):
    return SEP.join([session, scan, f"f{frame}"])


def original_name(filename):
    """The exported stem of a frame, before or after Roboflow ("<stem>_jpg.rf.<hash>.jpg" -> "<stem>")."""
    name = Path(filename).name
    if ".rf." not in name:
        return Path(name).stem
    stem = name.split(".rf.")[0]
    for ext in ("_jpg", "_jpeg", "_png"):
        if stem.endswith(ext):
            return stem[:-len(ext)]
    return stem


def session_of(filename):
    """The session an exported frame came from, or None (e.g. the July frames of the old dataset)."""
    stem = original_name(filename)
    return stem.split(SEP)[0] if SEP in stem else None


def shared_tiles(a, b):
    """The share of labelled frame a's tiles that b has under the same name, centres within half a tile."""
    if not a:
        return 0.0
    hits = 0
    for x in a:
        (cx, cy), r = _centre(x["xyxy"]), (x["xyxy"][2] - x["xyxy"][0]) / 2
        hits += any(y["tile_name"] == x["tile_name"] and abs(_centre(y["xyxy"])[0] - cx) < r
                    and abs(_centre(y["xyxy"])[1] - cy) < r for y in b)
    return hits / len(a)


def scenes(frames, share=0.6):
    """A scene number for each labelled frame ([[box]]): frames sharing `share` of their tiles both ways are
    one scene, and so on transitively. The July frames were each shot at 4 exposures, so a split by image
    put the same scene in train and valid (134 of v4's 182 valid frames had a train twin)."""
    parent = list(range(len(frames)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(frames)):
        for j in range(i):
            if root(i) != root(j) and min(shared_tiles(frames[i], frames[j]), shared_tiles(frames[j], frames[i])) >= share:
                parent[root(i)] = root(j)
    return [root(i) for i in range(len(frames))]


# --- the exam ---

def load_exam(path=None):
    path = path or config.DETECTOR_EXAM
    return json.loads(path.read_text()) if path.exists() else {"sessions": {}}


def add_exam_session(session_name, conditions, note="", path=None):
    """List a session's frames as exam frames (never trained on)."""
    path = path or config.DETECTOR_EXAM
    exam = load_exam(path)
    exam["sessions"][session_name] = {"added": datetime.now().isoformat(timespec="seconds"),
                                      "conditions": conditions, "note": note}
    path.write_text(json.dumps(exam, indent=2) + "\n")
    return exam


def exam_frames(paths, exam=None):
    """The paths (images or labels) that are exam frames."""
    sessions = (exam or load_exam())["sessions"]
    return [p for p in paths if session_of(p) in sessions]


# --- mining: which frames of past sessions to label ---

def mine(session_dir, everything=False):
    """A session's frames worth labelling: [{"session", "scan", "folder", "frame", "reasons", "conditions"}].
    A scan with issues (scan_issues), or one a person called a detection glitch, gives its shakiest
    frame. everything=True also takes frame 0 of every other scan: plain frames of the current scene."""
    session_dir = Path(session_dir)
    events = read_events(session_dir)
    glitches = {e.get("scan") for e in events
                if e["type"] == "scan_review" and "scan_glitch" in (e.get("kinds") or [])}
    rows, conditions = [], {}
    for e in events:
        if e["type"] in ("session_start", "conditions_changed"):
            conditions = e.get("conditions") or {}
        if e["type"] != "detections" or not e.get("frames"):
            continue
        folder = session_dir / e["frames"]
        if not (folder / "reads.json").exists():
            continue
        issues, frame = scan_issues(load_reads(folder))
        reasons = [f"{k}:{n}" for k, n in sorted(issues.items())] + (["glitch"] if e.get("scan") in glitches else [])
        if reasons or everything:
            rows.append({"session": session_dir.name, "scan": folder.name, "folder": folder,
                         "frame": frame if reasons else 0, "reasons": reasons, "conditions": conditions})
    return rows


def yolo_lines(boxes, names, size):
    """Boxes as YOLO label lines: "<class> <cx> <cy> <w> <h>", normalised to the image size."""
    w, h = size
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        lines.append(f"{names.index(b['tile_name'])} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def read_yolo_labels(path, names, size):
    """[{"tile_name", "xyxy"}] from a YOLO label file: boxes, or polygons (scored by their bounding box)."""
    w, h = size
    boxes = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, values = int(parts[0]), [float(v) for v in parts[1:]]
        if len(values) == 4:
            cx, cy, bw, bh = values
            xyxy = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        else:
            xs, ys = np.array(values[0::2]) * w, np.array(values[1::2]) * h
            xyxy = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        boxes.append({"tile_name": names[cls], "xyxy": xyxy})
    return boxes


def manifest_path(out_dir):
    """Why each exported frame was picked: beside the export, so the upload folder is only the dataset."""
    return Path(out_dir).parent / f"{Path(out_dir).name}_manifest.csv"


def back_labels(reads, spots_xy, face_boxes):
    """Pre-labels for tiles laid green side up on a layout's spots (mine_frames.py --backs-layout): a back box at each spot's
    tile outline, projected into the frame with the scan's own camera (reads.json's intrinsics and T_cam_to_base), except
    where a face box already covers the spot (a face-up tile there). The detector of the day can't see backs, so these are
    the only boxes they get before a person corrects them in Roboflow. Scans saved before 2026-11-13 have no camera: None."""
    from .layout import table_to_pixel, tile_corners
    if "intrinsics" not in reads or "T_cam_to_base" not in reads:
        return None
    T = np.array(reads["T_cam_to_base"])
    boxes = []
    for x, y in spots_xy:
        corners = table_to_pixel(tile_corners(x, y, 0.0), reads["intrinsics"], T)
        (u0, v0), (u1, v1) = corners.min(axis=0), corners.max(axis=0)
        box = [round(float(c), 1) for c in (u0, v0, u1, v1)]
        if not any(iou(box, f["xyxy"]) >= BACK_FACE_IOU for f in face_boxes):
            boxes.append({"tile_name": config.BACK, "confidence": 0.0, "xyxy": box})
    return boxes


BACK_FACE_IOU = 0.3     # a face box overlapping a spot's outline this much: that spot's tile is face up


def export(rows, out_dir, split="train", back_spots=None):
    """A pre-labelled batch for Roboflow, laid out as Roboflow's own YOLO export (which it imports back
    with its class names; a bare images/ + labels/ folder was refused for want of a label map):
    out_dir/<split>/images/<session>__<scan>__f<i>.jpg, the detector's own boxes above the cut in
    out_dir/<split>/labels/, and data.yaml (split paths, nc, names). The manifest goes beside the folder
    (manifest_path). back_spots: [(x, y)] where tiles lay green side up (back_labels): the label map gains the back class.
    Returns the number of frames."""
    out_dir = Path(out_dir)
    images, labels = out_dir / split / "images", out_dir / split / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    names = None
    with open(manifest_path(out_dir), "w", newline="") as f:
        manifest = csv.writer(f)
        manifest.writerow(["file", "session", "scan", "frame", "reasons", "lighting"])
        for row in rows:
            reads = load_reads(row["folder"])
            if names is None:
                source = reads["names"]
                names = source + [config.BACK] if back_spots is not None and config.BACK not in source else source
            elif reads["names"] != source:
                raise SystemExit(f"{row['folder']}: a detector with other class names than the rest — export it apart")
            stem = frame_stem(row["session"], row["scan"], row["frame"])
            boxes = one_box_per_tile([b for b in reads["frames"][row["frame"]]
                                      if b["confidence"] >= config.DETECTION_CONFIDENCE])
            if back_spots is not None:
                backs = back_labels(reads, back_spots, boxes)
                if backs is None:
                    raise SystemExit(f"{row['folder']}: saved without its camera (before 2026-11-13), so the layout's spots "
                                     "can't be found in it: capture the face-down frames again")
                boxes += backs
            shutil.copy(Path(row["folder"]) / f"f{row['frame']}.jpg", images / f"{stem}.jpg")
            lines = yolo_lines(boxes, names, reads["size"])
            (labels / f"{stem}.txt").write_text("".join(line + "\n" for line in lines))
            manifest.writerow([f"{stem}.jpg", row["session"], row["scan"], row["frame"], " ".join(row["reasons"]),
                               lighting(row["conditions"])])
    (out_dir / "data.yaml").write_text(data_yaml(names or []))
    return len(rows)


def one_box_per_tile(boxes, min_iou=0.5):
    """The most confident of overlapping boxes. The detector suppresses overlaps only within a name, so one
    tile can come out as 5B and 7B at once; both went into the pre-labels, and correcting one in Roboflow
    left the other behind (5 tiles of 2026-10-27's training and exam frames)."""
    kept = []
    for box in sorted(boxes, key=lambda b: -b["confidence"]):
        if not any(iou(k["xyxy"], box["xyxy"]) >= min_iou for k in kept):
            kept.append(box)
    return kept


def data_yaml(names):
    """data.yaml as Roboflow writes it in its YOLO exports."""
    return ("train: ../train/images\nval: ../valid/images\ntest: ../test/images\n\n"
            f"nc: {len(names)}\nnames: [{', '.join(repr(str(n)) for n in names)}]\n")


def lighting(conditions):
    from .offline_eval import lighting as label
    return label(conditions)


# --- scoring ---

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(truth, said, min_iou=MATCH_IOU):
    """Pair the detector's boxes (`said`) with the labelled tiles (`truth`) by overlap, most confident
    first, names aside: (pairs [(truth box, said box)], missed truth boxes, extra said boxes)."""
    free, pairs, extra = list(truth), [], []
    for box in sorted(said, key=lambda b: -b.get("confidence", 1.0)):
        best = max(free, key=lambda t: iou(t["xyxy"], box["xyxy"]), default=None)
        if best is not None and iou(best["xyxy"], box["xyxy"]) >= min_iou:
            free.remove(best)
            pairs.append((best, box))
        else:
            extra.append(box)
    return pairs, free, extra


def score(images, ignore=()):
    """images: [{"truth": boxes, "said": boxes, "group": label}] -> {group: tally}, with "all" too. A tally:
    frames, tiles (labelled), found, named_right, missed, extra (boxes on no tile), mixups {(true, said): n},
    missed_names {true: n}. Tiles named in `ignore` (e.g. the flowers) are matched like any other, then
    left out: their boxes count for nothing, while another tile called by an ignored name is still a mix-up."""
    tallies = defaultdict(lambda: {"frames": 0, "tiles": 0, "found": 0, "named_right": 0, "missed": 0, "extra": 0,
                                   "mixups": Counter(), "missed_names": Counter(), "labelled": Counter(),
                                   "extra_names": Counter(), "face_up_frames": 0, "face_up_false_backs": 0})
    for image in images:
        pairs, missed, extra = match(image["truth"], image["said"])
        if ignore:
            ignored = [t for t in image["truth"] if t["tile_name"] in ignore]
            pairs = [(t, s) for t, s in pairs if t["tile_name"] not in ignore]
            missed = [t for t in missed if t["tile_name"] not in ignore]
            extra = [s for s in extra if not any(iou(t["xyxy"], s["xyxy"]) > 0.1 for t in ignored)]
        truth = [t for t in image["truth"] if t["tile_name"] not in ignore]
        for group in dict.fromkeys(["all", image.get("group", "all")]):
            t = tallies[group]
            t["frames"] += 1
            t["tiles"] += len(truth)
            t["found"] += len(pairs)
            t["missed"] += len(missed)
            t["extra"] += len(extra)
            for true, said in pairs:
                if true["tile_name"] == said["tile_name"]:
                    t["named_right"] += 1
                else:
                    t["mixups"][(true["tile_name"], said["tile_name"])] += 1
            t["missed_names"].update(b["tile_name"] for b in missed)
            t["labelled"].update(b["tile_name"] for b in truth)
            t["extra_names"].update(b["tile_name"] for b in extra)
            if not any(b["tile_name"] == config.BACK for b in image["truth"]):     # the false-backs gate's frames
                t["face_up_frames"] += 1
                t["face_up_false_backs"] += (sum(b["tile_name"] == config.BACK for b in extra)
                                             + sum(s["tile_name"] == config.BACK for _, s in pairs))
    return dict(tallies)


def exam_set(exam_dir):
    """(image path, label path, names) for every labelled image of a YOLO-format export (any split folders:
    Roboflow's train/valid/test, or images/ and labels/)."""
    import yaml
    exam_dir = Path(exam_dir)
    names = yaml.safe_load((exam_dir / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    out = []
    for image in sorted(p for p in exam_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        if image.parent.name == "images" and label.exists():
            out.append((image, label, names))
    return out


def dedupe(boxes, min_iou=0.8):
    """Labels without duplicates (a second box of the same name on the same tile, as a slip in Roboflow
    leaves): (kept, dropped)."""
    kept, dropped = [], []
    for box in boxes:
        twin = any(k["tile_name"] == box["tile_name"] and iou(k["xyxy"], box["xyxy"]) >= min_iou for k in kept)
        (dropped if twin else kept).append(box)
    return kept, dropped


def exam_images(exam_dir, predict, exam=None, by=None, confident=config.DETECTION_CONFIDENCE):
    """The exam frames under exam_dir with their labels and `predict`'s boxes (BGR image -> boxes, as
    perception.run_detector) at the cut: ([{"frame", "size", "truth", "said", "group"}], frames left out because they
    aren't exam frames, [(frame, duplicate label)] merged away). by: None, "lighting" or "session"."""
    import cv2
    exam = exam or load_exam()
    images, outside, duplicates = [], [], []
    for image_path, label_path, names in exam_set(exam_dir):
        session = session_of(image_path)
        if session not in exam["sessions"]:
            outside.append(image_path)
            continue
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        group = {"lighting": lambda: lighting(exam["sessions"][session].get("conditions")),  # noqa: B023 called just below
                 "session": lambda: session}.get(by, lambda: "all")()  # noqa: B023
        truth, dropped = dedupe(read_yolo_labels(label_path, names, (w, h)))
        duplicates += [(image_path, b) for b in dropped]
        images.append({"frame": image_path, "size": (w, h), "truth": truth, "group": group,
                       "said": [b for b in predict(image) if b["confidence"] >= confident]})
    return images, outside, duplicates


def summary(tally):
    """A tally as plain numbers and rates (for a scores file), with the back gate's numbers (back_numbers) and the face
    tiles' own scores (faces: the backs left out, so weights without the back class compare fairly on names)."""
    tiles, found = tally["tiles"], tally["found"]
    out = {"frames": tally["frames"], "tiles": tiles, "found": found, "named_right": tally["named_right"],
           "missed": tally["missed"], "extra": tally["extra"],
           "found_rate": found / tiles if tiles else None,
           "named_right_rate": tally["named_right"] / found if found else None,
           "right_rate": tally["named_right"] / tiles if tiles else None,     # found and named right
           "mixups": [[t, s, n] for (t, s), n in tally["mixups"].most_common()],
           "missed_names": dict(tally["missed_names"].most_common())}
    if "labelled" in tally:
        backs = back_numbers(tally)
        faces_n = tiles - backs["labelled"]
        faces_found = found - backs["boxed"]
        faces_right = tally["named_right"] - backs["called_back"]
        out["backs"] = backs
        out["faces"] = {"tiles": faces_n, "found": faces_found, "named_right": faces_right,
                        "found_rate": faces_found / faces_n if faces_n else None,
                        "named_right_rate": faces_right / faces_found if faces_found else None,
                        "right_rate": faces_right / faces_n if faces_n else None}
    return out


# --- the back class's gate (docs/usage.md "Teaching the detector tile backs") ---

BACKS_FOUND_GATE = 0.95           # face down (exam A): at least this share of the labelled backs boxed and called back
FALSE_BACKS_PER_FRAME_GATE = 0.2  # face up: at most 1 false back per 5 frames


def back_numbers(tally):
    """The back gate's two numbers from a tally (score). Backs found: of the labelled backs, how many got a box (`boxed`,
    whatever its name) and how many a box called back (`called_back`, what the gate reads: a back boxed as 5C is a tile
    with a wrong name). False backs: boxes called back on no tile (`extra`) plus face tiles read as back (`faces_read_as_back`);
    the gate's rate is per face-up frame (no back labelled), counting only theirs, since an exam session holds both kinds."""
    labelled = tally["labelled"][config.BACK]
    boxed = labelled - tally["missed_names"][config.BACK]
    called_back = boxed - sum(n for (t, _), n in tally["mixups"].items() if t == config.BACK)
    extra = tally["extra_names"][config.BACK]
    faces_as_back = sum(n for (t, s), n in tally["mixups"].items() if s == config.BACK and t != config.BACK)
    face_up = tally["face_up_frames"]
    return {"labelled": labelled, "boxed": boxed, "called_back": called_back,
            "found_rate": called_back / labelled if labelled else None,
            "false": extra + faces_as_back, "extra": extra, "faces_read_as_back": faces_as_back,
            "face_up_frames": face_up, "face_up_false": tally["face_up_false_backs"],
            "false_per_frame": tally["face_up_false_backs"] / face_up if face_up else None}


# --- a back's centre against a face's: tiles flipped in place between two scans ---

FLIP_RADIUS_PX = 12           # a labelled face and back this close, a scan apart, are one tile flipped in place (~half a tile)
NATIVE_SIZE = (848, 480)      # the RealSense frame FLIP_RADIUS_PX is measured in
CENTRE_GATE_M = 0.002         # the median back-minus-face offset, along x and along y, must be within this
CENTRE_MIN_PAIRS = 8          # ...over at least this many flipped tiles the detector boxed both ways
CENTRE_SPREAD_M = 0.004       # and 90% of tiles within this, once the hand's own move (the labels') is taken out: set after
                              # seeing backs_v3's 3.1mm (2026-11-16), to catch a detector whose backs scatter about the face


def scan_of(filename):
    """(session, scan folder, frame number) of an exported frame (<session>__<NNN_label>__f<i>), or None."""
    parts = original_name(filename).split(SEP)
    if len(parts) != 3 or not parts[1][:3].isdigit() or not parts[2][1:].isdigit():
        return None
    return parts[0], parts[1], int(parts[2][1:])


def _scan_camera(session, scan_folder, sessions_dir):
    folder = Path(sessions_dir) / session / "scans" / scan_folder
    if not (folder / "reads.json").exists():
        return None
    reads = load_reads(folder)
    return reads if "intrinsics" in reads and "T_cam_to_base" in reads else None


def _on_table(centre, size, reads):
    """A frame's pixel (in a frame of `size`) as a point on the tile-top plane, with the scan's own camera."""
    from .layout import pixel_to_table
    sx, sy = reads["size"][0] / size[0], reads["size"][1] / size[1]
    return pixel_to_table([[centre[0] * sx, centre[1] * sy]], reads["intrinsics"], np.array(reads["T_cam_to_base"]))[0][:2]


def flips(images):
    """The tiles flipped in place across the exam frames (exam_images): a labelled face in one scan and a labelled back
    within FLIP_RADIUS_PX (in 848x480 pixels, whatever size the export was) in the scan exported just before or after it
    in the same session (scans not exported in between are skipped over: mine_frames exports every scan of an exam
    session), as capture_frames' "scan it face up, then flip it in place" leaves. One frame per scan (its
    lowest numbered) and each face used once, so a tile counts once. [(face image, face label, back image, back label)]."""
    by_scan = {}
    for image in images:
        key = scan_of(image["frame"])
        if key and ((key[0], key[1]) not in by_scan or key[2] < scan_of(by_scan[key[:2]]["frame"])[2]):
            by_scan[key[:2]] = image
    order = defaultdict(list)
    for session, scan in sorted(by_scan):
        order[session].append(scan)

    def native(image, xyxy):
        (cx, cy), (w, h) = _centre(xyxy), image["size"]
        return cx * NATIVE_SIZE[0] / w, cy * NATIVE_SIZE[1] / h

    out, used = [], set()
    for session, scans in order.items():
        for i, scan in enumerate(scans):
            back_image = by_scan[(session, scan)]
            neighbours = [(session, scans[j]) for j in (i - 1, i + 1) if 0 <= j < len(scans)]
            for back in (t for t in back_image["truth"] if t["tile_name"] == config.BACK):
                bc = native(back_image, back["xyxy"])
                near = [(np.hypot(*np.subtract(native(by_scan[key], t["xyxy"]), bc)), key, k) for key in neighbours
                        for k, t in enumerate(by_scan[key]["truth"]) if t["tile_name"] != config.BACK]
                near = [x for x in near if x[0] <= FLIP_RADIUS_PX and x[1:] not in used]
                if near:
                    _, key, k = min(near, key=lambda x: x[0])
                    used.add((key, k))
                    out.append((by_scan[key], by_scan[key]["truth"][k], back_image, back))
    return out


def moved_sessions(exam=None):
    """The exam sessions marked "tiles_moved" in data/detector_exam.json: their tiles were moved between scans on purpose."""
    return {name for name, entry in (exam or load_exam())["sessions"].items() if entry.get("tiles_moved")}


def back_centres(images, sessions_dir=None, moved=()):
    """Whether the detector puts a back's centre where it puts the same tile's face, on tiles flipped in place (flips): the
    hover and return models are fitted from face detections, so a back sample joins them only if the two agree. For each
    flipped tile the detector boxed both ways (a box called back on the back, any face name on the face), the offset of its
    back box's centre from its face box's on the tile-top plane, through the scan's own camera (reads.json under
    sessions_dir), in mm, and the same offset less the hand's own move as it flipped the tile (the labels' offset).
    centre_verdict reads them. Pairs without a saved camera are counted and left out.
    moved: exam sessions whose tiles were moved between scans on purpose (moved_sessions), as a turned-tile capture's are.
    There the offset as seen measures the hand, so those tiles count only less its move; in_place counts the rest. It's
    declared, not read from the labels: labels that share a detector's bias would look like a hand's move and hide it."""
    sessions_dir = Path(sessions_dir or config.SESSIONS)
    pairs, measured, no_camera, unboxed = flips(images), [], 0, 0
    matched = {}

    def said_for(image, label, back):
        if id(image) not in matched:
            matched[id(image)] = match(image["truth"], image["said"])[0]
        return next((s for t, s in matched[id(image)] if t is label and (s["tile_name"] == config.BACK) == back), None)

    for face_image, face, back_image, back in pairs:
        said_face, said_back = said_for(face_image, face, False), said_for(back_image, back, True)
        if said_face is None or said_back is None:
            unboxed += 1
            continue
        face_reads, back_reads = (_scan_camera(*scan_of(i["frame"])[:2], sessions_dir) for i in (face_image, back_image))
        if face_reads is None or back_reads is None:
            no_camera += 1
            continue
        model = (_on_table(_centre(said_back["xyxy"]), back_image["size"], back_reads)
                 - _on_table(_centre(said_face["xyxy"]), face_image["size"], face_reads))
        labels = (_on_table(_centre(back["xyxy"]), back_image["size"], back_reads)
                  - _on_table(_centre(face["xyxy"]), face_image["size"], face_reads))
        measured.append({"frame": original_name(back_image["frame"]), "session": scan_of(back_image["frame"])[0], "dx_mm": float(model[0] * 1000),
                         "dy_mm": float(model[1] * 1000), "label_dx_mm": float(labels[0] * 1000),
                         "label_dy_mm": float(labels[1] * 1000)})
    out = {"flips": len(pairs), "measured": len(measured), "not_boxed_both_ways": unboxed, "no_camera": no_camera,
           "pairs": measured}
    if measured:
        dx, dy = (np.array([m[k] for m in measured]) for k in ("dx_mm", "dy_mm"))
        hx, hy = (np.array([m[k] - m["label_" + k] for m in measured]) for k in ("dx_mm", "dy_mm"))
        out.update({"median_dx_mm": float(np.median(dx)), "median_dy_mm": float(np.median(dy)),
                    "median_dist_mm": float(np.median(np.hypot(dx, dy))),
                    "p90_dist_mm": float(np.percentile(np.hypot(dx, dy), 90)),
                    "label_median_dx_mm": float(np.median([m["label_dx_mm"] for m in measured])),
                    "label_median_dy_mm": float(np.median([m["label_dy_mm"] for m in measured])),
                    "less_hand_median_dx_mm": float(np.median(hx)), "less_hand_median_dy_mm": float(np.median(hy)),
                    "p90_spread_mm": float(np.percentile(np.hypot(hx, hy), 90))})
        still = [m for m in measured if m["session"] not in moved]
        out["in_place"] = len(still)
        out["in_place_median_dx_mm"], out["in_place_median_dy_mm"] = (
            float(np.median([m[k] for m in still])) if still else None for k in ("dx_mm", "dy_mm"))
    return {**out, **centre_verdict(out)}


def centre_verdict(result):
    """The centre check's verdict on back_centres' numbers, by today's gates: at least CENTRE_MIN_PAIRS tiles; the median
    offset within CENTRE_GATE_M along x and y both as seen, over at least as many tiles of the sessions not marked moved (the labels start
    as a detector's own boxes, so they can share its bias: only this number would show it), and less the hand's move, over
    all of them; 90% of tiles within CENTRE_SPREAD_M less the hand's move. Read again whenever a saved check is used, so a
    check saved under older gates is judged by these (one from before in_place was counted: as seen over all its tiles)."""
    gate, spread = CENTRE_GATE_M * 1000, CENTRE_SPREAD_M * 1000
    seen = "in_place_median" if "in_place" in result else "median"
    medians = [result.get(k) for k in (f"{seen}_dx_mm", f"{seen}_dy_mm", "less_hand_median_dx_mm", "less_hand_median_dy_mm")]
    passes = (result.get("in_place", result.get("measured", 0)) >= CENTRE_MIN_PAIRS and None not in medians
              and all(abs(m) <= gate for m in medians) and result.get("p90_spread_mm", np.inf) <= spread)
    return {"passes": bool(passes), "gate_mm": gate, "spread_gate_mm": spread, "min_pairs": CENTRE_MIN_PAIRS}


def back_centres_path(weights=None, weights_name=None):
    """Where detector_eval.py saves a detector's centre check: by its hash, whatever the file is called, since best.pt is
    checked and then copied to assets/tile_detector.pt."""
    name = weights_name or weights_id(weights)
    return config.DETECTOR_EVAL / f"weights@{name.rsplit('@', 1)[1]}_back_centres.json"


def backs_checked(weights=None, weights_name=None):
    """Whether these weights' back centres pass the check against face centres (back_centres, saved by detector_eval.py,
    judged again by centre_verdict): only then do hover and return samples from a back join the fits. weights_name: the
    weights' id when the caller has it (it hashes the file)."""
    name = weights_name or weights_id(weights)
    if name is None or not back_centres_path(weights_name=name).exists():
        return False
    return centre_verdict(json.loads(back_centres_path(weights_name=name).read_text()))["passes"]

