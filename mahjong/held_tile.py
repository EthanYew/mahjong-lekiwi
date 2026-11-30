"""Where a held tile sits between the jaws, measured from the wrist camera: low, fine or high on the tile.

The camera is fixed to the gripper, so a held tile shows in the same place on every lift, and the image row of its far
edge says how far along the tile the jaws closed: a smaller row (higher in the picture) is a grip nearer the robot end
("low", the bench's `d`), a larger one a grip past the middle ("high", `u`). The tile is outlined by a small general
segmentation model (MobileSAM, through ultralytics) prompted with the box a held tile always shows in, and the far edge
is the first row where that outline is tile-wide, which leaves out narrower things behind it.

The rows called fine are data/grip_reward.json (the owner's decision, with its evidence), set on the owner's marks in
data/grip_labels.jsonl and re-scored by scripts/grip_report.py. Those are blind marks of wrist frames; where one calls a
bench pickup low or high and the keys pressed at the bench don't say the same, the bench wins (the owner, 2026-11-30: in the
wrist frames grips look worse than they are). Face down only: face-up tiles sit lower in the picture
and have no checked band. A shallow grip (only the top of the tile in the jaws) doesn't show in this measure, and the
owner left it out of the reward.

The weights (assets/mobile_sam.pt, 39MB, not committed) are downloaded by ultralytics on first use.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from . import config

REWARD = config.DATA / "grip_reward.json"
LABELS = config.DATA / "grip_labels.jsonl"
WEIGHTS = config.REPO / "assets" / "mobile_sam.pt"
FRAME = (480, 640)                  # rows, columns of the wrist frame the numbers below are in
BOX = [215, 170, 475, 455]          # where a held tile appears (x1, y1, x2, y2)
COLUMNS = (230, 480)
MIN_RUN_PX, MIN_ROWS = 115, 8       # the far edge: the first MIN_ROWS rows with the outline this wide
ROWS_SEARCHED = (150, 440)
OPEN_PX = 9                         # outline spurs thinner than this are dropped
LOW, FINE, HIGH = "low", "fine", "high"
FACE_DOWN = "down"


def far_edge_of_mask(mask):
    """The far edge's row in a held tile's outline (a FRAME-sized 0/1 mask), or None when nothing tile-wide is in it."""
    mask = cv2.morphologyEx(np.asarray(mask, np.uint8), cv2.MORPH_OPEN, np.ones((OPEN_PX, OPEN_PX), np.uint8))
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not found:
        return None
    tile = np.zeros_like(mask)
    cv2.drawContours(tile, [max(found, key=cv2.contourArea)], -1, 1, -1)
    tile[:, :COLUMNS[0]] = 0
    tile[:, COLUMNS[1]:] = 0
    runs = np.zeros(tile.shape[0])
    for y, row in enumerate(tile):
        ends = np.flatnonzero(np.diff(np.concatenate([[0], row, [0]]).astype(int)))
        if len(ends):
            runs[y] = (ends[1::2] - ends[::2]).max()
    for y in range(*ROWS_SEARCHED):
        if (runs[y:y + MIN_ROWS] >= MIN_RUN_PX).all():
            return y
    return None


class Segmenter:
    """The held tile's outline from MobileSAM; the model loads on the first frame."""

    def __init__(self, weights=WEIGHTS):
        self.weights, self._model = Path(weights), None

    def __call__(self, frame_bgr):
        if self._model is None:
            from ultralytics import SAM
            self._model = SAM(str(self.weights))
        out = self._model.predict(frame_bgr, bboxes=[BOX], verbose=False)[0]
        return None if out.masks is None else out.masks.data[0].cpu().numpy().astype(np.uint8)


def band_segmenter(segment=None):
    """The segmenter, loaded (and the first time downloaded), refused if its weights aren't the ones the grip band was set
    with: the far edge's row is only comparable on those."""
    segment = segment or Segmenter()
    segment(np.zeros((*FRAME, 3), np.uint8))
    if weights_sha(segment.weights) != settings()["segmenter_sha256"]:
        raise SystemExit(f"{segment.weights} isn't the segmenter the grip band was set with (data/grip_reward.json)")
    return segment


def far_edge(frame_bgr, segment):
    """The far edge's row of the tile held in a wrist frame, or None. `segment`: a Segmenter (or any frame -> mask)."""
    if frame_bgr.shape[:2] != FRAME:
        raise ValueError(f"wrist frame is {frame_bgr.shape[1]}x{frame_bgr.shape[0]}, the measure is in {FRAME[1]}x{FRAME[0]}")
    mask = segment(frame_bgr)
    return None if mask is None else far_edge_of_mask(mask)


def last_frame(attempt_folder):
    """The held, lifted frame of a pickup: the last of its wrist.mp4, or None."""
    video = cv2.VideoCapture(str(Path(attempt_folder) / "wrist.mp4"))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, int(video.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
        ok, frame = video.read()
    finally:
        video.release()
    return frame if ok else None


def settings(path=None):
    return json.loads((path or REWARD).read_text())


def judge(edge, side=FACE_DOWN, band=None):
    """"low" / "fine" / "high" for a far edge, or None without one. Face down only (`side`): there's no band for face up."""
    if side != FACE_DOWN:
        raise ValueError("no grip band for face-up tiles yet: they sit lower in the picture (data/grip_reward.json)")
    if edge is None:
        return None
    band = band or settings()["face_down"]
    return LOW if edge < band["low_px"] else HIGH if edge > band["high_px"] else FINE


def weights_sha(path=WEIGHTS):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def marked_attempts(rows):
    """One row per attempt from the labels: the first time it was marked, repeats and "can't tell" left out. A later sheet
    that showed an attempt again (to test a stricter rule for shallow) doesn't change what it first said."""
    first = {}
    for row in sorted(rows, key=lambda r: (r["sheet"], r["card"])):
        if not row["repeat"]:
            first.setdefault((row["session"], row["attempt_dir"]), row)
    return [r for r in first.values() if r["marks"] != ["unsure"]]


def grip_marks(row):
    """The grips ({"low", "high"} or empty) a labelled card counts as. A blind low or high on a bench pickup that the bench's
    own keys (row["bench"]; None for a demo, which has none) don't match gives way to the bench's. A blind mark that said
    neither stands, whatever the bench said."""
    blind = {m for m in row["marks"] if m in (LOW, HIGH)}
    bench = row.get("bench")
    return blind if not blind or bench is None else set(bench)


def faulty(marks):
    """A mark the reward counts against: low or high. Shallow isn't scored."""
    return LOW in marks or HIGH in marks


def agreement(rows, band):
    """The band against face-down marks, the bench overriding (grip_marks): {"bad": attempts marked low or high,
    "bad_passed": of those, inside the band, "good": the others, "good_rejected": of those, outside it}."""
    rows = [r for r in marked_attempts(rows) if r["side"] == FACE_DOWN and r["edge"] is not None]
    bad = [r for r in rows if grip_marks(r)]
    good = [r for r in rows if not grip_marks(r)]
    return {"bad": len(bad), "bad_passed": sum(judge(r["edge"], band=band) == FINE for r in bad),
            "good": len(good), "good_rejected": sum(judge(r["edge"], band=band) != FINE for r in good)}
