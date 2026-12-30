"""A video of the twin's bench beside the arm's: the film camera's view (scene.py --film) large, v13's wrist camera on
the arm and in the twin beside it, the same spot, both started when the policy took over. Runs in the repo's env:

    python -m sim_twin.video SIM_SESSION --log full.jsonl --frames FILM_DIR --real REAL_SESSION --out out.mp4 \
        [--attempts 1,11,12] [--cards]

--attempts: the twin's attempts to show (their numbers), in this order; all of them without it. Each is set beside the
real session's v13 attempt at the same spot, same go. --cards adds a title card and a closing scorecard.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim_twin import twin

W, H, FPS = 1440, 900, 30
LEAD, TAIL = 30, 90             # frames of the film before the policy takes over and after it ends
FONTS = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
BG, WHITE, GREY = (18, 20, 24), (240, 240, 240), (160, 165, 175)
GOOD, BAD = (46, 160, 90), (205, 70, 60)


def font(size, bold=False):
    return ImageFont.truetype(FONTS.format("-Bold" if bold else ""), size)


def marks(log):
    """{attempt folder: (first state, last state + 1)} of the policy's run, counting the log's states without its marks."""
    n, spans, start = 0, {}, {}
    for r in map(json.loads, log.read_text().splitlines()):
        if "q" in r:
            n += 1
        elif r["mark"]["at"] == "start":
            start[r["mark"]["attempt"]] = n
        else:
            spans[r["mark"]["attempt"]] = (start[r["mark"]["attempt"]], n)
    return spans, n


def video_frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out.append(cv2.resize(frame, (480, 360))[..., ::-1])
    if not out:
        raise SystemExit(f"no frames in {path}")
    return out


def verdict(a, sim):
    """(label, colour) for an attempt's outcome."""
    if sim:
        bumped = bool(a["truth"] and a["truth"]["bumped"])
    else:
        bumped = not a["clean"] and bool(a.get("success"))
    if not a.get("success"):
        text, colour = "MISSED" + (" + BUMPED" if sim and bumped else ""), BAD
    else:
        text, colour = ("PICKED UP, BUMPED", BAD) if bumped else ("PICKED UP CLEAN", GOOD)
    if a.get("grasp_clearance_m"):         # the jaws' height at the first close, above the grasp point
        text += f", closed {a['grasp_clearance_m'] * 1000:.0f} mm up"
    return (text, colour)


def label(d, xy, text, size=20, fill=WHITE, back=(0, 0, 0), bold=True):
    f = font(size, bold)
    box = d.textbbox(xy, text, font=f)
    d.rectangle((box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6), fill=back)
    d.text(xy, text, font=f, fill=fill)


def compose(film, real_img, sim_img, head, k, sim_done, real_done, real_date):
    canvas = Image.new("RGB", (W, H), BG)
    canvas.paste(film, (0, 120))
    canvas.paste(Image.fromarray(real_img), (960, 120))
    canvas.paste(Image.fromarray(sim_img), (960, 480))
    d = ImageDraw.Draw(canvas)
    d.text((24, 20), "Sim-to-real gap: the same grasping policy (ACT v13) in Isaac and on the arm", font=font(30, True), fill=WHITE)
    d.text((24, 72), head, font=font(22), fill=GREY)
    t = "hovering" if k < 0 else f"policy running  {k / FPS:4.1f} s"
    d.text((W - 300, 72), t, font=font(22), fill=GREY)
    label(d, (16, 136), "ISAAC SIM TWIN (third-person view)")
    label(d, (972, 132), f"REAL ARM: wrist camera ({real_date})", 17)
    label(d, (972, 492), "ISAAC SIM: wrist camera (policy input)", 17)
    if real_done:
        label(d, (972, 446), f"real: {real_done[0]}", 18, back=real_done[1])
    if sim_done:
        label(d, (972, 806), f"sim: {sim_done[0]}", 18, back=sim_done[1])
    d.text((24, 856), "Sim tiles, arm and mat are a model of the bench; the bench code and policy weights are the real ones. "
                      "Clips are matched by spot and synced at policy start.", font=font(17), fill=GREY)
    return np.asarray(canvas)


def card(lines, seconds):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    y = (H - sum(s + 24 for _, s, _ in lines)) // 2
    for text, size, colour in lines:
        f = font(size, size >= 34)
        d.text(((W - d.textlength(text, font=f)) / 2, y), text, font=f, fill=colour)
        y += size + 24
    return [np.asarray(canvas)] * int(seconds * FPS)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, help="the twin's session folder")
    p.add_argument("--log", type=Path, required=True, help="the server's --record log of that session")
    p.add_argument("--frames", type=Path, required=True, help="scene.py --film's frames of that log")
    p.add_argument("--real", type=Path, required=True, help="the real session to set beside it")
    p.add_argument("--attempts", help="the twin's attempt numbers to show, comma-separated")
    p.add_argument("--cards", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    sim = twin.twin_attempts(args.session)
    real = twin.real_attempts(args.real.parent, args.real.name)
    spans, states = marks(args.log)
    go, pairs = {}, {}
    for a in sim:                   # the k-th go at a spot in the twin beside the k-th at it on the arm
        k = go.get(a["spot"], 0)
        go[a["spot"]] = k + 1
        at_spot = [r for r in real if r.get("spot") == a["spot"]]
        pairs[int(a["attempt_dir"].split("_")[0])] = (a, at_spot[min(k, len(at_spot) - 1)], k + 1)
    chosen = [int(v) for v in args.attempts.split(",")] if args.attempts else sorted(pairs)
    d = args.real.name[:8]
    real_date = f"{d[:4]}-{d[4:6]}-{d[6:]}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)],
        stdin=subprocess.PIPE)

    def write(frames):
        for f in frames:
            ffmpeg.stdin.write(f.tobytes())

    def score(rows):
        return (f"picked up {sum(bool(r.get('success')) for r in rows)} of {len(rows)},  "
                f"clean {sum(r['clean'] for r in rows)} of {len(rows)}")

    report = args.session / "twin_report.json"
    ranked = json.loads(report.read_text())["references"][args.real.name]["spearman"] if report.exists() else None
    if args.cards:
        write(card([("One policy, two worlds", 52, WHITE),
                    ("ACT v13 picks face-down mahjong tiles with an SO-101 arm.", 28, GREY),
                    ("Here it runs in an Isaac Lab copy of the bench, beside the real arm at the same spots.", 28, GREY)], 4))
    for n in chosen:
        a, r, which = pairs[n]
        sim_wrist = video_frames(args.session / a["attempt_dir"] / "wrist.mp4")
        real_wrist = video_frames(args.real / r["attempt_dir"] / "wrist.mp4")
        first, end = spans[a["attempt_dir"]]
        length = max(end - first + TAIL, len(real_wrist) + TAIL // 2)
        head = f"Spot {a['spot']}, go {which} at it"
        sim_v, real_v = verdict(a, True), verdict(r, False)
        for k in range(-LEAD, length):
            i = min(max(first + k, 0), states - 1, end + TAIL - 1)
            film = Image.open(args.frames / f"{i:06d}.jpg")
            write([compose(film, real_wrist[min(max(k, 0), len(real_wrist) - 1)],
                           sim_wrist[min(max(k, 0), len(sim_wrist) - 1)], head, k,
                           sim_v if k >= end - first else None, real_v if k >= len(real_wrist) else None, real_date)])
        print(f"{n:3d} {a['spot']:>4}  sim {sim_v[0]:20} real {real_v[0]}", flush=True)
    if args.cards:
        lines = [("The score over the whole round (14 spots, 2 goes each)", 40, WHITE),
                 (f"Real arm ({real_date}):  {score(real)}", 32, WHITE),
                 (f"Isaac sim twin:  {score(sim)}", 32, WHITE)]
        if ranked is not None:
            lines.append((f"How high the jaws close, ranked by spot, sim against real: {ranked:+.2f} (+1 would be the same order)",
                          24, WHITE))
        lines += [("Clean, in sim: held, and no neighbour moved (simulator ground truth). On the arm: no bump marked by a person.",
                   20, GREY), ("One round each: small samples.", 20, GREY)]
        write(card(lines, 9))
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
