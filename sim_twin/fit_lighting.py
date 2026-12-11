"""A session's light for the twin, fitted to its wrist frames: where the key light comes from, how hard it is, and how
much fill. For paired.py: the twin rendered one light for every session, and the real tile sides were brighter than the
mat in daylight (x1.35) and about as bright in the evening, where the twin had them at x0.97 in both.

    python -m sim_twin.fit_lighting jobs PAIRED_OUT          # lerobot env: a few moments per session, and the lights
    python -m sim_twin.fit_lighting render PAIRED_OUT        # lerobot env: runs scene.py once per light (Isaac)
    python -m sim_twin.fit_lighting score PAIRED_OUT         # lerobot env: the best light per session -> lighting.json

Fitted on its own moments (attempts the gate also uses, but on picture statistics, not on v13's plans), so the gate is
not tuned on itself. What is compared, after the twin frame is brought to the real one's mean brightness (the camera's
auto exposure): the tile sides' and tops' brightness against the mat's, and the frame's large-scale light and shadow
(its brightness blurred by 25 px, correlated), the jaws left out.
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim_twin import paired, probe  # noqa: E402
from sim_twin import wrist_overlay as wo  # noqa: E402

FIT_SPOTS = ("S2", "S6", "S9", "S13")
FIT_PHASES = ("hover", "preclose")
AZIMUTHS = range(0, 360, 45)
ELEVATIONS = (30, 60)
FILL_SHARES = (0.15, 0.5)           # of the light reaching a level surface, from the dome
LEVEL_KEY = 3000.0                  # a key of this many units at 90 degrees, with no dome, makes the mat about as
DOME_PER_KEY = 0.33                 # bright as the real; a dome gives about this per unit of key (test render, 12-11)
ISAAC = Path.home() / "IsaacLabTutorial/.venv/bin/python"


def candidates():
    """{name: lighting} over the grid. The key's intensity is set so a level surface gets the same light whatever the
    elevation and fill, so only the direction and balance change."""
    out = {}
    for az, el, share in itertools.product(AZIMUTHS, ELEVATIONS, FILL_SHARES):
        key = LEVEL_KEY * (1 - share) / np.sin(np.radians(el))
        out[f"az{az:03d}_el{el}_fill{int(share * 100)}"] = {
            "key": {"azimuth_deg": az, "elevation_deg": el, "intensity": round(float(key), 1), "angle_deg": 1.0},
            "fill": round(LEVEL_KEY * share / DOME_PER_KEY, 1)}
    return out


def fit_jobs(out):
    for session in paired.SESSIONS_USED:
        rows = json.loads((out / session / "jobs.json").read_text())
        first = {}
        for r in rows:
            first.setdefault(r["spot"], r["attempt"])
        keep = [r for r in rows if r["spot"] in FIT_SPOTS and r["phase"] in FIT_PHASES and r["attempt"] == first[r["spot"]]]
        d = out / "lighting" / session
        d.mkdir(parents=True, exist_ok=True)
        (d / "jobs.json").write_text(json.dumps(keep, indent=1) + "\n")
        for name, lighting in candidates().items():
            (d / name).mkdir(exist_ok=True)
            (d / name / "lighting.json").write_text(json.dumps(lighting) + "\n")
            (d / name / "jobs.json").write_text(json.dumps(keep) + "\n")
        print(f"{session}: {len(keep)} moments, {len(candidates())} lights in {d}")


def render(out, only=None, redo=False):
    for session in paired.SESSIONS_USED:
        d = out / "lighting" / session
        for name in sorted(candidates()):
            if only and not name.startswith(only):
                continue
            if not redo and len(list((d / name).glob("*_sim.png"))) == len(json.loads((d / "jobs.json").read_text())):
                continue
            cmd = [str(ISAAC), "-m", "sim_twin.scene", "--wrist-jobs", str(d / name / "jobs.json"), "--layout",
                   str(out / session / "twin_layout.json"), "--renderer", "ovrtx", "--lighting", str(d / name / "lighting.json")]
            if (out / "base.json").exists():
                cmd += ["--base", str(out / "base.json")]
            with open(d / name / "render.log", "w") as log:
                code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=600).returncode
            print(f"{session[:8]} {name}: exit {code}", flush=True)


def luminance(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def stats(img):
    """(side / mat, top / mat) brightness, as paired's tile masks find them."""
    tops = probe.tile_mask(img, grow=(1, 1)).astype(bool)
    near = probe.tile_mask(img).astype(bool) & ~tops
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    side = near & (hsv[..., 1] < 50) & (hsv[..., 2] > 60)
    mat = ~probe.tile_mask(img, grow=(61, 61)).astype(bool)
    y = luminance(img)
    m = float(np.median(y[mat])) or 1.0
    return (float(np.median(y[side])) / m if side.sum() > 50 else np.nan, float(np.median(y[tops])) / m if tops.any() else np.nan)


def compare(real, sim, keep):
    """{exposure, side, top, shade}: how far the twin frame is from the real one (0 is the same)."""
    yr, ys = luminance(real), luminance(sim)
    exposure = float(yr[keep].mean() / max(ys[keep].mean(), 1.0))
    sim = np.clip(sim.astype(np.float32) * exposure, 0, 255).astype(np.uint8)
    (sr, tr), (ss, ts) = stats(real), stats(sim)
    br, bs = (cv2.GaussianBlur(luminance(x), (0, 0), 25)[keep] for x in (real, sim))
    return {"exposure": exposure, "side": abs(np.log(ss / sr)), "top": abs(np.log(ts / tr)),
            "shade": 1.0 - float(np.corrcoef(br, bs)[0, 1])}


def score(out, outline):
    best = {}
    for session in paired.SESSIONS_USED:
        d = out / "lighting" / session
        jobs = json.loads((d / "jobs.json").read_text())
        reals = {j["name"]: wo.frame(probe.SESSIONS / session / j["attempt"], j["frame"]) for j in jobs}
        keeps = {}
        for j in jobs:
            trace = np.load(probe.SESSIONS / session / j["attempt"] / "act_trace.npz")
            keeps[j["name"]] = ~outline(trace["state"][j["frame"]][paired.GRIP])
        rows = []
        for name, lighting in candidates().items():
            per = [compare(reals[j["name"]], cv2.imread(str(d / name / f"{j['name']}_sim.png")), keeps[j["name"]])
                   for j in jobs if (d / name / f"{j['name']}_sim.png").exists()]
            if len(per) < len(jobs):
                continue
            m = {k: float(np.nanmedian([p[k] for p in per])) for k in per[0]}
            m["total"] = m["side"] + m["top"] + 2 * m["shade"]
            rows.append((m["total"], name, m))
        rows.sort()
        print(f"\n{session}: best lights (0 is a match; exposure: what the twin frame needed)")
        for total, name, m in rows[:6]:
            print(f"  {name:22} total {total:.3f}  side {m['side']:.3f}  top {m['top']:.3f}  shade {m['shade']:.3f}  "
                  f"exposure x{m['exposure']:.2f}")
        _, name, m = rows[0]
        lighting = candidates()[name]
        # the camera's exposure folded into the light, so the twin frame comes out as bright as the real one
        lighting["key"]["intensity"] = round(lighting["key"]["intensity"] * m["exposure"], 1)
        lighting["fill"] = round(lighting["fill"] * m["exposure"], 1)
        best[session] = {"name": name, **lighting, "fit": {k: round(v, 3) for k, v in m.items()}}
        (out / session / "lighting.json").write_text(json.dumps(best[session], indent=1) + "\n")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["jobs", "render", "score"])
    parser.add_argument("out", type=Path, help="paired.py's folder (its jobs and layouts)")
    parser.add_argument("--only", help="render: only the lights whose name starts with this")
    parser.add_argument("--redo", action="store_true", help="render: again, even the lights already rendered")
    parser.add_argument("--model", type=Path, help="score: the SO-101 MJCF (so101_new_calib.xml), to leave the jaws out")
    args = parser.parse_args()
    if args.step == "jobs":
        fit_jobs(args.out)
    elif args.step == "render":
        render(args.out, args.only, args.redo)
    else:
        if not args.model:
            parser.error("score needs --model")
        score(args.out, paired.jaw_outline(args.model))


if __name__ == "__main__":
    main()
