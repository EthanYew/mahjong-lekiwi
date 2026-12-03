"""Are the arm's joint zeros off? A marker on the gripper, watched by the RealSense across many poses, and a fit.

lerobot's degrees read 0 at the middle of the range swept when the servos were calibrated, not at the arm model's zero
(sim_twin/README.md, "Wrist camera"). scripts/joint_check.py captures the marker's corners; this fits them. What's free
in every fit: where the marker sits on the gripper, where the RealSense is, and the marker's size (held near what was
measured), so nothing rests on the stored hand-eye transform, which was fitted against the same arm model. The models
differ only in the offsets on shoulder lift, elbow and wrist flex. Pan and roll offsets can't be seen this way: a pan
offset is the same as a turned camera, a roll offset the same as a turned marker.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import config, kinematics

DICTIONARY = cv2.aruco.DICT_4X4_50
MARKER_ID = 7
MARKER_M = 0.030
OFFSET_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
# The servo calibration's range middle against the homing pose (ethan_lekiwi_arm.json, 2026-10-20), and that plus the
# extras of the wrist camera's fit (sim_twin/assets/wrist_camera.json, bench_2026_12_03), in OFFSET_JOINTS' order.
MODELS = {"plain": (0.0, 0.0, 0.0), "calibration": (2.46, -8.13, -2.73), "wrist-camera fit": (7.27, -7.34, -6.86),
          "free": None}
PIXEL_SIGMA = 0.7
SCALE_PRIOR = 0.02              # the marker's size as measured with a ruler
CAMERA_PRIOR = (np.radians(10.0), 0.10)        # loose: the stored transform is only where the fit starts
OFFSET_PRIOR_DEG = 20.0
FOLDS = 5
MIN_POSES = 12


class SeveralMarkers(Exception):
    """More than one copy of the marker in view: which is on the gripper can't be told (2026-12-03: a spare print lying on
    the desk was read at 28 of 33 poses, 20261203_172536_jointcheck)."""


def detect(image_bgr, marker_id=MARKER_ID):
    """The marker's 4 corners in pixels (4 x 2: top left, top right, bottom right, bottom left of the print), or None.
    Raises SeveralMarkers if more than one copy is in view."""
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 3
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY), parameters)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
    found = [c.reshape(4, 2).astype(float) for c, i in zip(corners, [] if ids is None else ids.flatten()) if i == marker_id]
    if len(found) > 1:
        raise SeveralMarkers(f"{len(found)} copies of marker {marker_id} in view, at pixels " +
                             ", ".join(f"({c.mean(0)[0]:.0f}, {c.mean(0)[1]:.0f})" for c in found))
    return found[0] if found else None


def marker_image(marker_id=MARKER_ID, side_px=300, border_px=60):
    """The marker with the white border it needs to be found, as a grey image."""
    marker = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICTIONARY), marker_id, side_px)
    return cv2.copyMakeBorder(marker, *[border_px] * 4, cv2.BORDER_CONSTANT, value=255)


def object_corners(side_m):
    """The corners in the marker's frame (x right, y up, z out of the print), in detect()'s order."""
    h = side_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def _T(v):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6]
    return T


def _v(T):
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def arm_pose(q, offsets):
    """The tool frame in the base frame (4x4) at lerobot joints q, with `offsets` added to OFFSET_JOINTS."""
    p, R = kinematics.forward({**q, **{j: q[j] + d for j, d in zip(OFFSET_JOINTS, offsets)}})
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def project(q, offsets, T_tool_marker, T_cam_to_base, intrinsics, side_m):
    """Where the marker's corners land in the RealSense's colour frame."""
    corners = np.c_[object_corners(side_m), np.ones(4)]
    in_camera = (np.linalg.inv(T_cam_to_base) @ arm_pose(q, offsets) @ T_tool_marker @ corners.T).T[:, :3]
    return np.c_[intrinsics["fx"] * in_camera[:, 0] / in_camera[:, 2] + intrinsics["ppx"],
                 intrinsics["fy"] * in_camera[:, 1] / in_camera[:, 2] + intrinsics["ppy"]]


def _camera_matrix(intrinsics):
    return np.array([[intrinsics["fx"], 0, intrinsics["ppx"]], [0, intrinsics["fy"], intrinsics["ppy"]], [0, 0, 1.0]])


def start_guesses(samples, intrinsics, T_cam_to_base, side_m, n=6):
    """Starting values of the marker's place on the gripper, from single frames. A small square seen from afar has two
    poses that look nearly alike, so both of each are tried and the fit keeps whichever explains every frame."""
    guesses = []
    for s in samples[:: max(1, len(samples) // n)][:n]:
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(object_corners(side_m), s["corners"], _camera_matrix(intrinsics), None,
                                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
        for r, t in zip(rvecs, tvecs) if ok else ():
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
            guesses.append(np.linalg.inv(arm_pose(s["q"], MODELS["plain"])) @ T_cam_to_base @ T)
    return guesses


class Fit:
    def __init__(self, samples, intrinsics, T_cam_to_base, side_m):
        """samples: [{"q": measured joints, "corners": 4 x 2 pixels}]."""
        self.samples, self.intrinsics, self.side_m = list(samples), intrinsics, side_m
        self.T0 = np.asarray(T_cam_to_base, float)
        self.guesses = start_guesses(self.samples, intrinsics, self.T0, side_m)

    def _unpack(self, x, fixed):
        offsets = x[13:16] if fixed is None else np.asarray(fixed, float)
        return _T(x[:6]), _T(x[6:12]) @ self.T0, self.side_m * np.exp(x[12]), offsets

    def _residuals(self, x, fixed, samples):
        marker, camera, side, offsets = self._unpack(x, fixed)
        r = [(project(s["q"], offsets, marker, camera, self.intrinsics, side) - s["corners"]).ravel() / PIXEL_SIGMA
             for s in samples]
        prior = [x[12:13] / SCALE_PRIOR, x[6:9] / CAMERA_PRIOR[0], x[9:12] / CAMERA_PRIOR[1]]
        if fixed is None:
            prior.append(x[13:16] / OFFSET_PRIOR_DEG)
        return np.concatenate(r + prior)

    def solve(self, fixed, samples=None, x0=None):
        """The best fit of one model (offsets `fixed`, or None to fit them): scipy's result."""
        samples = self.samples if samples is None else samples
        size = 16 if fixed is None else 13
        if x0 is None:
            starts = [np.r_[_v(g), np.zeros(size - 6)] for g in self.guesses]
            # a short run from each start, then the best one to the end
            tries = [least_squares(self._residuals, s, args=(fixed, samples[::2]), loss="soft_l1", f_scale=3.0, max_nfev=25)
                     for s in starts]
            x0 = min(tries, key=lambda t: t.cost).x
        return least_squares(self._residuals, x0, args=(fixed, samples), loss="soft_l1", f_scale=3.0, x_scale="jac",
                             max_nfev=200)

    def errors_px(self, x, fixed, samples):
        marker, camera, side, offsets = self._unpack(x, fixed)
        return np.concatenate([np.linalg.norm(project(s["q"], offsets, marker, camera, self.intrinsics, side) - s["corners"],
                                              axis=1) for s in samples])

    def score(self, fixed):
        """{offsets, offsets_sd, median_px, held_out_px, scale, marker, camera} of one model. held_out_px: each fifth of the
        poses scored on a fit that never saw them."""
        best = self.solve(fixed)
        marker, camera, side, offsets = self._unpack(best.x, fixed)
        held = []
        for k in range(FOLDS):
            test = self.samples[k::FOLDS]
            train = [s for i, s in enumerate(self.samples) if i % FOLDS != k]
            held.append(self.errors_px(self.solve(fixed, train, best.x).x, fixed, test))
        sd = None
        if fixed is None:
            J, r = best.jac, best.fun
            cov = np.linalg.pinv(J.T @ J) * max(1.0, float(r @ r) / max(1, len(r) - len(best.x)))
            sd = [float(v) for v in np.sqrt(np.diag(cov))[13:16]]
        return {"offsets_deg": [float(v) for v in offsets], "offsets_sd_deg": sd,
                "median_px": float(np.median(self.errors_px(best.x, fixed, self.samples))),
                "held_out_px": float(np.median(np.concatenate(held))), "marker_scale": float(side / self.side_m),
                "T_tool_marker": marker.tolist(), "T_cam_to_base": camera.tolist()}


def tip_shift_mm(samples, offsets):
    """How far `offsets` move the pincer tip from the plain model's, base frame, median over the poses, mm."""
    shifts = []
    for s in samples:
        moved = {**s["q"], **{j: s["q"][j] + d for j, d in zip(OFFSET_JOINTS, offsets)}}
        shifts.append(kinematics.pincer_tip(moved) - kinematics.pincer_tip(s["q"]))
    return [float(v) for v in np.median(shifts, axis=0) * 1000]


def analyse(samples, intrinsics, T_cam_to_base, side_m, log=print):
    """Fit every model and say what they show. {"models": {name: score}, "verdict", "tip_shift_mm"}, or None with too few
    poses."""
    if len(samples) < MIN_POSES:
        log(f"Only {len(samples)} poses saw the marker: at least {MIN_POSES} are needed to fit.")
        return None
    fit = Fit(samples, intrinsics, T_cam_to_base, side_m)
    if not fit.guesses:
        log("No frame gave a pose for the marker: check --marker-mm and the corners.")
        return None
    distance = float(np.median([side_m * intrinsics["fx"] / np.linalg.norm(s["corners"][0] - s["corners"][1])
                                for s in samples]))
    mm_per_px = distance / intrinsics["fx"] * 1000
    log(f"{len(samples)} poses; the marker is about {distance * 100:.0f}cm from the RealSense (1px is ~{mm_per_px:.1f}mm).")
    log(f"{'model':18}{'lift':>7}{'elbow':>7}{'wrist':>7}  {'fit px':>7}{'held out px':>13}")
    models = {}
    for name, fixed in MODELS.items():
        models[name] = m = fit.score(fixed)
        log(f"{name:18}" + "".join(f"{v:7.1f}" for v in m["offsets_deg"]) + f"  {m['median_px']:7.2f}{m['held_out_px']:13.2f}")
    free, plain = models["free"], models["plain"]
    log("Fitted offsets (1 standard error): " + ", ".join(
        f"{j} {v:+.1f} ±{sd:.1f} deg" for j, v, sd in zip(OFFSET_JOINTS, free["offsets_deg"], free["offsets_sd_deg"])))
    log(f"Marker size fitted at {free['marker_scale'] * 100:.1f}% of the measured one.")
    shift = tip_shift_mm(samples, free["offsets_deg"])
    log("With the fitted offsets the pincer tip is at " + ", ".join(f"{a} {v:+.0f}mm" for a, v in zip("xyz", shift)) +
        " from where the arm model puts it (median over these poses; pan not tested).")
    verdict = judge(models)
    log("Verdict: " + verdict)
    if free["held_out_px"] > 2.5:
        log(f"Note: even the free fit leaves {free['held_out_px']:.1f}px (~{free['held_out_px'] * mm_per_px:.0f}mm). Joint zeros "
            "aren't the whole story (flex, backlash, a marker that moved, or a wrong --marker-mm).")
    return {"models": models, "verdict": verdict, "tip_shift_mm": shift, "mm_per_px": mm_per_px,
            "plain_over_free": plain["held_out_px"] / free["held_out_px"]}


def judge(models):
    """One sentence from the held-out errors and the fitted offsets."""
    plain, free, calibration = models["plain"], models["free"], models["calibration"]
    if plain["held_out_px"] <= 1.25 * free["held_out_px"]:
        return "the plain arm model explains the marker about as well as fitted offsets do: the joint zeros are NOT supported."
    gain = f"the plain model is {plain['held_out_px'] / free['held_out_px']:.1f}x worse held out"
    near = max(abs(a - b) for a, b in zip(free["offsets_deg"], calibration["offsets_deg"]))
    # judged by held-out error, not by the offsets' distance: lift, elbow and wrist trade off against each other
    if calibration["held_out_px"] <= 1.25 * free["held_out_px"]:
        return f"joint offsets are supported ({gain}), and the servo calibration's explain the marker as well as fitted ones."
    return (f"joint offsets are supported ({gain}), but not the servo calibration's: fitted ones differ from them by up to "
            f"{near:.1f} deg and do better.")


class SimMarkerView:
    """The RealSense for --sim: draws the marker where it would be on a simulated arm whose true joint zeros are `offsets`
    off, seen from a camera a little off the stored transform."""

    def __init__(self, arm, offsets=MODELS["calibration"], marker_id=MARKER_ID, side_m=MARKER_M, seed=0):
        self.arm, self.offsets, self.side_m = arm, offsets, side_m
        self.intrinsics = {"fx": 605.0, "fy": 605.0, "ppx": 424.0, "ppy": 244.0}
        self.T_cam_to_base = np.load(config.T_CAM_TO_BASE)
        self.T_true = _T([0.02, -0.015, 0.01, 0.008, -0.006, 0.004]) @ self.T_cam_to_base
        # facing the RealSense from the gripper at a hover over the middle of the mat
        q = kinematics.hover_command(0.2, 0.0, 0.08, 30.0)[0]
        tool = arm_pose(q, offsets)
        centre = tool[:3, 3] + [-0.03, 0.0, 0.06]
        out = self.T_true[:3, 3] - centre
        z = out / np.linalg.norm(out)
        x = np.cross([1.0, 0.0, 0.0], z)
        x /= np.linalg.norm(x)
        marker = np.eye(4)
        marker[:3, :3], marker[:3, 3] = np.column_stack([x, np.cross(z, x), z]), centre
        self.T_tool_marker = np.linalg.inv(tool) @ marker
        self.image = marker_image(marker_id)
        self.rng = np.random.default_rng(seed)

    def snapshot(self):
        frame = np.full((480, 848), 90, np.uint8)
        corners = project(self.arm.measured(), self.offsets, self.T_tool_marker, self.T_true, self.intrinsics, self.side_m)
        border, side = 60, 300
        printed = np.float32([[border, border], [border + side, border], [border + side, border + side], [border, border + side]])
        # pixel centres: the print's black square runs from border - 0.5 to border + side - 0.5
        H = cv2.getPerspectiveTransform(printed - 0.5, np.float32(corners))
        up = 4                                                     # drawn large and shrunk, so the edges land between pixels
        scale = np.array([[up, 0, (up - 1) / 2], [0, up, (up - 1) / 2], [0, 0, 1.0]])
        big = cv2.warpPerspective(self.image, scale @ H, (848 * up, 480 * up), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(self.image, 255), scale @ H, (848 * up, 480 * up), flags=cv2.INTER_NEAREST)
        small, cover = (cv2.resize(i, (848, 480), interpolation=cv2.INTER_AREA).astype(float) for i in (big, mask))
        frame = frame * (1 - cover / 255) + small
        frame = np.clip(frame + self.rng.normal(0, 1.5, frame.shape), 0, 255).astype(np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
