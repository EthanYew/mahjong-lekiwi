"""Video of the pickup policy at each of even-hand14's spots: the wrist camera beside a view of the arm.

    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.clips --checkpoint MODEL.pt --policy teacher|student
        [--seed 2002] [--out FOLDER]

One copy per spot, from the evaluation's held-out starts, in the student's task (the randomised scene with the wrist
camera): a teacher acts on its state, a student on the camera. Each copy's first episode is kept. Writes
`spot_<n>_<outcome>.mp4` (the policy's 128 x 96 view, as it sees it, enlarged, and the arm from the front) and
`clips.json` (each clip's ending, close height and grip) to --out (default: a new `<time>_simrl_clips_<policy>`
session in the main checkout).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
SESSIONS = Path(os.environ.get("SIMRL_SESSIONS", Path.home() / "Projects" / "mahjong-lekiwi" / "sessions"))
CAMERA_TASK = "Mahjong-Pickup-FaceDown-SO101-Camera"
TEACHER_TASK = "Mahjong-Pickup-FaceDown-SO101"
VIEW_SIZE = (240, 320)

if __name__ == "__main__":
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--policy", choices=["teacher", "student"], required=True)
    parser.add_argument("--seed", type=int, default=2002)
    parser.add_argument("--steps", type=int, default=480, help="at most this many steps (an episode's 16 s)")
    parser.add_argument("--out")
    add_launcher_args(parser)
    args = parser.parse_args()
    args.enable_cameras = True
    if getattr(args, "visualizer", None) is None:
        args.visualizer = "none"


def overview_camera():
    """A camera in front of the arm, looking at the hand of tiles from the table's far side, low."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    from sim_twin.rl import camera_env_cfg
    return CameraCfg(prim_path="{ENV_REGEX_NS}/Overview", width=VIEW_SIZE[1], height=VIEW_SIZE[0], data_types=["rgb"],
                     spawn=sim_utils.PinholeCameraCfg(focal_length=1.4, horizontal_aperture=2.4,
                                                      clipping_range=(0.02, 5.0)),
                     offset=CameraCfg.OffsetCfg(pos=(0.48, -0.22, 0.26), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
                     update_period=0.0, renderer_cfg=camera_env_cfg._renderer())


def look_at(eye, target):
    """xyzw quaternion of a camera at eye looking at target, in Isaac's world convention (+x forward, +z up)."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    left = np.cross([0, 0, 1.0], f)
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    return Rotation.from_matrix(np.column_stack([f, left, up])).as_quat().tolist()


def main():
    import gymnasium as gym
    import imageio.v2 as imageio
    import numpy as np
    import torch

    import sim_twin.rl.tasks  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, \
        handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from sim_twin.rl import mdp

    cfg = load_cfg_from_registry(CAMERA_TASK, "env_cfg_entry_point")
    agent_task = CAMERA_TASK if args.policy == "student" else TEACHER_TASK
    agent = handle_deprecated_rsl_rl_cfg(load_cfg_from_registry(agent_task, "rsl_rl_cfg_entry_point"),
                                         check_rsl_rl_version())
    n = mdp.N_TILES
    cfg.scene.num_envs = n
    cfg.scene.overview = overview_camera()
    eye, target = (0.38, -0.17, 0.18), (0.15, 0.02, 0.02)
    cfg.scene.overview.offset.rot = tuple(look_at(eye, target))
    cfg.events.reset.params["split"] = "eval"
    cfg.seed = args.seed
    with launch_simulation(cfg, args):
        genv = gym.make(CAMERA_TASK, cfg=cfg)
        env = genv.unwrapped
        term = env.event_manager.get_term_cfg("reset").func
        term.spot_of_env = torch.arange(n, device=env.device)
        term.generator = torch.Generator(device=env.device).manual_seed(args.seed)
        env._pickup_logging = True
        wrapped = RslRlVecEnvWrapper(genv, clip_actions=agent.clip_actions)
        runner = create_rsl_rl_runner(wrapped, agent)
        runner.load(str(Path(args.checkpoint).resolve()))
        policy = runner.get_inference_policy(device=env.device)
        ep = mdp.episode(env)
        wrapped.reset()
        ep.log.clear()
        obs = wrapped.get_observations()
        frames = [[] for _ in range(n)]
        ended = {}
        with torch.inference_mode():
            for _ in range(args.steps):
                wrist = obs["wrist_rgb"][:, -3:].clamp(0, 1)          # the newest frame of the two stacked
                view = mdp._t(env.scene.sensors["overview"].data.output["rgb"])[..., :3]
                big = torch.nn.functional.interpolate(wrist, size=VIEW_SIZE, mode="nearest")
                big = (big.permute(0, 2, 3, 1) * 255).to(torch.uint8)
                both = torch.cat([big, view.to(torch.uint8)], 2).cpu().numpy()
                for k in range(n):
                    if k not in ended:
                        frames[k].append(both[k])
                obs, _, dones, _ = wrapped.step(policy(obs))
                if hasattr(policy, "reset"):
                    policy.reset(dones)
                for e in ep.log:
                    for j in range(len(e["env"])):
                        k = int(e["env"][j])
                        if k not in ended:
                            ended[k] = {key: (float(v[j]) if v.dtype.is_floating_point else int(v[j]))
                                        for key, v in e.items()}
                ep.log.clear()
                if len(ended) == n:
                    break
        out = Path(args.out) if args.out else SESSIONS / f"{time.strftime('%Y%m%d_%H%M%S')}_simrl_clips_{args.policy}"
        out.mkdir(parents=True, exist_ok=True)
        summary = []
        for k in range(n):
            e = ended.get(k, {"outcome": mdp.OUTCOMES.index("time_out")})
            name = f"spot_{k + 1:02d}_{mdp.OUTCOMES[e['outcome']]}.mp4"
            imageio.mimwrite(out / name, np.stack(frames[k]), fps=30, macro_block_size=8)
            summary.append({"spot": k + 1, "clip": name, **{key: e.get(key) for key in (
                "outcome", "close_clearance", "close_clearance_true", "along", "depth", "quality", "shove")}})
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        (out / "clips.json").write_text(json.dumps({"checkpoint": str(Path(args.checkpoint).resolve()),
                                                    "policy": args.policy, "seed": args.seed, "commit": commit.strip(),
                                                    "clips": summary}, indent=1))
        print(f"{sum(mdp.OUTCOMES[s['outcome']] == 'clean' for s in summary)}/{n} clean; written to {out}")


if __name__ == "__main__":
    main()
