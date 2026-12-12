"""The side-by-side's sim pictures: each real moment drawn by the student's own camera (docs/sim_rl_pickup.md, step 3).

    python -m sim_twin.rl.real_frames moments OUT                                     # repo env, first
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_render OUT [--draws 8]   # this: the simulator

For every moment in OUT/moments.json the student's task (camera_env_cfg) is reset with a seeded draw of training's
random looks and then put where the real arm was: the true joints are the readings plus the session's offsets, the
gripper the reading plus the episode's grip_shift, the table the session's own (config's at its commit) and the tiles
where the scan before the attempt found them. Nothing is stepped: the camera draws the arm standing there.

The student sees two pictures, the step before and the step. Each moment is drawn twice under the same seed, once at
each step's readings, and the newer picture of each kept: the same look, lens and mount in both, as within an episode.

Writes OUT/drawn.npz (pictures: moments x draws x 6 x 96 x 128, uint8, the student's input times 255). `real_frames
report` puts a few beside the real ones (drawn_sheet.png).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == "__main__":
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", help="the real_frames folder with moments.json")
    parser.add_argument("--draws", type=int, default=8, help="random looks per moment")
    parser.add_argument("--seed", type=int, default=5005, help="the looks' first seed (one per draw)")
    parser.add_argument("--limit", type=int, help="only the first moments (a quick look)")
    parser.add_argument("--where", action="store_true", help="print where the camera, tip and target ended up")
    add_launcher_args(parser)
    args = parser.parse_args()
    if getattr(args, "visualizer", None) is None:
        args.visualizer = "none"
    args.enable_cameras = True


def main():
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab.managers import EventTermCfg, ManagerTermBase

    import sim_twin.rl.tasks  # noqa: F401  (registers the tasks)
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from mahjong import config
    from sim_twin.rl import mdp

    out = Path(args.out)
    jobs = json.loads((out / "moments.json").read_text())[: args.limit]
    task = "Mahjong-Pickup-FaceDown-SO101-Camera"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = len(jobs)
    cfg.seed = args.seed
    now = np.array([config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y])
    arm = list(mdp.ARM)

    def moment_tensors(device, which):
        """The sim's state for every moment at its `which` step (0 the step before, 1 the step)."""
        q = np.array([[r["readings"][which][config.JOINTS.index(j)] + r["offsets_deg"].get(j, 0.0) for j in arm]
                      for r in jobs])
        grip = np.array([r["readings"][which][config.GRIPPER] for r in jobs])
        table = np.array([np.asarray(r["plane"]) - now for r in jobs])
        laid = np.zeros((len(jobs), mdp.N_TILES, 3))
        present = np.zeros((len(jobs), mdp.N_TILES), bool)
        for i, r in enumerate(jobs):
            t = np.asarray(r["tiles"], float)[: mdp.N_TILES]
            laid[i, : len(t)], present[i, : len(t)] = t, True
        f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        return {"q": f(q), "grip": f(grip), "table": f(table), "laid": f(laid),
                "present": torch.as_tensor(present, device=device)}

    class place_real_moment(ManagerTermBase):
        """After the reset's draws: the arm, table and tiles where the real moment had them."""

        def __call__(self, env, env_ids):
            m = env._real_moment
            ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
            ep = mdp.episode(env)
            ep.table[ids] = m["table"][ids]
            ep.plane[ids] = 0.0
            mdp.place_arm(env, ids, m["q"][ids], m["grip"][ids] + ep.grip_shift[ids])
            mdp.place_table(env, ids, m["table"][ids])
            ep.tiles0_w[ids] = mdp.place_tiles(env, ids, m["laid"][ids], m["present"][ids], m["table"][ids],
                                               torch.zeros(len(ids), device=env.device))
            env.sim.forward()

    cfg.events.real_moment = EventTermCfg(func=place_real_moment, mode="reset")   # last: after every reset draw

    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg).unwrapped
        states = [moment_tensors(env.device, w) for w in (0, 1)]
        pictures = np.zeros((len(jobs), args.draws, 6, *mdp_size(env)), np.uint8)
        for d in range(args.draws):
            newest = []
            for w in (0, 1):
                env._real_moment = states[w]
                obs, _ = env.reset(seed=args.seed + d)
                img = obs["wrist_rgb"]
                if img.shape[1] != 6:
                    sys.exit(f"the student's picture came as {tuple(img.shape)}, not n x 6 x H x W")
                newest.append(img[:, 3:].clamp(0, 1).cpu().numpy())
                if args.where:
                    where(env, mdp)
            pictures[:, d] = np.round(np.concatenate(newest, 1) * 255).astype(np.uint8)
            print(f"draw {d + 1}/{args.draws}: {len(jobs)} moments")
        # the same seed twice must give the same picture, or the two steps' looks differ
        env._real_moment = states[1]
        again = env.reset(seed=args.seed)[0]["wrist_rgb"][:, 3:].clamp(0, 1).cpu().numpy()
        same = float(np.abs(np.round(again * 255) - pictures[:, 0, 3:]).mean())
        print(f"redrawn under the first seed: mean difference {same:.2f} of 255")
        np.savez_compressed(out / "drawn.npz", pictures=pictures, seed=args.seed, redraw_diff=same)
        env.close()


def where(env, mdp):
    """The first moments' camera, true arm and target tile in the base frame, as the sim has them."""
    import torch
    f = mdp.frames(env)
    cam = env.scene.sensors["wrist_camera"]
    cam_b = f.to_base(mdp._t(cam.data.pos_w).float())
    tile_b = f.to_base(mdp._t(mdp.tiles(env)[0].data.root_pos_w).float())
    arm = mdp.true_arm_deg(env)
    for i in range(min(3, env.num_envs)):
        print(f"  {i}: true arm {[round(float(v), 1) for v in arm[i]]} camera {torch.round(cam_b[i], decimals=3).tolist()} "
              f"target {torch.round(tile_b[i], decimals=3).tolist()}")


def mdp_size(env):
    from sim_twin.rl import camera_env_cfg
    return camera_env_cfg.POLICY_SIZE


if __name__ == "__main__":
    main()
