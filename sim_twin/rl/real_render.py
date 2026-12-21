"""The side-by-side's sim pictures: each real moment drawn by the student's own camera (docs/sim_rl_pickup.md, step 3).

    python -m sim_twin.rl.real_frames moments OUT                                     # repo env, first
    ~/IsaacLabTutorial/.venv/bin/python -m sim_twin.rl.real_render OUT [--draws 8]   # this: the simulator

For every moment in OUT/moments.json the student's task (camera_env_cfg) is reset with a seeded draw of training's
random looks and then put where the real arm was: the true joints are the readings plus the session's offsets, the
gripper the reading plus the episode's grip_shift, the table the session's own (config's at its commit) and the tiles
where the scan before the attempt found them, on the table the session's scan map finds (moments.json's `plane`:
the true table, as the sim's own). The student's other inputs stay the real moment's, whose tip height is over the
table the bench believed then (config's at the session's commit), as the sim's are over the bench's table, not the
true one. Nothing is stepped: the camera draws the arm standing there.

The student sees two pictures, the step before and the step. Each moment is drawn twice under the same seed, once at
each step's readings, and the newer picture of each kept: the same look, lens and mount in both, as within an episode.

Writes OUT/drawn.npz (pictures: moments x draws x 6 x 96 x 128, uint8, the student's input times 255) and
OUT/drawn_shift.npz: the first --shift-draws looks again with every tile moved --shift-mm out and then in along base x
(2 x moments x draws x ...), a yardstick for the scan map's error (`real_frames report`'s `shift`). `real_frames
report` puts a few drawn pictures beside the real ones (drawn_sheet.png).

--looks draws the moments with the look made again (look.py: the mat's print and the light) and writes
OUT/drawn_looks.npz for real_look.py.

--masks draws instead one look (--seed) a moment with the scene labelled (camera_env_cfg.with_masks) and writes
OUT/drawn_masks.npz for the swap test (sim_twin/rl/real_swap.py): the pictures as above (moments x 6 x 96 x 128),
each step's mask through the same lens (moments x 2 x 96 x 128, camera_env_cfg.MASK_CODES; 0 the background) and the
teacher's input at the step (moments x 74, obs["policy"]: its joint inputs and last action are the sim's, which
real_swap replaces with the real moment's). drawn.npz is left as it is.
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
    parser.add_argument("--shift-mm", type=float, default=5.0, help="the tiles' move for the yardstick (0: none)")
    parser.add_argument("--shift-draws", type=int, default=4, help="looks drawn with the tiles moved")
    parser.add_argument("--masks", action="store_true", help="one look, labelled: drawn_masks.npz for real_swap")
    parser.add_argument("--nominal", action="store_true", help="the fit's camera and lens, no random draw of either: one look to check the geometry on, "
                        "written to drawn_masks_nominal.npz (with --masks only), which nothing else reads")
    parser.add_argument("--looks", action="store_true", help="the looks of look.py: drawn_looks.npz for real_look")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.nominal and not args.masks:
        parser.error("--nominal goes with --masks")
    if args.looks and args.masks:
        parser.error("--looks and --masks are separate renders")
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
    from sim_twin.arm_asset import ASSET_ROLL_DEG
    from sim_twin import spec
    from sim_twin.rl import camera, camera_env_cfg, layouts, look, mdp
    spec.config_mat_only("real_render")     # layouts.laid_for_tops leans tiles off config's table

    out = Path(args.out)
    jobs = json.loads((out / "moments.json").read_text())[: args.limit]
    task = "Mahjong-Pickup-FaceDown-SO101-Camera"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    cfg.scene.num_envs = len(jobs)
    cfg.seed = args.seed
    if args.masks:
        camera_env_cfg.with_masks(cfg)
    if args.nominal:
        camera_env_cfg.nominal_camera(cfg)
    if args.looks:
        camera_env_cfg.with_look(cfg)
    now = np.array([config.TABLE_Z0, config.TABLE_SLOPE_X, config.TABLE_SLOPE_Y])
    arm = list(mdp.ARM)

    def moment_tensors(device, which, dx_m=0.0):
        """The sim's state for every moment at its `which` step (0 the step before, 1 the step), the tiles moved dx_m
        along base x."""
        q = np.array([[r["readings"][which][config.JOINTS.index(j)] + r["offsets_deg"].get(j, 0.0) for j in arm]
                      for r in jobs])
        q[:, arm.index("wrist_roll")] -= ASSET_ROLL_DEG       # the asset's gripper is turned by it (scene.for_own_jaws)
        grip = np.array([r["readings"][which][config.GRIPPER] for r in jobs])
        table = np.array([np.asarray(r["plane"]) - now for r in jobs])
        laid = np.zeros((len(jobs), mdp.N_TILES, 3))
        present = np.zeros((len(jobs), mdp.N_TILES), bool)
        for i, r in enumerate(jobs):
            t = np.asarray(r["tiles"], float)[: mdp.N_TILES]
            laid[i, : len(t)], present[i, : len(t)] = t, True
        laid[..., 0] += dx_m
        planes = np.array([np.asarray(r["plane"], float) for r in jobs])
        laid[..., :2] = layouts.laid_for_tops(torch.as_tensor(laid[..., :2]), torch.as_tensor(planes[:, None])).numpy()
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

        def draw(states, draws, label, lit_anyhow=False):
            """lit_anyhow: each draw its own light and look (--looks), the two steps of a draw the same."""
            pictures = np.zeros((len(jobs), draws, 6, *mdp_size(env)), np.uint8)
            for d in range(draws):
                newest = []
                if lit_anyhow:
                    u = np.random.default_rng(args.seed + d).random(2)
                    camera.set_light(env, look.light_travel(360 * u[0], 25 + 50 * u[1]))
                for w in (0, 1):
                    if lit_anyhow:
                        env.observation_manager._group_obs_term_cfgs["wrist_rgb"][0].func.generator.manual_seed(args.seed + d)
                    env._real_moment = states[w]
                    obs, _ = env.reset(seed=args.seed + d)
                    img = obs["wrist_rgb"]
                    if img.shape[1] != 6:
                        sys.exit(f"the student's picture came as {tuple(img.shape)}, not n x 6 x H x W")
                    newest.append(img[:, 3:].clamp(0, 1).cpu().numpy())
                    if args.where:
                        where(env, mdp)
                pictures[:, d] = np.round(np.concatenate(newest, 1) * 255).astype(np.uint8)
                print(f"{label} draw {d + 1}/{draws}: {len(jobs)} moments")
            return pictures

        states = [moment_tensors(env.device, w) for w in (0, 1)]
        if args.masks:
            draw_masks(env, states, out, jobs)
            env.close()
            return
        if args.looks:
            draw_looks(env, states, out, jobs, draw)
            env.close()
            return
        pictures = draw(states, args.draws, "")
        # the same seed twice must give the same picture, or the two steps' looks differ
        env._real_moment = states[1]
        again = env.reset(seed=args.seed)[0]["wrist_rgb"][:, 3:].clamp(0, 1).cpu().numpy()
        same = float(np.abs(np.round(again * 255) - pictures[:, 0, 3:]).mean())
        print(f"redrawn under the first seed: mean difference {same:.2f} of 255")
        np.savez_compressed(out / "drawn.npz", pictures=pictures, seed=args.seed, redraw_diff=same,
                            moments=len(jobs))
        if args.shift_mm > 0:
            n = min(args.shift_draws, args.draws)
            moved = [draw([moment_tensors(env.device, w, sign * args.shift_mm / 1000) for w in (0, 1)], n,
                          f"tiles {sign * args.shift_mm:+g} mm") for sign in (1, -1)]
            np.savez_compressed(out / "drawn_shift.npz", pictures=np.stack(moved), shift_m=args.shift_mm / 1000,
                                seed=args.seed, moments=len(jobs))
        else:                     # an earlier run's would be scored against these pictures
            (out / "drawn_shift.npz").unlink(missing_ok=True)
        env.close()


# The light of each bench session, the way it shines from (world azimuth, elevation, degrees): fit_lighting.py's fits for
# daylight and for the ceiling light (fitted on 20261118_221723_bench, the same light as 20261120_181225_bench)
SESSION_LIGHT = {"20261129_100338_bench": (0, 30), "20261120_181225_bench": (270, 30)}


def draw_looks(env, states, out, jobs, draw):
    """drawn_looks.npz: the first look's moments (--seed) with the picture made again (camera.relit_wrist_rgb), one
    array a look: `newton` as Newton draws it, `print` the real mat's photo in its place, `light` each session's light
    and a gloss on the tiles, `bench` both, `wrong print` and `wrong light` the bench's with the photo moved across its
    stripes or the light from the other side (is it this look, or any odd one?), and `train` --draws of training's random ones, the light's way drawn too."""
    import numpy as np
    from sim_twin.rl import camera, look, real_frames, real_look
    params = env.observation_manager._group_obs_term_cfgs["wrist_rgb"][0].params
    sessions = [j["key"].split("/")[0] for j in jobs]
    if missing := set(sessions) - set(SESSION_LIGHT):
        sys.exit(f"no light for {', '.join(sorted(missing))}: add it to SESSION_LIGHT (fit_lighting.py)")
    looks = {}
    for name in real_look.LOOKS:
        params["look"] = "bench" if name.startswith("wrong") else name
        params["print_shift_m"] = real_look.WRONG_SHIFT_M if name == "wrong print" else 0.0
        if name in ("newton", "print"):
            camera.set_light(env, look.NEWTON_LIGHT)
            looks[name] = draw(states, 1, name)[:, 0]
            continue
        looks[name] = np.zeros_like(looks["newton"])
        for s in sorted(set(sessions)):                      # the light is every copy's, so a session at a time
            azimuth, elevation = SESSION_LIGHT[s]
            camera.set_light(env, look.light_travel(azimuth + 180 * (name == "wrong light"), elevation))
            mine = np.array([x == s for x in sessions])
            looks[name][mine] = draw(states, 1, f"{name}, {s}'s light")[mine, 0]
    params.update(look="train", print_shift_m=0.0)
    looks["train"] = draw(states, args.draws, "train", lit_anyhow=True)
    np.savez_compressed(out / "drawn_looks.npz", **looks, seed=args.seed, moments=len(jobs),
                        moments_id=real_frames.moments_id(jobs))
    for old in ("act_looks.npz", "act_looks.json", "look_report.json"):      # answers to the pictures before these
        (out / old).unlink(missing_ok=True)


def draw_masks(env, states, out, jobs):
    """drawn_masks.npz: one look (--seed) a moment, its picture, each step's mask and the teacher's input."""
    import numpy as np
    import torch
    from sim_twin.rl import camera_env_cfg, mdp, real_frames

    cam = env.scene.sensors["wrist_camera"]
    term = env.observation_manager._group_obs_term_cfgs["wrist_rgb"][0].func     # the lens grid, per episode
    masks, newest = [], []
    for w in (0, 1):
        env._real_moment = states[w]
        obs, _ = env.reset(seed=args.seed)
        newest.append(obs["wrist_rgb"][:, 3:].clamp(0, 1).cpu().numpy())
        ids = mdp._t(cam.data.output["semantic_segmentation"])[..., 0]
        info = cam.data.info
        info = (info[0] if isinstance(info, list) else info)["semantic_segmentation"]
        codes = camera_env_cfg.mask_codes(info["idToLabels"])
        lut = torch.zeros(max(codes, default=0) + 1, dtype=torch.uint8, device=ids.device)
        for k, c in codes.items():
            lut[k] = c
        coded = lut[ids.long().clamp(0, len(lut) - 1)] * (ids >= 0) * (ids < len(lut))
        lens = torch.nn.functional.grid_sample(coded[:, None].float(), term.grid, mode="nearest",
                                               padding_mode="border", align_corners=False)
        masks.append(lens[:, 0].round().to(torch.uint8).cpu().numpy())
        if w == 0:
            print(f"labels: {info['idToLabels']} -> {codes}")
        else:
            teacher = obs["policy"].cpu().numpy()
            placed = geometry(env, mdp)
    pictures = np.round(np.concatenate(newest, 1) * 255).astype(np.uint8)
    masks = np.stack(masks, 1)
    share = {name: float(np.mean(masks == c)) for name, c in camera_env_cfg.MASK_CODES.items()}
    print(f"drawn_masks: {len(jobs)} moments; share of pixels {share}")
    np.savez_compressed(out / f"drawn_masks{'_nominal' if args.nominal else ''}.npz", pictures=pictures, masks=masks, teacher_obs=teacher, seed=args.seed,
                        moments=len(jobs), moments_id=real_frames.moments_id(jobs),
                        codes=json.dumps(camera_env_cfg.MASK_CODES), **placed)
    if args.nominal:
        return
    for old in ("swaps.npz", "act_swap.npz"):                # made from the masks before these
        (out / old).unlink(missing_ok=True)


def geometry(env, mdp):
    """Where the sim has things at the step, in the base frame: the camera (position, OpenCV rotation), the true arm's
    joints (degrees) and the tiles' centres. A check on the picture: the fit's camera projects them to the same pixels."""
    import torch
    from isaaclab.utils.math import matrix_from_quat
    f = mdp.frames(env)
    cam = env.scene.sensors["wrist_camera"]
    R_w = matrix_from_quat(mdp._t(cam.data.quat_w_ros).float())
    tiles = torch.stack([f.to_base(mdp._t(t.data.root_pos_w).float()) for t in mdp.tiles(env)], 1)
    return {"cam_pos": f.to_base(mdp._t(cam.data.pos_w).float()).cpu().numpy(),
            "cam_rot": (f.R.float().transpose(-1, -2) @ R_w).cpu().numpy(),
            "arm_deg": mdp.true_arm_deg(env).cpu().numpy(), "tile_pos": tiles.cpu().numpy()}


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
