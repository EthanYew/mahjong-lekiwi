"""The pickup's tasks, registered with gymnasium. Isaac Lab's train and play take them as `sim_twin.rl.tasks:<id>`
(sim_twin/rl/README.md has the commands).

- Mahjong-Pickup-FaceDown-SO101-Nominal: the teacher on the nominal scene (training step 1).
- Mahjong-Pickup-FaceDown-SO101: the teacher under the physics and setup randomisation (step 2).
- Mahjong-Pickup-FaceDown-SO101-Camera: the student, from the wrist camera, everything randomised (step 3).
- Mahjong-Pickup-FaceDown-SO101-Camera-Looks: the same with the mat's print and the light randomised too (look.py).
"""
import gymnasium as gym

_ENV = "sim_twin.rl.env_cfg"
_CAMERA = "sim_twin.rl.camera_env_cfg"
_AGENTS = "sim_twin.rl.agents"

for task_id, cfg, agent in (("Mahjong-Pickup-FaceDown-SO101-Nominal", f"{_ENV}:PickupEnvCfg", "TeacherPPOCfg"),
                            ("Mahjong-Pickup-FaceDown-SO101", f"{_ENV}:PickupRandomEnvCfg", "TeacherRandomPPOCfg")):
    gym.register(id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": cfg, "rsl_rl_cfg_entry_point": f"{_AGENTS}:{agent}",
                         "default_agent": "rsl_rl"})

for task_id, cfg in (("Mahjong-Pickup-FaceDown-SO101-Camera", "PickupCameraEnvCfg"),
                     ("Mahjong-Pickup-FaceDown-SO101-Camera-Looks", "PickupCameraLooksEnvCfg")):
    gym.register(id=task_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": f"{_CAMERA}:{cfg}",
                         "rsl_rl_cfg_entry_point": f"{_AGENTS}:StudentDistillationCfg", "default_agent": "rsl_rl"})
