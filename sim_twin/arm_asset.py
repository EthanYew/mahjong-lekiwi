"""How Isaac Lab's SO-101 asset sits against mahjong.kinematics: where its root goes, its gripper's units and its joint
limits. No Isaac here (numpy only), so scene.py and the RL task (sim_twin/rl) share it.
"""
import math

import numpy as np

from mahjong import config, kinematics
from sim_twin import spec

JOINTS = list(config.JOINTS)
# lerobot gripper percent -> the asset's gripper radians: IsaacLabTutorial's example joint map, not yet checked on the
# arm (its "verified" is false). The arm joints are lerobot degrees = URDF degrees, as mahjong.kinematics assumes.
GRIPPER_RAD_PER_PCT, GRIPPER_RAD_AT_0 = 0.022232809548481614, -0.21826654582754615
# The asset's joint limits in radians: the arm joints as mahjong.kinematics has them (the same so101_new_calib model,
# and what the asset reports), wrist roll and gripper from IsaacLabTutorial's joint map. The real arm rests on its
# stops, past the shoulder_lift and elbow_flex limits (as in mahjong/motion_watch.py), so a starting pose is clamped.
ASSET_LIMITS_RAD = {**{j: tuple(math.radians(v) for v in lim) for j, lim in kinematics.JOINT_LIMITS_DEG.items()},
                    "wrist_roll": (-2.6879992, 2.7853589), "gripper": (-0.19603372, 1.98278165)}

# The asset's root frame is the URDF base turned -90 degrees about z (fk check, 2026-12-03; IsaacLabTutorial spawns it
# with +90 for the same reason), so it is spawned turned +90 to put mahjong.kinematics' base frame where spec says.
ASSET_YAW_TO_URDF = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

# And its root sits this far from the URDF base's origin, in the base frame (fk check, 2026-12-03: the same offset at
# every pose tried, so it is the root, not a link). The asset is spawned shifted back by it.
# The asset's gripper link is turned this far about the wrist roll's axis from mahjong.kinematics' (--fk-check,
# 2026-12-10: the same at every pose). Unnoticed while the jaws were pasted; seen by its own jaws the camera has it.
ASSET_ROLL_DEG = 2.8
ASSET_ROOT_OFFSET_BASE = np.array([-0.0157, 0.0210, 0.0326])


def xyzw(wxyz):
    w, x, y, z = wxyz
    return (x, y, z, w)


def yaw_xyzw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def asset_position():
    return tuple((np.asarray(spec.base_position()) - spec.base_rotation() @ ASSET_ROOT_OFFSET_BASE).tolist())


def asset_quat_xyzw():
    return xyzw(spec.quat_wxyz(spec.base_rotation() @ ASSET_YAW_TO_URDF))


def lerobot_to_rad(pose):
    """A lerobot pose dict (degrees, gripper 0-100) as the asset's joint radians, in config.JOINTS order."""
    return [math.radians(pose[j]) if j != "gripper" else GRIPPER_RAD_AT_0 + GRIPPER_RAD_PER_PCT * pose[j]
            for j in JOINTS]


def rad_to_lerobot(rad):
    """The inverse of lerobot_to_rad: joint radians (config.JOINTS order) as a lerobot pose dict."""
    return {j: math.degrees(v) if j != "gripper" else (v - GRIPPER_RAD_AT_0) / GRIPPER_RAD_PER_PCT
            for j, v in zip(JOINTS, rad, strict=True)}
