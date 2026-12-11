"""RSL-RL settings for the pickup's teacher (PPO) and student (distillation): IsaacLabTutorial's for its SO-101 vial
task (docs/sim_rl_pickup.md, "Learning configuration"), with this task's names."""
import torch
from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from rsl_rl.algorithms import Distillation
from tensordict import TensorDict


@configclass
class TeacherPPOCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    num_steps_per_env = 64
    max_iterations = 1500
    save_interval = 50
    experiment_name = "teacher"
    run_name = ""
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    clip_actions = 1.0
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.2, std_type="log", std_range=(0.05, 0.3)))
    critic = RslRlMLPModelCfg(hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005, num_learning_epochs=5,
        num_mini_batches=8, learning_rate=3.0e-4, schedule="adaptive", gamma=0.995, lam=0.95, desired_kl=0.01,
        max_grad_norm=1.0)


@configclass
class TeacherRandomPPOCfg(TeacherPPOCfg):
    """The randomised stage, which starts from the nominal teacher: less exploring, and no bonus for it.

    With the tutorial's entropy bonus the actor's noise grew to 0.25 of a step (about 1.1° a joint a step, several mm at
    the tip), and the deterministic teacher kept the safe margin the noisy one needed: it stopped 1-2 mm over the
    close band's middle, and a teacher started 5 mm lower was trained straight back up (sim_twin/rl/README.md)."""

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.08, std_type="log", std_range=(0.03, 0.1)))
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.0, num_learning_epochs=5,
        num_mini_batches=8, learning_rate=3.0e-4, schedule="adaptive", gamma=0.995, lam=0.95, desired_kl=0.01,
        max_grad_norm=1.0)


class BoundedTeacherDistillation(Distillation):
    """Distillation whose labels are the teacher's actions clipped to [-1, 1], as the env applies them."""

    def act(self, obs: TensorDict) -> torch.Tensor:
        actions = super().act(obs)
        self.transition.privileged_actions = self.transition.privileged_actions.clamp(-1.0, 1.0)
        return actions


@configclass
class StudentDistillationCfg(RslRlDistillationRunnerCfg):
    """DAgger-style: the student drives, the frozen teacher labels every state it reaches."""

    seed = 42
    num_steps_per_env = 32
    max_iterations = 1500
    save_interval = 100
    experiment_name = "student"
    run_name = ""
    obs_groups = {"student": ["wrist_rgb", "proprioception"], "teacher": ["policy"]}
    clip_actions = 1.0
    student = RslRlCNNModelCfg(
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(output_channels=[16, 32, 32], kernel_size=[5, 3, 3], stride=[2, 2, 2],
                                        activation="elu"),
        hidden_dims=[256, 128], activation="elu", obs_normalization=True,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.05, std_type="log"))
    # must mirror the teacher's actor so its checkpoint loads
    teacher = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.2, std_type="log", std_range=(0.05, 0.3)))
    algorithm = RslRlDistillationAlgorithmCfg(
        class_name="sim_twin.rl.agents:BoundedTeacherDistillation", num_learning_epochs=4, learning_rate=5.0e-4,
        gradient_length=1, max_grad_norm=1.0, loss_type="mse")
