"""
policy_v9.py -- SB3 policy with a tanh-bounded mean action.

Why: the env clips actions to [-1, 1], so a mean beyond +-1 costs nothing.
With the old setup the mean drifted out to several times the limit and
the policy became bang-bang (full turn / full speed ~95 % of the time).
Here the mean is tanh(network output), so it can't leave (-1, 1): "full
speed" is still available, but fine steering never sits behind a wall of
saturated outputs. The Gaussian noise around it is clamped separately
by the trainer (std 0.05-0.70).

Models trained with sb3_trainer_v9.py store this class by name, so
COPY THIS FILE NEXT TO THE MODEL on the robot (policy_runtime.py's
PPO.load() then finds it). Loading without it fails with a clear
"No module named 'policy_v9'" error -- it can't silently load wrong.
"""

import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class TanhMeanPolicy(ActorCriticPolicy):
    def _get_action_dist_from_latent(self, latent_pi):
        if isinstance(self.action_dist, DiagGaussianDistribution):
            mean_actions = torch.tanh(self.action_net(latent_pi))
            return self.action_dist.proba_distribution(mean_actions, self.log_std)
        return super()._get_action_dist_from_latent(latent_pi)
