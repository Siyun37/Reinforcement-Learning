"""Common MLP encoder; recurrent encoder is BEFORE the LSTM, not after it."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy

from contracts import ACTION_TO_DIR, Action, N_ACTIONS, SurvivorStatus, TaskKind
from observations import OBS_DIM


ACTION_MASK_VERSION = 5


def available_actions(observations, version=ACTION_MASK_VERSION):
    """Mask known invalid actions from the latest public frame (observations v1)."""
    obs = observations[..., -OBS_DIM:]
    robot = obs[..., 99:101]
    statuses = (obs[..., 111:117], obs[..., 120:126])
    supported = [s[..., SurvivorStatus.SUPPORTED] > .5 for s in statuses]
    holding = supported[0] | supported[1]
    requested = obs[..., 134] > .5
    mask = torch.ones((*obs.shape[:-1], N_ACTIONS), dtype=torch.bool, device=obs.device)
    mask[..., Action.RELEASE] = holding
    if version >= 2:
        dx, dy = obs[..., 143], obs[..., 144]
        has_target = obs[..., 142] > .5
        cell = ((dy.long() + 1) * 3 + dx.long() + 1).unsqueeze(-1)
        debris = (obs[..., 45:54] + obs[..., 54:63] + obs[..., 63:72]).gather(-1, cell).squeeze(-1)
        mask[..., Action.REMOVE] = has_target & (dx.abs() + dy.abs() == 1) & ~holding & (debris > 0)
        if version >= 3:
            occluded = obs[..., 27:36].gather(-1, cell).squeeze(-1) > .5
            mask[..., Action.DETOUR] = has_target & ((debris > 0) | occluded)
    if version >= 3:
        b_position = obs[..., 103:105]
        mask[..., Action.GOTO_B] = (b_position >= 0).all(dim=-1) & (b_position != robot).any(dim=-1)
    if version >= 4:
        for action, exit_position in ((Action.GOTO_EXIT1, obs[..., 105:107]),
                                      (Action.GOTO_EXIT2, obs[..., 107:109])):
            mask[..., action] = (exit_position >= 0).all(dim=-1) & (exit_position != robot).any(dim=-1)
    if version >= 5:
        active_goal = obs[..., 139:142] > .5
        can_seek_goal = (active_goal & mask[..., :3]).any(dim=-1)
        mask[..., Action.MOVE_N:Action.MOVE_NW + 1] = (can_seek_goal & ~has_target).unsqueeze(-1)
        mask[..., :3] &= ~(active_goal & (has_target & (debris > 0)).unsqueeze(-1))
        crossable = (obs[..., 45:54] + obs[..., 54:63]).gather(-1, cell).squeeze(-1) > 0
        mask[..., Action.CROSS] = has_target & (crossable | occluded)
    for status, is_supported, pos, start, request in zip(
        statuses, supported, (obs[..., 101:103], obs[..., 103:105]),
        (Action.SUPPORT_A, Action.SUPPORT_B), (Action.REQUEST_A, Action.REQUEST_B),
    ):
        accompanying = status[..., SurvivorStatus.ACCOMPANYING] > .5
        mask[..., start] = accompanying & ~holding & (pos == robot).all(dim=-1)
        mask[..., request] = (accompanying | is_supported) & ~requested

    # While crossing, only continuing or moving back to the origin can execute.
    crossing = obs[..., 129 + TaskKind.CROSS] > .5
    crossing_mask = torch.zeros_like(mask)
    crossing_mask[..., Action.CROSS] = True
    for action, (dx, dy) in ACTION_TO_DIR.items():
        crossing_mask[..., action] = (obs[..., 142] > .5) & (obs[..., 143] == dx) & (obs[..., 144] == dy)
    return torch.where(crossing.unsqueeze(-1), crossing_mask, mask)


class ActionMaskPolicyMixin:
    """Apply the same mask to rollout, PPO log-prob updates, and predict()."""

    def __init__(self, *args, action_mask_version=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_mask_version = action_mask_version

    @contextmanager
    def _using_action_mask(self, obs):
        previous = getattr(self, '_public_action_mask', None)
        self._public_action_mask = available_actions(obs, self.action_mask_version)
        try:
            yield
        finally:
            self._public_action_mask = previous

    def forward(self, obs, *args, **kwargs):
        with self._using_action_mask(obs):
            return super().forward(obs, *args, **kwargs)

    def evaluate_actions(self, obs, *args, **kwargs):
        with self._using_action_mask(obs):
            return super().evaluate_actions(obs, *args, **kwargs)

    def get_distribution(self, obs, *args, **kwargs):
        with self._using_action_mask(obs):
            return super().get_distribution(obs, *args, **kwargs)

    def _get_action_dist_from_latent(self, latent_pi):
        logits = self.action_net(latent_pi)
        return self.action_dist.proba_distribution(
            action_logits=logits.masked_fill(~self._public_action_mask, torch.finfo(logits.dtype).min))


class MaskedActorCriticPolicy(ActionMaskPolicyMixin, ActorCriticPolicy):
    pass


class MaskedRecurrentActorCriticPolicy(ActionMaskPolicyMixin, RecurrentActorCriticPolicy):
    pass


class SharedEncoder(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=128)
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(observation_space.shape)), 128),
                                     nn.Tanh(), nn.Linear(128, 128), nn.Tanh())

    def forward(self, observations):
        return self.encoder(observations)


def make_model(kind, env, *, seed=0, n_steps=100, batch_size=100, n_epochs=10, device='cpu', ent_coef=0.0):
    if kind not in ('ppo', 'stack', 'recurrent'):
        raise ValueError(kind)
    kwargs = dict(action_mask_version=ACTION_MASK_VERSION, features_extractor_class=SharedEncoder, share_features_extractor=True,
                  net_arch=[], activation_fn=nn.Tanh)
    algo, policy = PPO, MaskedActorCriticPolicy
    if kind == 'recurrent':
        algo, policy = RecurrentPPO, MaskedRecurrentActorCriticPolicy
        # Shared MLP, separate actor and critic LSTMs so both receive gradients.
        kwargs.update(lstm_hidden_size=128, n_lstm_layers=1, shared_lstm=False,
                      enable_critic_lstm=True)
    return algo(policy, env, policy_kwargs=kwargs, gamma=.999, n_steps=n_steps,
                batch_size=batch_size, n_epochs=n_epochs, learning_rate=3e-4,
                gae_lambda=.95, clip_range=.2, ent_coef=ent_coef, seed=seed, device=device, verbose=0)


class ModelPolicy:
    """Single-episode inference; identical zero-padded stack ordering to VecFrameStack."""
    def __init__(self, model, kind, stack=8):
        self.model, self.kind, self.stack = model, kind, stack
        self.plan_without_debris = getattr(model.policy, 'action_mask_version', 0) >= 5
        self.reset()

    def reset(self):
        self.state = None
        self.episode_start = True
        self.frames = deque(maxlen=self.stack)

    def act(self, obs):
        if self.kind == 'stack':
            if not self.frames:
                self.frames.extend(np.zeros_like(obs) for _ in range(self.stack - 1))
            self.frames.append(obs.copy())
            obs = np.concatenate(self.frames)
        if self.kind == 'recurrent':
            action, self.state = self.model.predict(obs, state=self.state,
                         episode_start=np.array([self.episode_start]), deterministic=True)
        else:
            action, _ = self.model.predict(obs, deterministic=True)
        self.episode_start = False
        return int(np.asarray(action).item())


def load_model(path, kind, device='cpu'):
    return (RecurrentPPO if kind == 'recurrent' else PPO).load(path, device=device)
