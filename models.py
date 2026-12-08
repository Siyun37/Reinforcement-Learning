"""Common MLP encoder; recurrent encoder is BEFORE the LSTM, not after it."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib import RecurrentPPO


class SharedEncoder(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=128)
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(observation_space.shape)), 128),
                                     nn.Tanh(), nn.Linear(128, 128), nn.Tanh())

    def forward(self, observations):
        return self.encoder(observations)


def make_model(kind, env, *, seed=0, n_steps=100, batch_size=100, n_epochs=10, device='cpu'):
    if kind not in ('ppo', 'stack', 'recurrent'):
        raise ValueError(kind)
    kwargs = dict(features_extractor_class=SharedEncoder, share_features_extractor=True,
                  net_arch=[], activation_fn=nn.Tanh)
    algo, policy = PPO, 'MlpPolicy'
    if kind == 'recurrent':
        algo, policy = RecurrentPPO, 'MlpLstmPolicy'
        # Shared MLP, separate actor and critic LSTMs so both receive gradients.
        kwargs.update(lstm_hidden_size=128, n_lstm_layers=1, shared_lstm=False,
                      enable_critic_lstm=True)
    return algo(policy, env, policy_kwargs=kwargs, gamma=.999, n_steps=n_steps,
                batch_size=batch_size, n_epochs=n_epochs, learning_rate=3e-4,
                gae_lambda=.95, clip_range=.2, ent_coef=0., seed=seed, device=device, verbose=0)


class ModelPolicy:
    """Single-episode inference; identical zero-padded stack ordering to VecFrameStack."""
    def __init__(self, model, kind, stack=8):
        self.model, self.kind, self.stack = model, kind, stack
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
