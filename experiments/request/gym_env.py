"""Gymnasium adapter. Raw hidden info/events stay inside analysis logging."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from contracts import N_ACTIONS
from env import RescueEnv
from episode_logging import EpisodeAnalysis, TickLogger, public_snapshot
from observations import OBS_DIM, OBS_HIGH, OBS_LOW

# Training automatically generated scenarios cannot overlap held-out seed ranges.
TRAIN_SEED_MAX = 1_000_000_000


class RescueGymEnv(gym.Env):
    metadata = {'render_modes': ['ansi'], 'render_fps': 10}

    def __init__(self, *, config=None, fixed_map=None, log_path=None, render_mode=None,
                 plan_without_debris=False):
        kwargs = {'fixed_map': fixed_map, 'plan_without_debris': plan_without_debris}
        if config is not None:
            kwargs['config'] = config
        self.core = RescueEnv(**kwargs)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(OBS_LOW.copy(), OBS_HIGH.copy(), (OBS_DIM,), np.float32)
        if render_mode not in (None, 'ansi'):
            raise ValueError('Only ansi rendering is supported')
        self.render_mode = render_mode
        self.logger = TickLogger(log_path)
        self.analysis = None
        self.last_episode_analysis = None
        self.episode_id = 0
        self._used_training_seeds = set()

    @property
    def public_view(self):
        return self.core.view

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            # Re-seeding also replays all subsequent reset(seed=None) scenarios.
            self._used_training_seeds.clear()
            self.action_space.seed(seed)
            scenario_seed = int(seed)
        else:
            scenario_seed = int(self.np_random.integers(TRAIN_SEED_MAX))
            while scenario_seed in self._used_training_seeds:
                scenario_seed = int(self.np_random.integers(TRAIN_SEED_MAX))
        self._used_training_seeds.add(scenario_seed)
        obs, raw = self.core.reset(seed=scenario_seed, options=options)
        self._last_observation = obs.copy()
        self.analysis = EpisodeAnalysis(scenario_seed)
        self.last_episode_analysis = None
        self.episode_id += 1
        if self.logger.stream:
            self.logger.write(dict(record='reset', episode=self.episode_id, seed=scenario_seed,
                                   observation=obs, public=public_snapshot(self.public_view),
                                   hidden=raw['hidden']))
        return obs, {'tick': 0, 'seed': scenario_seed}

    def step(self, action):
        before = public_snapshot(self.public_view) if self.logger.stream else None
        obs_before = self._last_observation if self.logger.stream else None
        obs, reward, terminated, truncated, raw = self.core.step(action)
        self._last_observation = obs.copy()
        self.analysis.update(reward, raw)
        if terminated or truncated:
            self.last_episode_analysis = self.analysis.finish(raw, terminated, truncated)
        if self.logger.stream:
            self.logger.write(dict(record='tick', episode=self.episode_id, seed=self.analysis.seed,
                                   observation=obs_before, next_observation=obs,
                                   before=before, after=public_snapshot(self.public_view),
                                   reward=reward, terminated=terminated, truncated=truncated, **raw))
        # Arrival/handoff events would reveal D, so neither events nor hidden are
        # exposed through Gymnasium info. Full raw info is only written above.
        info = {k: v for k, v in raw.items() if k not in ('hidden', 'events')}
        return obs, reward, terminated, truncated, info

    def render(self):
        return self.core.render()

    def close(self):
        self.logger.close()


class FrameStack(gym.ObservationWrapper):
    """Flat oldest-to-newest frames, zero history at every reset (also auto-reset)."""
    def __init__(self, env, stack=8):
        from collections import deque
        super().__init__(env)
        if stack < 1:
            raise ValueError('stack must be positive')
        self.stack = stack
        self.frames = deque(maxlen=stack)
        space = env.observation_space
        self.observation_space = spaces.Box(np.tile(space.low, stack), np.tile(space.high, stack), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        self.frames.extend(np.zeros_like(obs) for _ in range(self.stack - 1))
        return self.observation(obs), info

    def observation(self, observation):
        self.frames.append(observation.copy())
        return np.concatenate(self.frames).astype(np.float32)
