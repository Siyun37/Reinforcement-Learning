"""Analysis-only JSONL logging. Do not name this module logging.py (stdlib clash)."""
from __future__ import annotations

import gzip
import json
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path

import numpy as np


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Enum):
        return value.name
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + '\n')


class TickLogger:
    def __init__(self, path):
        self.stream = None
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            opener = gzip.open if path.suffix == '.gz' else open
            kwargs = {'compresslevel': 1} if path.suffix == '.gz' else {}
            self.stream = opener(path, 'at', encoding='utf-8', **kwargs)

    def write(self, record):
        if self.stream:
            self.stream.write(json.dumps(record, ensure_ascii=False, default=json_default,
                                         separators=(',', ':')) + '\n')

    def close(self):
        if self.stream:
            self.stream.close()
            self.stream = None


def public_snapshot(view):
    """Build JSON structure without copying each terrain ndarray every tick.

    RescueEnv replaces PublicView/terrain at each step. The logger serializes
    this structure synchronously before the next step, so old arrays remain
    stable. This is a logging view, not a mutable deep-copy API.
    """
    def convert(value):
        if is_dataclass(value) and not isinstance(value, type):
            return {f.name: convert(getattr(value, f.name)) for f in fields(value)}
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, tuple):
            return tuple(convert(v) for v in value)
        if isinstance(value, list):
            return [convert(v) for v in value]
        return value
    return convert(view)


class EpisodeAnalysis:
    """Receives raw info only inside the wrapper, never passed to a policy."""
    def __init__(self, seed):
        self.seed = int(seed)
        self.episode_return = 0.
        self.requests = []
        self.arrivals = []
        self.handoffs = []
        self.rescue_ticks = [None, None]
        self.invalid_actions = 0
        self.b_join_tick = None

    def update(self, reward, info):
        self.episode_return += float(reward)
        self.invalid_actions += int(not info['action_valid'])
        for event in info['events']:
            item = {'tick': info['tick'], **event}
            if event['type'] == 'support_requested':
                self.requests.append(item)
            if event['type'] == 'support_arrived':
                self.arrivals.append(item)
            if event['type'] == 'handoff_rescue':
                self.handoffs.append(item)
            if event['type'] == 'b_joined':
                self.b_join_tick = info['tick']
        for i in info['rescued_now']:
            self.rescue_ticks[i] = info['tick']

    def finish(self, info, terminated, truncated):
        statuses = info['hidden']['survivor_status']
        rescued = statuses.count('RESCUED')
        return dict(seed=self.seed, both_rescued=rescued == 2, rescued=rescued,
                    ticks=info['tick'], episode_return=self.episode_return,
                    requests=len(self.requests), request_events=self.requests,
                    arrival_events=self.arrivals, handoff_events=self.handoffs,
                    handoff_rescues=len(self.handoffs), rescue_ticks=self.rescue_ticks,
                    b_join_tick=self.b_join_tick,
                    termination=info['termination'], terminated=terminated, truncated=truncated,
                    survivor_status=statuses, survivor_type=info['hidden']['survivor_type'],
                    support_delay=info['hidden']['support_delay'], invalid_actions=self.invalid_actions)
