"""Versioned common float32 observation. Exact offsets: docs/observations.md."""
from __future__ import annotations

import numpy as np

from contracts import Goal, MoveOutcome, PublicView, SurvivorStatus, TaskKind

OBS_VERSION = 1
CHANNELS = ("floor", "wall", "exit", "occluded", "out_of_map", "debris1",
            "debris2", "debris3", "warning", "unjoined", "following")
OBS_DIM = 145
OBS_LOW = np.zeros(OBS_DIM, dtype=np.float32)
OBS_HIGH = np.ones(OBS_DIM, dtype=np.float32)
OBS_LOW[99:109] = -1  # absent absolute positions
OBS_LOW[143:145] = -1  # signed target offsets


def encode_observation(view: PublicView) -> np.ndarray:
    terrain = view.terrain
    rx, ry = view.robot_pos
    h, w = view.grid_shape
    unjoined = np.zeros((3, 3), dtype=np.float32)
    following = np.zeros_like(unjoined)
    for survivor in view.survivors:
        if survivor.pos is None or not survivor.visible:
            continue
        ix, iy = survivor.pos[0] - rx + 1, survivor.pos[1] - ry + 1
        if 0 <= ix < 3 and 0 <= iy < 3:
            channel = unjoined if survivor.status == SurvivorStatus.NOT_JOINED else following
            channel[iy, ix] = 1
    visible = terrain["visible"]
    debris = terrain["debris"]
    channels = [terrain[k] for k in CHANNELS[:5]]
    channels += [(debris == stage) & visible for stage in (1, 2, 3)]
    channels += [terrain["warning"] & visible, unjoined, following]
    vec = list(np.stack(channels).astype(np.float32).ravel())

    def position(p):
        return [-1., -1.] if p is None else [p[0] / max(w - 1, 1), p[1] / max(h - 1, 1)]

    def onehot(value, enum):
        return [float(i == int(value)) for i in range(len(enum))]

    vec += position(view.robot_pos)
    for survivor in view.survivors:
        vec += position(survivor.pos)
    # Small legacy test maps may have only one exit; keep both slots fixed.
    for i in range(2):
        vec += position(view.exits[i] if i < len(view.exits) else None)
    vec += [view.tick / view.max_tick, float(view.robot_moved)]
    for survivor in view.survivors:
        vec += onehot(survivor.status, SurvivorStatus)
        vec += onehot(survivor.last_outcome, MoveOutcome)
    vec += onehot(view.task.kind, TaskKind) + [view.task.progress]
    sp = view.support
    vec += [float(sp.requested), float(sp.target == 0), float(sp.target == 1),
            sp.elapsed / view.max_tick]
    vec += onehot(view.goal, Goal)
    t = view.target_cell
    vec += [0., 0., 0.] if t is None else [1., float(t[0] - rx), float(t[1] - ry)]
    result = np.asarray(vec, dtype=np.float32)
    assert result.shape == (OBS_DIM,)
    return result
