"""Log optimization must preserve every decoded field and actual input frame."""
from dataclasses import asdict
from pathlib import Path
import gzip
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import Action
from episode_logging import json_default
from gym_env import RescueGymEnv


def test_fast_logs_keep_snapshot_and_observation_values(tmp_path):
    path = tmp_path / 'ticks.jsonl.gz'
    env = RescueGymEnv(fixed_map='empty', log_path=path)
    obs, _ = env.reset(seed=4)
    expected = []
    for action in [Action.MOVE_E, Action.WAIT, Action.MOVE_S, Action.REQUEST_A] * 3:
        expected.append((obs.copy(), json.loads(json.dumps(asdict(env.public_view), default=json_default))))
        # The caller may mutate its array; the logger must keep the actual frame.
        obs[:] = 0
        obs, _, te, tr, _ = env.step(action)
        if te or tr:
            break
    env.close()
    records = [json.loads(line) for line in gzip.open(path, 'rt')]
    ticks = [r for r in records if r['record'] == 'tick']
    assert len(ticks) == len(expected)
    for row, (frame, snapshot) in zip(ticks, expected):
        assert np.array_equal(row['observation'], frame)
        assert row['before'] == snapshot
