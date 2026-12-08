"""Public-only planning, fixed encoding, stage-3 targeting, logs and real PPO updates."""
import copy
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contracts import Action, EnvConfig
from env import RescueEnv, USING_FALLBACK_OBS, USING_FALLBACK_PLANNER
from generation import from_ascii
from gym_env import FrameStack, RescueGymEnv, TRAIN_SEED_MAX
from observations import OBS_DIM, encode_observation
from planner import plan_next_cell
from policies import RulePolicy
from scenarios import load_seeds

CORRIDOR = ['#######', '#A3.B.E', '#######']


def corridor_env(adapter=False, **kwargs):
    world = from_ascii(CORRIDOR, survivor_type=('light', 'light'), support_delay=2)
    world.rng.move_u[:] = 0
    env = RescueGymEnv(**kwargs) if adapter else RescueEnv(**kwargs)
    env.reset(seed=7, options={'world': world})
    return env


def test_real_imports_and_fixed_layout_on_legacy_maps():
    assert not USING_FALLBACK_OBS and not USING_FALLBACK_PLANNER
    obs = encode_observation(corridor_env().view)
    assert obs.shape == (145,) and obs.dtype == np.float32
    assert obs[107:109].tolist() == [-1, -1]
    assert obs[111:117].tolist() == [0, 1, 0, 0, 0, 0]
    assert obs[117:120].tolist() == [1, 0, 0]
    assert obs[129:133].tolist() == [1, 0, 0, 0]
    assert obs[142:].tolist() == [0, 0, 0]


def test_stage3_corridor_direct_target_and_remove():
    env = corridor_env()
    assert plan_next_cell(env.view, (4, 1), ()) is None
    *_, info = env.step(Action.GOTO_B)
    assert not info['action_valid'] and env.target_cell is None
    *_, info = env.step(Action.MOVE_E)
    assert not info['action_valid'] and env.target_cell == (2, 1)
    for _ in range(4):
        *_, info = env.step(Action.REMOVE)
        assert info['action_valid']
    assert env.world.debris[1, 2] == 2
    assert {'type': 'debris_removed', 'cell': (2, 1), 'before': 3, 'after': 2} in info['events']
    for _ in range(5):
        env.step(Action.REMOVE)
    env.step(Action.MOVE_E)
    assert env.robot_pos == (2, 1) and env.world.debris[1, 2] == 0


def test_wall_only_route_leaves_debris_to_ppo():
    import torch
    from models import available_actions

    env = corridor_env(plan_without_debris=True)
    assert not available_actions(torch.as_tensor(encode_observation(env.view)))[Action.MOVE_E]
    env.step(Action.GOTO_B)
    assert env.robot_pos == (1, 1)
    assert env.target_cell == (2, 1)
    assert env.view.terrain['debris'][1, 2] == 3
    mask = available_actions(torch.as_tensor(encode_observation(env.view)))
    assert mask[Action.REMOVE] and mask[Action.DETOUR]
    assert not mask[Action.CROSS] and not mask[Action.GOTO_B] and not mask[Action.MOVE_E]
    for _ in range(4):
        *_, info = env.step(Action.REMOVE)
        assert info['action_valid']
    assert available_actions(torch.as_tensor(encode_observation(env.view)))[Action.CROSS]

    *_, info = env.step(Action.DETOUR)
    assert info['action_valid']
    assert (2, 1) in env.excluded and env.target_cell is None
    assert available_actions(torch.as_tensor(encode_observation(env.view)))[Action.MOVE_E]


def test_planner_visibility_exclusions_costs_and_corners():
    env = RescueEnv(fixed_map='empty')
    env.reset(seed=0)
    v = copy.deepcopy(env.view)
    v.robot_pos = (5, 5)
    for value in v.terrain.values():
        value[:] = 0
    v.terrain['visible'][:] = 1
    v.terrain['debris'][1, 2] = 2
    assert plan_next_cell(v, (7, 5), ()) not in (None, (6, 5))
    assert plan_next_cell(v, (7, 5), {(7, 5)}) is None
    assert plan_next_cell(v, (-1, 5), ()) is None
    v.terrain['debris'][:] = 0
    v.terrain['wall'][0, 1] = 1
    v.terrain['wall'][1, 2] = 1
    assert plan_next_cell(v, (6, 4), ()) != (6, 4)
    v.terrain['visible'][0, 0] = 0
    before = plan_next_cell(v, (2, 2), ())
    v.terrain['wall'][0, 0] = 1
    v.terrain['debris'][0, 0] = 3
    assert plan_next_cell(v, (2, 2), ()) == before
    assert plan_next_cell(v, (14, 14), ()) is not None


def test_hidden_info_isolated_and_arrival_handoff_logs(tmp_path):
    path = tmp_path / 'ticks.jsonl.gz'
    env = corridor_env(adapter=True, log_path=path)
    assert 'hidden' not in env.reset(seed=8, options={'world': env.core.world})[1]
    before = encode_observation(env.public_view)
    env.core.survivors[0].type = 'severe'
    env.core.world.support_delay = 3
    env.core.world.risk[1, 5] = 2
    assert np.array_equal(before, encode_observation(env.core._build_view()))
    for action in (Action.REQUEST_A, Action.WAIT, Action.WAIT, Action.WAIT, Action.WAIT):
        *_, info = env.step(action)
        assert 'hidden' not in info and 'events' not in info
    env.close()
    records = [json.loads(line) for line in gzip.open(path, 'rt')]
    ticks = [r for r in records if r['record'] == 'tick']
    events = [e['type'] for r in ticks for e in r['events']]
    assert {'support_requested', 'support_arrived', 'handoff_rescue'} <= set(events)
    assert ticks[-1]['hidden']['survivor_type'][0] == 'severe'
    assert 'risk_snapshot' in ticks[-1]['hidden']
    assert len(ticks[-1]['observation']) == OBS_DIM


def test_auto_reset_seed_reproducibility_and_stack_reset():
    from stable_baselines3.common.vec_env import DummyVecEnv
    def trace():
        core = RescueGymEnv(config=EnvConfig(max_tick=2), fixed_map='empty')
        vec = DummyVecEnv([lambda: FrameStack(core, 8)])
        vec.seed(123)
        initial = vec.reset().copy()
        assert initial.shape == (1, 145 * 8)
        assert np.all(initial[0, :-145] == 0)
        assert vec.observation_space.contains(initial[0])
        seen = [vec.reset_infos[0]['seed']]
        for _ in range(6):
            obs, _, done, infos = vec.step([Action.WAIT])
            if done[0]:
                assert np.all(obs[0, :-145] == 0)
                assert infos[0]['terminal_observation'].shape == (1160,)
                seen.append(vec.reset_infos[0]['seed'])
        vec.close()
        return initial, seen
    a, seeds_a = trace()
    b, seeds_b = trace()
    assert np.array_equal(a, b) and seeds_a == seeds_b
    assert len(set(seeds_a)) == 4 and all(s < TRAIN_SEED_MAX for s in seeds_a)


def test_seed_manifests_disjoint_and_reserved():
    val, final = load_seeds('validation'), load_seeds('final')
    assert len(val) == 500 and len(final) == 1000
    assert not set(val) & set(final)
    assert min(val + final) >= TRAIN_SEED_MAX


def test_rule_full_episodes_and_baseline_requests():
    from evaluate import evaluate_policy
    results = {name: evaluate_policy(RulePolicy(name), [1_000_000_000], tick_logs=False)
               for name in ('rule', 'request-a', 'no-support')}
    assert results['request-a']['mean_requests'] == 1
    assert results['no-support']['mean_requests'] == 0
    assert all(r['episodes'] == 1 and 0 < r['mean_ticks'] <= 600 for r in results.values())


@pytest.mark.parametrize('kind', ['ppo', 'stack', 'recurrent'])
def test_training_checkpoint_inference_and_memory_reset(kind, tmp_path):
    import torch
    from models import ModelPolicy, make_model, load_model
    from stable_baselines3.common.vec_env import DummyVecEnv
    torch.set_num_threads(1)
    env = RescueGymEnv(config=EnvConfig(max_tick=4), fixed_map='empty')
    vec = DummyVecEnv([lambda: FrameStack(env, 8) if kind == 'stack' else env])
    model = make_model(kind, vec, seed=23, n_steps=8, batch_size=8, n_epochs=1)
    assert model.gamma == .999
    encoder = model.policy.features_extractor.encoder
    assert encoder[1].out_features == encoder[3].out_features == 128
    if kind == 'recurrent':
        assert model.policy.lstm_actor.input_size == model.policy.lstm_actor.hidden_size == 128
        assert model.policy.lstm_critic is not None
    weights = encoder[1].weight.detach().clone()
    model.learn(16)
    assert not torch.equal(weights, encoder[1].weight)
    path = tmp_path / f'{kind}.zip'
    model.save(path)
    runner = ModelPolicy(load_model(path, kind), kind)
    obs, _ = env.reset(seed=123)
    action = runner.act(obs)
    assert 0 <= action < 20
    runner.act(obs)
    runner.reset()
    assert runner.state is None and runner.episode_start
    assert runner.act(obs) == action
    if kind == 'stack':
        other = FrameStack(RescueGymEnv(config=EnvConfig(max_tick=4), fixed_map='empty'), 8)
        expected, _ = other.reset(seed=123)
        assert np.array_equal(np.concatenate(runner.frames), expected)
        other.close()
    vec.close()
    # Recreate the optimizer, model and auto-reset stream from the same seed.
    duplicate = DummyVecEnv([lambda: FrameStack(RescueGymEnv(config=EnvConfig(max_tick=4), fixed_map='empty'), 8)
                             if kind == 'stack' else RescueGymEnv(config=EnvConfig(max_tick=4), fixed_map='empty')])
    repeated = make_model(kind, duplicate, seed=23, n_steps=8, batch_size=8, n_epochs=1)
    repeated.learn(16)
    for name, tensor in model.policy.state_dict().items():
        assert torch.equal(tensor, repeated.policy.state_dict()[name]), name
    duplicate.close()


@pytest.mark.parametrize('kind', ['ppo', 'stack', 'recurrent'])
def test_public_action_mask_blocks_logged_failure_modes(kind, tmp_path):
    import torch
    from models import ModelPolicy, available_actions, load_model, make_model
    from stable_baselines3.common.vec_env import DummyVecEnv

    torch.set_num_threads(1)
    env = RescueGymEnv(fixed_map='empty')
    vec = DummyVecEnv([lambda: FrameStack(env, 8) if kind == 'stack' else env])
    try:
        model = make_model(kind, vec)
        with torch.no_grad():
            head = model.policy.action_net
            head.weight.zero_()
            head.bias.zero_()
            head.bias[[Action.REQUEST_B, Action.SUPPORT_B, Action.RELEASE]] = 100
            head.bias[Action.REQUEST_A] = 90
            head.bias[Action.WAIT] = 80
        path = tmp_path / 'masked.zip'
        model.save(path)
        runner = ModelPolicy(load_model(path, kind), kind)
        obs, _ = env.reset(seed=0)
        assert runner.act(obs) == Action.REQUEST_A
        policy_obs = np.concatenate(runner.frames) if kind == 'stack' else obs
        batch = torch.as_tensor(policy_obs).unsqueeze(0)
        expected = torch.tensor([Action.REQUEST_A])
        recurrent_args = (model._last_lstm_states, torch.ones(1)) if kind == 'recurrent' else ()
        with torch.no_grad():
            sampled = model.policy(batch, *recurrent_args)[0]
            _, log_prob, _ = model.policy.evaluate_actions(batch, expected, *recurrent_args)
        assert torch.equal(sampled, expected)
        assert log_prob.item() > -.01
        obs, _, _, _, info = env.step(Action.REQUEST_A)
        assert info['action_valid']
        assert runner.act(obs) == Action.WAIT
        for _ in range(51):
            obs, _, _, _, _ = env.step(Action.WAIT)
        mask = available_actions(torch.as_tensor(obs))
        assert not mask[Action.REQUEST_A] and not mask[Action.REQUEST_B]
        assert runner.act(obs) == Action.WAIT
    finally:
        vec.close()


def test_seed_aggregate_ci_and_no_mixing_runs(tmp_path):
    import subprocess
    paths = []
    for i, value in enumerate((.2, .4, .6)):
        p = tmp_path / f'seed{i}.json'
        p.write_text(json.dumps(dict(seed_sha256='same', model_kind='ppo', training_seed=i,
                                    both_rescued_rate=value)))
        paths.append(str(p))
    result = tmp_path / 'aggregate.json'
    proc = subprocess.run([sys.executable, 'summarize.py', *paths, '--output', str(result)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(result.read_text())
    assert summary['both_rescued_rate_mean'] == pytest.approx(.4)
    assert summary['ci95'][0] < .4 < summary['ci95'][1]
    bad = subprocess.run([sys.executable, 'summarize.py', paths[0], paths[0], paths[2], '--output', str(result)], capture_output=True, text=True)
    assert bad.returncode != 0 and 'distinct' in bad.stderr
