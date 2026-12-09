"""Monitoring must preserve the submitted experiment and its updates."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_diagnostic_wrapper_does_not_change_public_api_rewards_or_scenarios():
    from contracts import Action, EnvConfig
    from generation import from_ascii
    from gym_env import RescueGymEnv
    from colab_support import DiagnosticRescueEnv
    world = from_ascii(['#######', '#A.B..E', '#######'],
                       survivor_type=('light','light'), support_delay=2)
    world.rng.move_u[:] = 0
    config = EnvConfig(max_tick=6, b_join_reward=1, request_cost=1)
    plain = RescueGymEnv(config=config, plan_without_debris=True)
    monitored = DiagnosticRescueEnv(config=config, plan_without_debris=True)
    a, ai = plain.reset(seed=8, options={'world':copy.deepcopy(world)})
    b, bi = monitored.reset(seed=8, options={'world':copy.deepcopy(world)})
    assert np.array_equal(a,b) and ai==bi
    for action in [Action.GOTO_B,Action.GOTO_B]+[Action.WAIT]*4:
        ar=plain.step(action);br=monitored.step(action)
        assert np.array_equal(ar[0],br[0]) and ar[1:]==br[1:]
    for key,value in plain.last_episode_analysis.items():
        assert monitored.last_episode_analysis[key]==value
    assert monitored.last_episode_analysis['b_join_tick']==2
    assert monitored.last_episode_analysis['action_counts']=={'GOTO_B':2,'WAIT':4}
    assert monitored.last_episode_analysis['robot_moves']==2
    plain.close();monitored.close()


@pytest.mark.parametrize('kind',['ppo','stack'])
def test_colab_entrypoint_preserves_weights_and_records_actual_configuration(kind,tmp_path):
    import torch
    from models import load_model
    root = Path(__file__).resolve().parents[1]
    common=['--kind',kind,'--seed','1','--timesteps','16','--n-steps','8',
            '--batch-size','8','--epochs','1','--eval-freq','8','--eval-limit','1',
            '--b-join-reward','1','--request-cost','1','--device','cpu','--no-tick-log']
    for script,label in [('train.py','original'),('colab_train.py','colab')]:
        args=[sys.executable,'-u',script,*common,'--output',str(tmp_path/label)]
        if label=='colab':args+=['--progress-freq','8']
        run=subprocess.run(args,cwd=root,capture_output=True,text=True)
        assert run.returncode==0,run.stdout+run.stderr
        if label=='colab':
            assert 'TRAIN tick=8/16' in run.stdout
            assert 'VALIDATION START' in run.stdout and 'VALIDATION END' in run.stdout
    a=load_model(tmp_path/'original/final.zip',kind)
    b=load_model(tmp_path/'colab/final.zip',kind)
    for name,tensor in a.policy.state_dict().items():
        assert torch.equal(tensor,b.policy.state_dict()[name]),name
    data=json.loads((tmp_path/'colab/colab_execution.json').read_text())
    assert data['effective_training_config']['b_join_reward']==1
    assert data['effective_training_config']['request_cost']==1
    assert data['effective_evaluation_config']['b_join_reward']==0
    assert data['action_mask_version']==5 and data['plan_without_debris']
    assert data['actual_device']=='cpu'
    progress=json.loads((tmp_path/'colab/progress.json').read_text())
    assert progress['training_ticks']==16 and progress['phase']=='completed'
    assert (tmp_path/'colab/latest.zip').is_file()
    curve=json.loads((tmp_path/'colab/validation_curve.json').read_text())
    assert [r['training_ticks'] for r in curve]==[8,16]
    assert all('action_counts' in r and 'b_joined_rate' in r for r in curve)
    output=tmp_path/'evaluation'
    proc=subprocess.run([sys.executable,'colab_evaluate.py','--models',
        str(tmp_path/'colab/final.zip'),'--limit','1','--no-tick-log','--output',str(output)],
        cwd=root,capture_output=True,text=True)
    assert proc.returncode==0,proc.stdout+proc.stderr
    summary=json.loads(next(output.glob('*/summary.json')).read_text())
    assert sum(summary['action_counts'].values())>0
    assert 0<=summary['invalid_action_fraction']<=1
