"""Run submitted train.py with progress/analysis; learning settings are unchanged."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import train
from colab_support import atomic_json, install_diagnostics
from contracts import Action, EnvConfig


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--progress-freq', type=int, default=10_000)
    options, remaining = parser.parse_known_args()
    if options.progress_freq < 1:
        parser.error('progress-freq must be positive')
    device = remaining[remaining.index('--device')+1] if '--device' in remaining else 'cpu'
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable: select a GPU runtime or use --device cpu.')
    install_diagnostics()
    active = []
    original = train.ValidationCallback

    class ObservableCallback(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.started = None
            self.window_actions = Counter()
            self.window_invalid = 0
            self.last_window = {}
            active.append(self)

        def progress(self, phase):
            if self.window_actions:
                n = sum(self.window_actions.values())
                self.last_window = dict(ticks=n, invalid_fraction=self.window_invalid/n,
                                        action_counts=dict(self.window_actions.most_common()))
            value = dict(phase=phase, kind=self.kind, seed=self.model.seed,
                         training_ticks=self.model.num_timesteps,
                         target_ticks=self.model._total_timesteps,
                         elapsed_seconds=perf_counter()-self.started,
                         recent_window=self.last_window)
            atomic_json(self.output/'progress.json', value)
            return value

        def _on_training_start(self):
            self.started = perf_counter()
            metadata = json.loads((self.output/'metadata.json').read_text())
            source = Path(__file__).parent
            atomic_json(self.output/'colab_execution.json', dict(
                actual_device=str(self.model.device),
                effective_training_config=asdict(EnvConfig(
                    b_join_reward=metadata['b_join_reward'], request_cost=metadata['request_cost'])),
                effective_evaluation_config=asdict(EnvConfig()),
                policy_class=type(self.model.policy).__name__,
                action_mask_version=self.model.policy.action_mask_version,
                plan_without_debris=True, observed_wall_memory=True,
                exact_resume_supported=False,
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(source.glob('*.py'))}))
            self.progress('training')
            print(f'START kind={self.kind} seed={self.model.seed} device={self.model.device}'
                  f' mask=v{self.model.policy.action_mask_version} output={self.output}', flush=True)
            print(f'TRAIN b_join_reward={metadata["b_join_reward"]}'
                  f' request_cost={metadata["request_cost"]}; '
                  f'EVAL b_join_reward=0 request_cost={EnvConfig().request_cost}', flush=True)

        def _on_step(self):
            for info in self.locals.get('infos', []):
                self.window_actions[Action(info['action']).name] += 1
                self.window_invalid += int(not info['action_valid'])
            if self.num_timesteps % options.progress_freq == 0:
                p = self.progress('training')
                print(f'TRAIN tick={self.num_timesteps:,}/{self.model._total_timesteps:,}'
                      f' elapsed={p["elapsed_seconds"]:.1f}s'
                      f' invalid={p["recent_window"]["invalid_fraction"]:.1%}', flush=True)
                self.window_actions.clear()
                self.window_invalid = 0
            return super()._on_step()

        def before_validation(self):
            self.model.save(self.output/'latest.zip')
            atomic_json(self.output/'latest_checkpoint.json', dict(
                training_ticks=self.model.num_timesteps, exact_resume_supported=False))
            self.progress('validation')
            print(f'VALIDATION START tick={self.model.num_timesteps:,} episodes={len(self.seeds)}', flush=True)

        def after_validation(self):
            s = self.curve[-1]
            print(f'VALIDATION END tick={s["training_ticks"]:,}'
                  f' both={s["both_rescued_rate"]:.1%} rescued={s["mean_rescued"]:.3f}'
                  f' invalid={s["invalid_action_fraction"]:.1%}'
                  f' moved={s["robot_moved_fraction"]:.1%}'
                  f' B_joined={s["b_joined_rate"]:.1%}', flush=True)

        def evaluate(self):
            self.before_validation()
            super().evaluate()
            self.after_validation()
            self.progress('training')

        def _on_training_end(self):
            self.before_validation()
            super()._on_training_end()
            self.after_validation()
            self.progress('saving')

    previous = sys.argv
    train.ValidationCallback = ObservableCallback
    sys.argv = [previous[0], *remaining]
    print('Initializing submitted project; no training configuration overrides.', flush=True)
    try:
        train.main()
        if active:
            active[-1].progress('completed')
    except KeyboardInterrupt:
        if active and active[-1].started is not None:
            callback = active[-1]
            callback.model.save(callback.output/'interrupted.zip')
            callback.progress('interrupted')
        raise
    finally:
        sys.argv = previous
        train.ValidationCallback = original


if __name__ == '__main__':
    main()
