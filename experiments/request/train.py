"""PPO/stack/recurrent training; defaults describe the experiment, not a smoke run."""
from __future__ import annotations

import argparse
import importlib.metadata
import math
from pathlib import Path

import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from contracts import EnvConfig
from episode_logging import write_json
from evaluate import evaluate_policy
from gym_env import FrameStack, RescueGymEnv, TRAIN_SEED_MAX
from models import ACTION_MASK_VERSION, ModelPolicy, make_model
from observations import OBS_DIM, OBS_VERSION
from scenarios import load_seeds, seed_digest


class ValidationCallback(BaseCallback):
    """Select by both-rescued rate only; ties keep the earlier checkpoint."""
    def __init__(self, kind, stack, seeds, output, eval_freq, tick_logs=True):
        super().__init__()
        self.kind, self.stack, self.seeds = kind, stack, seeds
        self.output, self.eval_freq, self.tick_logs = output, eval_freq, tick_logs
        self.best_score = -1.
        self.last_eval = -1
        self.curve = []

    def evaluate(self):
        folder = self.output / 'validation' / f'tick-{self.num_timesteps}'
        summary = evaluate_policy(ModelPolicy(self.model, self.kind, self.stack), self.seeds,
                                  folder, label=self.kind, tick_logs=self.tick_logs)
        self.last_eval = self.num_timesteps
        summary['training_ticks'] = self.num_timesteps
        self.curve.append(summary)
        write_json(self.output / 'validation_curve.json', self.curve)
        if summary['both_rescued_rate'] > self.best_score:
            self.best_score = summary['both_rescued_rate']
            self.model.save(self.output / 'best.zip')
            write_json(self.output / 'best_selection.json', summary)
        print(f'validation tick={self.num_timesteps} both={summary["both_rescued_rate"]:.4f}', flush=True)

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        # Evaluate AFTER the previous rollout's optimizer update, before the next.
        if self.num_timesteps > 0 and self.num_timesteps % self.eval_freq == 0:
            self.evaluate()

    def _on_training_end(self):
        # No next rollout starts at the final budget; evaluate it here.
        self.num_timesteps = self.model.num_timesteps
        folder = self.output / 'validation-final'
        summary = evaluate_policy(ModelPolicy(self.model, self.kind, self.stack), self.seeds,
                                  folder, label=self.kind, tick_logs=self.tick_logs)
        summary['training_ticks'] = self.num_timesteps
        self.curve.append(summary)
        write_json(self.output / 'validation_curve.json', self.curve)
        if summary['both_rescued_rate'] > self.best_score:
            self.best_score = summary['both_rescued_rate']
            self.model.save(self.output / 'best.zip')
            write_json(self.output / 'best_selection.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('ppo', 'stack', 'recurrent'), required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--timesteps', type=int, default=5_000_000)
    parser.add_argument('--stack', type=int, default=8)
    parser.add_argument('--n-steps', type=int, default=100, help='Rollout/BPTT upper bound, default within PDF 64-128')
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--eval-freq', type=int, default=100_000)
    parser.add_argument('--eval-limit', type=int, help='Smoke only; default is full validation 500')
    parser.add_argument('--no-tick-log', action='store_true')
    parser.add_argument('--ent-coef', type=float, default=0.0, help='PPO entropy coefficient (0.03 in the five-seed experiment)')
    parser.add_argument('--b-join-reward', type=float, default=0.0,
                        help='Training-only reward for first joining B')
    parser.add_argument('--request-cost', type=float, default=EnvConfig().request_cost,
                        help='Training-only cost of one accepted support request')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if not math.isfinite(args.ent_coef) or args.ent_coef < 0:
        parser.error('Entropy coefficient must be finite and nonnegative')
    if any(not math.isfinite(value) or value < 0 for value in (args.b_join_reward, args.request_cost)):
        parser.error('Reward and request cost must be finite and nonnegative')
    if not 0 <= args.seed < TRAIN_SEED_MAX:
        parser.error('Training seed must be in [0, 1000000000)')
    if min(args.timesteps, args.n_steps, args.batch_size, args.epochs, args.eval_freq, args.stack) < 1:
        parser.error('Counts must be positive')
    if args.n_steps < 2 or args.batch_size < 2 or args.n_steps % args.batch_size:
        parser.error('Use n_steps >= 2 divisible by batch_size >= 2')
    if args.timesteps % args.n_steps or args.eval_freq % args.n_steps:
        parser.error('timesteps and eval-freq must be multiples of n-steps for equal exact tick budgets')
    if args.eval_limit is not None and args.eval_limit < 1:
        parser.error('eval-limit must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be empty')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = load_seeds('validation')
    if args.eval_limit:
        seeds = seeds[:args.eval_limit]

    config = EnvConfig(b_join_reward=args.b_join_reward, request_cost=args.request_cost)
    def factory():
        env = RescueGymEnv(plan_without_debris=True,
                           config=config,
                           log_path=None if args.no_tick_log else args.output / 'training_ticks.jsonl.gz')
        if args.kind == 'stack':
            env = FrameStack(env, args.stack)
        return Monitor(env)

    vec = DummyVecEnv([factory])
    vec.seed(args.seed)  # includes subsequent automatic resets through adapter's np_random
    try:
        model = make_model(args.kind, vec, seed=args.seed, n_steps=args.n_steps,
                           batch_size=args.batch_size, n_epochs=args.epochs, device=args.device, ent_coef=args.ent_coef)
        metadata = dict(**vars(args), observation_version=OBS_VERSION, action_mask_version=ACTION_MASK_VERSION,
                        severe_deadline=config.severe_deadline, max_tick=config.max_tick, base_observation_dim=OBS_DIM,
                        input_dim=OBS_DIM * (args.stack if args.kind == 'stack' else 1),
                        trainable_parameters=sum(p.numel() for p in model.policy.parameters() if p.requires_grad),
                        gamma=model.gamma, encoder=[128, 128], activation='Tanh', shared_encoder=True,
                        lstm=dict(hidden=128, layers=1, actor=True, critic=True, shared=False) if args.kind == 'recurrent' else None,
                        validation_seed_sha256=seed_digest(seeds), partial_validation=len(seeds) != 500,
                        versions={name: importlib.metadata.version(name) for name in
                                  ('torch', 'numpy', 'gymnasium', 'stable-baselines3', 'sb3-contrib')})
        write_json(args.output / 'metadata.json', metadata)
        callback = ValidationCallback(args.kind, args.stack, seeds, args.output, args.eval_freq, not args.no_tick_log)
        model.learn(args.timesteps, callback=callback)
        model.save(args.output / 'final.zip')
        write_json(args.output / 'completion.json', dict(actual_ticks=model.num_timesteps, best_validation=callback.best_score))
        print(f'saved {args.output / "final.zip"}; ticks={model.num_timesteps}', flush=True)
    finally:
        vec.close()


if __name__ == '__main__':
    main()
