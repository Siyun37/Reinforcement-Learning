"""Paired held-out evaluation. No final scenarios are used for model selection."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from episode_logging import write_json
from gym_env import RescueGymEnv
from policies import BASELINES, RulePolicy
from scenarios import load_seeds, seed_digest


def summarize(rows):
    n = len(rows)
    successes = sum(r['both_rescued'] for r in rows)
    p, z = successes / n, 1.959963984540054
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    return dict(episodes=n, both_rescued_rate=p, both_rescued_wilson95=[max(0., center-radius), min(1., center+radius)],
                mean_rescued=float(np.mean([r['rescued'] for r in rows])),
                mean_ticks=float(np.mean([r['ticks'] for r in rows])),
                mean_return=float(np.mean([r['episode_return'] for r in rows])),
                mean_requests=float(np.mean([r['requests'] for r in rows])),
                mean_handoff_rescues=float(np.mean([r['handoff_rescues'] for r in rows])),
                termination_counts={reason: sum(r['termination'] == reason for r in rows)
                                    for reason in sorted({r['termination'] for r in rows})})


def evaluate_policy(policy, seeds, output=None, *, label='policy', tick_logs=True, fixed_map=None, identity=None):
    if not seeds:
        raise ValueError('At least one scenario is required')
    out = Path(output) if output is not None else None
    env = RescueGymEnv(fixed_map=fixed_map,
                       plan_without_debris=getattr(policy, 'plan_without_debris', False),
                       log_path=out / 'ticks.jsonl.gz' if out and tick_logs else None)
    rows = []
    try:
        for seed in seeds:
            policy.reset()
            obs, _ = env.reset(seed=int(seed))
            while True:
                # Baseline sees PublicView; learned models see the exact same encoder.
                action = policy.act(env.public_view) if isinstance(policy, RulePolicy) else policy.act(obs)
                obs, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    rows.append(dict(policy=label, **env.last_episode_analysis))
                    break
    finally:
        env.close()
    summary = dict(policy=label, seed_sha256=seed_digest(seeds), fixed_map=fixed_map, **summarize(rows))
    summary.update(identity or {})
    if out:
        write_json(out / 'episodes.json', rows)
        write_json(out / 'summary.json', summary)
        with (out / 'episodes.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                                 for k, v in row.items()})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policies', nargs='*', choices=BASELINES, default=[])
    parser.add_argument('--models', nargs='*', default=[], help='Model .zip paths; metadata.json must be alongside')
    parser.add_argument('--split', choices=('validation', 'final'), default='validation')
    parser.add_argument('--limit', type=int, help='Smoke only; omit for all 500/1000 scenarios')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-tick-log', action='store_true')
    parser.add_argument('--fixed-map', choices=('empty', 'basic'), help='Debug only, not a held-out benchmark')
    args = parser.parse_args()
    if not args.policies and not args.models:
        parser.error('Specify --policies or --models')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory must be empty (prevents mixing tick logs from separate runs)')
    seeds = load_seeds(args.split)
    if args.limit:
        seeds = seeds[:args.limit]
    write_json(args.output / 'manifest.json', dict(split=args.split, seeds=seeds,
               seed_sha256=seed_digest(seeds), partial=len(seeds) != len(load_seeds(args.split)),
               debug_fixed_map=args.fixed_map))
    summaries = []
    entries = [(name, RulePolicy(name), {'model_kind': name}) for name in args.policies]
    for index, path in enumerate(args.models):
        from models import ModelPolicy, load_model
        metadata = json.loads((Path(path).parent / 'metadata.json').read_text())
        from observations import OBS_VERSION
        if metadata['observation_version'] != OBS_VERSION:
            parser.error(f'Observation version mismatch for {path}')
        kind, stack = metadata['kind'], metadata['stack']
        label = f'{kind}-seed{metadata["seed"]}-{index}'
        entries.append((label, ModelPolicy(load_model(path, kind), kind, stack),
                        {'model_kind': kind, 'training_seed': metadata['seed'],
                         'stack': stack if kind == 'stack' else 1,
                         'checkpoint': str(Path(path).resolve())}))
    for name, policy, identity in entries:
        result = evaluate_policy(policy, seeds, args.output / name, label=name,
                                 tick_logs=not args.no_tick_log, fixed_map=args.fixed_map,
                                 identity=dict(split=args.split, partial=len(seeds) != len(load_seeds(args.split)), **identity))
        summaries.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    write_json(args.output / 'comparison.json', summaries)


if __name__ == '__main__':
    main()
