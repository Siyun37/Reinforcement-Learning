"""Mean and 95% t interval across independent training seeds, not pooled episodes."""
import argparse
import json
import math
import statistics

from episode_logging import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summaries', nargs='+', help='summary.json files for SAME model kind/split across seeds')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    rows = [json.load(open(p)) for p in args.summaries]
    if len(rows) < 3:
        parser.error('Use at least 3 independent training seeds (PDF recommends 5)')
    if len({r['seed_sha256'] for r in rows}) != 1:
        parser.error('Scenario manifests differ')
    if len({r.get('model_kind') for r in rows}) != 1 or any('training_seed' not in r for r in rows):
        parser.error('Use learned models of the same kind')
    if len({r.get('stack', 1) for r in rows}) != 1:
        parser.error('Frame stack sizes differ')
    if len({r['training_seed'] for r in rows}) != len(rows):
        parser.error('Training seeds must be distinct')
    values = [r['both_rescued_rate'] for r in rows]
    # Student t(.975, df); for >30 runs use asymptotic normal interval.
    critical = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
                8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
                14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
                20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
                26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}
    n = len(values)
    mean = statistics.mean(values)
    margin = critical.get(n-1, 1.96) * statistics.stdev(values) / math.sqrt(n)
    result = dict(training_runs=n, both_rescued_rate_mean=mean, ci95=[mean-margin, mean+margin],
                  method='Student t across training seeds (normal approximation if df>30)',
                  scenario_sha256=rows[0]['seed_sha256'], sources=args.summaries)
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
