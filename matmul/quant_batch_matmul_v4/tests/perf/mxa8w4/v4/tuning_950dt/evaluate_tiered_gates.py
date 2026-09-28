#!/usr/bin/env python3
"""Apply the 2026-09-18 user-updated, latency-aware acceptance policy.

Phase labels never determine a performance bottleneck. The 12 us / 100 us
latency boundaries and 10000 large-dimension boundary are explicit reporting
conventions, configurable below; they are not kernel dispatch conditions.
"""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path


def evaluate(row, small_latency=12.0, large_latency=100.0, large_dimension=10000):
    m, k, n = (int(row[x]) for x in ('m', 'k', 'n'))
    baseline = float(row.get('cmct_us', row.get('baseline_us')))
    candidate = float(row['candidate_us'])
    delta, pct = candidate - baseline, 100 * (candidate / baseline - 1)
    if row['tag'].startswith('MAIN'):
        tier, metric, target, ceiling = 'main_network', pct, 0.0, 0.0
    elif k < 1024 and n < 1024 and baseline <= small_latency:
        tier, metric, target, ceiling = 'small_short', delta, 2.0, 3.0
    elif max(k, n) >= large_dimension and baseline >= large_latency:
        tier, metric, target, ceiling = 'large_long', pct, 5.0, 8.0
    else:
        tier, metric, target, ceiling = 'core', pct, 3.0, 3.0
    return dict(row, m=m, k=k, n=n, baseline_us=baseline, candidate_us=candidate,
                delta_us=delta, change_pct=pct, acceptance_tier=tier,
                gate_unit='us' if tier == 'small_short' else 'percent',
                target=target, ceiling=ceiling, target_pass=metric <= target,
                ceiling_pass=metric <= ceiling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--small-latency-us', type=float, default=12.0)
    parser.add_argument('--large-latency-us', type=float, default=100.0)
    parser.add_argument('--large-dimension', type=int, default=10000)
    args = parser.parse_args()
    raw = args.comparison.read_bytes()
    rows = list(csv.DictReader(raw.decode().splitlines())) if args.comparison.suffix == '.csv' else json.loads(raw)
    rows = [evaluate(r, args.small_latency_us, args.large_latency_us, args.large_dimension) for r in rows]
    assert rows and len({r['tag'] for r in rows}) == len(rows)
    total = 100 * (sum(r['candidate_us'] for r in rows) / sum(r['baseline_us'] for r in rows) - 1)
    arithmetic = statistics.mean(r['change_pct'] for r in rows)
    summary = dict(policy='user update 2026-09-18; tiered thresholds; no shape-only bottleneck attribution',
                   source=str(args.comparison), source_sha256=hashlib.sha256(raw).hexdigest(),
                   implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   reporting_conventions=dict(small_kn='both strictly <1024',
                       small_baseline_at_most_us=args.small_latency_us,
                       large_max_kn_at_least=args.large_dimension,
                       large_baseline_at_least_us=args.large_latency_us),
                   count=len(rows), total_change_pct=total, arithmetic_change_pct=arithmetic,
                   average_pass=total <= 0 and arithmetic <= 0,
                   target_failures=sum(not r['target_pass'] for r in rows),
                   ceiling_failures=sum(not r['ceiling_pass'] for r in rows),
                   legacy_above_3pct=sum(r['change_pct'] > 3 for r in rows),
                   tiers={})
    for tier in sorted({r['acceptance_tier'] for r in rows}):
        subset = [r for r in rows if r['acceptance_tier'] == tier]
        summary['tiers'][tier] = dict(count=len(subset), unit=subset[0]['gate_unit'],
            target=subset[0]['target'], ceiling=subset[0]['ceiling'],
            target_failures=sum(not r['target_pass'] for r in subset),
            ceiling_failures=sum(not r['ceiling_pass'] for r in subset),
            maximum_pct=max(r['change_pct'] for r in subset),
            maximum_delta_us=max(r['delta_us'] for r in subset))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (args.output / 'comparison.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
