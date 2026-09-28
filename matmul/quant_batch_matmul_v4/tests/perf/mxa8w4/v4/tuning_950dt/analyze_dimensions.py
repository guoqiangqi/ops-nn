#!/usr/bin/env python3
"""Break down a complete verified comparison by shape, dtype and alignment."""
import argparse
import collections
import csv
import hashlib
import json
import statistics
from pathlib import Path


def bucket_m(m):
    for limit in (1, 16, 64, 128, 256, 512, 1024):
        if m <= limit:
            return f'M<={limit}'
    return 'M>1024'


def bucket_kn(k, n):
    if max(k, n) <= 1024:
        return 'K,N<=1024'
    if min(k, n) >= 10000:
        return 'K,N>=10000'
    if k <= 1024:
        return 'K<=1024,N>1024'
    if n <= 1024:
        return 'N<=1024,K>1024'
    return 'other'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.comparison.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r['tag'] for r in rows}) == 2400
    assert set(collections.Counter(r['group'] for r in rows).values()) == {300}
    for r in rows:
        for key in ('m', 'k', 'n'):
            r[key] = int(r[key])
        for key in ('cmct_us', 'candidate_us', 'delta_us', 'change_pct'):
            r[key] = float(r[key])
        assert r['cmct_us'] > 0 and r['candidate_us'] > 0
        assert abs(r['delta_us'] - (r['candidate_us'] - r['cmct_us'])) < 1e-8
    dimensions = {
        'dtype': lambda r: r['dtype'],
        'M_bucket': lambda r: bucket_m(r['m']),
        'KN_bucket': lambda r: bucket_kn(r['k'], r['n']),
        'K_mod128': lambda r: str(r['k'] % 128),
        'N_mod128': lambda r: str(r['n'] % 128),
    }
    result = []
    for dimension, fn in dimensions.items():
        groups = collections.defaultdict(list)
        for r in rows:
            groups[(r['group'], fn(r))].append(r)
        for (group, value), cases in sorted(groups.items()):
            worst = max(cases, key=lambda r: r['change_pct'])
            result.append(dict(
                dimension=dimension, group=group, bucket=value, count=len(cases),
                total_pct=100 * (sum(c['candidate_us'] for c in cases) /
                                 sum(c['cmct_us'] for c in cases) - 1),
                arithmetic_pct=statistics.mean(c['change_pct'] for c in cases),
                above3=sum(c['change_pct'] > 3 for c in cases),
                max_delta_us=max(c['delta_us'] for c in cases),
                max_pct=worst['change_pct'], worst_tag=worst['tag'],
                above3_same_core_count=sum(c['change_pct'] > 3 and
                    c['candidate_cores'] == c['cmct_cores'] for c in cases)))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'dimensions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    provenance = dict(source=str(args.comparison.resolve()),
        source_sha256=hashlib.sha256(args.comparison.read_bytes()).hexdigest(),
        count=2400, note='Descriptive subgroup analysis; buckets overlap between dimensions. '
        'Core count equality does not establish utilization or a performance cause.')
    (args.output / 'dimensions_manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    lines = ['# Shape and dtype breakdown', '',
        '|Group|Dimension|Bucket|Count|Total change|Mean case change|>3%|Max delta us|',
        '|--|--|--|--:|--:|--:|--:|--:|']
    for r in result:
        if r['dimension'] in ('dtype', 'KN_bucket'):
            lines.append(f"|{r['group']}|{r['dimension']}|{r['bucket']}|{r['count']}|"
                f"{r['total_pct']:+.3f}%|{r['arithmetic_pct']:+.3f}%|{r['above3']}|"
                f"{r['max_delta_us']:+.3f}|")
    lines += ['', 'All M buckets and K/N modulo-128 marginal groups are in dimensions.csv.',
              'Subgroup association alone does not establish a hardware mechanism.']
    (args.output / 'DIMENSIONS.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
