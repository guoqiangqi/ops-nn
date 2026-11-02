"""Focused full-output and performance checks for resident dispatch tails."""
import argparse
import json
from pathlib import Path

import torch

from bench_simd_backends import measure, prepare, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--reverse', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    specs = [dict(y=16, w=8, k=k, pattern=pattern, h=1, q=[480],
                  kv=[2097152], active_rows=2, seed=6103172)
             for k in (511, 512, 513, 514, 520) for pattern in ('random', 'overlap')]
    specs += [dict(y=16, w=8, k=513, pattern='random', h=1, q=[480],
                   kv=[2097152], count_limit=129, seed=6103172),
              dict(y=8, w=8, k=513, pattern='random', h=1, q=[512],
                   kv=[1048576], active_rows=2, seed=6103172),
              dict(y=128, w=8, k=513, pattern='random', h=1, q=[56],
                   kv=[16777216], seed=61031),
              dict(y=16, w=8, k=513, pattern='large_id', h=2, q=[19, 0, 11],
                   kv=[1073741823, 0, 1073741823], sq=[17, 0, 9],
                   sk=[1073741783, 0, 1073741759], active_rows=2, seed=6103172)]
    if args.reverse:
        specs.reverse()
    result = dict(candidate=args.candidate, provenance=provenance(),
                  reverse=args.reverse, records=[])
    for spec in specs:
        public, formal, record = prepare(spec)
        record.update(formal=measure(formal), public=measure(public))
        result['records'].append(record)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(spec, record['formal']['event_median_us'], 'PASS', flush=True)
    print('PASS', len(specs), flush=True)


if __name__ == '__main__':
    main()
