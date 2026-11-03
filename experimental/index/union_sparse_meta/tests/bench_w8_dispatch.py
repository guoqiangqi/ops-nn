"""Focused complete-output and timing regression for W8 dispatch decisions."""
import argparse
import json
from pathlib import Path

import torch

from bench_simd_backends import measure, prepare, provenance


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reverse', action='store_true')
    p.add_argument('--precision-only', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(4)
    cases = [dict(y=y, w=8, k=k, pattern='random', h=1, q=[512],
                  kv=[16384], seed=31591)
             for y in (8, 16, 128) for k in (513, 1025)]
    cases += [dict(y=16, w=8, k=513, pattern='random', h=1, q=[480],
                   kv=[2097152], count_limit=129, seed=6103172),
              dict(y=128, w=8, k=513, pattern='random', h=1, q=[56],
                   kv=[16777216], seed=61031)]
    if a.reverse:
        cases.reverse()
    data = dict(provenance=provenance(), records=[])
    for spec in cases:
        public, formal, record = prepare(spec)
        if not a.precision_only:
            record.update(formal=measure(formal), public=measure(public))
        data['records'].append(record)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(data, indent=2))
        print(spec, 'PASS', flush=True)
    print('PASS', len(cases), flush=True)


if __name__ == '__main__':
    main()
