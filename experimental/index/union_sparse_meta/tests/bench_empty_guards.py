"""Focused full-output/allocator audit for empty groups in the full matrix."""
import argparse
import json
import os
from pathlib import Path

from bench_simd_backends import measure, prepare, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--reverse', action='store_true')
    args = parser.parse_args()
    widths = [8, 16, 32]
    if args.reverse:
        widths.reverse()
    result = dict(candidate=args.candidate, physical=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),
                  provenance=provenance(), reverse=args.reverse, records=[])
    for width in widths:
        spec = dict(h=1, y=8, w=width, k=513, pattern='empty', q=[64*width], kv=[65536])
        public, formal, record = prepare(spec)
        record.update(formal=measure(formal), public=measure(public))
        result['records'].append(record)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))
        print(width, record['formal']['event_median_us'], 'PASS', flush=True)
    print('PASS', len(widths), flush=True)


if __name__ == '__main__':
    main()
