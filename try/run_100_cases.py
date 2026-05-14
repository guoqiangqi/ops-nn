"""
Drive 100 reduce_sum test cases through sim_reduce.py to verify the design.

Cases cover:
  - all patterns from AR (2 axes) to ARARARARA (9 axes)
  - random shapes per pattern length
  - dtypes fp32 / fp16 / bf16
  - edge cases: small/large R, small/large A, R=power_of_2, R off-by-one (tail chunk)
"""

from __future__ import annotations

import itertools
import json
import random
import sys
from dataclasses import asdict
from typing import List, Tuple

import numpy as np

sys.path.insert(0, '/mnt/workspace/gitCode/sync_batch_norm_gather_stats_with_counts/try')
from sim_reduce import run_case, TilingData  # noqa


def gen_cases(rng: random.Random) -> List[dict]:
    cases: List[dict] = []

    # ── A. Hand-crafted edge cases ─────────────────────────────────────────
    # Edges I want to be sure to cover.
    hand = [
        # (shape, reduce_axes, dtype, tag)
        ((8,),                 (0,),       'fp32', 'edge-1axis-R'),
        ((1, 8),               (0,),       'fp32', 'edge-A1-R'),
        ((4, 8),               (1,),       'fp32', 'AR-small'),
        ((4, 8),               (0,),       'fp32', 'RA-tobe-padded'),
        ((4, 8),               (1,),       'fp16', 'AR-fp16'),
        ((4, 8),               (1,),       'bf16', 'AR-bf16'),
        ((128, 7),             (1,),       'fp32', 'AR-tail-R-not-aligned'),
        ((128, 7),             (1,),       'fp16', 'AR-tail-R-7-fp16'),
        ((128, 16),            (1,),       'fp32', 'AR-R-block-aligned'),
        ((128, 1024),          (1,),       'fp32', 'AR-large-R'),
        ((1024, 16),           (0,),       'fp32', 'RA-large-R'),
        ((56, 128),            (0,),       'fp32', 'RA-1coreA'),
        ((56, 128),            (1,),       'fp32', 'AR-56cores'),
        ((4, 4, 4),            (0, 2),     'fp32', 'ARA-3axes-RAR-pre'),
        ((4, 5, 6),            (0, 2),     'fp32', 'smoke-ARA'),
        ((3, 5, 7),            (1,),       'fp32', 'ARA'),
        ((2, 3, 4, 5),         (1, 3),     'fp32', 'ARAR'),
        ((2, 3, 4, 5),         (1, 3),     'fp16', 'ARAR-fp16'),
        ((2, 3, 4, 5, 6),      (1, 3),     'fp32', 'ARARA'),
        ((2, 3, 4, 5, 6, 7),   (1, 3, 5),  'fp32', 'ARARAR'),
        ((2, 3, 4, 5, 6, 7, 8),(1, 3, 5),  'fp32', 'ARARARA'),
        # Power-of-2 rLoop edge
        ((2, 32),              (1,),       'fp32', 'AR-R32-pow2'),
        ((2, 33),              (1,),       'fp32', 'AR-R33-tailchunk'),
        ((4, 100),             (1,),       'fp32', 'AR-R100-bisection'),
        # bisection edge (rLoopCnt large)
        ((2, 2, 256, 4),       (1, 3),     'fp32', 'ARAR-bisect-256'),
        # Pattern with size-1 R that gets dropped
        ((4, 1, 5),            (1,),       'fp32', 'drop-R1-becomes-A'),
        # Pattern with size-1 A
        ((1, 5, 8),            (1,),       'fp32', 'drop-A1-becomes-RA'),
        # Multiple consecutive R that fuse
        ((4, 3, 5, 6),         (1, 2),     'fp32', 'fuse-RR'),
        # Multiple consecutive A that fuse
        ((4, 3, 5, 6),         (2,),       'fp32', 'fuse-AA'),
        # 7-axis
        ((2, 3, 2, 3, 2, 3, 2),(1, 3, 5),  'fp32', '7axes-ARARARA'),
        # Deep nesting (8 axes)
        ((2, 2, 2, 2, 2, 2, 2, 2), (1, 3, 5, 7), 'fp32', '8axes-ARARARAR'),
        # 9 axes max
        ((2, 2, 2, 2, 2, 2, 2, 2, 2), (1, 3, 5, 7), 'fp32', '9axes-ARARARARA'),
        # Realistic SyncBN-like
        ((8, 1024),            (0,),       'fp32', 'SyncBN-like'),
        ((8, 1024),            (0,),       'fp16', 'SyncBN-like-fp16'),
    ]
    for shape, axes, dt, tag in hand:
        cases.append(dict(shape=shape, reduce_axes=axes, dtype=dt, tag=tag))

    # ── B. Random cases to fill up to 100 ─────────────────────────────────
    def rand_shape(n_axes: int) -> Tuple[int, ...]:
        return tuple(rng.randint(2, 16) for _ in range(n_axes))

    n_extra = 100 - len(cases)
    extras = 0
    while extras < n_extra:
        n_axes = rng.randint(1, 6)  # 1..6 axes original (preproc may shorten)
        shape = rand_shape(n_axes)
        # Pick at least one reduce axis
        all_axes = list(range(n_axes))
        n_red = rng.randint(1, n_axes)
        axes = tuple(sorted(rng.sample(all_axes, n_red)))
        dt = rng.choice(['fp32', 'fp16', 'bf16'])
        cases.append(dict(shape=shape, reduce_axes=axes, dtype=dt, tag=f'rand-{extras}'))
        extras += 1

    return cases


def fmt_td(td: TilingData) -> str:
    if td is None:
        return 'None'
    return (
        f"axes={td.axisShape}/{td.axisType} isTailR={td.isTailR} "
        f"aBlk={td.aBlkSplitAxisIdx}({td.aBlkFactor}) "
        f"aSplit={td.aSplitAxisIdx}(uf={td.aUbFactor}/{td.aUbFactorAlign},in={td.innerAProd}) "
        f"rSplit={td.rSplitAxisIdx}(uf={td.rUbFactor},in={td.innerRProd}) "
        f"rLoop={td.rLoopCntTotal} cores={td.usedCoreNum}"
    )


def main() -> int:
    rng = random.Random(20260513)
    cases = gen_cases(rng)
    print(f"Total cases: {len(cases)}")
    print("=" * 100)

    passed = 0
    failed = 0
    skipped = 0
    issue_lines: List[str] = []

    for idx, c in enumerate(cases):
        r = run_case(c['shape'], c['reduce_axes'], c['dtype'], seed=20260513 + idx)
        if r['tiling'] is None and 'no R axis' not in r['reason']:
            skipped += 1
            tag = f"[skip {idx:03d}] {c['tag']:30s} shape={c['shape']} axes={c['reduce_axes']} dt={c['dtype']}: {r['reason']}"
            issue_lines.append(tag)
            print(tag)
            continue
        if 'no R axis' in r['reason']:
            skipped += 1
            continue
        if r['passed']:
            passed += 1
            status = '✓'
        else:
            failed += 1
            status = '✗'
        line = (
            f"[{status} {idx:03d}] {c['tag']:30s} shape={c['shape']} axes={c['reduce_axes']} "
            f"dt={c['dtype']:4s} max_diff={r.get('max_diff', 'n/a')} rel={r.get('rel_diff', 'n/a')}"
        )
        if r['issues']:
            line += f' issues={r["issues"]}'
        if not r['passed']:
            line += f' reason={r["reason"]}'
        print(line)
        if not r['passed'] or r['issues']:
            issue_lines.append(line + ' | TD: ' + fmt_td(r['tiling']))

    print("=" * 100)
    print(f"Passed: {passed} | Failed: {failed} | Skipped: {skipped} | Total: {len(cases)}")

    # Dump issue summary
    if issue_lines:
        with open('/mnt/workspace/gitCode/sync_batch_norm_gather_stats_with_counts/try/run_100_issues.log', 'w') as f:
            f.write('\n'.join(issue_lines))
        print(f"Issues written to try/run_100_issues.log ({len(issue_lines)} lines)")

    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
