"""
Drive 20 large-shape reduce_sum test cases (input data 20MB - 100MB).

Goal: exercise the design on shapes that actually require multi-chunk reduction,
large rLoopCntTotal, deep bisection cache trees, and full 56-core utilization —
something the original 100-case suite (mostly < 1MB inputs) doesn't cover.
"""

from __future__ import annotations

import sys
import time
from typing import List, Tuple

import numpy as np

sys.path.insert(0, '/mnt/workspace/gitCode/sync_batch_norm_gather_stats_with_counts/try')
from sim_reduce import run_case, TilingData, DTYPE_SIZE  # noqa


def shape_size_mb(shape: Tuple[int, ...], dtype: str) -> float:
    total = 1
    for s in shape:
        total *= s
    return total * DTYPE_SIZE[dtype] / (1024 * 1024)


# Cases targeting 20MB+ inputs. Coverage:
#   - patterns: AR / RA→ARA / ARA / ARAR / ARARA / ARARAR / 9-axes / SyncBN / 8-axes
#   - dtypes: fp32 / fp16 / bf16
#   - alignment: original 20 cases are all block-aligned tails; the additional 7
#     "edge" cases exercise non-aligned tail R / tail A, tiny tails (size < blockSize),
#     and the innerAProd / innerAProdAlign (and R-counterpart) divergence paths.
LARGE_CASES: List[Tuple] = [
    # ── AR (2 axes, tail R) ───────────────────────────────────────
    ((1024,  5120),                  (1,),         'fp32', 'L-AR-fp32-20MB'),
    ((4096,  4096),                  (1,),         'fp32', 'L-AR-fp32-64MB'),
    ((8192,  4096),                  (1,),         'fp16', 'L-AR-fp16-64MB'),

    # ── RA → preprocesses to ARA (3 axes, tail A) ─────────────────
    ((4096,  2048),                  (0,),         'fp32', 'L-RA-fp32-32MB'),
    ((10240, 2048),                  (0,),         'fp32', 'L-RA-fp32-80MB'),
    ((4096,  8192),                  (0,),         'fp16', 'L-RA-fp16-64MB'),

    # ── ARA (3 axes, tail A) ──────────────────────────────────────
    ((64,    2048,  64),             (1,),         'fp32', 'L-ARA-fp32-32MB'),
    ((32,    4096,  128),            (1,),         'fp32', 'L-ARA-fp32-64MB'),
    ((128,   1024,  128),            (1,),         'bf16', 'L-ARA-bf16-32MB'),

    # ── ARAR (4 axes, tail R) ─────────────────────────────────────
    ((8,     64,    32,   1024),     (1, 3),       'fp32', 'L-ARAR-fp32-64MB'),
    ((16,    128,   16,   512),      (1, 3),       'fp32', 'L-ARAR-fp32-64MB-v2'),
    ((4,     256,   16,   1024),     (1, 3),       'fp16', 'L-ARAR-fp16-32MB'),

    # ── ARARA (5 axes, tail A) ────────────────────────────────────
    ((8,     16,    16,   64,  256), (1, 3),       'fp32', 'L-ARARA-fp32-32MB'),
    ((8,     32,    8,    128, 256), (1, 3),       'fp32', 'L-ARARA-fp32-64MB'),

    # ── ARARAR (6 axes, tail R) ───────────────────────────────────
    ((4, 16, 4, 16, 4, 512),         (1, 3, 5),    'fp32', 'L-ARARAR-fp32-32MB'),

    # ── ARARARARA (9 axes, tail A) ────────────────────────────────
    ((4, 4, 4, 4, 4, 4, 4, 4, 128),  (1, 3, 5, 7), 'fp32', 'L-9axes-fp32-32MB'),

    # ── Realistic SyncBN-like (K × C, reduce K) ───────────────────
    ((128,   65536),                 (0,),         'fp32', 'L-SyncBN-K128-C64K'),
    ((256,   32768),                 (0,),         'fp32', 'L-SyncBN-K256-C32K'),
    ((64,    131072),                (0,),         'fp32', 'L-SyncBN-K64-C128K'),

    # ── 8-axis bf16 (tail R) ──────────────────────────────────────
    ((2, 16, 2, 32, 2, 16, 2, 128),  (1, 3, 5, 7), 'bf16', 'L-8axes-bf16-32MB'),

    # ─────────────────────────────────────────────────────────────────────
    # Edge coverage: non-aligned tails, tiny tails, inner-axis padding paths
    # ─────────────────────────────────────────────────────────────────────

    # tail R 非对齐 fp32: R=5117 not multiple of bs_elem=8 → FloorAlign clips rUbFactor,
    # last R chunk has partial remainder (5117 % rUbFactor ≠ 0).
    ((4096,  5117),                  (1,),         'fp32', 'L-AR-fp32-Rtail-misalign-80MB'),

    # tail R 非对齐 fp16: same idea with bs_elem=16
    ((8192,  5117),                  (1,),         'fp16', 'L-AR-fp16-Rtail-misalign-80MB'),

    # tail R 极小 fp16: LastR=3 < blockSize → innerRProdAlign=16 vs innerRProd=3,
    # 极小尾 R 路径（§九 提醒），rSplit climbs out to outer R
    ((256,   512,   32,   3),        (1, 3),       'fp16', 'L-ARAR-fp16-Rtail-tiny-24MB'),

    # tail A 非对齐 fp32: preprocessed to A R A, tail A = 5117, aSplit==last_a,
    # aUbFactor chunked, last chunk has 5117 % aUbFactor remainder
    ((4096,  5117),                  (0,),         'fp32', 'L-RA-fp32-Atail-misalign-80MB'),

    # tail A 极小 fp16: LastA=3 < blockSize → innerAProdAlign=16 vs innerAProd=3
    # (极小尾 A 路径，§6.1.2 极小尾 A 场景)
    ((128,   32768, 3),              (1,),         'fp16', 'L-ARA-fp16-Atail-tiny-24MB'),

    # 多 R 轴，inner R 非对齐 fp16: LastR=7 folded by climb → innerRProdAlign=16
    # but innerRProd=7. Verifies the two-set field maintenance + rSplit moves to outer R
    ((256,   64,    256,  7),        (1, 3),       'fp16', 'L-ARAR-fp16-innerR-misalign-56MB'),

    # 多 A 轴，inner A 非对齐 fp16: LastA=7 folded by A climb → innerAProdAlign=16
    # but innerAProd=7. tail A pattern, aSplit moves to outer A
    ((32,    32,    16,   256, 7),   (1, 3),       'fp16', 'L-ARARA-fp16-innerA-misalign-56MB'),
]


def fmt_td(td: TilingData) -> str:
    if td is None:
        return 'None'
    return (
        f"axes={td.axisShape}/{td.axisType} isTailR={td.isTailR} "
        f"aBlk={td.aBlkSplitAxisIdx}({td.aBlkFactor}) "
        f"aSplit={td.aSplitAxisIdx}(uf={td.aUbFactor}/{td.aUbFactorAlign}) "
        f"rSplit={td.rSplitAxisIdx}(uf={td.rUbFactor}) "
        f"rLoop={td.rLoopCntTotal} cores={td.usedCoreNum}"
    )


def main() -> int:
    print(f"{'='*110}")
    print(f"Large-shape reduce_sum verification ({len(LARGE_CASES)} cases, target 20-100MB inputs)")
    print(f"{'='*110}")

    passed = failed = skipped = 0
    failures: List[str] = []
    t_total_start = time.perf_counter()

    for idx, c in enumerate(LARGE_CASES):
        shape, axes, dt, tag = c
        size_mb = shape_size_mb(shape, dt)
        t0 = time.perf_counter()
        r = run_case(shape, axes, dt, seed=20260514 + idx)
        elapsed = time.perf_counter() - t0

        if r['tiling'] is None and 'no R axis' not in r['reason']:
            skipped += 1
            line = (
                f"[skip {idx:02d}] {tag:30s} shape={str(shape):40s} dt={dt:4s} "
                f"size={size_mb:6.1f}MB time={elapsed:5.1f}s: {r['reason']}"
            )
            print(line)
            failures.append(line)
            continue
        if 'no R axis' in r['reason']:
            skipped += 1
            continue
        status = '✓' if r['passed'] else '✗'
        if r['passed']:
            passed += 1
        else:
            failed += 1
        line = (
            f"[{status} {idx:02d}] {tag:30s} shape={str(shape):40s} dt={dt:4s} "
            f"size={size_mb:6.1f}MB time={elapsed:5.1f}s "
            f"max_diff={r.get('max_diff', 'n/a')} rel={r.get('rel_diff', 'n/a')}"
        )
        if r['issues']:
            line += f' issues={r["issues"]}'
        if not r['passed']:
            line += f' reason={r["reason"]} | TD: {fmt_td(r["tiling"])}'
            failures.append(line)
        print(line)

    total_elapsed = time.perf_counter() - t_total_start
    print(f"{'='*110}")
    print(
        f"Passed: {passed} | Failed: {failed} | Skipped: {skipped} | "
        f"Total: {len(LARGE_CASES)} | Wall: {total_elapsed:.1f}s"
    )

    if failures:
        with open(
            '/mnt/workspace/gitCode/sync_batch_norm_gather_stats_with_counts/try/run_large_issues.log',
            'w',
        ) as f:
            f.write('\n'.join(failures))
        print(f"Issues → try/run_large_issues.log")

    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
