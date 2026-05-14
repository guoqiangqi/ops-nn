"""
Verify A direction garbage isolation (设计 §11.0 A 方向 garbage 隔离机制).

理论: A 方向的 garbage (aSplit partial 尾段 + aUbFactorAlign padding + innerAProdAlign
padding) 不需要主动清零, 由三条机制隔离:
  1. Phase A 主-尾必同 aLen (aChunk 是外层 loop)
  2. ReduceSum 沿 R 走, A 各位置独立, garbage A 不串到 valid A
  3. CopyOut 按 actual aUbFactor × innerAProd 取, 跳过 padding/partial 输出

本脚本主动注入 A 方向 garbage, 跑两轮:
  1. SIM_INJECT_A_GARBAGE=False (clean baseline): 不注入, 期望 pass
  2. SIM_INJECT_A_GARBAGE=True (inject):         注入 garbage, 期望仍 pass (isolation 成立)

若某 case inject 时 fail: isolation 在某条路径破了, 需要找漏洞补 fix.
"""

from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, '/mnt/workspace/gitCode/sync_batch_norm_gather_stats_with_counts/try')
import sim_reduce as s


# (shape, reduce_axes, dtype, label, trigger_paths)
# trigger_paths 描述本 case 期望触发哪个 A 方向 garbage 路径:
#   'a_partial':         aSplit partial chunk (aLen < aUbFactor)
#   'a_align_split':     aSplit == LastA 时 aUbFactorAlign > aUbFactor
#   'a_align_lastA':     aSplit < LastA, LastA align padding
#   'none':              控制 case, 没有 A 方向 garbage
CASES = [
    # aSplit partial: axisShape[aSplit] not divisible by aUbFactor (or aBlkFactor not divisible)
    ((100, 1024),         (1,),     'fp32', 'AR fp32 aSplit=A0 axisShape=100 partial',  ('a_partial', 'a_align_split')),
    # aSplit==LastA align padding: AR fp16 with axisShape not bs_elem-multiple
    ((101, 1024),         (1,),     'fp16', 'AR fp16 aSplit==LastA, axisShape 101',     ('a_partial', 'a_align_split')),
    # aSplit < LastA, LastA align padding (LastA=7, climb folds it with CeilAlign)
    ((32, 32, 16, 256, 7),(1, 3),   'fp16', 'ARARA fp16 aSplit<LastA, LastA=7 align',   ('a_align_lastA',)),
    # aSplit partial + multi-A pattern
    ((8, 16, 16, 64, 100),(1, 3),   'fp32', 'ARARA fp32 aSplit on outer A, LastA=100',  ('a_partial',)),
    # 控制: aligned shape, no A garbage
    ((128, 1024),         (1,),     'fp32', 'AR fp32 aligned (control)',                 ('none',)),
]


def main() -> int:
    print('=' * 110)
    print('§11.0 A direction garbage isolation verification')
    print('=' * 110)
    print(f'{"case":48s}  {"trigger":24s}  {"clean":6s}  {"inject":6s}  verdict')
    print('-' * 110)

    fails = []
    for shape, axes, dt, label, trigger in CASES:
        # round 1: no injection (clean baseline)
        s.SIM_INJECT_A_GARBAGE = False
        r_clean = s.run_case(shape, axes, dt, seed=42)
        # round 2: inject A garbage
        s.SIM_INJECT_A_GARBAGE = True
        r_inject = s.run_case(shape, axes, dt, seed=42)
        s.SIM_INJECT_A_GARBAGE = False  # restore

        if r_clean['tiling'] is None:
            print(f'{label:48s}  {str(trigger):24s}  SKIP (no tiling)')
            continue

        clean_ok = r_clean['passed']
        inject_ok = r_inject['passed']
        # 两轮都必须 pass, 证明 isolation 在此 case 成立
        ok = clean_ok and inject_ok
        verdict = 'OK (isolation holds)' if ok else 'FAIL'
        if not ok:
            fails.append((label, f'clean={clean_ok}, inject={inject_ok}'))

        print(f'{label:48s}  {str(trigger):24s}  {str(clean_ok):6s}  {str(inject_ok):6s}  {verdict}')

    print('=' * 110)
    if fails:
        print(f'{len(fails)} failure(s) - isolation broken on:')
        for label, info in fails:
            print(f'  - {label}: {info}')
        return 1
    print(f'All {len(CASES)} rounds passed: A direction garbage isolation verified intact.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
