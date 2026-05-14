"""
Verify §11.1 (tail R pad clearing) is load-bearing.

For each curated case that exercises pad in the inner R bundle:
  1. Run with SIM_CLEAR_PAD=True  → matches numpy.sum
  2. Run with SIM_CLEAR_PAD=False → diverges from numpy.sum
  3. Assert the divergence is detectable (independent of fp16 tolerance leniency)

If both rounds match, §11.1 would be unnecessary — and we'd know the sim isn't
actually modelling the pad. If clean run fails, the sim itself is broken.
"""

from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, '/mnt/workspace/gitCode/sync_batch_norm_gather_stats_with_counts/try')
import sim_reduce as s


# (shape, reduce_axes, dtype, label, expects_pad)
# expects_pad=True: 多 R 轴 + LastR 有 padding (§11.1 与 §11.2 正交时才能独立验)
# expects_pad=False: control (§11.1 不适用, 或被 §11.2 覆盖)
#
# 重要约束: §11.2 上线后, 单 R 轴 (rsplit==LastR) 场景下 §11.1 的范围被 §11.2 包含,
# 单独关 SIM_CLEAR_PAD 看不到独立 bug -> 单 R 轴 case 必须放 control.
CASES = [
    # 多 R 轴, LastR < blockSize, climb fold -> 每行 13 lane pad (§11.1 独立可见)
    ((256, 512, 32, 3),  (1, 3),  'fp16', 'ARAR fp16 LastR=3 tiny (every row)',    True),
    # 多 R 轴, inner R=7, climb fold -> 每行 9 lane pad (§11.1 独立可见)
    ((256, 64, 256, 7),  (1, 3),  'fp16', 'ARAR fp16 InnerR=7 (every row)',        True),
    # control: 单 R 轴 (rsplit==LastR), §11.1 被 §11.2 覆盖, SIM_CLEAR_PAD 单关 noop
    ((4096, 5117),       (1,),    'fp32', 'AR fp32 单R (§11.2 覆盖 §11.1, 应 noop)', False),
    ((8192, 5117),       (1,),    'fp16', 'AR fp16 单R (§11.2 覆盖 §11.1, 应 noop)', False),
    # control: tail R 完全对齐, 无 pad 也无 chunk ext
    ((4096, 4096),       (1,),    'fp32', 'AR fp32 Rtail=4096 aligned (no pad)',   False),
    # control: tail A 场景, §11.1 不适用
    ((4096, 2048),       (0,),    'fp32', 'RA -> ARA fp32 tail A (control)',       False),
]


def main() -> int:
    print('=' * 100)
    print('§11.1 tail R pad clearing — necessity verification')
    print('=' * 100)
    print(f'{"label":50s}  {"clean":6s}  {"dirty_diff":12s}  {"verdict":12s}')
    print('-' * 100)

    fails = []
    for shape, axes, dt, label, expects_pad in CASES:
        # Round 1: clean
        s.SIM_CLEAR_PAD = True
        r_clean = s.run_case(shape, axes, dt, seed=42)
        # Round 2: dirty (skip cleaning step)
        s.SIM_CLEAR_PAD = False
        r_dirty = s.run_case(shape, axes, dt, seed=42)
        s.SIM_CLEAR_PAD = True  # restore

        if r_clean['tiling'] is None:
            print(f'{label:50s}  SKIP    (no tiling)')
            continue

        clean_ok = r_clean['passed']
        dirty_diff = r_dirty.get('max_diff', 0.0)

        if expects_pad:
            # clean must pass; dirty must diverge above a tight threshold
            ok = clean_ok and dirty_diff > 1e-2
            verdict = 'OK' if ok else 'FAIL'
            if not ok:
                fails.append(label)
        else:
            # control: no padding → clear flag should be a noop; both must pass
            ok = clean_ok and dirty_diff < 1e-2
            verdict = 'OK (noop)' if ok else 'FAIL'
            if not ok:
                fails.append(label)

        print(f'{label:50s}  {str(clean_ok):6s}  {dirty_diff:12.4g}  {verdict}')

    print('=' * 100)
    if fails:
        print(f'{len(fails)} failure(s):')
        for f in fails:
            print(f'  - {f}')
        return 1
    print(f'All {len(CASES)} verification rounds passed — §11.1 confirmed necessary on pad cases, noop on control cases.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
