"""
Verify §11.2 (rSplit-direction chunk extension fill 0) is load-bearing.

For each curated case that exercises partial chunk on the rSplit axis:
  1. Run with SIM_CLEAR_CHUNK_EXT=True  -> matches numpy.sum (clean)
  2. Run with SIM_CLEAR_CHUNK_EXT=False -> diverges from numpy.sum (污染暴露)
  3. Assert the divergence is detectable (max_diff > threshold), independent of fp tolerance.

Control case (axisShape[rsplit] 整除 rUbFactor, 无 partial): 关闭开关也应该 noop.
"""

from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, '/mnt/workspace/gitCode/sync_batch_norm_gather_stats_with_counts/try')
import sim_reduce as s


# (shape, reduce_axes, dtype, label, expects_partial)
# expects_partial=True: rsplit 上有 partial chunk -> rLen < rUbFactor
# expects_partial=False: 控制 case, axisShape[rsplit] 整除 rUbFactor
CASES = [
    # tail R chunked, last chunk has remainder
    ((4096, 5117),       (1,),    'fp32', 'AR fp32 rUF=184 末块 rLen=149',         True),
    ((8192, 5117),       (1,),    'fp16', 'AR fp16 rUF=112 末块 rLen=77',          True),
    # multi-R-axis tail R: rsplit at outer R, partial there
    ((256, 512, 32, 3),  (1, 3),  'fp16', 'ARAR fp16 rsplit=outR=512 rUF=7 末块=1', True),
    # tail A 场景, 验证 §11.2 与 isTailR 无关
    ((4096, 5117),       (0,),    'fp32', 'RA fp32 (preprocess ARA, tail A) 末块', True),
    # control: axisShape[rsplit] integer-multiple of rUbFactor, no partial
    ((256, 64, 256, 7),  (1, 3),  'fp16', 'ARAR fp16 rsplit 整除 (control noop)',  False),
]


def main() -> int:
    print('=' * 110)
    print('§11.2 rSplit chunk extension fill-zero necessity verification')
    print('=' * 110)
    print(f'{"case":50s}  {"clean":6s}  {"dirty_diff":12s}  {"verdict":12s}')
    print('-' * 110)

    fails = []
    for shape, axes, dt, label, expects_partial in CASES:
        # round 1: clean
        s.SIM_CLEAR_CHUNK_EXT = True
        r_clean = s.run_case(shape, axes, dt, seed=42)
        # round 2: dirty
        s.SIM_CLEAR_CHUNK_EXT = False
        r_dirty = s.run_case(shape, axes, dt, seed=42)
        s.SIM_CLEAR_CHUNK_EXT = True  # restore

        if r_clean['tiling'] is None:
            print(f'{label:50s}  SKIP    (no tiling)')
            continue

        clean_ok = r_clean['passed']
        dirty_diff = r_dirty.get('max_diff', 0.0)

        if expects_partial:
            # 期望: clean 过, dirty 明显出错 (diff > 阈值)
            ok = clean_ok and dirty_diff > 1e-2
            verdict = 'OK' if ok else 'FAIL'
            if not ok:
                fails.append(label)
        else:
            # 控制 case: 无 partial chunk, 开关应该 noop
            ok = clean_ok and dirty_diff < 1e-2
            verdict = 'OK (noop)' if ok else 'FAIL'
            if not ok:
                fails.append(label)

        print(f'{label:50s}  {str(clean_ok):6s}  {dirty_diff:12.4g}  {verdict}')

    print('=' * 110)
    if fails:
        print(f'{len(fails)} failure(s):')
        for f in fails:
            print(f'  - {f}')
        return 1
    print(f'All {len(CASES)} rounds passed: §11.2 confirmed load-bearing on partial cases, noop on control.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
