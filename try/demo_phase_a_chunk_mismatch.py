"""
Demo: Phase A 主-尾块 size 不一致时, §11.1 ClearPadVf 漏清 "chunk-level extension".

复盘流程（严格按设计 §11 merge-then-reduce 写）:
  1. tmpBuf 按 rUbFactor 分配 (max chunk size)
  2. 主块 → tmpBuf[0]: 每行 [0, rLen_main × r2_align) 有效, [rLen_main × ..., rUbFactor × ...) stale
  3. 尾块 → tmpBuf[1]: 每行 [0, rLen_tail × r2_align) 有效, 同样 stale 段
  4. MergeTmpBuf 整 rUbFactor × r2_align 行 vadd
  5. §11.1 ClearTmpBuf0TailRPad **只清每行 [R_inner, R_inner_align)** —— 不动 chunk extension

后果: 当 rLen_main ≠ rLen_tail 时, tmpBuf[0] 在 [min(主,尾), max(主,尾)) 段保留了 stale 数据,
        ReduceSum(srcShape={rUbFactor, aUFA}) 把它累加进结果 → 错。

本 demo:
  - case (4096, 5117) reduce=(1,) fp32, Phase A 配对 (11, 27): rLen_main=184, rLen_tail=149
  - 跑两套 Phase A:
      (a) 严格按设计: merge-then-reduce + ClearPad 只清行内 → 含 stale → 与 numpy.sum 不符
      (b) 修复 1: chunk extension 也清 0 → 正确
      (c) 修复 2: reduce-then-merge (sim 当前用的, 数学等价) → 正确
"""

from __future__ import annotations

import sys
import numpy as np

sys.path.insert(0, '/mnt/workspace/gitCode/sync_batch_norm_gather_stats_with_counts/try')
import sim_reduce as s


def main() -> int:
    shape = (4096, 5117)
    axes = (1,)
    dtype = 'fp32'

    rng = np.random.default_rng(42)
    X = rng.standard_normal(shape).astype(np.float32)

    td = s.do_tiling(shape, axes, dtype)
    rUF = td.rUbFactor                       # 184
    rSplit_size = td.axisShape[td.rSplitAxisIdx]  # 5117
    rCnt = (rSplit_size + rUF - 1) // rUF    # 28
    rLen_main = rUF                          # full chunk
    rLen_tail = rSplit_size - (rCnt - 1) * rUF  # 149 (residue)
    bs = s.BLOCK_SIZE // s.DTYPE_SIZE[dtype]  # 8

    print(f'rUbFactor={rUF}, rChunkCnt={rCnt}, rLen_main={rLen_main}, rLen_tail={rLen_tail}')
    print(f'bs_elem={bs}, R_inner_align(main)={s.ceil_align(rLen_main,bs)}, R_inner_align(tail)={s.ceil_align(rLen_tail,bs)}')
    print(f'bisectionPos={s.find_nearest_pow2(td.rLoopCntTotal)}, bisectionTail={td.rLoopCntTotal - s.find_nearest_pow2(td.rLoopCntTotal)}')
    print()

    # Pick one output element to inspect: a = 100 (any block-internal A index)
    a_idx = 100
    # The chunk pair we focus on: (11, 27)
    i = 11
    P = s.find_nearest_pow2(td.rLoopCntTotal)
    j = i + P  # 27

    rOff_main = i * rUF
    rOff_tail = j * rUF  # = 4968, gives chunk of length 149

    main_data = X[a_idx, rOff_main:rOff_main + rLen_main].astype(np.float32)
    tail_data = X[a_idx, rOff_tail:rOff_tail + rLen_tail].astype(np.float32)

    # tmpBuf is sized for rUbFactor = 184
    # Per design §11: tmpBuf[0] and tmpBuf[1] are each rUbFactor wide.
    GARBAGE = 1.0  # any non-zero value; real kernel: dummy fill / prior iter residue
    tmp_main = np.full(rUF, GARBAGE, dtype=np.float32)   # pre-init garbage simulates stale
    tmp_tail = np.full(rUF, GARBAGE, dtype=np.float32)

    # CopyIn fills [0, rLen) with valid data; the rest stays garbage
    tmp_main[:rLen_main] = main_data
    tmp_tail[:rLen_tail] = tail_data
    # (no per-row pad here since AR pattern, rSplit==LastR, R_inner==rLen, R_inner_align==CeilAlign(rLen, bs))

    # ─── (a) 严格按设计: merge-then-reduce, ClearPadVf 只清行内 ─────────
    merged_strict = tmp_main + tmp_tail
    # ClearTmpBuf0TailRPad: clear [R_inner, R_inner_align). Choose R_inner=rLen_main=184.
    R_inner = rLen_main
    R_inner_align = s.ceil_align(R_inner, bs)
    merged_strict[R_inner:R_inner_align] = 0  # no-op since rUF=184 already aligned
    result_strict = merged_strict.sum()       # ReduceSum over rUF=184 lanes

    # ─── (b) 修复 1: chunk extension 也清 0 ────────────────────────────
    tmp_main_fix = tmp_main.copy()
    tmp_tail_fix = tmp_tail.copy()
    tmp_main_fix[rLen_main:rUF] = 0          # extension clear for main (no-op since full)
    tmp_tail_fix[rLen_tail:rUF] = 0          # extension clear for tail (149..184 zeroed)
    merged_fix = tmp_main_fix + tmp_tail_fix
    merged_fix[R_inner:R_inner_align] = 0    # ClearTmpBuf0TailRPad
    result_fix = merged_fix.sum()

    # ─── (c) 修复 2: reduce-then-merge (sim 当前做的) ──────────────────
    result_reduce_then_merge = main_data.sum() + tail_data.sum()

    # ─── ground truth ──────────────────────────────────────────────────
    truth = main_data.sum() + tail_data.sum()

    print('Per-chunk-pair (i=11, i+P=27) contribution to a_idx=100:')
    print(f'  ground truth                  = {truth:.6f}')
    print(f'  (a) strict design §11        = {result_strict:.6f}   diff={result_strict-truth:+.4f}  ← BUG: +35 stale lanes × 1.0 garbage')
    print(f'  (b) fix: clear chunk extension= {result_fix:.6f}   diff={result_fix-truth:+.4f}')
    print(f'  (c) reduce-then-merge (sim)   = {result_reduce_then_merge:.6f}   diff={result_reduce_then_merge-truth:+.4f}')
    print()
    print(f'Stale lanes = rUF - rLen_tail = {rUF - rLen_tail}')
    print(f'Expected (a) excess           = {(rUF - rLen_tail) * GARBAGE:.4f}   (matches observed)')

    return 0


if __name__ == '__main__':
    sys.exit(main())
