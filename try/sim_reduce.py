"""
CPU simulator for reduce-normal-pattern-design.md self-verification.

Single-input reduce_sum.
UB = 248KB, coreNum = 56.

This simulator implements the entire pipeline described in the design:
  - §1.1 pattern preprocessing (drop 1, fuse, pad leading 1)
  - §5   multi-core split (PickBlockSplitAAxis, ComputeBlkFactor)
  - §6   UB split (aSplit/aUbFactor → rSplit/rUbFactor → expand A if R full-load)
  - §7   outer-loop flattening + rLoopCntTotal
  - §11  kernel skeleton with bisection (Phase A + Phase B) + cache tree

Then verifies the simulated output equals numpy.sum(X, axis=R_axes).
Issues discovered along the way are recorded but the design doc is NOT edited.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np

UB_SIZE = 248 * 1024
CORE_NUM = 56
BLOCK_SIZE = 32  # 32B
CACHE_BUF_SIZE = 16 * 1024
MAX_INNER_A_INIT = 512  # bytes (一条 cacheline)
MAX_CACHE_COUNT_FOR_FP32 = 32  # 16KB / (128*4) — applies to fp32 init

DTYPE_SIZE = {'fp16': 2, 'bf16': 2, 'fp32': 4}
NUMPY_DTYPE = {
    'fp16': np.float16,
    'bf16': np.float32,  # numpy lacks bf16; simulate via fp32 (this is fine for correctness)
    'fp32': np.float32,
}

# ── UB pad simulation: allocate-then-copy 模型 ────────────────────────────
# sim 完整模拟真机 UB 行为: 每次 ProcessOneRChunk 内, 预分配一块 UB-shape 大小
# 的 numpy buffer, 整个 buffer 先填随机垃圾值 (模拟未初始化内存 / 上轮残留 /
# DataCopyPad dummy fill), 再把有效 GM 数据 copy 到 buffer 的 "前段" (valid
# slice). pad / extension / padding 段自然保留随机垃圾值, 后续按开关决定是否
# 清 0.
#
# 这样 pad 行为不再依赖某个固定数值 (之前 SIM_PAD_GARBAGE = 1.0 太规整, 可能掩
# 盖位置相关 bug), 改用 standard_normal × scale 的随机值, 任何漏掉的清 0 都会
# 在 reduce 里以随机扰动方式暴露.
SIM_PAD_GARBAGE_SCALE = 10.0           # 垃圾值幅度: std normal × 10, 足够大到被 reduce 放大暴露
_STALE_RNG = np.random.default_rng(20260514)  # 模块级 RNG, 固定 seed -> 测试可复现

def _stale_fill(shape) -> np.ndarray:
    """模拟未初始化 UB 内存的随机垃圾 (DataCopyPad dummy fill / 上轮残留 / pad zone).

    每次调用消耗一段 RNG state, 因此跨多次 process_one_rchunk 调用 pad 值各不
    相同 - 对应真机里 "上轮残留每次都不一样" 的实际情况.
    """
    return _STALE_RNG.standard_normal(shape).astype(np.float32) * SIM_PAD_GARBAGE_SCALE


# ── §11.1 tail R padding clear toggle ────────────────────────────────────
# True  = 模拟 ClearPadVf, 把每行 [R_inner, R_inner_align) 段清 0
# False = 不清, pad 留随机垃圾, ReduceSum 把它累加进结果 -> 暴露 §11.1 不可省
SIM_CLEAR_PAD = True

# ── §11.2 rSplit chunk-extension clear toggle ────────────────────────────
# True  = 模拟 ClearChunkExtensionVf, 把 rSplit [rLen, rUbFactor) 段清 0
# False = 不清, extension 留随机垃圾 -> 暴露 §11.2 不可省
SIM_CLEAR_CHUNK_EXT = True

# ── A direction padding materialization toggle ───────────────────────────
# 默认 False: sim 简化, 不物化 A 方向 pad (aSplit partial + aUbFactorAlign +
# innerAProdAlign 三种), 因为 §11.0 论证它们由 isolation 隔离, 不影响输出.
# True: 物化 A pad 并填随机垃圾 (不清), reduce 后按 actual A 截断 (CopyOut 行为),
#       验证 isolation 是否真的在所有路径成立. verify_a_isolation.py 用.
SIM_INJECT_A_GARBAGE = False


# ─────────────────────────────────────────────────────────────────────────────
# §1.1 Pattern preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_pattern(
    shape: Tuple[int, ...],
    reduce_axes: Tuple[int, ...],
) -> Tuple[List[int], List[str]]:
    """
    Steps:
      1. drop size==1 axes
      2. fuse consecutive same-type axes
      3. if axis 0 is R, prepend A=1
    Returns: (axisShape, axisType) — type ∈ {'A', 'R'}
    """
    types = ['R' if i in reduce_axes else 'A' for i in range(len(shape))]
    sizes = list(shape)

    # Step 1: drop size==1
    new_sizes, new_types = [], []
    for s, t in zip(sizes, types):
        if s != 1:
            new_sizes.append(s)
            new_types.append(t)
    sizes, types = new_sizes, new_types

    # Edge: no axis left or no R left
    if not sizes:
        return [], []
    if 'R' not in types:
        # Pure A → operator not applicable
        return sizes, types

    # Step 2: fuse consecutive same-type
    fused_sizes, fused_types = [sizes[0]], [types[0]]
    for s, t in zip(sizes[1:], types[1:]):
        if t == fused_types[-1]:
            fused_sizes[-1] *= s
        else:
            fused_sizes.append(s)
            fused_types.append(t)
    sizes, types = fused_sizes, fused_types

    # Step 3: pad leading 1 if first axis is R
    if types[0] == 'R':
        sizes.insert(0, 1)
        types.insert(0, 'A')

    return sizes, types


# ─────────────────────────────────────────────────────────────────────────────
# TilingData
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TilingData:
    axisNum: int = 0
    axisShape: List[int] = field(default_factory=list)
    axisStride: List[int] = field(default_factory=list)
    axisType: List[str] = field(default_factory=list)

    aBlkSplitAxisIdx: int = -1
    aBlkFactor: int = 0
    usedCoreNum: int = 1

    aSplitAxisIdx: int = -1
    rSplitAxisIdx: int = -1
    aUbFactor: int = 0
    rUbFactor: int = 0
    aUbFactorAlign: int = 0
    # design §6.4 ⚠ 注：两套字段
    #   innerAProd / innerRProd       — actual (未补): 数据语义、CopyOut blockCount、burst 行数
    #   innerAProdAlign/innerRProdAlign — padded (含 LastA/LastR CeilAlign): UB 预算、srcStride
    innerAProd: int = 1
    innerAProdAlign: int = 1
    innerRProd: int = 1
    innerRProdAlign: int = 1

    rLoopCntTotal: int = 0

    preReduceUbSize: int = 0
    tmpBufUbSize: int = 0
    cacheBufUbSize: int = CACHE_BUF_SIZE

    isTailR: bool = False
    dtypeSize: int = 4
    dtype: str = 'fp32'


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def ceil_align(a: int, b: int) -> int:
    return ceil_div(a, b) * b


def floor_align(a: int, b: int) -> int:
    return (a // b) * b


def compute_axis_stride(axisShape: List[int]) -> List[int]:
    """row-major strides (element count)."""
    n = len(axisShape)
    strides = [1] * n
    for i in range(n - 2, -1, -1):
        strides[i] = strides[i + 1] * axisShape[i + 1]
    return strides


# ─────────────────────────────────────────────────────────────────────────────
# §6 UB split
# ─────────────────────────────────────────────────────────────────────────────

def ub_budget_ok(aUnit: int, rUnit: int, dtypeSize: int) -> bool:
    """
    Single input: N_pre_reuse=1 (DB=2), N_pre_parallel=0, N_out=1.

    Budget:
      2 × aUnit × rUnit × dtypeSize     ← preInBuf reuse slot with DB
      + 2 × aUnit × rUnit × 4           ← tmpBuf 主+尾 (fp32)
      + 1 × aUnit × dtypeSize           ← outBuf (reduce result, only A remains)
      ≤ UB_SIZE - CACHE_BUF_SIZE
    """
    unit = aUnit * rUnit
    used = 2 * unit * dtypeSize + 2 * unit * 4 + aUnit * dtypeSize
    return used <= UB_SIZE - CACHE_BUF_SIZE


def cache_count_ok(aUbFactorAlign: int, innerAProdAlign: int, rLoopCntTotal: int) -> bool:
    """§3.4 hard constraint: cacheCount × aUbFactorAlign × innerAProdAlign × sizeof(float) ≤ cacheBufSize.

    cacheCount = log2(bisectionPos) + 1 — based on bisectionPos, not rLoopCntTotal
    (Translate-#2 in design-issues.md). E.g. rLoopCntTotal=2 → bisectionPos=1 → cacheCount=1.
    """
    bisectionPos = find_nearest_pow2(max(1, rLoopCntTotal))
    cacheCount = max(1, int(math.log2(max(1, bisectionPos))) + 1)
    used = cacheCount * aUbFactorAlign * innerAProdAlign * 4
    return used <= CACHE_BUF_SIZE


def compute_ub_split(td: TilingData) -> bool:
    """
    Apply §6 step-by-step. Returns False if no feasible tiling.
    """
    n = td.axisNum
    types = td.axisType
    sizes = td.axisShape

    # §6.1.1 atmp (initial)
    last_a = max(i for i, t in enumerate(types) if t == 'A')
    last_r = max(i for i, t in enumerate(types) if t == 'R')
    total_a = 1
    for i, t in enumerate(types):
        if t == 'A':
            total_a *= sizes[i]

    max_inner_a_init_elem = MAX_INNER_A_INIT // td.dtypeSize
    if td.isTailR:
        atmp = min(max_inner_a_init_elem, ceil_div(total_a, CORE_NUM))
    else:
        atmp = max_inner_a_init_elem
    atmp = max(atmp, 1)

    # §6.1.2 aSplit + aUbFactor — maintain BOTH innerAProd (actual) and innerAProdAlign (padded)
    bs_elem = BLOCK_SIZE // td.dtypeSize
    innerAProd = 1        # actual (未补) — for data semantics
    innerAProdAlign = 1   # padded (含 LastA CeilAlign) — for UB budget
    aSplit = last_a
    cur = aSplit
    while True:
        next_a = next((i for i in range(cur - 1, -1, -1) if types[i] == 'A'), -1)
        # climb condition uses Align (design §6.1.2 note)
        if sizes[cur] * innerAProdAlign < atmp and next_a >= 0:
            if cur == last_a:
                innerAProdAlign *= ceil_align(sizes[cur], bs_elem)
            else:
                innerAProdAlign *= sizes[cur]
            innerAProd *= sizes[cur]
            aSplit = next_a
            cur = aSplit
        else:
            break

    # design §6.1.2: aUbFactor = CeilDiv(atmp, innerAProdAlign)
    aUbFactor = max(1, min(ceil_div(atmp, max(innerAProdAlign, 1)), sizes[aSplit]))

    # aUbFactorAlign
    if aSplit == last_a:
        aUbFactorAlign = ceil_align(aUbFactor, bs_elem)
    else:
        aUbFactorAlign = aUbFactor

    aUnit = aUbFactorAlign * innerAProdAlign

    # §6.2 rSplit + rUbFactor
    # reverse-solve r_i_max
    out_bytes_per_unit = aUnit * td.dtypeSize  # outBuf per "unit"
    # Actually outBuf is fixed = N_out × aUnit × dtype, independent of rUnit
    # Per-r-element budget:
    #   2 (preIn DB) × aUnit × dtype + 2 (tmpBuf 主尾) × aUnit × 4
    bytes_per_r_elem = 2 * aUnit * td.dtypeSize + 2 * aUnit * 4
    ub_available = UB_SIZE - CACHE_BUF_SIZE - aUnit * td.dtypeSize
    if bytes_per_r_elem <= 0:
        return False
    r_i_max = max(1, ub_available // bytes_per_r_elem)

    innerRProd = 1        # actual (未补)
    innerRProdAlign = 1   # padded (含 LastR CeilAlign when isTailR)
    rSplit = last_r
    cur = rSplit
    while True:
        next_r = next((i for i in range(cur - 1, -1, -1) if types[i] == 'R'), -1)
        if sizes[cur] * innerRProdAlign <= r_i_max and next_r >= 0:
            if cur == last_r and td.isTailR:
                innerRProdAlign *= ceil_align(sizes[cur], bs_elem)
            else:
                innerRProdAlign *= sizes[cur]
            innerRProd *= sizes[cur]
            rSplit = next_r
            cur = rSplit
        else:
            break

    rUbFactor = max(1, min(r_i_max // max(innerRProdAlign, 1), sizes[rSplit]))
    # design §6.2c (post-update): FloorAlign only when chunking (rUbFactor < axisShape);
    # rUbFactor == 0 → TILING_FAIL (caller falls back to group template).
    if td.isTailR and rSplit == last_r and rUbFactor < sizes[rSplit]:
        rUbFactor = floor_align(rUbFactor, bs_elem)
        if rUbFactor == 0:
            return False  # TILING_FAIL

    # §6.3 R full-load → expand A
    # Condition: rSplit is the outermost R axis AND it's fully loaded (rUbFactor == axisShape[rSplit]).
    # After pattern preprocessing axis 0 is always A, so "no R axes before rSplit" is the real check.
    is_r_full_load = (rUbFactor == sizes[rSplit]) and all(
        types[i] != 'R' for i in range(rSplit)
    )
    if is_r_full_load:
        # Tentative rLoopCntTotal (only the inner R chunks contribute, since all outer R is gone)
        rLoopCntTotalTentative = ceil_div(sizes[rSplit], rUbFactor)
        bisectionPosTentative = find_nearest_pow2(max(1, rLoopCntTotalTentative))
        cacheCount = max(1, int(math.log2(max(1, bisectionPosTentative))) + 1)

        # Max aUnit allowed by remaining UB (R-side occupation = innerRProdAlign × rUbFactor):
        denom = innerRProdAlign * rUbFactor * (2 * td.dtypeSize + 2 * 4) + td.dtypeSize
        a_unit_max_ub = (UB_SIZE - CACHE_BUF_SIZE) // denom if denom > 0 else total_a
        # cacheBuf 硬约束
        a_unit_max_cache = CACHE_BUF_SIZE // (cacheCount * 4)
        a_unit_max = min(a_unit_max_ub, a_unit_max_cache)

        if a_unit_max > aUnit:
            # Redo §6.1.2 with new atmp — maintain BOTH innerAProd_new and innerAProdAlign_new.
            atmp_new = a_unit_max
            innerAProd_new = 1
            innerAProdAlign_new = 1
            aSplit_new = last_a
            cur = aSplit_new
            while True:
                next_a = next((i for i in range(cur - 1, -1, -1) if types[i] == 'A'), -1)
                if sizes[cur] * innerAProdAlign_new < atmp_new and next_a >= 0:
                    if cur == last_a:
                        innerAProdAlign_new *= ceil_align(sizes[cur], bs_elem)
                    else:
                        innerAProdAlign_new *= sizes[cur]
                    innerAProd_new *= sizes[cur]
                    aSplit_new = next_a
                    cur = aSplit_new
                else:
                    break
            aUbFactor_new = max(
                1, min(ceil_div(atmp_new, max(innerAProdAlign_new, 1)), sizes[aSplit_new])
            )
            if aSplit_new == last_a:
                aUbFactorAlign_new = ceil_align(aUbFactor_new, bs_elem)
            else:
                aUbFactorAlign_new = aUbFactor_new
            aUnit_new = aUbFactorAlign_new * innerAProdAlign_new
            if aUnit_new > aUnit and ub_budget_ok(
                aUnit_new, innerRProdAlign * rUbFactor, td.dtypeSize
            ):
                aSplit = aSplit_new
                aUbFactor = aUbFactor_new
                aUbFactorAlign = aUbFactorAlign_new
                innerAProd = innerAProd_new
                innerAProdAlign = innerAProdAlign_new
                aUnit = aUnit_new

    td.aSplitAxisIdx = aSplit
    td.rSplitAxisIdx = rSplit
    td.aUbFactor = aUbFactor
    td.rUbFactor = rUbFactor
    td.aUbFactorAlign = aUbFactorAlign
    td.innerAProd = innerAProd
    td.innerAProdAlign = innerAProdAlign
    td.innerRProd = innerRProd
    td.innerRProdAlign = innerRProdAlign

    rUnit = rUbFactor * innerRProdAlign
    if not ub_budget_ok(aUnit, rUnit, td.dtypeSize):
        return False

    # rLoopCntTotal §7.2
    outerR = 1
    for i in range(n):
        if types[i] == 'R' and i < rSplit:
            outerR *= sizes[i]
    td.rLoopCntTotal = outerR * ceil_div(sizes[rSplit], rUbFactor)

    if not cache_count_ok(aUbFactorAlign, innerAProdAlign, td.rLoopCntTotal):
        return False

    return True


# ─────────────────────────────────────────────────────────────────────────────
# §5 multi-core split
# ─────────────────────────────────────────────────────────────────────────────

def compute_multi_core_split(td: TilingData) -> None:
    """§5.1 + §5.2."""
    n = td.axisNum
    types = td.axisType
    sizes = td.axisShape

    # §5.1: find first A axis from outside in that satisfies axisShape[i] × outerA ≥ coreNum
    cumA = 1
    aBlk = -1
    for i in range(n):
        if types[i] != 'A':
            continue
        cumA_with_self = cumA * sizes[i]
        if cumA_with_self >= CORE_NUM:
            aBlk = i
            break
        cumA = cumA_with_self
    if aBlk < 0:
        # all A axes combined don't reach coreNum — use the last A axis (= aSplit)
        aBlk = td.aSplitAxisIdx

    # constraint: aBlkSplitAxisIdx ≤ aSplitAxisIdx
    if aBlk > td.aSplitAxisIdx:
        aBlk = td.aSplitAxisIdx

    # §5.2
    outerA_prod = 1
    for i in range(aBlk):
        if types[i] == 'A':
            outerA_prod *= sizes[i]
    coreNum_eff = max(1, CORE_NUM // outerA_prod)
    aBlkFactor = ceil_div(sizes[aBlk], coreNum_eff)
    if aBlk == td.aSplitAxisIdx:
        aBlkFactor = max(aBlkFactor, td.aUbFactor)
    usedCoreNum = outerA_prod * ceil_div(sizes[aBlk], aBlkFactor)
    usedCoreNum = min(usedCoreNum, CORE_NUM)

    td.aBlkSplitAxisIdx = aBlk
    td.aBlkFactor = aBlkFactor
    td.usedCoreNum = usedCoreNum


# ─────────────────────────────────────────────────────────────────────────────
# Tiling entry
# ─────────────────────────────────────────────────────────────────────────────

def do_tiling(
    shape: Tuple[int, ...],
    reduce_axes: Tuple[int, ...],
    dtype: str = 'fp32',
) -> Optional[TilingData]:
    sizes, types = preprocess_pattern(shape, reduce_axes)
    if not sizes or 'R' not in types:
        return None
    if len(sizes) < 2 or len(sizes) > 9:
        return None

    td = TilingData()
    td.axisNum = len(sizes)
    td.axisShape = sizes
    td.axisType = types
    td.axisStride = compute_axis_stride(sizes)
    td.dtype = dtype
    td.dtypeSize = DTYPE_SIZE[dtype]
    td.isTailR = (td.axisNum % 2 == 0)  # even axes → tail R

    if not compute_ub_split(td):
        return None

    compute_multi_core_split(td)

    return td


# ─────────────────────────────────────────────────────────────────────────────
# §11 kernel simulation (high-fidelity, but uses numpy slicing for inner data
# extraction — offset math is still exercised for outer indexing)
# ─────────────────────────────────────────────────────────────────────────────

def unravel(flat: int, dims: List[int]) -> List[int]:
    """row-major unravel."""
    out = [0] * len(dims)
    for i in range(len(dims) - 1, -1, -1):
        out[i] = flat % dims[i]
        flat //= dims[i]
    return out


def find_nearest_pow2(v: int) -> int:
    """Match design: reduce-bisection-algorithm.md §2.1.
       For v==2 returns 1, v in [3,4] returns 2, v=5..8 returns 4, etc.
       i.e. largest 2^k ≤ v-1, except v<=2 → 1, v<=4 → 2.
    """
    if v == 0:
        return 0
    if v <= 2:
        return 1
    if v <= 4:
        return 2
    return 1 << ((v - 1).bit_length() - 1)


def get_cache_id(idx: int) -> int:
    """§3.1: count_ones(idx XOR (idx+1)) - 1."""
    return bin(idx ^ (idx + 1)).count('1') - 1


def sim_kernel(
    X: np.ndarray,
    td: TilingData,
    issues: List[str],
) -> np.ndarray:
    """
    Simulate the kernel. The input X is **already preprocessed-shape**:
    reshaped to the (post-去1/合轴/补1) tiling shape with types td.axisType.

    Output shape = product of A axes' sizes (in A-axis order).
    """
    n = td.axisNum
    types = td.axisType
    sizes = td.axisShape

    a_axes = [i for i, t in enumerate(types) if t == 'A']
    r_axes = [i for i, t in enumerate(types) if t == 'R']
    last_r = r_axes[-1] if r_axes else -1
    last_a = a_axes[-1] if a_axes else -1
    bs_elem = BLOCK_SIZE // td.dtypeSize

    # output flat length = product of A sizes
    out_shape = [sizes[i] for i in a_axes]
    out_total = 1
    for s in out_shape:
        out_total *= s
    output = np.zeros(out_total, dtype=np.float32)

    aBlk = td.aBlkSplitAxisIdx
    aSplit = td.aSplitAxisIdx
    rSplit = td.rSplitAxisIdx

    # Decompose blockIdx → (outerFlat for A axes idx < aBlk, aBlkSliceIdx)
    aBlk_size = sizes[aBlk]
    slicesPerOuter = ceil_div(aBlk_size, td.aBlkFactor)
    outerA_dims_left_of_aBlk = [sizes[i] for i in range(aBlk) if types[i] == 'A']
    outerFlat_total = 1
    for s in outerA_dims_left_of_aBlk:
        outerFlat_total *= s
    total_blocks = outerFlat_total * slicesPerOuter

    # If total_blocks > usedCoreNum, multiple iterations per core would be needed.
    # In the design, usedCoreNum is exactly total_blocks (or clamped to CORE_NUM).
    # For simulation, just iterate all blocks (whether bound to physical cores or not).
    if total_blocks != td.usedCoreNum and total_blocks <= CORE_NUM:
        issues.append(
            f"[multi-core] total_blocks ({total_blocks}) != usedCoreNum "
            f"({td.usedCoreNum}). slicesPerOuter={slicesPerOuter}, "
            f"outerFlat_total={outerFlat_total}, aBlkFactor={td.aBlkFactor}"
        )

    # outer R axes (idx < rSplit) — independent of blockIdx
    outerR_axes = [i for i in range(rSplit) if types[i] == 'R']
    outerR_dims = [sizes[i] for i in outerR_axes]
    outerR_total = 1
    for s in outerR_dims:
        outerR_total *= s
    rChunkCnt = ceil_div(sizes[rSplit], td.rUbFactor)
    rLoopCntTotal = outerR_total * rChunkCnt
    if rLoopCntTotal != td.rLoopCntTotal:
        issues.append(
            f"[rLoopCntTotal] mismatch: tiling={td.rLoopCntTotal}, "
            f"kernel-derived={rLoopCntTotal}"
        )

    a_dims = [sizes[i] for i in a_axes]
    a_strides = compute_axis_stride(a_dims)

    for blockIdx in range(total_blocks):
        aBlkSliceIdx = blockIdx % slicesPerOuter
        outerFlat = blockIdx // slicesPerOuter
        outerLeftAVals = unravel(outerFlat, outerA_dims_left_of_aBlk) if outerA_dims_left_of_aBlk else []
        aBlkStart = aBlkSliceIdx * td.aBlkFactor
        aBlkEnd = min(aBlkStart + td.aBlkFactor, aBlk_size)

        # Middle A axes (between aBlk and aSplit, exclusive of both ends if same root)
        if aBlk == aSplit:
            middleA_axes = []
        else:
            middleA_axes = [i for i in range(aBlk + 1, aSplit) if types[i] == 'A']
        middleA_dims = [sizes[i] for i in middleA_axes]
        middleA_total = 1
        for s in middleA_dims:
            middleA_total *= s

        # Design §7.1 / §11: when aBlk != aSplit, iterate aBlk_val OUTSIDE the cache tree
        # so each aBlk_val gets an independent tree. Bundle stays at aUbFactor × innerAProd,
        # matching §6.4 cacheBuf budget (cacheCount × aUbFactorAlign × innerAProdAlign).
        # When aBlk == aSplit, aBlk_val is folded into the aChunk loop (single dummy iter).
        if aBlk == aSplit:
            aBlk_val_range = [None]
        else:
            aBlk_val_range = list(range(aBlkStart, aBlkEnd))

        for aBlk_val in aBlk_val_range:
            for middleA_flat in range(middleA_total):
                middleA_vals = unravel(middleA_flat, middleA_dims) if middleA_dims else []

                # aChunk on aSplit axis
                if aBlk == aSplit:
                    aRange = (aBlkStart, aBlkEnd)
                else:
                    aRange = (0, sizes[aSplit])
                aChunkCnt = ceil_div(aRange[1] - aRange[0], td.aUbFactor)

                for aChunkIdx in range(aChunkCnt):
                    aOff = aRange[0] + aChunkIdx * td.aUbFactor
                    aLen = min(td.aUbFactor, aRange[1] - aOff)

                    # Bundle = aSplit chunk (aLen) × inner-A axes (innerAProd, actual)
                    # aBlk is fixed (either by aBlk_val or by the same-root aChunk), so no aBlk factor.
                    a_bundle_size = aLen * td.innerAProd

                    # Bisection §11 — bisectionPos first, then cacheCount = log2(bisectionPos)+1
                    bisectionPos = find_nearest_pow2(rLoopCntTotal)
                    bisectionTail = rLoopCntTotal - bisectionPos
                    cacheCount = max(1, int(math.log2(max(1, bisectionPos))) + 1)
                    cache = np.zeros((cacheCount, a_bundle_size), dtype=np.float32)

                    def process_one_rchunk(rIdx: int) -> np.ndarray:
                        """Extract slice and reduce R, return (a_bundle_size,) fp32."""
                        outerR_flat = rIdx // rChunkCnt
                        rChunkIdx = rIdx % rChunkCnt
                        outerR_vals = unravel(outerR_flat, outerR_dims) if outerR_dims else []
                        rOff = rChunkIdx * td.rUbFactor
                        rLen = min(td.rUbFactor, sizes[rSplit] - rOff)

                        idx = [slice(None)] * n
                        # Outer A axes left of aBlk (fixed)
                        li = 0
                        for i in range(aBlk):
                            if types[i] == 'A':
                                idx[i] = outerLeftAVals[li]
                                li += 1
                        # aBlk axis: same-root → slice; different-root → fixed aBlk_val
                        if aBlk == aSplit:
                            idx[aBlk] = slice(aOff, aOff + aLen)
                        else:
                            idx[aBlk] = aBlk_val
                        # Middle A axes: fixed by middleA_vals
                        mi = 0
                        for j, ax in enumerate(middleA_axes):
                            idx[ax] = middleA_vals[mi]
                            mi += 1
                        # aSplit axis (only when different from aBlk)
                        if aBlk != aSplit:
                            idx[aSplit] = slice(aOff, aOff + aLen)
                        # Outer R axes
                        ri = 0
                        for ax in outerR_axes:
                            idx[ax] = outerR_vals[ri]
                            ri += 1
                        idx[rSplit] = slice(rOff, rOff + rLen)

                        # ── 1. 从 GM 取 valid 数据 ─────────────────────────────
                        valid_data = X[tuple(idx)].astype(np.float32)
                        sub_orig_axis = [k for k in range(n) if isinstance(idx[k], slice)]

                        # ── 2. 计算 UB buffer 形状, 同时记录各 pad 区域 ────────
                        # 每个 pad 区域是 (slicer_in_buffer, should_clear) 二元组,
                        # 表示该区域在 buffer 中的位置, 以及是否需要执行清 0.
                        buf_shape = list(valid_data.shape)
                        pad_regions: list = []  # [(slicer, should_clear)]

                        # §11.2 rSplit chunk extension (rLen -> rUbFactor)
                        if rLen < td.rUbFactor:
                            pos = sub_orig_axis.index(rSplit)
                            old = buf_shape[pos]
                            buf_shape[pos] = td.rUbFactor
                            sl = [slice(None)] * len(buf_shape)
                            sl[pos] = slice(old, td.rUbFactor)
                            pad_regions.append((tuple(sl), SIM_CLEAR_CHUNK_EXT))

                        # §11.1 tail R LastR row pad (R_inner -> R_inner_align)
                        if td.isTailR and last_r >= 0:
                            pos = sub_orig_axis.index(last_r)
                            old = buf_shape[pos]
                            new = ceil_align(old, bs_elem)
                            if new > old:
                                buf_shape[pos] = new
                                sl = [slice(None)] * len(buf_shape)
                                sl[pos] = slice(old, new)
                                pad_regions.append((tuple(sl), SIM_CLEAR_PAD))

                        # §11.0 A direction padding (验证 isolation, 默认 off)
                        if SIM_INJECT_A_GARBAGE:
                            # aSplit partial + aUbFactorAlign padding
                            if aSplit in sub_orig_axis:
                                pos = sub_orig_axis.index(aSplit)
                                old = buf_shape[pos]
                                new = td.aUbFactorAlign if aSplit == last_a else td.aUbFactor
                                if new > old:
                                    buf_shape[pos] = new
                                    sl = [slice(None)] * len(buf_shape)
                                    sl[pos] = slice(old, new)
                                    # A 方向 pad 不主动清, 验证 isolation
                                    pad_regions.append((tuple(sl), False))
                            # innerAProdAlign LastA padding (only aSplit < last_a)
                            if aSplit < last_a and last_a in sub_orig_axis:
                                pos = sub_orig_axis.index(last_a)
                                old = buf_shape[pos]
                                new = ceil_align(old, bs_elem)
                                if new > old:
                                    buf_shape[pos] = new
                                    sl = [slice(None)] * len(buf_shape)
                                    sl[pos] = slice(old, new)
                                    pad_regions.append((tuple(sl), False))

                        # ── 3. 预分配 UB buffer, 整块填随机垃圾 ────────────────
                        # 模拟未初始化内存 / DataCopyPad dummy fill / 上轮残留.
                        sub = _stale_fill(buf_shape)

                        # ── 4. 把 valid GM 数据 copy 到 buffer 前段 ────────────
                        valid_slicer = tuple(slice(0, sz) for sz in valid_data.shape)
                        sub[valid_slicer] = valid_data

                        # ── 5. 视开关清 0 对应 pad 区域 (模拟 ClearPad / ClearChunkExtension)
                        for pad_sl, should_clear in pad_regions:
                            if should_clear:
                                sub[pad_sl] = 0.0

                        # ── 6. Reduce R ────────────────────────────────────────
                        sub_types = []
                        for i in range(n):
                            ind = idx[i]
                            if isinstance(ind, slice):
                                sub_types.append(types[i])
                        reduce_dims_in_sub = tuple(
                            k for k, t in enumerate(sub_types) if t == 'R'
                        )
                        reduced = sub.sum(axis=reduce_dims_in_sub)

                        # ── 7. A 方向 CopyOut 截断: 若注入了 A pad, 取 actual A 段 ─
                        if SIM_INJECT_A_GARBAGE:
                            surviving_in_reduced = [
                                orig_axis
                                for pos, orig_axis in enumerate(sub_orig_axis)
                                if pos not in reduce_dims_in_sub
                            ]
                            slicer = [slice(None)] * reduced.ndim
                            for pos_in_reduced, orig_axis in enumerate(surviving_in_reduced):
                                if orig_axis == aSplit:
                                    slicer[pos_in_reduced] = slice(0, aLen)
                                elif aSplit < last_a and orig_axis == last_a:
                                    slicer[pos_in_reduced] = slice(0, sizes[last_a])
                            reduced = reduced[tuple(slicer)]

                        return reduced.reshape(a_bundle_size)

                    # Phase A: head-tail pairing
                    for i in range(bisectionTail):
                        s_main = process_one_rchunk(i)
                        s_tail = process_one_rchunk(i + bisectionPos)
                        merged = s_main + s_tail
                        cid = get_cache_id(i)
                        acc = merged.copy()
                        for j in range(cid):
                            acc += cache[j]
                        cache[cid] = acc

                    # Phase B: main-only
                    for i in range(bisectionTail, bisectionPos):
                        s = process_one_rchunk(i)
                        cid = get_cache_id(i)
                        acc = s.copy()
                        for j in range(cid):
                            acc += cache[j]
                        cache[cid] = acc

                    if rLoopCntTotal == 1:
                        final = process_one_rchunk(0)
                    else:
                        final = cache[cacheCount - 1]

                    # Write to output. Each A axis is either fixed (single value) or range (slice).
                    a_axis_vals = []
                    li = 0
                    for i in range(n):
                        if types[i] != 'A':
                            continue
                        if i < aBlk:
                            a_axis_vals.append(('fixed', outerLeftAVals[li]))
                            li += 1
                        elif i == aBlk:
                            if aBlk == aSplit:
                                a_axis_vals.append(('range', aOff, aOff + aLen))
                            else:
                                a_axis_vals.append(('fixed', aBlk_val))
                        elif i in middleA_axes:
                            j = middleA_axes.index(i)
                            a_axis_vals.append(('fixed', middleA_vals[j]))
                        elif i == aSplit:
                            a_axis_vals.append(('range', aOff, aOff + aLen))
                        else:  # inner A
                            a_axis_vals.append(('range', 0, sizes[i]))

                    varying = []
                    base_off = 0
                    for k, ai in enumerate(a_axes):
                        spec = a_axis_vals[k]
                        if spec[0] == 'fixed':
                            base_off += spec[1] * a_strides[k]
                        else:  # 'range'
                            lo, hi = spec[1], spec[2]
                            varying.append((k, hi - lo, lo))

                    var_dims = [v[1] for v in varying]
                    total_var = 1
                    for d in var_dims:
                        total_var *= d
                    if total_var != a_bundle_size:
                        issues.append(
                            f"[bundle size] expected {a_bundle_size}, got {total_var} "
                            f"for blockIdx={blockIdx}, aBlk_val={aBlk_val}, "
                            f"aChunk={aChunkIdx}"
                        )
                        return output
                    for flat in range(total_var):
                        vals = unravel(flat, var_dims) if var_dims else []
                        off = base_off
                        for j, v in enumerate(vals):
                            kk = varying[j][0]
                            lo = varying[j][2]
                            off += (v + lo) * a_strides[kk]
                        output[off] = final[flat]

    return output.reshape(out_shape) if out_shape else output


# ─────────────────────────────────────────────────────────────────────────────
# Top-level run + verify
# ─────────────────────────────────────────────────────────────────────────────

def reshape_to_preprocessed(
    X: np.ndarray, shape: Tuple[int, ...], reduce_axes: Tuple[int, ...]
) -> Tuple[np.ndarray, List[int], List[str], List[int]]:
    """
    Reshape X to the preprocessed shape and return the new reduce_axes positions.
    """
    sizes, types = preprocess_pattern(shape, reduce_axes)
    if not sizes:
        return X, [], [], []

    # Mapping: build the post-preprocessing axis layout from the original by:
    #   1. drop size-1 axes (preserves order of remaining)
    #   2. fuse consecutive same-type (multiply sizes)
    #   3. if first is R, prepend size=1 A
    # Do the same fold on X:
    types_orig = ['R' if i in reduce_axes else 'A' for i in range(len(shape))]
    # Step 1: drop size-1 axes
    kept_axes = [i for i in range(len(shape)) if shape[i] != 1]
    if kept_axes:
        X1 = np.squeeze(X, axis=tuple(i for i in range(len(shape)) if shape[i] == 1))
    else:
        X1 = X
    types1 = [types_orig[i] for i in kept_axes]
    shape1 = [shape[i] for i in kept_axes]

    if not shape1 or 'R' not in types1:
        return X1, shape1, types1, [i for i, t in enumerate(types1) if t == 'R']

    # Step 2: fuse consecutive same-type — combine adjacent dims via reshape
    fused_shape, fused_types = [shape1[0]], [types1[0]]
    fuse_groups = [[0]]  # which orig-after-drop axes belong to which fused group
    for i, t in enumerate(types1[1:], start=1):
        if t == fused_types[-1]:
            fused_shape[-1] *= shape1[i]
            fuse_groups[-1].append(i)
        else:
            fused_shape.append(shape1[i])
            fused_types.append(t)
            fuse_groups.append([i])
    X2 = X1.reshape(fused_shape)

    # Step 3: pad leading 1 if first is R
    if fused_types[0] == 'R':
        X3 = X2[np.newaxis, ...]
        final_shape = [1] + fused_shape
        final_types = ['A'] + fused_types
    else:
        X3 = X2
        final_shape = fused_shape
        final_types = fused_types

    final_reduce_axes = [i for i, t in enumerate(final_types) if t == 'R']
    return X3, final_shape, final_types, final_reduce_axes


def run_case(
    shape: Tuple[int, ...],
    reduce_axes: Tuple[int, ...],
    dtype: str = 'fp32',
    seed: int = 0,
) -> dict:
    """Run one test case. Returns dict with pass/fail + diagnostics."""
    rng = np.random.default_rng(seed)
    np_dt = NUMPY_DTYPE[dtype]
    X_orig = rng.standard_normal(shape).astype(np_dt)

    issues: List[str] = []
    td = do_tiling(shape, reduce_axes, dtype)

    result = {
        'shape': shape,
        'reduce_axes': reduce_axes,
        'dtype': dtype,
        'tiling': td,
        'issues': issues,
        'passed': False,
        'reason': '',
    }
    if td is None:
        result['reason'] = 'tiling returned None (no feasible / out of range)'
        return result

    # Reshape X to preprocessed shape
    X_pp, sh_pp, ty_pp, _ = reshape_to_preprocessed(X_orig, shape, reduce_axes)
    if not sh_pp or 'R' not in ty_pp:
        result['reason'] = 'no R axis after preprocessing (operator not applicable)'
        return result

    # Verify preprocess shape matches tiling
    if sh_pp != td.axisShape or ty_pp != td.axisType:
        issues.append(
            f"[preprocess] shape/type mismatch: tiling={td.axisShape}/{td.axisType}, "
            f"reshape={sh_pp}/{ty_pp}"
        )

    sim_out = sim_kernel(X_pp, td, issues)
    ref = X_orig.astype(np.float32).sum(axis=reduce_axes)
    # Squeeze size-1 in ref if needed to match sim_out shape
    # Map: A axes in original (non-reduce) → A axes in preprocessed (drop size-1)
    # Original A axes order is preserved; size-1 A axes are dropped.
    a_axes_orig = [i for i in range(len(shape)) if i not in reduce_axes]
    a_sizes_orig = [shape[i] for i in a_axes_orig]
    a_sizes_kept = [s for s in a_sizes_orig if s != 1]
    ref_kept = ref.reshape(a_sizes_kept) if a_sizes_kept else ref

    # sim_out shape: A axes of preprocessed (including the prepended 1 if any)
    # so we squeeze sim_out to a_sizes_kept
    sim_out_kept = sim_out.reshape(a_sizes_kept) if a_sizes_kept else sim_out

    # tolerance
    tol = 1e-3 if dtype == 'fp32' else 1e-1
    diff = np.abs(sim_out_kept.astype(np.float32) - ref_kept.astype(np.float32))
    max_diff = float(diff.max()) if diff.size else 0.0
    rel = max_diff / max(1e-6, float(np.abs(ref_kept).max()) if ref_kept.size else 1.0)

    result['max_diff'] = max_diff
    result['rel_diff'] = rel
    result['passed'] = rel < tol
    if not result['passed']:
        result['reason'] = f'reduce_sum mismatch: max_diff={max_diff}, rel_diff={rel}'
    return result


if __name__ == '__main__':
    # Quick smoke test
    r = run_case((4, 5, 6), (0, 2), dtype='fp32', seed=42)
    print(f"smoke: passed={r['passed']}, max_diff={r.get('max_diff')}, issues={r['issues']}")
    if r.get('tiling'):
        td = r['tiling']
        print(
            f"  axisShape={td.axisShape}, types={td.axisType}, isTailR={td.isTailR}, "
            f"aBlk={td.aBlkSplitAxisIdx}({td.aBlkFactor}), "
            f"aSplit={td.aSplitAxisIdx}({td.aUbFactor}/{td.aUbFactorAlign}, "
            f"inner={td.innerAProd}/{td.innerAProdAlign}), "
            f"rSplit={td.rSplitAxisIdx}({td.rUbFactor}, "
            f"inner={td.innerRProd}/{td.innerRProdAlign}), "
            f"rLoop={td.rLoopCntTotal}, cores={td.usedCoreNum}"
        )
