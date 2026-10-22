# -*- coding: utf-8 -*-
"""
WeightQuantBatchMatmulV2 -- ascend950(arch35/9201) 自适应滑窗(ASW) tiling + kernel 的 numpy 仿真.

对应源码:
  op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_general_tiling.{h,cpp}
  op_host/op_tiling/arch35/weight_quant_batch_matmul_v2_adaptive_sliding_window_mix_tiling.{h,cpp}
  op_kernel/arch35/asw/weight_quant_batch_matmul_v2_adaptive_sliding_window_general.h
  op_kernel/arch35/asw/weight_quant_batch_matmul_v2_9201_asw_block.h
  matmul/common/op_kernel/arch35/weight_quant_batch_matmul_cube_compute_tools.h

计算公式(quant=NONE 场景):
    y = x @ ((weight + antiquant_offset) * antiquant_scale) + bias

覆盖范围:
  - tiling: ASW General(per_channel/per_tensor) + ASW Mix(per_group, int8/int4 且 !transB)
    - 基本块求解(baseM/baseN/baseK/stepK/depth/dbL0c), 滑窗窗口划分(mainRow/totalWinCnt),
      尾块重切(mTailTile/nTailTile), evadeDuplicateBlock(m<=128 且块数>aic 时末轮 baseN 重切),
      enablePreAlloc 启发式
  - kernel: WeightQuantBmmAswBlock 的块索引映射(蛇形遍历), 每轮 singleCoreM/N 与尾块分片,
    CalcGMOffset; AIV 通路(weight GM->UB, scale/offset GM->UB, 反量化 VF, UB->L1),
    AIC 通路(A nd2nz GM->L1, L1->L0A/L0B pingpong, MMAD fp32 累加 + bias BT, FixL0CToDst 输出);
    UB/L1/L0 的 ping/pong 划分与偏移公式, HardEvent/CrossCore 同步点
限制: x fp16/bf16; weight int8(ND/NZ)/int4(ND); scale dtype = x dtype; quant 为 NONE;
      per_group 仅支持 !transB(int8/int4); u64 scale 的 fixpipe 反量化路径不在本参考内;
      int4 只影响 UB 大小折算, 数值按逻辑值处理.

用法:
    python3 weight_quant_batch_matmul_v2_asw.py
    import weight_quant_batch_matmul_v2_asw as asw
    y, tiling, y_mask = asw.run(x, weight, scale, offset=o, bias=b, anti_type="per_channel",
                                group_size=0, trans_b=False, weight_format="ND", aic_num=24)
"""

import sys
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# ============================================================
# 常量: 与 op_kernel/arch35 及 tiling 头文件保持一致
# ============================================================
CUBE_BLOCK = 16                 # mmad 基本分形
ONE_BLK_SIZE = 32               # 32B
L1_ALIGN_SIZE = 32
L1_BUFFER_SIZE = 512 * 1024
L0A_BUFFER_SIZE = 64 * 1024
L0B_BUFFER_SIZE = 64 * 1024
L0C_BUFFER_SIZE = 256 * 1024
HALF_L0AB_SIZE = 32768          # L0A/L0B 一半空间
DATA_SIZE_L0C = 4               # sizeof(float)
MAX_PERF_STEPKB = 4
DB_SIZE = 2
SLIDING_WINDOW_SHORTER_EDGE = 4
SLIDING_WINDOW_LONGER_EDGE = 16
BASIC_BLOCK_SIZE_128 = 128
BASIC_BLOCK_SIZE_256 = 256
BASIC_BLOCK_SIZE_512 = 512
MIN_BASIC_BLOCK_N_GENERAL = 32
MIN_BASIC_BLOCK_N_MIX = 80
BASE_N_ALIGN_FOR_PERGROUP = 64
MAX_BASE_MN_SIZE = 32768
UB_QUADRUPLE_LOWER_THRESHOLD = 4096
CUBE_BOUND_BASE_K = 64
BYTE_BITS = 8
WINDOW_LEN = 4                  # 9201_asw_block.h 的窗口 M 边长(基本块个数)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def ceil_align(a: int, b: int) -> int:
    return ceil_div(a, b) * b


def floor_align(a: int, b: int) -> int:
    return (a // b) * b


def is_4bit(dtype: str) -> bool:
    return dtype in ("int4", "fp4_e2m1", "fp4_e1m2", "hif4")


def dtype_bits(dtype: str) -> int:
    return 4 if is_4bit(dtype) else {"fp16": 16, "bf16": 16, "int8": 8, "fp8_e4m3": 8,
                                     "hif8": 8, "fp32": 32}[dtype]


def dtype_size(dtype: str) -> int:
    return dtype_bits(dtype) // 8


def shape_with_dtype(shape_size: int, dtype: str) -> int:
    """GetShapeWithDataType: 4bit 时元素数=字节数*2, 否则=字节数/sizeof."""
    return shape_size * 2 if is_4bit(dtype) else shape_size // dtype_size(dtype)


# ============================================================
# 数据类型转换: 镜像 VF 的 Cast 链
#  fp16: 直接转 fp16
#  bf16: 先 Cast 到 fp16, 再 CAST_RINT 到 bf16(RNE 截断 8bit 尾数)
# ============================================================
def to_bf16(f32: np.ndarray) -> np.ndarray:
    a = f32.astype(np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    lsb = (u >> 16) & np.uint64(1)
    u = (u + np.uint64(0x7FFF) + lsb) & np.uint64(0xFFFF0000)
    return u.astype(np.uint32).view(np.float32)


def cast_x(arr: np.ndarray, x_dtype: str) -> np.ndarray:
    if x_dtype == "fp16":
        return arr.astype(np.float16)
    if x_dtype == "fp32":
        return arr.astype(np.float32)
    return to_bf16(arr.astype(np.float16))   # fp16 -> bf16 (FP16_TO_BF16_TRAIT, CAST_RINT)


def cast_f32(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float32)


# ============================================================
# tiling 数据结构: AdaptiveSlidingWindow / BasicTiling
# ============================================================
@dataclass
class ASWTiling:
    M: int
    N: int
    K: int
    baseM: int = 0
    baseN: int = 0
    baseK: int = 0
    stepM: int = 1
    stepN: int = 1
    stepKa: int = 1
    stepKb: int = 1
    depthA1: int = 1
    depthB1: int = 1
    dbL0c: int = 1
    usedCoreNum: int = 1
    mTailTile: int = 1
    nTailTile: int = 1
    mainTileNum: int = 1
    lastRoundBaseN: int = 16
    lastRoundBaseNTail: int = 0
    evadeDuplicateBlock: bool = False
    useTailWinLogic: bool = True
    enablePreAlloc: bool = True
    groupSize: int = 0
    # 派生信息
    mBlockCnt: int = 0
    nBlockCnt: int = 0
    totalBlockCnt: int = 0
    mTail: int = 0
    nTail: int = 0
    singleWinM: int = 0
    singleWinN: int = 0
    totalWinCnt: int = 0
    mainRow: int = 0
    tailWinBlockCnt: int = 0
    kBlockSize: int = 0
    totalKBlocks: int = 0
    singleCoreM: int = 0
    singleCoreN: int = 0
    singleCoreK: int = 0

    def __repr__(self) -> str:
        return (f"M{self.M} N{self.N} K{self.K} base[{self.baseM},{self.baseN},{self.baseK}] "
                f"stepK{self.stepKa} mb{self.mBlockCnt} nb{self.nBlockCnt} tb{self.totalBlockCnt} "
                f"win{self.totalWinCnt} tail({self.mTailTile}x{self.nTailTile}) tailWin{self.tailWinBlockCnt} "
                f"evade{self.evadeDuplicateBlock} dbL0c{self.dbL0c} pre{self.enablePreAlloc} "
                f"cores{self.usedCoreNum}")


# ============================================================
# Host tiling: ASW General(per_channel / per_tensor)
# ============================================================
def calc_base_n_general(m: int, n: int, m_block_cnt: int, a_dtype: str, aic_num: int,
                        trans_b: bool) -> int:
    """CalculateBaseN: transB 时按核数与带宽求 baseN; 否则固定 128(仅作内轴分配)."""
    if not trans_b:
        return BASIC_BLOCK_SIZE_128
    base_n_align = CUBE_BLOCK
    base_n_max = min(BASIC_BLOCK_SIZE_256 - base_n_align,
                     ceil_align(L0B_BUFFER_SIZE // (DB_SIZE * dtype_size(a_dtype) * BASIC_BLOCK_SIZE_128),
                                CUBE_BLOCK))
    edge_len_m = SLIDING_WINDOW_LONGER_EDGE if m > n else SLIDING_WINDOW_SHORTER_EDGE
    base_n = max(MIN_BASIC_BLOCK_N_GENERAL, ceil_div(n, aic_num // min(m_block_cnt, edge_len_m)))
    base_n = min(n, base_n)
    if base_n > base_n_max:
        if base_n % base_n_max < base_n_max // 2:
            base_n = base_n // ceil_div(base_n, base_n_max)
        else:
            base_n = base_n_max
    return ceil_align(base_n, base_n_align)


def calc_step_ks_general(ad: ASWTiling, a_dtype: str, b_dtype: str, scale_dtype: str,
                         has_bias: bool, ub_size: int, l1_size: int) -> ASWTiling:
    """CalStepKs: stepK 从 2 开始以 2 步进, 受 UB 与 L1 空间约束."""
    step_k = 2
    for cand in range(2, MAX_PERF_STEPKB + 1, 2):
        weight_in = ad.baseN * ad.baseK * cand * dtype_bits(b_dtype) // BYTE_BITS
        weight_out = (ad.baseN + 1) * ad.baseK * cand * dtype_bits(a_dtype) // BYTE_BITS
        scale_size = ad.baseN * dtype_bits(scale_dtype) // BYTE_BITS
        ub_need = (weight_in + weight_out + scale_size) * DB_SIZE
        l1_need = (ad.baseM + ad.baseN) * ad.baseK * cand * DB_SIZE * dtype_bits(a_dtype) // BYTE_BITS
        if has_bias:
            l1_need += ad.baseN * DB_SIZE * dtype_bits(a_dtype) // BYTE_BITS
        if ub_need <= ub_size and l1_need <= l1_size:
            step_k = cand
    ad.stepKa = step_k
    ad.stepKb = step_k
    ad.depthA1 = step_k * DB_SIZE
    ad.depthB1 = step_k * DB_SIZE
    return ad


def close_pre_alloc_cond(ad: ASWTiling, a_dtype: str, b_dtype: str) -> bool:
    """ClosePreAllocCond 启发式: AL1+BL1 大且 k 大时关 prealloc, 仅一轮且重切时开启."""
    base_k = min(ad.baseK, ad.K)
    actual_m = min(ad.M, ad.baseM)
    actual_n = min(ad.N, ad.baseN)
    a_l1 = actual_m * base_k * ad.stepKa * dtype_size(a_dtype)
    b_l1 = actual_n * base_k * ad.stepKa * dtype_bits(b_dtype) // BYTE_BITS
    cond = a_l1 + b_l1 >= 128 * 1024 and ad.K > 1024
    cond = cond and not (ad.totalWinCnt == 1 and ad.mTailTile * ad.nTailTile > 1)
    return cond


def invalid_nz_tail_split_general(ad: ASWTiling, split_cnt: int, is_pre_split: bool,
                                  b_dtype: str, trans_b: bool, has_bias: bool,
                                  weight_format: str) -> bool:
    """IsInValidWeighNzTailSplit(general): 非 NZ 权重一律合法; NZ 需保持对齐."""
    if split_cnt == 0:
        return False
    if weight_format != "NZ" or ((is_pre_split and ad.mTail >= ad.nTail) or
                                 (not is_pre_split and ad.mTail < ad.nTail)):
        return False
    tail_n = ad.baseN // split_cnt
    base_n_align = CUBE_BLOCK if trans_b else shape_with_dtype(L1_ALIGN_SIZE, b_dtype)
    if tail_n % base_n_align != 0:
        return True
    if has_bias:                                       # fixpipe 搬 UB: 内轴需 32B(float) 对齐
        if ad.nTail % split_cnt != 0:
            return True
        if (ad.nTail // split_cnt) % 8 != 0:
            return True
    return False


def calc_tail_basic_block_general(ad: ASWTiling, aic_num: int, b_dtype: str, trans_b: bool,
                                  has_bias: bool, weight_format: str) -> ASWTiling:
    """CalcTailBasicBlock(general): 尾窗口剩余块 >0 时, 在 M/N 方向重切尾块填满核."""
    if ad.tailWinBlockCnt == 0:
        return ad
    m_tile, n_tile = 1, 1
    pre_split, sec_split = 1, 1
    while (pre_split + 1) * sec_split * ad.tailWinBlockCnt <= aic_num:
        pre_split += 1
        if not invalid_nz_tail_split_general(ad, pre_split, True, b_dtype, trans_b, has_bias,
                                             weight_format):
            m_tile = pre_split
        if pre_split * (sec_split + 1) * ad.tailWinBlockCnt <= aic_num:
            sec_split += 1
            if not invalid_nz_tail_split_general(ad, sec_split, False, b_dtype, trans_b, has_bias,
                                                 weight_format):
                n_tile = sec_split
    ad.mTailTile, ad.nTailTile = m_tile, n_tile
    return ad


def do_tiling_general(m: int, n: int, k: int, aic_num: int, a_dtype: str, b_dtype: str,
                      scale_dtype: str, has_bias: bool, trans_b: bool, weight_format: str,
                      ub_size: int, l0c_size: int, l1_size: int) -> ASWTiling:
    """ASW General tiling 主流程(CalcBasicBlock -> AnalyseSlidingWinInfo -> CalL1Tiling)."""
    ad = ASWTiling(M=m, N=n, K=k)
    # ---- CalcBasicBlock ----
    base_m = min(m, BASIC_BLOCK_SIZE_128)
    m_block_cnt = ceil_div(m, base_m)
    base_m = ceil_div(m, m_block_cnt)
    base_m = ceil_align(base_m, CUBE_BLOCK)
    ad.baseM = base_m
    ad.baseN = calc_base_n_general(m, n, m_block_cnt, a_dtype, aic_num, trans_b)
    if trans_b:
        ad.baseK = BASIC_BLOCK_SIZE_128
    else:
        ad.baseK = min(ceil_align(k, CUBE_BLOCK), BASIC_BLOCK_SIZE_128)
    # ---- AnalyseSlidingWinInfo ----
    ad.mBlockCnt = ceil_div(m, ad.baseM)
    ad.nBlockCnt = ceil_div(n, ad.baseN)
    ad.totalBlockCnt = ad.mBlockCnt * ad.nBlockCnt
    ad.mTail = m - (ad.mBlockCnt - 1) * ad.baseM
    ad.nTail = n - (ad.nBlockCnt - 1) * ad.baseN
    ad.totalWinCnt = ceil_div(ad.totalBlockCnt, aic_num)
    if ad.mBlockCnt <= ad.nBlockCnt:
        ad.singleWinM, ad.singleWinN = SLIDING_WINDOW_SHORTER_EDGE, SLIDING_WINDOW_LONGER_EDGE
    else:
        ad.singleWinM, ad.singleWinN = SLIDING_WINDOW_LONGER_EDGE, SLIDING_WINDOW_SHORTER_EDGE
    if ad.mBlockCnt % ad.singleWinM == 0:
        ad.mainRow = ad.mBlockCnt // ad.singleWinM
    else:
        ad.mainRow = 0 if ad.mBlockCnt < ad.singleWinM else ad.mBlockCnt // ad.singleWinM - 1
    ad.tailWinBlockCnt = ad.totalBlockCnt % aic_num
    is_nz_no_trans = weight_format == "NZ" and not trans_b    # NZ 不转置无尾块重切(与代码一致)
    if not is_nz_no_trans:
        ad = calc_tail_basic_block_general(ad, aic_num, b_dtype, trans_b, has_bias, weight_format)
    # ---- CalL1Tiling / CalStepKs ----
    ad.stepM, ad.stepN = 1, 1
    ad.singleCoreM = min(m, ad.baseM)
    ad.singleCoreN = min(n, ad.baseN)
    ad.singleCoreK = k
    ad.dbL0c = DB_SIZE if (ad.baseM * ad.baseN * DATA_SIZE_L0C * DB_SIZE <= l0c_size) else 1
    ad.usedCoreNum = aic_num if (ad.totalWinCnt > 1 or ad.tailWinBlockCnt == 0) else \
        ad.tailWinBlockCnt * ad.mTailTile * ad.nTailTile
    ad = calc_step_ks_general(ad, a_dtype, b_dtype, scale_dtype, has_bias, ub_size, l1_size)
    ad.kBlockSize = ad.stepKa * ad.baseK
    ad.totalKBlocks = ceil_div(k, ad.kBlockSize)
    ad.enablePreAlloc = not close_pre_alloc_cond(ad, a_dtype, b_dtype)
    return ad


# ============================================================
# Host tiling: ASW Mix(per_group, 仅 int8/int4 且 !transB)
# ============================================================
def open_ub_quadruple_cond(base_m: int, base_n: int, base_k: int) -> bool:
    return base_m * base_n >= UB_QUADRUPLE_LOWER_THRESHOLD and base_k <= CUBE_BOUND_BASE_K and \
        base_n <= BASIC_BLOCK_SIZE_256


def check_buffer_size_pergroup(base_m: int, base_n: int, base_k: int, a_dtype: str, b_dtype: str,
                               has_bias: bool, bias_dtype: str, ub_size: int) -> bool:
    """CheckBufferSize(mix): L0A/L0B 半区与 UB 空间约束."""
    ub_quad = open_ub_quadruple_cond(base_m, base_n, base_k)
    if base_m * base_k * dtype_bits(a_dtype) // BYTE_BITS > HALF_L0AB_SIZE:
        return False
    if base_n * base_k * dtype_bits(b_dtype) // BYTE_BITS > HALF_L0AB_SIZE:
        return False
    if ub_quad:
        # 16: 4 bank * sizeof(float); 2: db 两份; 2*baseM*baseN: outBuf(sizeof(yType))
        return 16 * base_m * base_n * 2 + 2 * base_m * base_n <= ub_size
    ub_need = 16 * base_m * base_n + 16 * base_n + 2 * base_m * base_n
    if has_bias:
        ub_need += dtype_bits(bias_dtype) // BYTE_BITS * base_n
    return ub_need <= ub_size


def mte2_cost_pergroup(base_m: int, base_n: int, base_k: int, m: int, n: int, m_dim: int,
                       n_dim: int, single_m: int, single_n: int, a_dtype: str, b_dtype: str,
                       aic_num: int) -> float:
    """GetMte2Cost(mix): MTE2 数据量 / 带宽利用率, 鼓励 4buffer 与多核解."""
    ub_quad = open_ub_quadruple_cond(base_m, base_n, base_k)
    ratio = 1.0 if not ub_quad else (0.75 if m > 128 else 0.9)
    l2_hbm = 1.8
    cost = m * (n_dim * ceil_div(single_n, base_n) - 1) * dtype_bits(a_dtype) + \
        m * dtype_bits(a_dtype) * l2_hbm + \
        n * (m_dim * ceil_div(single_m, base_m) - 1) * dtype_bits(b_dtype) + \
        n * dtype_bits(b_dtype) * l2_hbm
    util = (m_dim * n_dim) / aic_num
    return cost / BYTE_BITS / util * ratio


def calc_basic_block_pergroup(m: int, n: int, aic_num: int, a_dtype: str, b_dtype: str,
                              has_bias: bool, bias_dtype: str, group_size: int,
                              ub_size: int) -> Tuple[int, int, int]:
    """CalculateBasicBlockForPergroup: 枚举 (mDim,nDim,baseM,baseN), 按 mte2Cost 排序取最优."""
    best = []
    for m_dim in range(min(ceil_div(m, CUBE_BLOCK), aic_num), 0, -1):
        for n_dim in range(min(ceil_div(n, CUBE_BLOCK), aic_num // m_dim), 0, -1):
            if best and m_dim * n_dim < int(0.8 * aic_num):   # 有解后剪枝低核利用解
                continue
            single_m = ceil_align(ceil_div(m, m_dim), CUBE_BLOCK)
            single_n = ceil_align(ceil_div(n, n_dim), BASE_N_ALIGN_FOR_PERGROUP)
            if ceil_div(m, single_m) != m_dim or ceil_div(n, single_n) != n_dim:
                continue
            base_k = min(BASIC_BLOCK_SIZE_128, group_size)
            for base_m in range(CUBE_BLOCK, single_m + 1, CUBE_BLOCK):
                base_n_max = min(BASIC_BLOCK_SIZE_512,
                                 ceil_align(MAX_BASE_MN_SIZE // base_m, BASE_N_ALIGN_FOR_PERGROUP))
                base_n_max = min(base_n_max, single_n)
                for base_n in range(base_n_max, BASE_N_ALIGN_FOR_PERGROUP - 1, -BASE_N_ALIGN_FOR_PERGROUP):
                    if base_n * base_m > MAX_BASE_MN_SIZE or base_m > BASIC_BLOCK_SIZE_128:
                        continue
                    if not check_buffer_size_pergroup(base_m, base_n, base_k, a_dtype, b_dtype,
                                                      has_bias, bias_dtype, ub_size):
                        continue
                    cost = mte2_cost_pergroup(base_m, base_n, base_k, m, n, m_dim, n_dim,
                                              single_m, single_n, a_dtype, b_dtype, aic_num)
                    best.append((cost, m % base_m == 0, n % base_n == 0, base_n, base_m, base_k))
    if not best:
        # 搜索无解: useTailWinLogic=False, 退化为 CalculateBaseNForPergroup
        base_k = min(BASIC_BLOCK_SIZE_128, group_size)
        base_n_max = min(ceil_align(n, BASE_N_ALIGN_FOR_PERGROUP), BASIC_BLOCK_SIZE_512)
        base_n = BASE_N_ALIGN_FOR_PERGROUP
        for cand in range(base_n_max, 0, -BASE_N_ALIGN_FOR_PERGROUP):
            if check_buffer_size_pergroup(CUBE_BLOCK, cand, base_k, a_dtype, b_dtype,
                                          has_bias, bias_dtype, ub_size):
                base_n = cand
                break
        return CUBE_BLOCK, base_n, base_k
    # operator<: cost 小者优先; 其次 m/n 可整除; 再其次 baseN/baseM 大
    best.sort(key=lambda t: (t[0], not t[1], not t[2], -t[3], -t[4]))
    _, _, _, base_n, base_m, base_k = best[0]
    return int(base_m), int(base_n), int(base_k)


def check_anti_quant_scale(base_n: int, db_l0c: int) -> bool:
    """CheckAntiQuantScale: db=1 时 baseN<=512, db=2 时 <=256."""
    return base_n <= (BASIC_BLOCK_SIZE_256 if db_l0c == 2 else BASIC_BLOCK_SIZE_512)


def do_tiling_mix(m: int, n: int, k: int, aic_num: int, a_dtype: str, b_dtype: str,
                  has_bias: bool, bias_dtype: str, group_size: int,
                  ub_size: int, l0c_size: int) -> ASWTiling:
    """ASW Mix tiling: 仅 per_group(int8/int4, !transB)."""
    ad = ASWTiling(M=m, N=n, K=k, groupSize=group_size)
    base_m, base_n, base_k = calc_basic_block_pergroup(m, n, aic_num, a_dtype, b_dtype,
                                                       has_bias, bias_dtype, group_size, ub_size)
    ad.baseM, ad.baseN, ad.baseK = base_m, base_n, base_k
    ad.mBlockCnt = ceil_div(m, ad.baseM)
    ad.nBlockCnt = ceil_div(n, ad.baseN)
    ad.totalBlockCnt = ad.mBlockCnt * ad.nBlockCnt
    ad.mTail = m - (ad.mBlockCnt - 1) * ad.baseM
    ad.nTail = n - (ad.nBlockCnt - 1) * ad.baseN
    ad.totalWinCnt = ceil_div(ad.totalBlockCnt, aic_num)
    if ad.mBlockCnt <= ad.nBlockCnt:
        ad.singleWinM, ad.singleWinN = SLIDING_WINDOW_SHORTER_EDGE, SLIDING_WINDOW_LONGER_EDGE
    else:
        ad.singleWinM, ad.singleWinN = SLIDING_WINDOW_LONGER_EDGE, SLIDING_WINDOW_SHORTER_EDGE
    ad.mainRow = ad.mBlockCnt // ad.singleWinM if ad.mBlockCnt % ad.singleWinM == 0 else \
        (0 if ad.mBlockCnt < ad.singleWinM else ad.mBlockCnt // ad.singleWinM - 1)
    ad.tailWinBlockCnt = ad.totalBlockCnt % aic_num
    # per_group 无尾块重切(C++ CalcTailBasicBlock 对 per-group 直接 return)
    # ---- CalL1Tiling ----
    ad.baseK = min(ad.baseK, k)
    ad.stepM, ad.stepN = 1, 1
    ad.stepKa, ad.stepKb = MAX_PERF_STEPKB, MAX_PERF_STEPKB
    ad.depthA1 = ad.stepKa * DB_SIZE
    ad.depthB1 = ad.stepKb * DB_SIZE
    ad.singleCoreM = min(m, ad.baseM)
    ad.singleCoreN = min(n, ad.baseN)
    ad.singleCoreK = k
    ad.dbL0c = DB_SIZE if (ad.baseM * ad.baseN * DATA_SIZE_L0C * DB_SIZE <= l0c_size and
                           check_anti_quant_scale(ad.baseN, DB_SIZE)) else 1
    ad.usedCoreNum = aic_num if (ad.totalWinCnt > 1 or ad.tailWinBlockCnt == 0) else \
        ad.tailWinBlockCnt * ad.mTailTile * ad.nTailTile
    ad.kBlockSize = ad.stepKa * ad.baseK
    ad.totalKBlocks = ceil_div(k, ad.kBlockSize)
    ad.enablePreAlloc = not close_pre_alloc_cond(ad, a_dtype, b_dtype)
    return ad


# ============================================================
# 权重 GM 存储: NZ 分形布局 (n 分形为外轴, k 分形次之, 内部 (16k, 16n))
# ============================================================
def nd_k_n_to_nz(w_nd: np.ndarray) -> np.ndarray:
    k, n = w_nd.shape
    k1, n1 = ceil_div(k, 16), ceil_div(n, 16)
    w_pad = np.zeros((k1 * 16, n1 * 16), dtype=w_nd.dtype)   # 尾分形补零
    w_pad[:k, :n] = w_nd
    w = np.zeros((k1 * n1, 16, 16), dtype=w_nd.dtype)
    for j in range(n1):                       # 与 kernel 的 offsetN * CeilAlign(K,16) 一致: n 分形在外
        for i in range(k1):
            w[j * k1 + i] = w_pad[i * 16:i * 16 + 16, j * 16:j * 16 + 16]
    return w


def read_weight_tile(w_gm: np.ndarray, k_total: int, n_off: int, k_off: int, n_ub: int,
                     k_ub: int, trans_b: bool, weight_format: str) -> np.ndarray:
    """CopyWeightGm2UB 的等价 tile 提取(blockCount/blockLen/stride -> 切片)."""
    if trans_b:
        return w_gm[n_off:n_off + n_ub, k_off:k_off + k_ub]      # GM (n, k)
    if weight_format != "NZ":
        return w_gm[k_off:k_off + k_ub, n_off:n_off + n_ub]      # GM (k, n)
    k1 = ceil_div(k_total, 16)
    j0 = n_off // 16
    kr = ceil_div(k_ub, 16)
    tile = np.zeros((k_ub, n_ub), dtype=w_gm.dtype)
    for j in range(ceil_div(n_ub, 16)):
        seg = w_gm[(j0 + j) * k1 + k_off // 16: (j0 + j) * k1 + k_off // 16 + kr]   # (kr, 16k, 16n)
        col_end = min((j + 1) * 16, n_ub)
        tile[:, j * 16:col_end] = seg.reshape(kr * 16, 16)[:k_ub, :col_end - j * 16]
    return tile


# ============================================================
# 同步件: 镜像 HardEvent(MTE_SYNC_DB_FLAG_IDS_1={4,5}) 与 CrossCore SYNC_MODE4
# 单核串行仿真下只记录流水顺序(InitEventIds 预置首拍), 不影响数值
# ============================================================
class SyncFlags:
    def __init__(self):
        self.trace = []

    def set(self, eid: int, tag: str = "") -> None:
        self.trace.append(f"SET {eid} {tag}")

    def wait(self, eid: int, tag: str = "") -> None:
        self.trace.append(f"WAIT {eid} {tag}")


# ============================================================
# device 仿真: WeightQuantBmmAswBlock + ASW General Kernel
# ============================================================
class WqbmmAswBlockSim:
    """镜像 weight_quant_batch_matmul_v2_9201_asw_block.h 的块索引与偏移计算."""

    def __init__(self, t: ASWTiling, trans_b: bool):
        self.t = t
        self.trans_b = trans_b
        self.m_core_num = min(WINDOW_LEN, t.mBlockCnt)
        # evade 时 nCnt 按 lastRoundBaseN 重算; tiling 保证该分支 m<=128 -> mCnt==1
        if t.evadeDuplicateBlock:
            self.n_cnt = ceil_div(t.N - t.baseN * t.mainTileNum, t.lastRoundBaseN) + t.mainTileNum
        else:
            self.n_cnt = t.nBlockCnt
        self.m_cnt = t.mBlockCnt
        self.total_cnt = self.m_cnt * self.n_cnt
        self.main_row = self.m_cnt // self.m_core_num - 1
        self.m_tail_core_num = self.m_cnt - self.m_core_num * self.main_row
        self.m_base_tail = t.M - (self.m_cnt - 1) * t.baseM
        self.n_base_tail = t.N - (t.nBlockCnt - 1) * t.baseN
        self.round = ceil_div(self.total_cnt, t.usedCoreNum)
        self.total_tail_tile = t.mTailTile * t.nTailTile

    # ---- UpdateBasicIndex: 块索引 -> (mIndex, nIndex), 奇数行 n 反向(蛇形) ----
    def update_basic_index(self, core_idx: int, round_idx: int) -> Tuple[int, int, int]:
        t = self.t
        new_block = core_idx // self.total_tail_tile if round_idx == self.round - 1 else core_idx
        index = new_block + round_idx * t.usedCoreNum
        row = index // self.n_cnt // self.m_core_num
        if row < self.main_row:
            m_index = row * self.m_core_num + index % self.m_core_num
            n_index = (index // self.m_core_num) % self.n_cnt
        else:
            row = self.main_row
            tail_idx = index - self.main_row * self.m_core_num * self.n_cnt
            m_index = self.main_row * self.m_core_num + tail_idx % self.m_tail_core_num
            n_index = (tail_idx // self.m_tail_core_num) % self.n_cnt
        if row & 1:
            n_index = self.n_cnt - 1 - n_index
        return int(index), int(m_index), int(n_index)

    # ---- UpdateBlockParams: singleCoreM/N 与尾轮 M/N 分片偏移 ----
    def update_block_params(self, core_idx: int, round_idx: int, m_index: int,
                            n_index: int) -> Tuple[int, int, int, int]:
        t = self.t
        single_m = t.baseM if m_index != self.m_cnt - 1 else self.m_base_tail
        if t.evadeDuplicateBlock:
            if n_index < t.mainTileNum:
                single_n = t.baseN
            elif n_index < self.n_cnt - 1:
                single_n = t.lastRoundBaseN
            else:
                single_n = t.lastRoundBaseNTail
        else:
            single_n = t.baseN if n_index != t.nBlockCnt - 1 else self.n_base_tail
        m_split = n_split = 0
        if (t.mTailTile, t.nTailTile) != (1, 1) and round_idx == self.round - 1:
            sm = ceil_div(single_m, t.mTailTile)
            sn = ceil_div(single_n, t.nTailTile)
            m_si = (core_idx % self.total_tail_tile) % t.mTailTile
            n_si = (core_idx % self.total_tail_tile) // t.mTailTile
            m_split = m_si * sm
            n_split = n_si * sn
            if m_split >= single_m or n_split >= single_n:
                return 0, 0, 0, 0
            single_m = single_m - sm * m_si if m_split + sm > single_m else sm
            single_n = single_n - sn * n_si if n_split + sn > single_n else sn
        return int(single_m), int(single_n), int(m_split), int(n_split)

    # ---- CalcGMOffset ----
    def calc_gm_offset(self, m_index: int, n_index: int, m_split: int, n_split: int) -> dict:
        t = self.t
        off_m = m_index * t.baseM + m_split
        if t.evadeDuplicateBlock:
            if n_index < t.mainTileNum:
                off_n = n_index * t.baseN
            else:
                off_n = t.mainTileNum * t.baseN + (n_index - t.mainTileNum) * t.lastRoundBaseN
        else:
            off_n = n_index * t.baseN + n_split
        return {
            "m": off_m, "n": off_n,
            "a": off_m * t.K,                       # aTrans=false: aOffset = mOffset * Ka
            "b": off_n * t.K if self.trans_b else off_n,
            "c": off_m * t.N + off_n,
            "scale": off_n,
            "bias": off_n,
        }


class WqbmmAswKernelSim:
    """镜像 adaptive_sliding_window_general.h 的单核执行流程."""

    def __init__(self, t: ASWTiling, x_gm: np.ndarray, w_gm: np.ndarray, s_gm: np.ndarray,
                 o_gm: Optional[np.ndarray], bias_gm: Optional[np.ndarray], y_gm: np.ndarray,
                 y_mask: np.ndarray, x_dtype: str, b_dtype: str, bias_dtype: str,
                 anti_type: str, has_offset: bool, has_bias: bool, trans_b: bool,
                 weight_format: str, core_idx: int):
        self.t = t
        self.x, self.w, self.s, self.o = x_gm, w_gm, s_gm, o_gm
        self.bias, self.y, self.y_mask = bias_gm, y_gm, y_mask
        self.x_dtype, self.b_dtype, self.bias_dtype = x_dtype, b_dtype, bias_dtype
        self.anti, self.has_offset, self.has_bias = anti_type, has_offset, has_bias
        self.trans_b, self.w_format = trans_b, weight_format
        self.core_idx = core_idx
        self.block = WqbmmAswBlockSim(t, trans_b)
        # ---- InitUbBuffs 的尺寸(镜像 UB 划分) ----
        self.n_pad_row = 0 if anti_type == "per_group" else 1   # 非 group 场景 UB 解 bank 多留一行
        self.ub_out_rows = t.baseN * t.stepN
        if anti_type == "per_group":
            self.ub_scale_elems = t.stepN * t.baseN * ceil_div(t.baseK * t.stepKb, t.groupSize)
        else:
            self.ub_scale_elems = t.stepN * t.baseN if anti_type == "per_channel" else 0
        self.ub_in_elems = t.baseN * t.stepN * t.baseK * t.stepKb
        if is_4bit(b_dtype):
            self.ub_in_elems >>= 1
        self.k_block = t.kBlockSize
        self.l1_db = 0      # L1/UB pingpong (kOut 粒度)
        self.round_db = 0   # L0C/BT pingpong (轮次粒度)
        self.l0_db = 0      # L0A/L0B pingpong (kInner 粒度)
        # UB ping/pong 各两份
        self.ub_out = np.zeros((DB_SIZE, self.ub_out_rows + self.n_pad_row, self.k_block),
                               dtype=np.float32)
        self.ub_scale = np.zeros((DB_SIZE, max(self.ub_scale_elems, 1)), dtype=np.float32)
        self.ub_offset = np.zeros((DB_SIZE, max(self.ub_scale_elems, 1)), dtype=np.float32)
        # L1 ping/pong(A/B), L0 两半, L0C 两半(fp32)
        self.a_l1 = [cast_x(np.zeros((t.baseM * t.stepM, self.k_block), dtype=np.float32), x_dtype)
                     for _ in range(DB_SIZE)]
        self.b_l1 = [cast_x(np.zeros((self.ub_out_rows, self.k_block), dtype=np.float32), x_dtype)
                     for _ in range(DB_SIZE)]
        self.a_l0 = [cast_x(np.zeros((t.baseM * t.stepM, self.k_block), dtype=np.float32), x_dtype)
                     for _ in range(DB_SIZE)]
        self.b_l0 = [cast_x(np.zeros((self.ub_out_rows, self.k_block), dtype=np.float32), x_dtype)
                     for _ in range(DB_SIZE)]
        self.c_l0 = [np.zeros((t.baseM * t.stepM, t.baseN * t.stepN), dtype=np.float32)
                     for _ in range(DB_SIZE)]
        # per_tensor 标量在 UpdateGlobalAddr 阶段读入
        if anti_type == "per_tensor":
            self.scale_val = float(cast_f32(cast_x(s_gm.reshape(1), x_dtype))[0])
            self.offset_val = float(cast_f32(cast_x(o_gm.reshape(1), x_dtype))[0]) if has_offset else 0.0
        self.sync = SyncFlags()
        for eid in (4, 5):          # InitEventIds 预置 MTE_SYNC_DB_FLAG_IDS_1
            self.sync.set(eid, "init")

    # ---------------- AIV 通路 ----------------
    def copy_weight_gm2ub(self, k_out: int) -> None:
        """CopyWeightGm2UB: weight tile -> UB(数值上保存 (nUb, kUb) tile)."""
        t = self.t
        k_off = k_out * self.k_block
        k_ub = min(t.K - k_off, self.k_block)
        n_ub = min(t.N - self.off["n"], self.cur_mn[1])
        tile = read_weight_tile(self.w, t.K, self.off["n"], k_off, n_ub, k_ub,
                                self.trans_b, self.w_format)
        if not self.trans_b:          # 不转置时 GM 为 (k, n) 行主序, 转成 (n, k) tile
            tile = tile.T
        self.w_tile = tile.astype(np.float32)
        self.k_ub, self.n_ub = k_ub, n_ub

    def copy_scale_offset_2ub(self, k_out: int) -> None:
        """CopyScaleAndOffsetToUB: per-channel 仅 kOut==0; per_group 按组跳读 (gn, n)."""
        t = self.t
        off = self.off
        n_ub = self.n_ub
        if self.anti == "per_channel":
            if k_out > 0:
                return
            # 注意: C++ 里 per-channel scale/offset 用 roundDbFlag 分半区(轮内恒定),
            # 不是 l1DbFlag(kOut 乒乓); 每轮只搬一次
            self.ub_scale[self.round_db, :n_ub] = cast_f32(cast_x(self.s[off["n"]:off["n"] + n_ub], self.x_dtype))
            if self.has_offset:
                self.ub_offset[self.round_db, :n_ub] = cast_f32(
                    cast_x(self.o[off["n"]:off["n"] + n_ub], self.x_dtype))
        elif self.anti == "per_group":
            gn = ceil_div(self.k_ub, t.groupSize)
            g0 = (k_out * self.k_block) // t.groupSize
            s_tile = self.s[g0:g0 + gn, off["n"]:off["n"] + n_ub]
            self.ub_scale[self.l1_db, :].fill(0)
            self.ub_scale[self.l1_db].reshape(-1, t.stepN * t.baseN)[:gn, :n_ub] = \
                cast_f32(cast_x(s_tile, self.x_dtype))
            if self.has_offset:
                o_tile = self.o[g0:g0 + gn, off["n"]:off["n"] + n_ub]
                self.ub_offset[self.l1_db, :].fill(0)
                self.ub_offset[self.l1_db].reshape(-1, t.stepN * t.baseN)[:gn, :n_ub] = \
                    cast_f32(cast_x(o_tile, self.x_dtype))

    def antiquant_compute(self) -> None:
        """AntiquantCompute(VF): DIST_UNPACK_B8 cast -> +offset -> *scale, 写 UB out ping/pong 区."""
        t = self.t
        w16 = cast_x(self.w_tile, self.x_dtype).astype(np.float32)
        if self.anti == "per_tensor":
            if self.has_offset:
                w16 = w16 + self.offset_val
            w16 = w16 * self.scale_val
        elif self.anti == "per_channel":
            if self.has_offset:
                w16 = w16 + self.ub_offset[self.round_db, :self.n_ub].reshape(-1, 1)
            w16 = w16 * self.ub_scale[self.round_db, :self.n_ub].reshape(-1, 1)
        else:
            gn = ceil_div(self.k_ub, t.groupSize)
            gidx = np.arange(self.k_ub) // t.groupSize        # (k_ub,) -> 沿 k 轴
            s2d = self.ub_scale[self.l1_db].reshape(-1, t.stepN * t.baseN)[:gn, :self.n_ub]
            if self.has_offset:
                o2d = self.ub_offset[self.l1_db].reshape(-1, t.stepN * t.baseN)[:gn, :self.n_ub]
                w16 = w16 + o2d[gidx, :].T                    # (n, k)
            w16 = w16 * s2d[gidx, :].T
        self.ub_out[self.l1_db, :self.n_ub, :self.k_ub] = w16

    def copy_weight_ub2l1(self) -> None:
        """CopyWeightUB2L1: UB 反量化结果 -> B L1 ping/pong(跳过解 bank 的 pad 行)."""
        w16 = self.ub_out[self.l1_db, :self.n_ub, :self.k_ub]
        self.b_l1[self.l1_db][:self.n_ub, :self.k_ub] = cast_x(w16, self.x_dtype)

    # ---------------- AIC 通路 ----------------
    def get_a_to_l1(self, k_out: int) -> None:
        """GetAToL1: A tile (nd2nz 只是分形转排布) -> aL1 ping/pong."""
        t = self.t
        off = self.off
        k_off = k_out * self.k_block
        k_l1 = min(t.K - k_off, self.k_block)
        m_l1 = min(t.M - off["m"], self.cur_mn[0])
        a16 = cast_x(self.x[off["m"]:off["m"] + m_l1, k_off:k_off + k_l1].astype(np.float32),
                     self.x_dtype)
        self.a_l1[self.l1_db][:m_l1, :k_l1] = a16

    def copy_bias_2l1(self) -> None:
        if self.has_bias:
            self.bias_l1 = self.bias[self.off["n"]:self.off["n"] + self.cur_mn[1]]

    def load_l1_to_l0(self, k_inner: int, m_l0: int, n_l0: int, k_l0: int) -> None:
        """LoadAL1ToL0/LoadBL1ToL0: L1 半区 -> L0 ping/pong.
        注意: C++ 的 aL1Offset = kInnerIdx*baseK*ceil(mL0,16), bL1Offset = kInnerIdx*baseK*16
        是因为 L1 上 A/B 是 NZ 分形排布; 数值等价于 kInner*baseK 的列切片."""
        t = self.t
        col0 = k_inner * t.baseK
        self.a_l0[self.l0_db][:m_l0, :k_l0] = self.a_l1[self.l1_db][:m_l0, col0:col0 + k_l0]
        self.b_l0[self.l0_db][:n_l0, :k_l0] = self.b_l1[self.l1_db][:n_l0, col0:col0 + k_l0]

    def mmad_compute(self, m_l0: int, n_l0: int, k_l0: int, is_first: bool) -> None:
        """MmadCompute: C(fp32 L0C roundDbFlag 半区) 累加 A@B, 首块加 bias(BT)."""
        c = self.c_l0[self.round_db]
        a = self.a_l0[self.l0_db][:m_l0, :k_l0].astype(np.float32)
        b = self.b_l0[self.l0_db][:n_l0, :k_l0].astype(np.float32)
        acc = a @ b.T
        if is_first:
            if self.has_bias:
                bias_val = cast_x(self.bias_l1[:n_l0].astype(np.float32), self.bias_dtype)
                c[:m_l0, :n_l0] = acc + bias_val.astype(np.float32).reshape(1, -1)
            else:
                c[:m_l0, :n_l0] = acc
        else:
            c[:m_l0, :n_l0] += acc

    def fix_l0c_to_dst(self) -> None:
        """GetTensorC: FixL0CToDst 把 L0C 半区转 x dtype 写回 GM(y + offsetC)."""
        c = self.c_l0[self.round_db][:self.cur_mn[0], :self.cur_mn[1]]
        m0, n0 = self.off["m"], self.off["n"]
        self.y[m0:m0 + self.cur_mn[0], n0:n0 + self.cur_mn[1]] = cast_x(c, self.x_dtype)
        self.y_mask[m0:m0 + self.cur_mn[0], n0:n0 + self.cur_mn[1]] = True

    # ------------------------------------------------------------------
    def matmul_compute(self) -> None:
        """每轮核心计算: kOut 外层循环, AIV/AIC 两条通路乒乓流水(镜像 MatmulCompute)."""
        t = self.t
        k_off_total = 0
        total_loop = 0
        sum_loop = self.block.round * t.totalKBlocks
        for k_out in range(t.totalKBlocks):
            # ================= AIV 通路 =================
            self.sync.wait(4 + self.l1_db % 2, "V_MTE2 wait")            # 等上一拍 weight 搬入 UB
            self.copy_weight_gm2ub(k_out)
            self.copy_scale_offset_2ub(k_out)
            if total_loop > 1:
                self.sync.wait(9, "WaitAicToAiv")                        # 领先一拍时等 AIC
            self.antiquant_compute()
            self.sync.set(4 + self.l1_db % 2, "V_MTE2 set")              # VF 结束可再搬
            self.sync.set(6, "V_MTE3"); self.sync.wait(6, "V_MTE3 wait")  # 等 VF 完成
            self.copy_weight_ub2l1()
            self.sync.set(4 + self.l1_db % 2, "MTE3_V set")
            self.sync.set(8, "SetAivToAic")                              # 核间同步: 反量化结果就绪
            # ================= AIC 通路 =================
            self.sync.wait(4 + self.l1_db % 2, "MTE1_MTE2 wait")
            cur_k = min(t.K - k_out * self.k_block, self.k_block)
            k_inner_cnt = ceil_div(cur_k, t.baseK)
            if k_out == 0:
                self.copy_bias_2l1()
                self.sync.set(6, "MTE2_MTE1 set(bias 完成)")
            self.get_a_to_l1(k_out)
            self.sync.wait(8, "WaitAivToAic")
            self.sync.set(4 + self.l1_db % 2, "MTE2_MTE1 set(A 完成)")
            self.sync.wait(4 + self.l1_db % 2, "MTE2_MTE1 wait")
            for k_inner in range(k_inner_cnt):
                self.sync.wait(4 + self.l0_db % 2, "M_MTE1 wait")
                if k_out == 0 and k_inner == 0 and self.has_bias:
                    self.sync.wait(6, "MTE2_MTE1 wait(bias)")
                m_l0 = min(t.M - self.off["m"], self.cur_mn[0])
                n_l0 = min(t.N - self.off["n"], self.cur_mn[1])
                k_l0 = min(t.K - k_off_total, t.baseK)
                self.load_l1_to_l0(k_inner, m_l0, n_l0, k_l0)
                self.sync.set(6, "MTE1_M set"); self.sync.wait(6, "MTE1_M wait")
                self.mmad_compute(m_l0, n_l0, k_l0, is_first=(k_out == 0 and k_inner == 0))
                self.sync.set(4 + self.l0_db % 2, "M_MTE1 set")
                self.l0_db ^= 1
                k_off_total += t.baseK
            self.sync.set(4 + self.l1_db % 2, "MTE1_MTE2 set")
            if sum_loop > 2 and total_loop < sum_loop - 2:
                self.sync.set(9, "SetAicToAiv")
            self.l1_db ^= 1
            total_loop += 1
        self.fix_l0c_to_dst()

    # ------------------------------------------------------------------
    def process(self) -> None:
        """Process(): 轮次循环 = 滑窗扫描."""
        t = self.t
        for r in range(self.block.round):
            index, m_i, n_i = self.block.update_basic_index(self.core_idx, r)
            if t.evadeDuplicateBlock and index >= self.block.n_cnt:   # 与原代码 index>=nCnt 等价(mCnt==1)
                continue
            if index >= self.block.total_cnt:
                continue                      # 尾轮多余核的良性重算(硬件 wrap), 跳过等价
            cur_mn = self.block.update_block_params(self.core_idx, r, m_i, n_i)
            if cur_mn[0] <= 0 or cur_mn[1] <= 0:
                continue
            self.cur_mn = (cur_mn[0], cur_mn[1])
            self.off = self.block.calc_gm_offset(m_i, n_i, cur_mn[2], cur_mn[3])
            self.matmul_compute()
            self.round_db ^= 1


# ============================================================
# 顶层入口
# ============================================================
def _execute(t: ASWTiling, x: np.ndarray, w_gm: np.ndarray, s: np.ndarray,
             o: Optional[np.ndarray], b: Optional[np.ndarray], x_dtype: str, b_dtype: str,
             bias_dtype: str, anti: str, has_off: bool, has_bias: bool, trans_b: bool,
             fmt: str) -> Tuple[np.ndarray, np.ndarray]:
    m, n = x.shape[0], t.N
    y = np.zeros((m, n), dtype=x.dtype)
    y_mask = np.zeros((m, n), dtype=bool)
    for core in range(t.usedCoreNum):
        sim = WqbmmAswKernelSim(t, x.astype(np.float32), w_gm, s, o, b, y, y_mask,
                                x_dtype, b_dtype, bias_dtype, anti, has_off, has_bias,
                                trans_b, fmt, core)
        sim.process()
    return y, y_mask


def run(x: np.ndarray, weight_logical: np.ndarray, antiquant_scale: np.ndarray,
        antiquant_offset: Optional[np.ndarray] = None,
        bias: Optional[np.ndarray] = None,
        anti_type: str = "per_channel",
        group_size: int = 0,
        trans_b: bool = False,
        weight_format: str = "ND",
        aic_num: int = 24,
        x_dtype: str = "fp16",
        ub_size: int = 192 * 1024,
        l1_size: int = L1_BUFFER_SIZE,
        l0c_size: int = L0C_BUFFER_SIZE) -> Tuple[np.ndarray, ASWTiling, np.ndarray]:
    """
    x: (m, k) fp16/bf16
    weight_logical: 逻辑 (k, n) int8/int4
    antiquant_scale: per_tensor (1,); per_channel (n,); per_group (!transB) (ceil(k/gs), n)
    antiquant_offset: 与 scale 同 shape(可选); bias: (n,)(可选)
    返回: (y, tiling, y_mask)
    """
    m, k = x.shape
    n = weight_logical.shape[1]
    b_dtype = "int8" if weight_logical.dtype == np.int8 else "int4"
    scale_dtype = x_dtype
    has_offset = antiquant_offset is not None
    has_bias = bias is not None
    bias_dtype = "fp32" if x_dtype == "bf16" else "fp16"
    # 注册分派: mix 仅 per_group(int8/int4, !transB); 其余走 general(与 REGISTER 优先级一致)
    if anti_type == "per_group":
        if group_size <= 0:
            raise ValueError("per_group 需要 group_size")
        if trans_b:
            raise ValueError("per_group 仅支持 !transB")
        t = do_tiling_mix(m, n, k, aic_num, x_dtype, b_dtype, has_bias, bias_dtype,
                          group_size, ub_size, l0c_size)
    else:
        t = do_tiling_general(m, n, k, aic_num, x_dtype, b_dtype, scale_dtype, has_bias,
                              trans_b, weight_format, ub_size, l0c_size, l1_size)
    # GM 存储布局: transB -> (n, k); NZ -> fractal
    if weight_format == "NZ":
        assert not trans_b and b_dtype == "int8", "本参考 NZ 仅支持 int8 不转置"
        w_gm = nd_k_n_to_nz(weight_logical)
    elif trans_b:
        w_gm = weight_logical.T
    else:
        w_gm = weight_logical
    y, y_mask = _execute(t, x, w_gm, antiquant_scale, antiquant_offset, bias, x_dtype,
                         b_dtype, bias_dtype, anti_type, has_offset, has_bias, trans_b,
                         weight_format)
    return y, t, y_mask


# ============================================================
# 参考实现(与 kernel 相同的 cast 链, 单次大矩阵乘)
# ============================================================
def reference(x: np.ndarray, weight_logical: np.ndarray, scale: np.ndarray,
              offset: Optional[np.ndarray], bias: Optional[np.ndarray],
              anti_type: str, group_size: int, x_dtype: str) -> np.ndarray:
    wq = weight_logical.astype(np.float32)
    if anti_type == "per_tensor":
        s = float(cast_f32(cast_x(scale.reshape(1), x_dtype))[0])
        if offset is not None:
            o = float(cast_f32(cast_x(offset.reshape(1), x_dtype))[0])
            wq = wq + o
        wq = wq * s
    elif anti_type == "per_channel":
        s = cast_f32(cast_x(scale.reshape(1, -1).astype(np.float32), x_dtype))
        if offset is not None:
            o = cast_f32(cast_x(offset.reshape(1, -1).astype(np.float32), x_dtype))
            wq = wq + o
        wq = wq * s
    else:
        k = wq.shape[0]
        idx = np.arange(k) // group_size
        s2 = cast_f32(cast_x(scale.astype(np.float32), x_dtype))
        if offset is not None:
            o2 = cast_f32(cast_x(offset.astype(np.float32), x_dtype))
            wq = wq + o2[idx, :]
        wq = wq * s2[idx, :]
    w16 = cast_x(wq, x_dtype)
    a16 = cast_x(x.astype(np.float32), x_dtype)
    acc = a16.astype(np.float32) @ w16.astype(np.float32)
    if bias is not None:
        bd = "fp16" if x_dtype == "fp16" else "bf16"
        acc = acc + cast_x(bias.astype(np.float32), bd).astype(np.float32).reshape(1, -1)
    return cast_x(acc, x_dtype)


# ============================================================
# 自检
# ============================================================
def _gen_case(m, n, k, anti, trans_b, fmt, has_off, has_bias, gs, seed, x_dtype="fp16"):
    rng = np.random.default_rng(seed)
    xf = rng.normal(0, 0.5, (m, k)).astype(np.float32)
    x = cast_x(xf, x_dtype)
    w = rng.integers(-4, 4, (k, n)).astype(np.int8)
    if anti == "per_tensor":
        scale = rng.normal(0, 0.05, (1,)).astype(np.float32)
        offset = rng.normal(0, 0.01, (1,)).astype(np.float32) if has_off else None
    elif anti == "per_channel":
        scale = rng.normal(0, 0.05, (n,)).astype(np.float32)
        offset = rng.normal(0, 0.01, (n,)).astype(np.float32) if has_off else None
    else:
        gn = ceil_div(k, gs)
        scale = rng.normal(0, 0.05, (gn, n)).astype(np.float32)
        offset = rng.normal(0, 0.01, (gn, n)).astype(np.float32) if has_off else None
    scale = cast_x(scale, x_dtype)
    offset = cast_x(offset, x_dtype) if offset is not None else None
    bias_d = "fp32" if x_dtype == "bf16" else "fp16"
    bias = cast_x(rng.normal(0, 0.01, (n,)).astype(np.float32), bias_d) if has_bias else None
    return x, w, scale, offset, bias


def _self_check():
    # (m, n, k, anti, trans_b, fmt, has_off, has_bias, gs, seed)
    cases = [
        (97, 35, 258, "per_channel", False, "ND", True, True, 0, 0),
        (128, 320, 512, "per_channel", True, "ND", False, True, 0, 1),
        (200, 150, 300, "per_tensor", True, "ND", True, False, 0, 2),
        (16, 130, 128, "per_channel", False, "ND", True, True, 0, 3),    # m 小, 触 evade
        (48, 48, 128, "per_group", False, "ND", True, True, 32, 4),
        (80, 100, 192, "per_group", False, "ND", False, True, 128, 5),   # baseK=gs
        (64, 40, 96, "per_group", False, "ND", True, False, 64, 6),
        (45, 90, 130, "per_channel", False, "ND", True, True, 0, 7),     # k 尾块
        (130, 130, 130, "per_tensor", False, "ND", False, True, 0, 8),
        (33, 65, 100, "per_group", False, "ND", True, True, 32, 9),
        (90, 40, 160, "per_channel", False, "NZ", True, True, 0, 10),    # NZ 权重
        (60, 45, 110, "per_group", False, "ND", True, True, 64, 11),
        (36, 80, 64, "per_channel", False, "ND", True, True, 0, 12),
        (500, 900, 256, "per_channel", False, "ND", True, True, 0, 13),  # 多轮滑窗 + 尾轮 m 重切
        (32, 5120, 128, "per_channel", False, "ND", True, True, 0, 14),  # evadeDuplicateBlock
        (100, 60, 200, "per_channel", True, "ND", True, True, 0, 15, "bf16"),  # bf16 cast 链
    ]
    all_ok = True
    for case in cases:
        (m, n, k, anti, tb, fmt, hoff, hbias, gs, seed) = case[:10]
        x_dtype = case[10] if len(case) > 10 else "fp16"
        x, w, s, o, b = _gen_case(m, n, k, anti, tb, fmt, hoff, hbias, gs, seed, x_dtype)
        y, t, y_mask = run(x, w, s, o, b, anti_type=anti, group_size=gs, trans_b=tb,
                           weight_format=fmt, aic_num=24, x_dtype=x_dtype)
        ref = reference(x, w, s, o, b, anti, gs, x_dtype)
        err = np.abs(y.astype(np.float32) - ref.astype(np.float32))
        tol = 2e-3 * max(1.0, float(np.abs(ref.astype(np.float32)).max()))
        ok = bool(np.all(err <= max(tol, 1e-3)))
        cov = bool(np.all(y_mask) and int(y_mask.sum()) == m * n)
        all_ok &= ok and cov
        print(f"[{m:>3},{n:>3},{k:>3}] {anti:>11} tb={int(tb)} {fmt:>2} off={int(hoff)} "
              f"bias={int(hbias)} gs={gs:>3} | max_err={err.max():.2e} tol={tol:.2e} "
              f"cov={int(cov)} {'OK' if ok and cov else 'FAIL'} | {t}")
    # evadeDuplicateBlock 直测: 该分支仅在 mix tiling 的 per-channel(u64 scale) 场景生效,
    # per-group 走不到, 这里按 mix CalcTailBasicBlock 逻辑手工构造 evade tiling 验证调度与数值
    m, n, k = 32, 5120, 128
    x, w, s, o, b = _gen_case(m, n, k, "per_channel", False, "ND", True, True, 0, 14)
    t = do_tiling_general(m, n, k, 24, "fp16", "int8", "fp16", True, False, "ND",
                          192 * 1024, 256 * 1024, 512 * 1024)
    # mTile==nTile==1(tailWin>aic/2, 搜索未进入) 且 m<=128 且 totalCnt>aic -> evade
    t.mainTileNum = floor_align(t.totalBlockCnt, 24)
    last_n = n - t.mainTileNum * t.baseN
    t.lastRoundBaseN = ceil_align(ceil_div(max(last_n, 1), 24), CUBE_BLOCK)
    last_block_num = ceil_div(last_n, t.lastRoundBaseN)
    t.lastRoundBaseNTail = last_n - (last_block_num - 1) * t.lastRoundBaseN
    t.evadeDuplicateBlock = True
    y2, y_mask2 = _execute(t, x, w, s, o, b, "fp16", "int8", "fp16", "per_channel",
                           True, True, False, "ND")
    ref2 = reference(x, w, s, o, b, "per_channel", 0, "fp16")
    err2 = np.abs(y2.astype(np.float32) - ref2.astype(np.float32))
    tol2 = 2e-3 * max(1.0, float(np.abs(ref2.astype(np.float32)).max()))
    ok2 = bool(np.all(err2 <= max(tol2, 1e-3)))
    cov2 = bool(np.all(y_mask2) and int(y_mask2.sum()) == m * n)
    all_ok &= ok2 and cov2
    print(f"[{m:>3},{n:>3},{k:>3}] evade 直测      | max_err={err2.max():.2e} tol={tol2:.2e} "
          f"cov={int(cov2)} {'OK' if ok2 and cov2 else 'FAIL'} | evade=True mainTile={t.mainTileNum} "
          f"lastBN={t.lastRoundBaseN}/{t.lastRoundBaseNTail}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(_self_check())