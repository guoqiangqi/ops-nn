/*
 * gemma_rms_norm_cust_tiling.h
 *
 * Phase 4 deliverable — TilingData POD + status enum + helper inline
 *
 * 目标平台：Ascend950PR / arch35 / regbase
 * 算子类合约：broadcast + reduce (primary=broadcast / secondary=reduce)
 *
 * 与 Phase 1~3 设计一致：
 *   - Pattern = AR (axisNum=2, isTailR=true)        见 01-semantics §1.3.3
 *   - reducer = mean / needs_bisection = true       见 front-matter
 *   - R_chunk = per_buf_elems = 5568(fp16/bf16) / 6784(fp32)
 *   - cacheCount = ceil(log2(R_total / R_chunk)) + 1 (上限 5)
 *   - 多核只切 A 轴 (normal 模板硬约束)
 *   - 双值字段 actual + align (reduce addenda §6)
 *   - per-input strides 预计算 (broadcast addenda)
 *   - TilingData 按 RANK 模板分档 (H12: <4> / <8> 两份独立类型)
 */

#ifndef GEMMA_RMS_NORM_CUST_TILING_H
#define GEMMA_RMS_NORM_CUST_TILING_H

#include <cstdint>
#include <cstddef>

namespace gemma_rms_norm_cust {

// =====================================================================
// 常量定义
// =====================================================================

// rank 模板分档（H12：禁单一非模板 POD + kRankMax=8 padding）
constexpr int64_t kRankTemplateSmall = 4;  // 覆盖 RANK = 1, 2, 3, 4
constexpr int64_t kRankTemplateLarge = 8;  // 覆盖 RANK = 5, 6, 7, 8

// broadcast H4: input_strides 维度常量
//   N_IN = 2: 算子有 2 个 broadcast 入参 (x, gamma)
//   ND   = kRank: 每模板档 stride 维数与 TilingData 模板 kRank 一致
constexpr int64_t kBroadcastInputs = 2;  // x, gamma

// 平台硬件常量（Ascend950PR / arch35）
constexpr int64_t kUbTotalBytes         = 262144;  // 256 KB
constexpr int64_t kCacheBufUbSize       = 16384;   // 16 KB (reduce 两路通用)
constexpr int64_t kUbAvailableBytes     = kUbTotalBytes - kCacheBufUbSize;  // 245760
constexpr int64_t kAlignBytes32         = 32;
constexpr int64_t kVfSafeAlignBytes     = 256;     // 64 fp32 元素 * 4 B (trap-021)
constexpr int64_t kCoreNumDefault       = 24;      // Ascend950PR vector core (保守)

// 每路 buf 元素数（来自 03-budget §1.5）
//
// M2 修复（ACL 507035，fp32 R≥392 device 崩溃）：原 fp32=6784 是错误预算值。
//   kernel 实际 InitBuffer 11 槽：CACHE_BUF 固定 16384B，其余 10 槽在 fp32 路径
//   均为 perBufElems*4B（含 INBUF_RAW/X_CAST/GAMMA_RAW/GAMMA_EFF/TMP0/TMP1/
//   RSTD/INF_MASK/OUTBUF_Y/OUTBUF_RSTD）。10 槽 × 6784 × 4 + 16384 = 287744B
//   ＞ 256KB(262144B) UB 物理上限 → 末槽 OUTBUF_RSTD 起始 off=260608，仅余
//   (262144-260608)/4 = 384 个 fp32 lane 到 UB 边界。BroadcastScalarVF 以 VL=64
//   做 padded StoreAlign：R≤384 时 padded≤384 恰好贴边不越界；R=392 时 padded=448
//   → 写到 byte 262400 ＞ 262144 → 越界向量存 → AICORE 异常。这正是实测
//   "R≤384 PASS / R≥392 CRASH" 的精确边界。
//   修复阶段2（真因A）：6144 使 10 槽+CACHE 恰好=262144B = **零余量**贴满物理 UB。
//   实测 fp32 单块(R≤6144)PASS 但任意 2 块(R≥6208)CRASH；同样多块 bf16(余量充足)全
//   PASS——崩溃源于零余量下 TPipe 管理开销 + 末槽 padded StoreAlign 在 rLoopCnt≥2
//   控制流越 262144 边界。最终修复：fp32 perBufElems → 5632（=88×64，VL 对齐），
//   总占用 10×5632×4+16384 = 241664B，留 20480B(20KB) 安全余量。
//   bf16 路径 3 槽×2B + 7 槽×4B + CACHE = 34×P+16384，P=5568 时 205696B ＜ UB，余量足，
//   保持 5568。host rChunk 与 device InitBuffer 必须同源此常量。
constexpr int64_t kPerBufElemsFp16Bf16  = 5568;
constexpr int64_t kPerBufElemsFp32      = 5632;

// reduce 两路通用 cacheBuf 元素上界（cacheBufUbSize / sizeof(fp32)）
constexpr int64_t kCacheBufMaxFp32Elem  = kCacheBufUbSize / 4;  // 4096

// cacheCount 上限：超过此值落 TILING_FAIL → group 兜底
constexpr int64_t kCacheCountMax        = 5;

// =====================================================================
// dtype 枚举
// =====================================================================
enum class DType : int32_t {
    kFp32 = 0,
    kFp16 = 1,
    kBf16 = 2,
};

inline int64_t SizeOf(DType dt) {
    switch (dt) {
        case DType::kFp16:
        case DType::kBf16: return 2;
        case DType::kFp32: return 4;
    }
    return 4;
}

inline int64_t PerBufElems(DType dt) {
    return (dt == DType::kFp32) ? kPerBufElemsFp32 : kPerBufElemsFp16Bf16;
}

// =====================================================================
// Tiling 状态码
// =====================================================================
enum class TilingStatus : int32_t {
    kOk = 0,
    kTilingFail = 1,            // 通用 TILING_FAIL（落 group 兜底）
    kEmptyA = 2,                 // A=0 短路
    kEmptyR = 3,                 // R=0 短路（rstd=NaN, y=NaN）
    kErrGammaRankExceed = 11,    // gamma.rank > x.rank
    kErrShapeMismatch = 12,      // gamma.shape != x.shape[n:]
    kErrDtypeMismatch = 13,      // x/gamma/y dtype 不一致
    kErrRstdDtype = 14,          // rstd 必须 fp32
    kErrRankOutOfRange = 15,     // rank 不在 1..8
    kErrCacheCountOverflow = 16, // cacheCount > kCacheCountMax
};

// =====================================================================
// Pattern 枚举（与 01-semantics §1.3.3 一致）
// =====================================================================
enum class Pattern : int32_t {
    kAR  = 0,  // 主路径：axisNum=2, isTailR=true
    kARA = 1,  // 兜底退化路径（prod(x)==1 等极退化场景）
};

// =====================================================================
// TilingData POD —— 按 RANK 模板分档
// =====================================================================
// 字段说明 (双值字段：actual + Align 并行存)：
//   - usedCoreNum         实际启用核数（min(coreNum, A_total)）
//   - blockDim            SetBlockDim 调用值（与 usedCoreNum 一致；空 Tensor=1）
//   - rank                x.rank（1..8），编译期为模板参数，运行时记录便于断言
//   - gammaOuterAxisCount = x.rank - gamma.rank，gamma 在前 n 维上 broadcast
//   - aTotal              A 轴元素积 = prod(x.shape[:n])
//   - aTotalAlign         向 32B 元素数对齐（align 后值，DataCopyPad srcStride 用）
//   - rTotal              R 轴元素积 = prod(x.shape[n:])
//   - rTotalAlign         CeilAlign(R_chunk, 32B / sizeof(fp32))（reduce trap-006）
//   - innerAProd          内层 A 轴累乘 actual（外多核切分对齐用）
//   - innerAProdAlign     同上 align 值（UB 预算 / DataCopyPad srcStride 用）
//   - innerRProd          内层 R 轴累乘 actual（CopyOut blockCount 用）
//   - innerRProdAlign     同上 align 值（UB 预算 / ReduceXxx srcShape inner 用）
//   - aChunk              每核每次处理的 A 元素数（多核切分粒度）
//   - aChunkTail          tail 核 A 元素数（前 cores_tail 个核 +1）
//   - rChunk              单次 reduce R 元素数（= per_buf_elems）
//   - rChunkTail          tail R chunk 元素数（最后 R chunk）
//   - aLoopMain / aLoopTail  主-tail 核 A 循环次数
//   - rLoopCntTotal       总 R chunk 数 = ceil(rTotal / rChunk)
//   - cacheCount          bisection 缓存树层数 = ceil(log2(rLoopCntTotal)) + 1
//   - bisectionPos        Phase A 主-尾配对中点 = FindNearestPower2(rLoopCntTotal)（与 kernel 同公式）
//   - bisectionTail       Phase A 配对有效对数 = rLoopCntTotal - bisectionPos（≥0）
//   - invRTotal (fp32 bit pattern)  reduce 后 × invRTotal 用
//   - epsilon  (fp32 bit pattern)   ms + eps 用
//   - tilingKey           编码后整数 key（6 维度量化）
//   - dtypeX              0=fp32 / 1=fp16 / 2=bf16
//   - pattern             0=AR / 1=ARA
//   - isEmptyTensor       0=normal / 1=empty
//   - isEmptyA / isEmptyR 细分 empty 类型（用于 kernel 分支判断）
//   - isTailR             true 主路径；false ARA 兜底
//   - xStride[kRank]      每根轴的元素 stride（per-input 预计算）
//   - gammaStride[kRank]  gamma 前 n 维 stride=0（broadcast 标记）
//   - yStride[kRank]      与 xStride 同
//   - rstdStride[kRank]   前 n 维有效，后 m 维 stride=0
//   - xShape[kRank]       原始 x.shape（kernel 复算 stride 时备用）
//   - status              TilingStatus 整数值（kernel 入口可做兜底校验）
// =====================================================================
template <int64_t kRank>
struct GemmaRmsNormCustTilingData {
    static_assert(kRank == kRankTemplateSmall || kRank == kRankTemplateLarge,
                  "GemmaRmsNormCustTilingData 只允许 kRank=4 或 kRank=8 两个模板档");

    // ----- 基本 dims -----
    int64_t rank                  = 0;
    int64_t gammaOuterAxisCount   = 0;     // = rank - gamma.rank

    // ----- A/R 维度 -----
    int64_t aTotal                = 0;
    int64_t aTotalAlign           = 0;
    int64_t rTotal                = 0;
    int64_t rTotalAlign           = 0;
    int64_t innerAProd            = 0;
    int64_t innerAProdAlign       = 0;
    int64_t innerRProd            = 0;
    int64_t innerRProdAlign       = 0;

    // ----- chunk 切分 -----
    int64_t aChunk                = 0;
    int64_t aChunkTail            = 0;
    int64_t rChunk                = 0;
    int64_t rChunkTail            = 0;
    int64_t aLoopMain             = 0;
    int64_t aLoopTail             = 0;
    int64_t rLoopCntTotal         = 0;

    // ----- bisection -----
    int64_t cacheCount            = 0;
    int64_t bisectionPos          = 0;
    int64_t bisectionTail         = 0;

    // ----- 多核 -----
    int64_t usedCoreNum           = 0;
    int64_t blockDim              = 0;
    int64_t coresTail             = 0;     // 前 coresTail 个核多 1 个 A_chunk

    // ----- 标量 attr (fp32 bit pattern, 写入 uint32_t 再 reinterpret) -----
    uint32_t invRTotal            = 0;
    uint32_t epsilon              = 0;

    // ----- TilingKey + 路径标记 -----
    int64_t tilingKey             = 0;
    int32_t dtypeX                = 0;     // DType enum 值
    int32_t pattern               = 0;     // Pattern enum 值
    int32_t isEmptyTensor         = 0;
    int32_t isEmptyA              = 0;
    int32_t isEmptyR              = 0;
    int32_t isTailR               = 1;     // 主路径恒 true
    int32_t rankClass             = 0;     // RANK_CLASS 量化档位 (0..3)
    int32_t rTotalBucket          = 0;     // R_TOTAL_BUCKET 量化档位 (0..3)
    int32_t usedCoreClass         = 0;     // single/multi 核
    int32_t status                = 0;     // TilingStatus int 值

    // ----- per-input 预计算 stride / shape (元素单位) -----
    int64_t xStride[kRank]        = {0};
    int64_t gammaStride[kRank]    = {0};
    int64_t yStride[kRank]        = {0};
    int64_t rstdStride[kRank]     = {0};
    int64_t xShape[kRank]         = {0};

    // ----- broadcast 合约 H4: per-input 预计算 strides 统一视图 -----
    //   input_strides[0][:] = x stride（无 broadcast，全维 stride 有效）
    //   input_strides[1][:] = gamma stride（前 n 维 stride=0 = broadcast 标记）
    //   与 xStride/gammaStride 同步预计算；kernel 主循环禁止重算 stride。
    int64_t input_strides[kBroadcastInputs][kRank] = {{0}};

    // ----- reduce 合约 H3: 多核切 A 轴的 axis 索引 -----
    //   本算子 Pattern=AR，A 轴恒为 axisIdx=0；保留字段便于 ARA 退化兜底。
    int64_t aBlkSplitAxisIdx      = 0;
};

using GemmaRmsNormCustTilingData4 = GemmaRmsNormCustTilingData<kRankTemplateSmall>;
using GemmaRmsNormCustTilingData8 = GemmaRmsNormCustTilingData<kRankTemplateLarge>;

// =====================================================================
// 内联工具（host / UT 共享）
// =====================================================================
inline int64_t CeilDiv(int64_t a, int64_t b) {
    return (b <= 0) ? 0 : (a + b - 1) / b;
}

inline int64_t CeilAlignElems(int64_t v, int64_t alignElems) {
    if (alignElems <= 0) return v;
    return CeilDiv(v, alignElems) * alignElems;
}

inline int64_t FloorAlignElems(int64_t v, int64_t alignElems) {
    if (alignElems <= 0) return v;
    return (v / alignElems) * alignElems;
}

// log2 上取整（rLoopCntTotal == 0 时返回 0；==1 时返回 0；>=2 时返回 ceil(log2)）
inline int64_t CeilLog2(int64_t v) {
    if (v <= 1) return 0;
    int64_t r = 0;
    int64_t x = v - 1;
    while (x > 0) { ++r; x >>= 1; }
    return r;
}

// bisection 中点：floor 到 ≤v 的最大 2 的幂（与 kernel impl.h:157-163 FindNearestPower2 逐位一致）
//   host 必须用此公式而非 rLoopCntTotal/2——kernel 忽略 td.bisectionPos 并本地重算，
//   两套公式在非 2 幂 rLoopCntTotal 下分歧（如 3→host 旧值1 / kernel 2）。见 CRASH_FIX_REPORT §8。
inline int64_t FindNearestPower2(int64_t v) {
    if (v <= 1) return 1;
    int64_t r = 1;
    while ((r << 1) <= v) r <<= 1;
    return r;
}

// cacheCount 公式（reduce addenda §3 + 02-physical §4.1）
//   cacheCount = ceil(log2(rLoopCntTotal)) + 1
//   注：这是 host 侧**保守 reject 门限**（kCacheCountMax=5 ⇒ rLoopCnt≤16，定 R≤16×rChunk，
//   见 CRASH_FIX_REPORT §4 决策），刻意比 kernel 实际树深 CalLog2(FindNearestPower2)+1 偏大，
//   不与 bisectionPos 共用公式；kernel 不读此字段（本地重算 cacheCount_）。
inline int64_t ComputeCacheCount(int64_t rLoopCntTotal) {
    if (rLoopCntTotal <= 0) return 0;
    if (rLoopCntTotal == 1) return 1;
    return CeilLog2(rLoopCntTotal) + 1;
}

// 32B 对齐元素数（fp32 = 8, fp16/bf16 = 16）
inline int64_t AlignElemsFor(DType dt) {
    return (dt == DType::kFp32) ? 8 : 16;
}

// =====================================================================
// TilingKey 6 维度编码（来自 03-budget §7.2）
//
//   layout (LSB → MSB)：
//     [0]    isEmptyTensor      1 bit
//     [1]    isTailR (1=AR, 0=ARA)  1 bit
//     [2:3]  RANK_CLASS         2 bit (0..3)
//     [4:5]  DTYPE_X            2 bit (0..2)
//     [6:7]  R_TOTAL_BUCKET     2 bit (0..3)
//     [8]    usedCoreClass      1 bit (0=single, 1=multi)
// =====================================================================
inline int64_t EncodeTilingKey(int32_t isEmptyTensor,
                                int32_t isTailR,
                                int32_t rankClass,
                                int32_t dtypeX,
                                int32_t rTotalBucket,
                                int32_t usedCoreClass) {
    int64_t k = 0;
    k |= (static_cast<int64_t>(isEmptyTensor & 0x1) << 0);
    k |= (static_cast<int64_t>(isTailR & 0x1)       << 1);
    k |= (static_cast<int64_t>(rankClass & 0x3)     << 2);
    k |= (static_cast<int64_t>(dtypeX & 0x3)        << 4);
    k |= (static_cast<int64_t>(rTotalBucket & 0x3)  << 6);
    k |= (static_cast<int64_t>(usedCoreClass & 0x1) << 8);
    return k;
}

// RANK_CLASS 量化：{1}=0, {2,3}=1, {4,5}=2, {6,7,8}=3
inline int32_t RankClassOf(int64_t rank) {
    if (rank <= 1) return 0;
    if (rank <= 3) return 1;
    if (rank <= 5) return 2;
    return 3;
}

// R_TOTAL_BUCKET 量化（按 cacheCount 联动 03-budget §7.1）
//   0: rTotal ≤ rChunk (cacheCount=1)
//   1: rTotal ≤ 4 * rChunk
//   2: rTotal ≤ 16 * rChunk (cacheCount ≤ 5)
//   3: rTotal > 16 * rChunk → group 兜底
inline int32_t RTotalBucketOf(int64_t rTotal, int64_t rChunk) {
    if (rTotal <= rChunk) return 0;
    if (rTotal <= 4 * rChunk) return 1;
    if (rTotal <= 16 * rChunk) return 2;
    return 3;
}

}  // namespace gemma_rms_norm_cust

#endif  // GEMMA_RMS_NORM_CUST_TILING_H
