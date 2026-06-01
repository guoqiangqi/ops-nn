/*
 * gemma_rms_norm_cust_tiling_struct.h
 *
 * Phase 5 deliverable — device 端 TilingData POD 真值源（trap-020）。
 * device 端在线编译打包仅扫 op_kernel/；本头文件即 GET_TILING_DATA_WITH_STRUCT
 * 解析依据。host 端 tiling/gemma_rms_norm_cust_tiling.h 与本文件**结构一一对齐**，
 * host 通过 memcpy 写入；device 通过 GM 解码读取。
 *
 * 设计依据：
 *   - 01-semantics §1.3.3 (Pattern=AR, isTailR=true)
 *   - 02-physical §1.2 (P=11 含 Cast +2 + InfMask +1)
 *   - 03-budget §1.5 / §4 (per_buf_elems=5568/6784; cacheCount ≤ 5)
 *   - 04-tiling §5 (TilingData POD 字段表 + RANK 模板分档)
 *
 * 与 host 头文件统一字段顺序，禁止 padding 错位。
 */
#ifndef GEMMA_RMS_NORM_CUST_KERNEL_TILING_STRUCT_H
#define GEMMA_RMS_NORM_CUST_KERNEL_TILING_STRUCT_H

#include <cstdint>

// =====================================================================
// 算子配置常量（H13：禁魔数 — 集中声明，新算子衍生时只改这一处）
// =====================================================================
namespace gemma_rms_norm_cust_kn {

constexpr int64_t kMaxInputSlots   = 2;  // OpDef Input:  x, gamma
constexpr int64_t kMaxOutputSlots  = 2;  // OpDef Output: y, rstd
constexpr int64_t kPhysNodes       = 11; // Phase 2 §1.2 P（fp16/bf16 代表值；fp32 路径 P=9 子集）

constexpr int64_t kRankTemplateSmall = 4;  // RANK = 1, 2, 3, 4
constexpr int64_t kRankTemplateLarge = 8;  // RANK = 5, 6, 7, 8

constexpr int64_t kUbTotalBytes        = 262144;       // Ascend950PR 单核 UB 256 KB
constexpr int64_t kCacheBufUbSize      = 16384;        // 16 KB (reduce 两路通用)
constexpr int64_t kCacheBufMaxFp32Elem = 4096;         // cacheBuf / sizeof(fp32)
constexpr int64_t kCacheCountMax       = 5;            // §3 cacheCount 上限

// VF MicroAPI 64-元素安全对齐（trap-021）：fp32 oneRepeatSize = 64 元素 = 256 B
constexpr int64_t kVfOneRepeatElems = 64;

// fp32 32B 对齐 = 8 lane；fp16/bf16 32B 对齐 = 16 lane
constexpr int64_t kBlockElemsFp32 = 8;

// per_buf_elems（与 03-budget §1.5 一致；不进 TilingKey，模板特化静态使用）
// M2 修复（ACL 507035）——分两阶段：
//   阶段1：fp32 6784 → 6144。10 个 fp32 等价槽 × 6784 × 4 + CACHE(16384) = 287744B
//          ＞ 256KB UB，越界崩溃。
//   阶段2（本次，真因 A）：6144 仍 **零余量**（10×6144×4+16384 = 262144 = 物理 UB
//          上限，无任何 headroom）。实测：fp32 单块(R≤6144)PASS，但 **任意 2 块
//          (R≥6208)即 CRASH**，而同样多块的 bf16(perBufElems=5568，b16 三槽仅 2B，
//          总占用 ≪ UB，余量充足)全部 PASS——证明崩溃源于 fp32 槽贴满 UB 物理顶后，
//          TPipe 自身管理开销 + 末槽 OUTBUF_RSTD 的 VL=64 padded StoreAlign 在
//          rLoopCnt≥2 控制流（多一轮 Phase B / cache 写）下越过 262144 边界。
//          修复＝把 fp32 perBufElems 降到 5632（=88×64，VL 整数倍），令总占用
//          10×5632×4+16384 = 241664B，留出 262144-241664 = 20480B（20KB）安全余量，
//          覆盖 TPipe 开销与末槽 padded store。device 槽尺寸必须与 host rChunk 同源。
constexpr int64_t kPerBufElemsFp32      = 5632;
constexpr int64_t kPerBufElemsFp16Bf16  = 5568;

}  // namespace gemma_rms_norm_cust_kn

// =====================================================================
// dtype 枚举（与 host gemma_rms_norm_cust::DType 数值一致）
// =====================================================================
enum class GemmaRmsDType : int32_t {
    kFp32 = 0,
    kFp16 = 1,
    kBf16 = 2,
};

// =====================================================================
// Pattern 枚举（与 host gemma_rms_norm_cust::Pattern 数值一致）
// =====================================================================
enum class GemmaRmsPattern : int32_t {
    kAR  = 0,
    kARA = 1,
};

// =====================================================================
// TilingData POD —— 按 RANK 模板分档
// 字段顺序必须与 host tiling/gemma_rms_norm_cust_tiling.h 中
// GemmaRmsNormCustTilingData<kRank> 完全一致（POD 二进制兼容）。
// =====================================================================
template <int64_t kRank>
struct GemmaRmsNormCustTilingData {
    static_assert(kRank == gemma_rms_norm_cust_kn::kRankTemplateSmall ||
                  kRank == gemma_rms_norm_cust_kn::kRankTemplateLarge,
                  "GemmaRmsNormCustTilingData only allows kRank=4 or kRank=8");

    // ----- 基本 dims -----
    int64_t rank;
    int64_t gammaOuterAxisCount;     // n = x.rank - gamma.rank

    // ----- A/R 维度 -----
    int64_t aTotal;
    int64_t aTotalAlign;
    int64_t rTotal;
    int64_t rTotalAlign;
    int64_t innerAProd;
    int64_t innerAProdAlign;
    int64_t innerRProd;
    int64_t innerRProdAlign;

    // ----- chunk 切分 -----
    int64_t aChunk;
    int64_t aChunkTail;
    int64_t rChunk;
    int64_t rChunkTail;
    int64_t aLoopMain;
    int64_t aLoopTail;
    int64_t rLoopCntTotal;

    // ----- bisection -----
    int64_t cacheCount;
    int64_t bisectionPos;
    int64_t bisectionTail;

    // ----- 多核 -----
    int64_t usedCoreNum;
    int64_t blockDim;
    int64_t coresTail;

    // ----- 标量 attr（fp32 bit pattern） -----
    uint32_t invRTotal;
    uint32_t epsilon;

    // ----- TilingKey + 路径标记 -----
    int64_t tilingKey;
    int32_t dtypeX;
    int32_t pattern;
    int32_t isEmptyTensor;
    int32_t isEmptyA;
    int32_t isEmptyR;
    int32_t isTailR;
    int32_t rankClass;
    int32_t rTotalBucket;
    int32_t usedCoreClass;
    int32_t status;

    // ----- per-input 预计算 stride / shape（元素单位）-----
    int64_t xStride[kRank];
    int64_t gammaStride[kRank];
    int64_t yStride[kRank];
    int64_t rstdStride[kRank];
    int64_t xShape[kRank];

    // ----- broadcast 合约 H4: per-input strides 统一视图 -----
    //   input_strides[0][:]    = x stride（无 broadcast 轴，全维 stride 有效）
    //   input_strides[1][:]    = gamma stride（前 n 维 stride=0 = broadcast 标记）
    //   Phase 4 host PrecomputeInputStrides 预算，Phase 5 kernel 主循环禁止重算。
    static constexpr int64_t kBroadcastInputs = 2;  // x, gamma
    int64_t input_strides[kBroadcastInputs][kRank];

    // ----- reduce 合约 H3: 多核切 A 轴的 axis 索引 -----
    int64_t aBlkSplitAxisIdx;
};

using GemmaRmsNormCustTilingData4 = GemmaRmsNormCustTilingData<gemma_rms_norm_cust_kn::kRankTemplateSmall>;
using GemmaRmsNormCustTilingData8 = GemmaRmsNormCustTilingData<gemma_rms_norm_cust_kn::kRankTemplateLarge>;

// =====================================================================
// 字段访问辅助 — RANK_CLASS 量化与 host gemma_rms_norm_cust::RankClassOf 同语义
// =====================================================================
namespace gemma_rms_norm_cust_kn {

inline int32_t RankClassOf(int64_t rank) {
    if (rank <= 1) return 0;
    if (rank <= 3) return 1;
    if (rank <= 5) return 2;
    return 3;
}

inline int32_t RankClassToTemplateRank(int32_t rankClass) {
    return (rankClass <= 1) ? kRankTemplateSmall : kRankTemplateLarge;
}

inline int64_t PerBufElemsByDtype(int32_t dtypeX) {
    return (dtypeX == 0) ? kPerBufElemsFp32 : kPerBufElemsFp16Bf16;
}

inline int64_t SizeOfDtype(int32_t dtypeX) {
    return (dtypeX == 0) ? 4 : 2;
}

// =====================================================================
// TilingKey 维度量化（与 host gemma_rms_norm_cust::EncodeTilingKey 同 bit 布局）
// =====================================================================
//   layout (LSB → MSB)：
//     [0]    isEmptyTensor      1 bit
//     [1]    isTailR (1=AR, 0=ARA)  1 bit
//     [2:3]  RANK_CLASS         2 bit (0..3)
//     [4:5]  DTYPE_X            2 bit (0..2)
//     [6:7]  R_TOTAL_BUCKET     2 bit (0..3)
//     [8]    usedCoreClass      1 bit (0=single, 1=multi)
// =====================================================================
constexpr int64_t kTilingKeyBitIsEmpty     = 0;
constexpr int64_t kTilingKeyBitIsTailR     = 1;
constexpr int64_t kTilingKeyBitRankCls0    = 2;
constexpr int64_t kTilingKeyBitRankCls1    = 3;
constexpr int64_t kTilingKeyBitDtype0      = 4;
constexpr int64_t kTilingKeyBitDtype1      = 5;
constexpr int64_t kTilingKeyBitRBucket0    = 6;
constexpr int64_t kTilingKeyBitRBucket1    = 7;
constexpr int64_t kTilingKeyBitCoreClass   = 8;

inline int64_t DecodeTilingKeyField(int64_t tilingKey, int64_t bitLow, int64_t bitHigh) {
    int64_t mask = (1LL << (bitHigh - bitLow + 1)) - 1;
    return (tilingKey >> bitLow) & mask;
}

inline int32_t DecodeIsEmpty(int64_t tk) {
    return static_cast<int32_t>(DecodeTilingKeyField(tk,
        kTilingKeyBitIsEmpty, kTilingKeyBitIsEmpty));
}
inline int32_t DecodeIsTailR(int64_t tk) {
    return static_cast<int32_t>(DecodeTilingKeyField(tk,
        kTilingKeyBitIsTailR, kTilingKeyBitIsTailR));
}
inline int32_t DecodeRankClass(int64_t tk) {
    return static_cast<int32_t>(DecodeTilingKeyField(tk,
        kTilingKeyBitRankCls0, kTilingKeyBitRankCls1));
}
inline int32_t DecodeDtypeX(int64_t tk) {
    return static_cast<int32_t>(DecodeTilingKeyField(tk,
        kTilingKeyBitDtype0, kTilingKeyBitDtype1));
}
inline int32_t DecodeRBucket(int64_t tk) {
    return static_cast<int32_t>(DecodeTilingKeyField(tk,
        kTilingKeyBitRBucket0, kTilingKeyBitRBucket1));
}
inline int32_t DecodeCoreClass(int64_t tk) {
    return static_cast<int32_t>(DecodeTilingKeyField(tk,
        kTilingKeyBitCoreClass, kTilingKeyBitCoreClass));
}

// =====================================================================
// TilingData 字段一致性检查 — sanity 用，host UT + kernel runtime 共用
// （多核 / R chunk / cache count 几何关系 host 已校验，这里仅 sanity）
// =====================================================================
inline bool TdSanityRank(int64_t rank) {
    return rank >= 1 && rank <= 8;
}

inline bool TdSanityGammaOuterAxis(int64_t rank, int64_t n) {
    return n >= 0 && n < rank;
}

inline bool TdSanityRChunk(int64_t rChunk, int32_t dtypeX) {
    int64_t expected = PerBufElemsByDtype(dtypeX);
    return rChunk == expected;
}

inline bool TdSanityCacheCount(int64_t cacheCount, int64_t rLoopCntTotal) {
    if (rLoopCntTotal <= 0) return cacheCount == 0;
    if (rLoopCntTotal == 1) return cacheCount == 1;
    // ceil(log2(rLoopCntTotal)) + 1
    int64_t v = rLoopCntTotal - 1;
    int64_t r = 0;
    while (v > 0) { ++r; v >>= 1; }
    return cacheCount == r + 1;
}

inline bool TdSanityIsTailR(int32_t isTailR, int32_t pattern) {
    // 主路径 AR (pattern=0) 必有 isTailR=1；ARA (pattern=1) 必有 isTailR=0
    if (pattern == 0) return isTailR == 1;
    if (pattern == 1) return isTailR == 0;
    return false;
}

inline bool TdSanityBisection(int64_t bisectionPos, int64_t bisectionTail,
                               int64_t rLoopCntTotal) {
    if (rLoopCntTotal <= 0) return true;
    if (bisectionPos < 1 || bisectionPos > rLoopCntTotal) return false;
    return bisectionTail >= 0 && bisectionTail <= bisectionPos;
}

// =====================================================================
// EMPTY 路径子分支识别（与 host 04-tiling §7 一致）
// =====================================================================
inline bool IsEmptyAOnly(int32_t isEmptyA, int32_t isEmptyR) {
    return isEmptyA != 0 && isEmptyR == 0;
}

inline bool IsEmptyROnly(int32_t isEmptyA, int32_t isEmptyR) {
    return isEmptyA == 0 && isEmptyR != 0;
}

inline bool IsEmptyBoth(int32_t isEmptyA, int32_t isEmptyR) {
    return isEmptyA != 0 && isEmptyR != 0;
}

// =====================================================================
// 多核切分子分支识别（usedCoreClass）
// =====================================================================
inline bool IsSingleCore(int32_t usedCoreClass) {
    return usedCoreClass == 0;
}

inline bool IsMultiCore(int32_t usedCoreClass) {
    return usedCoreClass == 1;
}

// =====================================================================
// R_TOTAL_BUCKET 与 cacheCount 联动（04-tiling §4.1 编码）
// =====================================================================
inline int32_t RTotalBucketOfRDiv(int64_t rTotal, int64_t rChunk) {
    if (rTotal <= rChunk)      return 0;
    if (rTotal <= 4 * rChunk)  return 1;
    if (rTotal <= 16 * rChunk) return 2;
    return 3;
}

inline int32_t UsedCoreClassOf(int64_t usedCoreNum) {
    return (usedCoreNum <= 1) ? 0 : 1;
}

// =====================================================================
// DType 字段 → 字节宽度 / VF VL（与 03-budget §1.5 一致）
// =====================================================================
inline int64_t VfVLByDtype(int32_t dtypeX) {
    return (dtypeX == 0) ? 64 : 64;   // 所有 dtype 路径都走 fp32 VF (Cast 升精度后)
}

// =====================================================================
// EMPTY_R 输出值（front-matter empty_r_output_value=NaN for mean）
// =====================================================================
inline uint32_t EmptyROutputBitPattern() {
    // fp32 quiet NaN：0x7FC00000
    return 0x7FC00000u;
}

// =====================================================================
// 总 P 槽位 / cacheBuf / inf_mask 分配规模（debug-only sanity）
// =====================================================================
inline int64_t TotalUbBudgetBytesEst(int64_t perBufElems, int64_t dtypeBytes) {
    // 11 槽 + cacheBuf：约 245 KB（fp16/bf16）或 240 KB（fp32）
    // 与 03-budget §2 合计行一致
    return perBufElems * dtypeBytes * 4   // INBUF_RAW + GAMMA_RAW + OUTBUF_Y + (cast 等价)
         + perBufElems * 4 * 6            // X_CAST_FP32 + GAMMA_EFF + TMP_BUF_0/1 + RSTD + INF_MASK
         + kCacheBufUbSize;
}

inline bool IsUbBudgetWithinLimit(int64_t perBufElems, int64_t dtypeBytes) {
    return TotalUbBudgetBytesEst(perBufElems, dtypeBytes) <=
           (kUbTotalBytes - kCacheBufUbSize);
}

// =====================================================================
// TilingData 字段查询 helpers — 简化 kernel.h 直接访问的复杂度
// =====================================================================
template <int64_t kRank>
inline int64_t GetXStride(const GemmaRmsNormCustTilingData<kRank>* td, int64_t d) {
    return td->xStride[d];
}

template <int64_t kRank>
inline int64_t GetGammaStride(const GemmaRmsNormCustTilingData<kRank>* td, int64_t d) {
    return td->gammaStride[d];
}

template <int64_t kRank>
inline int64_t GetRstdStride(const GemmaRmsNormCustTilingData<kRank>* td, int64_t d) {
    return td->rstdStride[d];
}

template <int64_t kRank>
inline int64_t GetYStride(const GemmaRmsNormCustTilingData<kRank>* td, int64_t d) {
    return td->yStride[d];
}

}  // namespace gemma_rms_norm_cust_kn

#endif  // GEMMA_RMS_NORM_CUST_KERNEL_TILING_STRUCT_H
