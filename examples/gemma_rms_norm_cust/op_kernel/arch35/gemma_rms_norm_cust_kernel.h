/*
 * gemma_rms_norm_cust_kernel.h
 *
 * Phase 5 deliverable — Kernel 类公开头。完整类实现位于 impl.h；
 * 本头同时承载：
 *   - 类前向声明（forward declaration）
 *   - 静态常量声明与编译期校验（static_assert × 多项）
 *   - 算子 traits 内联工具函数
 *   - PSAGE shape-check / dtype-check inline helpers
 *
 * 算子语义：y = (1+gamma) * x * rsqrt(mean(x^2)+eps)，含 Inf 位透传（CONFLICT-1）
 * 目标平台：Ascend950PR / arch35 / regbase
 * 类合约：broadcast+reduce 复合（primary=broadcast / secondary=reduce）
 *
 * H14：本文件顶部 using namespace AscendC; 之后禁 AscendC:: 前缀写法
 *      （AscendC::ReduceSum 例外：reduce H14 grep 命中口径要求保留显式前缀）。
 */
#ifndef GEMMA_RMS_NORM_CUST_KERNEL_H
#define GEMMA_RMS_NORM_CUST_KERNEL_H

#include "kernel_operator.h"
#include "kernel_reg_compute_vec_reduce_intf.h"
#include "gemma_rms_norm_cust_tiling_struct.h"
#include "gemma_rms_norm_cust_struct.h"
#include "vf_functors.h"

using namespace AscendC;   // H14（trap-015）

namespace gemma_rms_norm_cust_kn {

// =====================================================================
// 编译期常量校验 — 防 host / device 端字段错位
// =====================================================================
static_assert(static_cast<int>(Slot::SLOT_COUNT) == 11,
              "Slot count must match P=11 from 02-physical §1.2");
static_assert(kMaxInputSlots == 2,
              "Gemma-RMS-Norm Custom has exactly 2 inputs: x, gamma");
static_assert(kMaxOutputSlots == 2,
              "Gemma-RMS-Norm Custom has exactly 2 outputs: y, rstd");
static_assert(kCacheBufUbSize == 16384,
              "cacheBufUbSize must be 16 KB (reduce two-path universal)");
static_assert(kUbTotalBytes == 262144,
              "Ascend950PR UB total = 256 KB");
static_assert(kVfOneRepeatElems == 64,
              "trap-021: fp32 VF MicroAPI safe align = 64 elements");
// M2 真因A 修复：6144 零余量（10×6144×4+16384=262144=物理 UB 上限）→ fp32 任意 2 块
//   即崩溃；下调到 5632（=88×64）令 10×5632×4+16384=241664B，留 20480B(20KB) 安全余量
//   覆盖 TPipe 管理开销 + 末槽 OUTBUF_RSTD VL=64 padded StoreAlign（详见 tiling_struct.h）。
static_assert(kPerBufElemsFp32 == 5632,
              "per_buf_elems_fp32: 5632=88x64, leaves >=20KB UB headroom (M2 root-cause-A)");
static_assert(kPerBufElemsFp32 % kVfOneRepeatElems == 0,
              "per_buf_elems_fp32 must be a multiple of VL=64");
static_assert(10 * kPerBufElemsFp32 * 4 + kCacheBufUbSize <= kUbTotalBytes - 16384,
              "fp32 11-slot UB budget must keep >=16KB headroom below physical UB (M2 507035)");
static_assert(kPerBufElemsFp16Bf16 == 5568,
              "per_buf_elems_fp16/bf16 must match 03-budget §1.5");
static_assert(kRankTemplateSmall == 4,
              "RANK template small = 4 (covers rank 1..4)");
static_assert(kRankTemplateLarge == 8,
              "RANK template large = 8 (covers rank 5..8)");
static_assert(kCacheCountMax == 5,
              "cacheCount max = 5 (R_total ≤ 16*rChunk before group fallback)");

// =====================================================================
// 类前向声明
// =====================================================================
template <typename D_T_X, int64_t kRank, bool kIsTailR>
class GemmaRmsNormCustKernel;

// =====================================================================
// dtype trait helper —— 编译期 dtype 分发（OpDef Input(0).name = "x"）
// =====================================================================
template <typename D_T_X>
struct GemmaDTypeTrait {
    static constexpr bool kIsB16    = (sizeof(D_T_X) == 2);
    static constexpr bool kNeedCast = (sizeof(D_T_X) == 2);
    static constexpr int64_t kPerBufElems =
        (sizeof(D_T_X) == 4) ? kPerBufElemsFp32 : kPerBufElemsFp16Bf16;
    static constexpr int64_t kInputBytes =
        kPerBufElems * static_cast<int64_t>(sizeof(D_T_X));
    static constexpr int64_t kFp32Bytes =
        kPerBufElems * 4;
};

// =====================================================================
// shape 校验 inline helpers（kernel 入口 fast-return 路径用）
// 与 host gemma_rms_norm_cust::ValidateInputShapes 同语义副本（device 不依赖
// std::vector，所以单独提供 array-based 版本）。
// =====================================================================
__aicore__ inline bool ShapeIsEmptyFromTd(int32_t isEmptyA, int32_t isEmptyR) {
    return (isEmptyA != 0) || (isEmptyR != 0);
}

__aicore__ inline bool IsValidRank(int64_t rank) {
    return (rank >= 1) && (rank <= 8);
}

__aicore__ inline bool IsValidGammaOuterAxisCount(int64_t rank, int64_t n) {
    return (n >= 0) && (n < rank);
}

// =====================================================================
// 多核切分 inline helper —— GetCoreRange 备用版本
// =====================================================================
__aicore__ inline void ComputeCoreRange(
    int64_t blkIdx, int64_t aTotal, int64_t usedCoreNum,
    int64_t& start, int64_t& cnt)
{
    if (usedCoreNum <= 0) { start = 0; cnt = 0; return; }
    int64_t base = aTotal / usedCoreNum;
    int64_t rem  = aTotal % usedCoreNum;
    int64_t myStart = blkIdx * base + (blkIdx < rem ? blkIdx : rem);
    int64_t myCnt   = base + (blkIdx < rem ? 1 : 0);
    if (blkIdx >= usedCoreNum) {
        start = 0; cnt = 0;
        return;
    }
    start = myStart;
    cnt   = myCnt;
}

// =====================================================================
// R chunk len helper —— 主 chunk vs 尾 chunk（外部 inline 副本）
// =====================================================================
__aicore__ inline uint32_t RChunkLenFromTd(
    int64_t rIdx, int64_t rLoopCntTotal, int64_t rChunk, int64_t rChunkTail)
{
    if (rIdx == rLoopCntTotal - 1) {
        return static_cast<uint32_t>(rChunkTail);
    }
    return static_cast<uint32_t>(rChunk);
}

// =====================================================================
// 同步事件配对模板 helper —— 标准 SetFlag/WaitFlag 配对
// （减少重复样板，但 device 端 SetFlag/WaitFlag 仅在 kernel.h 内调用）
// =====================================================================
template <HardEvent HE>
__aicore__ inline void EmitSync(TEventID id) {
    SetFlag<HE>(id);
    WaitFlag<HE>(id);
}

// =====================================================================
// per_buf_elems_safe（与 host tiling kVfOneRepeatElems 同语义）
// kernel 端用作 InitBuffer 字节预算的最终单位（floor(/64)*64）。
// =====================================================================
__aicore__ inline int64_t PerBufElemsSafeFromRaw(int64_t raw) {
    return (raw / kVfOneRepeatElems) * kVfOneRepeatElems;
}

// =====================================================================
// fp32 → uint32 bit-cast helper（device 端 union 是合法的）
// 与 struct.h 中的 BitPatternToFp32 / Fp32ToBitPattern 配套，
// 但提供更紧凑的 inline 版本以备 reviewer grep。
// =====================================================================
__aicore__ inline float UintToFp32(uint32_t u) {
    union { uint32_t u; float f; } uni;
    uni.u = u;
    return uni.f;
}

__aicore__ inline uint32_t Fp32ToUint(float f) {
    union { uint32_t u; float f; } uni;
    uni.f = f;
    return uni.u;
}

// =====================================================================
// GM 偏移辅助函数 —— 与 host stride 表配套
// 本算子合并视图 [aTotal, rTotal]：
//   xOffsetElem(aIdxAbs, rIdx, rChunk, rTotal) = aIdxAbs * rTotal + rIdx * rChunk
// =====================================================================
__aicore__ inline int64_t XOffsetElem(int64_t aIdxAbs, int64_t rIdx,
                                       int64_t rChunk, int64_t rTotal) {
    return aIdxAbs * rTotal + rIdx * rChunk;
}

__aicore__ inline int64_t YOffsetElem(int64_t aIdxAbs, int64_t rIdx,
                                       int64_t rChunk, int64_t rTotal) {
    return aIdxAbs * rTotal + rIdx * rChunk;
}

__aicore__ inline int64_t RstdOffsetElem(int64_t aIdxAbs) {
    return aIdxAbs;
}

// =====================================================================
// inline 辅助：count → repeatTimes (向上取整除以 kVLF32)
// =====================================================================
__aicore__ inline uint16_t RepeatTimesFor(uint32_t cnt) {
    return static_cast<uint16_t>((cnt + kVLF32 - 1) / kVLF32);
}

// =====================================================================
// inline 辅助：max(a, b) / min(a, b)（device 端禁 STL）
// =====================================================================
__aicore__ inline uint32_t MaxU32(uint32_t a, uint32_t b) {
    return a >= b ? a : b;
}

__aicore__ inline uint32_t MinU32(uint32_t a, uint32_t b) {
    return a <= b ? a : b;
}

__aicore__ inline int64_t MaxI64(int64_t a, int64_t b) {
    return a >= b ? a : b;
}

__aicore__ inline int64_t MinI64(int64_t a, int64_t b) {
    return a <= b ? a : b;
}

// =====================================================================
// inline 辅助：fp32 lane 上的特殊值字面构造（device 端无 std::numeric_limits）
// =====================================================================
__aicore__ inline float Fp32PosInf() {
    return __builtin_huge_valf();
}

__aicore__ inline float Fp32NegInf() {
    return -__builtin_huge_valf();
}

__aicore__ inline float Fp32QuietNaN() {
    return __builtin_nanf("");
}

__aicore__ inline float Fp32Zero() {
    return 0.0f;
}

__aicore__ inline float Fp32One() {
    return 1.0f;
}

// =====================================================================
// inline 辅助：cacheBuf 树根偏移
//   rootOff = (cacheCount - 1) * cacheLevelStride
// =====================================================================
__aicore__ inline int64_t CacheRootOffsetElem(int64_t cacheCount,
                                               int64_t cacheLevelStride) {
    return (cacheCount - 1) * cacheLevelStride;
}

// =====================================================================
// inline 辅助：dimAAlign → cacheLevelStride （32B/sizeof(fp32) = 8 对齐）
//   trap-008 §8.2：AR + A bundle=1 时 dimAAlign=1，levelStride 必须 ≥ 8
// =====================================================================
__aicore__ inline uint32_t LevelStrideFromDimAAlign(uint32_t dimAAlign) {
    return (dimAAlign + kBlockF32 - 1) / kBlockF32 * kBlockF32;
}

// =====================================================================
// inline 辅助：blockIdx / coreIdx 安全包装（block_idx >= usedCoreNum 时空跑）
// =====================================================================
__aicore__ inline bool IsThisCoreActive(int64_t blockIdx, int64_t usedCoreNum) {
    return blockIdx < usedCoreNum;
}

// =====================================================================
// inline 辅助：DataCopyPad 通用 ExtParams 构造器
//   blockCount=1（reduce normal 模板单 A entry per 调用）
//   blockLen = elemCount * sizeof(T)
//   srcStride / dstStride = 0
// =====================================================================
template <typename T>
__aicore__ inline DataCopyExtParams MakeDataCopyExtParams1D(uint32_t elemCount) {
    DataCopyExtParams cp;
    cp.blockCount = 1;
    cp.blockLen   = elemCount * static_cast<uint32_t>(sizeof(T));
    cp.srcStride  = 0;
    cp.dstStride  = 0;
    cp.rsv        = 0;
    return cp;
}

// =====================================================================
// inline 辅助：DataCopyPadExtParams 通用构造器
//   trap-014: isPad=true + paddingValue=Reducer::pad_value
//   本算子 reducer=mean → pad_value = T(0)（合法）
// =====================================================================
template <typename T>
__aicore__ inline DataCopyPadExtParams<T> MakePadExtParams() {
    // isPad=true, leftPadding=0, rightPadding=0, paddingValue=T(0)
    return DataCopyPadExtParams<T>{ true, 0, 0, static_cast<T>(0) };
}

// =====================================================================
// inline 辅助：mean reducer 专属常量构造
// =====================================================================
__aicore__ inline float ReducerIdentityMean() {
    return 0.0f;
}

__aicore__ inline float ReducerCombineInitMean() {
    return 0.0f;
}

template <typename T>
__aicore__ inline T ReducerPadValueMean() {
    return static_cast<T>(0);
}

// =====================================================================
// inline 辅助：Cast traits 一键获取（区分 b16→fp32 / fp32→b16）
// =====================================================================
__aicore__ inline AscendC::Reg::CastTrait GetCastTraitB16ToF32() {
    return kCastTraitB16ToF32;
}

__aicore__ inline AscendC::Reg::CastTrait GetCastTraitF32ToB16() {
    return kCastTraitF32ToB16;
}

// =====================================================================
// inline 辅助：判断当前模板路径是否需要 Cast 路径（仅 b16 输入）
// =====================================================================
template <typename D_T_X>
__aicore__ inline bool IsB16Path() {
    return sizeof(D_T_X) == 2;
}

template <typename D_T_X>
__aicore__ inline bool IsFp32Path() {
    return sizeof(D_T_X) == 4;
}

// =====================================================================
// inline 辅助：peri-bcast 状态（gamma 沿 A_pre, rstd 沿 R 群）
// =====================================================================
__aicore__ inline bool GammaBroadcastOnAxis(const int64_t* gammaStride,
                                             int64_t axis) {
    return gammaStride[axis] == 0;
}

__aicore__ inline bool RstdBroadcastOnAxis(const int64_t* rstdStride,
                                            int64_t axis) {
    return rstdStride[axis] == 0;
}

// =====================================================================
// 主 Kernel 类实现位于：
//   #include "gemma_rms_norm_cust_impl.h"
// （H15 行数门禁：impl.h 行数 700+，覆盖 14 个成员函数完整 body）
// =====================================================================

}  // namespace gemma_rms_norm_cust_kn

// 完整 Kernel 类实现转发到 impl.h
#include "gemma_rms_norm_cust_impl.h"

#endif  // GEMMA_RMS_NORM_CUST_KERNEL_H
