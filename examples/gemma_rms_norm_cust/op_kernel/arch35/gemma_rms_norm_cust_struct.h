/*
 * gemma_rms_norm_cust_struct.h
 *
 * Phase 5 deliverable — TilingKey schema + Slot 编号 + Reducer 占位符替换。
 *
 * 设计依据：
 *   - 04-tiling §4.2 EncodeTilingKey 6 维度
 *   - 02-physical §1.2 12 buf 选型表 + Slot 命名
 *   - 01-semantics front-matter reducer=mean / identity=0.0f / pad_value=D_T(0)
 *
 * reduce 类合约 H2：TilingKey 仅 isTailR 单 bool；其他维度（dtype / RANK 等）
 * 走框架 DTYPE 注入 + 模板特化承担；本头同时保留 broadcast 类合约 RANK
 * 模板分档支持（dispatch by template<RANK>）。
 */
#ifndef GEMMA_RMS_NORM_CUST_STRUCT_H
#define GEMMA_RMS_NORM_CUST_STRUCT_H

// Phase 5 v4 Fix-A：本头文件同时被 host (op_host/gemma_rms_norm_cust_tiling.cpp)
// 与 device (op_kernel/gemma_rms_norm_cust.cpp) 包含。
//   - device 路径需要 kernel_operator.h（__aicore__ / TBuf 等）
//   - host 路径仅需要 template_argument.h（TPL 宏 + GET_TPL_TILING_KEY）
// 通过 __CCE_AICORE__ / __DAV_C220__ 等 device 编译宏区分。
#if defined(__CCE_AICORE__) || defined(__DAV_C220__) || defined(__DAV_C310__) || defined(__DAV_M350__) || defined(ASCENDC_CPU_DEBUG)
#include "kernel_operator.h"
#endif
// Fix-A：ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_BOOL_DECL / ASCENDC_TPL_SEL 等
// tiling template_argument 宏定义来自此 header；参 adam_cust struct.h:18。
#include "ascendc/host_api/tiling/template_argument.h"

// =====================================================================
// TilingKey schema (Phase 5 v4) —— RANK × isTailR 双维度并集
//
// Fix-A 修正：原单维度 isTailR（2 档）与 host op_host EncodeTilingKey 9-bit
// 拼装不一致 → runtime 找不到 binary（aclnnGemmaRmsNormCust 返回 361001）。
// 改为 RANK ∈ {4, 8} + isTailR ∈ {0, 1} 双维度并集（4 binary），由
// host 端 GET_TPL_TILING_KEY(RANK, isTailR) 写 SetTilingKey，与本表完全对齐。
//
// 其他维度（dtype / rTotalBucket / usedCoreClass / isEmptyTensor）走：
//   - dtype: OpDef Input(0) DataType 列表自动派发（DTYPE_X 别名注入）
//   - 其余：TilingData 字段下发，kernel 端运行期 if 分支处理
//
// OpName 必须用 `GemmaRmsNormCust`（与 OpDef::OP_ADD(GemmaRmsNormCust) 严格一致）
// =====================================================================
#ifndef GEMMA_RMS_NORM_CUST_RANK_4
#define GEMMA_RMS_NORM_CUST_RANK_4 4
#endif
#ifndef GEMMA_RMS_NORM_CUST_RANK_8
#define GEMMA_RMS_NORM_CUST_RANK_8 8
#endif

ASCENDC_TPL_ARGS_DECL(GemmaRmsNormCust,
    ASCENDC_TPL_UINT_DECL(RANK, 8, ASCENDC_TPL_UI_LIST,
        GEMMA_RMS_NORM_CUST_RANK_4, GEMMA_RMS_NORM_CUST_RANK_8),
    ASCENDC_TPL_BOOL_DECL(isTailR, 0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(  // (RANK=4, isTailR=0) — ARA 兜底 + RANK 4
        ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, GEMMA_RMS_NORM_CUST_RANK_4),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0)),
    ASCENDC_TPL_ARGS_SEL(  // (RANK=4, isTailR=1) — AR 主路径 + RANK 4
        ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, GEMMA_RMS_NORM_CUST_RANK_4),
        ASCENDC_TPL_BOOL_SEL(isTailR, 1)),
    ASCENDC_TPL_ARGS_SEL(  // (RANK=8, isTailR=0) — ARA 兜底 + RANK 8
        ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, GEMMA_RMS_NORM_CUST_RANK_8),
        ASCENDC_TPL_BOOL_SEL(isTailR, 0)),
    ASCENDC_TPL_ARGS_SEL(  // (RANK=8, isTailR=1) — AR 主路径 + RANK 8
        ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, GEMMA_RMS_NORM_CUST_RANK_8),
        ASCENDC_TPL_BOOL_SEL(isTailR, 1)));

// =====================================================================
// 以下为 device-only 代码（依赖 __aicore__ / __ubuf__ / TBuf 等 kernel_operator API），
// host TU 仅需 TPL_ARGS_DECL/SEL 即可（Fix-A）。
// =====================================================================
#if defined(__CCE_AICORE__) || defined(__DAV_C220__) || defined(__DAV_C310__) || defined(__DAV_M350__) || defined(ASCENDC_CPU_DEBUG)

// =====================================================================
// UB slot 编号 —— 与 02-physical §1.2 12 buf 表对齐
// =====================================================================
namespace gemma_rms_norm_cust_kn {

enum class Slot : int {
    INBUF_RAW       = 0,  // CopyIn raw (InputT)：TQue VECIN, DB
    X_CAST_FP32     = 1,  // x 升 fp32 (fp16/bf16 路径)：TQue VECCALC, DB
    GAMMA_RAW       = 2,  // gamma raw (InputT)：TQue VECIN，单缓冲
    GAMMA_EFF       = 3,  // gamma_cast + gamma_eff 共槽（in-place）：TBuf
    TMP_BUF_0       = 4,  // Phase A 主块 / Phase B 单块：TBuf
    TMP_BUF_1       = 5,  // Phase A 尾块 / Reduce 输出：TBuf
    CACHE_BUF       = 6,  // bisection cache tree：TBuf
    RSTD_FP32       = 7,  // reduce 后 rstd 驻 UB：TBuf
    INF_MASK        = 8,  // CONFLICT-1：IsInf 输出 mask（uint8 → fp32 复用 buf）
    OUTBUF_Y        = 9,  // y 输出 TQue VECOUT, DB
    OUTBUF_RSTD     = 10, // rstd 输出 TQue VECOUT, DB
    SLOT_COUNT      = 11,
};

// Reducer 字面值（占位符替换，front-matter reducer=mean）
// identity = 0.0f, pad_value = 0 (D_T)
constexpr float kReducerIdentityFp32 = 0.0f;

// =====================================================================
// VL（单 VF repeat 处理元素数）—— fp32 路径
//   AscendC::GetVecLen() / sizeof(float) 在 arch35 上等于 64
//   trap-021 强制 VF MicroAPI 64-元素安全对齐
// =====================================================================
constexpr uint32_t kVLF32 = 64;
constexpr uint32_t kBlockF32 = 32 / sizeof(float);   // = 8

// =====================================================================
// CastTrait（trap-022：扩精度 NONE / 缩精度 RINT；bf16 缩精度强制 RINT）
// =====================================================================
static constexpr AscendC::Reg::CastTrait kCastTraitB16ToF32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_NONE
};

static constexpr AscendC::Reg::CastTrait kCastTraitF32ToB16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};

// =====================================================================
// Reducer 占位符替换记录（front-matter reducer=mean / needs_bisection=true）
//   identity         = 0.0f
//   pad_value        = D_T(0)
//   combine          = Reg::Add (sum/mean 共享)
//   post_op          = mul_invRTotal (mean 专属)
//   needs_bisection  = true (走 Phase A/B + cache tree)
// 详见 design/01-semantics.md front-matter + design/05-hold-law.md §6。
// =====================================================================
constexpr float kReducerPadValueFp32 = 0.0f;   // 与 identity 等值（mean 合法）

// =====================================================================
// 各 slot 字节预算 inline helper（与 03-budget §2 一致）
//   slot_bytes(slot, perBufElems, sizeof(D_T_X))
// =====================================================================
template <typename D_T_X>
__aicore__ inline int64_t SlotBytes(Slot s, int64_t perBufElems) {
    const int64_t fp32Bytes = perBufElems * 4;
    const int64_t inputBytes = perBufElems * static_cast<int64_t>(sizeof(D_T_X));
    switch (s) {
        case Slot::INBUF_RAW:     return inputBytes;
        case Slot::X_CAST_FP32:   return fp32Bytes;
        case Slot::GAMMA_RAW:     return inputBytes;
        case Slot::GAMMA_EFF:     return fp32Bytes;
        case Slot::TMP_BUF_0:     return fp32Bytes;
        case Slot::TMP_BUF_1:     return fp32Bytes;
        case Slot::CACHE_BUF:     return kCacheBufUbSize;
        case Slot::RSTD_FP32:     return fp32Bytes;
        case Slot::INF_MASK:      return fp32Bytes;
        case Slot::OUTBUF_Y:      return inputBytes;
        case Slot::OUTBUF_RSTD:   return fp32Bytes;
        case Slot::SLOT_COUNT:    return 0;
    }
    return 0;
}

// =====================================================================
// CeilDiv / CeilAlign / FloorAlign — kernel-side inline helpers
// 与 host tiling 同语义；device 端禁 std::math（trap-008）
// =====================================================================
__aicore__ inline int64_t KnCeilDiv(int64_t a, int64_t b) {
    return (b <= 0) ? 0 : (a + b - 1) / b;
}

__aicore__ inline int64_t KnCeilAlign(int64_t v, int64_t alignElems) {
    if (alignElems <= 0) return v;
    return KnCeilDiv(v, alignElems) * alignElems;
}

__aicore__ inline int64_t KnFloorAlign(int64_t v, int64_t alignElems) {
    if (alignElems <= 0) return v;
    return (v / alignElems) * alignElems;
}

// 32B 对齐元素数（fp32 = 8 lane；fp16/bf16 = 16 lane）
template <typename T>
__aicore__ inline int64_t KnAlignElemsFor() {
    return 32 / static_cast<int64_t>(sizeof(T));
}

// VL（VF MicroAPI 单 repeat 处理元素数）— 各 dtype 子模板
template <typename T>
__aicore__ inline uint32_t KnVL() {
    return static_cast<uint32_t>(64);   // arch35 GetVecLen=256B / sizeof(fp32)=64
}

// =====================================================================
// EMPTY / TilingKey 状态查询 inline（kernel 入口短路用）
//   isEmptyA / isEmptyR / isTailR / pattern → 与 host TilingData 同字段
// =====================================================================
__aicore__ inline bool IsEmptyA(int32_t flag) { return flag != 0; }
__aicore__ inline bool IsEmptyR(int32_t flag) { return flag != 0; }
__aicore__ inline bool IsTailRFlag(int32_t flag) { return flag == 1; }
__aicore__ inline bool IsPatternARA(int32_t flag) {
    return flag == static_cast<int32_t>(GemmaRmsPattern::kARA);
}
__aicore__ inline bool IsDtypeFp32(int32_t flag) {
    return flag == static_cast<int32_t>(GemmaRmsDType::kFp32);
}
__aicore__ inline bool IsDtypeBf16(int32_t flag) {
    return flag == static_cast<int32_t>(GemmaRmsDType::kBf16);
}
__aicore__ inline bool IsDtypeFp16(int32_t flag) {
    return flag == static_cast<int32_t>(GemmaRmsDType::kFp16);
}

// =====================================================================
// fp32 bit pattern → float（device 端无 union 限制；C++ 联合是合法的）
// host tiling 把 invRTotal / epsilon 用 uint32_t bit pattern 入 TilingData，
// kernel 通过此 helper 还原为 float。
// =====================================================================
__aicore__ inline float BitPatternToFp32(uint32_t u) {
    union { uint32_t u; float f; } uni;
    uni.u = u;
    return uni.f;
}

__aicore__ inline uint32_t Fp32ToBitPattern(float f) {
    union { uint32_t u; float f; } uni;
    uni.f = f;
    return uni.u;
}

// =====================================================================
// CalLog2 / FindNearestPower2 inline helpers
// （bisection 用，cacheCount 推导）
// =====================================================================
__aicore__ inline int64_t KnCalLog2(int64_t v) {
    int64_t r = 0;
    while (v > 1) { v >>= 1; ++r; }
    return r;
}

__aicore__ inline int64_t KnFindNearestPower2(int64_t v) {
    if (v <= 1) return 1;
    int64_t r = 1;
    while ((r << 1) <= v) r <<= 1;
    return r;
}

__aicore__ inline int64_t KnComputeCacheLevelStride(int64_t dimAAlign) {
    return KnCeilAlign(dimAAlign, kBlockF32);
}

// =====================================================================
// dtype-aware UB 槽位字节预算 helpers
//   按 02-physical §5 / 03-budget §2 表给出每槽字节预算
// =====================================================================
__aicore__ inline int64_t InBufRawBytes(int64_t perBufElems, int64_t inputDtypeBytes) {
    return perBufElems * inputDtypeBytes;
}

__aicore__ inline int64_t XCastFp32Bytes(int64_t perBufElems) {
    return perBufElems * 4;
}

__aicore__ inline int64_t GammaRawBytes(int64_t perBufElems, int64_t inputDtypeBytes) {
    return perBufElems * inputDtypeBytes;
}

__aicore__ inline int64_t GammaEffBytes(int64_t perBufElems) {
    return perBufElems * 4;
}

__aicore__ inline int64_t TmpBufBytes(int64_t perBufElems) {
    return perBufElems * 4;
}

__aicore__ inline int64_t CacheBufBytes() {
    return kCacheBufUbSize;   // 16 KB 两路通用常量
}

__aicore__ inline int64_t RstdFp32Bytes(int64_t perBufElems) {
    return perBufElems * 4;
}

__aicore__ inline int64_t InfMaskBytes(int64_t perBufElems) {
    return perBufElems * 4;   // uint8 模式时可下调到 perBufElems * 1；本算子按 fp32 mask
}

__aicore__ inline int64_t OutBufYBytes(int64_t perBufElems, int64_t outputDtypeBytes) {
    return perBufElems * outputDtypeBytes;
}

__aicore__ inline int64_t OutBufRstdBytes(int64_t perBufElems) {
    return perBufElems * 4;
}

// =====================================================================
// UB 总占用估算（kernel 端 sanity check 用，与 host 03-budget §1.5 一致）
// =====================================================================
__aicore__ inline int64_t EstimateTotalUbBytes(int64_t perBufElems,
                                                int64_t inputDtypeBytes) {
    return InBufRawBytes(perBufElems, inputDtypeBytes)
         + XCastFp32Bytes(perBufElems)
         + GammaRawBytes(perBufElems, inputDtypeBytes)
         + GammaEffBytes(perBufElems)
         + TmpBufBytes(perBufElems) * 2
         + CacheBufBytes()
         + RstdFp32Bytes(perBufElems)
         + InfMaskBytes(perBufElems)
         + OutBufYBytes(perBufElems, inputDtypeBytes)
         + OutBufRstdBytes(perBufElems);
}

// =====================================================================
// VL/repeatTime helpers — fp32 路径 VL=64, b16 路径不直接走 VF（Cast 不参与）
// =====================================================================
__aicore__ inline uint16_t RepeatTimesFp32(uint32_t count) {
    return static_cast<uint16_t>((count + kVLF32 - 1) / kVLF32);
}

__aicore__ inline uint32_t RoundUpToVL(uint32_t count) {
    return ((count + kVLF32 - 1) / kVLF32) * kVLF32;
}

// =====================================================================
// 字面值常量构造（VF 内 Reg::Duplicate 入参参考）
//   gamma + 1.0：1.0f 是 Gemma 公式中的"+1"常量
//   epsilon：来自 host TilingData fp32 字段（默认 1e-6）
//   inv_RTotal：来自 host TilingData fp32 字段（= 1 / R_total）
// =====================================================================
__aicore__ inline float OneFp32() { return 1.0f; }
__aicore__ inline float HalfFp32() { return 0.5f; }
__aicore__ inline float ZeroFp32() { return 0.0f; }
__aicore__ inline float NegOneFp32() { return -1.0f; }

// =====================================================================
// DataCopyPad 常用 ExtParams 构造（reduce normal 模板单 A entry per 调用）
// =====================================================================
__aicore__ inline AscendC::DataCopyExtParams CopyExtParams1D(uint32_t elemCount,
                                                              uint32_t elemBytes) {
    AscendC::DataCopyExtParams cp;
    cp.blockCount = 1;
    cp.blockLen   = elemCount * elemBytes;
    cp.srcStride  = 0;
    cp.dstStride  = 0;
    cp.rsv        = 0;
    return cp;
}

// =====================================================================
// 调试辅助：dump UB 槽位地址（kernel 端无 printf；保留接口便于离线检查）
// =====================================================================
template <typename T>
__aicore__ inline __ubuf__ T* GetSlotPhyAddr(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf) {
    return reinterpret_cast<__ubuf__ T*>(buf.template Get<T>().GetPhyAddr());
}

// =====================================================================
// 槽位标签转字符串（debug only；device 端禁 printf 但保留 API 完整性）
// =====================================================================
__aicore__ inline int32_t SlotToInt(Slot s) {
    return static_cast<int32_t>(s);
}

}  // namespace gemma_rms_norm_cust_kn

#endif  // device-only block

#endif  // GEMMA_RMS_NORM_CUST_STRUCT_H
