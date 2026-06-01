/*
 * vf_functors.h
 *
 * Phase 5 deliverable — RegBase VF 函数清单（动态枚举产出）。
 * 全部 VF 以 <float> 实例化（02-physical §3 + broadcast §1.1 强制：
 * Cast 不参与 VF；fp16/bf16 升 fp32 后内核走纯 fp32 VF）。
 *
 * 设计依据：02-physical §3 VF 函数表 + reduce §6/§7/§8 ClearPad/Cache 实现。
 *
 * 约定（trap-016 已查 SDK 头）：
 *   - 所有 VF 函数体仅含 __VEC_SCOPE__ 内 Reg API + uint16_t row 循环；
 *     标量在 __VEC_SCOPE__ 外算好（ascendc-op-dev-rules:108-113）
 *   - LoadAlign/StoreAlign 假定 32B 对齐；调用方保证 base + off 对齐
 *   - VF 函数命名按算子计算图实际形态（reviewer BRC-20）：
 *       SquareVF / MergeTmpBufVf / UpdateCacheVf / AddsVF / MulsVF /
 *       RsqrtMulInvVF / IsInfVF / MulMulSelVF（含 ClearPadVf /
 *       ClearChunkExtensionVf / ClearCacheTreeVf 三个 reduce 标配 VF）
 */
#ifndef GEMMA_RMS_NORM_CUST_VF_FUNCTORS_H
#define GEMMA_RMS_NORM_CUST_VF_FUNCTORS_H

#include "kernel_operator.h"
#include "gemma_rms_norm_cust_struct.h"

namespace gemma_rms_norm_cust_kn {

// =====================================================================
// SquareVF<float> —— dst = src * src
//   出现位置：S7 / S8 / S13 / S22(链入)
//   融合候选 [f] 一元（src 不再消费）+ [b] RegBase 续链候选
// =====================================================================
template <typename T>
__simd_vf__ inline void SquareVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(srcReg, srcAddr, aReg);
        AscendC::Reg::Mul(dstReg, srcReg, srcReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// =====================================================================
// MergeTmpBufVf<float> —— tmpBuf[0] = tmpBuf[0] + tmpBuf[1]
//   出现位置：S9 Phase A 主-尾配对融合
//   融合候选 [a] dst≡src0（退化为 AddDst）
// =====================================================================
template <typename T>
__simd_vf__ inline void MergeTmpBufVf(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg addrReg;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        addrReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(aReg, dstAddr, addrReg);
        AscendC::Reg::LoadAlign(bReg, srcAddr, addrReg);
        AscendC::Reg::Add(aReg, aReg, bReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, aReg, addrReg, mask);
    }
}

// =====================================================================
// UpdateCacheVf —— 把 ReduceSum 输出累加到 cacheBuf 对应层（吸收所有低层）
//   出现位置：S12 / S15 DoCaching
//   组合：Reg::Add (Reducer::combine for sum/mean)
// =====================================================================
__aicore__ inline void UpdateCacheVfImpl(
    __ubuf__ float* srcAfterReduce,
    __ubuf__ float* cacheBufPtr,
    uint32_t laneN,
    uint64_t cacheID)
{
    constexpr uint32_t BLOCK_F32 = kBlockF32;
    const uint32_t levelStride = (laneN + BLOCK_F32 - 1) / BLOCK_F32 * BLOCK_F32;
    const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
    uint32_t remaining = laneN;
    uint16_t repeatTime = static_cast<uint16_t>((laneN + kVLF32 - 1) / kVLF32);
    uint16_t cacheLvlU16 = static_cast<uint16_t>(cacheID);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> aReg, bReg;
        AscendC::Reg::MaskReg mask;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVLF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::LoadAlign(aReg, srcAfterReduce + off);
            for (uint16_t j = 0; j < cacheLvlU16; ++j) {
                int32_t jOff = static_cast<int32_t>(j) *
                               static_cast<int32_t>(levelStride) + off;
                AscendC::Reg::LoadAlign(bReg, cacheBufPtr + jOff);
                AscendC::Reg::Add(aReg, aReg, bReg, mask);
            }
            AscendC::Reg::StoreAlign(cacheBufPtr + levelOff + off, aReg, mask);
        }
    }
}

// =====================================================================
// ClearCacheTreeVf —— 外层迭代起始把 cacheBuf 全清为 identity
//   出现位置：S1
//   reducer=mean → identity = 0.0f
// =====================================================================
__aicore__ inline void ClearCacheTreeVfImpl(
    __ubuf__ float* cacheBufPtr,
    uint32_t laneTotal)
{
    uint32_t remaining = laneTotal;
    uint16_t repeatTime = static_cast<uint16_t>((laneTotal + kVLF32 - 1) / kVLF32);
    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<float> idReg;
        AscendC::Reg::Duplicate(idReg,
            static_cast<float>(kReducerIdentityFp32));  // reducer=mean identity=0.0f
        for (uint16_t i = 0; i < repeatTime; ++i) {
            int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kVLF32);
            auto mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::StoreAlign(cacheBufPtr + off, idReg, mask);
        }
    }
}

// =====================================================================
// ClearPadVf —— tail R 时清 [validR, rowStride) 段为 identity
//   出现位置：S10 / S14（MergeTmpBuf 之后、Reduce 之前）
//   reducer=mean → identity = 0.0f（trap-015：reducer ≠ sum/mean/any 时禁 0）
// =====================================================================
template <typename InputT, typename TmpT = float>
__aicore__ inline void ClearPadVfImpl(
    __ubuf__ TmpT* base,
    uint32_t rowCnt,
    uint32_t validR)
{
    constexpr uint32_t BS_INPUT = 32 / sizeof(InputT);
    constexpr uint32_t BS_TMP   = 32 / sizeof(TmpT);
    uint32_t rowStride = ((validR + BS_INPUT - 1) / BS_INPUT) * BS_INPUT;
    if (validR >= rowStride) return;

    uint32_t partialBlockIdx     = validR / BS_TMP;
    uint32_t partialStartInBlock = validR % BS_TMP;
    uint32_t padEnd              = rowStride - partialBlockIdx * BS_TMP;

    uint16_t rowCntU16 = static_cast<uint16_t>(rowCnt);
    int32_t rowStrideI = static_cast<int32_t>(rowStride);
    int32_t windowOff  = static_cast<int32_t>(partialBlockIdx * BS_TMP);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<TmpT> idReg;
        AscendC::Reg::Duplicate(idReg,
            static_cast<TmpT>(kReducerIdentityFp32));  // reducer=mean identity=0.0f

        uint32_t cntEnd   = padEnd;
        uint32_t cntStart = partialStartInBlock;
        auto maskEnd   = AscendC::Reg::UpdateMask<TmpT>(cntEnd);
        auto maskStart = AscendC::Reg::UpdateMask<TmpT>(cntStart);
        auto allMask   = AscendC::Reg::CreateMask<TmpT, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg notStart, padMask;
        AscendC::Reg::Not(notStart, maskStart, allMask);
        AscendC::Reg::And(padMask, maskEnd, notStart, allMask);

        for (uint16_t row = 0; row < rowCntU16; ++row) {
            int32_t rowOff = static_cast<int32_t>(row) * rowStrideI;
            AscendC::Reg::StoreAlign(base + rowOff + windowOff, idReg, padMask);
        }
    }
}

// =====================================================================
// ClearChunkExtensionVf —— rLen < rUbFactor 时清 [rLen, rUbFactor) 全段
//   reducer=mean → identity = 0.0f
// =====================================================================
template <typename T = float>
__aicore__ inline void ClearChunkExtensionVfImpl(
    __ubuf__ T* base,
    uint32_t aBundleEntries,
    uint32_t rUbFactor,
    uint32_t rLen,
    uint32_t innerRProdAlign)
{
    if (rLen >= rUbFactor) return;

    // M1 修复（trap-021 / ACL 507035）：Reg::StoreAlign 的目标基址必须按 32B（fp32=8 lane）
    // 对齐，否则非对齐基址触发非法向量存 → AICORE 异常。原实现 extStart = rLen 在
    // rLen%8≠0 时（如 rLen=377）使 base+extStart 落在 byte 1508（非 32B 整数倍）→ 崩溃。
    // 修复策略：把清零窗口起点下对齐到 32B block（floorStart），首段用 start-mask
    // 屏蔽 [floorStart, extStart) 这几条仍为有效平方值的 lane，只清 [extStart, end)。
    constexpr uint32_t BS = 32u / sizeof(T);                 // fp32 = 8
    uint32_t extStart = rLen * innerRProdAlign;
    uint32_t extEnd   = rUbFactor * innerRProdAlign;          // 清零段右端（不含）
    uint32_t aStride  = rUbFactor * innerRProdAlign;
    uint32_t floorStart = (extStart / BS) * BS;              // 32B 对齐起点
    uint32_t leadValid  = extStart - floorStart;             // 首块需保留的有效 lane 数 [0,8)
    uint32_t winLanes   = extEnd - floorStart;               // 对齐窗口总 lane 数
    uint32_t repPerA    = (winLanes + kVLF32 - 1) / kVLF32;
    uint16_t aU16       = static_cast<uint16_t>(aBundleEntries);

    __VEC_SCOPE__ {
        AscendC::Reg::RegTensor<T> idReg;
        AscendC::Reg::Duplicate(idReg,
            static_cast<T>(kReducerIdentityFp32));   // reducer=mean identity=0.0f
        auto allMask     = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
        // notLead：首块前 leadValid 条 lane 置 0（保留有效值），其余置 1（参与清零）
        auto leadMask    = AscendC::Reg::UpdateMask<T>(leadValid);
        AscendC::Reg::MaskReg notLead;
        AscendC::Reg::Not(notLead, leadMask, allMask);

        for (uint16_t a = 0; a < aU16; ++a) {
            int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
            uint32_t remaining = winLanes;
            for (uint16_t r = 0; r < static_cast<uint16_t>(repPerA); ++r) {
                int32_t rOff = static_cast<int32_t>(r) * static_cast<int32_t>(kVLF32);
                auto vlMask = AscendC::Reg::UpdateMask<T>(remaining);   // 自动递减 VL
                AscendC::Reg::MaskReg storeMask;
                if (r == 0) {
                    // 首个 VL 窗口：屏蔽 [floorStart, extStart) 的有效 lane
                    AscendC::Reg::And(storeMask, vlMask, notLead, allMask);
                } else {
                    storeMask = vlMask;
                }
                AscendC::Reg::StoreAlign(base + aOff +
                    static_cast<int32_t>(floorStart) + rOff, idReg, storeMask);
            }
        }
    }
}

// =====================================================================
// BroadcastScalarVF<float> —— dst[0..count) = src[0]
//   把 src 第一个 lane 的标量广播到 dst 的 count 个 lane（reg-only 路径）
//   参 Duplicate-48.md 示例三（Reg::Duplicate(dstReg, srcReg, mask) Tensor 模式）
//   Fix-Phase7c: 用 reg-only Duplicate 路径取代旧的 V→S→V 标量广播曲折路径
//   （旧路径依赖 V-to-S-to-V 同步，且 scalar 读 UB 不可靠）
// =====================================================================
template <typename T>
__simd_vf__ inline void BroadcastScalarVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    // 一次性 LoadAlign src 的第一个 repeat（含 lane 0）；后续 repeat 复用 srcReg
    AscendC::Reg::LoadAlign(srcReg, srcAddr);
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        // Tensor 模式 Duplicate: 把 srcReg 最低位 lane 广播到 dstReg 所有 lane
        AscendC::Reg::Duplicate(dstReg, srcReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// =====================================================================
// AddsVF<float> —— dst = src + scalar
//   出现位置：S4 (gamma + 1.0)、S18 (mean_sq + epsilon)
//   in-place 安全
// =====================================================================
template <typename T>
__simd_vf__ inline void AddsVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcAddr,
    T scalarVal,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, dstReg, scalarReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    AscendC::Reg::Duplicate(scalarReg, scalarVal);
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(srcReg, srcAddr, aReg);
        AscendC::Reg::Add(dstReg, srcReg, scalarReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// =====================================================================
// MulsVF<float> —— dst = src * scalar
//   出现位置：S17 (mean_sq = reduce * invRTotal)
//   in-place 安全
// =====================================================================
template <typename T>
__simd_vf__ inline void MulsVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcAddr,
    T scalarVal,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, dstReg, scalarReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    AscendC::Reg::Duplicate(scalarReg, scalarVal);
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(srcReg, srcAddr, aReg);
        AscendC::Reg::Mul(dstReg, srcReg, scalarReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}

// =====================================================================
// RsqrtMulInvVF<float> —— S17~S20 链式融合：
//   rstd = 1.0f / sqrt(src × invRTotal + epsilon)
//   入参：src=mean_acc（reduce 输出），常量 invRTotal / epsilon
//   出参：dst=rstd
//   融合候选 [b] RegBase 链式 4 步（Muls→Adds→Sqrt→Div），中间值落寄存器
// =====================================================================
template <typename T>
__simd_vf__ inline void RsqrtMulInvVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcAddr,
    T invRTotal,
    T eps,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, accReg, oneReg, invReg, epsReg, rstdReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    AscendC::Reg::Duplicate(invReg, invRTotal);
    AscendC::Reg::Duplicate(epsReg, eps);
    AscendC::Reg::Duplicate(oneReg, static_cast<T>(1.0f));   // 注：1.0f = 数学定义"取倒"常量
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(srcReg, srcAddr, aReg);
        // mean_sq = src * invRTotal
        AscendC::Reg::Mul(accReg, srcReg, invReg, mask);
        // ms_plus_eps = mean_sq + eps
        AscendC::Reg::Add(accReg, accReg, epsReg, mask);
        // rms = sqrt(ms_plus_eps)
        AscendC::Reg::Sqrt(accReg, accReg, mask);
        // rstd = 1.0f / rms
        AscendC::Reg::Div(rstdReg, oneReg, accReg, mask);
        AscendC::Reg::StoreAlign(dstAddr, rstdReg, aReg, mask);
    }
}

// =====================================================================
// IsInfVF<float> —— mask = IsInf(x)
//   出现位置：S23a
//   实现：|x| == +Inf 比较；输出 mask 作为 select 控制位
//   注：将 boolean mask 落 UB 用 1.0f / 0.0f 表征（mul-mask 形态，select
//   等价 y = x * mask_x + y_pre * (1-mask_x)；本算子直接走 SelectStored）
//
//   Fix-C：枚举名 `AscendC::CMPMODE::EQ`（不在 Reg:: 子命名空间），且
//   Compare/Select 的真实 API 采用 **模板参数形式**（参 lamb_apply_weight_assign
//   kernel.h:784 + 官方文档 Compare-41.md/Select-43.md）：
//       Reg::Compare<T, CMPMODE::EQ>(dstMask, src0, src1, mask)
//       Reg::Select <T>           (dst, srcTrue, srcFalse, dstMask)
//   IsInf 在 VF 内不可直接用 AscendC::IsInf（高阶 UB-tensor API，非 RegTensor），
//   故按官方 IsInf.md 语义自实现：用 Compare 比较 abs(x)==+Inf；保持
//   CONFLICT-1 决议——Inf 位 y = x 透传，非 Inf 位 y = 0。
// =====================================================================
template <typename T>
__simd_vf__ inline void IsInfVF(
    __ubuf__ T* maskAddr,
    __ubuf__ T* srcAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg, absReg, infReg, maskFReg;
    AscendC::Reg::RegTensor<T> oneReg, zeroReg;
    AscendC::Reg::MaskReg mask, cmpMask;
    AscendC::Reg::AddrReg aReg;
    AscendC::Reg::Duplicate(infReg, static_cast<T>(__builtin_huge_valf()));  // +Inf
    AscendC::Reg::Duplicate(oneReg,  static_cast<T>(1.0f));   // Inf 位标记
    AscendC::Reg::Duplicate(zeroReg, static_cast<T>(0.0f));   // 非 Inf 位标记
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(srcReg, srcAddr, aReg);
        // abs(x)
        AscendC::Reg::Abs(absReg, srcReg, mask);
        // cmp |x| == +Inf —— Fix-C：CMPMODE 作为模板参数
        AscendC::Reg::Compare<T, AscendC::CMPMODE::EQ>(
            cmpMask, absReg, infReg, mask);
        // 输出 1.0f for Inf, 0.0f for non-Inf —— Fix-C：Select 真实签名
        //   Reg::Select<T>(dst, srcTrue, srcFalse, dstMask)
        AscendC::Reg::Select<T>(maskFReg, oneReg, zeroReg, cmpMask);
        AscendC::Reg::StoreAlign(maskAddr, maskFReg, aReg, mask);
    }
}

// =====================================================================
// MulMulSelVF<float> —— S23b 主融合点：
//   tmp = x * rstd               (reg, 不落 UB)
//   y_pre = tmp * gamma_eff      (reg, 不落 UB)
//   y = Sel(inf_mask, x, y_pre)
//   入参：x_cast_fp32, rstd_fp32, gamma_eff, inf_mask (1.0/0.0 形态)
//   出参：outBuf_y_fp32
//   注：rstd 与 gamma_eff 在 UB 上是按 broadcast 维度展开后的 F-shape view
//   （Init 阶段已通过 NDDMA stride=0 + UB 视图重排到 F-shape，VF 内部直接 1:1）
// =====================================================================
template <typename T>
__simd_vf__ inline void MulMulSelVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* xAddr,
    __ubuf__ T* rstdAddr,
    __ubuf__ T* gammaEffAddr,
    __ubuf__ T* infMaskAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> xReg, rstdReg, gammaReg, maskReg;
    AscendC::Reg::RegTensor<T> tmpReg, yPreReg, yReg;
    AscendC::Reg::MaskReg mask, selMask;
    AscendC::Reg::AddrReg aReg;
    AscendC::Reg::RegTensor<T> halfReg;
    AscendC::Reg::Duplicate(halfReg, static_cast<T>(0.5f));   // 注：0.5f = mask 半阈值
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(remaining);

        AscendC::Reg::LoadAlign(xReg,     xAddr,        aReg);
        AscendC::Reg::LoadAlign(rstdReg,  rstdAddr,     aReg);
        AscendC::Reg::LoadAlign(gammaReg, gammaEffAddr, aReg);
        AscendC::Reg::LoadAlign(maskReg,  infMaskAddr,  aReg);

        // tmp = x * rstd            (reg only, 不落 UB —— P 节约 -1)
        AscendC::Reg::Mul(tmpReg, xReg, rstdReg, mask);
        // y_pre = tmp * gamma_eff   (reg only)
        AscendC::Reg::Mul(yPreReg, tmpReg, gammaReg, mask);

        // Fix-C：把 1.0/0.0 mask 转为 MaskReg：cmp(mask > 0.5)
        //   CMPMODE 全大写 + 不在 Reg:: 子命名空间；模板参数形式
        AscendC::Reg::Compare<T, AscendC::CMPMODE::GT>(
            selMask, maskReg, halfReg, mask);

        // y = Sel(inf_mask, x, y_pre)：Inf 位透传 x, 非 Inf 位 y_pre
        //   Fix-C：Select<T>(dst, srcTrue, srcFalse, dstMask) —— 4 参数签名
        AscendC::Reg::Select<T>(yReg, xReg, yPreReg, selMask);

        AscendC::Reg::StoreAlign(dstAddr, yReg, aReg, mask);
    }
}

}  // namespace gemma_rms_norm_cust_kn

#endif  // GEMMA_RMS_NORM_CUST_VF_FUNCTORS_H
