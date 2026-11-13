/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file weight_quant_batch_matmul_v2_asw_vc_vec.h
 * \brief ASW-VC 模板的 vector 反量化模块（A16W4 pergroup，weight FRACTAL_NZ），
 *        面向 1952 CV 耦合架构（MIXCORE，C:V=1:1）：与 cube 计算同核发射，
 *        仅使用核内硬事件同步，无 AIV/AIC 跨核 flag。
 *        数据流（单个 L1 chunk）：
 *        MTE2: GM(int4 NZ 块条带) -> UB低bit区；GM(scale/offset 行段) -> UB scale/offset区
 *        V:    VF: UNPACK4解包 -> S4->F16 Cast -> Add(group offset, 可选) -> Mul(group scale)
 *              -> NZ 布局写 UB staging（K 尾块 pad 行置零）
 *        MTE3: UB staging -> L1(TSCM) B 区（与 LoadData2D 期望的紧凑 NZ 布局一致）
 *        布局约定（bTrans=false，逻辑 (K, N)）：
 *        GM NZ: (n1, k1, k0, n0)，n1 最外层，固定 n1 后 K 条带连续（128B/块）
 *        L1 B:  (n1, k, n0)，本 chunk 紧凑布局，元素偏移 = n1 * CeilAlign(curK,16)*16 + k*16 + n0
 */

#pragma once

#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "weight_quant_batch_matmul_v2_vf.h"
#include "tool_arch35.h"
#include "../weight_quant_batch_matmul_v2_constant.h"
#include "../tool.h"

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

using AscendC::BLOCK_CUBE;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPadExtParams;
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::ONE_BLK_SIZE;
using AscendC::SetFlag;
using AscendC::TPosition;
using AscendC::WaitFlag;
namespace Reg = AscendC::Reg;

namespace WeightQuantBatchMatmulV2::Arch35 {

// 反量化流水核内 HardEvent flag id（与 cube 侧 flag 分属不同事件类型，互不冲突）
constexpr uint16_t ASWVC_EVT_MTE2_V = 0;         // MTE2 搬运完成（瞬态 set+wait）
constexpr uint16_t ASWVC_EVT_V_MTE2_BUF0 = 1;    // 低bit/scale 双 buffer 的 V 读完释放
constexpr uint16_t ASWVC_EVT_V_MTE2_BUF1 = 2;
constexpr uint16_t ASWVC_EVT_V_MTE3 = 3;         // V 写完 staging（瞬态 set+wait）
constexpr uint16_t ASWVC_EVT_MTE3_V_STAGING = 4; // MTE3 搬完 staging 释放
// 单个 256B 向量覆盖 8 个 k 行 x 16 个 n 列
constexpr uint64_t ASWVC_K_ROWS_PER_VEC = 8;
// 每个 k 行 16 个 int4 = 8 字节
constexpr uint64_t ASWVC_BYTES_PER_KROW_INT4 = 8;
// 向量指令作用域标记（CANN 头文件提供；本地兜底为普通作用域）
#ifndef __VEC_SCOPE__
#define __VEC_SCOPE__
#endif

// dav-510r2 后端不支持位宽大于32的除法；K/N方向取值均小于 2^32，统一降位到uint32再除
__aicore__ inline uint32_t DivAsU32(uint64_t a, uint64_t b) 
{
    ASCENDC_ASSERT(b != 0, { KERNEL_LOG(KERNEL_ERROR, "Division by zero error!");});
    return static_cast<uint32_t>(a) / static_cast<uint32_t>(b);
}

__aicore__ inline uint32_t CeilDivAsU32(uint64_t a, uint64_t b) 
{
    return DivAsU32(a + b - 1, b);
}

template <typename xType, typename wType, bool hasAntiQuantOffset>
__aicore__ inline void ASWVCAntiQuantInt4NzPergroupVf(uint64_t n1Cnt, uint64_t kAlignCur, uint64_t kGmOffset,
                                                     uint64_t groupSize, uint64_t scaleRowPitch,
                                                     __local_mem__ int8_t* weightLowBitAddr,
                                                     __local_mem__ xType* scaleF16Addr,
                                                     __local_mem__ xType* offsetF16Addr,
                                                     __local_mem__ xType* weightF16Addr)
{
    using WRegT = typename RegTensorActualT<wType>::T;
    static constexpr Reg::CastTrait castTraitS4ToF16 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                        Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    __VEC_SCOPE__
    {
        Reg::RegTensor<xType> scaleVreg;
        Reg::RegTensor<xType> offsetVreg;
        Reg::RegTensor<WRegT> wS4Vreg;
        Reg::RegTensor<xType> wF16Vreg;
        Reg::MaskReg maskAll = Reg::CreateMask<xType, Reg::MaskPattern::ALL>();
        uint64_t gLo = DivAsU32(kGmOffset, groupSize); // 本 chunk 覆盖的首个 group 行号
        for (uint16_t n1Idx = 0; n1Idx < n1Cnt; ++n1Idx) {
            uint64_t kPos = 0;
            while (kPos < kAlignCur) {
                // group 边界为 groupSize 的整数倍（绝对 K），向量内 8 个 k 行不会跨 group
                uint64_t groupRow = DivAsU32(kGmOffset + kPos, groupSize) - gLo;
                uint64_t segEnd = Min(kAlignCur, (gLo + groupRow + 1) * groupSize - kGmOffset);
                // DIST_BLK：读取 16 个 n 的该 group scale，广播到 256B 向量
                Reg::DataCopy<xType, Reg::LoadDist::DIST_BLK>(
                    scaleVreg, scaleF16Addr + groupRow * scaleRowPitch + n1Idx * BLOCK_CUBE);
                if constexpr (hasAntiQuantOffset) {
                    // offset 与 scale 同为 pergroup 行段 [G, N]，按相同方式广播
                    Reg::DataCopy<xType, Reg::LoadDist::DIST_BLK>(
                        offsetVreg, offsetF16Addr + groupRow * scaleRowPitch + n1Idx * BLOCK_CUBE);
                }
                for (; kPos < segEnd; kPos += ASWVC_K_ROWS_PER_VEC) {
                    // 128 个 int4（8 k行 x 16 n列）= 64 字节连续
                    Reg::DataCopy<WRegT, Reg::LoadDist::DIST_UNPACK4_B8>(
                        wS4Vreg,
                        (__local_mem__ WRegT*)(weightLowBitAddr + n1Idx * kAlignCur * ASWVC_BYTES_PER_KROW_INT4 +
                                               kPos * ASWVC_BYTES_PER_KROW_INT4));
                    Reg::Cast<xType, WRegT, castTraitS4ToF16>(wF16Vreg, wS4Vreg, maskAll);
                    if constexpr (hasAntiQuantOffset) {
                        // ANTIQUANT(weight) = (weight + offset) * scale
                        Reg::Add(wF16Vreg, wF16Vreg, offsetVreg, maskAll);
                    }
                    Reg::Mul(wF16Vreg, wF16Vreg, scaleVreg, maskAll);
                    // NZ 布局写 staging：n1 块外层（每块 kAlignCur*16 个元素）、k 行主序、n0 内层
                    Reg::DataCopy<xType, Reg::StoreDist::DIST_NORM_B16>(
                        weightF16Addr + n1Idx * kAlignCur * BLOCK_CUBE + kPos * BLOCK_CUBE, wF16Vreg, maskAll);
                }
            }
        }
    }
}

template <typename xType, typename wType, typename scaleType, bool hasAntiQuantOffset>
class WeightQuantBatchMatmulV2ASWVCVecCompute {
public:
    __aicore__ inline WeightQuantBatchMatmulV2ASWVCVecCompute() {}

    __aicore__ inline void Init(const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams* tiling);
    __aicore__ inline void UpdateGlobalAddr(GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset,
                                            wqbmmv2_tiling::L2CacheMode l2CacheDisable);
    // 产出一个 L1 chunk：nOffset 为本 tile 的 n 起始（16 对齐），singleN 为条带宽度
    __aicore__ inline void DequantChunk(const LocalTensor<xType>& bL1, uint64_t bL1BufElems, uint64_t l1BufId,
                                        uint64_t kGmOffset, uint64_t curK, uint64_t nOffset, uint64_t singleN,
                                        uint64_t batchBOffset);

private:
    __aicore__ inline void CopyWeightNzGmToUb(uint64_t kGmOffset, uint64_t kAlignCur, uint64_t nStart, uint64_t nLen,
                                              uint64_t batchBOffset);
    // scale/offset 的 GM 布局一致（pergroup 行段 [G, N]），共用搬运逻辑
    __aicore__ inline void CopyScaleOffsetGmToUb(const GlobalTensor<scaleType>& paramGlobal,
                                                 const LocalTensor<scaleType>& ubParam, uint64_t kGmOffset,
                                                 uint64_t curK, uint64_t nStart, uint64_t nLen);
    __aicore__ inline void CopyScaleGmToUb(uint64_t kGmOffset, uint64_t curK, uint64_t nStart, uint64_t nLen);
    __aicore__ inline void CopyOffsetGmToUb(uint64_t kGmOffset, uint64_t curK, uint64_t nStart, uint64_t nLen);

    const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams* tiling_ = nullptr;
    GlobalTensor<wType> wGlobal_;
    GlobalTensor<scaleType> scaleGlobal_;
    GlobalTensor<scaleType> offsetGlobal_;

    LocalTensor<int8_t> ubWeightLowBit_; // int4 原文（NZ 块布局），双 buffer
    LocalTensor<scaleType> ubScale_;     // scale 行段，双 buffer
    LocalTensor<scaleType> ubOffset_;    // offset 行段（hasAntiQuantOffset 时分配），双 buffer
    LocalTensor<xType> ubWeightF16_;     // 反量化结果 staging（紧凑 NZ），单 buffer

    uint64_t kL1_ = 1;          // A/B 在 L1 单 buffer 的 K 长度（与 cube 侧 InitMmad 一致）
    uint64_t groupSize_ = 1;
    uint64_t nSize_ = 1;
    uint64_t kAlignTotal_ = 16; // CeilAlign(k, 16)，NZ GM 的 k1 维块数
    uint64_t nAlignTotal_ = 16; // CeilAlign(n, 16)，NZ GM 的 n1 维块数
    uint64_t nMax_ = 16;        // 本核 V 流水处理的最大 n 宽度（16 对齐），用于 UB 定容
    uint64_t scaleSingleElems_ = 0; // scale 单 buffer 元素数
    uint64_t vecLoopCnt_ = 0;   // chunk 计数，驱动 UB buffer 轮转
};

template <typename xType, typename wType, typename scaleType, bool hasAntiQuantOffset>
__aicore__ inline void WeightQuantBatchMatmulV2ASWVCVecCompute<xType, wType, scaleType, hasAntiQuantOffset>::Init(
    const wqbmmv2_tiling::WeightQuantBatchMatmulV2ASWVCTilingDataParams* tiling)
{
    tiling_ = tiling;
    uint64_t baseN = tiling_->baseN;
    uint64_t baseK = tiling_->baseK;
    // 与 cube 侧 InitMmad 保持一致：kL1_ 取 stepKa/stepKb 较小者
    uint64_t stepKa = static_cast<uint64_t>(tiling_->stepKa);
    uint64_t stepKb = static_cast<uint64_t>(tiling_->stepKb);
    kL1_ = (stepKa < stepKb ? stepKa : stepKb) * baseK;
    groupSize_ = tiling_->groupSize;
    nSize_ = tiling_->n;
    kAlignTotal_ = CeilAlign(static_cast<uint64_t>(tiling_->k), BLOCK_CUBE);
    nAlignTotal_ = CeilAlign(nSize_, BLOCK_CUBE);

    // CV 耦合单核：本核 V 流水处理当前 tile 的整条权重条带，n 宽度上界为 baseN 的 16 对齐
    nMax_ = CeilAlign(baseN, BLOCK_CUBE);
    // 一个 chunk 覆盖的最多 group 行数（chunk 起点可能不在 group 边界，+1 兜底）
    scaleSingleElems_ = (CeilDivAsU32(kL1_, groupSize_) + 1) * nMax_;

    // UB 布局（字节）：[F16 staging][int4 低bit x2][scale x2][offset x2（hasAntiQuantOffset 时）]
    uint64_t offset = 0;
    uint64_t f16StageBytes = nMax_ * kL1_ * sizeof(xType);
    ubWeightF16_ = LocalTensor<xType>(TPosition::LCM, offset, f16StageBytes);
    offset += f16StageBytes;
    uint64_t lowBitBytes = DOUBLE_BUFFER_NUM * (nMax_ * kL1_ / 2); // int4 每 2 元素 1 字节
    ubWeightLowBit_ = LocalTensor<int8_t>(TPosition::LCM, offset, lowBitBytes);
    offset += lowBitBytes;
    uint64_t scaleBytes = DOUBLE_BUFFER_NUM * scaleSingleElems_ * sizeof(scaleType);
    ubScale_ = LocalTensor<scaleType>(TPosition::LCM, offset, scaleBytes);
    offset += scaleBytes;
    if constexpr (hasAntiQuantOffset) {
        ubOffset_ = LocalTensor<scaleType>(TPosition::LCM, offset, scaleBytes);
    }
    vecLoopCnt_ = 0;
}

template <typename xType, typename wType, typename scaleType, bool hasAntiQuantOffset>
__aicore__ inline void
WeightQuantBatchMatmulV2ASWVCVecCompute<xType, wType, scaleType, hasAntiQuantOffset>::UpdateGlobalAddr(
    GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, wqbmmv2_tiling::L2CacheMode l2CacheDisable)
{
    wGlobal_.SetGlobalBuffer((__gm__ wType*)weight);
    scaleGlobal_.SetGlobalBuffer((__gm__ scaleType*)antiquantScale);
    if constexpr (hasAntiQuantOffset) {
        offsetGlobal_.SetGlobalBuffer((__gm__ scaleType*)antiquantOffset);
    }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    if (l2CacheDisable == wqbmmv2_tiling::L2CacheMode::ALL_L2_CACHE_DISABLE ||
        l2CacheDisable == wqbmmv2_tiling::L2CacheMode::B_L2_CACHE_DISABLE) {
        wGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
#endif
}

template <typename xType, typename wType, typename scaleType, bool hasAntiQuantOffset>
__aicore__ inline void WeightQuantBatchMatmulV2ASWVCVecCompute<xType, wType, scaleType, hasAntiQuantOffset>::CopyWeightNzGmToUb(
    uint64_t kGmOffset, uint64_t kAlignCur, uint64_t nStart, uint64_t nLen, uint64_t batchBOffset)
{
    // GM NZ (n1, k1, k0, n0)：固定 n1 后 K 条带连续，每 n1 搬 kAlignCur*8 字节
    DataCopyExtParams intriParams;
    intriParams.blockCount = static_cast<uint16_t>(CeilDiv(nLen, static_cast<uint64_t>(BLOCK_CUBE)));
    intriParams.blockLen = kAlignCur * ASWVC_BYTES_PER_KROW_INT4;
    intriParams.srcStride = (kAlignTotal_ - kAlignCur) * ASWVC_BYTES_PER_KROW_INT4;
    intriParams.dstStride = 0;
    DataCopyPadExtParams<wType> padParams;
    // 偏移以 int4 元素计：batch stride = nAlignTotal_*kAlignTotal_，n1 块 stride = kAlignTotal_*16，
    // chunk 起点 = kGmOffset*16（k 行粒度）
    uint64_t gmOffset = batchBOffset * nAlignTotal_ * kAlignTotal_ + nStart * kAlignTotal_ +
                        kGmOffset * BLOCK_CUBE;
    uint64_t ubOffset = (vecLoopCnt_ & 1) * (nMax_ * kL1_ / 2);
    DataCopyPad(ubWeightLowBit_[ubOffset].template ReinterpretCast<wType>(), wGlobal_[gmOffset], intriParams, padParams);
}

template <typename xType, typename wType, typename scaleType, bool hasAntiQuantOffset>
__aicore__ inline void
WeightQuantBatchMatmulV2ASWVCVecCompute<xType, wType, scaleType, hasAntiQuantOffset>::CopyScaleOffsetGmToUb(
    const GlobalTensor<scaleType>& paramGlobal, const LocalTensor<scaleType>& ubParam, uint64_t kGmOffset,
    uint64_t curK, uint64_t nStart, uint64_t nLen)
{
    // scale/offset GM 为 [ceil(k/groupSize), n] 行主序，搬本 chunk 覆盖的 group 行段（行内连续、无跳写）
    uint64_t gLo = DivAsU32(kGmOffset, groupSize_);
    uint64_t groupCnt = CeilDivAsU32(kGmOffset + curK, groupSize_) - gLo;
    DataCopyExtParams intriParams;
    intriParams.blockCount = static_cast<uint16_t>(groupCnt);
    intriParams.blockLen = nLen * sizeof(scaleType);
    intriParams.srcStride = (nSize_ - nLen) * sizeof(scaleType);
    intriParams.dstStride = 0;
    DataCopyPadExtParams<scaleType> padParams;
    uint64_t gmOffset = gLo * nSize_ + nStart;
    uint64_t ubOffset = (vecLoopCnt_ & 1) * scaleSingleElems_;
    DataCopyPad(ubParam[ubOffset], paramGlobal[gmOffset], intriParams, padParams);
}

template <typename xType, typename wType, typename scaleType, bool hasAntiQuantOffset>
__aicore__ inline void WeightQuantBatchMatmulV2ASWVCVecCompute<xType, wType, scaleType, hasAntiQuantOffset>::
    CopyScaleGmToUb(uint64_t kGmOffset, uint64_t curK, uint64_t nStart, uint64_t nLen)
{
    CopyScaleOffsetGmToUb(scaleGlobal_, ubScale_, kGmOffset, curK, nStart, nLen);
}

template <typename xType, typename wType, typename scaleType, bool hasAntiQuantOffset>
__aicore__ inline void WeightQuantBatchMatmulV2ASWVCVecCompute<xType, wType, scaleType, hasAntiQuantOffset>::
    CopyOffsetGmToUb(uint64_t kGmOffset, uint64_t curK, uint64_t nStart, uint64_t nLen)
{
    CopyScaleOffsetGmToUb(offsetGlobal_, ubOffset_, kGmOffset, curK, nStart, nLen);
}

template <typename xType, typename wType, typename scaleType, bool hasAntiQuantOffset>
__aicore__ inline void WeightQuantBatchMatmulV2ASWVCVecCompute<xType, wType, scaleType, hasAntiQuantOffset>::DequantChunk(
    const LocalTensor<xType>& bL1, uint64_t bL1BufElems, uint64_t l1BufId, uint64_t kGmOffset, uint64_t curK,
    uint64_t nOffset, uint64_t singleN, uint64_t batchBOffset)
{
    // CV 耦合单核：本核唯一的 V 流水处理整条 n 条带；L1 B 区复用/就绪同步由调用方核内硬事件完成
    uint64_t nLen = CeilAlign(singleN, BLOCK_CUBE);
    uint64_t kAlignCur = CeilAlign(curK, BLOCK_CUBE);
    uint64_t n1Cnt = nLen / BLOCK_CUBE;
    uint64_t bufId = vecLoopCnt_ & 1;

    // 1. 等 V 读完低bit/scale 双 buffer（前两轮免等）
    if (vecLoopCnt_ >= DOUBLE_BUFFER_NUM) {
        WaitFlag<HardEvent::V_MTE2>(ASWVC_EVT_V_MTE2_BUF0 + bufId);
    }
    // 2. MTE2：weight NZ 块条带与 scale/offset 行段搬入 UB
    CopyWeightNzGmToUb(kGmOffset, kAlignCur, nOffset, nLen, batchBOffset);
    CopyScaleGmToUb(kGmOffset, curK, nOffset, nLen);
    if constexpr (hasAntiQuantOffset) {
        CopyOffsetGmToUb(kGmOffset, curK, nOffset, nLen);
    }
    AscendC::SetFlag<HardEvent::MTE2_V>(ASWVC_EVT_MTE2_V);
    AscendC::WaitFlag<HardEvent::MTE2_V>(ASWVC_EVT_MTE2_V);
    // 3. 等 MTE3 搬完上一 chunk 的 staging（首轮免等）
    if (vecLoopCnt_ >= 1) {
        WaitFlag<HardEvent::MTE3_V>(ASWVC_EVT_MTE3_V_STAGING);
    }
    // 4. V：pergroup 反量化（int4 解包 -> F16 -> Add offset(可选) -> Mul scale -> NZ 布局写 staging）
    __local_mem__ xType* offsetF16Addr = nullptr;
    if constexpr (hasAntiQuantOffset) {
        offsetF16Addr = (__local_mem__ xType*)ubOffset_[bufId * scaleSingleElems_].GetPhyAddr();
    }
    ASWVCAntiQuantInt4NzPergroupVf<xType, wType, hasAntiQuantOffset>(
        n1Cnt, kAlignCur, kGmOffset, groupSize_, nLen,
        (__local_mem__ int8_t*)ubWeightLowBit_[bufId * (nMax_ * kL1_ / 2)].GetPhyAddr(),
        (__local_mem__ xType*)ubScale_[bufId * scaleSingleElems_].GetPhyAddr(), offsetF16Addr,
        (__local_mem__ xType*)ubWeightF16_.GetPhyAddr());
    // 5. K 尾块置零：pad 行（curK..kAlignCur）写 0，保证 mmad 全 16 行块累加不受 GM pad 垃圾污染
    if (kAlignCur > curK) {
        for (uint16_t n1Idx = 0; n1Idx < n1Cnt; ++n1Idx) {
            AscendC::Duplicate(ubWeightF16_[n1Idx * kAlignCur * BLOCK_CUBE + curK * BLOCK_CUBE], (xType)0,
                               static_cast<int32_t>((kAlignCur - curK) * BLOCK_CUBE));
        }
    }
    // 6. 低bit/scale buffer 释放给下一轮 MTE2
    AscendC::SetFlag<HardEvent::V_MTE2>(ASWVC_EVT_V_MTE2_BUF0 + bufId);
    // 7. V 写完 staging，MTE3 可读
    AscendC::SetFlag<HardEvent::V_MTE3>(ASWVC_EVT_V_MTE3);
    AscendC::WaitFlag<HardEvent::V_MTE3>(ASWVC_EVT_V_MTE3);
    // 8. MTE3：staging -> L1 B 区（紧凑 NZ 布局，整段连续）
    DataCopyParams mte3Params;
    mte3Params.blockCount = 1;
    mte3Params.blockLen = static_cast<uint16_t>((nLen * kAlignCur * sizeof(xType)) / ONE_BLK_SIZE);
    mte3Params.srcStride = 0;
    mte3Params.dstStride = 0;
    uint64_t l1Offset = l1BufId * bL1BufElems;
    DataCopy(bL1[l1Offset], ubWeightF16_, mte3Params);
    AscendC::SetFlag<HardEvent::MTE3_V>(ASWVC_EVT_MTE3_V_STAGING);
    vecLoopCnt_++;
}

} // namespace WeightQuantBatchMatmulV2::Arch35
