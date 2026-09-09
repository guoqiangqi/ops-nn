/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * @file max_pool3d_grad_ndhwc_impl_scatter.h
 * @brief NDHWC 格式 MaxPool3DGrad 反向 Scatter 实现
 *        四级并发策略: C → WC → HWC → DHWC (参考 avg_pool3_d_grad_ndhwc_kernel.h)
 *        核心差异: max_pool scatter 基于 argmax 单点散射, avg_pool scatter 基于kernel窗口多点散射
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H
#define MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H

#include "max_pool3d_grad_ndhwc_impl_gather.h"
#include "max_pool3d_grad_small_kernel_scatter.h"

namespace MaxPool3DGradNDHWCNameSpace {

using MaxPool3DSmallKernelNameSpace::DoSingleNCNdhwcFastDiv;
using MaxPool3DSmallKernelNameSpace::DoMulNCNdhwcFastDiv;
using MaxPool3DSmallKernelNameSpace::GenInitial2DIndicesFast;
using MaxPool3DSmallKernelNameSpace::GenInitial3DIndicesFast;
using MaxPool3DSmallKernelNameSpace::GenInitial4DIndicesFast;
using MaxPool3DSmallKernelNameSpace::Gen4DIndexOneFast;
using MaxPool3DSmallKernelNameSpace::GenInitial3DHighIndicesFast;
using MaxPool3DSmallKernelNameSpace::Gen3DHighIndexOneFast;
using MaxPool3DSmallKernelNameSpace::DivMagic;
using MaxPool3DSmallKernelNameSpace::PrecomputeDiv;
using MaxPool3DSmallKernelNameSpace::computeType;
using MaxPool3DSmallKernelNameSpace::PoolGradCommon;

// ==================== 反向 Scatter 入口 ====================

// BackwardScatter 已合并到 BackwardCompute, 避免重复代码

// ==================== BackwardCompute ====================

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::BackwardCompute()
{
    if (dArgmaxActual_ <= 0 || hArgmaxActual_ <= 0 || wArgmaxActual_ <= 0 || cOutputActual_ <= 0) {
        return;
    }

    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue;
    backwardBufPool_.InitBuffer(outputQue, BUFFER_NUM,
                                static_cast<uint32_t>(tilingData_.base.outputBufferSize));
    backwardBufPool_.InitBuffer(gradQue, BUFFER_NUM,
                                static_cast<uint32_t>(tilingData_.base.gradBufferSize));

    LocalTensor<float> yLocal = outputQue.AllocTensor<float>();
    uint32_t calCount = static_cast<uint32_t>(tilingData_.base.outputBufferSize) / sizeof(float);
    Duplicate(yLocal, float(0), calCount);
    LocalTensor<T> gradLocal = gradQue.DeQue<T>();
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.Get<INDEX_T>();

    __ubuf__ float* yAddr = (__ubuf__ float*)yLocal.GetPhyAddr();
    __ubuf__ T* gradAddr = (__ubuf__ T*)gradLocal.GetPhyAddr();
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxLocal.GetPhyAddr();

    uint16_t computeSize = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSize / static_cast<uint16_t>(cOutputActual_);
    if (concurrencyCount < 2) {
        SingleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        // 参考 avg_pool3_d_grad ScalarCompute: ProBatchSize 需 clamp 到 tile 实际范围.
        // 边界 tile 经 padding 裁剪后 argmax 范围可能小于 ProBatchSize(=ceilDiv(kernel,stride)),
        // 不 clamp 会导致 batch 计数为 0, 路径选择处除零
        uint16_t wProBatchSize = static_cast<uint16_t>(tilingData_.base.wProBatchSize);
        wProBatchSize = (wProBatchSize > wArgmaxActual_) ? static_cast<uint16_t>(wArgmaxActual_) : wProBatchSize;
        uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual_) / wProBatchSize;
        uint16_t hConcurrentCount = concurrencyCount / static_cast<uint16_t>(wFullBatchCount);
        if (hConcurrentCount < 2) {
            MultipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
        } else {
            uint16_t hProBatchSize = static_cast<uint16_t>(tilingData_.base.hProBatchSize);
            hProBatchSize = (hProBatchSize > hArgmaxActual_) ? static_cast<uint16_t>(hArgmaxActual_) : hProBatchSize;
            uint16_t hFullBatchCount = static_cast<uint16_t>(hArgmaxActual_) / hProBatchSize;
            uint16_t dConcurrentCount = hConcurrentCount / hFullBatchCount;
            if (dConcurrentCount >= 2) {
                MultipleLineProcessVF2(yAddr, gradAddr, argmaxAddr);
            } else {
                MultipleLineDhwProcessVF(yAddr, gradAddr, argmaxAddr);
            }
        }
    }

    if constexpr (std::negation<std::is_same<T, float>>::value) {
        Cast(yLocal.ReinterpretCast<T>(), yLocal, RoundMode::CAST_RINT, calCount);
    }
    outputQue.EnQue(yLocal);
    gradQue.FreeTensor(gradLocal);
}

// ==================== 四级 Scatter 策略 ====================

// ---------- 策略1: C 并发 (concurrencyCount < 2) ----------
// C 维度足够填满 VReg, 逐空间位置处理, 每次处理一个 C chunk
// 外循环: N → D → H → W
// 内循环: C chunks (DoSingleNCNdhwcFastDiv, IS_MUL_C=0)

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::SingleLineProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    int32_t wOutput = static_cast<int32_t>(tilingData_.base.wOutput);
    int32_t hOutput = static_cast<int32_t>(tilingData_.base.hOutput);
    int32_t hwOutput = hOutput * wOutput;
    int32_t wOutputActual = static_cast<int32_t>(wOutputActual_);
    int32_t hOutputActual = static_cast<int32_t>(hOutputActual_);
    int32_t dOutputActual = static_cast<int32_t>(dOutputActual_);
    int32_t dhOutputActual = hOutputActual * wOutputActual;
    int32_t curDIndex = static_cast<int32_t>(dAxisIndex_ * tilingData_.base.dOutputInner);
    int32_t curHIndex = static_cast<int32_t>(hAxisIndex_ * tilingData_.base.hOutputInner);
    int32_t curWIndex = static_cast<int32_t>(wAxisIndex_ * tilingData_.base.wOutputInner);
    int32_t cOutputAligned = static_cast<int32_t>(cOutputAligned_);
    int32_t cStride = cOutputAligned;
    int32_t baseOffsetConst = -(curDIndex * dhOutputActual + curHIndex * wOutputActual + curWIndex) * cStride;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    uint16_t dArgmaxActual = static_cast<uint16_t>(dArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    int64_t wArgmaxActual = wArgmaxActual_;
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);

    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t cRepeatimes = static_cast<uint16_t>(cOutputActual / computeSizeFP32);
    uint16_t cRemain = static_cast<uint16_t>(cOutputActual - cRepeatimes * computeSizeFP32);

    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hwOutput));
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wOutput));

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> dLowerReg;
        AscendC::Reg::RegTensor<int32_t> wLowerReg;
        AscendC::Reg::RegTensor<int32_t> hLowerReg;
        AscendC::Reg::RegTensor<int32_t> dUpperReg;
        AscendC::Reg::RegTensor<int32_t> hUpperReg;
        AscendC::Reg::RegTensor<int32_t> wUpperReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::Reg::Duplicate(dLowerReg, int32_t(curDIndex));
            AscendC::Reg::Duplicate(hLowerReg, int32_t(curHIndex));
            AscendC::Reg::Duplicate(wLowerReg, int32_t(curWIndex));
            AscendC::Reg::Duplicate(dUpperReg, int32_t(dOutputActual + curDIndex));
            AscendC::Reg::Duplicate(hUpperReg, int32_t(hOutputActual + curHIndex));
            AscendC::Reg::Duplicate(wUpperReg, int32_t(wOutputActual + curWIndex));
        }
        AscendC::Reg::RegTensor<uint32_t> magicHWReg;
        AscendC::Reg::RegTensor<uint32_t> magicWReg;
        AscendC::Reg::Duplicate(magicHWReg, magicHW);
        AscendC::Reg::Duplicate(magicWReg, magicW);

        AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;
        AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
        AscendC::Reg::Arange(initialRegIndex, 0);
        AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::RegTensor<int32_t> cIncReg;

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nGradOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cStride;
            int32_t baseOffset = int32_t(nIdx * dOutputActual * dhOutputActual * cStride) + baseOffsetConst;
            for (uint16_t dIdx = 0; dIdx < dArgmaxActual; ++dIdx) {
                uint32_t dGradBase = dIdx * hArgmaxActual * wArgmaxActual * cStride + nGradOffset;
                for (uint16_t hIdx = 0; hIdx < hArgmaxActual; ++hIdx) {
                    uint32_t dhGradBase = hIdx * wArgmaxActual * cStride + dGradBase;
                    for (uint16_t wIdx = 0; wIdx < wArgmaxActual; ++wIdx) {
                        uint32_t dhwGradBase = wIdx * cStride + dhGradBase;
                        for (uint16_t cRepeatIdx = 0; cRepeatIdx < cRepeatimes; ++cRepeatIdx) {
                            uint32_t cOffset = cRepeatIdx * computeSizeFP32;
                            uint32_t gradOffset = dhwGradBase + cOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            AscendC::Reg::Arange(cIncReg, static_cast<int32_t>(cOffset));
                            DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex,
                                computeSizeFP32, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                                hUpperReg, wUpperReg);
                        }
                        if (cRemain > 0) {
                            uint32_t cOffset = cRepeatimes * computeSizeFP32;
                            uint32_t gradOffset = dhwGradBase + cOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, gradOffset, allMaskU32);
                            AscendC::Reg::Arange(cIncReg, static_cast<int32_t>(cOffset));
                            DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex,
                                cRemain, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                                hUpperReg, wUpperReg);
                        }
                    }
                }
            }
        }
    }
}

// ---------- 策略2: WC 并发 (concurrencyCount >= 2, hConcurrentCount < 2) ----------
// C 较小, W×C 并发填满 VReg. C 完全在 VReg 内, 无 cRepeat 循环.
// 外循环: N → D → H
// 内循环: W batches × C (DoMulNCNdhwcFastDiv, IS_MUL_C=1), W tail × C (DoSingleNCNdhwcFastDiv)

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineHwProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    int32_t wOutput = static_cast<int32_t>(tilingData_.base.wOutput);
    int32_t hOutput = static_cast<int32_t>(tilingData_.base.hOutput);
    int32_t hwOutput = hOutput * wOutput;
    int32_t wOutputActual = static_cast<int32_t>(wOutputActual_);
    int32_t hOutputActual = static_cast<int32_t>(hOutputActual_);
    int32_t dOutputActual = static_cast<int32_t>(dOutputActual_);
    int32_t dhOutputActual = hOutputActual * wOutputActual;
    int32_t curDIndex = static_cast<int32_t>(dAxisIndex_ * tilingData_.base.dOutputInner);
    int32_t curHIndex = static_cast<int32_t>(hAxisIndex_ * tilingData_.base.hOutputInner);
    int32_t curWIndex = static_cast<int32_t>(wAxisIndex_ * tilingData_.base.wOutputInner);
    int32_t cOutputAligned = static_cast<int32_t>(cOutputAligned_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cStride = cOutputAligned;
    int32_t baseOffsetConst = -(curDIndex * dhOutputActual + curHIndex * wOutputActual + curWIndex) * cStride;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    uint16_t dArgmaxActual = static_cast<uint16_t>(dArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    int32_t wArgmaxActual = static_cast<int32_t>(wArgmaxActual_);
    // clamp 到实际范围, 与 BackwardCompute 路径选择保持一致 (参考 avg_pool3_d_grad)
    uint16_t wProBatchSize = static_cast<uint16_t>(tilingData_.base.wProBatchSize);
    wProBatchSize = (wProBatchSize > wArgmaxActual) ? static_cast<uint16_t>(wArgmaxActual) : wProBatchSize;

    uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual) / wProBatchSize;
    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSizeFP32 / static_cast<uint16_t>(cOutputActual);
    uint16_t repeatimes = static_cast<uint16_t>(wFullBatchCount / concurrencyCount);
    uint32_t wRemain = static_cast<uint32_t>(wArgmaxActual) - repeatimes * wProBatchSize * concurrencyCount;
    uint32_t wRemainBatch = wRemain / wProBatchSize;
    uint16_t wRemainTail = static_cast<uint16_t>(wRemain - wRemainBatch * wProBatchSize);
    uint32_t mask0 = concurrencyCount * cOutputActual;
    uint32_t mask1 = wRemainBatch * cOutputActual;
    uint32_t mask2 = cOutputActual;

    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hwOutput));
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wOutput));
    DivMagic divC = PrecomputeDiv(static_cast<uint32_t>(cOutputActual));

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cStride;
        int32_t baseOffset = int32_t(nIdx * dOutputActual * dhOutputActual * cStride) + baseOffsetConst;
        for (uint16_t dIdx = 0; dIdx < dArgmaxActual; ++dIdx) {
            uint32_t dGradBase = dIdx * hArgmaxActual * wArgmaxActual * cStride + nGradOffset;
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; ++hIdx) {
                uint32_t dhGradBase = hIdx * wArgmaxActual * cStride + dGradBase;
                __VEC_SCOPE__
                {
                    AscendC::Reg::RegTensor<int32_t> dLowerReg;
                    AscendC::Reg::RegTensor<int32_t> wLowerReg;
                    AscendC::Reg::RegTensor<int32_t> hLowerReg;
                    AscendC::Reg::RegTensor<int32_t> dUpperReg;
                    AscendC::Reg::RegTensor<int32_t> hUpperReg;
                    AscendC::Reg::RegTensor<int32_t> wUpperReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::Reg::Duplicate(dLowerReg, int32_t(curDIndex));
                        AscendC::Reg::Duplicate(hLowerReg, int32_t(curHIndex));
                        AscendC::Reg::Duplicate(wLowerReg, int32_t(curWIndex));
                        AscendC::Reg::Duplicate(dUpperReg, int32_t(dOutputActual + curDIndex));
                        AscendC::Reg::Duplicate(hUpperReg, int32_t(hOutputActual + curHIndex));
                        AscendC::Reg::Duplicate(wUpperReg, int32_t(wOutputActual + curWIndex));
                    }
                    AscendC::Reg::RegTensor<uint32_t> magicHWReg;
                    AscendC::Reg::RegTensor<uint32_t> magicWReg;
                    AscendC::Reg::Duplicate(magicHWReg, magicHW);
                    AscendC::Reg::Duplicate(magicWReg, magicW);
                    // WC: 2D index = (W_batch, C), index = wBatch * (wProBatchSize * cStride) + c
                    AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
                    GenInitial2DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex, 1,
                                            wProBatchSize, cStride, cOutputActual, divC);
                    // WC tail "one" (single W, C elements): index = arange (C index 0..C-1)
                    AscendC::Reg::RegTensor<uint32_t> initialRegIndexOne;
                    PoolGradCommon::Gen2DIndexOne(
                        (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne, 1, 1);
                    AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;
                    // cIncReg = Arange(0): C index within VReg, modulo handled by IndexConvNdhwcFastDiv<IS_MUL_C=1>
                    AscendC::Reg::RegTensor<int32_t> cIncReg;
                    AscendC::Reg::Arange(cIncReg, 0);
                    AscendC::Reg::MaskReg allMaskU32 =
                        AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; ++wRepeatIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize) *
                                                  cStride + dhGradBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask0,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize) *
                                              cStride + dhGradBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask1,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                           repeatimes * concurrencyCount * wProBatchSize) *
                                              cStride + dhGradBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask2,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                            hUpperReg, wUpperReg);
                    }
                }
            }
        }
    }
}

// ---------- 策略3: HWC 并发 (hConcurrentCount >= 2, dConcurrentCount < 2) ----------
// W×C 不足以填满 VReg, H×W×C 并发. C 完全在 VReg 内, 无 cRepeat 循环.
// 外循环: N → D
// 内循环: H batches × W batches × C (DoMulNCNdhwcFastDiv)

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineDhwProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    int32_t wOutput = static_cast<int32_t>(tilingData_.base.wOutput);
    int32_t hOutput = static_cast<int32_t>(tilingData_.base.hOutput);
    int32_t hwOutput = hOutput * wOutput;
    int32_t wOutputActual = static_cast<int32_t>(wOutputActual_);
    int32_t hOutputActual = static_cast<int32_t>(hOutputActual_);
    int32_t dOutputActual = static_cast<int32_t>(dOutputActual_);
    int32_t dhOutputActual = hOutputActual * wOutputActual;
    int32_t curDIndex = static_cast<int32_t>(dAxisIndex_ * tilingData_.base.dOutputInner);
    int32_t curHIndex = static_cast<int32_t>(hAxisIndex_ * tilingData_.base.hOutputInner);
    int32_t curWIndex = static_cast<int32_t>(wAxisIndex_ * tilingData_.base.wOutputInner);
    int32_t cOutputAligned = static_cast<int32_t>(cOutputAligned_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cStride = cOutputAligned;
    int32_t baseOffsetConst = -(curDIndex * dhOutputActual + curHIndex * wOutputActual + curWIndex) * cStride;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    uint16_t dArgmaxActual = static_cast<uint16_t>(dArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    int32_t wArgmaxActual = static_cast<int32_t>(wArgmaxActual_);
    // clamp 到实际范围, 与 BackwardCompute 路径选择保持一致 (参考 avg_pool3_d_grad)
    uint16_t hProBatchSize = static_cast<uint16_t>(tilingData_.base.hProBatchSize);
    hProBatchSize = (hProBatchSize > hArgmaxActual) ? hArgmaxActual : hProBatchSize;
    uint16_t wProBatchSize = static_cast<uint16_t>(tilingData_.base.wProBatchSize);
    wProBatchSize = (wProBatchSize > wArgmaxActual) ? static_cast<uint16_t>(wArgmaxActual) : wProBatchSize;

    uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual) / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t wRemainTail = static_cast<uint16_t>(wArgmaxActual) - wProBatchSize * wFullBatchCount;
    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSizeFP32 / static_cast<uint16_t>(cOutputActual);
    uint16_t hConcurrentCount = concurrencyCount / static_cast<uint16_t>(wFullBatchCount);
    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;
    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t maskBlock = wFullBatchCount * hConcurrentCount * cOutputActual;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount * cOutputActual;
    uint32_t maskRemainTail = wFullBatchCount * cOutputActual;
    uint32_t blockOne = hConcurrentCount * cOutputActual;
    uint32_t remainBatchOne = hRemainBatchCount * cOutputActual;
    uint32_t remainTailOne = cOutputActual;

    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hwOutput));
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wOutput));
    DivMagic divC = PrecomputeDiv(static_cast<uint32_t>(cOutputActual));
    DivMagic divWC = PrecomputeDiv(static_cast<uint32_t>(wFullBatchCount * cOutputActual));

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cStride;
        int32_t baseOffset = int32_t(nIdx * dOutputActual * dhOutputActual * cStride) + baseOffsetConst;
        for (uint16_t dIdx = 0; dIdx < dArgmaxActual; ++dIdx) {
            uint32_t dGradBase = dIdx * hArgmaxActual * wArgmaxActual * cStride + nGradOffset;
            __VEC_SCOPE__
            {
                AscendC::Reg::RegTensor<int32_t> dLowerReg;
                AscendC::Reg::RegTensor<int32_t> wLowerReg;
                AscendC::Reg::RegTensor<int32_t> hLowerReg;
                AscendC::Reg::RegTensor<int32_t> dUpperReg;
                AscendC::Reg::RegTensor<int32_t> hUpperReg;
                AscendC::Reg::RegTensor<int32_t> wUpperReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::Reg::Duplicate(dLowerReg, int32_t(curDIndex));
                    AscendC::Reg::Duplicate(hLowerReg, int32_t(curHIndex));
                    AscendC::Reg::Duplicate(wLowerReg, int32_t(curWIndex));
                    AscendC::Reg::Duplicate(dUpperReg, int32_t(dOutputActual + curDIndex));
                    AscendC::Reg::Duplicate(hUpperReg, int32_t(hOutputActual + curHIndex));
                    AscendC::Reg::Duplicate(wUpperReg, int32_t(wOutputActual + curWIndex));
                }
                AscendC::Reg::RegTensor<uint32_t> magicHWReg;
                AscendC::Reg::RegTensor<uint32_t> magicWReg;
                AscendC::Reg::Duplicate(magicHWReg, magicHW);
                AscendC::Reg::Duplicate(magicWReg, magicW);
                // HWC: 3D index = (H_batch, W_batch, C)
                // dGenRate=hProBatchSize, rowGenRate=wProBatchSize, colGenRate=1
                AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
                GenInitial3DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                        hProBatchSize, wProBatchSize, 1, wFullBatchCount, wArgmaxActual,
                                        cOutputActual, cStride, divWC, divC);
                // HWC "one" (single W position): 2D index = (H_batch, C)
                // rowGenRate=hProBatchSize, colNumAligned=wArgmaxActual*cStride (H 行步长)
                // 用于 hRemainBatch W tail 和 hRemainTail W tail (单 W 位置)
                AscendC::Reg::RegTensor<uint32_t> initialRegIndexOne;
                GenInitial2DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne, 1,
                                        hProBatchSize, int64_t(wArgmaxActual) * cStride, cOutputActual, divC);
                // HWC "WBatch" (single H position): 2D index = (W_batch, C)
                // 用于 hRemainTail W full (单 H 位置, 多 W batch)
                AscendC::Reg::RegTensor<uint32_t> initialRegIndexWBatch;
                GenInitial2DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch, 1,
                                        wProBatchSize, cStride, cOutputActual, divC);
                AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;
                AscendC::Reg::RegTensor<int32_t> cIncReg;
                AscendC::Reg::Arange(cIncReg, 0);
                AscendC::Reg::MaskReg allMaskU32 =
                    AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

                for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; ++hIdx) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                               hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                  cStride + dGradBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex,
                                maskBlock, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wArgmaxActual +
                                               hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                   cStride + dGradBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex,
                                blockOne, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                }
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cStride + dGradBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex,
                            maskRemainBatch, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cStride + dGradBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex,
                            remainBatchOne, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cStride + dGradBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWBatch, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex,
                            maskRemainTail, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cStride + dGradBase;
                        AscendC::Reg::RegTensor<uint32_t> initialRegIndexTailOne;
                        PoolGradCommon::Gen2DIndexOne(
                            (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTailOne, 1, 1);
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTailOne, offset, allMaskU32);
                        DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex,
                            remainTailOne, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                            hUpperReg, wUpperReg);
                    }
                }
            }
        }
    }
}

// ---------- 策略4: DHWC 并发 (dConcurrentCount >= 2) ----------
// H×W×C 不足以填满 VReg, D×H×W×C 并发. C 完全在 VReg 内, 无 cRepeat 循环.
// 外循环: N
// 内循环: D batches × H batches × W batches × C (DoMulNCNdhwcFastDiv)

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCSmallKernel<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineProcessVF2(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    int32_t wOutput = static_cast<int32_t>(tilingData_.base.wOutput);
    int32_t hOutput = static_cast<int32_t>(tilingData_.base.hOutput);
    int32_t hwOutput = hOutput * wOutput;
    int32_t wOutputActual = static_cast<int32_t>(wOutputActual_);
    int32_t hOutputActual = static_cast<int32_t>(hOutputActual_);
    int32_t dOutputActual = static_cast<int32_t>(dOutputActual_);
    int32_t dhOutputActual = hOutputActual * wOutputActual;
    int32_t curDIndex = static_cast<int32_t>(dAxisIndex_ * tilingData_.base.dOutputInner);
    int32_t curHIndex = static_cast<int32_t>(hAxisIndex_ * tilingData_.base.hOutputInner);
    int32_t curWIndex = static_cast<int32_t>(wAxisIndex_ * tilingData_.base.wOutputInner);
    int32_t cOutputAligned = static_cast<int32_t>(cOutputAligned_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cStride = cOutputAligned;
    int32_t baseOffsetConst = -(curDIndex * dhOutputActual + curHIndex * wOutputActual + curWIndex) * cStride;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    uint16_t dArgmaxActual = static_cast<uint16_t>(dArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    int32_t wArgmaxActual = static_cast<int32_t>(wArgmaxActual_);
    // clamp 到实际范围, 与 BackwardCompute 路径选择保持一致 (参考 avg_pool3_d_grad)
    uint16_t dProBatchSize = static_cast<uint16_t>(tilingData_.base.dProBatchSize);
    dProBatchSize = (dProBatchSize > dArgmaxActual) ? dArgmaxActual : dProBatchSize;
    uint16_t hProBatchSize = static_cast<uint16_t>(tilingData_.base.hProBatchSize);
    hProBatchSize = (hProBatchSize > hArgmaxActual) ? hArgmaxActual : hProBatchSize;
    uint16_t wProBatchSize = static_cast<uint16_t>(tilingData_.base.wProBatchSize);
    wProBatchSize = (wProBatchSize > wArgmaxActual) ? static_cast<uint16_t>(wArgmaxActual) : wProBatchSize;

    uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual) / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t dFullBatchCount = dArgmaxActual / dProBatchSize;
    uint16_t wRemainTail = static_cast<uint16_t>(wArgmaxActual) - wProBatchSize * wFullBatchCount;
    uint16_t hRemain = hArgmaxActual - hFullBatchCount * hProBatchSize;
    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSizeFP32 / static_cast<uint16_t>(cOutputActual);
    uint16_t hConcurrentCount = concurrencyCount / static_cast<uint16_t>(wFullBatchCount);
    uint16_t dConcurrentCount = hConcurrentCount / hFullBatchCount;
    uint16_t dBlockConcurrentCount = dFullBatchCount / dConcurrentCount;
    uint16_t dRemain = dArgmaxActual - dBlockConcurrentCount * dConcurrentCount * dProBatchSize;
    uint16_t dRemainBatchCount = dRemain / dProBatchSize;
    uint16_t dRemainTail = dRemain - dRemainBatchCount * dProBatchSize;

    // D主块: H full + W full/tail, H余batch + W full/tail, H余tail + W full/tail = 6 masks
    uint32_t mask0 = dConcurrentCount * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask1 = dConcurrentCount * hFullBatchCount * cOutputActual;
    uint32_t mask2 = dConcurrentCount * hRemainBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask3 = dConcurrentCount * hRemainBatchCount * cOutputActual;
    uint32_t mask4 = dConcurrentCount * wFullBatchCount * cOutputActual;
    uint32_t mask5 = dConcurrentCount * cOutputActual;
    // D余batch: 同上结构, 替 dConcurrentCount 为 dRemainBatchCount = 6 masks
    uint32_t mask6 = dRemainBatchCount * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask7 = dRemainBatchCount * hFullBatchCount * cOutputActual;
    uint32_t mask8 = dRemainBatchCount * hRemainBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask9 = dRemainBatchCount * hRemainBatchCount * cOutputActual;
    uint32_t mask10 = dRemainBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask11 = dRemainBatchCount * cOutputActual;
    // D余tail: 同上结构, 替 dConcurrentCount 为 1 = 6 masks
    uint32_t mask12 = hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask13 = hFullBatchCount * cOutputActual;
    uint32_t mask14 = hRemainBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask15 = hRemainBatchCount * cOutputActual;
    uint32_t mask16 = wFullBatchCount * cOutputActual;
    uint32_t mask17 = cOutputActual;

    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hwOutput));
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wOutput));
    DivMagic divC = PrecomputeDiv(static_cast<uint32_t>(cOutputActual));
    DivMagic divWC = PrecomputeDiv(static_cast<uint32_t>(wFullBatchCount * cOutputActual));
    DivMagic divHWC = PrecomputeDiv(static_cast<uint32_t>(wFullBatchCount * hFullBatchCount * cOutputActual));
    DivMagic divHC = PrecomputeDiv(static_cast<uint32_t>(hFullBatchCount * cOutputActual));

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cStride;
        int32_t baseOffset = int32_t(nIdx * dOutputActual * dhOutputActual * cStride) + baseOffsetConst;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int32_t> dLowerReg;
            AscendC::Reg::RegTensor<int32_t> wLowerReg;
            AscendC::Reg::RegTensor<int32_t> hLowerReg;
            AscendC::Reg::RegTensor<int32_t> dUpperReg;
            AscendC::Reg::RegTensor<int32_t> hUpperReg;
            AscendC::Reg::RegTensor<int32_t> wUpperReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::Reg::Duplicate(dLowerReg, int32_t(curDIndex));
                AscendC::Reg::Duplicate(hLowerReg, int32_t(curHIndex));
                AscendC::Reg::Duplicate(wLowerReg, int32_t(curWIndex));
                AscendC::Reg::Duplicate(dUpperReg, int32_t(dOutputActual + curDIndex));
                AscendC::Reg::Duplicate(hUpperReg, int32_t(hOutputActual + curHIndex));
                AscendC::Reg::Duplicate(wUpperReg, int32_t(wOutputActual + curWIndex));
            }
            AscendC::Reg::RegTensor<uint32_t> magicHWReg;
            AscendC::Reg::RegTensor<uint32_t> magicWReg;
            AscendC::Reg::Duplicate(magicHWReg, magicHW);
            AscendC::Reg::Duplicate(magicWReg, magicW);
            // DHWC: 4D index = (D_batch, H_batch, W_batch, C)
            // colGenRate=1(C step), rowGenRate=wProBatchSize(W batch stride),
            // colNumAligned=cStride(C stride), fullBatchColNum=cOutputActual(C per W),
            // fullBatchRowNum=wFullBatchCount(W batches per H), fullBatchDepthNum=hFullBatchCount(H batches per D),
            // depthStride=H stride, highStride=D stride
            AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
            GenInitial4DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex, 1,
                                    wProBatchSize, cStride, cOutputActual, wFullBatchCount, hFullBatchCount,
                                    hProBatchSize * wArgmaxActual * cStride,
                                    dProBatchSize * hArgmaxActual * wArgmaxActual * cStride,
                                    divHWC, divWC, divC);
            // DHWC "one" (single D batch): 3D index = (H_batch, W_batch, C)
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexOne;
            GenInitial3DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                    hProBatchSize, wProBatchSize, 1, wFullBatchCount, wArgmaxActual,
                                    cOutputActual, cStride, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexTail;
            GenInitial2DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail, 1,
                                    hProBatchSize, int64_t(wArgmaxActual) * cStride, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexWTail;
            GenInitial3DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                    dProBatchSize, int64_t(hProBatchSize) * wArgmaxActual, 1,
                                    hFullBatchCount, hArgmaxActual * wArgmaxActual,
                                    cOutputActual, cStride, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexDHTail;
            GenInitial2DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail, 1,
                                    int64_t(hArgmaxActual) * wArgmaxActual, cStride, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexWBatch;
            GenInitial2DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch, 1,
                                    wProBatchSize, cStride, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexHTail;
            GenInitial3DIndicesFast((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                    dProBatchSize, wProBatchSize, 1, wFullBatchCount,
                                    hArgmaxActual * wArgmaxActual, cOutputActual, cStride, divWC, divC);
            AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

            // ========== D 主块 ==========
            for (uint16_t dIdx = 0; dIdx < dBlockConcurrentCount; ++dIdx) {
                for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; ++dProBatchIdx) {
                    // --- H full ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask0,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask1,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                    // --- H 余 batch ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx +
                                               (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask2,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask3,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                    // --- H 余 tail ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx +
                                               (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexHTail, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask4,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexDHTail, offset, allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask5,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                                baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                }
            }

            // ========== D 余 batch ==========
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; ++dProBatchIdx) {
                // --- H full ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask6,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask7,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
                // --- H 余 batch ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask8,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask9,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
                // --- H 余 tail ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexHTail, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask10,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexDHTail, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask11,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
            }

            // ========== D 余 tail ==========
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dRemainTail; ++dProBatchIdx) {
                // --- H full ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask12,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTail, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask13,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
                // --- H 余 batch ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask14,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTail, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask15,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
                // --- H 余 tail ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWBatch, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask16,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOneTail, offset, allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegIndex, parallelRegIndex, mask17,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput,
                            baseOffset, cOutputAligned, cOutputActual, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
            }
        }
    }
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H
