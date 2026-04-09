/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file glu_small_shape.h
 * \brief
 */
#ifndef GLU_SMALL_SHAPE_H
#define GLU_SMALL_SHAPE_H

#include "kernel_operator.h"

#ifdef __CCE_AICORE__
#include "op_kernel/platform_util.h"
#endif

using namespace Ops::Base;
namespace Glu {
using namespace AscendC;

template <typename T>
class GluSmallShape {
public:
    __aicore__ inline GluSmallShape(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const GluTilingData* tilingData);
    __aicore__ inline void Process();

    constexpr static int32_t bufferNum = 2;
    constexpr static int64_t bufferSize = 10 * 1024;
    constexpr static int32_t BLOCK_BYTES = 32;

    constexpr static AscendC::MicroAPI::CastTrait castTrait00 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    constexpr static AscendC::MicroAPI::CastTrait castTrait01 = {
        AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    constexpr static AscendC::MicroAPI::CastTrait castTrait11 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    constexpr static AscendC::MicroAPI::CastTrait castTrait12 = {
        AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

private:
    __aicore__ inline void CopyIn(const int64_t& index, const int64_t& blockCount);
    __aicore__ inline void ComputeSigmoidAndMul(const int64_t& ub_num);
    __aicore__ inline void CopyOut(const int64_t& index, const int64_t& ub_num, const int64_t& group);
    __aicore__ inline void ProcessPerCore();
    __aicore__ inline void ProcessLastCore();

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    int32_t blockIdx = 0;
    int64_t gmXOffset = 0;
    int64_t gmYOffset = 0;
    int64_t group_ub_num = 0;
    int64_t nlast_tail_ub_num = 0;
    int64_t last_tail_ub_num = 0;
    int64_t one_process_out_stride = 0;
    int64_t one_process_in_stride = 0;

    int64_t splitSize = 0;
    int64_t blockSize = 0;
    int64_t group = 0;
    int64_t realCoreNum = 0;
    int64_t loopNum = 0;
    int64_t tailLoopNum = 0;
    int64_t nLastTailGroup = 0;
    int64_t lastTailGroup = 0;

    bool isLastCore;

    TPipe pipe;
    TQue<QuePosition::VECIN, bufferNum> inQueueX1;
    TQue<QuePosition::VECIN, bufferNum> inQueueX2;
    TQue<QuePosition::VECOUT, bufferNum> outQueue;
};

template <typename T>
__aicore__ inline void GluSmallShape<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const GluTilingData* tilingData)
{
    blockIdx = GetBlockIdx();

    splitSize = tilingData->splitSize;
    blockSize = tilingData->blockSize;
    group = tilingData->group;
    realCoreNum = tilingData->realCoreNum;
    loopNum = tilingData->loopNum;
    tailLoopNum = tilingData->tailLoopNum;
    nLastTailGroup = tilingData->nLastTailGroup;
    lastTailGroup = tilingData->lastTailGroup;

    gmXOffset = blockIdx * tilingData->numPerCore * splitSize * 2;
    gmYOffset = blockIdx * tilingData->numPerCore * splitSize;
    xGm.SetGlobalBuffer((__gm__ T*)x);
    yGm.SetGlobalBuffer((__gm__ T*)y);

    if (splitSize % blockSize == 0) {
        group_ub_num = group * splitSize;
        nlast_tail_ub_num = nLastTailGroup * splitSize;
        last_tail_ub_num = lastTailGroup * splitSize;
    } else {
        int64_t splitSizeAlign = (splitSize + blockSize - 1) / blockSize * blockSize;
        group_ub_num = group * splitSizeAlign;
        nlast_tail_ub_num = nLastTailGroup * splitSizeAlign;
        last_tail_ub_num = lastTailGroup * splitSizeAlign;
    }

    one_process_in_stride = group * splitSize * 2;
    one_process_out_stride = group * splitSize;

    isLastCore = (this->blockIdx == realCoreNum - 1) && (tailLoopNum != 0 || lastTailGroup != 0);

    pipe.InitBuffer(inQueueX1, bufferNum, bufferSize * sizeof(float));
    pipe.InitBuffer(inQueueX2, bufferNum, bufferSize * sizeof(float));
    pipe.InitBuffer(outQueue, bufferNum, bufferSize * sizeof(float));
}

template <typename T>
__aicore__ inline void GluSmallShape<T>::Process()
{
    if (this->blockIdx >= this->realCoreNum) {
        return;
    }

    if (this->isLastCore) { // process last core
        ProcessLastCore();
    } else {
        ProcessPerCore();
    }
}

template <typename T>
__aicore__ inline void GluSmallShape<T>::ProcessPerCore()
{
    // process core
    for (int64_t idx = 0; idx < this->loopNum; idx++) {
        CopyIn(idx, this->group);
        ComputeSigmoidAndMul(this->group_ub_num);
        CopyOut(idx, this->group_ub_num, this->group);
    }

    if (this->nLastTailGroup > 0) {
        CopyIn(this->loopNum, this->nLastTailGroup);
        ComputeSigmoidAndMul(this->nlast_tail_ub_num);
        CopyOut(this->loopNum, this->nlast_tail_ub_num, this->nLastTailGroup);
    }
}

template <typename T>
__aicore__ inline void GluSmallShape<T>::ProcessLastCore()
{
    for (int64_t idx = 0; idx < this->tailLoopNum; idx++) {
        CopyIn(idx, this->group);
        ComputeSigmoidAndMul(this->group_ub_num);
        CopyOut(idx, this->group_ub_num, this->group);
    }
    if (this->lastTailGroup > 0) {
        CopyIn(this->tailLoopNum, this->lastTailGroup);
        ComputeSigmoidAndMul(this->last_tail_ub_num);
        CopyOut(this->tailLoopNum, this->last_tail_ub_num, this->lastTailGroup);
    }
}

template <typename T>
__aicore__ inline void GluSmallShape<T>::CopyIn(const int64_t& index, const int64_t& blockCount)
{
    LocalTensor<T> ubX1 = inQueueX1.AllocTensor<T>();
    LocalTensor<T> ubX2 = inQueueX2.AllocTensor<T>();

    DataCopyParams intriParams;
    intriParams.blockCount = blockCount;
    intriParams.dstStride = 0;

    if (splitSize % blockSize == 0) {
        // align case
        intriParams.blockLen = splitSize / blockSize;
        intriParams.srcStride = splitSize / blockSize;
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            DataCopy(ubX1, xGm[gmXOffset + index * one_process_in_stride], intriParams);
            DataCopy(ubX2, xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams);
        } else {
            DataCopy(ubX1, xGm[gmXOffset + index * one_process_in_stride], intriParams);
            DataCopy(ubX2, xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams);
        }
    } else {
        // not align case
        intriParams.blockLen = splitSize * sizeof(T);
        intriParams.srcStride = splitSize * sizeof(T);
        DataCopyPadParams intriPadParams;
        intriPadParams.isPad = true;
        intriPadParams.leftPadding = 0;
        intriPadParams.rightPadding = BLOCK_BYTES / sizeof(T) - splitSize % blockSize;
        intriPadParams.paddingValue = 1;
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            DataCopyPad<T, PaddingMode::Compact>(
                ubX1, xGm[gmXOffset + index * one_process_in_stride], intriParams, intriPadParams);
            DataCopyPad<T, PaddingMode::Compact>(
                ubX2, xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams, intriPadParams);
        } else {
            DataCopyPad(ubX1, xGm[gmXOffset + index * one_process_in_stride], intriParams, intriPadParams);
            DataCopyPad(ubX2, xGm[gmXOffset + index * one_process_in_stride + splitSize], intriParams, intriPadParams);
        }
    }

    inQueueX1.EnQue(ubX1);
    inQueueX2.EnQue(ubX2);
}

template <typename T>
__aicore__ inline void GluSmallShape<T>::ComputeSigmoidAndMul(const int64_t& count)
{
#ifdef __CCE_AICORE__
    constexpr uint32_t VECTOR_LENGTH = GetVRegSize();
    uint32_t dtypeSize = sizeof(T);
    uint32_t vl = VECTOR_LENGTH / dtypeSize;
    uint16_t loopNum = CeilDivision(count, vl);
    uint32_t vlSize = vl;

    LocalTensor<T> x1Local = inQueueX1.DeQue<T>();
    LocalTensor<T> x2Local = inQueueX2.DeQue<T>();
    LocalTensor<T> outLocal = outQueue.AllocTensor<T>();
    __local_mem__ T* x1LocalPtr = (__local_mem__ T*)x1Local.GetPhyAddr();
    __local_mem__ T* x2LocalPtr = (__local_mem__ T*)x2Local.GetPhyAddr();
    __local_mem__ T* outLocalPtr = (__local_mem__ T*)outLocal.GetPhyAddr();

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> vreg0;
        AscendC::MicroAPI::RegTensor<T> vreg1;
        AscendC::MicroAPI::RegTensor<T> vreg2;
        AscendC::MicroAPI::RegTensor<float> vreg3;
        AscendC::MicroAPI::RegTensor<float> vreg4;
        AscendC::MicroAPI::RegTensor<float> vreg5;
        AscendC::MicroAPI::RegTensor<float> vreg6;
        AscendC::MicroAPI::RegTensor<float> vreg7;
        AscendC::MicroAPI::RegTensor<float> vreg8;
        AscendC::MicroAPI::RegTensor<float> vreg9;
        AscendC::MicroAPI::RegTensor<float> vreg15;
        AscendC::MicroAPI::RegTensor<float> vreg16;
        AscendC::MicroAPI::RegTensor<T> vregInput1;
        AscendC::MicroAPI::RegTensor<T> vregInput2;
        AscendC::MicroAPI::RegTensor<T> vregOutput;

        AscendC::MicroAPI::RegTensor<float> vreg17;
        AscendC::MicroAPI::RegTensor<float> vreg20;
        AscendC::MicroAPI::RegTensor<float> vreg21;
        AscendC::MicroAPI::RegTensor<float> vreg22;
        AscendC::MicroAPI::RegTensor<float> vreg23;

        AscendC::MicroAPI::RegTensor<T> vreg24;
        AscendC::MicroAPI::RegTensor<T> vreg25;
        AscendC::MicroAPI::RegTensor<T> vreg26;
        AscendC::MicroAPI::MaskReg preg0;
        uint32_t size = count;
        preg0 = AscendC::MicroAPI::CreateMask<T>();
        AscendC::MicroAPI::Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(
            vreg0, static_cast<float>(1), preg0);
        AscendC::MicroAPI::MaskReg maskAll8 = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
        for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
            preg0 = AscendC::MicroAPI::UpdateMask<T>(size);
            // OpCopyIn
            AscendC::MicroAPI::DataCopy(vregInput1, (__ubuf__ T*)(x1LocalPtr + loopIdx * vlSize));
            AscendC::MicroAPI::DataCopy(vregInput2, (__ubuf__ T*)(x2LocalPtr + loopIdx * vlSize));
            if constexpr (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
                AscendC::MicroAPI::Cast<float, T, castTrait00>(vreg7, vregInput1, maskAll8);
                AscendC::MicroAPI::Cast<float, T, castTrait01>(vreg8, vregInput1, maskAll8);

                AscendC::MicroAPI::Cast<float, T, castTrait00>(vreg15, vregInput2, maskAll8);
                AscendC::MicroAPI::Cast<float, T, castTrait01>(vreg16, vregInput2, maskAll8);

                // sigmoid
                AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vreg3, vreg15, static_cast<float>(-1), maskAll8);
                AscendC::MicroAPI::Exp<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(vreg4, vreg3, maskAll8);
                AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vreg5, vreg4, static_cast<float>(1), maskAll8);
                AscendC::MicroAPI::Div<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(vreg6, vreg0, vreg5, maskAll8);

                AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(vreg9, vreg6, vreg7, maskAll8);

                // sigmoid
                AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vreg20, vreg16, static_cast<float>(-1), maskAll8);
                AscendC::MicroAPI::Exp<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(vreg21, vreg20, maskAll8);
                AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vreg22, vreg21, static_cast<float>(1), maskAll8);
                AscendC::MicroAPI::Div<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vreg23, vreg0, vreg22, maskAll8);

                AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vreg17, vreg23, vreg8, maskAll8);

                AscendC::MicroAPI::Cast<T, float, castTrait11>(vreg24, vreg9, maskAll8);
                AscendC::MicroAPI::Cast<T, float, castTrait12>(vreg25, vreg17, maskAll8);
                AscendC::Reg::Or(
                    (MicroAPI::RegTensor<uint16_t>&)vregOutput, (MicroAPI::RegTensor<uint16_t>&)vreg24,
                    (MicroAPI::RegTensor<uint16_t>&)vreg25, maskAll8);

                AscendC::MicroAPI::DataCopy(outLocalPtr + loopIdx * vlSize, vregOutput, preg0);
            } else {
                // sigmoid
                AscendC::MicroAPI::Muls<T, T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vreg3, vregInput2, static_cast<T>(-1), preg0);
                AscendC::MicroAPI::Exp<T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(vreg4, vreg3, preg0);
                AscendC::MicroAPI::Adds<T, T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vreg5, vreg4, static_cast<T>(1), preg0);
                AscendC::MicroAPI::Div<T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(vreg6, vreg0, vreg5, preg0);

                AscendC::MicroAPI::Mul<T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    vregOutput, vreg6, vregInput1, preg0);

                AscendC::MicroAPI::DataCopy(outLocalPtr + loopIdx * vlSize, vregOutput, preg0);
            }
        }
    }
    inQueueX1.FreeTensor(x1Local);
    inQueueX2.FreeTensor(x2Local);
    outQueue.EnQue(outLocal);
#endif
}

template <typename T>
__aicore__ inline void GluSmallShape<T>::CopyOut(const int64_t& index, const int64_t& ub_num, const int64_t& group)
{
    LocalTensor<T> outLocal = outQueue.DeQue<T>();
    if (splitSize % blockSize == 0) {
        DataCopy(yGm[gmYOffset + index * one_process_out_stride], outLocal, ub_num);
    } else {
        DataCopyParams intriParams;
        intriParams.blockCount = group;
        intriParams.dstStride = 0;
        intriParams.srcStride = 0;
        intriParams.blockLen = splitSize * sizeof(T);
        DataCopyPad(yGm[gmYOffset + index * one_process_out_stride], outLocal, intriParams);
    }
    outQueue.FreeTensor(outLocal);
}
} // namespace Glu
#endif // GLU_SMALL_SHAPE_H