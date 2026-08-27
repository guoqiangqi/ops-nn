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
 * \file max_pool_with_argmax_nhwc_big_c_compute.h
 * \brief MaxPoolWithArgmax NHWC big-C kernel 共用的标量索引计算与 pad 负无穷填充接口。
 */

#ifndef POOL_UTILS_ARCH35_COMPUTE_MAX_POOL_WITH_ARGMAX_NHWC_BIG_C_COMPUTE_H_
#define POOL_UTILS_ARCH35_COMPUTE_MAX_POOL_WITH_ARGMAX_NHWC_BIG_C_COMPUTE_H_

#include <cstdint>

#include "../inc/platform.h"
#include "kernel_operator.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"

namespace PoolUtils {
namespace Compute {

template <typename T1, uint32_t IS_PAD>
__aicore__ inline void ScalarCompute(
    int64_t loopNum, int64_t blockIdx_, int64_t normalCoreProcessNum_, int64_t hOutputOuter_, int64_t wOutputOuter_,
    int64_t cOutputOuter_, int64_t nOutputOuter_, int64_t nOutputTail_, int64_t nOutputInner_, int64_t hOutputTail_,
    int64_t hOutputInner_, int64_t wOutputTail_, int64_t wOutputInner_, int64_t cOutputTail_, int64_t cOutputInner_,
    int64_t hStride_, int64_t wStride_, int64_t hKernel_, int64_t wKernel_, int64_t cInput_, int64_t wInput_,
    int64_t hInput_, int64_t hOutput_, int64_t wOutput_, int64_t wKernelIndex_, int64_t wKernelInner_,
    int64_t hKernelIndex_, int64_t hKernelInner_, int64_t isSplitKernel_, int64_t wKernelOuter_, int64_t wKernelTail_,
    int64_t hKernelOuter_, int64_t hKernelTail_, int64_t padTop_, int64_t padLeft_, int64_t& nAxisIndex_, int64_t& hAxisIndex_, int64_t& wAxisIndex_,
    int64_t& cAxisIndex_, int64_t& nOutputActual_, int64_t& hOutputActual_, int64_t& wOutputActual_,
    int64_t& cOutputActual_, int64_t& cOutputActualAlign_, int64_t& hInputActual_, int64_t& wInputActual_,
    int64_t& cInputAxisOffset_, int64_t& wInputAxisOffset_, int64_t& hInputAxisOffset_, int64_t& nInputAxisOffset_,
    int64_t& cOutputAxisOffset_, int64_t& wOutputAxisOffset_, int64_t& hOutputAxisOffset_, int64_t& nOutputAxisOffset_,
    int64_t& hKernelActual_, int64_t& wKernelActual_, int64_t& hInputActualPad_, int64_t& wInputActualPad_,
    int64_t& baseBlockLeftOffsetInOcean_, int64_t& baseBlockRightOffsetInOcean_, int64_t& baseBlockTopOffsetInOcean_,
    int64_t& baseBlockDownOffsetInOcean_, int64_t& xLocalUbOffset, int64_t& indexWHplanOffset_)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    int64_t hwc = hOutputOuter_ * wOutputOuter_ * cOutputOuter_;
    int64_t wc = wOutputOuter_ * cOutputOuter_;

    nAxisIndex_ = baseBlockIdx / hwc;
    baseBlockIdx = baseBlockIdx % hwc;
    hAxisIndex_ = baseBlockIdx / wc;
    baseBlockIdx = baseBlockIdx % wc;
    wAxisIndex_ = baseBlockIdx / cOutputOuter_;
    cAxisIndex_ = baseBlockIdx % cOutputOuter_;

    nOutputActual_ = nAxisIndex_ == (nOutputOuter_ - 1) ? nOutputTail_ : nOutputInner_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;
    cOutputActual_ = cAxisIndex_ == (cOutputOuter_ - 1) ? cOutputTail_ : cOutputInner_;

    cOutputActualAlign_ = ops::Aligned(cOutputActual_, int64_t(platform::GetUbBlockSize() / sizeof(T1)));

    hInputActual_ = (hOutputActual_ - 1) * hStride_ + hKernel_;
    wInputActual_ = (wOutputActual_ - 1) * wStride_ + wKernel_;
    // 输入相对偏移
    cInputAxisOffset_ = cAxisIndex_ * cOutputInner_;
    wInputAxisOffset_ = (wAxisIndex_ * wStride_ * wOutputInner_ + wKernelIndex_ * wKernelInner_) * cInput_;
    hInputAxisOffset_ = (hAxisIndex_ * hStride_ * hOutputInner_ + hKernelIndex_ * hKernelInner_) * wInput_ * cInput_;
    nInputAxisOffset_ = nAxisIndex_ * nOutputInner_ * hInput_ * wInput_ * cInput_;

    // 输出相对偏移
    cOutputAxisOffset_ = cAxisIndex_ * cOutputInner_;
    wOutputAxisOffset_ = wAxisIndex_ * wOutputInner_ * cInput_;
    hOutputAxisOffset_ = hAxisIndex_ * hOutputInner_ * wOutput_ * cInput_;
    nOutputAxisOffset_ = nAxisIndex_ * nOutputInner_ * hOutput_ * wOutput_ * cInput_;

    hKernelActual_ = hKernel_;
    wKernelActual_ = wKernel_;

    // kernel切分
    if (isSplitKernel_ == 1) {
        wInputActual_ = wKernelIndex_ == (wKernelOuter_ - 1) ? wKernelTail_ : wKernelInner_;
        hInputActual_ = hKernelIndex_ == (hKernelOuter_ - 1) ? hKernelTail_ : hKernelInner_;
        hKernelActual_ = hInputActual_;
        wKernelActual_ = wInputActual_;
    }
    hInputActualPad_ = hInputActual_;
    wInputActualPad_ = wInputActual_;

    if constexpr (IS_PAD == 1) {
        int64_t topOffset = hAxisIndex_ * hOutputInner_ * hStride_ + hKernelIndex_ * hKernelInner_ - padTop_;
        int64_t downOffset = hAxisIndex_ * hOutputInner_ * hStride_ + hKernelIndex_ * hKernelInner_ +
                             (hOutputActual_ - 1) * hStride_ + hKernelActual_ - hInput_ - padTop_;
        int64_t leftOffset = wAxisIndex_ * wOutputInner_ * wStride_ + wKernelIndex_ * wKernelInner_ - padLeft_;
        int64_t rightOffset = wAxisIndex_ * wOutputInner_ * wStride_ + wKernelIndex_ * wKernelInner_ +
                              (wOutputActual_ - 1) * wStride_ + wKernelActual_ - wInput_ - padLeft_;

        baseBlockLeftOffsetInOcean_ = leftOffset >= 0 ? 0 : -leftOffset;
        baseBlockRightOffsetInOcean_ = rightOffset >= 0 ? rightOffset : 0;
        baseBlockTopOffsetInOcean_ = topOffset >= 0 ? 0 : -topOffset;
        baseBlockDownOffsetInOcean_ = downOffset >= 0 ? downOffset : 0;
        // PAD时输入偏移
        xLocalUbOffset = baseBlockTopOffsetInOcean_ * wInputActual_ * cOutputActualAlign_ +
                         baseBlockLeftOffsetInOcean_ * cOutputActualAlign_;

        hInputActual_ = hInputActual_ - baseBlockTopOffsetInOcean_ - baseBlockDownOffsetInOcean_;
        wInputActual_ = wInputActual_ - baseBlockLeftOffsetInOcean_ - baseBlockRightOffsetInOcean_;

        hInputAxisOffset_ = baseBlockTopOffsetInOcean_ == 0 ? hInputAxisOffset_ - padTop_ * wInput_ * cInput_ : 0;
        wInputAxisOffset_ = baseBlockLeftOffsetInOcean_ == 0 ? wInputAxisOffset_ - padLeft_ * cInput_ : 0;
    }
    indexWHplanOffset_ = (hInputAxisOffset_ + wInputAxisOffset_) / cInput_;
}

template <typename T1>
__aicore__ inline void FillPadNegVF(__ubuf__ T1* xLocalAddr, int64_t baseBlockTopOffsetInOcean_,
                                    int64_t baseBlockLeftOffsetInOcean_, int64_t baseBlockRightOffsetInOcean_,
                                    int64_t baseBlockDownOffsetInOcean_, int64_t wInputActual_, int64_t hInputActual_,
                                    int64_t cOutputActualAlign_, int64_t hOutputActual_, int64_t hStride_,
                                    int64_t hKernel_, int64_t wOutputActual_, int64_t wStride_, int64_t wKernel_,
                                    int64_t nOutputActual_)
{
    int32_t top = baseBlockTopOffsetInOcean_;
    int32_t left = baseBlockLeftOffsetInOcean_;
    int32_t right = baseBlockRightOffsetInOcean_;
    int32_t down = baseBlockDownOffsetInOcean_;
    int64_t wInputActual = wInputActual_;
    int64_t hInputActual = hInputActual_;
    int32_t cOutputActualAlign = cOutputActualAlign_;
    int32_t hInputActualAmend = (hOutputActual_ - 1) * hStride_ + hKernel_;
    int32_t wInputActualAmend = (wOutputActual_ - 1) * wStride_ + wKernel_;
    uint32_t computeSize = platform::GetVRegSize() / sizeof(T1);

    uint32_t topCount = top * wInputActualAmend * cOutputActualAlign;
    uint16_t topRepeatTimes = (topCount + computeSize - 1) / computeSize;

    int32_t leftSingleRowCount = left * cOutputActualAlign;
    uint16_t leftSingleRowRepeatTimes = (leftSingleRowCount + computeSize - 1) / computeSize;
    int32_t leftStartOffset = topCount;

    int32_t rightSingleRowCount = right * cOutputActualAlign;
    uint16_t rightSingleRowRepeatTimes = (rightSingleRowCount + computeSize - 1) / computeSize;
    int32_t rightStartOffset = topCount + (wInputActual + left) * cOutputActualAlign;

    uint32_t downCount = down * wInputActualAmend * cOutputActualAlign;
    uint16_t downRepeatTimes = (downCount + computeSize - 1) / computeSize;
    int32_t downStartOffset = (hInputActual + top) * wInputActualAmend * cOutputActualAlign;
    uint16_t nOutputActual = nOutputActual_;
    int32_t nStartOffset = hInputActualAmend * wInputActualAmend * cOutputActualAlign;
    __VEC_SCOPE__

    {
        AscendC::Reg::RegTensor<T1> negInfReg;
        PoolUtils::Compute::DuplicateNegInfReg<T1>(negInfReg);
        for (uint16_t n = 0; n < nOutputActual; n++) {
            int32_t nOffset = n * nStartOffset;
            // top
            uint32_t topCountTmp = topCount;
            for (uint16_t i = 0; i < topRepeatTimes; i++) {
                AscendC::Reg::MaskReg preg = AscendC::Reg::UpdateMask<T1>(topCountTmp);
                AscendC::Reg::StoreAlign(xLocalAddr + nOffset + i * computeSize, negInfReg, preg);
            }

            // left
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t leftOffset = hIndex * wInputActualAmend * cOutputActualAlign + leftStartOffset;
                uint32_t leftCount = leftSingleRowCount;
                for (uint16_t i = 0; i < leftSingleRowRepeatTimes; i++) {
                    AscendC::Reg::MaskReg preg = AscendC::Reg::UpdateMask<T1>(leftCount);
                    AscendC::Reg::StoreAlign(xLocalAddr + nOffset + leftOffset + i * computeSize, negInfReg, preg);
                }
            }

            // right
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t rightOffset = hIndex * wInputActualAmend * cOutputActualAlign + rightStartOffset;
                uint32_t rightCount = rightSingleRowCount;
                for (uint16_t i = 0; i < rightSingleRowRepeatTimes; i++) {
                    AscendC::Reg::MaskReg preg = AscendC::Reg::UpdateMask<T1>(rightCount);
                    AscendC::Reg::StoreAlign(xLocalAddr + nOffset + rightOffset + i * computeSize, negInfReg, preg);
                }
            }

            // down
            uint32_t downCountTmp = downCount;
            for (uint16_t i = 0; i < downRepeatTimes; i++) {
                AscendC::Reg::MaskReg preg = AscendC::Reg::UpdateMask<T1>(downCountTmp);
                AscendC::Reg::StoreAlign(xLocalAddr + nOffset + downStartOffset + i * computeSize, negInfReg, preg);
            }
        }
    }
}

} // namespace Compute
} // namespace PoolUtils

#endif // POOL_UTILS_ARCH35_COMPUTE_MAX_POOL_WITH_ARGMAX_NHWC_BIG_C_COMPUTE_H_
