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
 * \file max_pool_grad_with_argmax_nhwc_merge_wc_kernel_common.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_WITH_ARGMAX_NHWC_MERGE_WC_KERNEL_COMMON_H_
#define MAX_POOL_GRAD_WITH_ARGMAX_NHWC_MERGE_WC_KERNEL_COMMON_H_

#include "max_pool_grad_with_argmax_nhwc_kernel_common.h"

namespace MaxPoolGradWithArgmaxNHWCNameSpace {
template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE = 0, const uint32_t VER = VER_NORMAL>
class MaxPoolGradWithArgmaxKernelNHWCMergeWCBase
    : public MaxPoolGradWithArgmaxKernelNHWCBase<
          T1, T2, T3, IS_CHECK_RANGE, VER,
          MaxPoolGradWithArgmaxKernelNHWCMergeWCBase<T1, T2, T3, IS_CHECK_RANGE, VER>> {
public:
    template <const bool IS_OVERLAP>
    __aicore__ inline void ConCProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                      __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
    {
        using IndexT = std::conditional_t<std::is_same_v<T3, int32_t>, int32_t, int64_t>;
        IndexT wOutput = static_cast<IndexT>(this->wOutput_);
        uint16_t cOutputActual = this->cOutputActual_;
        uint16_t cOutputAligned = this->cOutputAligned_;

        uint16_t nOutputActual = static_cast<uint16_t>(this->nOutputActual_);
        int32_t wOutputActual = static_cast<int32_t>(this->wOutputActual_);
        int32_t hOutputActual = static_cast<int32_t>(this->hOutputActual_);

        IndexT curHIndex = static_cast<IndexT>(this->hAxisIndex_ * this->hOutputInner_);
        IndexT curWIndex = static_cast<IndexT>(this->wAxisIndex_ * this->wOutputInner_);
        IndexT wArgmaxActual = static_cast<IndexT>(this->wArgmaxActual_);
        uint16_t hArgmaxActual = this->hArgmaxActual_;

        uint16_t hProBatchSize = this->curHProBatchSize_;
        uint16_t wProBatchSize = this->curWProBatchSize_;
        uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;

        uint16_t computeSizeT2 = this->V_REG_SIZE / sizeof(T2);
        uint16_t concurrencyCount = computeSizeT2 / cOutputActual;

        uint16_t repeatimes = wFullBatchCount / concurrencyCount;
        uint16_t wRemain = wArgmaxActual - repeatimes * wProBatchSize * concurrencyCount;
        uint32_t wRemainBatch = wRemain / wProBatchSize;
        uint16_t wRemainTail = wRemain % wProBatchSize;

        uint32_t mask0 = concurrencyCount * cOutputActual;
        uint32_t mask1 = wRemainBatch * cOutputActual;
        uint32_t mask2 = 1 * cOutputActual;

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
            GenInitial3DIndicesNhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                    wArgmaxActual, wFullBatchCount, cOutputActual, cOutputAligned);
            AscendC::Reg::MaskReg allMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::DataCopy(helpAddr, initialRegIndex, allMask);
        }

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(hOutputActual) *
                               static_cast<uint32_t>(wOutputActual) * static_cast<uint32_t>(cOutputAligned);
            uint32_t nArgmaxOffset = static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(hArgmaxActual) *
                                     static_cast<uint32_t>(wArgmaxActual) * static_cast<uint32_t>(cOutputAligned);

            __VEC_SCOPE__
            {
                AscendC::Reg::RegTensor<T3> wOutputConstReg;
                AscendC::Reg::Duplicate(wOutputConstReg, T3(wOutput));

                AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
                AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;

                AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                AscendC::Reg::DataCopy(initialRegIndex, helpAddr);
                for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            T2 offset = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize +
                                         hIdx * wArgmaxActual) *
                                            cOutputAligned +
                                        nArgmaxOffset;

                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex,
                                wOutputActual, hOutputActual, cOutputAligned, 0, nOffset, cOutputActual,
                                wOutputConstReg);
                        }
                    }

                    // batch mask
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                        cOutputAligned +
                                    nArgmaxOffset;

                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }

                    // remain tail
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 offset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                     repeatimes * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                        cOutputAligned +
                                    nArgmaxOffset;

                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }
                }
            }
        }
    }
};
} // namespace MaxPoolGradWithArgmaxNHWCNameSpace
#endif // MAX_POOL_GRAD_WITH_ARGMAX__NHWC_KERNEL_H_
