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
 * \file max_pool_grad_with_argmax_nhwc_merge_hwc_kernel_common.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_WITH_ARGMAX_NHWC_MERGE_HWC_KERNEL_COMMON_H_
#define MAX_POOL_GRAD_WITH_ARGMAX_NHWC_MERGE_HWC_KERNEL_COMMON_H_

#include "max_pool_grad_with_argmax_nhwc_kernel_common.h"

namespace MaxPoolGradWithArgmaxNHWCNameSpace {
template <typename T1, typename T2, const uint32_t IS_CHECK_RANGE = 0, const uint32_t VER = VER_NORMAL>
class MaxPoolGradWithArgmaxKernelNHWCMergeHWCBase
    : public MaxPoolGradWithArgmaxKernelNHWCBase<
          T1, T2, int32_t, IS_CHECK_RANGE, VER,
          MaxPoolGradWithArgmaxKernelNHWCMergeHWCBase<T1, T2, IS_CHECK_RANGE, VER>> {
public:
    template <const bool IS_OVERLAP>
    __aicore__ inline void ConCProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                      __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
    {
        // This kernel is dispatched only for tiling keys 500/501, i.e. when the x plane
        // hX * wX * cX fits in int32; the output coordinates below therefore also fit.
        uint16_t nOutputActual = static_cast<uint16_t>(this->nOutputActual_);
        int32_t hOutputActual = static_cast<int32_t>(this->hOutputActual_);
        int32_t wOutputActual = static_cast<int32_t>(this->wOutputActual_);

        int32_t curHIndex = static_cast<int32_t>(this->hAxisIndex_ * this->hOutputInner_);
        int32_t curWIndex = static_cast<int32_t>(this->wAxisIndex_ * this->wOutputInner_);

        uint16_t hArgmaxActual = this->hArgmaxActual_;
        uint16_t wArgmaxActual = this->wArgmaxActual_;
        uint16_t cOutputActual = this->cOutputActual_;
        uint16_t cOutputAligned = this->cOutputAligned_;

        uint16_t computeSizeT2 = this->V_REG_SIZE / sizeof(T2);
        uint16_t concurrencyCount = computeSizeT2 / cOutputActual;

        uint16_t hProBatchSize = this->curHProBatchSize_;
        uint16_t wProBatchSize = this->curWProBatchSize_;

        int32_t wOutput = static_cast<int32_t>(this->wOutput_);

        uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
        uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
        uint16_t wRemainTail = wArgmaxActual % wProBatchSize;

        uint16_t hConcurrentCount = concurrencyCount / wFullBatchCount;

        uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
        uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

        uint16_t hRemainBatchCount = hRemain / hProBatchSize;
        uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

        uint32_t mask0 = wFullBatchCount * hConcurrentCount * cOutputActual;
        uint32_t mask1 = 1 * hConcurrentCount * cOutputActual;
        uint32_t mask2 = wFullBatchCount * hRemainBatchCount * cOutputActual;
        uint32_t mask3 = 1 * hRemainBatchCount * cOutputActual;
        uint32_t mask4 = wFullBatchCount * cOutputActual;
        uint32_t mask5 = 1 * cOutputActual;

        // Merge index generation with the main batch loop to avoid one VF entry/exit and
        // the helpAddr round-trip. The remain-row loop stays in a separate VF because a
        // fully merged VF exceeds the 6144-byte VF stack limit.
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int32_t> wOutputConstReg;
            AscendC::Reg::Duplicate(wOutputConstReg, wOutput);

            AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;
            AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

            GenInitial3DIndicesNhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                    wArgmaxActual, wFullBatchCount, cOutputActual, cOutputAligned);
            Gen3DIndexOneNhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual,
                              cOutputActual, cOutputAligned);

            for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
                uint32_t nOffset = static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(hOutputActual) *
                                   static_cast<uint32_t>(wOutputActual) * static_cast<uint32_t>(cOutputAligned);
                uint32_t nArgmaxOffset = static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(hArgmaxActual) *
                                         static_cast<uint32_t>(wArgmaxActual) * static_cast<uint32_t>(cOutputAligned);
                for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        // 整batch
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                         hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                            cOutputAligned +
                                        nArgmaxOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex,
                                wOutputActual, hOutputActual, cOutputAligned, 0, nOffset, cOutputActual,
                                wOutputConstReg);
                        }
                        // 尾段零散点
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                         hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                            cOutputAligned +
                                        nArgmaxOffset;

                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                            DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex,
                                wOutputActual, hOutputActual, cOutputAligned, 0, nOffset, cOutputActual,
                                wOutputConstReg);
                        }
                    }
                }
            }

            AscendC::Reg::DataCopy(helpAddr, initialRegIndex, allMaskU32);
            AscendC::Reg::DataCopy(helpAddr + this->V_REG_SIZE / sizeof(uint32_t), initialRegIndexOne, allMaskU32);
        }
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int32_t> wOutputConstReg;
            AscendC::Reg::Duplicate(wOutputConstReg, wOutput);

            AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
            AscendC::Reg::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;

            AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::DataCopy(initialRegIndex, helpAddr);
            AscendC::Reg::DataCopy(initialRegIndexOne, helpAddr + this->V_REG_SIZE / sizeof(uint32_t));

            for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
                uint32_t nOffset = static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(hOutputActual) *
                                   static_cast<uint32_t>(wOutputActual) * static_cast<uint32_t>(cOutputAligned);
                uint32_t nArgmaxOffset = static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(hArgmaxActual) *
                                         static_cast<uint32_t>(wArgmaxActual) * static_cast<uint32_t>(cOutputAligned);
                // 尾行  完整hProBatch
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                     blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                        cOutputAligned +
                                    nArgmaxOffset;

                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                        DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }

                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                     blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                        cOutputAligned +
                                    nArgmaxOffset;

                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }
                }
                // 尾行  零散hProBatch
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                     hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                     blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                        cOutputAligned +
                                    nArgmaxOffset;

                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }

                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                     hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                     blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                        cOutputAligned +
                                    nArgmaxOffset;

                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, curHIndex, curWIndex, wOutputActual,
                            hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }
                }
            }
        }
    }
};
} // namespace MaxPoolGradWithArgmaxNHWCNameSpace
#endif // MAX_POOL_GRAD_WITH_ARGMAX__NHWC_KERNEL_H_
