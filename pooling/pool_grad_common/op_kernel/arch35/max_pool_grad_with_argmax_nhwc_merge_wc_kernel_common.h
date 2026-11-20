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
    template <const bool IS_OVERLAP>
    __simd_vf__ void ConCProcVF_simd_vf_4(int64_t wOutput, __ubuf__ uint32_t* helpAddr, uint16_t nOutputActual,
                                          int64_t hOutputActual, int64_t wOutputActual, uint16_t cOutputAligned,
                                          uint16_t hArgmaxActual, int64_t wArgmaxActual, uint16_t wRemainTail,
                                          uint32_t wRemainBatch, uint16_t wProBatchSize, uint16_t repeatimes,
                                          uint16_t concurrencyCount, __ubuf__ computeType* yAddr, __ubuf__ T1* gradAddr,
                                          __ubuf__ T2* argmaxAddr, uint32_t mask2, int64_t curHIndex, int64_t curWIndex,
                                          uint16_t cOutputActual)
    {
        AscendC::Reg::RegTensor<T3> wOutputConstReg;
        AscendC::Reg::Duplicate(wOutputConstReg, T3(wOutput));

        AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
        AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;

        AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::DataCopy(initialRegIndex, helpAddr);

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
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

    template <const bool IS_OVERLAP>
    __simd_vf__ void vec_scope_simd_vf_3(int64_t wOutput, __ubuf__ uint32_t* helpAddr, uint16_t wProBatchSize,
                                         uint16_t repeatimes, uint16_t concurrencyCount, uint16_t hIdx,
                                         int64_t wArgmaxActual, uint16_t cOutputAligned, uint32_t nArgmaxOffset,
                                         __ubuf__ computeType* yAddr, __ubuf__ T1* gradAddr, __ubuf__ T2* argmaxAddr,
                                         uint32_t mask1, int64_t curHIndex, int64_t curWIndex, int64_t wOutputActual,
                                         int64_t hOutputActual, uint32_t nOffset, uint16_t cOutputActual)
    {
        AscendC::Reg::RegTensor<T3> wOutputConstReg;
        AscendC::Reg::Duplicate(wOutputConstReg, T3(wOutput));

        AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
        AscendC::Reg::RegTensor<uint32_t> parallelRegIndex;

        AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::DataCopy(initialRegIndex, helpAddr);
        // batch  mask
        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
            T2 offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                            cOutputAligned +
                        nArgmaxOffset;

            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
            DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual,
                hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
        }
    }

    template <const bool IS_OVERLAP>
    __simd_vf__ void vec_scope_simd_vf_2(int64_t wOutput, __ubuf__ uint32_t* helpAddr, uint16_t hArgmaxActual,
                                         uint16_t repeatimes, uint16_t wProBatchSize, uint16_t concurrencyCount,
                                         int64_t wArgmaxActual, uint16_t cOutputAligned, uint32_t nArgmaxOffset,
                                         __ubuf__ computeType* yAddr, __ubuf__ T1* gradAddr, __ubuf__ T2* argmaxAddr,
                                         uint32_t mask0, int64_t curHIndex, int64_t curWIndex, int64_t wOutputActual,
                                         int64_t hOutputActual, uint32_t nOffset, uint16_t cOutputActual)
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
                    T2 offset = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;

                    AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }
    __simd_vf__ void ConCProcVF_simd_vf_1(uint16_t wProBatchSize, uint16_t hProBatchSize, int64_t wArgmaxActual,
                                          uint32_t wFullBatchCount, uint16_t cOutputActual, uint16_t cOutputAligned,
                                          __ubuf__ uint32_t* helpAddr)
    {
        AscendC::Reg::RegTensor<uint32_t> initialRegIndex;
        GenInitial3DIndicesNhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                wArgmaxActual, wFullBatchCount, cOutputActual, cOutputAligned);
        AscendC::Reg::MaskReg allMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::DataCopy(helpAddr, initialRegIndex, allMask);
    }

public:
    template <const bool IS_OVERLAP>
    __aicore__ inline void ConCProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                      __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
    {
        int64_t wOutput = this->wOutput_;
        uint16_t cOutputActual = this->cOutputActual_;
        uint16_t cOutputAligned = this->cOutputAligned_;

        uint16_t nOutputActual = static_cast<uint16_t>(this->nOutputActual_);
        int64_t wOutputActual = this->wOutputActual_;
        int64_t hOutputActual = this->hOutputActual_;

        int64_t curHIndex = this->hAxisIndex_ * this->hOutputInner_;
        int64_t curWIndex = this->wAxisIndex_ * this->wOutputInner_;
        int64_t wArgmaxActual = this->wArgmaxActual_;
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

        ConCProcVF_simd_vf_1(wProBatchSize, hProBatchSize, wArgmaxActual, wFullBatchCount, cOutputActual,
                             cOutputAligned, helpAddr);

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;

            vec_scope_simd_vf_2<IS_OVERLAP>(wOutput, helpAddr, hArgmaxActual, repeatimes, wProBatchSize,
                                            concurrencyCount, wArgmaxActual, cOutputAligned, nArgmaxOffset, yAddr,
                                            gradAddr, argmaxAddr, mask0, curHIndex, curWIndex, wOutputActual,
                                            hOutputActual, nOffset, cOutputActual);
        }

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;

            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                vec_scope_simd_vf_3<IS_OVERLAP>(wOutput, helpAddr, wProBatchSize, repeatimes, concurrencyCount, hIdx,
                                                wArgmaxActual, cOutputAligned, nArgmaxOffset, yAddr, gradAddr,
                                                argmaxAddr, mask1, curHIndex, curWIndex, wOutputActual, hOutputActual,
                                                nOffset, cOutputActual);
            }
        }

        ConCProcVF_simd_vf_4<IS_OVERLAP>(wOutput, helpAddr, nOutputActual, hOutputActual, wOutputActual, cOutputAligned,
                                         hArgmaxActual, wArgmaxActual, wRemainTail, wRemainBatch, wProBatchSize,
                                         repeatimes, concurrencyCount, yAddr, gradAddr, argmaxAddr, mask2, curHIndex,
                                         curWIndex, cOutputActual);
    }
};
} // namespace MaxPoolGradWithArgmaxNHWCNameSpace
#endif // MAX_POOL_GRAD_WITH_ARGMAX__NHWC_KERNEL_H_
