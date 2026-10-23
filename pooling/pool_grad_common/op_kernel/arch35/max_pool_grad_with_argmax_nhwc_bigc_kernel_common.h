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
 * \file max_pool_grad_with_argmax_nhwc_bigc_kernel_common.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_WITH_ARGMAX_NHWC_BIGC_KERNEL_COMMON_H_
#define MAX_POOL_GRAD_WITH_ARGMAX_NHWC_BIGC_KERNEL_COMMON_H_

#include "max_pool_grad_with_argmax_nhwc_kernel_common.h"

namespace MaxPoolGradWithArgmaxNHWCNameSpace {
template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE = 0, const uint32_t VER = VER_NORMAL>
class MaxPoolGradWithArgmaxKernelNHWCBigcBase
    : public MaxPoolGradWithArgmaxKernelNHWCBase<
          T1, T2, T3, IS_CHECK_RANGE, VER, MaxPoolGradWithArgmaxKernelNHWCBigcBase<T1, T2, T3, IS_CHECK_RANGE, VER>> {
public:
    template <const bool IS_OVERLAP>
    __aicore__ inline void ConCProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                      __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t*)
    {
        using IndexT = std::conditional_t<std::is_same_v<T3, int32_t>, int32_t, int64_t>;
        IndexT wOutput = static_cast<IndexT>(this->wOutput_);
        int32_t cOutput = static_cast<int32_t>(this->cOutput_);

        uint16_t nOutputActual = static_cast<uint16_t>(this->nOutputActual_);
        // Tile sizes are UB-bounded; only global indices/offsets depend on T3.
        int32_t hOutputActual = static_cast<int32_t>(this->hOutputActual_);
        int32_t wOutputActual = static_cast<int32_t>(this->wOutputActual_);

        IndexT curHIndex = static_cast<IndexT>(this->hAxisIndex_ * this->hOutputInner_);
        IndexT curWIndex = static_cast<IndexT>(this->wAxisIndex_ * this->wOutputInner_);

        uint16_t hArgmaxActual = this->hArgmaxActual_;
        uint16_t wArgmaxActual = this->wArgmaxActual_;
        uint16_t cOutputAligned = this->cOutputAligned_;
        uint16_t cOutputActual = this->cOutputActual_;

        uint16_t computeSizeT2 = this->V_REG_SIZE / sizeof(T2);
        uint16_t cRepeatimes = cOutputActual / computeSizeT2;
        uint16_t cRemain = cOutputActual - cRepeatimes * computeSizeT2;
        uint16_t cRemainLoopTimes = cRemain == 0 ? 0 : 1;
        uint16_t cLoopTimes = cRepeatimes + cRemainLoopTimes;

        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int32_t> zeroConstReg;
            AscendC::Reg::RegTensor<int32_t> wMaxReg;
            AscendC::Reg::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::Reg::Duplicate(zeroConstReg, T2(0));
                AscendC::Reg::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::Reg::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::Reg::RegTensor<T3> wOutputConstReg;
            AscendC::Reg::Duplicate(wOutputConstReg, T3(wOutput));

            for (uint16_t cIdx = 0; cIdx < cLoopTimes; ++cIdx) {
                uint16_t cSize = cIdx < cRepeatimes ? computeSizeT2 : cRemain;
                uint32_t cOffset = cIdx * computeSizeT2;
                for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
                    uint32_t nOffset = static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(hOutputActual) *
                                       static_cast<uint32_t>(wOutputActual) * static_cast<uint32_t>(cOutputAligned);
                    for (uint16_t hIdx = 0; hIdx < hArgmaxActual; ++hIdx) {
                        for (uint16_t wIdx = 0; wIdx < wArgmaxActual; ++wIdx) {
                            uint32_t argmaxOffset = ((nIdx * hArgmaxActual + hIdx) * wArgmaxActual + wIdx) *
                                                        cOutputAligned +
                                                    cOffset;
                            DoSingleCNhwc<T1, T2, T3, IS_CHECK_RANGE, VER, IS_OVERLAP>(
                                yAddr, gradAddr, argmaxAddr, argmaxOffset, cSize, curHIndex, curWIndex, wOutputActual,
                                cOutputAligned, cOffset, nOffset, cOutputActual, cOutput, zeroConstReg, wMaxReg,
                                hMaxReg, wOutputConstReg);
                        }
                    }
                }
            }
        }
    }
};
} // namespace MaxPoolGradWithArgmaxNHWCNameSpace
#endif // MAX_POOL_GRAD_WITH_ARGMAX_NHWC_BIGC_KERNEL_COMMON_H_
