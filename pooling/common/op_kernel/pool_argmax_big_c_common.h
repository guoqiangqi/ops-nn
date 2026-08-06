/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#ifndef POOLING_COMMON_POOL_ARGMAX_BIG_C_COMMON_H_
#define POOLING_COMMON_POOL_ARGMAX_BIG_C_COMMON_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pool_kernel_common.h"

namespace PoolingCommon {

template <typename T1>
__aicore__ inline void FillPadNegVFBigCCommon(__local_mem__ T1* xLocalAddr, AscendC::MicroAPI::RegTensor<T1>& negInfReg,
                                              int32_t baseBlockTopOffset, int32_t baseBlockLeftOffset,
                                              int32_t baseBlockRightOffset, int32_t baseBlockDownOffset,
                                              int64_t hInputActual, int64_t wInputActual, int32_t cOutputActualAlign,
                                              int64_t hOutputActual, int64_t wOutputActual, int64_t hStride,
                                              int64_t wStride, int64_t hKernel, int64_t wKernel, int64_t nOutputActual)
{
    int32_t top = baseBlockTopOffset;
    int32_t left = baseBlockLeftOffset;
    int32_t right = baseBlockRightOffset;
    int32_t down = baseBlockDownOffset;
    int32_t hInputActualAmend = (hOutputActual - 1) * hStride + hKernel;
    int32_t wInputActualAmend = (wOutputActual - 1) * wStride + wKernel;
    uint32_t computeSize = AscendC::platform::GetVRegSize() / sizeof(T1);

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
    int32_t nStartOffset = hInputActualAmend * wInputActualAmend * cOutputActualAlign;
    __VEC_SCOPE__
    {
        for (uint16_t n = 0; n < static_cast<uint16_t>(nOutputActual); n++) {
            int32_t nOffset = n * nStartOffset;
            uint32_t topCountTmp = topCount;
            for (uint16_t i = 0; i < topRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(topCountTmp);
                AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + i * computeSize, negInfReg, preg);
            }
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t leftOffset = hIndex * wInputActualAmend * cOutputActualAlign + leftStartOffset;
                uint32_t leftCount = leftSingleRowCount;
                for (uint16_t i = 0; i < leftSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(leftCount);
                    AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + leftOffset + i * computeSize, negInfReg, preg);
                }
            }
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t rightOffset = hIndex * wInputActualAmend * cOutputActualAlign + rightStartOffset;
                uint32_t rightCount = rightSingleRowCount;
                for (uint16_t i = 0; i < rightSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(rightCount);
                    AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + rightOffset + i * computeSize, negInfReg, preg);
                }
            }
            uint32_t downCountTmp = downCount;
            for (uint16_t i = 0; i < downRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(downCountTmp);
                AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + downStartOffset + i * computeSize, negInfReg, preg);
            }
        }
    }
}

// NOTE: ScalarComputeBigCCommon and ArgmaxBigCContext were removed.
// v1/v3 ScalarCompute/CopyIn/CopyOut remain as duplicates (100+ lines each)
// because they mutate 40+ class member variables directly.
// Full dedup requires refactoring v1/v3 Process() to route all member state
// through Context, which is a larger architectural change.

} // namespace PoolingCommon
#endif
