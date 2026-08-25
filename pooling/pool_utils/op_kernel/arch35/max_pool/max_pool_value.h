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
 * \file max_pool_value.h
 * \brief Negative-infinity register setup and padding fill for max pooling
 */
#ifndef MAX_POOL_VALUE_H_
#define MAX_POOL_VALUE_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"

namespace PoolCommon {

using namespace AscendC;

/*!
 * \brief Duplicate negative infinity into a register (aicore entry)
 * \tparam T float, half, or bfloat16_t
 * \param negInfReg Destination register
 */
template <typename T>
__aicore__ inline void DuplicateNegInfReg(MicroAPI::RegTensor<T>& negInfReg)
{
    constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
    constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;
    constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;
    using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;

    if constexpr (std::is_same<T, float>::value) {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT32_NEG_INF));
    } else if constexpr (std::is_same<T, half>::value) {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT16_NEG_INF));
    } else {
        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (BFLOAT16_NEG_INF));
    }
}

/*!
 * \brief DuplicateNegInfReg variant for simd_callee (VF) context
 */
template <typename T>
__simd_callee__ inline void DuplicateNegInfRegVF(MicroAPI::RegTensor<T>& negInfReg)
{
    constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
    constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;
    constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;
    using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;

    if constexpr (std::is_same<T, float>::value) {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT32_NEG_INF));
    } else if constexpr (std::is_same<T, half>::value) {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT16_NEG_INF));
    } else {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, (BFLOAT16_NEG_INF));
    }
}

/*!
 * \brief Fill padding regions of a UB buffer with negative-infinity using VF registers
 * \tparam T Element type
 * \param xLocalAddr UB buffer address
 * \param top Top padding rows
 * \param left Left padding cols
 * \param right Right padding cols
 * \param down Bottom padding rows
 * \param wInputActual Actual width before padding
 * \param hInputActual Actual height before padding
 * \param cOutputActualAlign Aligned channel count
 * \param nOutputActual Batch count
 * \param hInputActualAmend Amended height including padding
 * \param wInputActualAmend Amended width including padding
 */
template <typename T>
__aicore__ inline void FillPadNegVFCommon(__ubuf__ T* xLocalAddr, int32_t top, int32_t left, int32_t right,
                                          int32_t down, int32_t wInputActual, int32_t hInputActual,
                                          int32_t cOutputActualAlign, uint16_t nOutputActual, int32_t hInputActualAmend,
                                          int32_t wInputActualAmend)
{
    uint32_t computeSize = Ops::Base::GetVRegSize() / sizeof(T);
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
        AscendC::MicroAPI::RegTensor<T> negInfReg;
        PoolCommon::DuplicateNegInfReg(negInfReg);
        for (uint16_t n = 0; n < nOutputActual; n++) {
            int32_t nOffset = n * nStartOffset;
            uint32_t topCountTmp = topCount;
            for (uint16_t i = 0; i < topRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(topCountTmp);
                AscendC::MicroAPI::StoreAlign(xLocalAddr + nOffset + i * computeSize, negInfReg, preg);
            }
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t leftOffset = hIndex * wInputActualAmend * cOutputActualAlign + leftStartOffset;
                uint32_t leftCount = leftSingleRowCount;
                for (uint16_t i = 0; i < leftSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(leftCount);
                    AscendC::MicroAPI::StoreAlign(xLocalAddr + nOffset + leftOffset + i * computeSize, negInfReg, preg);
                }
            }
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t rightOffset = hIndex * wInputActualAmend * cOutputActualAlign + rightStartOffset;
                uint32_t rightCount = rightSingleRowCount;
                for (uint16_t i = 0; i < rightSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(rightCount);
                    AscendC::MicroAPI::StoreAlign(xLocalAddr + nOffset + rightOffset + i * computeSize, negInfReg,
                                                  preg);
                }
            }
            uint32_t downCountTmp = downCount;
            for (uint16_t i = 0; i < downRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(downCountTmp);
                AscendC::MicroAPI::StoreAlign(xLocalAddr + nOffset + downStartOffset + i * computeSize, negInfReg,
                                              preg);
            }
        }
    }
}

} // namespace PoolCommon

#endif // MAX_POOL_VALUE_H_
