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
 * \file pool_kernel_common.h
 * \brief Common kernel utilities for pooling operators: SetNegInfReg, SToVSync, CycleUpdate
 */
#ifndef POOL_KERNEL_COMMON_H_
#define POOL_KERNEL_COMMON_H_

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace PoolCommon {

using namespace AscendC;

template <typename T>
__aicore__ inline void SetNegInfReg(MicroAPI::RegTensor<T>& negInfReg)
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

__aicore__ inline void SToVSync()
{
    event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIDSToV);
    WaitFlag<HardEvent::S_V>(eventIDSToV);
}

template <typename VALUE_T, typename PROCESS_T>
__simt_callee__ __aicore__ inline void CycleUpdate(VALUE_T val, PROCESS_T idxOffset, VALUE_T* maxVal, PROCESS_T* maxIdx)
{
    if ((static_cast<VALUE_T>(val) > *maxVal) || isnan(static_cast<float>(val))) {
        *maxIdx = idxOffset;
        *maxVal = val;
    }
}

template <typename VALUE_T, typename TYPE_T, const uint32_t NANPROP_T>
__simt_callee__ __aicore__ inline void CycleUpdateNanProp(VALUE_T val, TYPE_T idxOffset, VALUE_T* maxVal,
                                                          TYPE_T* maxIdx)
{
    if constexpr (NANPROP_T == 1) {
        if (!(static_cast<VALUE_T>(val) <= *maxVal)) {
            *maxIdx = idxOffset;
            *maxVal = val;
        }
    } else {
        if (static_cast<VALUE_T>(val) > *maxVal) {
            *maxIdx = idxOffset;
            *maxVal = val;
        }
    }
}

} // namespace PoolCommon

#endif // POOL_KERNEL_COMMON_H_
