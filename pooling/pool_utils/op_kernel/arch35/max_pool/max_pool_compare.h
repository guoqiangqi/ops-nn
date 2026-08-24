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
 * \file max_pool_compare.h
 * \brief Common comparison and update functions for max pooling operators
 */
#ifndef MAX_POOL_COMPARE_H_
#define MAX_POOL_COMPARE_H_

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace PoolCommon {

using namespace AscendC;

/*!
 * \brief Update max value and index if val is greater or NaN
 * \tparam VALUE_T Value type
 * \tparam PROCESS_T Index offset type
 * \param val Current value being compared
 * \param idxOffset Index offset corresponding to val
 * \param maxVal Pointer to running maximum (updated in place)
 * \param maxIdx Pointer to running argmax index (updated in place)
 */
template <typename VALUE_T, typename PROCESS_T>
__simt_callee__ __aicore__ inline void CycleUpdate(VALUE_T val, PROCESS_T idxOffset, VALUE_T* maxVal, PROCESS_T* maxIdx)
{
    if ((static_cast<VALUE_T>(val) > *maxVal) || isnan(static_cast<float>(val))) {
        *maxIdx = idxOffset;
        *maxVal = val;
    }
}

/*!
 * \brief CycleUpdate variant with explicit NaN propagation control
 * \tparam NANPROP_T 1 = NaN propagates (using <= negation), 0 = strict greater-than
 */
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

#endif // MAX_POOL_COMPARE_H_
