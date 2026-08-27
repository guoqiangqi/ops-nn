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
 * \file max_pool_simt_cycle_update.h
 * \brief MaxPool/MaxPool3D SIMT 模板共用的最大值与下标滚动更新接口，NaN 优先传播。
 */

#ifndef POOL_UTILS_ARCH35_COMPUTE_MAX_POOL_SIMT_CYCLE_UPDATE_H_
#define POOL_UTILS_ARCH35_COMPUTE_MAX_POOL_SIMT_CYCLE_UPDATE_H_

#include "kernel_operator.h"

namespace PoolUtils {
namespace Compute {
namespace Simt {

template <typename VALUE_T, typename PROCESS_T>
__simt_callee__ __aicore__ inline static void CycleUpdate(VALUE_T val, PROCESS_T idxOffset, VALUE_T* maxVal,
                                                          PROCESS_T* maxIdx)
{
    if ((static_cast<VALUE_T>(val) > *maxVal) || isnan(static_cast<float>(val))) {
        *maxIdx = idxOffset;
        *maxVal = val;
    }
}

} // namespace Simt
} // namespace Compute
} // namespace PoolUtils

#endif // POOL_UTILS_ARCH35_COMPUTE_MAX_POOL_SIMT_CYCLE_UPDATE_H_
