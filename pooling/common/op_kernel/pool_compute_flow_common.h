/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef POOLING_COMMON_POOL_COMPUTE_FLOW_COMMON_H_
#define POOLING_COMMON_POOL_COMPUTE_FLOW_COMMON_H_

#include "kernel_operator.h"

namespace PoolingCommon {

template <bool SPLIT_KERNEL, int32_t OUT_BUF_LEN, typename Kernel>
__aicore__ inline void BaseComputeCommon(Kernel& k, int64_t beginIdx, int64_t endIdx, int64_t maxCount)
{
    int64_t curkH = 1;
    int64_t curkW = 1;
    int64_t curInOffset = 0;
    constexpr int32_t maxLocalLen = OUT_BUF_LEN;
    for (int64_t idx = beginIdx; idx < endIdx; idx++) {
        k.CalcKernelSize(idx, curkH, curkW, curInOffset);
        int32_t localCurIdx = (idx - beginIdx) % maxLocalLen;
        if constexpr (SPLIT_KERNEL) {
            k.template InitOutLocal<true>(localCurIdx);
            k.SplitKernelProcess(localCurIdx, curkH, curkW, curInOffset, maxCount);
        } else {
            k.template InitOutLocal<false>(localCurIdx);
            k.NoSplitKernelProcess(localCurIdx, curkH, curkW, curInOffset, maxCount);
        }
        k.CopyMaxOut(idx);
    }
}

} // namespace PoolingCommon
#endif
