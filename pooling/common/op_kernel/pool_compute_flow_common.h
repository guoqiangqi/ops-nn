/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef POOLING_COMMON_POOL_COMPUTE_FLOW_COMMON_H_
#define POOLING_COMMON_POOL_COMPUTE_FLOW_COMMON_H_

#include "kernel_operator.h"
#include "pool_kernel_common.h"

namespace PoolingCommon {

// BaseComputeCommon — identical control flow in max_pool_v3_big_kernel and max_pool_with_argmax_v3_big_kernel
// Policy must provide:
//   CalcKernelSize(idx, out_kH, out_kW, out_offset)
//   InitOutLocal<SPLIT>(localIdx)
//   SplitKernelProcess(localIdx, kH, kW, offset, maxCount)
//   NoSplitKernelProcess(localIdx, kH, kW, offset, maxCount)
//   CopyMaxOut(idx)
// Context holds: beginIdx, endIdx, maxCount, OUT_BUFFER_LEN
template <typename Policy>
__aicore__ inline void BaseComputeCommon(Policy& policy, int64_t beginIdx, int64_t endIdx, int64_t maxCount)
{
    int64_t curkH = 1;
    int64_t curkW = 1;
    int64_t curInOffset = 0;
    constexpr int32_t maxLocalLen = staticSlice;
    for (int64_t idx = beginIdx; idx < endIdx; idx++) {
        policy.CalcKernelSize(idx, curkH, curkW, curInOffset);
        int32_t localCurIdx = (idx - beginIdx) % maxLocalLen;
        if constexpr (policy.splitKernel) {
            policy.template InitOutLocal<true>(localCurIdx);
            policy.SplitKernelProcess(localCurIdx, curkH, curkW, curInOffset, maxCount);
        } else {
            policy.template InitOutLocal<false>(localCurIdx);
            policy.NoSplitKernelProcess(localCurIdx, curkH, curkW, curInOffset, maxCount);
        }
        policy.CopyMaxOut(idx);
    }
}

// PaddingCommon — identical 3-arg delegation in nosplit/splitd
template <typename Policy>
__aicore__ inline void PaddingCommon(Policy& policy, const uint32_t& partDWoPad, const uint32_t& partHWoPad,
                                     const uint32_t& partWWoPad, const uint32_t pDL, const uint32_t pDR,
                                     const uint32_t pHL, const uint32_t pHR, const uint32_t pWL, const uint32_t pWR)
{
    policy.PaddingW(partDWoPad, partHWoPad, partWWoPad, pWL, pWR);
    policy.PaddingH(partDWoPad, partHWoPad, pHL, pHR);
    policy.PaddingD(partDWoPad, pDL, pDR);
}

// TransposeBackCommon — identical half+float overloads in nosplit/huge_kernel
template <typename Policy, typename V>
__aicore__ inline void TransposeBackValsCommon(Policy& policy, uint32_t partNC, uint32_t outputOffset)
{
    uint64_t dstLocalList[16]; // NCHW_CONV_ADDR_LIST_SIZE
    uint64_t srcLocalList[16];
    policy.template TransposeBackVals<V>(dstLocalList, srcLocalList, partNC);
    policy.CopyOutVals(outputOffset, partNC);
    policy.TransposeBackInds(dstLocalList, srcLocalList);
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_COMPUTE_FLOW_COMMON_H_
