/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef POOLING_COMMON_POOL_DIVISOR_COMMON_H_
#define POOLING_COMMON_POOL_DIVISOR_COMMON_H_

#include "kernel_operator.h"

namespace PoolingCommon {

struct PoolDivisorParam {
    int64_t kD = 1, kH = 1, kW = 1;
    int64_t sD = 1, sH = 1, sW = 1;
    int64_t dIn = 1, hIn = 1, wIn = 1;
    int64_t dOut = 1, hOut = 1, wOut = 1;
};

// ComputeDivisorDispatchCommon — identical 8-case switch in avg_pool and pool_3d_common
// The callees (ComputeDivisorImplB32/B64) differ between 2D and 3D due to CalcDivisorParam structure.
// Common dispatch, different impls:
template <typename B32Callable, typename B64Callable>
__aicore__ inline void ComputeDivisorDispatchCommon(int64_t computeMode, __local_mem__ float* dstAddr,
                                                    const PoolDivisorParam& param, int64_t start, int64_t num,
                                                    B32Callable&& b32Callable, B64Callable&& b64Callable)
{
    switch (computeMode) {
        case 0:
            b32Callable.template operator()<false, false>(dstAddr, param, start, num);
            break;
        case 1:
            b32Callable.template operator()<false, true>(dstAddr, param, start, num);
            break;
        case 2:
            b32Callable.template operator()<true, false>(dstAddr, param, start, num);
            break;
        case 3:
            b32Callable.template operator()<true, true>(dstAddr, param, start, num);
            break;
        case 4:
            b64Callable.template operator()<false, false>(dstAddr, param, start, num);
            break;
        case 5:
            b64Callable.template operator()<false, true>(dstAddr, param, start, num);
            break;
        case 6:
            b64Callable.template operator()<true, false>(dstAddr, param, start, num);
            break;
        case 7:
            b64Callable.template operator()<true, true>(dstAddr, param, start, num);
            break;
    }
}

} // namespace PoolingCommon
#endif
