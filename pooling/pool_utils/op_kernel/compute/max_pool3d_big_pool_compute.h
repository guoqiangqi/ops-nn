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
 * \file max_pool3d_big_pool_compute.h
 * \brief AdaptiveMaxPool3D/MaxPool3DWithArgmaxV2 big pool 模板共用的归约与下标换算接口。
 */

#ifndef POOL_UTILS_COMPUTE_MAX_POOL3D_BIG_POOL_COMPUTE_H_
#define POOL_UTILS_COMPUTE_MAX_POOL3D_BIG_POOL_COMPUTE_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

namespace PoolUtils {
namespace Compute {
namespace BigPool {

/*
 * 功能：对输入做 ReduceMax 归约，同时输出最大值与其下标。
 * 说明：bfloat16_t 需先 Cast 到 float 再归约，因此按输入类型分派到不同实现。
 */
template <typename T>
__aicore__ inline void ReduceMaxWithIndex(AscendC::LocalTensor<T>& xLocal, AscendC::LocalTensor<float>& castToFP32,
                                          AscendC::TBuf<>& maxUB, AscendC::TBuf<>& workLocalUB, uint32_t dataCount)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        AscendC::LocalTensor<float> maxOutLocal = maxUB.Get<float>();
        AscendC::LocalTensor<float> workLocal = workLocalUB.Get<float>();
        AscendC::Cast(castToFP32, xLocal, AscendC::RoundMode::CAST_NONE, dataCount);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxOutLocal, castToFP32, workLocal, dataCount, true);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        AscendC::LocalTensor<T> maxOutLocal = maxUB.Get<T>();
        AscendC::LocalTensor<T> workLocal = workLocalUB.Get<T>();
        AscendC::ReduceMax<T>(maxOutLocal, xLocal, workLocal, dataCount, true);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

/*
 * 功能：由对齐后的 index 反推真实 index。
 * 说明：搬入时按 blockNum 对齐补 pad，需要按 pad 个数扣除。
 */
__aicore__ inline int64_t CeilValue(int64_t inputValue, int64_t upperValue)
{
    if (upperValue == 0) {
        return inputValue;
    }
    return (inputValue + upperValue - 1) / upperValue * upperValue;
}

__aicore__ inline int32_t KernelRealIndex(int32_t index, int64_t blockLen, int64_t blockNum)
{
    int64_t blockLenAlign = CeilValue(blockLen, blockNum); // 计算对齐值
    int64_t alignNum = blockLenAlign - blockLen;           // 计算pad个数
    if (alignNum != 0) {
        return index - alignNum * (index / blockLenAlign); // 反推真实index
    }
    return index;
}

} // namespace BigPool
} // namespace Compute
} // namespace PoolUtils

#endif // POOL_UTILS_COMPUTE_MAX_POOL3D_BIG_POOL_COMPUTE_H_
