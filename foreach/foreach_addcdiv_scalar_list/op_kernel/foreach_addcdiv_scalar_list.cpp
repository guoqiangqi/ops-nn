/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file foreach_addcdiv_scalar_list.cpp
 * \brief
 */

#include "kernel_operator.h"

#define DTYPE_SCALAR DTYPE_SCALARS

// op kernel building at build_out directory, it's not fully aligned with source code structure
// current op_kernel folder is absent in build_out directory, so the relative path to common has just one layer
#include "../foreach_utils/foreach_one_scalar_list_quaternary_implict_output.h"

using namespace AscendC;
using namespace Common::OpKernel;

constexpr uint8_t ADDCDIV_SCALAR_LIST_BYTE_PER_BLOCK = 32;

template <typename T>
__aicore__ void AddcDivListFloatAdapter(
    const LocalTensor<T>& dstLocal, const LocalTensor<T>& tensor1Local, const LocalTensor<T>& tensor2Local,
    const LocalTensor<T>& tensor3Local, const T& scalarVal, const int32_t& uValue)
{
    static constexpr AscendC::DivConfig config = {AscendC::DivAlgo::DIFF_COMPENSATION};
    AscendC::Div<T, config>(tensor2Local, tensor2Local, tensor3Local, uValue);
    PipeBarrier<PIPE_V>();
    Axpy<T, T>(tensor1Local, tensor2Local, scalarVal, uValue);
    if (dstLocal.GetPhyAddr() != tensor1Local.GetPhyAddr()) {
        PipeBarrier<PIPE_V>();
        if (uValue * sizeof(T) % ADDCDIV_SCALAR_LIST_BYTE_PER_BLOCK == 0) {
            DataCopy(dstLocal, tensor1Local, uValue);
        } else {
            int32_t dataCountInBlock = ADDCDIV_SCALAR_LIST_BYTE_PER_BLOCK / sizeof(T);
            DataCopy(dstLocal, tensor1Local, (uValue + dataCountInBlock - 1) / dataCountInBlock * dataCountInBlock);
        }
    }
}

template <typename T>
__aicore__ void ComputerPerCastForAddcDivScalarList(
    const LocalTensor<T>& tensor1Local, const LocalTensor<T>& tensor2Local, const LocalTensor<T>& tensor3Local,
    const LocalTensor<float>& float32Tensor, const float scalarValue, const uint32_t maxCastDataCount,
    const uint32_t index, const int64_t dataCount)
{
    Cast(float32Tensor, tensor2Local[index * maxCastDataCount], RoundMode::CAST_NONE, dataCount);
    PipeBarrier<PIPE_V>();
    Cast(float32Tensor[maxCastDataCount], tensor3Local[index * maxCastDataCount], RoundMode::CAST_NONE, dataCount);
    PipeBarrier<PIPE_V>();
    Cast(float32Tensor[maxCastDataCount * 2], tensor1Local[index * maxCastDataCount], RoundMode::CAST_NONE, dataCount);
    PipeBarrier<PIPE_V>();

    static constexpr AscendC::DivConfig config = {AscendC::DivAlgo::DIFF_COMPENSATION};
    AscendC::Div(float32Tensor, float32Tensor, float32Tensor[maxCastDataCount], dataCount);
    PipeBarrier<PIPE_V>();
    Axpy<float, float>(float32Tensor[maxCastDataCount * 2], float32Tensor, scalarValue, dataCount);
    PipeBarrier<PIPE_V>();

    Cast(tensor1Local[index * maxCastDataCount], float32Tensor[maxCastDataCount * 2], RoundMode::CAST_RINT, dataCount);
}

// === 新增：half/bfloat16 的 FP32 adapter（参照 AddcMulScalarListAdapter）===
template <typename T>
__aicore__ void AddcDivScalarListAdapter(
    const LocalTensor<T>& tensor1Local, const LocalTensor<T>& tensor2Local, const LocalTensor<T>& tensor3Local,
    const LocalTensor<float>& float32Tensor, const float scalarValue, const uint32_t maxCastDataCount,
    const int64_t dataCount)
{
    uint32_t castTimes = dataCount / maxCastDataCount;
    uint32_t castTimesRemainder = dataCount % maxCastDataCount;

    for (uint32_t i = 0; i < castTimes; i++) {
        ComputerPerCastForAddcDivScalarList<T>(
            tensor1Local, tensor2Local, tensor3Local, float32Tensor, scalarValue, maxCastDataCount, i,
            maxCastDataCount);
    }

    if (castTimesRemainder > 0) {
        ComputerPerCastForAddcDivScalarList<T>(
            tensor1Local, tensor2Local, tensor3Local, float32Tensor, scalarValue, maxCastDataCount, castTimes,
            castTimesRemainder);
    }
}

extern "C" __global__ __aicore__ void foreach_addcdiv_scalar_list(
    GM_ADDR tensor1, GM_ADDR tensor2, GM_ADDR tensor3, GM_ADDR scalar, GM_ADDR outputs, GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    // foreach(vector) not need workspace
    GM_ADDR userWS = nullptr;

    if (TILING_KEY_IS(1)) {
        ForeachOneScalarListQuaternaryImplictOutput<half, AddcDivScalarListAdapter<half>, 2, 3> op;
        op.Init(tensor1, tensor2, tensor3, scalar, outputs, userWS, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        ForeachOneScalarListQuaternaryImplictOutput<float, AddcDivListFloatAdapter<float>, 2, 3> op;
        op.Init(tensor1, tensor2, tensor3, scalar, outputs, userWS, &tilingData);
        op.Process();
    }
#if __CCE_AICORE__ >= 220 && !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    else if (TILING_KEY_IS(4)) {
        ForeachOneScalarListQuaternaryImplictOutput<bfloat16_t, AddcDivScalarListAdapter<bfloat16_t>, 2, 3> op;
        op.Init(tensor1, tensor2, tensor3, scalar, outputs, userWS, &tilingData);
        op.Process();
    }
#endif
}
