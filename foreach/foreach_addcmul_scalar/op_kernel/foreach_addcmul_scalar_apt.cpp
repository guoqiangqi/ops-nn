/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file foreach_addcmul_scalar_apt.cpp
 * \brief
 */
#include "foreach_addcmul_scalar_regbase.h"

using namespace ForeachAddcmulScalar;

template <typename T, typename ScalarT>
__aicore__ inline void ForeachAddcmulScalarImpl(
    GM_ADDR inputs, GM_ADDR tensor1, GM_ADDR tensor2, GM_ADDR scalar, GM_ADDR outputs, GM_ADDR workspace,
    GM_ADDR tiling, TPipe* tPipe)
{
    GET_TILING_DATA_WITH_STRUCT(ForeachSoloTilingDataRegbase, tiling_data_in, tiling);
    const ForeachSoloTilingDataRegbase* __restrict tilingData = &tiling_data_in;
    ForeachAddcmulScalarRegbase<T, ScalarT, ForeachSoloTilingDataRegbase> op;
    op.Init(inputs, tensor1, tensor2, scalar, outputs, workspace, tilingData, tPipe);
    op.Process();
}

extern "C" __global__ __aicore__ void foreach_addcmul_scalar(
    GM_ADDR inputs, GM_ADDR tensor1, GM_ADDR tensor2, GM_ADDR scalar, GM_ADDR outputs, GM_ADDR workspace,
    GM_ADDR tiling)
{
    TPipe pipeOp;
    if (TILING_KEY_IS(FOREACH_TILING_KEY_HALF)) {
        ForeachAddcmulScalarImpl<half, DTYPE_SCALAR>(
            inputs, tensor1, tensor2, scalar, outputs, workspace, tiling, &pipeOp);
    } else if (TILING_KEY_IS(FOREACH_TILING_KEY_FLOAT)) {
        ForeachAddcmulScalarImpl<float, float>(inputs, tensor1, tensor2, scalar, outputs, workspace, tiling, &pipeOp);
    } else if (TILING_KEY_IS(FOREACH_TILING_KEY_INT)) {
        ForeachAddcmulScalarImpl<int, int>(inputs, tensor1, tensor2, scalar, outputs, workspace, tiling, &pipeOp);
    } else if (TILING_KEY_IS(FOREACH_TILING_KEY_BF16)) {
        ForeachAddcmulScalarImpl<bfloat16_t, float>(
            inputs, tensor1, tensor2, scalar, outputs, workspace, tiling, &pipeOp);
    }
}