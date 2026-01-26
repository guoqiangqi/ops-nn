/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

/* !
 * \file mish_grad.cpp
 * \brief z = mish_grad(grad, x)
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/mish_grad_dag.h"
#include "arch35/mish_grad_struct.h"
#include "atvoss/elewise/elewise_sch.h"
#include "atvoss/util/dfx.h"

using namespace AscendC;

template <uint64_t schMode, uint64_t dType>
__global__ __aicore__ void mish_grad(
    GM_ADDR grad, GM_ADDR x, GM_ADDR tanhx, GM_ADDR x_grad, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MishGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(MishGradTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    if constexpr (dType == TPL_FP16_FULL) {
        ElementwiseSch<schMode, MishGradFullDAG<half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(grad, x, tanhx, x_grad);
        sch.Process();
    } else if constexpr (dType == TPL_BF16_FULL) {
        ElementwiseSch<schMode, MishGradFullDAG<bfloat16_t>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(grad, x, tanhx, x_grad);
        sch.Process();
    } else if constexpr (dType == TPL_FP32_FULL) {
        ElementwiseSch<schMode, MishGradFullDAG<float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(grad, x, tanhx, x_grad);
        sch.Process();
    } else if constexpr (dType == TPL_FP16) {
        ElementwiseSch<schMode, MishGradDAG<half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(grad, x, x_grad);
        sch.Process();
    } else if constexpr (dType == TPL_BF16) {
        ElementwiseSch<schMode, MishGradDAG<bfloat16_t>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(grad, x, x_grad);
        sch.Process();
    } else if constexpr (dType == TPL_FP32) {
        ElementwiseSch<schMode, MishGradDAG<float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(grad, x, x_grad);
        sch.Process();
    }
    return;
}