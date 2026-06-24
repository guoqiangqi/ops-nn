/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 1.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "softmax_kernel.h"
#include "softmax_tiling_key.h"

using namespace AscendC::SoftmaxOps;

// Kernel entry point for softmax
// Template parameters: T1 = input/output type (same type for both), BUFFER_MODE = double buffer mode (0 or 1)
template <typename T1, int BUFFER_MODE>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);

    AscendC::SoftmaxOps::Softmax<T1, T1, BUFFER_MODE> op;
    op.Init(x, y, &tilingData);
    op.Process();
}

