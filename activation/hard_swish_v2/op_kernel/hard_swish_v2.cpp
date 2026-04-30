/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "atvoss/elewise/elewise_sch.h"
#include "arch35/hard_swish_v2.h"
#include "arch35/hard_swish_v2_dag.h"
#include "arch35/hard_swish_v2_tiling_data.h"
#include "arch35/hard_swish_v2_tiling_key.h"

using namespace AscendC;
using namespace NsHardSwishV2;
using namespace HardSwishV2Op;

template <uint64_t schMode, uint64_t dType>
__global__ __aicore__ void hard_swish_v2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(HardSwishV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishV2TilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (dType == static_cast<uint64_t>(HARDSWISH_TPL_DTYPE_FP16)) {
        HardSwishV2<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if constexpr (dType == static_cast<uint64_t>(HARDSWISH_TPL_DTYPE_BF16)) {
        TPipe pipe;
        ElementwiseSch<schMode, GraphHardSwishV2<bfloat16_t, float>::OpDag> sch(&(tilingData.elewiseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (dType == static_cast<uint64_t>(HARDSWISH_TPL_DTYPE_FP32)) {
        HardSwishV2<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
