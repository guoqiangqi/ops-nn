/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant.cpp
 * \brief arch35 (ascend950) mixed-core entry of grouped_matmul_situ_quant.
 *
 * Single mixed-core, tile-fused launch:
 * AIV weight prologue -> AIC paired-half GMM -> AIV SiTU+MX epilogue.
 * The BF16 tile is transferred from L0C to UB and is never materialized in GM.
 */
#include "kernel_operator.h"
#include "grouped_matmul_situ_quant_tiling_data.h"
#include "gmsq_gmm_mx.h"

using namespace GMSQ;

extern "C" __global__ __aicore__ void grouped_matmul_situ_quant(GM_ADDR x, GM_ADDR weight, GM_ADDR deqScale,
                                                                GM_ADDR perTokenScale, GM_ADDR groupList, GM_ADDR y,
                                                                GM_ADDR yScale, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(GroupedMatmulSituQuantTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupedMatmulSituQuantTilingData, tilingData, tiling);

    // Required by the MX tensor-api component.
    AscendC::InitSocState();

    static_cast<void>(workspace);
    if (tilingData.situ.hasLinearBeta != 0) {
        InvokeGmmSituQuantMx<true>(x, weight, deqScale, perTokenScale, groupList, y, yScale, &tilingData);
    } else {
        InvokeGmmSituQuantMx<false>(x, weight, deqScale, perTokenScale, groupList, y, yScale, &tilingData);
    }
    // This entry initializes the SoC directly and has no TPipe destructor to
    // drain pipelines. Do not let kernel exit race the last cross-core notify
    // or outstanding vector/memory instructions (including inactive cores).
    AscendC::PipeBarrier<PIPE_ALL>();
}
