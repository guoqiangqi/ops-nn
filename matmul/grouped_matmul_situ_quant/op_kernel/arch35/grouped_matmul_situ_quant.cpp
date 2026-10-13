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
 * Single launch, three phases (organization follows the swiglu_quant_v2 arch35 pertoken
 * two-stage pattern, with the weight-preprocessing stage borrowed from ops/gmm S8S4):
 *
 *   stage-0  AIV: optional Int4WeightToInt8Preprocess  INT4 NZ (C0=64) -> INT8 NZ workspace
 *            --- AscendC::SyncAll<false>() + pipe.Reset() ---
 *            Pre-expanded INT8 NZ weights bypass this stage and synchronization.
 *   stage-1  AIC+AIV: Blaze GemmUniversal(fixpipe-quant + perTokenScale epilogue)
 *            x(INT8) @ w8(INT8 NZ) x deqScale(UINT64 Fixpipe) x perTokenScale -> gmmOut(BF16, workspace)
 *            --- AscendC::SyncAll() ---
 *   stage-2  AIV: GmsqSituQuantKernel (K3 port)
 *            Situ activation on gmmOut rows + per-row absmax/127 dynamic quant -> y(INT8) + yScale(FLOAT)
 */
#include "kernel_operator.h"
#include "grouped_matmul_situ_quant_tiling_data.h"
#include "gmsq_gmm_blaze.h"
#include "gmsq_dsq_kernel.h"

using namespace GMSQ;

extern "C" __global__ __aicore__ void grouped_matmul_situ_quant(GM_ADDR x, GM_ADDR weight, GM_ADDR deqScale,
                                                                GM_ADDR perTokenScale, GM_ADDR groupList, GM_ADDR y,
                                                                GM_ADDR yScale, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(GroupedMatmulSituQuantTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupedMatmulSituQuantTilingData, tilingData, tiling);

    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
    AscendC::TPipe pipe;

    // Stage-0 + stage-1: optional INT4 preprocess, then Blaze fixpipe-quant GMM.
    // Pre-expanded INT8 NZ weights enter stage-1 directly.
    InvokeGmmSituQuantStage1<bfloat16_t>(x, weight, deqScale, perTokenScale, groupList, userWorkspace, &tilingData,
                                         &pipe);

    // Full barrier (AIC + AIV): every gmmOut tile must be visible in GM before
    // stage-2 reduces whole rows (same pattern as swiglu_quant_v2 pertoken).
    AscendC::SyncAll();

    // Stage-2: Situ activation + dynamic quant, AIV only.
    if ASCEND_IS_AIV {
        GMSQ::GmsqSituQuantKernel op(&pipe);
        op.Init(userWorkspace + tilingData.pre.gmmOutOffsetBytes, y, yScale, &tilingData);
        op.Process();
    }
}
