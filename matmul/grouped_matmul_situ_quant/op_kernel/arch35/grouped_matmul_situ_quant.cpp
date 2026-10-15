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
 * Single mixed-core launch, two phases:
 *   stage-1  AIC+AIV: ops-tensor GroupedWeightPrologueMx + GmmWeightQuantMxKernel
 *            x(E4M3) @ weight(E2M1) with E8M0 scaleA/scaleB -> gmmOut(BF16, workspace)
 *            --- AscendC::SyncAll() ---
 *   stage-2  AIV: standalone A5 SituMxQuant implementation
 *            Situ + per-32-value MX quant -> y(FP8 E4M3) + yScale(E8M0)
 */
#include "kernel_operator.h"
#include "grouped_matmul_situ_quant_tiling_data.h"
#include "gmsq_gmm_mx.h"
#include "quant/situ_mx_quant/op_kernel/arch35/situ_mx_quant_axis_last.h"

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

    GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);

    // The two historical scale argument names map to MX scaleB and scaleA.
    InvokeGmmSituQuantStage1Mx(x, weight, deqScale, perTokenScale, groupList, userWorkspace, &tilingData);

    // Full barrier (AIC + AIV): every gmmOut tile must be visible in GM before
    // the standalone SituMxQuant MxN grid starts reading the intermediate.
    AscendC::SyncAll();

    // Stage-2: reuse the standalone A5 SituMxQuant implementation.  In the
    // 1:2 mixed launch GetBlockIdx() on AIV is already the linear vector-core
    // index, which is exactly the index expected by SituMxQuantAxisLast.
    if ASCEND_IS_AIV {
        // Stage-1 owns its internal pipeline resources.  Construct the
        // standalone SituMxQuant pipe only after the cross-stage barrier and
        // only on AIV tasks, matching the standalone entry point.
        AscendC::TPipe pipe;
#if (__NPU_ARCH__ == 3510)
        int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif
        if (tilingData.situMx.hasLinearBeta != 0) {
            SituMxQuant::SituMxQuantAxisLast<bfloat16_t, fp8_e4m3fn_t, true, AscendC::RoundMode::CAST_RINT> op;
            op.Init(userWorkspace + tilingData.workspace.gmmOutOffsetBytes, y, yScale, nullptr,
                    &tilingData.situMx, &pipe);
            op.Process();
        } else {
            SituMxQuant::SituMxQuantAxisLast<bfloat16_t, fp8_e4m3fn_t, false, AscendC::RoundMode::CAST_RINT> op;
            op.Init(userWorkspace + tilingData.workspace.gmmOutOffsetBytes, y, yScale, nullptr,
                    &tilingData.situMx, &pipe);
            op.Process();
        }
#if (__NPU_ARCH__ == 3510)
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
    }
}
