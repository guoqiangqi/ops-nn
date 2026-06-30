/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file multi_scale_deformable_attention_grad_apt.cpp
 * \brief Unified kernel entry for MultiScaleDeformableAttentionGrad (A2 vector + 950 SIMT)
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)
#include "multi_scale_deformable_attention_grad_tiling.h"
#include "arch35/multi_scale_deformable_attention_grad_simt.h"
#include "arch35/multi_scale_deformable_attention_grad_simt_det.h"
#else
#include "multi_scale_deformable_attention_grad.h"
#endif

using namespace AscendC;

extern "C" __global__ __aicore__ void multi_scale_deformable_attention_grad(
    GM_ADDR value_gm, GM_ADDR spatial_shapes_gm, GM_ADDR level_start_index_gm,
    GM_ADDR sampling_loc_gm, GM_ADDR attn_weight_gm, GM_ADDR grad_output_gm,
    GM_ADDR grad_value_gm, GM_ADDR grad_sampling_loc_gm, GM_ADDR grad_attn_weight_gm,
    GM_ADDR workspace, GM_ADDR tiling_data)
{
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310 || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 5102)
    if ASCEND_IS_AIC {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(MultiScaleDeformableAttentionGradRegbaseTilingData, tilingDatas, tiling_data);
    const MultiScaleDeformableAttentionGradRegbaseTilingData* __restrict tiling = &tilingDatas;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    GM_ADDR inputTensors[10] = {value_gm, spatial_shapes_gm, level_start_index_gm,
                                 sampling_loc_gm, attn_weight_gm, grad_output_gm,
                                 grad_value_gm, grad_sampling_loc_gm, grad_attn_weight_gm,
                                 workspace};

    TILING_KEY_IS(0);
    TILING_KEY_IS(1);
    TILING_KEY_IS(2);
    TILING_KEY_IS(3);

#if TILING_KEY_VAR == 0
    MultiScaleDeformableAttentionGradSimt::MultiScaleDeformableAttentionGradSimtKernel<float> op;
    op.Init(tiling, inputTensors);
    op.Process();
#elif TILING_KEY_VAR == 1
    MultiScaleDeformableAttentionGradSimt::MultiScaleDeformableAttentionGradSimtKernel<half> op;
    op.Init(tiling, inputTensors);
    op.Process();
#elif TILING_KEY_VAR == 2
    MultiScaleDeformableAttentionGradSimtDet::MultiScaleDeformableAttentionGradSimtDetKernel<float> op;
    op.Init(tiling, inputTensors);
    op.Process();
#elif TILING_KEY_VAR == 3
    MultiScaleDeformableAttentionGradSimtDet::MultiScaleDeformableAttentionGradSimtDetKernel<half> op;
    op.Init(tiling, inputTensors);
    op.Process();
#endif

#else
    TPipe pipe;
    GET_TILING_DATA(tiling_datas, tiling_data);
    MultiScaleDeformableAttentionGrad op;
    op.Init(value_gm, spatial_shapes_gm, level_start_index_gm, sampling_loc_gm, attn_weight_gm, grad_output_gm,
            grad_value_gm, grad_sampling_loc_gm, grad_attn_weight_gm, &tiling_datas, &pipe);
    op.InitBuffer();
    op.GetLocalTensor();
    op.ClearOutput();
    op.Process();
    op.ReleaseEventID();
#endif
}
