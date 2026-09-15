/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// in_training_update_v2_package/op_kernel/in_training_update_v2_apt.cpp
// =============================================================================
//
// ROLE: Ascend C kernel entry point for INTrainingUpdateV2 (arch35 / Ascend 950).
//   Declares the __global__ __aicore__ entry whose parameter list follows
//   design/Kernel.md §1 "Kernel 入口": 7 inputs (x, sum, square_sum, gamma,
//   beta, mean, variance), 3 outputs (y, batch_mean, batch_variance), then
//   workspace and tiling. The RANK template parameter is selected by the tiling
//   key (RANK_4 / RANK_8), matching design/TilingKey.md; DTYPE_X is the CANN
//   framework-injected dtype of the primary input x (fp16/fp32), used to
//   instantiate INTrainingUpdateV2Kernel.
//
// =============================================================================

#include "kernel_operator.h"                            // Ascend C kernel framework (AscendC:: namespace)
#include "arch35/in_training_update_v2_struct.h"        // ASCENDC_TPL decl + IN_TRAINING_UPDATE_V2_RANK_4/8
#include "arch35/in_training_update_v2_tiling_struct.h" // INTrainingUpdateV2TilingData<RANK>
#include "arch35/in_training_update_v2_kernel.h"        // INTrainingUpdateV2Kernel<T, RANK> + VF chains

// Type aliases for the two possible tiling data sizes (RANK_4 -> key 0, RANK_8 -> key 1).
using TilingData4 = INTrainingUpdateV2TilingData<IN_TRAINING_UPDATE_V2_RANK_4>;
using TilingData8 = INTrainingUpdateV2TilingData<IN_TRAINING_UPDATE_V2_RANK_8>;

template <int RANK>
__global__ __aicore__ void in_training_update_v2(GM_ADDR x, GM_ADDR sum, GM_ADDR square_sum, GM_ADDR gamma,
                                                 GM_ADDR beta, GM_ADDR mean, GM_ADDR variance, GM_ADDR y,
                                                 GM_ADDR batch_mean, GM_ADDR batch_variance, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    GM_ADDR ins[MAX_INPUT_SLOTS] = {x, sum, square_sum, gamma, beta, mean, variance};
    GM_ADDR outs[MAX_OUTPUT_SLOTS] = {y, batch_mean, batch_variance};
    (void)workspace; // Broadcast paradigm: no workspace (host sets workspace[0] = 0)

    REGISTER_NONE_TILING; // must precede GET_TILING_DATA_WITH_STRUCT
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (RANK == IN_TRAINING_UPDATE_V2_RANK_4) {
        GET_TILING_DATA_WITH_STRUCT(TilingData4, td, tiling);
        INTrainingUpdateV2Kernel<DTYPE_X, IN_TRAINING_UPDATE_V2_RANK_4> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    } else {
        GET_TILING_DATA_WITH_STRUCT(TilingData8, td, tiling);
        INTrainingUpdateV2Kernel<DTYPE_X, IN_TRAINING_UPDATE_V2_RANK_8> kernel;
        kernel.Init(ins, outs, &td);
        kernel.Process();
    }

    AscendC::PipeBarrier<PIPE_ALL>();
}
