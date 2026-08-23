/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_came_part3.cpp
 * \brief ApplyCamePart3 arch35 kernel entry.
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_came_part3.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void apply_came_part3(GM_ADDR u, GM_ADDR m_in, GM_ADDR eps, GM_ADDR beta1,
                                                        GM_ADDR clip_threshold, GM_ADDR sum_square_u,
                                                        GM_ADDR global_shape, GM_ADDR m_out, GM_ADDR sum_u_r,
                                                        GM_ADDR sum_u_c, GM_ADDR sum_u_rc, GM_ADDR workspace,
                                                        GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR userWorkspace = GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }
    ENABLE_DETERMINISTIC();
    REGISTER_TILING_DEFAULT(ApplyCamePart3TilingData);
    GET_TILING_DATA_WITH_STRUCT(ApplyCamePart3TilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    TPipe pipe;
    NsApplyCamePart3::ApplyCamePart3Kernel<DTYPE_M_IN> op;
    op.Init(u, m_in, eps, beta1, clip_threshold, sum_square_u, global_shape, m_out, sum_u_r, sum_u_c,
            sum_u_rc, userWorkspace, &tilingData, &pipe);
    op.Process();
    pipe.Destroy();
}
