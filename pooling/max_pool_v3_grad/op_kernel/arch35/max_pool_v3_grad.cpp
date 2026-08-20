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
 * \file max_pool_v3_grad.cpp
 * \brief Kernel entry for MaxPoolV3Grad.
 *
 * MaxPoolV3Grad 复用 common 中的 MaxPoolGrad::MaxPoolGradSIMT 实现，
 * 通过编译期 policy（MAX_SELECT_NAN_IGNORE）保持 V3 原有最大值/NaN 语义。
 * 反向先根据 orig_input 重算 argmax 写入 workspace，再执行反向累加。
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/max_pool_grad_struct.h"
#include "../pool_grad_common/arch35/max_pool_grad_simt.h"

using namespace AscendC;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;
using MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData;
using namespace PoolGradNameSpace;

template <uint64_t KERNEL_MODE = TPL_SIMT_KERNEL, uint64_t FORMAT = TPL_NCHW_FORMAT, uint64_t INDICES_DTYPE = TPL_INT32,
          uint64_t IS_CHECK_RANGE = TPL_NO_CHECK_RANGE>
__global__ __aicore__ void max_pool_v3_grad(GM_ADDR orig_input, GM_ADDR orig_output, GM_ADDR grad, GM_ADDR out_grad,
                                            GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr || GetUserWorkspace(workspace) == nullptr || g_coreType == AIC) {
        return;
    }
    TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MaxPoolGradWithArgmaxSimtTilingCommonData);
    GET_TILING_DATA_WITH_STRUCT(MaxPoolGradWithArgmaxSimtTilingCommonData, tilingData, tiling);

    if constexpr (INDICES_DTYPE == TPL_INT32) {
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_ORIG_INPUT, int32_t, FORMAT, MaxPoolGrad::MAX_SELECT_NAN_IGNORE> op(
            &pipe, &tilingData);
        op.Init(orig_input, orig_output, grad, out_grad, workspace);
        op.Process();
    } else {
        MaxPoolGrad::MaxPoolGradSIMT<DTYPE_ORIG_INPUT, int64_t, FORMAT, MaxPoolGrad::MAX_SELECT_NAN_IGNORE> op(
            &pipe, &tilingData);
        op.Init(orig_input, orig_output, grad, out_grad, workspace);
        op.Process();
    }
}
