/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mlp_gather_elements.cpp
 * \brief
 */

#include "mlp_gather_elements_scalar.h"
#include "mlp_gather_elements_transpose.h"
#include "mlp_gather_elements_last_dim.h"

extern "C" __global__ __aicore__ void mlp_gather_elements(GM_ADDR x, GM_ADDR index, GM_ADDR y, GM_ADDR workspace,
                                                          GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR user = AscendC::GetUserWorkspace(workspace);
    if (user == nullptr) {
        return;
    }
    GET_TILING_DATA(tilingData, tiling);
    AscendC::TPipe tpipe;
    if (TILING_KEY_IS(0)) {
        AscendC::MlpGatherElementsScalarKernel<DTYPE_X, int32_t> op(x, index, y, workspace, tilingData, tpipe);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        if constexpr (std::is_same<DTYPE_X, bfloat16_t>::value) {
            AscendC::MlpGatherElementsTransposeKernel<half, int32_t> op(x, index, y, workspace, tilingData, tpipe);
            op.Process();
        } else {
            AscendC::MlpGatherElementsTransposeKernel<DTYPE_X, int32_t> op(x, index, y, workspace, tilingData, tpipe);
            op.Process();
        }
#else
        AscendC::MlpGatherElementsTransposeKernel<DTYPE_X, int32_t> op(x, index, y, workspace, tilingData, tpipe);
        op.Process();
#endif
    } else if (TILING_KEY_IS(2)) {
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
        if constexpr (std::is_same_v<DTYPE_X, bfloat16_t> || std::is_same_v<DTYPE_X, half> ||
                      std::is_same_v<DTYPE_X, int16_t>) {
            AscendC::MlpGatherElementsLastDim<half, int32_t> op(x, index, y, tilingData, &tpipe);
            op.Process();
        } else if constexpr (std::is_same_v<DTYPE_X, float> || std::is_same_v<DTYPE_X, int32_t>) {
            AscendC::MlpGatherElementsLastDim<float, int32_t> op(x, index, y, tilingData, &tpipe);
            op.Process();
        }
#else
        if constexpr (std::is_same_v<DTYPE_X, half> || std::is_same_v<DTYPE_X, int16_t>) {
            AscendC::MlpGatherElementsLastDim<half, int32_t> op(x, index, y, tilingData, &tpipe);
            op.Process();
        } else if constexpr (std::is_same_v<DTYPE_X, float> || std::is_same_v<DTYPE_X, int32_t>) {
            AscendC::MlpGatherElementsLastDim<float, int32_t> op(x, index, y, tilingData, &tpipe);
            op.Process();
        }
#endif
    }
}
