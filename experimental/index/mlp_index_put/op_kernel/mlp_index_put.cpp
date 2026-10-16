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
 * \file mlp_index_put.cpp
 * \brief MlpIndexPut kernel 入口：tilingKey 0 分发 value 的按行搬运写入
 */
#include "kernel_operator.h"
#include "mlp_index_put.h"

extern "C" __global__ __aicore__ void mlp_index_put(GM_ADDR value, GM_ADDR indices, GM_ADDR output, GM_ADDR workspace,
                                                    GM_ADDR tiling)
{
    if ASCEND_IS_AIC {
        return;
    }

    GET_TILING_DATA(tiling_data, tiling);
    using namespace MlpIndexPut;

    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);

    if (TILING_KEY_IS(0)) {
        using DataType = uint8_t;
        IndexPut<DataType> indexPut(tiling_data, value, indices, output, user);
        indexPut.Process();
    }
}
