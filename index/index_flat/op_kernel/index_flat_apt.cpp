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
 * \file index_flat_apt.cpp
 * \brief kernel entry point for index_flat operator
 */

#include "arch35/index_flat.h"
#include "arch35/index_flat_tiling_key.h"
using namespace IndexFlat;

template <uint64_t TEMPLATE_MODE>
__global__ __aicore__ void index_flat(GM_ADDR var, GM_ADDR indices, GM_ADDR index, GM_ADDR workspace, GM_ADDR tiling) 
{
    AscendC::TPipe pipeBase;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(IndexFlatTilingData);
    if constexpr (TEMPLATE_MODE == INDEX_FLAT_TPL_SCH_MODE_0) {
        GET_TILING_DATA_WITH_STRUCT(IndexFlatTilingData, tilingData, tiling);
        IndexFlat<DTYPE_INDICES> op(&pipeBase, &tilingData);
        op.Init(indices, index);
        op.Process();
    }
}