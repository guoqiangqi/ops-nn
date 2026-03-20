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
 * \file kl_div_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/kl_div_custom_tiling_data.h"
#include "../../op_kernel/arch35/kl_div_custom_tiling_key.h"

namespace optiling {

struct KlDivCustomCompileInfo {};
const uint32_t BLOCK_DIM = 16;  // 多核版本

static ge::graphStatus KlDivCustomTilingFunc(gert::TilingContext *context)
{
    const gert::StorageShape *x_shape = context->GetInputShape(0);
    int32_t total_elems = 1;
    for (size_t i = 0; i < x_shape->GetStorageShape().GetDimNum(); i++) {
        total_elems *= x_shape->GetStorageShape().GetDim(i);
    }

    context->SetBlockDim(BLOCK_DIM);

    uint32_t elementsPerCore = total_elems / BLOCK_DIM;
    uint32_t tileSize = 2048;
    uint32_t innerLoops = elementsPerCore / tileSize;
    uint32_t tailSize = elementsPerCore % tileSize;
    uint32_t vecLen = 64;

    KlDivCustomTilingData *tiling = context->GetTilingData<KlDivCustomTilingData>();
    tiling->usedCoreNum = BLOCK_DIM;
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->tailSize = tailSize;
    tiling->totalElements = total_elems;
    tiling->vecLen = vecLen;

    // 设置 TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForKlDivCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// Tiling注册入口
IMPL_OP_OPTILING(KlDivCustom).Tiling(KlDivCustomTilingFunc).TilingParse<KlDivCustomCompileInfo>(TilingParseForKlDivCustom);
} // namespace optiling
