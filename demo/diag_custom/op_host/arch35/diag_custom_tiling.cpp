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
 * \file diag_custom_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/diag_custom_tiling_data.h"
#include "../../op_kernel/arch35/diag_custom_tiling_key.h"

namespace optiling {

struct DiagCustomCompileInfo {};

static ge::graphStatus DiagCustomTilingFunc(gert::TilingContext* context)
{
    // 获取输入shape
    const gert::StorageShape* xShape = context->GetInputShape(0);
    int32_t n = xShape->GetStorageShape().GetDim(0);

    // 获取diagonal属性
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    int64_t diagonal = 0;
    if (attrs != nullptr) {
        const int64_t* diagAttr = attrs->GetAttrPointer<int64_t>(0);
        if (diagAttr != nullptr) {
            diagonal = *diagAttr;
        }
    }

    // 核心分区策略
    const uint32_t MAX_CORES = 16;
    uint32_t nCores = (n < MAX_CORES) ? n : MAX_CORES;
    uint32_t elementsPerCore = (n + nCores - 1) / nCores;

    // Tiling策略
    uint32_t tileRows = 32;
    if (tileRows > elementsPerCore) {
        tileRows = elementsPerCore;
    }
    uint32_t innerLoops = (elementsPerCore + tileRows - 1) / tileRows;

    // 设置blockDim
    context->SetBlockDim(nCores);

    // 填充tiling数据
    DiagCustomTilingData* tiling = context->GetTilingData<DiagCustomTilingData>();
    tiling->n = static_cast<uint32_t>(n);
    tiling->diagonal = static_cast<int32_t>(diagonal);
    tiling->elementsPerCore = elementsPerCore;
    tiling->tileRows = tileRows;
    tiling->innerLoops = innerLoops;

    // 设置tiling key
    const uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    // 设置workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDiagCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DiagCustom).Tiling(DiagCustomTilingFunc).TilingParse<DiagCustomCompileInfo>(TilingParseForDiagCustom);
} // namespace optiling
