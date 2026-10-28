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
 * \file addn_fixed_example_pypto_tiling.cpp
 * \brief AddnFixedExamplePypto算子的tiling实现
 *
 * 本文件显式include PyPTO生成的头文件。AddnFixedExamplePyptoTiling 即
 * op_kernel/addn_fixed_example_pypto.py 中的同名dataclass，host与kernel共享同一份tiling布局。
 */

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
// PyPTO 生成的头文件（顺序：tilingkey在前，tiling在后）
#include "AddnFixedExamplePyptoTilingKey_tilingkey.h"
#include "AddnFixedExamplePyptoTiling_tiling.h"

namespace optiling {

// 向框架登记tiling data的布局与大小。
BEGIN_TILING_DATA_DEF(AddnFixedExamplePyptoTilingData)
TILING_DATA_FIELD_DEF(int64_t, count)
TILING_DATA_FIELD_DEF(int64_t, cols)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(AddnFixedExamplePypto, AddnFixedExamplePyptoTilingData)

struct AddnFixedExamplePyptoCompileInfo {};

// 与 kernel(AddnFixedExamplePyptoTiling / TILE_COLS) 保持一致
constexpr int64_t TILE_COLS = 128;
constexpr size_t DIMS_LIMIT = 2;
// FP16 行需 32B 对齐：cols * 2 % 32 == 0 -> cols % 16 == 0
constexpr int64_t COLS_ALIGN = 16;
// 单变体 tiling key（见生成的 AddnFixedExamplePyptoTilingKey_tilingkey.h，Variant=0）
constexpr uint64_t TILING_KEY_VARIANT_0 = 0;

/*!
 * \brief AddnFixedExamplePypto算子的tiling入口
 */
static ge::graphStatus AddnFixedExamplePyptoTilingFunc(gert::TilingContext* context)
{
    // 1、平台信息 / AI Core数量
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    // 2、校验输入 x=[N, cols]
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    const auto& shapeX = inputX->GetStorageShape();
    OP_CHECK_IF(shapeX.GetDimNum() != DIMS_LIMIT,
                OP_LOGE(context, "AddnFixedExamplePypto: x dim = %zu, should be equal 2", shapeX.GetDimNum()),
                return ge::GRAPH_FAILED);

    int64_t count = shapeX.GetDim(0);
    int64_t cols = shapeX.GetDim(1);
    OP_CHECK_IF(count <= 0, OP_LOGE(context, "AddnFixedExamplePypto: count = %ld, should be > 0", count),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cols <= 0 || cols > TILE_COLS,
                OP_LOGE(context, "AddnFixedExamplePypto: cols = %ld, should be in (0, %ld]", cols, TILE_COLS),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cols % COLS_ALIGN != 0,
                OP_LOGE(context, "AddnFixedExamplePypto: cols = %ld, should be aligned to %ld", cols, COLS_ALIGN),
                return ge::GRAPH_FAILED);

    // 3、设置workspace，本算子不需要额外workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    // 4、填充tiling data
    AddnFixedExamplePyptoTiling* tilingData = context->GetTilingData<AddnFixedExamplePyptoTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->count = count;
    tilingData->cols = cols;

    // 5、设置block dim与tiling key
    context->SetBlockDim(1);
    context->SetTilingKey(TILING_KEY_VARIANT_0);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAddnFixedExamplePypto([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddnFixedExamplePypto)
    .Tiling(AddnFixedExamplePyptoTilingFunc)
    .TilingParse<AddnFixedExamplePyptoCompileInfo>(TilingParseForAddnFixedExamplePypto);
} // namespace optiling
