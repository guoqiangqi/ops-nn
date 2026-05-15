/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file in_training_reduce_grad_tiling.cpp
 * \brief InTrainingReduceGrad 算子 Host Tiling 实现
 *
 * Workload partitioning：
 *   rows = N*C；按 row 维度 pivot 分核（前 pivot 个 core 多承担一行）。
 *   每行内部按 H*W 维度的 tileSize 切片循环。
 *
 * 关键点：
 *   - tileSize 下限为 16（fp16 SIMD 最小拍数），避免 vector_api_min_count 触发 507035；
 *   - tileSize 上限为 4096（保守地把单 tile UB 用量控制在 ~16 KiB 内）；
 *   - invHW 在 host 端预先算好（AIV 标量管线无法把 uint32_t cast 到 float）；
 *   - 通过 ASCENDC_TPL_SEL_PARAM 按 dy dtype 触发模板分发。
 */

#include <cstdint>
#include <cstring>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "../op_kernel/in_training_reduce_grad_tiling_data.h"
#include "../op_kernel/in_training_reduce_grad_tiling_key.h"

namespace optiling {

constexpr size_t INPUT_IDX_DY = 0;

constexpr uint32_t MAX_TILE_SIZE = 4096U;
constexpr uint32_t MIN_TILE_ELEMS = 16U;
constexpr uint32_t WS_SYS_DEFAULT = 0U;

struct InTrainingReduceGradCompileInfo {};

static ge::graphStatus InTrainingReduceGradTilingFunc(gert::TilingContext* context)
{
    auto* td = context->GetTilingData<InTrainingReduceGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, td);
    OP_CHECK_IF(memset_s(td, sizeof(InTrainingReduceGradTilingData), 0,
                         sizeof(InTrainingReduceGradTilingData)) != EOK,
                OP_LOGE(context, "InTrainingReduceGrad: memset tiling failed"),
                return ge::GRAPH_FAILED);

    auto* dyDesc = context->GetInputDesc(INPUT_IDX_DY);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyDesc);
    ge::DataType dtype = dyDesc->GetDataType();
    OP_CHECK_IF(dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16,
                OP_LOGE(context, "InTrainingReduceGrad: unsupported dy dtype=%d",
                        static_cast<int>(dtype)),
                return ge::GRAPH_FAILED);

    auto* dyShapePtr = context->GetInputShape(INPUT_IDX_DY);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShapePtr);
    const auto& dyShape = dyShapePtr->GetStorageShape();

    const size_t dimNum = dyShape.GetDimNum();
    uint32_t totalRows = 1U;
    uint32_t rowSize = 1U;
    if (dimNum >= 2U) {
        for (size_t i = 0; i + 2U < dimNum; ++i) {
            totalRows *= static_cast<uint32_t>(dyShape.GetDim(i));
        }
        rowSize = static_cast<uint32_t>(dyShape.GetDim(dimNum - 2U)) *
                  static_cast<uint32_t>(dyShape.GetDim(dimNum - 1U));
    } else if (dimNum == 1U) {
        rowSize = static_cast<uint32_t>(dyShape.GetDim(0U));
    }
    if (totalRows == 0U) totalRows = 1U;
    if (rowSize == 0U)   rowSize   = 1U;

    auto* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0U) coreNum = 1U;
    uint32_t usedCoreNum = (totalRows < coreNum) ? totalRows : coreNum;
    if (usedCoreNum == 0U) usedCoreNum = 1U;

    uint32_t baseRows = totalRows / usedCoreNum;
    uint32_t pivot    = totalRows % usedCoreNum;

    uint32_t tileSize = (rowSize < MAX_TILE_SIZE) ? rowSize : MAX_TILE_SIZE;
    if (tileSize == 0U) tileSize = 1U;
    if (tileSize < MIN_TILE_ELEMS) tileSize = MIN_TILE_ELEMS;
    uint32_t innerLoops = (rowSize + tileSize - 1U) / tileSize;
    if (innerLoops == 0U) innerLoops = 1U;

    td->totalRows  = totalRows;
    td->rowSize    = rowSize;
    td->baseRows   = baseRows;
    td->pivot      = pivot;
    td->tileSize   = tileSize;
    td->innerLoops = innerLoops;
    td->nUsed      = usedCoreNum;
    td->invHW      = 1.0f / static_cast<float>(rowSize);
    td->reserved   = 0U;

    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WS_SYS_DEFAULT + ascendcPlatform.GetLibApiWorkSpaceSize();

    context->SetBlockDim(usedCoreNum);
    uint32_t dTypeVar = static_cast<uint32_t>(dtype);
    ASCENDC_TPL_SEL_PARAM(context, dTypeVar);

    OP_LOGI(context,
        "InTrainingReduceGrad Tiling: dtype=%d totalRows=%u rowSize=%u baseRows=%u pivot=%u "
        "tileSize=%u innerLoops=%u cores=%u invHW=%g",
        static_cast<int>(dtype), totalRows, rowSize, baseRows, pivot,
        tileSize, innerLoops, usedCoreNum, td->invHW);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForInTrainingReduceGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(InTrainingReduceGrad)
    .Tiling(InTrainingReduceGradTilingFunc)
    .TilingParse<InTrainingReduceGradCompileInfo>(TilingParseForInTrainingReduceGrad);

}  // namespace optiling
