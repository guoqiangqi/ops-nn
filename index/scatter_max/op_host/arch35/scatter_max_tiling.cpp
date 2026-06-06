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
 * \file scatter_max_tiling.cpp
 * \brief ScatterMax tiling implementation
 */

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/scatter_max_tiling_data.h"
#include "../../op_kernel/arch35/scatter_max_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr int64_t MIN_PER_CORE = 1024;
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr uint32_t STATIC_UB_ESTIMATE = 0;

struct ScatterMaxCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    int64_t userWorkspaceSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(userWorkspaceSize + static_cast<int64_t>(sysWorkspaceSize));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ScatterMaxTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. 获取输入 shape 信息，使用 EnsureNotScalar 处理标量输入
    auto varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    auto varStorageShape = EnsureNotScalar(varShape->GetStorageShape());

    auto indicesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    auto indicesStorageShape = EnsureNotScalar(indicesShape->GetStorageShape());

    auto updatesShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesShape);
    auto updatesStorageShape = EnsureNotScalar(updatesShape->GetStorageShape());

    // 获取 dtype 信息进行校验
    auto varDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    ge::DataType varDtype = varDesc->GetDataType();

    auto indicesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    ge::DataType indicesDtype = indicesDesc->GetDataType();

    auto updatesDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesDesc);
    ge::DataType updatesDtype = updatesDesc->GetDataType();

    // 3. shape 约束校验：updates_shape = indices_shape + var_shape[1:]
    //    支持标量 indices 特殊处理：当 indices 为 (1,) 时视为标量
    auto varDimNum = varStorageShape.GetDimNum();
    auto indicesDimNum = indicesStorageShape.GetDimNum();
    auto updatesDimNum = updatesStorageShape.GetDimNum();

    // 标量 indices 特殊处理：indices 为 (1,) 且 var 和 updates 维度差为 1 时，视为标量
    bool isScalarIndices = (indicesDimNum == 1 && indicesStorageShape.GetDim(0) == 1 &&
                            varDimNum - updatesDimNum == 1);
    int64_t effectiveIndicesDimNum = isScalarIndices ? 0 : indicesDimNum;

    OP_CHECK_IF(updatesDimNum != effectiveIndicesDimNum + varDimNum - 1,
        OP_LOGE(context, "ScatterMax: updates dimNum(%zu) != indices dimNum(%zu) + var dimNum(%zu) - 1"
                 " (effectiveIndicesDimNum=%zu, isScalarIndices=%d)",
                 updatesDimNum, indicesDimNum, varDimNum, effectiveIndicesDimNum, isScalarIndices),
        return ge::GRAPH_FAILED);

    // 校验 updates 前 indicesDimNum 维与 indices shape 一致
    for (size_t i = 0; i < effectiveIndicesDimNum; i++) {
        OP_CHECK_IF(updatesStorageShape.GetDim(i) != indicesStorageShape.GetDim(i),
            OP_LOGE(context, "ScatterMax: updates dim[%zu](%ld) != indices dim[%zu](%ld)",
                     i, updatesStorageShape.GetDim(i), i, indicesStorageShape.GetDim(i)),
            return ge::GRAPH_FAILED);
    }
    // 校验 updates 后 varDimNum-1 维与 var_shape[1:] 一致
    for (size_t i = effectiveIndicesDimNum; i < updatesDimNum; i++) {
        OP_CHECK_IF(updatesStorageShape.GetDim(i) != varStorageShape.GetDim(i - effectiveIndicesDimNum + 1),
            OP_LOGE(context, "ScatterMax: updates dim[%zu](%ld) != var dim[%zu](%ld)",
                     i, updatesStorageShape.GetDim(i), i - effectiveIndicesDimNum + 1,
                     varStorageShape.GetDim(i - effectiveIndicesDimNum + 1)),
            return ge::GRAPH_FAILED);
    }

    // 4. dtype 约束校验
    OP_CHECK_IF(varDtype != updatesDtype,
        OP_LOGE(context, "ScatterMax: var and updates dtype must be same"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(indicesDtype != ge::DT_INT32 && indicesDtype != ge::DT_INT64,
        OP_LOGE(context, "ScatterMax: indices dtype must be int32 or int64"),
        return ge::GRAPH_FAILED);

    // 5. 计算 tiling 参数（支持 1D~8D）
    int64_t varTotalElements = varStorageShape.GetShapeSize();
    int64_t indicesNum = indicesStorageShape.GetShapeSize();
    int64_t varFirstDim = (varDimNum > 0) ? varStorageShape.GetDim(0) : 1;

    // 1D var 特殊处理：当 var 为 1D 时 innerSize = 1（每行只有 1 个元素）
    int64_t innerSize = 1;
    if (varDimNum > 1 && varFirstDim > 0 && varTotalElements > 0) {
        innerSize = varTotalElements / varFirstDim;
    } else if (varDimNum == 1 && varFirstDim > 0) {
        innerSize = 1;
    } else {
        innerSize = 0;
    }

    // 空 tensor 处理：indicesNum == 0 或 varFirstDim == 0 时，不执行计算
    int64_t totalWork = indicesNum * innerSize;

    // 6. 获取 WorkspaceSize
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 7. 设置 tiling 信息
    ScatterMaxTilingData* tiling = context->GetTilingData<ScatterMaxTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ScatterMaxTilingData), 0, sizeof(ScatterMaxTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->indicesNum = indicesNum;
    tiling->innerSize = innerSize;
    tiling->varFirstDim = varFirstDim;
    tiling->totalWork = totalWork;

    // 空 tensor 时至少需要 1 个核，避免 SetBlockDim(0) 导致 INVALID_TILING
    int32_t needCoreNum = 1;
    if (totalWork > 0) {
        needCoreNum = static_cast<int32_t>(std::min(coreNum, Ops::Base::CeilDiv(totalWork, MIN_PER_CORE)));
    }
    tiling->needCoreNum = needCoreNum;

    context->SetBlockDim(needCoreNum);

    // 设置 LocalMemorySize
    OP_CHECK_IF((ubSize <= DCACHE_SIZE + STATIC_UB_ESTIMATE),
        OP_LOGE(context, "ubSize %lu <= DCACHE_SIZE + STATIC_UB_ESTIMATE", ubSize),
        return ge::GRAPH_FAILED);
    auto res = context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE));
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS),
        OP_LOGE(context, "SetLocalMemorySize failed"), return ge::GRAPH_FAILED);

    // 8. 设置 Tiling Key（单一模式，DTYPE_ 宏自动实例化）
    uint64_t tilingKey = GET_TPL_TILING_KEY(SCATTER_MAX_MODE_DEFAULT);
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForScatterMax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ScatterMax).Tiling(ScatterMaxTilingFunc).TilingParse<ScatterMaxCompileInfo>(TilingParseForScatterMax);

} // namespace optiling