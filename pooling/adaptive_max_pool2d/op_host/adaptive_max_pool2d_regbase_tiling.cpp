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
 * \file adaptive_max_pool2d_regbase_tiling.cpp
 * \brief AdaptiveMaxPool2d Host-side Tiling implementation (regbase, TilingBaseClass)
 */

#include "adaptive_max_pool2d_regbase_tiling.h"
#include "op_common/op_host/util/math_util.h"
#include "register/op_impl_registry.h"

namespace optiling {

using Ops::Base::CeilDiv;

static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t ADAPTIVE_MAX_POOL2D_BIG_KERNEL_THERSHOLD = 256;
static constexpr int64_t MAX_POOL2D_KERNEL_MININ_MAXOUT = 1024;
static constexpr int64_t MAX_POOL2D_SIMT_THREAD = 512;
static constexpr int64_t MAX_POOL2D_SIMT_USE_CORE = 16;
static constexpr int64_t MAX_POOL2D_ALIGN_BYTES = 32;
static constexpr int64_t MAX_POOL2D_FLOAT16_PER_UB_LIMIT = 32640;
static constexpr int64_t FLOAT16_BYTES = 2;

bool AdaMaxPool2dTilingRegBase::IsCapable()
{
    uint64_t kernelHMin = CalKernelSizeOneDimMin(input_.Hi, input_.Ho);
    uint64_t kernelWMin = CalKernelSizeOneDimMin(input_.Wi, input_.Wo);
    uint64_t kernelMinHW = kernelHMin * kernelWMin;
    if (kernelMinHW < ADAPTIVE_MAX_POOL2D_BIG_KERNEL_THERSHOLD) {
        return false;
    }
    if (kernelMinHW >= MAX_POOL2D_KERNEL_MININ_MAXOUT) {
        return true;
    }
    if ((input_.Hi < input_.Ho || input_.Wi < input_.Wo)
        && ((input_.N * input_.C * input_.Ho * input_.Wo / MAX_POOL2D_SIMT_THREAD)
            > MAX_POOL2D_SIMT_USE_CORE)) {
        return false;
    }
    auto xDtypeSize = input_.xDtype == ge::DT_FLOAT ? sizeof(float) : FLOAT16_BYTES;
    if ((input_.Hi >= input_.Ho && input_.Wi >= input_.Wo)
        && (static_cast<int64_t>(kernelWMin) < MAX_POOL2D_ALIGN_BYTES / static_cast<int64_t>(xDtypeSize))) {
        return false;
    }
    return true;
}

ge::graphStatus AdaMaxPool2dTilingRegBase::DoOpTiling()
{
    uint64_t ncDim = input_.N * input_.C;
    uint64_t hInDim = input_.Hi;
    uint64_t wInDim = input_.Wi;
    uint64_t hOutDim = input_.Ho;
    uint64_t wOutDim = input_.Wo;

    uint64_t totalOutputIdx = ncDim * hOutDim * wOutDim;

    if (totalOutputIdx == 0) {
        context_->SetBlockDim(1);
        tilingData_.ncDim = ncDim;
        tilingData_.hInDim = hInDim;
        tilingData_.wInDim = wInDim;
        tilingData_.hOutDim = hOutDim;
        tilingData_.wOutDim = wOutDim;
        tilingData_.totalOutputIdx = totalOutputIdx;
        tilingData_.outBatchSize = REGBASE_OUT_BATCH_SIZE;
        tilingData_.coreNum = 1;
        tilingData_.blockFactor = 0;
        tilingData_.blockTail = 0;
        tilingData_.maxCount = 0;
        return ge::GRAPH_SUCCESS;
    }

    tilingData_.ncDim = ncDim;
    tilingData_.hInDim = hInDim;
    tilingData_.wInDim = wInDim;
    tilingData_.hOutDim = hOutDim;
    tilingData_.wOutDim = wOutDim;
    tilingData_.totalOutputIdx = totalOutputIdx;
    tilingData_.outBatchSize = REGBASE_OUT_BATCH_SIZE;

    int64_t usedCoreNum = (totalOutputIdx < static_cast<uint32_t>(input_.coreNum)) ?
                           totalOutputIdx : input_.coreNum;
    tilingData_.coreNum = static_cast<uint32_t>(usedCoreNum);
    tilingData_.blockFactor = totalOutputIdx / static_cast<uint32_t>(usedCoreNum);
    tilingData_.blockTail = totalOutputIdx % static_cast<uint32_t>(usedCoreNum);

    uint32_t typeSize = sizeof(float);
    if (input_.xDtype == ge::DT_FLOAT16 || input_.xDtype == ge::DT_BF16) {
        typeSize = FLOAT16_BYTES;
    }

    uint32_t outValBytes = REGBASE_OUT_BATCH_SIZE * typeSize;
    uint32_t outIdxBytes = REGBASE_OUT_BATCH_SIZE * sizeof(int32_t);
    if (input_.indicesDtype == ge::DT_INT64) {
        outIdxBytes = REGBASE_OUT_BATCH_SIZE * sizeof(int64_t);
    }
    uint64_t availableUB = input_.ubSizePlatForm - outValBytes - outIdxBytes;

    uint32_t maxCount = static_cast<uint32_t>(availableUB / (DOUBLE_BUFFER * typeSize));

    uint32_t alignElems = REGBASE_ALIGN_BYTES / typeSize;
    maxCount = (maxCount / alignElems) * alignElems;

    if (input_.xDtype == ge::DT_FLOAT16 && maxCount > MAX_POOL2D_FLOAT16_PER_UB_LIMIT) {
        maxCount = MAX_POOL2D_FLOAT16_PER_UB_LIMIT;
    }

    tilingData_.maxCount = maxCount;

    context_->SetBlockDim(usedCoreNum);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaMaxPool2dTilingRegBase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaMaxPool2dTilingRegBase::GetTilingKey() const
{
    uint32_t templateMode = static_cast<uint32_t>(TEMPLATE_MODE_REGBASE);
    return GET_TPL_TILING_KEY(templateMode);
}

ge::graphStatus AdaMaxPool2dTilingRegBase::GetWorkspaceSize()
{
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = sysWorkspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaMaxPool2dTilingRegBase::PostTiling()
{
    AdaptiveMaxPool2dTilingDataRegBase* tilingPtr = context_->GetTilingData<AdaptiveMaxPool2dTilingDataRegBase>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingPtr);
    *tilingPtr = tilingData_;
    return ge::GRAPH_SUCCESS;
}

void AdaMaxPool2dTilingRegBase::DumpTilingInfo()
{
    std::string str;
    str += " ncDim:" + std::to_string(tilingData_.ncDim);
    str += " hInDim:" + std::to_string(tilingData_.hInDim);
    str += " wInDim:" + std::to_string(tilingData_.wInDim);
    str += " hOutDim:" + std::to_string(tilingData_.hOutDim);
    str += " wOutDim:" + std::to_string(tilingData_.wOutDim);
    str += " coreNum:" + std::to_string(tilingData_.coreNum);
    str += " totalOutputIdx:" + std::to_string(tilingData_.totalOutputIdx);
    str += " maxCount:" + std::to_string(tilingData_.maxCount);
    str += " outBatchSize:" + std::to_string(tilingData_.outBatchSize);
}

REGISTER_TILING_TEMPLATE("AdaptiveMaxPool2d", AdaMaxPool2dTilingRegBase, 0);
} // namespace optiling