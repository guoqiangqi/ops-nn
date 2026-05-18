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
 * \file radix_top_k_tiling.cpp
 * \brief
 */

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_key.h"
#include "radix_top_k_tiling.h"
#include "../op_kernel/radix_top_k_struct.h"
#include "../op_kernel/radix_top_k_tiling_key.h"

namespace optiling {
static constexpr uint64_t BLOCK_SIZE = 32;
static constexpr uint64_t INPUT_X = 0;
static constexpr uint64_t DIM_B = 0;
static constexpr uint64_t DIM_S = 1;
// 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
ge::graphStatus RadixTopKTiling::GetPlatformInfo()
{
    OP_LOGD(opName_, "RadixTopKTiling GetPlatformInfo.");
    auto compileInfo = static_cast<const RadixTopKCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);

    totalCoreNum_ = static_cast<uint64_t>(compileInfo->totalCoreNum);
    ubSize_ = compileInfo->ubSizePlatForm;
    OP_CHECK_IF((ubSize_ <= 0), OP_LOGE(opName_, "ub size is invalid."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// 2、获取INPUT/OUTPUT/ATTR信息
ge::graphStatus RadixTopKTiling::GetShapeAttrsInfo()
{
    OP_LOGD(opName_, "RadixTopKTiling GetShapeAttrsInfo.");
    // 获取输入shape和dtype
    const gert::StorageShape* xShape = context_->GetInputShape(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    if (xShape->GetShape().GetDimNum() == 1) {
        tilingData_.batch = 1;
        tilingData_.sortLen = xShape->GetShape().GetDim(DIM_B);
    } else {
        tilingData_.batch = xShape->GetShape().GetDim(DIM_B);
        tilingData_.sortLen = xShape->GetShape().GetDim(DIM_S);
    }
    auto attrs = context_->GetAttrs();
    const bool* isLargest = attrs->GetAttrPointer<bool>(2);
    tilingData_.largest = *isLargest;

    return ge::GRAPH_SUCCESS;
}

// 3、计算数据切分TilingData
ge::graphStatus RadixTopKTiling::DoOpTiling()
{
    OP_LOGD(opName_, "RadixTopKTiling DoOpTiling.");
    blockDim_ = 48;
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

// 4、计算高阶API的TilingData
ge::graphStatus RadixTopKTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

// 5、计算TilingKey
uint64_t RadixTopKTiling::GetTilingKey() const
{
    OP_LOGD(opName_, "RadixTopKTiling GetTilingKey.");

    const uint64_t tilingKey = GET_TPL_TILING_KEY(tilingData_.sorted, tilingData_.largest);
    OP_LOGD(opName_, "tilingKey is: [%lu]", tilingKey);
    OP_LOGD(opName_, "sorted, largest is: [%d, %d]", tilingData_.sorted, tilingData_.largest);

    return tilingKey;
}

// 6、计算Workspace 大小
ge::graphStatus RadixTopKTiling::GetWorkspaceSize()
{
    workspaceSize_ = 8192;
    return ge::GRAPH_SUCCESS;
}

// 7、保存Tiling数据
ge::graphStatus RadixTopKTiling::PostTiling()
{
    OP_LOGD(opName_, "RadixTopKTiling PostTiling.");

    // 设置workspace大小
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;

    auto res = context_->SetBlockDim(static_cast<uint32_t>(blockDim_));
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(opName_, "SetBlockDim failed."), return ge::GRAPH_FAILED);

    res = context_->SetLocalMemorySize(ubSize_);
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(opName_, "SetLocalMemorySize failed."), return ge::GRAPH_FAILED);

    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(),
                           &tilingData_, sizeof(RadixTopKTilingData));
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(sizeof(RadixTopKTilingData));

    return ge::GRAPH_SUCCESS;
}

bool RadixTopKTiling::IsCapable()
{
    return true;
}

void RadixTopKTiling::PrintTilingData()
{
    OP_LOGD(opName_, "formerCoreNum:    %lu.", tilingData_.formerCoreNum);
    OP_LOGD(opName_, "tailCoreNum:      %lu.", tilingData_.tailCoreNum);
    OP_LOGD(opName_, "formerTileNum:    %lu.", tilingData_.formerTileNum);
    OP_LOGD(opName_, "tailTileNum:      %lu.", tilingData_.tailTileNum);
    OP_LOGD(opName_, "formerTileLen:    %lu.", tilingData_.formerTileLen);
    OP_LOGD(opName_, "tailTileLen:      %lu.", tilingData_.tailTileLen);
    OP_LOGD(opName_, "batch:            %lu.", tilingData_.batch);
    OP_LOGD(opName_, "sortLen:          %lu.", tilingData_.sortLen);
    OP_LOGD(opName_, "kValue:           %lu.", tilingData_.kValue);
    OP_LOGD(opName_, "largest:          %d.", tilingData_.largest);
    OP_LOGD(opName_, "sorted:           %d.", tilingData_.sorted);
}


void RadixTopKTiling::SetTilingData()
{
    OP_LOGD(opName_, "RadixTopKTiling SetTilingData.");
    RadixTopKTilingData* tilingData =
        context_->GetTilingData<RadixTopKTilingData>();
    tilingData->formerCoreNum = tilingData_.formerCoreNum;
    tilingData->tailCoreNum = tilingData_.tailCoreNum;
    tilingData->formerTileNum = tilingData_.formerTileNum;
    tilingData->tailTileNum = tilingData_.tailTileNum;
    tilingData->formerTileLen = tilingData_.formerTileLen;
    tilingData->tailTileLen = tilingData_.tailTileLen;
    tilingData->batch = tilingData_.batch;
    tilingData->sortLen = tilingData_.sortLen;
    tilingData->kValue = tilingData_.kValue;
    tilingData->sorted = tilingData_.sorted;
    tilingData->largest = tilingData_.largest;
}

static ge::graphStatus TilingRadixTopK(gert::TilingContext* context)
{
    const RadixTopKCompileInfo* compileInfo =
        static_cast<const RadixTopKCompileInfo*>(context->GetCompileInfo());
    OP_LOGD(context, "RadixTopKTiling start.");
    RadixTopKTiling tilingOp(context);
    auto ret = tilingOp.DoTiling();
    OP_CHECK_IF(
        (ret == ge::GRAPH_FAILED), OP_LOGD(context, "RadixTopKTiling tiling failed!"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "RadixTopKTiling end.");
        
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForRadixTopK(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Tiling Prepare For RadixTopK start.");
    auto compileInfo = context->GetCompiledInfo<RadixTopKCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (compileInfo->totalCoreNum == 0) {
        OP_LOGE(context, "coreNum %d", compileInfo->totalCoreNum);
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = ubSizePlatForm;
    OP_LOGD(context, "ub_size_platform is %lu.", compileInfo->ubSizePlatForm);
    OP_LOGD(context, "Tiling Prepare For RadixTopK end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RadixTopK)
    .Tiling(TilingRadixTopK)
    .TilingParse<RadixTopKCompileInfo>(TilingPrepareForRadixTopK);

} // namespace optiling
