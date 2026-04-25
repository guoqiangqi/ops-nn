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
 * \file index_check_tiling.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_info.h"
#include "index_check_tiling.h"
#include "op_host/tiling_util.h"

constexpr int64_t SCALE_SPACE = 20480;
constexpr int64_t MIN_UB_SIZE = 1024;
constexpr uint64_t BLOCK_BYTES = 32;

namespace optiling {
class IndexCheckTiling
{
public:
    explicit IndexCheckTiling(gert::TilingContext* context) : tilingContext_(context)
    {}
    ge::graphStatus Init();
    ge::graphStatus RunKernelTiling();
    void TilingDataPrint() const;

private:
    gert::TilingContext* tilingContext_ = nullptr;
    IndexCheckTilingData tilingData_;
    uint64_t workspaceSize_ = 0;
    uint64_t tilingKey_ = 0;
    uint64_t ubSize_ = 0;
    uint64_t totalCoreNum_ = 0;
    uint64_t usedCoreNum_ = 0;
    uint64_t tensorId_ = 0;
    uint64_t formerCoreNum_ = 0;
    uint64_t formerCoreDataNum_ = 0;
    uint64_t tailCoreNum_ = 0;
    uint64_t tailCoreDataNum_ = 0;
    uint64_t maxBatchSize_ = 0;
};

ge::graphStatus IndexCheckTiling::Init()
{
    OP_LOGD(tilingContext_, "Tiling start.");
    if (tilingContext_ == nullptr) {
        OP_LOGE(tilingContext_, "tilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = tilingContext_->GetCompileInfo<IndexCheckCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo);
    totalCoreNum_ = compileInfo->totalCoreNum;
    workspaceSize_ = compileInfo->workspaceSize;
    ubSize_ = compileInfo->ubSizePlatform - SCALE_SPACE;
    OP_CHECK_IF(
        (ubSize_ < MIN_UB_SIZE), OP_LOGE(tilingContext_, "ub size %lu is less than 1024", ubSize_),
        return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext_, "totalCoreNum: %lu, ubSize: %lu, workspaceSize: %lu", totalCoreNum_, ubSize_, workspaceSize_);

    auto computeNodeInfoPtr = tilingContext_->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, computeNodeInfoPtr);
    
    auto idxInstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, idxInstanceInfoPtr);
    tensorId_ = idxInstanceInfoPtr->GetInstanceNum();
    OP_CHECK_IF(
        tensorId_ == 0, OP_LOGE(tilingContext_, "indices can not be a empty tensor list"), return ge::GRAPH_FAILED);

    auto idxTensorDtypePtr = tilingContext_->GetDynamicInputDesc(1, 0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, idxTensorDtypePtr);
    auto idxDtype = idxTensorDtypePtr->GetDataType();
    if (idxDtype != ge::DT_INT32 && idxDtype != ge::DT_INT64) {
        OP_LOGE(tilingContext_, "indices only support int32 or int64");
        return ge::GRAPH_FAILED;
    }
    tilingKey_ = (idxDtype == ge::DT_INT32) ? 1 : 0;

    auto idxTensorShapePtr = tilingContext_->GetDynamicInputShape(1, 0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, idxTensorShapePtr);
    auto idxTensorShape = idxTensorShapePtr->GetStorageShape();
    uint64_t idxNum = 1;
    for (uint32_t i = 0; i < idxTensorShape.GetDimNum(); i++) {
        idxNum *= idxTensorShape.GetDim(i);
    }

    usedCoreNum_ = std::min(totalCoreNum_, idxNum);
    OP_CHECK_IF(
        (usedCoreNum_ == 0), OP_LOGE(tilingContext_, "coreNum in common must greater than 0."),
        return ge::GRAPH_FAILED);
    
    formerCoreNum_ = idxNum % usedCoreNum_;
    tailCoreNum_ = usedCoreNum_ - formerCoreNum_;
    formerCoreDataNum_ = (idxNum + usedCoreNum_ - 1) / usedCoreNum_;
    tailCoreDataNum_ = idxNum / usedCoreNum_;

    uint64_t bytesPerElement = sizeof(int32_t) + sizeof(int32_t) + sizeof(float) + sizeof(float) + sizeof(int32_t);
    if (tilingKey_ == 0) {
        bytesPerElement += sizeof(int64_t);
    } else {
        bytesPerElement += sizeof(int32_t);
    }
    uint64_t alignUnit = BLOCK_BYTES / sizeof(int32_t);
    uint64_t maxBatch = ubSize_ / bytesPerElement;
    maxBatchSize_ = (maxBatch / alignUnit) * alignUnit;
    if (maxBatchSize_ == 0) {
        maxBatchSize_ = alignUnit;
    }
    
    OP_LOGD(tilingContext_, "Tiling end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexCheckTiling::RunKernelTiling()
{
    OP_LOGD(tilingContext_, "set tiling data start.");
    tilingData_.params.set_usedCoreNum(usedCoreNum_);
    tilingData_.params.set_tensorId(tensorId_);
    tilingData_.params.set_formerCoreNum(formerCoreNum_);
    tilingData_.params.set_formerCoreDataNum(formerCoreDataNum_);
    tilingData_.params.set_tailCoreNum(tailCoreNum_);
    tilingData_.params.set_tailCoreDataNum(tailCoreDataNum_);
    tilingData_.params.set_maxBatchSize(maxBatchSize_);

    tilingData_.SaveToBuffer(
        tilingContext_->GetRawTilingData()->GetData(), tilingContext_->GetRawTilingData()->GetCapacity());
    tilingContext_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    tilingContext_->SetTilingKey(tilingKey_);
    tilingContext_->SetBlockDim(usedCoreNum_);
    size_t* workspaces = tilingContext_->GetWorkspaceSizes(1);
    workspaces[0] = workspaceSize_;
    TilingDataPrint();
    OP_LOGD(tilingContext_, "set tiling data end.");
    return ge::GRAPH_SUCCESS;
}

void IndexCheckTiling::TilingDataPrint() const
{
    OP_LOGD(tilingContext_, "tilingKey:              %lu", tilingKey_);
    OP_LOGD(tilingContext_, "usedCoreNum:            %lu", usedCoreNum_);
    OP_LOGD(tilingContext_, "tensorId:               %lu", tensorId_);
    OP_LOGD(tilingContext_, "formerCoreNum:          %lu", formerCoreNum_);
    OP_LOGD(tilingContext_, "formerCoreDataNum:      %lu", formerCoreDataNum_);
    OP_LOGD(tilingContext_, "tailCoreNum:            %lu", tailCoreNum_);
    OP_LOGD(tilingContext_, "tailCoreDataNum:        %lu", tailCoreDataNum_);
    OP_LOGD(tilingContext_, "maxBatchSize:           %lu", maxBatchSize_);
}

ge::graphStatus TilingIndexCheck(gert::TilingContext* context)
{
    IndexCheckTiling tilingObject(context);
    if (tilingObject.Init() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "tiling init fail");
        return ge::GRAPH_FAILED;
    }
    return tilingObject.RunKernelTiling();
}

ge::graphStatus TilingPrepareForIndexCheck(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForIndexCheck start");
    auto compileInfo = context->GetCompiledInfo<IndexCheckCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    uint64_t ubSizePlatform;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
    compileInfo->ubSizePlatform = ubSizePlatform;
    OP_CHECK_IF(
        (compileInfo->ubSizePlatform <= 0), OP_LOGE(context, "Failed to get ub size."), return ge::GRAPH_FAILED);
    OP_LOGD(context, "ub_size_platform: %lu", compileInfo->ubSizePlatform);
    uint64_t totalUbSize = 0;
    platformInfo->GetLocalMemSize(fe::LocalMemType::UB, totalUbSize);
    OP_LOGD(context, "total_ub_size: %lu", totalUbSize);
    OP_LOGD(context, "TilingPrepareForIndexCheck end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(IndexCheck)
    .Tiling(TilingIndexCheck)
    .TilingParse<IndexCheckCompileInfo>(TilingPrepareForIndexCheck);
} // namespace optiling
