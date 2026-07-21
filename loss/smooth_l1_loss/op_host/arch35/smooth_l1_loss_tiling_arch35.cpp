/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file smooth_l1_loss_tiling_arch35.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include <cmath>
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "platform/platform_ascendc.h"
#include "log/log.h"
#include "loss/smooth_l1_loss/op_kernel/arch35/smooth_l1_loss_dag.h"
#include "loss/smooth_l1_loss/op_kernel/arch35/smooth_l1_loss_tiling_key.h"
#include "smooth_l1_loss_tiling_arch35.h"
using namespace std;
using namespace Ops::Base;

namespace {
const size_t INDEX_PREDICT = 0;
} // namespace
namespace optiling {
static const int64_t ASCEND_WORKSPACE = 16 * 1024 * 1024;
static const float NEGTIVE_CONST_HALF = -0.5;
static const map<ge::DataType, uint32_t> DTYPE_TO_INT_KEY{{ge::DT_FLOAT16, 10}, {ge::DT_FLOAT, 20}, {ge::DT_BF16, 30}};

ge::graphStatus SmoothL1LossTiling::CheckShape()
{
    auto predictStorageShape = tilingContext->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, predictStorageShape);
    const gert::Shape& inputPShape = Ops::Base::EnsureNotScalar(predictStorageShape->GetStorageShape());
    auto labelStorageShape = tilingContext->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, labelStorageShape);
    const gert::Shape& inputLShape = Ops::Base::EnsureNotScalar(labelStorageShape->GetStorageShape());
    auto inputPDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputPDesc);
    auto inputLDesc = tilingContext->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputLDesc);
    auto outputDesc = tilingContext->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDesc);
    this->outputDtype = outputDesc->GetDataType();
    auto iter = DTYPE_TO_INT_KEY.find(this->outputDtype);
    OP_CHECK_IF(iter == DTYPE_TO_INT_KEY.end(),
                OP_LOGE_FOR_INVALID_DTYPE(tilingContext->GetNodeName(), "loss", ToString(this->outputDtype).c_str(),
                                          "FLOAT, FLOAT16 or BF16"),
                return ge::GRAPH_FAILED);
    if (inputPDesc->GetDataType() != inputLDesc->GetDataType()) {
        std::string dtypeMsg = ToString(inputPDesc->GetDataType()) + " and " + ToString(inputLDesc->GetDataType());
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(tilingContext->GetNodeName(), "predict and label", dtypeMsg.c_str(),
                                               "The dtypes of input predict and input label must be the same");
        return ge::GRAPH_FAILED;
    }
    if (inputPShape != inputLShape) {
        std::string shapeMsg = ToString(inputPShape) + " and " + ToString(inputLShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(tilingContext->GetNodeName(), "predict and label", shapeMsg.c_str(),
                                               "The shapes of input predict and input label must be the same");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SmoothL1LossTiling::SetTilingData()
{
    OP_LOGD(tilingContext->GetNodeName(), "Enter SetTilingData");
    auto rawTilingData = tilingContext->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, rawTilingData);
    uint64_t tilingKey;
    GEN_REDUCE_TILING_KEY(tilingKey, key.ReduceTiling, key.Dtype);
    OP_LOGI(tilingContext->GetNodeName(), "Tiling Key is:%lu, Dtype is %u", tilingKey, key.Dtype);
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = ASCEND_WORKSPACE;
    tilingContext->SetBlockDim(tiling->baseTiling.blockNum);
    tilingContext->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SmoothL1LossTiling::TilingEle()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext);
    key.Dtype = DTYPE_TO_INT_KEY.at(this->outputDtype);
    auto predictShape = tilingContext->GetInputShape(0);
    const gert::Shape& inputShape = Ops::Base::EnsureNotScalar(predictShape->GetStorageShape());
    if (inputShape.GetShapeSize() == 0) {
        tiling->baseTiling.dim0 = 0;
        tiling->baseTiling.coreNum = 1;
        tiling->baseTiling.ubFormer = 6912;
        tiling->baseTiling.blockFormer = 512;
        tiling->baseTiling.blockNum = 1;
        tiling->baseTiling.ubLoopOfFormerBlock = 0;
        tiling->baseTiling.ubLoopOfTailBlock = 0;
        tiling->baseTiling.ubTailOfFormerBlock = 0;
        tiling->baseTiling.ubTailOfTailBlock = 0;
        tiling->baseTiling.elemNum = 6912;
        tiling->baseTiling.scheMode = 1;
        return ge::GRAPH_SUCCESS;
    }
    if (this->outputDtype == ge::DT_FLOAT16 || this->outputDtype == ge::DT_BF16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<SmoothL1Loss::SmoothL1LossOpDag<half>::OpDag>(tiling->baseTiling) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext->GetNodeName(), "do tiling failed for fp16"), return ge::GRAPH_FAILED);
    } else if (this->outputDtype == ge::DT_FLOAT) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<SmoothL1Loss::SmoothL1LossOpDag<float>::OpDag>(tiling->baseTiling) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext->GetNodeName(), "do tiling failed for fp32"), return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(tilingContext->GetNodeName(), "y", ToString(this->outputDtype).c_str(),
                                  "FLOAT, FLOAT16 or BF16");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SmoothL1LossTiling::RunTiling(const SmoothL1LossCompileInfo* compileInfo)
{
    OP_CHECK_IF(CheckShape() == ge::GRAPH_FAILED, OP_LOGE(tilingContext, "check shape failed"),
                return ge::GRAPH_FAILED);
    tiling = tilingContext->GetTilingData<SmoothL1Loss::SmoothL1LossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, tiling);
    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    const float* sigmaPtr = attrs->GetAttrPointer<float>(0);
    float sigma = (sigmaPtr == nullptr) ? 1.0 : *sigmaPtr;
    OP_CHECK_IF(
        sigma < 0,
        OP_LOGE_FOR_INVALID_VALUE(tilingContext->GetNodeName(), "sigma", std::to_string(sigma).c_str(), "non-negative"),
        return ge::GRAPH_FAILED);
    tiling->Sigma = sigma;
    tiling->MultiplyValue = fabsf(sigma) < 1e-6f ? 0.0 : 1 / sigma;
    tiling->AddsValue = NEGTIVE_CONST_HALF * sigma;
    OP_CHECK_IF(TilingEle() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "do tiling failed for elewise"),
                return ge::GRAPH_FAILED);
    return SetTilingData();
}

ge::graphStatus TilingForSmoothL1Loss(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter SmoothL1LossTilingFunc");
    OP_LOGD(context->GetNodeName(), "%s begin.", __func__);
    auto predict = context->GetInputShape(INDEX_PREDICT);
    OP_CHECK_NULL_WITH_CONTEXT(context, predict);
    auto compileInfo = static_cast<const SmoothL1LossCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    SmoothL1LossTiling smoothTiling(context);
    return smoothTiling.RunTiling(compileInfo);
}

static ge::graphStatus TilingPrepareForSmoothL1Loss(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "%s begin.", __func__);
    auto compileInfo = context->GetCompiledInfo<SmoothL1LossCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SmoothL1Loss)
    .Tiling(TilingForSmoothL1Loss)
    .TilingParse<SmoothL1LossCompileInfo>(TilingPrepareForSmoothL1Loss);

} // namespace optiling
