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
 * \file sigmoid_cross_entropy_with_logits_tiling.cpp
 * \brief SigmoidCrossEntropyWithLogits 算子 Tiling 实现
 */
#include "sigmoid_cross_entropy_with_logits_tiling.h"
#include <graph/utils/type_utils.h>
#include "error_util.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;
using namespace SigmoidCrossEntropyWithLogitsOp;

namespace optiling {

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::CheckSameShape(int32_t inputIdx, const gert::Shape& input0Shape) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto curStorageShape = inputShape->GetStorageShape();
    if (curStorageShape != input0Shape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::CheckSameDtype(int32_t inputIdx, const ge::DataType& input0Dtype) {
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::CheckShapeAndType() {
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto inputStorageShape = inputShape->GetStorageShape();

    auto inputPredictDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputPredictDesc);
    auto inputDtype = inputPredictDesc->GetDataType();

    OP_CHECK_IF(
        CheckSameShape(1, inputStorageShape) != ge::GRAPH_SUCCESS,
        OP_LOGE(tilingContext_, "the shape of input target is different from that of input predict."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        CheckSameDtype(1, inputDtype) != ge::GRAPH_SUCCESS,
        OP_LOGE(tilingContext_, "the dtype of input target is different from that of input predict."),
        return ge::GRAPH_FAILED);

    auto outputShape = tilingContext_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputShape);
    auto outputStorageShape = outputShape->GetStorageShape();
    OP_CHECK_IF(
        outputStorageShape != inputStorageShape,
        OP_LOGE(tilingContext_, "the shape of output loss is different from that of input predict."),
        return ge::GRAPH_FAILED);

    auto outputDesc = tilingContext_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDesc);
    auto outputDtype = outputDesc->GetDataType();
    OP_CHECK_IF(
        outputDtype != inputDtype,
        OP_LOGE(tilingContext_, "the dtype of output loss is different from that of input predict."),
        return ge::GRAPH_FAILED);

    auto inputShapeSize = inputStorageShape.GetShapeSize();
    OP_CHECK_IF(
        inputShapeSize == 0,
        OP_LOGE(tilingContext_, "empty tensor is not supported, input predict shape size is 0."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::DoElewiseTiling() {
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    auto predictDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, predictDesc);
    ge::DataType predictDType = predictDesc->GetDataType();
    ge::graphStatus ret = ge::GRAPH_FAILED;

    if (predictDType == ge::DT_FLOAT) {
        tiling_->elewiseTiling.scheMode = TILING_KEY_SEL_FP32_NO_CAST;
        ret = eleBaseTiling.DoTiling<SigmoidCrossEntropyWithLogitsOp::SigmoidCrossEntropyWithLogitsDagNoCast<float>::OpDag>(tiling_->elewiseTiling);
    } else if (predictDType == ge::DT_FLOAT16) {
        tiling_->elewiseTiling.scheMode = TILING_KEY_SEL_FP16_WITH_CAST;
        ret = eleBaseTiling.DoTiling<SigmoidCrossEntropyWithLogitsOp::SigmoidCrossEntropyWithLogitsDagWithCast<half, float>::OpDag>(tiling_->elewiseTiling);
    } else if (predictDType == ge::DT_BF16) {
        tiling_->elewiseTiling.scheMode = TILING_KEY_SEL_BF16_WITH_CAST;
        ret = eleBaseTiling.DoTiling<SigmoidCrossEntropyWithLogitsOp::SigmoidCrossEntropyWithLogitsDagWithCast<bfloat16_t, float>::OpDag>(tiling_->elewiseTiling);
    } else {
        OP_LOGE(tilingContext_, "input dtype is not support!");
        ret = ge::GRAPH_FAILED;
    }
    return ret;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::SetTilingData() {
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(tilingContext_->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t usrWorkspaceSize = 0;
    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, currentWorkspace);
    currentWorkspace[0] = usrWorkspaceSize + sysWorkspaceSize;

    tilingKey_ = GET_TPL_TILING_KEY(tiling_->elewiseTiling.scheMode);
    OP_LOGI(tilingContext_, "tilingKey_ is %lu", tilingKey_);
    tilingContext_->SetTilingKey(tilingKey_);

    uint32_t blockDim = static_cast<uint32_t>(tiling_->elewiseTiling.blockNum);
    OP_CHECK_IF(blockDim == 0, OP_LOGE(tilingContext_, "Get blockDim failed, blockDim is 0"),
                return ge::GRAPH_FAILED);
    tilingContext_->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SigmoidCrossEntropyWithLogitsTiling::RunTiling() {
    if (tilingContext_ == nullptr) {
        OP_LOGE("SigmoidCrossEntropyWithLogits", "Get nullptr while obtaining tilingContext_.");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(CheckShapeAndType() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_, "Shape and dtype check failed."),
                return ge::GRAPH_FAILED);
    tiling_ = tilingContext_->GetTilingData<SigmoidCrossEntropyWithLogitsTilingData>();
    OP_CHECK_IF((tiling_ == nullptr), OP_LOGE(tilingContext_, "Get SigmoidCrossEntropyWithLogitsTiling from GE context failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(DoElewiseTiling() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_, "elewiseBaseTiling failed"),
                return ge::GRAPH_FAILED);
    return SetTilingData();
}

ge::graphStatus Tiling4SigmoidCrossEntropyWithLogits(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling4SigmoidCrossEntropyWithLogits running begin");
    SigmoidCrossEntropyWithLogitsTiling tiling(context);
    return tiling.RunTiling();
}

ge::graphStatus TilingPrepareForSigmoidCrossEntropyWithLogits(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForSigmoidCrossEntropyWithLogits running begin");
    return ge::GRAPH_SUCCESS;
}

struct SigmoidCrossEntropyWithLogitsCompileInfo {
};

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogits)
    .Tiling(Tiling4SigmoidCrossEntropyWithLogits)
    .TilingParse<SigmoidCrossEntropyWithLogitsCompileInfo>(TilingPrepareForSigmoidCrossEntropyWithLogits);

}  // namespace optiling
