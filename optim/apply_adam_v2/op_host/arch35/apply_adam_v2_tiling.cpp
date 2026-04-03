/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "apply_adam_v2_tiling.h"
#include "../../op_kernel/arch35/apply_adam_v2_tiling_key.h"
#include <graph/utils/type_utils.h>
#include "error_util.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace optiling {
const size_t SYS_WORKSPACE = 16777216;  // 16M

constexpr int32_t VAR_INDEX = 0;
constexpr int32_t M_INDEX = 1;
constexpr int32_t V_INDEX = 2;
constexpr int32_t LR_INDEX = 3;
constexpr int32_t BETA1_INDEX = 4;
constexpr int32_t BETA2_INDEX = 5;
constexpr int32_t EPSILON_INDEX = 6;
constexpr int32_t GRAD_INDEX = 7;
constexpr int32_t MAX_GRAD_NORM_INDEX = 8;
constexpr int32_t GLOBAL_GRAD_NORM_INDEX = 9;
constexpr int32_t WEIGHT_DECAY_INDEX = 10;

const static std::map<int32_t, std::string> TENSOR_INDEX_LIST = {{M_INDEX, "m"}, {V_INDEX, "v"}, {GRAD_INDEX, "grad"}};
const static std::map<int32_t, std::string> SCALAR_INDEX_LIST = {
    {LR_INDEX, "lr"}, {BETA1_INDEX, "beta1"}, {BETA2_INDEX, "beta2"}, {EPSILON_INDEX, "epsilon"},
    {MAX_GRAD_NORM_INDEX, "max_grad_norm"}, {GLOBAL_GRAD_NORM_INDEX, "global_grad_norm"},
    {WEIGHT_DECAY_INDEX, "weight_decay"}};

ge::graphStatus ApplyAdamV2RegbaseTiling::CheckScalarShape(int32_t inputIdx) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    OP_CHECK_IF((!storageShape.IsScalar() && storageShape.GetShapeSize() != 1),
                OP_LOGE(tilingContext_, "Check input %d failed, shape must be scalar.", inputIdx),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2RegbaseTiling::CheckSameShape(int32_t inputIdx, const gert::Shape& input0Shape) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto curStorageShape = inputShape->GetStorageShape();
    if (curStorageShape != input0Shape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2RegbaseTiling::CheckSameDtype(int32_t inputIdx, const ge::DataType& input0Dtype) {
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2RegbaseTiling::CheckShapeAndType() {
    auto inputShape = tilingContext_->GetInputShape(VAR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto inputStorageShape = inputShape->GetStorageShape();

    auto inputVarDesc = tilingContext_->GetInputDesc(VAR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputVarDesc);
    auto inputDtype = inputVarDesc->GetDataType();

    for (const auto& pair : SCALAR_INDEX_LIST) {
        OP_CHECK_IF(
            CheckScalarShape(pair.first) != ge::GRAPH_SUCCESS,
            OP_LOGE(tilingContext_, "the shape of input %s must be scalar.", pair.second.c_str()),
            return ge::GRAPH_FAILED);
    }

    for (const auto& pair : TENSOR_INDEX_LIST) {
        OP_CHECK_IF(
            CheckSameShape(pair.first, inputStorageShape) != ge::GRAPH_SUCCESS,
            OP_LOGE(tilingContext_, "the shape of input %s is different from that of input var.", pair.second.c_str()),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
            OP_LOGE(tilingContext_, "the dtype of input %s is different from that of input var.", pair.second.c_str()),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2RegbaseTiling::ComputeGradClipReciprocal() {
    auto maxGradNormTensor = tilingContext_->GetInputTensor(MAX_GRAD_NORM_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, maxGradNormTensor);
    auto globalGradNormTensor = tilingContext_->GetInputTensor(GLOBAL_GRAD_NORM_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, globalGradNormTensor);

    const float* maxGradNormData = maxGradNormTensor->GetData<float>();
    const float* globalGradNormData = globalGradNormTensor->GetData<float>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, maxGradNormData);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, globalGradNormData);

    float maxGradNorm = maxGradNormData[0];
    float globalGradNorm = globalGradNormData[0];

    if (maxGradNorm > 0.0f && globalGradNorm > 1.0f) {
        tiling_->gnormReciprocal = 1.0f / globalGradNorm;
    } else {
        tiling_->gnormReciprocal = 1.0f;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2RegbaseTiling::DoElewiseTiling() {
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    auto varDesc = tilingContext_->GetInputDesc(VAR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, varDesc);
    ge::DataType varDType = varDesc->GetDataType();
    ge::graphStatus ret = ge::GRAPH_FAILED;

    if (varDType == ge::DT_FLOAT16) {
        tilingKey_ = TILING_KEY_FP16;
        ret = eleBaseTiling.DoTiling<ApplyAdamV2Op::ApplyAdamV2Dag<half, float>::OpDag>(tiling_->elewiseTiling);
    } else if (varDType == ge::DT_BF16) {
        tilingKey_ = TILING_KEY_BF16;
        ret = eleBaseTiling.DoTiling<ApplyAdamV2Op::ApplyAdamV2Dag<bfloat16_t, float>::OpDag>(tiling_->elewiseTiling);
    } else if (varDType == ge::DT_FLOAT) {
        tilingKey_ = TILING_KEY_FP32;
        ret = eleBaseTiling.DoTiling<ApplyAdamV2Op::ApplyAdamV2Dag<float, float>::OpDag>(tiling_->elewiseTiling);
    } else {
        OP_LOGE(tilingContext_, "input var dtype only support fp16, fp32, bf16.");
        return ge::GRAPH_FAILED;
    }
    return ret;
}

ge::graphStatus ApplyAdamV2RegbaseTiling::SetTilingData() {
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, currentWorkspace);
    currentWorkspace[0] = SYS_WORKSPACE;

    tilingContext_->SetTilingKey(tilingKey_);
    uint32_t blockDim = static_cast<uint32_t>(tiling_->elewiseTiling.blockNum);
    OP_CHECK_IF(blockDim <= 0, OP_LOGE(tilingContext_, "Get blockDim failed"),
                return ge::GRAPH_FAILED);
    tilingContext_->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2RegbaseTiling::RunTiling() {
    if (tilingContext_ == nullptr) {
        OP_LOGE("ApplyAdamV2", "Get nullptr while obtaining tilingContext_.");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(CheckShapeAndType() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "Shape and dtype check failed."), return ge::GRAPH_FAILED);

    tiling_ = tilingContext_->GetTilingData<ApplyAdamV2TilingData>();
    OP_CHECK_IF((tiling_ == nullptr), OP_LOGE(tilingContext_, "Get ApplyAdamV2Tiling from GE context failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ComputeGradClipReciprocal() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "ComputeGradClipReciprocal failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(DoElewiseTiling() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "elewiseBaseTiling failed"), return ge::GRAPH_FAILED);
    return SetTilingData();
}

ge::graphStatus Tiling4ApplyAdamV2(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling4ApplyAdamV2 running begin");
    ApplyAdamV2RegbaseTiling tiling(context);
    return tiling.RunTiling();
}

ge::graphStatus TilingPrepareForApplyAdamV2(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForApplyAdamV2 running begin");
    return ge::GRAPH_SUCCESS;
}

struct ApplyAdamV2CompileInfo {};

IMPL_OP_OPTILING(ApplyAdamV2)
    .Tiling(Tiling4ApplyAdamV2)
    .TilingParse<ApplyAdamV2CompileInfo>(TilingPrepareForApplyAdamV2);

}  // namespace optiling
