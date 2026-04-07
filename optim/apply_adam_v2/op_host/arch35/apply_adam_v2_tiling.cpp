/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file apply_adam_v2_tiling.cpp
 * \brief
 */
#include "apply_adam_v2_tiling.h"
#include <graph/utils/type_utils.h>
#include "platform/platform_ascendc.h"
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/apply_adam_v2_dag.h"
#include "../../op_kernel/arch35/apply_adam_v2_tiling_data.h"

#include <iostream>

using namespace ge;

namespace optiling {
const uint64_t SYS_WORKSPACE = 32;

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
constexpr int32_t INPUT_NUM = 11;
constexpr int32_t VAR_OUT_INDEX = 0;
constexpr int32_t OUTPUT_NUM = 1;
constexpr int64_t KEY_FP16 = 101;
constexpr int64_t KEY_BF16 = 102;
constexpr int64_t KEY_FP32 = 103;

class ApplyAdamV2Tiling {
public:
    explicit ApplyAdamV2Tiling(gert::TilingContext* context) : tilingContext_(context){};

    ge::graphStatus RunTiling();
    ApplyAdamV2TilingData* tiling_ = nullptr;

protected:
    ge::graphStatus SetTilingData();
    ge::graphStatus ComputeGradClipReciprocal();
    bool CheckIsScalar(int32_t inputIdx);
    ge::graphStatus CheckShape();
    ge::graphStatus CheckDtype();

private:
    ge::DataType varDtype_;
    gert::TilingContext* tilingContext_;

    bool useLocking_;
};

ge::graphStatus ApplyAdamV2Tiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");

    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);

    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, currentWorkspace);
    currentWorkspace[0] = SYS_WORKSPACE;

    if (this->varDtype_ == ge::DT_FLOAT16) {
        tilingContext_->SetTilingKey(KEY_FP16);
    } else if (this->varDtype_ == ge::DT_BF16) {
        tilingContext_->SetTilingKey(KEY_BF16);
    } else {
        tilingContext_->SetTilingKey(KEY_FP32);
    }

    tilingContext_->SetBlockDim(tiling_->baseTiling.blockNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2Tiling::ComputeGradClipReciprocal()
{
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

ge::graphStatus ApplyAdamV2Tiling::CheckDtype()
{
    auto varDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, varDesc);

    this->varDtype_ = varDesc->GetDataType();

    std::vector<int32_t> tensorInputs = {M_INDEX, V_INDEX, GRAD_INDEX};
    for (int32_t inputIdx : tensorInputs) {
        auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);

        auto curDtype = inputDesc->GetDataType();
        OP_CHECK_IF(
            curDtype != varDtype_,
            OP_LOGE(tilingContext_->GetNodeName(), "Input %d dtype not match with var dtype.", inputIdx),
            return ge::GRAPH_FAILED);
    }

    std::vector<int32_t> scalarInputs = {LR_INDEX, BETA1_INDEX, BETA2_INDEX, EPSILON_INDEX,
                                         MAX_GRAD_NORM_INDEX, GLOBAL_GRAD_NORM_INDEX, WEIGHT_DECAY_INDEX};
    for (int32_t inputIdx : scalarInputs) {
        auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);

        auto curDtype = inputDesc->GetDataType();
        OP_CHECK_IF(
            curDtype != ge::DT_FLOAT,
            OP_LOGE(tilingContext_->GetNodeName(), "Input %d dtype must be float32.", inputIdx),
            return ge::GRAPH_FAILED);
    }

    for (int32_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        auto outputDesc = tilingContext_->GetOutputDesc(outputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDesc);

        auto curDtype = outputDesc->GetDataType();
        OP_CHECK_IF(
            curDtype != varDtype_,
            OP_LOGE(tilingContext_->GetNodeName(), "Output %d dtype not match with var dtype.", outputIdx),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

bool ApplyAdamV2Tiling::CheckIsScalar(int32_t inputIdx)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    if (storageShape.IsScalar() || storageShape.GetShapeSize() == 1) {
        return true;
    }
    return false;
}

ge::graphStatus ApplyAdamV2Tiling::CheckShape()
{
    OP_CHECK_IF(
        !CheckIsScalar(LR_INDEX), OP_LOGE(tilingContext_->GetNodeName(), "Input lr must be scalar."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !CheckIsScalar(BETA1_INDEX), OP_LOGE(tilingContext_->GetNodeName(), "Input beta1 must be scalar."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !CheckIsScalar(BETA2_INDEX), OP_LOGE(tilingContext_->GetNodeName(), "Input beta2 must be scalar."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !CheckIsScalar(EPSILON_INDEX), OP_LOGE(tilingContext_->GetNodeName(), "Input epsilon must be scalar."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !CheckIsScalar(MAX_GRAD_NORM_INDEX),
        OP_LOGE(tilingContext_->GetNodeName(), "Input max_grad_norm must be scalar."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !CheckIsScalar(GLOBAL_GRAD_NORM_INDEX),
        OP_LOGE(tilingContext_->GetNodeName(), "Input global_grad_norm must be scalar."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !CheckIsScalar(WEIGHT_DECAY_INDEX),
        OP_LOGE(tilingContext_->GetNodeName(), "Input weight_decay must be scalar."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamV2Tiling::RunTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    tiling_ = tilingContext_->GetTilingData<ApplyAdamV2TilingData>();

    OP_CHECK_IF(
        CheckDtype() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_->GetNodeName(), "Dtype check failed."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        CheckShape() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_->GetNodeName(), "Shape check failed."),
        return ge::GRAPH_FAILED);

    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);

    const bool* useLockingAttr = attrs->GetAttrPointer<bool>(0);
    useLocking_ = useLockingAttr != nullptr ? *useLockingAttr : false;

    OP_CHECK_IF(
        ComputeGradClipReciprocal() != ge::GRAPH_SUCCESS,
        OP_LOGE(tilingContext_->GetNodeName(), "ComputeGradClipReciprocal failed."), return ge::GRAPH_FAILED);

    if (this->varDtype_ == ge::DT_FLOAT16 || this->varDtype_ == ge::DT_BF16) {
        OP_CHECK_IF(
            eleBaseTiling.DoTiling<ApplyAdamV2DagFusion<half>::OpDag>(tiling_->baseTiling) != ge::GRAPH_SUCCESS,
            OP_LOGE(tilingContext_->GetNodeName(), "do tiling failed for fp16/bf16"), return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_FLOAT) {
        OP_CHECK_IF(
            eleBaseTiling.DoTiling<ApplyAdamV2DagFusion<float>::OpDag>(tiling_->baseTiling) != ge::GRAPH_SUCCESS,
            OP_LOGE(tilingContext_->GetNodeName(), "do tiling failed for fp32"), return ge::GRAPH_FAILED);
    } else {
        OP_LOGE(tilingContext_->GetNodeName(), "current dtype not supported");
        return ge::GRAPH_FAILED;
    }

    return SetTilingData();
}

static ge::graphStatus TilingPrepareForApplyAdamV2(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<ApplyAdamV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForApplyAdamV2(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("ApplyAdamV2", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "Enter TilingForApplyAdamV2");
    ApplyAdamV2Tiling tiling(context);
    return tiling.RunTiling();
}

IMPL_OP_OPTILING(ApplyAdamV2).Tiling(TilingForApplyAdamV2).TilingParse<ApplyAdamV2CompileInfo>(TilingPrepareForApplyAdamV2);
} // namespace optiling
