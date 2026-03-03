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
 * \file apply_adam_tiling.cpp
 * \brief ApplyAdam tiling implementation
 */
#include "apply_adam_tiling.h"
#include <graph/utils/type_utils.h>
#include "platform/platform_ascendc.h"
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "../arch35/apply_adam_dag.h"
#include "../arch35/apply_adam_tiling_data.h"

#include <iostream>

using namespace ge;

namespace optiling {
const uint64_t SYS_WORKSPACE = 32; // 16M

constexpr int32_t VAR_INDEX = 0;
constexpr int32_t M_INDEX = 1;
constexpr int32_t V_INDEX = 2; 
constexpr int32_t BETA1_POWER_INDEX = 3;
constexpr int32_t BETA2_POWER_INDEX = 4;
constexpr int32_t LR_INDEX = 5; 
constexpr int32_t BETA1_INDEX = 6;
constexpr int32_t BETA2_INDEX = 7;
constexpr int32_t EPSILON_INDEX = 8;
constexpr int32_t GRAD_INDEX = 9;
constexpr int32_t INPUT_NUM = 10;
constexpr int32_t OUTPUT_NUM = 1;

class ApplyAdamTiling {
public:
    explicit ApplyAdamTiling(gert::TilingContext *context) : tilingContext_(context) {};

    ge::graphStatus RunTiling();
    ApplyAdamTilingData* tiling_ = nullptr;

protected:
    ge::graphStatus SetTilingData();
    bool CheckIsScalar(int32_t inputIdx);
    ge::graphStatus CheckShape();
    ge::graphStatus CheckDtype();

private:
    ge::DataType varDtype_;
    gert::TilingContext *tilingContext_;

    bool useLocking_;
    bool useNesterov_;
};

ge::graphStatus ApplyAdamTiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");

    tiling_->useLocking = useLocking_;
    tiling_->useNesterov = useNesterov_;

    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);

    size_t *currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    currentWorkspace[0] = SYS_WORKSPACE;

    if (this->varDtype_ == ge::DT_FLOAT16) {
        tilingContext_->SetTilingKey(101UL);
    } else if (this->varDtype_ == ge::DT_BF16) {
        tilingContext_->SetTilingKey(102UL);
    } else {
        tilingContext_->SetTilingKey(103UL);
    }

    tilingContext_->SetBlockDim(tiling_->baseTiling.blockNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamTiling::CheckDtype() {
    auto varDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, varDesc);

    this->varDtype_ = varDesc->GetDataType();

    for (int32_t inputIdx = M_INDEX; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);

        auto curDtype = inputDesc->GetDataType();
        OP_CHECK_IF(curDtype != varDtype_,
                        OP_LOGE(tilingContext_->GetNodeName(), "Input %d dtype not match with var dtype.", inputIdx),
                        return ge::GRAPH_FAILED);
    }

    auto outputDesc = tilingContext_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDesc);

    auto curDtype = outputDesc->GetDataType();
    OP_CHECK_IF(curDtype != varDtype_,
                    OP_LOGE(tilingContext_->GetNodeName(), "Output dtype not match with var dtype."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool ApplyAdamTiling::CheckIsScalar(int32_t inputIdx) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    if (storageShape.IsScalar() || storageShape.GetShapeSize() == 1) {
        return true;
    }
    return false;
}

ge::graphStatus ApplyAdamTiling::CheckShape() {
    OP_CHECK_IF(!CheckIsScalar(BETA1_POWER_INDEX),
                    OP_LOGE(tilingContext_->GetNodeName(), "Input beta1_power must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckIsScalar(BETA2_POWER_INDEX),
                    OP_LOGE(tilingContext_->GetNodeName(), "Input beta2_power must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckIsScalar(LR_INDEX),
                    OP_LOGE(tilingContext_->GetNodeName(), "Input lr must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckIsScalar(BETA1_INDEX),
                    OP_LOGE(tilingContext_->GetNodeName(), "Input beta1 must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckIsScalar(BETA2_INDEX),
                    OP_LOGE(tilingContext_->GetNodeName(), "Input beta2 must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckIsScalar(EPSILON_INDEX),
                    OP_LOGE(tilingContext_->GetNodeName(), "Input epsilon must be scalar."),
                    return ge::GRAPH_FAILED);
                    
    // Check if var, m, v, and grad shapes are the same
    auto varShape = tilingContext_->GetInputShape(VAR_INDEX);
    auto mShape = tilingContext_->GetInputShape(M_INDEX);
    auto vShape = tilingContext_->GetInputShape(V_INDEX);
    auto gradShape = tilingContext_->GetInputShape(GRAD_INDEX);

    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, varShape);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, mShape);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, vShape);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, gradShape);

    auto varStorageShape = varShape->GetStorageShape();
    auto mStorageShape = mShape->GetStorageShape();
    auto vStorageShape = vShape->GetStorageShape();
    auto gradStorageShape = gradShape->GetStorageShape();

    if (varStorageShape != mStorageShape) {
        OP_LOGE(tilingContext_->GetNodeName(), "var and m shapes are not equal.");
        return ge::GRAPH_FAILED;
    }
    if (varStorageShape != vStorageShape) {
        OP_LOGE(tilingContext_->GetNodeName(), "var and v shapes are not equal.");
        return ge::GRAPH_FAILED;
    }
    if (varStorageShape != gradStorageShape) {
        OP_LOGE(tilingContext_->GetNodeName(), "var and grad shapes are not equal.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamTiling::RunTiling() {
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    tiling_ = tilingContext_->GetTilingData<ApplyAdamTilingData>();

    OP_CHECK_IF(CheckDtype() != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Dtype check failed."),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckShape() != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Shape check failed."),
                    return ge::GRAPH_FAILED);

    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);

    const bool* useLockingAttr = attrs->GetAttrPointer<bool>(0);
    useLocking_ = useLockingAttr != nullptr ? *useLockingAttr : false;

    const bool* useNesterovAttr = attrs->GetAttrPointer<bool>(1);
    useNesterov_ = useNesterovAttr != nullptr ? *useNesterovAttr : false;

    if (useNesterov_) {
        if (this->varDtype_ == ge::DT_FLOAT16 || this->varDtype_ == ge::DT_BF16) {
            OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdamDagFusionNesterov<half>::OpDag>(tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                            OP_LOGE(tilingContext_->GetNodeName(), "do tiling failed for fp16/bf16 with nesterov"),
                            return ge::GRAPH_FAILED);
        } else if (this->varDtype_ == ge::DT_FLOAT) {
            OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdamDagFusionNesterov<float>::OpDag>(tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                            OP_LOGE(tilingContext_->GetNodeName(), "do tiling failed for fp32 with nesterov"),
                            return ge::GRAPH_FAILED);
        } else {
            OP_LOGE(tilingContext_->GetNodeName(), "current dtype not supported");
            return ge::GRAPH_FAILED;
        }
    } else {
        if (this->varDtype_ == ge::DT_FLOAT16 || this->varDtype_ == ge::DT_BF16) {
            OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdamDagFusion<half>::OpDag>(tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                            OP_LOGE(tilingContext_->GetNodeName(), "do tiling failed for fp16/bf16"),
                            return ge::GRAPH_FAILED);
        } else if (this->varDtype_ == ge::DT_FLOAT) {
            OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdamDagFusion<float>::OpDag>(tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                            OP_LOGE(tilingContext_->GetNodeName(), "do tiling failed for fp32"),
                            return ge::GRAPH_FAILED);
        } else {
            OP_LOGE(tilingContext_->GetNodeName(), "current dtype not supported");
            return ge::GRAPH_FAILED;
        }
    }

    return SetTilingData();
}

static ge::graphStatus TilingPrepareForApplyAdam(gert::TilingParseContext *context)
{
    auto compileInfoPtr = context->GetCompiledInfo<ApplyAdamCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForApplyAdam(gert::TilingContext *context)
{
    OP_LOGD("ApplyAdamTiling", "Enter TilingForApplyAdam");
    if (context == nullptr) {
        OP_LOGE("ApplyAdamTiling", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = static_cast<const ApplyAdamCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    OP_LOGD("ApplyAdamTiling", "Enter new ApplyAdamTiling");
    ApplyAdamTiling tiling(context);
    return tiling.RunTiling();
}

IMPL_OP_OPTILING(ApplyAdam)
    .Tiling(TilingForApplyAdam)
    .TilingParse<ApplyAdamCompileInfo>(TilingPrepareForApplyAdam);
}