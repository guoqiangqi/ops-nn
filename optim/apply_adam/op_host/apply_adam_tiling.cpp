/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file apply_adam_tiling.cpp
 * \brief
 */
#include "apply_adam_tiling.h"

#include <graph/utils/type_utils.h>

#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include "register/op_def_registry.h"

#include "error/ops_error.h"
#include "error_util.h"
#include "register/tilingdata_base.h"
#include "../op_kernel/arch35/apply_adam_dag.h"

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
constexpr int32_t VAR_OUT_INDEX = 0;
constexpr int32_t M_OUT_INDEX = 1;
constexpr int32_t V_OUT_INDEX = 2;
constexpr int32_t OUTPUT_NUM = 3;

class ApplyAdamTiling {
public:
    explicit ApplyAdamTiling(gert::TilingContext *context) : tilingContext_(context) {};

    ge::graphStatus RunTiling();
    ApplyAdamTilingData tiling_;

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

    tiling_.set_useLocking(useLocking_);
    tiling_.set_useNesterov(useNesterov_);

    auto rawTilingData = tilingContext_->GetRawTilingData();
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);
    OP_TILING_CHECK(tiling_.GetDataSize() > rawTilingData->GetCapacity(),
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), 
                                                    "actual tiling data size %zu > context tiling data size %zu",
                                                    tiling_.GetDataSize(), rawTilingData->GetCapacity()),
                    return ge::GRAPH_FAILED);

    tiling_.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling_.GetDataSize());

    size_t *currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    currentWorkspace[0] = SYS_WORKSPACE;

    if (this->varDtype_ == ge::DT_FLOAT16) {
        tilingContext_->SetTilingKey(101UL);
    } else if (this->varDtype_ == ge::DT_BF16) {
        tilingContext_->SetTilingKey(102UL);
    } else {
        tilingContext_->SetTilingKey(103UL);
    }

    tilingContext_->SetBlockDim(tiling_.baseTiling.get_blockNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamTiling::CheckDtype() {
    auto varDesc = tilingContext_->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext_, varDesc);

    this->varDtype_ = varDesc->GetDataType();

    for (int32_t inputIdx = M_INDEX; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
        OPS_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);

        auto curDtype = inputDesc->GetDataType();
        OP_TILING_CHECK(curDtype != varDtype_,
                        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Input %d dtype not match with var dtype.", inputIdx),
                        return ge::GRAPH_FAILED);
    }

    for (int32_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        auto outputDesc = tilingContext_->GetInputDesc(outputIdx);
        OPS_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDesc);

        auto curDtype = outputDesc->GetDataType();
        OP_TILING_CHECK(curDtype != varDtype_,
                        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Output %d dtype not match with var dtype.", outputIdx),
                        return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

bool ApplyAdamTiling::CheckIsScalar(int32_t inputIdx) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    if (storageShape.IsScalar() || storageShape.GetShapeSize() == 1) {
        return true;
    }
    return false;
}

ge::graphStatus ApplyAdamTiling::CheckShape() {
    OP_TILING_CHECK(!CheckIsScalar(BETA1_POWER_INDEX),
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Input beta1_power must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckIsScalar(BETA2_POWER_INDEX),
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Input beta2_power must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckIsScalar(LR_INDEX),
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Input lr must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckIsScalar(BETA1_INDEX),
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Input beta1 must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckIsScalar(BETA2_INDEX),
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Input beta2 must be scalar."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!CheckIsScalar(EPSILON_INDEX),
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Input epsilon must be scalar."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamTiling::RunTiling() {
    ElewiseBaseTiling eleBaseTiling(tilingContext_);

    OP_TILING_CHECK(CheckDtype() != ge::GRAPH_SUCCESS,
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Dtype check failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckShape() != ge::GRAPH_SUCCESS,
                    VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "Shape check failed."),
                    return ge::GRAPH_FAILED);

    auto attrs = tilingContext_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);

    const bool* useLockingAttr = attrs->GetAttrPointer<bool>(0);
    useLocking_ = useLockingAttr != nullptr ? *useLockingAttr : false;

    const bool* useNesterovAttr = attrs->GetAttrPointer<bool>(1);
    useNesterov_ = useNesterovAttr != nullptr ? *useNesterovAttr : false;

    if (useNesterov_) {
        if (this->varDtype_ == ge::DT_FLOAT16 || this->varDtype_ == ge::DT_BF16) {
            OP_TILING_CHECK(eleBaseTiling.DoTiling<ApplyAdamDagFusionNesterov<half>::OpDag>(tiling_.baseTiling) != ge::GRAPH_SUCCESS,
                            VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "do tiling failed for fp16/bf16 with nesterov"),
                            return ge::GRAPH_FAILED);
        } else if (this->varDtype_ == ge::DT_FLOAT) {
            OP_TILING_CHECK(eleBaseTiling.DoTiling<ApplyAdamDagFusionNesterov<float>::OpDag>(tiling_.baseTiling) != ge::GRAPH_SUCCESS,
                            VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "do tiling failed for fp32 with nesterov"),
                            return ge::GRAPH_FAILED);
        } else {
            VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "current dtype not supported");
            return ge::GRAPH_FAILED;
        }
    } else {
        if (this->varDtype_ == ge::DT_FLOAT16 || this->varDtype_ == ge::DT_BF16) {
            OP_TILING_CHECK(eleBaseTiling.DoTiling<ApplyAdamDagFusion<half>::OpDag>(tiling_.baseTiling) != ge::GRAPH_SUCCESS,
                            VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "do tiling failed for fp16"),
                            return ge::GRAPH_FAILED);
        } else if (this->varDtype_ == ge::DT_FLOAT) {
            OP_TILING_CHECK(eleBaseTiling.DoTiling<ApplyAdamDagFusion<float>::OpDag>(tiling_.baseTiling) != ge::GRAPH_SUCCESS,
                            VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "do tiling failed for fp32"),
                            return ge::GRAPH_FAILED);
        } else {
            VECTOR_INNER_ERR_REPORT_TILIING(tilingContext_->GetNodeName(), "current dtype not supported");
            return ge::GRAPH_FAILED;
        }
    }

    return SetTilingData();
}

static ge::graphStatus TilingForApplyAdam(gert::TilingContext *context)
{
    OP_LOGD("ApplyAdamTiling", "Enter TilingForApplyAdam");
    if (context == nullptr) {
        OP_LOGE("ApplyAdamTiling", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = static_cast<const ElewiseCompileInfo*>(context->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    if (compileInfo->isAscendC) {
        OP_LOGD("ApplyAdamTiling", "Enter new ApplyAdamTiling");
        ApplyAdamTiling tiling(context);
        return tiling.RunTiling();
    }

    OP_LOGD("ApplyAdamTiling", "Enter ElewiseDSLTiling");
    return ElewiseDSLTiling(context, compileInfo);
}

IMPL_OP_OPTILING_LEGACY(ApplyAdam, TilingForApplyAdam, TilingPrepareForElewise, ElewiseCompileInfo);    
}