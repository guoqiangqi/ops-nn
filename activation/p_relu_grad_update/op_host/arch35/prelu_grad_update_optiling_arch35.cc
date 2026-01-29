/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
 * \file prelu_grad_update_optiling_arch35.cc
 * \brief
 */
#include "prelu_grad_update_optiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "error/ops_error.h"
#include "register/tilingdata_base.h"
#include "math/p_relu_grad_update/op_kernel/v35/prelu_grad_update_dag.h"
#include "math/p_relu_grad_update/op_kernel/v35/prelu_grad_update_struct.h"
#include "tiling/tiling_templates_registry.h"
#include "broadcast_tiling.h"

// #include "opdev/shape_utils.h"

#include <iostream>

namespace optiling {

static const size_t INPUT_FEATURE_INDEX = 1;
static const size_t INPUT_WEIGHT_INDEX = 2;
static const size_t INPUT_GRADIENT_INDEX = 0;
static const size_t OUT_BACKPROPS_DX_INDEX = 0;
static const size_t OUT_BACKPROPS_DA_INDEX = 1;

constexpr static uint64_t PRELU_GRAD_UPDATE_COMMON_TILING_PRIORITY = 0;

using namespace ge;

bool PReluGradUpdateTiling::IsCapable()
{
    return true;
}

ge::graphStatus PReluGradUpdateTiling::GetShapeAttrsInfo()
{
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus PReluGradUpdateTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t PReluGradUpdateTiling::GetTilingKey() const
{
    return tilingKey;
}

ge::graphStatus PReluGradUpdateTiling::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PReluGradUpdateTiling::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PReluGradUpdateTiling::GetPlatformInfo()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PReluGradUpdateTiling::CalcInputDtype()
{
    OP_LOGD("CalcInputDtype", "PReluGradUpdateTiling CalcInputDtype enter.");

    auto inputFeturesDesc = context_->GetInputDesc(INPUT_FEATURE_INDEX);
    OPS_LOG_E_IF_NULL(context_, inputFeturesDesc, return ge::GRAPH_FAILED);
    this->inputFeturesDtype = inputFeturesDesc->GetDataType();
    OPS_ERR_IF(
        this->inputFeturesDtype != ge::DT_FLOAT16 && this->inputFeturesDtype != ge::DT_BF16 &&
            this->inputFeturesDtype != ge::DT_FLOAT,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "input features dtype allow {float16, bfloat16, float32} ,but not support %s",ge::TypeUtils::DataTypeToSerialString(this->inputFeturesDtype).c_str()),
        return ge::GRAPH_FAILED);


    auto inputWeightsDesc = context_->GetInputDesc(INPUT_WEIGHT_INDEX);
    OPS_LOG_E_IF_NULL(context_, inputWeightsDesc, return ge::GRAPH_FAILED);
    this->inputWeightsDtype = inputWeightsDesc->GetDataType();
    OPS_ERR_IF(
        this->inputWeightsDtype != ge::DT_FLOAT16 && this->inputWeightsDtype != ge::DT_BF16 &&
            this->inputWeightsDtype != ge::DT_FLOAT,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "input weights dtype {float16, bfloat16, float32} ,but not support %s",ge::TypeUtils::DataTypeToSerialString(this->inputWeightsDtype).c_str()),
        return ge::GRAPH_FAILED);

    auto inputGradientsDesc = context_->GetInputDesc(INPUT_GRADIENT_INDEX);
    OPS_LOG_E_IF_NULL(context_, inputGradientsDesc, return ge::GRAPH_FAILED);
    this->inputGradientsDtype = inputGradientsDesc->GetDataType();
    OPS_ERR_IF(
        this->inputGradientsDtype != ge::DT_FLOAT16 && this->inputGradientsDtype != ge::DT_BF16 &&
            this->inputGradientsDtype != ge::DT_FLOAT,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "input gradients dtype {float16, bfloat16, float32} ,but not support %s",ge::TypeUtils::DataTypeToSerialString(this->inputGradientsDtype).c_str()),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        this->inputGradientsDtype != this->inputWeightsDtype || this->inputGradientsDtype != this->inputFeturesDtype,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "input gradients features weights dtype are not the same"),
        return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PReluGradUpdateTiling::CheckAndInferShape(vector<gert::Shape>& inputShapes)
{
    OP_LOGD("CheckAndInferShape", "PReluGradUpdateTiling CheckAndInferShape enter.");

    auto inputStorageFeatureShape = context_->GetInputShape(INPUT_FEATURE_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputStorageFeatureShape);
    const gert::Shape& inputFeatureShape = ops::EnsureNotScalar(inputStorageFeatureShape->GetStorageShape());
    size_t feature_dim_num = inputFeatureShape.GetDimNum();

    auto inputStorageWeightShape = context_->GetInputShape(INPUT_WEIGHT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputStorageWeightShape);
    const gert::Shape& inputWeightShape = ops::EnsureNotScalar(inputStorageWeightShape->GetStorageShape());
    size_t weight_dim_num = inputWeightShape.GetDimNum();

    auto inputStorageGradientShape = context_->GetInputShape(INPUT_GRADIENT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputStorageGradientShape);
    const gert::Shape& inputGradientShape = ops::EnsureNotScalar(inputStorageGradientShape->GetStorageShape());

    auto outputStorageDaShape = context_->GetOutputShape(OUT_BACKPROPS_DA_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputStorageDaShape);
    // const gert::Shape& outputDaShape = ops::EnsureNotScalar(outputStorageDaShape->GetStorageShape());

    auto outputStorageDxShape = context_->GetOutputShape(OUT_BACKPROPS_DX_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputStorageDxShape);
    // const gert::Shape& outputDxShape = ops::EnsureNotScalar(outputStorageDxShape->GetStorageShape());

    OPS_ERR_IF(feature_dim_num<=1,
       VECTOR_INNER_ERR_REPORT_TILIING(
                context_->GetNodeName(), "feature don't support 1D or 0D shape"),
            return ge::GRAPH_FAILED);
    
    //检查weight的元素个数是否等于1或者features的通道数
    int64_t sum_weight = 1;
    for (size_t i = 0; i < weight_dim_num; i++) {
        int64_t sum = inputWeightShape.GetDim(i);
        sum_weight = sum * sum_weight;
    }
    if (sum_weight != 1) {
        OPS_ERR_IF(
            sum_weight != inputFeatureShape.GetDim(1),
            VECTOR_INNER_ERR_REPORT_TILIING(
                context_->GetNodeName(), "the number of weight elements must be 1 or features dim1 size"),
            return ge::GRAPH_FAILED);
    } 

    inputShapes.push_back(inputGradientShape);
    inputShapes.push_back(inputFeatureShape);
    gert::Shape weightReshape;
    if(weight_dim_num == feature_dim_num - 1 && weight_dim_num != 1)
    {
        weightReshape.AppendDim(1);
        for (uint32_t i = 0; i < weight_dim_num; i++) {
            weightReshape.AppendDim(inputWeightShape.GetDim(i));
        }
       inputShapes.push_back(weightReshape);
    }
    else {
        for (uint32_t i = 0; i < feature_dim_num; i++) {
            if (i == 1) {
                weightReshape.AppendDim(inputWeightShape.GetDim(0));
                continue;
            }
            weightReshape.AppendDim(1);
        }
        inputShapes.push_back(weightReshape);
    }
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PReluGradUpdateTiling::CalcOutputDtype()
{
    OP_LOGD("CalcOutputDtype", "PReluGradUpdateTiling CalcOutputDtype enter.");

    auto outputDxDesc = context_->GetOutputDesc(OUT_BACKPROPS_DX_INDEX);
    OPS_LOG_E_IF_NULL(context_, outputDxDesc, return ge::GRAPH_FAILED);
    this->outputBackpropsDxDtype = outputDxDesc->GetDataType();
    OPS_ERR_IF(
        this->outputBackpropsDxDtype != this->inputFeturesDtype,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "output backprops dx dtype not same as input features"),
        return ge::GRAPH_FAILED);

    auto outputDaDesc = context_->GetOutputDesc(OUT_BACKPROPS_DA_INDEX);
    OPS_LOG_E_IF_NULL(context_, outputDaDesc, return ge::GRAPH_FAILED);
    this->outputBackpropsDaDtype = outputDaDesc->GetDataType();
    OPS_ERR_IF(
        this->outputBackpropsDaDtype != this->inputFeturesDtype,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "output backprops da dtype not same as input features"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PReluGradUpdateTiling::DoOpTiling()
{
    OPS_ERR_IF(
        CalcInputDtype() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(context_, "get input dtype failed"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        CalcOutputDtype() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(context_, "get output dtype failed"),
        return ge::GRAPH_FAILED);
    vector<gert::Shape> inputShapes;
    OPS_ERR_IF(
        CheckAndInferShape(inputShapes) == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(context_, "check and infer shape failed"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context_->GetInputDesc(INPUT_FEATURE_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    ge::DataType inputDtype = inputDesc->GetDataType();
    ge::graphStatus status = ge::GRAPH_FAILED;
    if (inputDtype == ge::DT_FLOAT16) {
        BroadcastBaseTiling<PReluGradUpdateDAG1::PReluGradDAG<half>::OpDag> brcBaseTiling(context_);
        brcBaseTiling.SetOpInputStorageShapes(inputShapes);
        status = brcBaseTiling.DoTiling();
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
        OP_LOGD("DoOpTiling","DT_FLOAT16 GetSchMode: %lu",brcBaseTiling.GetSchMode());
        OP_LOGD("DoOpTiling","DT_FLOAT16 tiling key: %lu",tilingKey);
    } else if (inputDtype == ge::DT_BF16) {
        BroadcastBaseTiling<PReluGradUpdateDAG1::PReluGradDAG<bfloat16_t>::OpDag> brcBaseTiling(context_);
        brcBaseTiling.SetOpInputStorageShapes(inputShapes);
        status = brcBaseTiling.DoTiling();
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
        OP_LOGD("DoOpTiling","DT_BF16 GetSchMode: %lu",brcBaseTiling.GetSchMode());
        OP_LOGD("DoOpTiling","DT_BF16 tiling key: %lu",tilingKey);
    } else if (inputDtype == ge::DT_FLOAT) {
        BroadcastBaseTiling<PReluGradUpdateDAG1::PReluGradDAG<float>::OpDag> brcBaseTiling(context_);
        brcBaseTiling.SetOpInputStorageShapes(inputShapes);
        status = brcBaseTiling.DoTiling();
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
        OP_LOGD("DoOpTiling","DT_FLOAT GetSchMode: %lu",brcBaseTiling.GetSchMode());
        OP_LOGD("DoOpTiling","DT_FLOAT tiling key: %lu",tilingKey);
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(), "Input dtype only support fp16, bf16, fp32 currently is %s.",
            ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str());
        return ge::GRAPH_FAILED;
    }

    OP_TILING_CHECK(
        status != ge::GRAPH_SUCCESS,
        OPS_REPORT_VECTOR_INNER_ERR(context_, "BroadcastBaseTiling do tiling failed."), return ge::GRAPH_FAILED);
    OP_LOGD("prelugradupdate tiling","end do tiling");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4PReluGradUpdate(gert::TilingContext* context)
{
    OP_LOGD("PReluGradUpdateTiling", "Enter Tiling4PReluGradUpdate");
    if (context == nullptr) {
        OP_LOGE("PReluGradUpdateTiling", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }
    auto compileInfo = reinterpret_cast<const BroadcastCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_LOGD("PReluGradUpdateTiling", "Enter new PReluGradUpdateTiling");
    PReluGradUpdateTiling tiling(context);
    return tiling.DoOpTiling();
}

static ge::graphStatus TilingPrepareForBroadcast(gert::TilingParseContext *context)
{
    auto compileInfoPtr = context->GetCompiledInfo<Ops::Base::BroadcastCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(PReluGradUpdate).Tiling(Tiling4PReluGradUpdate).TilingParse<BroadcastCompileInfo>(TilingPrepareForBroadcast);
REGISTER_OPS_TILING_TEMPLATE(PReluGradUpdate, PReluGradUpdateTiling, PRELU_GRAD_UPDATE_COMMON_TILING_PRIORITY);
} // namespace optiling