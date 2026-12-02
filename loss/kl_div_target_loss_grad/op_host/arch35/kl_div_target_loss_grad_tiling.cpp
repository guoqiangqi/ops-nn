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
 * \file kl_div_target_loss_grad_tiling.cpp
 * \brief kl_div_target_loss_grad_tiling
 */
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/kl_div_target_loss_grad_dag.h"
#include "../../op_kernel/arch35/kl_div_target_loss_grad_tiling_key.h"
#include "kl_div_target_loss_grad_tiling_arch35.h"
#include "kl_div_target_loss_grad_tiling.h"
#include <map>

#include "log/log.h"
#include "base/err_msg.h"
#include "util/shape_util.h"
#include "op_common/op_host/infershape_broadcast_util.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

using namespace ge;
using namespace Ops::Base;

namespace optiling {
constexpr static uint64_t KL_DIV_TARGET_LOSS_GRAD_COMMON_TILING_PRIORITY = 0;

const size_t ASCEND_WORKSPACE = 16777216; // 16MB

static const size_t INPUT_GRAD_INDEX = 0;
static const size_t INPUT_INPUT_INDEX = 1;
static const size_t INPUT_TARGET_INDEX = 2;
static const size_t OUTPUT_Y_INDEX = 0;

static const size_t KDTLG_LOG_TARGET = 1;
static const size_t LOG_TARGET_FALSE = 0;
static const size_t LOG_TARGET_TRUE = 1;

static const size_t REDUCTION_INDEX = 0;
static const size_t LOGTARGET_INDEX = 1;
static const std::map<std::string, uint32_t> STR_2_INT = {{"none", 0}, {"sum", 1}, {"mean", 2}, {"batchmean", 3}};

ge::graphStatus KlDivTargetLossGradTiling::CalcInputDtype()
{
    auto inputGradDesc = context_->GetInputDesc(INPUT_GRAD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputGradDesc);
    this->inputGradDtype = inputGradDesc->GetDataType();
    OP_CHECK_IF(this->inputGradDtype != ge::DT_FLOAT16 && this->inputGradDtype != ge::DT_BF16 &&
                    this->inputGradDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "grad",
                                          ge::TypeUtils::DataTypeToSerialString(this->inputGradDtype).c_str(),
                                          "The dtype of grad must be DT_FLOAT16, DT_BF16 or DT_FLOAT"),
                return ge::GRAPH_FAILED);

    auto inputInputDesc = context_->GetInputDesc(INPUT_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputInputDesc);
    this->inputInputDtype = inputInputDesc->GetDataType();
    OP_CHECK_IF(this->inputInputDtype != ge::DT_FLOAT16 && this->inputInputDtype != ge::DT_BF16 &&
                    this->inputInputDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "input",
                                          ge::TypeUtils::DataTypeToSerialString(this->inputInputDtype).c_str(),
                                          "The dtype of input must be DT_FLOAT16, DT_BF16 or DT_FLOAT"),
                return ge::GRAPH_FAILED);

    auto inputTargetDesc = context_->GetInputDesc(INPUT_TARGET_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputTargetDesc);
    this->inputTargetDtype = inputTargetDesc->GetDataType();
    OP_CHECK_IF(this->inputTargetDtype != ge::DT_FLOAT16 && this->inputTargetDtype != ge::DT_BF16 &&
                    this->inputTargetDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "target",
                                          ge::TypeUtils::DataTypeToSerialString(this->inputTargetDtype).c_str(),
                                          "The dtype of target must be DT_FLOAT16, DT_BF16 or DT_FLOAT"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KlDivTargetLossGradTiling::CalcDiffDtype()
{
    auto gradDesc = context_->GetInputDesc(INPUT_GRAD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradDesc);
    auto inputDesc = context_->GetInputDesc(INPUT_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    auto targetDesc = context_->GetInputDesc(INPUT_TARGET_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, targetDesc);
    auto outputYDesc = context_->GetOutputDesc(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputYDesc);

    this->inputGradDtype = gradDesc->GetDataType();
    this->inputInputDtype = inputDesc->GetDataType();
    this->inputTargetDtype = targetDesc->GetDataType();
    this->outputYDtype = outputYDesc->GetDataType();
    OP_CHECK_IF(
        this->inputGradDtype != this->inputInputDtype,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grad and input",
                                               (ge::TypeUtils::DataTypeToSerialString(this->inputGradDtype) + " and " +
                                                ge::TypeUtils::DataTypeToSerialString(this->inputInputDtype))
                                                   .c_str(),
                                               "The dtypes of grad and input must be the same"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        this->inputGradDtype != this->inputTargetDtype,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grad and target",
                                               (ge::TypeUtils::DataTypeToSerialString(this->inputGradDtype) + " and " +
                                                ge::TypeUtils::DataTypeToSerialString(this->inputTargetDtype))
                                                   .c_str(),
                                               "The dtypes of grad and target must be the same"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        this->inputGradDtype != this->outputYDtype,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grad and y",
                                               (ge::TypeUtils::DataTypeToSerialString(this->inputGradDtype) + " and " +
                                                ge::TypeUtils::DataTypeToSerialString(this->outputYDtype))
                                                   .c_str(),
                                               "The dtypes of grad and y must be the same"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KlDivTargetLossGradTiling::CalcOutputDtype()
{
    auto outputYDesc = context_->GetOutputDesc(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputYDesc);
    this->outputYDtype = outputYDesc->GetDataType();
    OP_CHECK_IF(
        this->outputYDtype != ge::DT_FLOAT16 && this->outputYDtype != ge::DT_BF16 && this->outputYDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "y",
                                  ge::TypeUtils::DataTypeToSerialString(this->outputYDtype).c_str(),
                                  "The dtype of y must be DT_FLOAT16, DT_BF16 or DT_FLOAT"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(this->outputYDtype != this->inputGradDtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context_->GetNodeName(), "grad, input, target and y",
                    (ge::TypeUtils::DataTypeToSerialString(this->inputGradDtype) + ", " +
                     ge::TypeUtils::DataTypeToSerialString(this->inputInputDtype) + ", " +
                     ge::TypeUtils::DataTypeToSerialString(this->inputTargetDtype) + " and " +
                     ge::TypeUtils::DataTypeToSerialString(this->outputYDtype))
                        .c_str(),
                    "The dtype of y must be the same as the dtypes of grad, input and target"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 形状契约：输出y为self与target broadcast后的shape；grad与self须满足broadcast关系，且grad须能广播到y的shape
//（kernel按y的shape广播计算，grad超出y的shape将越界读/写）。
ge::graphStatus KlDivTargetLossGradTiling::CheckInputShape()
{
    auto inputShape = context_->GetInputShape(INPUT_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
    const gert::Shape& selfShape = EnsureNotScalar(inputShape->GetStorageShape());

    auto outputShape = context_->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    const gert::Shape& outShape = EnsureNotScalar(outputShape->GetStorageShape());

    auto gradShape = context_->GetInputShape(INPUT_GRAD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradShape);
    auto targetShape = context_->GetInputShape(INPUT_TARGET_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, targetShape);
    const gert::Shape& gradStorage = EnsureNotScalar(gradShape->GetStorageShape());
    const gert::Shape& targetStorage = EnsureNotScalar(targetShape->GetStorageShape());

    // self与target须满足broadcast关系，输出y为二者broadcast后的shape
    gert::Shape selfTargetBroadcast;
    OP_CHECK_IF(!BroadcastShape({&selfShape, &targetStorage}, &selfTargetBroadcast) ||
                    selfTargetBroadcast != outShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeName(), "input, target and y",
                    (Ops::Base::ToString(selfShape) + ", " + Ops::Base::ToString(targetStorage) + " and " +
                     Ops::Base::ToString(outShape))
                        .c_str(),
                    "shape of y must be the broadcast result of input and target"),
                return ge::GRAPH_FAILED);

    // grad与self须满足broadcast关系
    gert::Shape gradBroadcast;
    OP_CHECK_IF(!BroadcastShape({&gradStorage, &selfShape}, &gradBroadcast),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeName(), "grad and input",
                    (Ops::Base::ToString(gradStorage) + " and " + Ops::Base::ToString(selfShape)).c_str(),
                    "shapes of grad and input must be broadcastable"),
                return ge::GRAPH_FAILED);

    // grad须能广播到y的shape
    gert::Shape gradOutBroadcast;
    OP_CHECK_IF(!BroadcastShape({&gradStorage, &outShape}, &gradOutBroadcast) || gradOutBroadcast != outShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeName(), "grad and y",
                    (Ops::Base::ToString(gradStorage) + " and " + Ops::Base::ToString(outShape)).c_str(),
                    "shape of grad must broadcast to the shape of y"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

float KlDivTargetLossGradTiling::CalcReductionCof(const gert::Shape& outputShape)
{
    float reducationCof = 1.0;
    float negReductionCof = -1.0f;
    int64_t dimVal = 1;
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_->GetNodeName(), "attrs is nullptr"), return negReductionCof);

    this->reducationStr = attrs->GetAttrPointer<char>(REDUCTION_INDEX);
    auto iter = STR_2_INT.find(this->reducationStr);
    OP_CHECK_IF(
        iter == STR_2_INT.end(),
        OP_LOGE(context_->GetNodeName(), "reduction is %s not in [none, mean , sum , batchmean].", this->reducationStr),
        return negReductionCof);

    if (strcmp(this->reducationStr, "mean") == 0) {
        const size_t dimLen = outputShape.GetDimNum();
        for (uint32_t i = 0; i < dimLen; i++) {
            if (outputShape.GetDim(i) != 0) {
                dimVal = dimVal * outputShape.GetDim(i);
            } else {
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "y", Ops::Base::ToString(outputShape).c_str(),
                    ("The shape of y must not contain 0, but dim " + std::to_string(i) + " is 0").c_str());
                return negReductionCof;
            }
        }
    } else if (strcmp(this->reducationStr, "batchmean") == 0) {
        if (outputShape.GetDim(0) != 0) {
            dimVal = dimVal * outputShape.GetDim(0);
        } else {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y",
                                                   Ops::Base::ToString(outputShape).c_str(),
                                                   "The shape of y must not contain 0, but dim 0 is 0");
            return negReductionCof;
        }
    }
    OP_CHECK_IF(dimVal <= 0, OP_LOGE(context_->GetNodeName(), "dimVal must greater 0, but is %ld", dimVal),
                return negReductionCof);
    OP_LOGD(context_->GetNodeName(), "[dimVal] : dimVal = %ld", dimVal);
    reducationCof = static_cast<float>(reducationCof / static_cast<double>(dimVal));
    OP_LOGD(context_->GetNodeName(), "[TilingData] : reducationCof = %f", reducationCof);
    return reducationCof;
}

ge::graphStatus KlDivTargetLossGradTiling::DoOpTiling()
{
    if (context_ == nullptr) {
        OP_LOGE("KlDivTargetLossGrad", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context_->GetNodeName(), "KlDivTargetLossGradTiling RunTiling enter.");

    OP_CHECK_IF(CalcInputDtype() == ge::GRAPH_FAILED, OP_LOGE(context_->GetNodeName(), "get input dtype failed"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(CalcDiffDtype() == ge::GRAPH_FAILED,
                OP_LOGE(context_->GetNodeName(), "get dtype failed, all input and out dtype need same"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(CalcOutputDtype() == ge::GRAPH_FAILED, OP_LOGE(context_->GetNodeName(), "get output dtype failed"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckInputShape() == ge::GRAPH_FAILED, OP_LOGE(context_->GetNodeName(), "check input shape failed"),
                return ge::GRAPH_FAILED);

    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const bool* getLogtarget = attrs->GetAttrPointer<bool>(LOGTARGET_INDEX);
    this->logTarget_ = (getLogtarget != nullptr) ? *getLogtarget : false;
    OP_LOGD(context_->GetNodeName(), "logTarget is %d", static_cast<int32_t>(this->logTarget_));
    // reduction缩放系数按输出y的shape计算（y为self与target broadcast后的shape），不能按input的shape计算
    auto outputShape = context_->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    auto outputLabelShape = EnsureNotScalar(outputShape->GetStorageShape());
    this->reducationCof_ = CalcReductionCof(outputLabelShape);
    OP_CHECK_IF(this->reducationCof_ < 0.0f,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s",
                                       "reduction coefficient is invalid, see the previously reported error"),
                return ge::GRAPH_FAILED);
    if (input0DType == ge::DT_FLOAT16 || input0DType == ge::DT_BF16) {
        OP_CHECK_IF(RunFp16BroadcastTiling(this->reducationCof_) == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "get input dtype failed"), return ge::GRAPH_FAILED);
    } else if (input0DType == ge::DT_FLOAT) {
        OP_CHECK_IF(RunFp32BroadcastTiling(this->reducationCof_) == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "get input dtype failed"), return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "grad",
                                  ge::TypeUtils::DataTypeToSerialString(input0DType).c_str(),
                                  "The dtype of grad must be DT_FLOAT16, DT_BF16 or DT_FLOAT");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KlDivTargetLossGradTiling::RunFp16BroadcastTiling(float reducationCof)
{
    if (this->logTarget_) {
        OP_LOGD(context_->GetNodeName(), "use logTarget true");
        BroadcastBaseTiling<KlDivTargetLossGrad::KDTLGLogTargetTrue<half, float>::OpDag> brcBaseTiling(context_);
        brcBaseTiling.SetScalar(reducationCof);
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), LOG_TARGET_TRUE);
    } else {
        OP_LOGD(context_->GetNodeName(), "use logTarget false");
        BroadcastBaseTiling<KlDivTargetLossGrad::KDTLGLogTargetFalse<half, float>::OpDag> brcBaseTiling(context_);
        brcBaseTiling.SetScalar(reducationCof);
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), LOG_TARGET_FALSE);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KlDivTargetLossGradTiling::GetShapeAttrsInfo() { return ge::GRAPH_SUCCESS; }

bool KlDivTargetLossGradTiling::IsCapable() { return true; }

ge::graphStatus KlDivTargetLossGradTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t KlDivTargetLossGradTiling::GetTilingKey() const { return tilingKey_; }

ge::graphStatus KlDivTargetLossGradTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus KlDivTargetLossGradTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus KlDivTargetLossGradTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

ge::graphStatus KlDivTargetLossGradTiling::RunFp32BroadcastTiling(float reducationCof)
{
    if (this->logTarget_) {
        OP_LOGD(context_->GetNodeName(), "use logTarget true");
        BroadcastBaseTiling<KlDivTargetLossGrad::KDTLGLogTargetTrue<float, float>::OpDag> brcBaseTiling(context_);
        brcBaseTiling.SetScalar(reducationCof);
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), LOG_TARGET_TRUE);
    } else {
        OP_LOGD(context_->GetNodeName(), "use logTarget false");
        BroadcastBaseTiling<KlDivTargetLossGrad::KDTLGLogTargetFalse<float, float>::OpDag> brcBaseTiling(context_);
        brcBaseTiling.SetScalar(reducationCof);
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), LOG_TARGET_FALSE);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus KlDivTargetLossGradTilingAscendC(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus Tiling4KlDivTargetLossGrad(gert::TilingContext* context)
{
    OP_LOGD("TilingForKlDivTargetLossGrad", "Enter TilingForKlDivTargetLossGrad");
    if (context == nullptr) {
        OP_LOGE("TilingForKlDivTargetLossGrad", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = static_cast<const KlDivTargetLossGradCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_LOGD(context, "Enter ascendc KlDivTargetLossGradTilingAscendC");
    return KlDivTargetLossGradTilingAscendC(context);
}

ge::graphStatus KlDivTargetLossGradTilingPrepareAscendC(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    auto compileInfo = context->GetCompiledInfo<KlDivTargetLossGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->coreNum <= 0),
                OP_LOGE(context->GetNodeName(), "get core num failed, core num: %lu", compileInfo->coreNum),
                return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF((compileInfo->ubSize <= 0),
                OP_LOGE(context->GetNodeName(), "get ub size failed, ub size: %lu", compileInfo->ubSize),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4KlDivTargetLossGrad(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

// register tiling interface of the KlDivTargetLossGrad op.
IMPL_OP_OPTILING(KlDivTargetLossGrad)
    .Tiling(Tiling4KlDivTargetLossGrad)
    .TilingParse<KlDivTargetLossGradCompileInfo>(TilingPrepare4KlDivTargetLossGrad);

REGISTER_OPS_TILING_TEMPLATE(KlDivTargetLossGrad, KlDivTargetLossGradTiling,
                             KL_DIV_TARGET_LOSS_GRAD_COMMON_TILING_PRIORITY);
} // namespace optiling
