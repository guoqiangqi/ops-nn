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
 * \file l1_loss_grad_tiling.cpp
 * \brief l1_loss_grad tiling source file
 */
#include <algorithm>

#include <graph/utils/type_utils.h>
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/l1_loss_grad_dag.h"
#include "l1_loss_grad_tiling_base.h"
#include "l1_loss_grad_tiling.h"
#include "op_host/tiling_templates_registry.h"

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

namespace {
const size_t INDEX_PREDICT = 0;
} // namespace

namespace optiling {
using namespace L1LossGradKernel;
using namespace Ops::Base;

constexpr static uint64_t COMMON_TILING_PRIORITY = 0;
static const size_t INPUT_PREDICT_INDEX = 1;
static const size_t INPUT_GRADS_INDEX = 0;
static const size_t INPUT_LABEL_INDEX = 2;
static const size_t OUTPUT_Y_INDEX = 0;
static const size_t REDUCTION_INDEX = 0;

ge::graphStatus L1LossGradTiling::GetShapeAttrsInfo()
{
    auto inputGradsDesc = context_->GetInputDesc(INPUT_GRADS_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputGradsDesc);
    auto inputPredictDesc = context_->GetInputDesc(INPUT_PREDICT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputPredictDesc);
    auto inputLabelDesc = context_->GetInputDesc(INPUT_LABEL_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputLabelDesc);
    auto outputDesc = context_->GetOutputDesc(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);

    ge::DataType inputGradsDtype = inputGradsDesc->GetDataType();
    ge::DataType inputPredictDtype = inputPredictDesc->GetDataType();
    ge::DataType inputLabelDtype = inputLabelDesc->GetDataType();
    ge::DataType outputDtype = outputDesc->GetDataType();

    if (inputGradsDtype != inputPredictDtype) {
        std::string dtypeMsg = ToString(inputGradsDtype) + " and " + ToString(inputPredictDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grads and predict", dtypeMsg.c_str(),
                                               "The dtypes of input grads and input predict must be the same");
        return ge::GRAPH_FAILED;
    }

    if (inputGradsDtype != inputLabelDtype) {
        std::string dtypeMsg = ToString(inputGradsDtype) + " and " + ToString(inputLabelDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grads and label", dtypeMsg.c_str(),
                                               "The dtypes of input grads and input label must be the same");
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(
        inputPredictDtype != ge::DT_FLOAT16 && inputPredictDtype != ge::DT_BF16 && inputPredictDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "predict", ToString(inputPredictDtype).c_str(),
                                  "FLOAT, FLOAT16 or BF16"),
        return ge::GRAPH_FAILED);

    if (outputDtype != inputGradsDtype) {
        std::string dtypeMsg = ToString(outputDtype) + " and " + ToString(inputGradsDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "y and grads", dtypeMsg.c_str(),
                                               "The dtypes of output y and input grads must be the same");
        return ge::GRAPH_FAILED;
    }

    this->outputDtype_ = outputDtype;
    return ge::GRAPH_SUCCESS;
}

bool L1LossGradTiling::IsCapable() { return true; }

inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

ge::graphStatus L1LossGradTiling::CheckShapeInfo()
{
    constexpr size_t INPUT_NUM = 3;
    static const size_t inputIndexes[INPUT_NUM] = {INPUT_GRADS_INDEX, INPUT_PREDICT_INDEX, INPUT_LABEL_INDEX};
    static const char* inputNames[INPUT_NUM] = {"grads", "predict", "label"};
    const gert::Shape* inputShapes[INPUT_NUM] = {nullptr, nullptr, nullptr};

    // 三个输入校验：EnsureNotScalar 后任一维为 0 即空张量，报错返回
    for (size_t i = 0; i < INPUT_NUM; i++) {
        auto inputStorageShape = context_->GetInputShape(inputIndexes[i]);
        OP_CHECK_NULL_WITH_CONTEXT(context_, inputStorageShape);
        const gert::Shape& inputShape = EnsureNotScalar(inputStorageShape->GetStorageShape());
        OP_CHECK_IF(inputShape.GetShapeSize() == 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), inputNames[i],
                                                          ToString(inputShape).c_str(), "Input tensor cannot be empty"),
                    return ge::GRAPH_FAILED);
        inputShapes[i] = &inputShape;
    }

    auto outputStorageShape = context_->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputStorageShape);
    const gert::Shape& outputShape = EnsureNotScalar(outputStorageShape->GetStorageShape());

    // 输出须为三个输入 broadcast 后的结果：右对齐补 1 逐维比对，
    // 非 1 维须相等、broadcast 维取 max；输入间不可 broadcast 或输出与 broadcast 结果不一致均报错
    size_t maxRank = outputShape.GetDimNum();
    for (size_t i = 0; i < INPUT_NUM; i++) {
        maxRank = std::max(maxRank, inputShapes[i]->GetDimNum());
    }
    for (int64_t d = static_cast<int64_t>(maxRank) - 1; d >= 0; d--) {
        int64_t broadcastDim = 1;
        for (size_t i = 0; i < INPUT_NUM; i++) {
            const int64_t inputDimNum = static_cast<int64_t>(inputShapes[i]->GetDimNum());
            const int64_t inputDim = (d < inputDimNum) ? inputShapes[i]->GetDim(inputDimNum - 1 - d) : 1;
            if (inputDim > 1) {
                OP_CHECK_IF(broadcastDim > 1 && inputDim != broadcastDim,
                            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                                context_->GetNodeName(), "grads, predict and label",
                                (ToString(*inputShapes[0]) + ", " + ToString(*inputShapes[1]) + " and " +
                                 ToString(*inputShapes[2]))
                                    .c_str(),
                                "Input shapes are not broadcastable"),
                            return ge::GRAPH_FAILED);
                broadcastDim = inputDim;
            }
        }
        const int64_t outputDimNum = static_cast<int64_t>(outputShape.GetDimNum());
        const int64_t outputDim = (d < outputDimNum) ? outputShape.GetDim(outputDimNum - 1 - d) : 1;
        OP_CHECK_IF(outputDim != broadcastDim,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context_->GetNodeName(), "y",
                        (ToString(outputShape) + " and broadcast result of " + ToString(*inputShapes[0]) + ", " +
                         ToString(*inputShapes[1]) + " and " + ToString(*inputShapes[2]))
                            .c_str(),
                        "Output shape must be the broadcast result of the three input shapes"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L1LossGradTiling::CaluateReduceElts()
{
    float reduceEltsTemp = 1.0;

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const char* reductionAttr = attrs->GetAttrPointer<char>(REDUCTION_INDEX);
    const char* reduction = reductionAttr != nullptr ? reductionAttr : "mean";

    OP_CHECK_IF(strcmp(reduction, "mean") != 0 && strcmp(reduction, "sum") != 0 && strcmp(reduction, "none") != 0,
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "reduction", reduction, "none, mean or sum"),
                return ge::GRAPH_FAILED);

    if (strcmp(reduction, "mean") == 0) {
        // mean 的除数为输出（三输入 broadcast 后）元素数：reduceElts_ = 1 / numel(output)。
        // CheckShapeInfo 已校验输出非空且为三输入 broadcast 结果，除数直接由输出 shape 计算
        auto outputStorageShape = context_->GetOutputShape(OUTPUT_Y_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outputStorageShape);
        const gert::Shape& outputShape = EnsureNotScalar(outputStorageShape->GetStorageShape());
        this->reduceElts_ = 1.0f / static_cast<float>(outputShape.GetShapeSize());
        reduceEltsTemp = this->reduceElts_;
    }
    OP_LOGD(context_->GetNodeName(), "[TilingData] : reduceElts=%f", reduceEltsTemp);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L1LossGradTiling::CheckGradsIsScalar()
{
    auto gradsStorageShape = context_->GetInputShape(INPUT_GRADS_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradsStorageShape);
    const gert::Shape& inputGradsShape = EnsureNotScalar(gradsStorageShape->GetStorageShape());
    if (inputGradsShape.GetDimNum() == 1 && inputGradsShape.GetDim(0) == 1) {
        this->inputGradsIsScalar_ = static_cast<uint32_t>(ATTR_IS_TRUE);
        OP_LOGD(context_->GetNodeName(), "input grads is scalar");
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGD(context_->GetNodeName(), "input grads is tensor");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L1LossGradTiling::DoTiling()
{
    ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    if (this->inputGradsIsScalar_ == static_cast<uint32_t>(ATTR_IS_TRUE)) {
        if (this->outputDtype_ == ge::DT_FLOAT16) {
            BroadcastBaseTiling<L1LossGradScalarCast<half>::OpDag> brcBaseTiling(
                context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        } else if (this->outputDtype_ == ge::DT_BF16) {
            BroadcastBaseTiling<L1LossGradScalarCast<bfloat16_t>::OpDag> brcBaseTiling(
                context_, // bfloat16类型host没定义
                static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        } else {
            BroadcastBaseTiling<L1LossGradScalarCast<float>::OpDag> brcBaseTiling(
                context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        }
    } else {
        if (this->outputDtype_ == ge::DT_FLOAT16) {
            BroadcastBaseTiling<L1LossGradCast<half>::OpDag> brcBaseTiling(
                context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        } else if (this->outputDtype_ == ge::DT_BF16) {
            BroadcastBaseTiling<L1LossGradCast<bfloat16_t>::OpDag> brcBaseTiling(
                context_, // bfloat16类型host没定义
                static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        } else {
            BroadcastBaseTiling<L1LossGradCast<float>::OpDag> brcBaseTiling(
                context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
            brcBaseTiling.SetScalar(this->reduceElts_);
            baseTilingResult = brcBaseTiling.DoTiling();
            this->tilingKey_ = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode(), this->inputGradsIsScalar_);
        }
    }
    return baseTilingResult;
}

ge::graphStatus L1LossGradTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "L1LossGradTiling RunTiling enter.");
    OP_CHECK_IF(CheckShapeInfo() == ge::GRAPH_FAILED,
                OP_LOGE(context_->GetNodeName(), "check input and output shape failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckGradsIsScalar() == ge::GRAPH_FAILED,
                OP_LOGE(context_->GetNodeName(), "check inputGrads is scalar failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(CaluateReduceElts() == ge::GRAPH_FAILED,
                OP_LOGE(context_->GetNodeName(), "get CalculateReduceElts failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(DoTiling() == ge::GRAPH_FAILED, OP_LOGE(context_, "DoTiling failed"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus L1LossGradTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t L1LossGradTiling::GetTilingKey() const { return tilingKey_; }

ge::graphStatus L1LossGradTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus L1LossGradTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus L1LossGradTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

static ge::graphStatus TilingPrepareForL1LossGrad(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4L1LossGrad(gert::TilingContext* tilingContextGen)
{
    OP_LOGD(tilingContextGen->GetNodeName(), "Tiling4L1LossGrad rt2.0 is running.");
    auto compileInfo = static_cast<const L1LossGradCompileInfo*>(tilingContextGen->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContextGen, compileInfo);
    OP_LOGD(tilingContextGen, "Enter ascendc L1LossGradTiling");
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(tilingContextGen);
}
// register tiling interface of the L1LossGrad.
IMPL_OP_OPTILING(L1LossGrad).Tiling(Tiling4L1LossGrad).TilingParse<L1LossGradCompileInfo>(TilingPrepareForL1LossGrad);

REGISTER_OPS_TILING_TEMPLATE(L1LossGrad, L1LossGradTiling, COMMON_TILING_PRIORITY);
} // namespace optiling
