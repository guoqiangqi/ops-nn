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
 * \file lamb_next_right_tiling_arch35.cpp
 * \brief lamb_next_right_tiling_arch35 source file
 */

#include "lamb_next_right_tiling_arch35.h"
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "../../op_kernel/arch35/lamb_next_right_dag.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

using namespace AscendC;
using namespace ge;

namespace optiling {

constexpr static uint64_t LAMB_NEXT_RIGHT_TILING_PRIORITY = 0;
constexpr static int32_t INPUT_NUM = 6;
constexpr static int32_t OUTPUT_NUM = 2;

// Tiling receives concrete shapes. Keep this check local: the shared infer-shape
// helper is linked into the proto library, not the independently loaded tiling library.
static bool MergeInputShape(const gert::Shape& lhs, const gert::Shape& rhs, gert::Shape& result)
{
    const size_t rank = std::max(lhs.GetDimNum(), rhs.GetDimNum());
    result.SetDimNum(rank);
    for (size_t axis = 0; axis < rank; ++axis) {
        const int64_t lhsDim = axis < rank - lhs.GetDimNum() ? 1 : lhs.GetDim(axis - (rank - lhs.GetDimNum()));
        const int64_t rhsDim = axis < rank - rhs.GetDimNum() ? 1 : rhs.GetDim(axis - (rank - rhs.GetDimNum()));
        if (lhsDim < 0 || rhsDim < 0 || (lhsDim != rhsDim && lhsDim != 1 && rhsDim != 1)) {
            return false;
        }
        // In particular, broadcasting 0 with 1 produces 0, not max(0, 1).
        result.SetDim(axis, lhsDim == 1 ? rhsDim : lhsDim);
    }
    return true;
}

static ge::graphStatus TilingPrepareForLambNextRight(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<LambNextRightCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LambNextRightTiling::GetShapeAttrsInfo()
{
    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();
    static const char* kInputNames[] = {"input_square", "input_mul2", "mul2_x", "mul3_x", "truediv1_recip", "add2_y"};
    static const char* kOutputNames[] = {"y1", "y2"};
    for (int32_t inputIdx = 1; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = context_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);

        auto curDtype = inputDesc->GetDataType();
        if (curDtype != input0DType) {
            std::string paramNames = std::string(kInputNames[inputIdx]) + " and input0";
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                context_->GetNodeName(), paramNames.c_str(),
                (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(input0DType)).c_str(),
                "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }
    for (int32_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        auto outputDesc = context_->GetOutputDesc(outputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);

        auto curDtype = outputDesc->GetDataType();
        if (curDtype != input0DType) {
            std::string paramNames = std::string(kOutputNames[outputIdx]) + " and input0";
            std::string incorrectDtypes = Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(input0DType);
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), paramNames.c_str(), incorrectDtypes.c_str(),
                                                   "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }

    // Validate against the broadcast of inputs only, before the public tiling
    // uses y1 as its reference shape. Both outputs must match this result.
    gert::Shape broadcastShape;
    for (int32_t inputIdx = 0; inputIdx < INPUT_NUM; inputIdx++) {
        const auto* inputShape = context_->GetInputShape(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);
        gert::Shape mergedShape;
        const auto& storageShape = inputShape->GetStorageShape();
        if (!MergeInputShape(broadcastShape, storageShape, mergedShape)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                context_->GetNodeName(), kInputNames[inputIdx], Ops::Base::ToString(storageShape).c_str(),
                ("Cannot broadcast with preceding inputs " + Ops::Base::ToString(broadcastShape)).c_str());
            return ge::GRAPH_FAILED;
        }
        broadcastShape = mergedShape;
    }
    // Match the scalar normalization used by BroadcastBaseTiling and InferShape.
    const auto& expectedShape = Ops::Base::EnsureNotScalar(broadcastShape);
    for (int32_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        const auto* outputShape = context_->GetOutputShape(outputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
        const auto& actualShape = outputShape->GetStorageShape();
        if (actualShape != expectedShape) {
            OP_LOGE_FOR_INVALID_SHAPE(context_->GetNodeName(), kOutputNames[outputIdx],
                                      Ops::Base::ToString(actualShape).c_str(),
                                      Ops::Base::ToString(expectedShape).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

bool LambNextRightTiling::IsCapable() { return true; }

template <typename T>
static ge::graphStatus SetEmptyTiling(gert::TilingContext* context)
{
    using OpDag = typename LambNextRightOp::LambNextRightCompute<T, float>::OpDag;
    auto* tilingData = context->GetTilingData<BroadcastBaseTilingData<OpDag>>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    *tilingData = {};
    tilingData->scheMode = 1;
    tilingData->blockNum = 1;
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    context->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LambNextRightTiling::DoOpTiling()
{
    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();
    if (input0DType != ge::DT_FLOAT16 && input0DType != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "input_square", Ops::Base::ToString(input0DType).c_str(),
                                  "fp16 or fp32");
        return ge::GRAPH_FAILED;
    }
    // Shape validation has already checked both outputs against all six inputs.
    // Scan dimensions instead of multiplying them, so a later zero cannot be
    // hidden by overflow in the product of preceding dimensions.
    const auto* outputShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    const auto& shape = outputShape->GetStorageShape();
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) == 0) {
            tilingKey = GET_TPL_TILING_KEY(1);
            return input0DType == ge::DT_FLOAT16 ? SetEmptyTiling<half>(context_) : SetEmptyTiling<float>(context_);
        }
    }
    if (input0DType == ge::DT_FLOAT16) {
        BroadcastBaseTiling<LambNextRightOp::LambNextRightCompute<half, float>::OpDag> brcBaseTiling(
            context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else if (input0DType == ge::DT_FLOAT) {
        BroadcastBaseTiling<LambNextRightOp::LambNextRightCompute<float, float>::OpDag> brcBaseTiling(
            context_, static_cast<uint32_t>(BROADCAST_KERNEL_TYPE::KERNEL_TYPE_NDDMA));
        OP_CHECK_IF(brcBaseTiling.DoTiling() == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "Do tiling failed. Please check the detailed log."),
                    return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LambNextRightTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t LambNextRightTiling::GetTilingKey() const { return tilingKey; }

ge::graphStatus LambNextRightTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus LambNextRightTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus LambNextRightTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

static ge::graphStatus TilingForLambNextRight(gert::TilingContext* context)
{
    OP_LOGD("LambNextRightTiling", "Enter TilingForLambNextRight");
    if (context == nullptr) {
        OP_LOGE("LambNextRightTiling", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = static_cast<const LambNextRightCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    OP_LOGD(context, "Enter ascendc LambNextRightTiling");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

IMPL_OP_OPTILING(LambNextRight)
    .Tiling(TilingForLambNextRight)
    .TilingParse<LambNextRightCompileInfo>(TilingPrepareForLambNextRight);

REGISTER_OPS_TILING_TEMPLATE(LambNextRight, LambNextRightTiling, LAMB_NEXT_RIGHT_TILING_PRIORITY);
} // namespace optiling
