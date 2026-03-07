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
 * \file quant_batch_matmul_v4_pergroup_950pr_tiling.cpp
 * \brief
 */

#include "quant_batch_matmul_v4_pergroup_950pr_tiling.h"

#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "matmul/common/op_host/op_tiling/debug_tiling.h"
#include "platform/platform_infos_def.h"

namespace optiling {

namespace {
constexpr uint64_t GROUP_MKN_BIT_SIZE = 0xFFFF;
constexpr int ALIGN1024 = 1024;
constexpr int ALIGN256 = 256;
constexpr int64_t GROUP_SIZE_K = 256;
} // namespace

ge::graphStatus QuantBatchMatmulV4Pergroup950PrTiling::CheckContext()
{
    auto x1Shape = context_->GetInputShape(X1_IDX);
    auto x1Desc = context_->GetInputDesc(X1_IDX);
    auto x2Shape = context_->GetInputShape(X2_IDX);
    auto x2Desc = context_->GetInputDesc(X2_IDX);
    auto outputShape = context_->GetOutputShape(Y_OUTPUT_IDX);
    auto outputDesc = context_->GetOutputDesc(Y_OUTPUT_IDX);
    auto attrs = context_->GetAttrs();

    OP_TILING_CHECK(
        attrs == nullptr, VECTOR_INNER_ERR_REPORT_TILIING(inputParams_.opName, "Function context_.GetAttrs() failed!"),
        return ge::GRAPH_FAILED);

    OPS_CHECK_NULL_WITH_CONTEXT(context_, x1Shape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x1Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x2Shape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x2Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData()->GetData());
    OP_TILING_CHECK(
        context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
        CUBE_INNER_ERR_REPORT(
            inputParams_.opName, "context tiling data capacity %zu < actual tiling data size %zu.",
            context_->GetRawTilingData()->GetCapacity(), tilingDataSize_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4Pergroup950PrTiling::GetShapeAttrsInfo()
{
    tilingDataSize_ = sizeof(QuantBatchMatmulV3TilingData);
    if (context_ == nullptr) {
        return ge::GRAPH_FAILED;
    }

    inputParams_.opName = context_->GetNodeName();
    OPS_LOG_D(inputParams_.opName, "TilingContext: %s", Ops::NN::DebugTilingContext(context_).c_str());

    if (CheckContext() != ge::GRAPH_SUCCESS) {
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "Invalid context.");
        return ge::GRAPH_FAILED;
    }

    auto x1ScaleShape = context_->GetOptionalInputShape(X1_SCALE_IDX);
    auto x1ScaleDesc = context_->GetOptionalInputDesc(X1_SCALE_IDX);
    auto x2ScaleShape = context_->GetOptionalInputShape(X2_SCALE_IDX);
    auto x2ScaleDesc = context_->GetOptionalInputDesc(X2_SCALE_IDX);
    auto x2OffsetShape = context_->GetOptionalInputShape(X2_OFFSET_IDX);
    auto x2OffsetDesc = context_->GetOptionalInputDesc(X2_OFFSET_IDX);
    if (x1ScaleShape == nullptr || x1ScaleDesc == nullptr || x2ScaleShape == nullptr || x2ScaleDesc == nullptr ||
        x2OffsetShape == nullptr || x2OffsetDesc == nullptr) {
        OP_LOGD(inputParams_.opName, "x1Scale/x2Scale/x2Offset is nullptr, skip this tiling template.");
        return ge::GRAPH_PARAM_INVALID;
    }

    if (!AnalyzeAttrs() || !AnalyzeDtype() || !AnalyzeInputs()) {
        OP_LOGD(inputParams_.opName, "Fail to analyze context info.");
        return ge::GRAPH_PARAM_INVALID;
    }

    return ge::GRAPH_SUCCESS;
}

bool QuantBatchMatmulV4Pergroup950PrTiling::IsCapable()
{
    // 仅 950PR 生效；其它芯片回退到原有 pergroup 实现
    auto *platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    if (ascendcPlatform.GetCurNpuArch() != NpuArch::DAV_3510) {
        return false;
    }
    if (!CheckPergroupAttrs()) {
        return false;
    }
    if (!CheckPergroupDtype()) {
        return false;
    }
    if (!CheckPergroupShape()) {
        return false;
    }
    return true;
}

bool QuantBatchMatmulV4Pergroup950PrTiling::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    auto transposeX1 = attrs->GetAttrPointer<bool>(TRANSPOSE_X1_IDX);
    auto transposeX2 = attrs->GetAttrPointer<bool>(TRANSPOSE_X2_IDX);
    const int64_t* groupSizePtr = attrs->GetAttrPointer<int64_t>(GROUP_SIZE_IDX);

    inputParams_.groupSize = groupSizePtr != nullptr ? static_cast<uint64_t>(*groupSizePtr) : 0UL;
    inputParams_.groupSizeK = inputParams_.groupSize & GROUP_MKN_BIT_SIZE;
    inputParams_.groupSizeN = (inputParams_.groupSize >> 16U) & GROUP_MKN_BIT_SIZE;
    inputParams_.groupSizeM = (inputParams_.groupSize >> 32U) & GROUP_MKN_BIT_SIZE;
    inputParams_.transA = transposeX1 != nullptr && *transposeX1;
    inputParams_.transB = transposeX2 != nullptr && *transposeX2;
    return true;
}

bool QuantBatchMatmulV4Pergroup950PrTiling::AnalyzeDtype()
{
    inputParams_.aDtype = context_->GetInputDesc(X1_IDX)->GetDataType();
    inputParams_.bDtype = context_->GetInputDesc(X2_IDX)->GetDataType();

    auto x1ScaleDesc = context_->GetOptionalInputDesc(X1_SCALE_IDX);
    auto x2ScaleDesc = context_->GetOptionalInputDesc(X2_SCALE_IDX);
    auto x2OffsetDesc = context_->GetOptionalInputDesc(X2_OFFSET_IDX);

    inputParams_.perTokenScaleDtype = x1ScaleDesc != nullptr ? x1ScaleDesc->GetDataType() : ge::DT_UNDEFINED;
    inputParams_.scaleDtype = x2ScaleDesc != nullptr ? x2ScaleDesc->GetDataType() : ge::DT_UNDEFINED;
    inputParamsPergroup_.x2OffsetDtype = x2OffsetDesc != nullptr ? x2OffsetDesc->GetDataType() : ge::DT_UNDEFINED;
    inputParams_.cDtype = context_->GetOutputDesc(Y_OUTPUT_IDX)->GetDataType();
    return true;
}

bool QuantBatchMatmulV4Pergroup950PrTiling::AnalyzeInputs()
{
    auto x1Shape = GetShape(X1_IDX);
    auto x2Shape = GetShape(X2_IDX);

    if (x1Shape.GetDimNum() != 2 || x2Shape.GetDimNum() != 2) {
        OP_LOGD(inputParams_.opName, "Input dims of x1/x2 should be 2 for this pergroup template.");
        return false;
    }

    auto x1Inner = x1Shape.GetDim(1);
    auto x1Outer = x1Shape.GetDim(0);
    auto x2Inner = x2Shape.GetDim(1);
    auto x2Outer = x2Shape.GetDim(0);

    inputParams_.mSize = static_cast<uint64_t>(inputParams_.transA ? x1Inner : x1Outer);
    inputParams_.kSize = static_cast<uint64_t>(inputParams_.transA ? x1Outer : x1Inner);
    inputParams_.nSize = static_cast<uint64_t>(inputParams_.transB ? x2Outer : x2Inner);
    inputParams_.batchA = GetBatchSize(x1Shape);
    inputParams_.batchB = GetBatchSize(x2Shape);

    auto biasShapePtr = GetBiasShape(BIAS_IDX);
    inputParams_.hasBias = (biasShapePtr != nullptr);
    inputParamsPergroup_.antiQuantType = QuantBatchMatmulV4QuantType::PER_GROUP;

    AnalyzeBatchInfo(context_->GetInputShape(0)->GetOriginShape(), context_->GetInputShape(1)->GetOriginShape());
    (void)InferOutBatchDim(x1Shape, x2Shape);
    return true;
}

bool QuantBatchMatmulV4Pergroup950PrTiling::CheckPergroupAttrs() const
{
    auto attrs = context_->GetAttrs();
    const int64_t* groupSizePtr = attrs->GetAttrPointer<int64_t>(GROUP_SIZE_IDX);
    if (groupSizePtr == nullptr) {
        OP_LOGD(inputParams_.opName, "Group size can not be nullptr.");
        return false;
    }
    if (inputParams_.groupSizeK != GROUP_SIZE_K) {
        OP_LOGD(
            inputParams_.opName, "Group size only support group k 256 on the A4W4 scenario, actual group size is [%lu]",
            inputParams_.groupSize);
        return false;
    }
    return true;
}

bool QuantBatchMatmulV4Pergroup950PrTiling::CheckPergroupDtype() const
{
    if (inputParams_.aDtype != ge::DT_INT4) {
        OP_LOGD(
            inputParams_.opName, "Input dtype of x1 should be int4, actual dtype is %s",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str());
        return false;
    }
    if (inputParams_.bDtype != ge::DT_INT4) {
        OP_LOGD(
            inputParams_.opName, "Input dtype of x2 should be int4, actual dtype is %s",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str());
        return false;
    }
    if (inputParams_.perTokenScaleDtype != ge::DT_FLOAT) {
        OP_LOGD(
            inputParams_.opName, "Input dtype of x1Scale should be float32, actual dtype is %s",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.perTokenScaleDtype).c_str());
        return false;
    }
    if (inputParams_.scaleDtype != ge::DT_FLOAT) {
        OP_LOGD(
            inputParams_.opName, "Input dtype of x2Scale should be float32, actual dtype is %s",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str());
        return false;
    }
    if (!(inputParams_.cDtype == ge::DT_FLOAT16 || inputParams_.cDtype == ge::DT_BF16)) {
        OP_LOGD(
            inputParams_.opName, "Output dtype should be float16 or bfloat16, actual dtype is %s",
            ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str());
        return false;
    }
    if (inputParamsPergroup_.x2OffsetDtype != ge::DT_FLOAT16) {
        OP_LOGD(
            inputParams_.opName, "Input dtype of x2Offset should be float16, actual dtype is %s",
            ge::TypeUtils::DataTypeToSerialString(inputParamsPergroup_.x2OffsetDtype).c_str());
        return false;
    }
    return true;
}

bool QuantBatchMatmulV4Pergroup950PrTiling::CheckPergroupShape()
{
    if (inputParams_.hasBias) {
        OP_LOGD(inputParams_.opName, "Bias should be null right now.");
        return false;
    }

    if (inputParams_.kSize % ALIGN1024 != 0) {
        OP_LOGD(inputParams_.opName, "k should align with 1024.");
        return false;
    }
    if (inputParams_.nSize % ALIGN256 != 0) {
        OP_LOGD(inputParams_.opName, "n should align with 256.");
        return false;
    }

    auto x1Shape = GetShape(X1_IDX);
    auto x2Shape = GetShape(X2_IDX);
    auto x1ScaleShape = GetOptionShape(X1_SCALE_IDX);
    auto x2ScaleShape = GetOptionShape(X2_SCALE_IDX);
    auto x2OffsetShape = GetOptionShape(X2_OFFSET_IDX);

    if (x1Shape.GetDimNum() != 2 || x2Shape.GetDimNum() != 2 || x1ScaleShape.GetDimNum() != 2 ||
        x2ScaleShape.GetDimNum() != 2 || x2OffsetShape.GetDimNum() != 2) {
        OP_LOGD(inputParams_.opName, "Input dims should all be 2 for this pergroup template.");
        return false;
    }

    if (!InferOutBatchDim(x1Shape, x2Shape)) {
        OP_LOGD(inputParams_.opName, "Batch dimension can not be broadcasted.");
        return false;
    }
    if (!CheckOutputShapeAvailable()) {
        OP_LOGD(inputParams_.opName, "Multiple of output shape dims should be in boundary of INT64_MAX.");
        return false;
    }

    int64_t m = static_cast<int64_t>(inputParams_.mSize);
    int64_t k = static_cast<int64_t>(inputParams_.kSize);
    int64_t n = static_cast<int64_t>(inputParams_.nSize);
    int64_t nkgroup = ops::CeilDiv(k, GROUP_SIZE_K);

    if (x1ScaleShape.GetDim(0) != m || x1ScaleShape.GetDim(1) != 1) {
        OP_LOGD(
            inputParams_.opName, "Input x1Scale shape should be [%ld, 1], but actual shape is [%ld, %ld]", m,
            x1ScaleShape.GetDim(0), x1ScaleShape.GetDim(1));
        return false;
    }
    if (x2ScaleShape.GetDim(0) != nkgroup || x2ScaleShape.GetDim(1) != n) {
        OP_LOGD(
            inputParams_.opName, "Input x2Scale shape should be [%ld, %ld], but actual shape is [%ld, %ld]", nkgroup, n,
            x2ScaleShape.GetDim(0), x2ScaleShape.GetDim(1));
        return false;
    }
    if (x2OffsetShape.GetDim(0) != nkgroup || x2OffsetShape.GetDim(1) != n) {
        OP_LOGD(
            inputParams_.opName, "Input x2Offset shape should be [%ld, %ld], but actual shape is [%ld, %ld]", nkgroup,
            n, x2OffsetShape.GetDim(0), x2OffsetShape.GetDim(1));
        return false;
    }

    auto x1Format = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetInputDesc(X1_IDX)->GetStorageFormat()));
    auto x2Format = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetInputDesc(X2_IDX)->GetStorageFormat()));
    auto x1ScaleFormat =
        static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetOptionalInputDesc(X1_SCALE_IDX)->GetStorageFormat()));
    auto x2ScaleFormat =
        static_cast<ge::Format>(ge::GetPrimaryFormat(context_->GetOptionalInputDesc(X2_SCALE_IDX)->GetStorageFormat()));
    auto x2OffsetFormat = static_cast<ge::Format>(
        ge::GetPrimaryFormat(context_->GetOptionalInputDesc(X2_OFFSET_IDX)->GetStorageFormat()));

    if (x1Format != ge::FORMAT_ND || x2Format != ge::FORMAT_ND || x1ScaleFormat != ge::FORMAT_ND ||
        x2ScaleFormat != ge::FORMAT_ND || x2OffsetFormat != ge::FORMAT_ND) {
        OP_LOGD(inputParams_.opName, "x1/x2/x1Scale/x2Scale/x2Offset format only support ND.");
        return false;
    }

    return true;
}

uint64_t QuantBatchMatmulV4Pergroup950PrTiling::GetTilingKey() const
{
    uint64_t trans = (static_cast<uint64_t>(inputParams_.transA) << 1) | static_cast<uint64_t>(inputParams_.transB);
    KernelTemplateType kernelType = KernelTemplateType::LUT_ASW;
    return GET_TPL_TILING_KEY(
        trans, static_cast<uint64_t>(QuantType::INT4_ASYMMETRICAL), static_cast<uint64_t>(false),
        static_cast<uint64_t>(false), static_cast<uint64_t>(kernelType));
}

ge::graphStatus QuantBatchMatmulV4Pergroup950PrTiling::GetWorkspaceSize()
{
    // 先复用原 pergroup workspace 计算，后续按 950PR 需求在此函数增量调整。
    workspaceSize_ = inputParams_.libApiWorkSpaceSize;
 	     if (isW4A4Int_) {
 	         uint64_t aInt8Size = inputParams_.mSize * inputParams_.kSize;
 	         uint64_t bInt8Size = inputParams_.kSize * inputParams_.nSize;
 	         uint64_t convertWorkspaceSize = ops::CeilAlign(aInt8Size, (uint64_t)BASIC_BLOCK_SIZE_128) + ops::CeilAlign(bInt8Size, (uint64_t)BASIC_BLOCK_SIZE_128);
 	         workspaceSize_ += convertWorkspaceSize;
 	     }
    return QuantBatchMatmulV3Tiling::GetWorkspaceSize();
}

}  // namespace optiling
