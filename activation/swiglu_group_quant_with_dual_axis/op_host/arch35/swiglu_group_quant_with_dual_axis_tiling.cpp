/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "swiglu_group_quant_with_dual_axis_tiling.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include "../swiglu_group_quant_with_dual_axis_contract.h"
#include "../../../swiglu_group_quant/op_host/arch35/swiglu_group_quant_tiling.h"

namespace optiling {
namespace contract = ops::swiglu_group_quant_with_dual_axis;
namespace {
constexpr int64_t kMaxRank = 8;
constexpr int64_t kDualRows = 64;
constexpr int64_t kTileCols = 128;
constexpr int64_t kGroupChunk = 256;
constexpr int64_t kUbGuardBytes = 8192;

int64_t Align32(int64_t bytes) { return (bytes + 31) / 32 * 32; }

bool CheckedMul(int64_t lhs, int64_t rhs, int64_t& out)
{
    if (lhs <= 0 || rhs <= 0 || lhs > std::numeric_limits<int64_t>::max() / rhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

bool ShapeIs(const gert::Shape& shape, std::initializer_list<int64_t> dims)
{
    if (shape.GetDimNum() != dims.size()) {
        return false;
    }
    size_t i = 0;
    for (int64_t dim : dims) {
        if (shape.GetDim(i++) != dim) {
            return false;
        }
    }
    return true;
}
} // namespace

ge::graphStatus SwigluGroupQuantWithDualAxisTiling::ReadPlatform()
{
    OP_CHECK_IF(SwigluGroupQuantTiling::GetPlatformInfoCommon(context_, coreCount_, ubSize_) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "failed to query AIV/UB platform data"), return ge::GRAPH_FAILED);
    if (context_->GetPlatformInfo() != nullptr) {
        auto platform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        workspaceSize_ = platform.GetLibApiWorkSpaceSize();
    }
    OP_CHECK_IF(coreCount_ == 0 || ubSize_ == 0,
                OP_LOGE(context_->GetNodeName(), "platform returned zero AIV cores or UB size"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantWithDualAxisTiling::ReadContract()
{
    const auto* xDesc = context_->GetInputDesc(contract::X);
    const auto* xShapeInfo = context_->GetInputShape(contract::X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapeInfo);
    inputType_ = xDesc->GetDataType();
    OP_CHECK_IF(inputType_ != ge::DT_FLOAT16 && inputType_ != ge::DT_BF16,
                OP_LOGE(context_->GetNodeName(), "x must be FLOAT16 or BF16"), return ge::GRAPH_FAILED);

    const auto& xShape = xShapeInfo->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    OP_CHECK_IF(rank < 1 || rank > kMaxRank, OP_LOGE(context_->GetNodeName(), "x rank must be in [1, %ld]", kMaxRank),
                return ge::GRAPH_FAILED);

    const auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const int64_t* dstType = attrs->GetAttrPointer<int64_t>(contract::DST_TYPE);
    const int64_t* quantMode = attrs->GetAttrPointer<int64_t>(contract::QUANT_MODE);
    const int64_t* blockSize = attrs->GetAttrPointer<int64_t>(contract::BLOCK_SIZE);
    const bool* roundScale = attrs->GetAttrPointer<bool>(contract::ROUND_SCALE);
    const float* clamp = attrs->GetAttrPointer<float>(contract::CLAMP_LIMIT);
    const float* dstTypeMax = attrs->GetAttrPointer<float>(contract::DST_TYPE_MAX);
    const bool* outputOrigin = attrs->GetAttrPointer<bool>(contract::OUTPUT_ORIGIN);
    const int64_t* dim = attrs->GetAttrPointer<int64_t>(contract::DIM);
    const float* alpha = attrs->GetAttrPointer<float>(contract::ALPHA);
    const float* bias = attrs->GetAttrPointer<float>(contract::BIAS);
    const bool* interleaved = attrs->GetAttrPointer<bool>(contract::INTERLEAVED);

    OP_CHECK_IF(dstType != nullptr && *dstType != contract::kDstTypeE4M3Fn,
                OP_LOGE(context_->GetNodeName(), "dst_type must be 36 (FLOAT8_E4M3FN)"), return ge::GRAPH_FAILED);
    mode_ = quantMode == nullptr ? contract::kDualAxisMode : *quantMode;
    OP_CHECK_IF(mode_ != contract::kDualAxisMode,
                OP_LOGE(context_->GetNodeName(), "quant_mode must be 5"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(blockSize != nullptr && *blockSize != 0 && *blockSize != contract::kMxBlockSize,
                OP_LOGE(context_->GetNodeName(), "block_size must be 0 or 32"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(roundScale != nullptr && !*roundScale, OP_LOGE(context_->GetNodeName(), "round_scale must be true"),
                return ge::GRAPH_FAILED);
    if (outputOrigin != nullptr && *outputOrigin) {
        flags_ |= V2_OUTPUT_ORIGIN;
    }
    OP_CHECK_IF(dstTypeMax != nullptr && !std::isfinite(*dstTypeMax),
                OP_LOGE(context_->GetNodeName(), "dst_type_max must be finite"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(dim != nullptr && *dim != -1,
                OP_LOGE(context_->GetNodeName(), "only dim=-1 is supported"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(interleaved != nullptr && *interleaved,
                OP_LOGE(context_->GetNodeName(), "interleaved=true is not supported"), return ge::GRAPH_FAILED);
    alpha_ = alpha == nullptr ? 1.702f : *alpha;
    bias_ = bias == nullptr ? 1.0f : *bias;
    clampLimit_ = clamp == nullptr ? -1.0f : *clamp;
    OP_CHECK_IF(!std::isfinite(alpha_) || alpha_ <= 0.0f || !std::isfinite(bias_) || !std::isfinite(clampLimit_) ||
                    (clampLimit_ != -1.0f && clampLimit_ <= 0.0f),
                OP_LOGE(context_->GetNodeName(), "alpha/bias/clamp_limit attributes are invalid"),
                return ge::GRAPH_FAILED);
    if (clampLimit_ != -1.0f) {
        flags_ |= V2_HAS_CLAMP;
    }
    t_ = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t extent = xShape.GetDim(i);
        OP_CHECK_IF(extent <= 0, OP_LOGE(context_->GetNodeName(), "x dimensions must be positive"),
                    return ge::GRAPH_FAILED);
        if (i + 1 < rank) {
            int64_t product = 0;
            OP_CHECK_IF(!CheckedMul(t_, extent, product),
                        OP_LOGE(context_->GetNodeName(), "canonical shape exceeds int64"), return ge::GRAPH_FAILED);
            t_ = product;
        }
    }
    const int64_t lastDim = xShape.GetDim(rank - 1);
    OP_CHECK_IF((lastDim & 1) != 0,
                OP_LOGE(context_->GetNodeName(), "x split dimension must be even"), return ge::GRAPH_FAILED);
    h_ = lastDim / 2;

    const auto* weightDesc = context_->GetOptionalInputDesc(contract::WEIGHT);
    if (weightDesc != nullptr) {
        weightType_ = weightDesc->GetDataType();
        OP_CHECK_IF(weightType_ != ge::DT_FLOAT16 && weightType_ != ge::DT_BF16 && weightType_ != ge::DT_FLOAT,
                    OP_LOGE(context_->GetNodeName(), "weight must be FLOAT16, BF16 or FLOAT32"),
                    return ge::GRAPH_FAILED);
        const auto* weightShape = context_->GetOptionalInputShape(contract::WEIGHT);
        OP_CHECK_NULL_WITH_CONTEXT(context_, weightShape);
        OP_CHECK_IF(weightShape->GetStorageShape().GetShapeSize() != t_,
                    OP_LOGE(context_->GetNodeName(), "weight element count must equal T"), return ge::GRAPH_FAILED);
        flags_ |= V2_HAS_WEIGHT;
    }
    OP_CHECK_IF(context_->GetOptionalInputDesc(contract::SCALE) != nullptr,
                OP_LOGE(context_->GetNodeName(), "scale must be absent for V2 MX modes"), return ge::GRAPH_FAILED);

    const auto* groupDesc = context_->GetOptionalInputDesc(contract::GROUP_INDEX);
    if (groupDesc != nullptr) {
        OP_CHECK_IF(groupDesc->GetDataType() != ge::DT_INT64,
                    OP_LOGE(context_->GetNodeName(), "group_index must be INT64"), return ge::GRAPH_FAILED);
        const auto* groupShape = context_->GetOptionalInputShape(contract::GROUP_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context_, groupShape);
        const auto& storage = groupShape->GetStorageShape();
        OP_CHECK_IF(storage.GetDimNum() != 1 || storage.GetDim(0) <= 0,
                    OP_LOGE(context_->GetNodeName(), "group_index must be a non-empty vector"),
                    return ge::GRAPH_FAILED);
        groupCount_ = storage.GetDim(0);
        flags_ |= V2_HAS_GROUP;
    }
    OP_CHECK_IF(weightDesc != nullptr && groupDesc == nullptr,
                OP_LOGE(context_->GetNodeName(), "weight is only supported when group_index is provided"),
                return ge::GRAPH_FAILED);

    const auto* y1Shape = context_->GetOutputShape(contract::Y1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y1Shape);
    const auto& y1Storage = y1Shape->GetStorageShape();
    OP_CHECK_IF(y1Storage.GetDimNum() != 2 || y1Storage.GetDim(0) != t_ || y1Storage.GetDim(1) != h_,
                OP_LOGE(context_->GetNodeName(), "y1 must have shape [T,H]"), return ge::GRAPH_FAILED);
    // group_index only partitions route 2. SwiGLU and route 1 always consume all T rows.
    keep_ = t_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantWithDualAxisTiling::ValidateOutputs() const
{
    const ge::DataType expectedY = ge::DT_FLOAT8_E4M3FN;
    const ge::DataType expectedScale = ge::DT_FLOAT8_E8M0;
    const auto* y1Desc = context_->GetOutputDesc(contract::Y1);
    const auto* scale1Desc = context_->GetOutputDesc(contract::MX_SCALE1);
    const auto* y2Desc = context_->GetOutputDesc(contract::Y2);
    const auto* scale2Desc = context_->GetOutputDesc(contract::MX_SCALE2);
    const auto* originDesc = context_->GetOutputDesc(contract::Y_ORIGIN);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y1Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale1Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, y2Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scale2Desc);
    const bool outputOrigin = (flags_ & V2_OUTPUT_ORIGIN) != 0;
    OP_CHECK_IF(outputOrigin && originDesc == nullptr,
                OP_LOGE(context_->GetNodeName(), "y_origin is required when output_origin=true"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(y1Desc->GetDataType() != expectedY || scale1Desc->GetDataType() != expectedScale ||
                    y2Desc->GetDataType() != expectedY || scale2Desc->GetDataType() != expectedScale ||
                    (originDesc != nullptr && originDesc->GetDataType() != inputType_),
                OP_LOGE(context_->GetNodeName(), "V2 output dtypes do not match the five-output contract"),
                return ge::GRAPH_FAILED);

    const auto& s1 = context_->GetOutputShape(contract::MX_SCALE1)->GetStorageShape();
    const auto& y2 = context_->GetOutputShape(contract::Y2)->GetStorageShape();
    const auto& s2 = context_->GetOutputShape(contract::MX_SCALE2)->GetStorageShape();
    const auto* originShape = context_->GetOutputShape(contract::Y_ORIGIN);
    OP_CHECK_IF(!ShapeIs(s1, {keep_, (h_ + 63) / 64, 2}),
                OP_LOGE(context_->GetNodeName(), "mx_scale1 shape is invalid"), return ge::GRAPH_FAILED);
    if (originShape != nullptr) {
        const auto& origin = originShape->GetStorageShape();
        OP_CHECK_IF(!ShapeIs(origin, outputOrigin ? std::initializer_list<int64_t>{keep_, h_} :
                                                  std::initializer_list<int64_t>{0}),
                    OP_LOGE(context_->GetNodeName(), "y_origin shape does not match output_origin"),
                    return ge::GRAPH_FAILED);
    }
    const int64_t scale2Rows = (flags_ & V2_HAS_GROUP) != 0 ? keep_ / 64 + groupCount_ :
                                                                   (keep_ + 63) / 64;
    OP_CHECK_IF(!ShapeIs(y2, {keep_, h_}) || !ShapeIs(s2, {scale2Rows, h_, 2}),
                OP_LOGE(context_->GetNodeName(), "mode 5 y2 or mx_scale2 shape is invalid"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantWithDualAxisTiling::BuildPlan()
{
    // V2 numerical helpers intentionally run a full vector tile. Tail lanes are
    // zero padded and only valid columns are copied out.
    dFactor_ = kTileCols;
    usedCoreCount_ = static_cast<int64_t>(coreCount_);
    rowOfFormerBlock_ = keep_;
    rowOfTailBlock_ = keep_;
    rowFactor_ = kDualRows;

    const int64_t inputBytes = 4 * rowFactor_ * dFactor_ * 2;
    const int64_t uBytes = Align32(rowFactor_ * dFactor_ * 4);
    const int64_t yBytes = 2 * Align32(rowFactor_ * dFactor_);
    const int64_t scale1Unit = ((rowFactor_ * ((dFactor_ + 31) / 32 + 1) + 63) / 64) * 256;
    const int64_t scale1Bytes = scale1Unit;
    const int64_t inv1Bytes = Align32(rowFactor_ * Align32(((dFactor_ + 7) / 8) * 4));
    const int64_t scale2Bytes = Align32(2 * dFactor_);
    const int64_t inv2Bytes = 0;
    const int64_t originBytes = (flags_ & V2_OUTPUT_ORIGIN) == 0 ? 0 : Align32(rowFactor_ * dFactor_ * 2);
    // Weight stays in its declared dtype in UB and is widened in vector registers.
    const int64_t weightBytes = (flags_ & V2_HAS_WEIGHT) == 0 ?
                                    0 :
                                    Align32(rowFactor_ * 4);
    plannedBytes_ = inputBytes + uBytes + yBytes + scale1Bytes + inv1Bytes + scale2Bytes +
                    inv2Bytes + originBytes + weightBytes + kUbGuardBytes;
    OP_CHECK_IF(plannedBytes_ > static_cast<int64_t>(ubSize_),
                OP_LOGE(context_->GetNodeName(), "V2 UB plan %ld exceeds available %lu", plannedBytes_, ubSize_),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void SwigluGroupQuantWithDualAxisTiling::FillTilingData()
{
    data_.set_version(2);
    data_.set_quantMode(mode_);
    data_.set_inputType(inputType_ == ge::DT_FLOAT16 ? 0 : 1);
    data_.set_weightType(weightType_ == ge::DT_FLOAT16 ? 0 : (weightType_ == ge::DT_BF16 ? 1 : 2));
    data_.set_flags(flags_);
    data_.set_t(t_);
    data_.set_h(h_);
    data_.set_keep(keep_);
    data_.set_groupCount(groupCount_);
    data_.set_alpha(alpha_);
    data_.set_bias(bias_);
    data_.set_clampLimit(clampLimit_);
    data_.set_scale1RowBytes(2 * ((h_ + 63) / 64));
    data_.set_scale2PairRows((flags_ & V2_HAS_GROUP) != 0 ? keep_ / 64 + groupCount_ : (keep_ + 63) / 64);
    data_.set_rowOfFormerBlock(rowOfFormerBlock_);
    data_.set_rowOfTailBlock(rowOfTailBlock_);
    data_.set_rowLoopOfFormerBlock((rowOfFormerBlock_ + rowFactor_ - 1) / rowFactor_);
    data_.set_rowLoopOfTailBlock((rowOfTailBlock_ + rowFactor_ - 1) / rowFactor_);
    data_.set_rowFactor(rowFactor_);
    data_.set_tailRowFactorOfFormerBlock(rowOfFormerBlock_ % rowFactor_ == 0 ? rowFactor_ :
                                                                               rowOfFormerBlock_ % rowFactor_);
    data_.set_tailRowFactorOfTailBlock(rowOfTailBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfTailBlock_ % rowFactor_);
    data_.set_dLoop((h_ + dFactor_ - 1) / dFactor_);
    data_.set_dFactor(dFactor_);
    data_.set_tailDFactor(h_ % dFactor_ == 0 ? dFactor_ : h_ % dFactor_);
    data_.set_usedCoreCount(usedCoreCount_);
    data_.set_tileRows(kDualRows);
    data_.set_tileCols(dFactor_);
    data_.set_groupChunkSize(kGroupChunk);
    data_.set_ubUserBytes(ubSize_);
    data_.set_ubPlannedBytes(plannedBytes_);
}

ge::graphStatus SwigluGroupQuantWithDualAxisTiling::Commit()
{
    FillTilingData();
    context_->SetTilingKey(mode_);
    context_->SetBlockDim(usedCoreCount_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    data_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(data_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantWithDualAxisTiling::DoOpTiling()
{
    OP_CHECK_IF(context_ == nullptr, OP_LOGE("SwigluGroupQuantWithDualAxis", "tiling context is null"), return ge::GRAPH_FAILED);
    if (ReadPlatform() != ge::GRAPH_SUCCESS || ReadContract() != ge::GRAPH_SUCCESS ||
        ValidateOutputs() != ge::GRAPH_SUCCESS || BuildPlan() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return Commit();
}

ge::graphStatus TilingForSwigluGroupQuantWithDualAxis(gert::TilingContext* context)
{
    SwigluGroupQuantWithDualAxisTiling tiling(context);
    return tiling.DoOpTiling();
}

ge::graphStatus TilingPrepareForSwigluGroupQuantWithDualAxis(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SwigluGroupQuantWithDualAxis)
    .Tiling(TilingForSwigluGroupQuantWithDualAxis)
    .TilingParse<SwigluGroupQuantCompileInfo>(TilingPrepareForSwigluGroupQuantWithDualAxis);
} // namespace optiling
