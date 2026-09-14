/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#include "swiglu_group_quant_v2_tiling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include "swiglu_group_quant_tiling.h"

namespace optiling {
namespace {
constexpr size_t kDstType = 0;
constexpr size_t kQuantMode = 1;
constexpr size_t kBlockSize = 2;
constexpr size_t kRoundScale = 3;
constexpr size_t kClampLimit = 4;
constexpr size_t kOutputOrigin = 6;
constexpr size_t kDim = 7;
constexpr size_t kAlpha = 8;
constexpr size_t kBias = 9;
constexpr size_t kInterleaved = 10;
constexpr int64_t kMxMode = 1;
constexpr int64_t kMxBlockSize = 32;
constexpr int64_t kTileCols = 256;
constexpr int64_t kUbGuardBytes = 8192;

int64_t Align32(int64_t value) { return (value + 31) / 32 * 32; }

bool IsSupportedDstType(int64_t type)
{
    return type == ge::DT_FLOAT8_E4M3FN || type == ge::DT_FLOAT8_E5M2 || type == ge::DT_FLOAT4_E2M1 ||
           type == ge::DT_FLOAT4_E1M2;
}

bool IsFp4(int64_t type) { return type == ge::DT_FLOAT4_E2M1 || type == ge::DT_FLOAT4_E1M2; }

bool CheckedMul(int64_t lhs, int64_t rhs, int64_t& out)
{
    if (lhs <= 0 || rhs <= 0 || lhs > std::numeric_limits<int64_t>::max() / rhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}
} // namespace

ge::graphStatus SwigluGroupQuantV2Tiling::ReadPlatform()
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

ge::graphStatus SwigluGroupQuantV2Tiling::ReadContract()
{
    const auto* xDesc = context_->GetInputDesc(0);
    const auto* xShapeInfo = context_->GetInputShape(0);
    const auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapeInfo);
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    inputType_ = xDesc->GetDataType();
    OP_CHECK_IF(inputType_ != ge::DT_FLOAT16 && inputType_ != ge::DT_BF16,
                OP_LOGE(context_->GetNodeName(), "V2 x must be FLOAT16 or BF16"), return ge::GRAPH_FAILED);

    const int64_t* dstType = attrs->GetAttrPointer<int64_t>(kDstType);
    const int64_t* quantMode = attrs->GetAttrPointer<int64_t>(kQuantMode);
    const int64_t* blockSize = attrs->GetAttrPointer<int64_t>(kBlockSize);
    const bool* roundScale = attrs->GetAttrPointer<bool>(kRoundScale);
    const float* clamp = attrs->GetAttrPointer<float>(kClampLimit);
    const bool* outputOrigin = attrs->GetAttrPointer<bool>(kOutputOrigin);
    const int64_t* dim = attrs->GetAttrPointer<int64_t>(kDim);
    const float* alpha = attrs->GetAttrPointer<float>(kAlpha);
    const float* bias = attrs->GetAttrPointer<float>(kBias);
    const bool* interleaved = attrs->GetAttrPointer<bool>(kInterleaved);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dim);
    OP_CHECK_NULL_WITH_CONTEXT(context_, alpha);
    OP_CHECK_NULL_WITH_CONTEXT(context_, bias);
    OP_CHECK_NULL_WITH_CONTEXT(context_, interleaved);
    OP_CHECK_IF(dstType == nullptr || !IsSupportedDstType(*dstType),
                OP_LOGE(context_->GetNodeName(), "V2 dst_type must be E4M3FN, E5M2, FP4_E2M1 or FP4_E1M2"),
                return ge::GRAPH_FAILED);
    dstType_ = static_cast<ge::DataType>(*dstType);
    OP_CHECK_IF(quantMode == nullptr || *quantMode != kMxMode,
                OP_LOGE(context_->GetNodeName(), "V2 quant_mode must be 1"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(blockSize != nullptr && *blockSize != 0 && *blockSize != kMxBlockSize,
                OP_LOGE(context_->GetNodeName(), "V2 block_size must be 0 or 32"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(roundScale == nullptr || !*roundScale,
                OP_LOGE(context_->GetNodeName(), "V2 round_scale must be true"), return ge::GRAPH_FAILED);
    if (outputOrigin != nullptr && *outputOrigin) {
        flags_ |= V2_OUTPUT_ORIGIN;
    }
    OP_CHECK_IF(*dim != -1, OP_LOGE(context_->GetNodeName(), "V2 only supports dim=-1"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(*interleaved, OP_LOGE(context_->GetNodeName(), "V2 interleaved=true is not supported"),
                return ge::GRAPH_FAILED);
    alpha_ = *alpha;
    bias_ = *bias;
    clampLimit_ = clamp == nullptr ? -1.0f : *clamp;
    OP_CHECK_IF(!std::isfinite(alpha_) || alpha_ <= 0.0f || !std::isfinite(bias_) || !std::isfinite(clampLimit_) ||
                    (clampLimit_ != -1.0f && clampLimit_ <= 0.0f),
                OP_LOGE(context_->GetNodeName(), "V2 alpha/bias/clamp_limit are invalid"),
                return ge::GRAPH_FAILED);
    if (clampLimit_ != -1.0f) {
        flags_ |= V2_HAS_CLAMP;
    }

    const auto& xShape = xShapeInfo->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    OP_CHECK_IF(rank < 1 || rank > 8, OP_LOGE(context_->GetNodeName(), "V2 x rank must be in [1,8]"),
                return ge::GRAPH_FAILED);
    t_ = 1;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t extent = xShape.GetDim(i);
        OP_CHECK_IF(extent <= 0, OP_LOGE(context_->GetNodeName(), "V2 x dimensions must be positive"),
                    return ge::GRAPH_FAILED);
        if (i + 1 < rank) {
            int64_t next = 0;
            OP_CHECK_IF(!CheckedMul(t_, extent, next), OP_LOGE(context_->GetNodeName(), "V2 shape exceeds int64"),
                        return ge::GRAPH_FAILED);
            t_ = next;
        }
    }
    const int64_t last = xShape.GetDim(rank - 1);
    OP_CHECK_IF((last & 1) != 0, OP_LOGE(context_->GetNodeName(), "V2 x last dimension must be even"),
                return ge::GRAPH_FAILED);
    h_ = last / 2;

    const auto* weightDesc = context_->GetOptionalInputDesc(1);
    if (weightDesc != nullptr) {
        weightType_ = weightDesc->GetDataType();
        OP_CHECK_IF(weightType_ != ge::DT_FLOAT16 && weightType_ != ge::DT_BF16 && weightType_ != ge::DT_FLOAT,
                    OP_LOGE(context_->GetNodeName(), "V2 weight must be FLOAT16, BF16 or FLOAT32"),
                    return ge::GRAPH_FAILED);
        const auto* weightShape = context_->GetOptionalInputShape(1);
        OP_CHECK_NULL_WITH_CONTEXT(context_, weightShape);
        OP_CHECK_IF(weightShape->GetStorageShape().GetShapeSize() != t_,
                    OP_LOGE(context_->GetNodeName(), "V2 weight must contain T elements"), return ge::GRAPH_FAILED);
        flags_ |= V2_HAS_WEIGHT;
    }
    OP_CHECK_IF(context_->GetOptionalInputDesc(3) != nullptr,
                OP_LOGE(context_->GetNodeName(), "V2 scale must be absent for mode 1"), return ge::GRAPH_FAILED);
    const auto* groupDesc = context_->GetOptionalInputDesc(2);
    if (groupDesc != nullptr) {
        OP_CHECK_IF(groupDesc->GetDataType() != ge::DT_INT64,
                    OP_LOGE(context_->GetNodeName(), "V2 group_index must be INT64"), return ge::GRAPH_FAILED);
        const auto* groupShape = context_->GetOptionalInputShape(2);
        OP_CHECK_NULL_WITH_CONTEXT(context_, groupShape);
        const auto& storage = groupShape->GetStorageShape();
        OP_CHECK_IF(storage.GetDimNum() != 1 || storage.GetDim(0) <= 0,
                    OP_LOGE(context_->GetNodeName(), "V2 group_index must be a non-empty vector"),
                    return ge::GRAPH_FAILED);
        groupCount_ = storage.GetDim(0);
        flags_ |= V2_HAS_GROUP;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantV2Tiling::ValidateOutputs() const
{
    const auto* yDesc = context_->GetOutputDesc(0);
    const auto* scaleDesc = context_->GetOutputDesc(1);
    const auto* originDesc = context_->GetOutputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, scaleDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, originDesc);
    OP_CHECK_IF(scaleDesc->GetDataType() != ge::DT_FLOAT8_E8M0 || originDesc->GetDataType() != inputType_,
                OP_LOGE(context_->GetNodeName(), "V2 output dtypes are invalid"), return ge::GRAPH_FAILED);
    const auto& y = context_->GetOutputShape(0)->GetStorageShape();
    const auto& scale = context_->GetOutputShape(1)->GetStorageShape();
    const auto& origin = context_->GetOutputShape(2)->GetStorageShape();
    // ACLNN's TensorWrapper exposes FP4 output shapes in logical elements even
    // though the backing torch.uint8 tensor is packed two values per byte.
    OP_CHECK_IF(y.GetShapeSize() != t_ * h_,
                OP_LOGE(context_->GetNodeName(), "V2 y shape is invalid"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(scale.GetShapeSize() != t_ * ((h_ + 63) / 64) * 2,
                OP_LOGE(context_->GetNodeName(), "V2 y_scale shape is invalid"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(origin.GetShapeSize() != ((flags_ & V2_OUTPUT_ORIGIN) != 0 ? t_ * h_ : 0),
                OP_LOGE(context_->GetNodeName(), "V2 y_origin shape does not match output_origin"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantV2Tiling::BuildPlan()
{
    dFactor_ = kTileCols;
    usedCoreCount_ = std::min<int64_t>(t_, static_cast<int64_t>(coreCount_));
    rowOfFormerBlock_ = (t_ + usedCoreCount_ - 1) / usedCoreCount_;
    usedCoreCount_ = (t_ + rowOfFormerBlock_ - 1) / rowOfFormerBlock_;
    rowOfTailBlock_ = t_ - (usedCoreCount_ - 1) * rowOfFormerBlock_;
    rowFactor_ = std::min<int64_t>(rowOfFormerBlock_, 64);
    // FP4 repacking scratch and optional origin queues do not fit a 64-row tile.
    if (IsFp4(dstType_) || (flags_ & V2_OUTPUT_ORIGIN) != 0) {
        rowFactor_ = std::min<int64_t>(rowFactor_, 32);
    }
    const int64_t inputBytes = 4 * rowFactor_ * dFactor_ * 2;
    const int64_t uBytes = Align32(rowFactor_ * dFactor_ * 4);
    int64_t yBytes = 2 * Align32(rowFactor_ * dFactor_);
    if (IsFp4(dstType_)) {
        const int64_t blocks = (dFactor_ + kMxBlockSize - 1) / kMxBlockSize;
        const int64_t packedYBytes = 2 * Align32(rowFactor_ * ((dFactor_ + 1) / 2) + 128);
        const int64_t compactFp32Bytes = Align32((rowFactor_ * dFactor_ + 256) * 4);
        const int64_t fp4ScaleScratchBytes = 2 * Align32((rowFactor_ * blocks + 8) * 2);
        yBytes = packedYBytes + compactFp32Bytes + fp4ScaleScratchBytes;
    }
    const int64_t scaleElements = rowFactor_ * ((dFactor_ + 31) / 32 + 1);
    const int64_t scaleBytes = IsFp4(dstType_) ? 2 * Align32(scaleElements) :
        2 * ((scaleElements + 63) / 64) * 256;
    const int64_t invBytes = Align32(rowFactor_ * Align32(((dFactor_ + 7) / 8) * 4));
    const int64_t weightBytes = (flags_ & V2_HAS_WEIGHT) == 0 ? 0 : 2 * Align32(rowFactor_ * 4);
    const int64_t originBytes = (flags_ & V2_OUTPUT_ORIGIN) == 0 ? 0 : 4 * rowFactor_ * dFactor_;
    plannedBytes_ = inputBytes + uBytes + yBytes + scaleBytes + invBytes + weightBytes + originBytes + kUbGuardBytes;
    OP_CHECK_IF(plannedBytes_ > static_cast<int64_t>(ubSize_),
                OP_LOGE(context_->GetNodeName(), "V2 UB plan %ld exceeds available %lu", plannedBytes_, ubSize_),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void SwigluGroupQuantV2Tiling::FillTilingData()
{
    data_.set_version(2);
    data_.set_quantMode(kMxMode);
    data_.set_inputType(inputType_ == ge::DT_FLOAT16 ? 0 : 1);
    data_.set_weightType(weightType_ == ge::DT_FLOAT16 ? 0 : (weightType_ == ge::DT_BF16 ? 1 : 2));
    data_.set_flags(flags_);
    data_.set_t(t_);
    data_.set_h(h_);
    data_.set_keep(t_);
    data_.set_groupCount(groupCount_);
    data_.set_alpha(alpha_);
    data_.set_bias(bias_);
    data_.set_clampLimit(clampLimit_);
    data_.set_scale1RowBytes(2 * ((h_ + 63) / 64));
    data_.set_scale2PairRows(0);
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
    data_.set_tileRows(rowFactor_);
    data_.set_tileCols(dFactor_);
    data_.set_groupChunkSize(0);
    data_.set_ubUserBytes(ubSize_);
    data_.set_ubPlannedBytes(plannedBytes_);
}

ge::graphStatus SwigluGroupQuantV2Tiling::Commit()
{
    FillTilingData();
    context_->SetTilingKey(5000);
    context_->SetBlockDim(usedCoreCount_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    data_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(data_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupQuantV2Tiling::DoOpTiling()
{
    if (ReadPlatform() != ge::GRAPH_SUCCESS || ReadContract() != ge::GRAPH_SUCCESS ||
        ValidateOutputs() != ge::GRAPH_SUCCESS || BuildPlan() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return Commit();
}
} // namespace optiling
