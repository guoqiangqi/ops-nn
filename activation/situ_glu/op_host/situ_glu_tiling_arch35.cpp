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
 * \file situ_glu_tiling_arch35.cpp
 * \brief Tiling implementation for SituGlu Arch35 (Ascend 950), with optional weight / group_index
 * and the high_precision attribute. Tiling structure mirrors SwigluGroup.
 */

#include <algorithm>
#include <sstream>
#include <graph/utils/type_utils.h>
#include "situ_glu_tiling.h"

using namespace ge;
namespace optiling {
namespace {
constexpr int64_t X_INDEX = 0;
constexpr int64_t WEIGHT_INDEX = 1;
constexpr int64_t GROUP_INDEX_INDEX = 2;
constexpr int64_t Y_INDEX = 0;
constexpr int64_t DIM_ATTR_INDEX = 0;
constexpr int64_t BETA_ATTR_INDEX = 1;
constexpr int64_t LINEAR_BETA_ATTR_INDEX = 2;
constexpr int64_t ACTIVATE_LEFT_ATTR_INDEX = 3;
constexpr int64_t HIGH_PRECISION_ATTR_INDEX = 4;

constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t NUM_TWO = 2;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t B16_BYTES = 2;
constexpr int64_t B32_BYTES = 4;
constexpr int64_t B32_ALIGN_NUM = BLOCK_SIZE / B32_BYTES;
// Ascend950 cacheline size is 512B. Split d-factor by one cacheline so each chunk is cacheline
// aligned; the element count per cacheline depends on the x dtype size.
constexpr int64_t ASCEND950_CACHE_LINE_BYTES = 512;
constexpr int64_t CACHE_LINE_SIZE = 128;
constexpr int64_t SITU_GLU_TILING_KEY = 1000;
constexpr size_t MAX_DIM_NUM = 8;

constexpr float BETA_DEFAULT = 1.0f;
constexpr float LINEAR_BETA_DEFAULT = 0.0f;
constexpr bool ACTIVATE_LEFT_DEFAULT = true;
constexpr bool HIGH_PRECISION_DEFAULT = true;

int64_t CeilDiv(int64_t x, int64_t y)
{
    if (y != 0) {
        return (x + y - 1) / y;
    }
    return x;
}
int64_t DownAlign(int64_t x, int64_t y)
{
    if (y == 0) {
        return x;
    }
    return (x / y) * y;
}
int64_t RoundUp(int64_t x, int64_t y) { return CeilDiv(x, y) * y; }

int64_t ShapeElementNum(const gert::Shape& shape)
{
    int64_t elementNum = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        elementNum *= shape.GetDim(i);
    }
    return elementNum;
}

class SituGluArch35Tiling {
public:
    explicit SituGluArch35Tiling(gert::TilingContext* context) : context_(context) {}

    ge::graphStatus Init();
    ge::graphStatus DoTiling();

private:
    gert::TilingContext* context_ = nullptr;
    SituGluTilingData tilingData_;

private:
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetShapeAttrsInfo();
    ge::graphStatus CheckWeightInfo();
    ge::graphStatus CheckGroupIndexInfo();
    ge::graphStatus CheckOutputInfo();
    ge::graphStatus CalcGroupIndexTiling();
    ge::graphStatus CalcOpTiling();
    void InitCoreTiling();
    void SetFullDTiling();
    void SetSplitDTiling();
    void SetRowLoopTiling();
    int64_t AddWeightSize(int64_t totalSize, int64_t rowFactor) const;
    int64_t CalcTotalSize(int64_t rowFactor, int64_t dFactor) const;
    void CalcDAndRowFactorTiling(int64_t rowOnceLoop, int64_t dStep);
    void SetEmptyTiling();
    void FillTilingData();
    void PrintTilingInfo();

    uint64_t coreNum_ = 0;
    uint64_t ubSize_ = 0;
    int64_t workspaceSize_ = 0;
    uint64_t usedCoreNums_ = 0;
    int64_t xDims_ = 0;
    int64_t cutDim_ = 0;
    int64_t cutDimSize_ = 0;
    int64_t bs_ = 1;
    int64_t d_ = 1;
    int64_t splitD_ = 0;
    int64_t xElemBytes_ = 2;
    ge::DataType xDtype_ = ge::DT_FLOAT;
    float beta_ = BETA_DEFAULT;
    float linearBeta_ = LINEAR_BETA_DEFAULT;
    int64_t activateLeft_ = 1;
    int64_t highPrecision_ = 1;
    bool hasWeight_ = false;
    bool hasGroupIndex_ = false;
    int64_t g_ = 0;
    int64_t gLoop_ = 0;
    int64_t gFactor_ = 0;
    int64_t tailGFactor_ = 0;
    int64_t rowOfFormerBlock_ = 0;
    int64_t rowOfTailBlock_ = 0;
    int64_t rowLoopOfFormerBlock_ = 0;
    int64_t rowLoopOfTailBlock_ = 0;
    int64_t rowFactor_ = 0;
    int64_t tailRowFactorOfFormerBlock_ = 0;
    int64_t tailRowFactorOfTailBlock_ = 0;
    int64_t dLoop_ = 0;
    int64_t dFactor_ = 0;
    int64_t tailDFactor_ = 0;
};

ge::graphStatus SituGluArch35Tiling::Init() { return GetPlatformInfo(); }

ge::graphStatus SituGluArch35Tiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        // Binary-compile path: platform info comes from TilingPrepareForSituGlu's compile info.
        auto compileInfoPtr = context_->GetCompileInfo<SituGluCompileInfo>();
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
                    return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
        workspaceSize_ = 0;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
        workspaceSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    }
    OP_CHECK_IF((coreNum_ <= 0), OP_LOGE(context_->GetNodeName(), "core num must > 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF((ubSize_ == 0), OP_LOGE(context_->GetNodeName(), "ubSize must > 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluArch35Tiling::GetShapeAttrsInfo()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* attrDim = attrs->GetAttrPointer<int>(DIM_ATTR_INDEX);
    cutDim_ = attrDim == nullptr ? -1 : *attrDim;
    auto* attrBeta = attrs->GetAttrPointer<float>(BETA_ATTR_INDEX);
    beta_ = attrBeta == nullptr ? BETA_DEFAULT : *attrBeta;
    auto* attrLinearBeta = attrs->GetAttrPointer<float>(LINEAR_BETA_ATTR_INDEX);
    linearBeta_ = attrLinearBeta == nullptr ? LINEAR_BETA_DEFAULT : *attrLinearBeta;
    auto* attrActivateLeft = attrs->GetAttrPointer<bool>(ACTIVATE_LEFT_ATTR_INDEX);
    activateLeft_ = (attrActivateLeft == nullptr || *attrActivateLeft) ? 1 : 0;
    auto* attrHighPrecision = attrs->GetAttrPointer<bool>(HIGH_PRECISION_ATTR_INDEX);
    highPrecision_ = (attrHighPrecision == nullptr || *attrHighPrecision) ? 1 : 0;

    auto shapeX = context_->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeX);
    const gert::Shape& xStorageShape = shapeX->GetStorageShape();
    xDims_ = static_cast<int64_t>(xStorageShape.GetDimNum());
    OP_CHECK_IF(
        (xDims_ < 1 || xDims_ > static_cast<int64_t>(MAX_DIM_NUM)),
        OP_LOGE(context_->GetNodeName(), "input x dim num should be in [1, %zu], got %ld.", MAX_DIM_NUM, xDims_),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (cutDim_ > (xDims_ - 1) || cutDim_ < -1 * xDims_),
        OP_LOGE(context_->GetNodeName(), "dim should be in [-%ld, %ld], but got %ld.", xDims_, xDims_ - 1, cutDim_),
        return ge::GRAPH_FAILED);
    cutDim_ = cutDim_ < 0 ? (cutDim_ + xDims_) : cutDim_;
    cutDimSize_ = xStorageShape.GetDim(cutDim_);
    // Merge x to 2D: bs = product of dims before cutDim, d = product of dims from cutDim on.
    bs_ = 1;
    for (int64_t i = 0; i < cutDim_; i++) {
        bs_ *= xStorageShape.GetDim(i);
    }
    d_ = 1;
    for (int64_t i = cutDim_; i < xDims_; i++) {
        d_ *= xStorageShape.GetDim(i);
    }
    // Empty tensors are supported (bs == 0 or d == 0); negative dims (unknown dim leaked in) are not.
    OP_CHECK_IF((bs_ < 0 || d_ < 0),
                OP_LOGE(context_->GetNodeName(), "input x dims should be non-negative, got bs %ld, d %ld.", bs_, d_),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (cutDimSize_ % NUM_TWO != 0),
        OP_LOGE(context_->GetNodeName(), "x[dim] should be divisible by %ld, but got %ld.", NUM_TWO, cutDimSize_),
        return ge::GRAPH_FAILED);

    auto xDesc = context_->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    xDtype_ = xDesc->GetDataType();
    OP_CHECK_IF((xDtype_ != ge::DT_FLOAT16 && xDtype_ != ge::DT_BF16 && xDtype_ != ge::DT_FLOAT),
                OP_LOGE(context_->GetNodeName(), "input x dtype only supports FLOAT16, BFLOAT16 or FLOAT, got %s.",
                        ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str()),
                return ge::GRAPH_FAILED);
    xElemBytes_ = (xDtype_ == ge::DT_FLOAT) ? B32_BYTES : B16_BYTES;

    if (CheckWeightInfo() == ge::GRAPH_FAILED || CheckGroupIndexInfo() == ge::GRAPH_FAILED ||
        CheckOutputInfo() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    splitD_ = d_ / NUM_TWO;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluArch35Tiling::CheckWeightInfo()
{
    auto weightDesc = context_->GetOptionalInputDesc(WEIGHT_INDEX);
    if (weightDesc != nullptr) {
        auto weightDtype = weightDesc->GetDataType();
        OP_CHECK_IF((weightDtype != ge::DT_FLOAT),
                    OP_LOGE(context_->GetNodeName(), "input weight dtype should be FLOAT, got %s.",
                            ge::TypeUtils::DataTypeToSerialString(weightDtype).c_str()),
                    return ge::GRAPH_FAILED);
        auto weightShape = context_->GetOptionalInputShape(WEIGHT_INDEX);
        if (weightShape != nullptr) {
            auto weightStorageShape = weightShape->GetStorageShape();
            auto weightDimNum = weightStorageShape.GetDimNum();
            OP_CHECK_IF((weightDimNum < 1 || weightDimNum > MAX_DIM_NUM),
                        OP_LOGE(context_->GetNodeName(), "input weight dim num should be in [1, %zu], got %zu.",
                                MAX_DIM_NUM, weightDimNum),
                        return ge::GRAPH_FAILED);
            auto weightElementNum = ShapeElementNum(weightStorageShape);
            OP_CHECK_IF((weightElementNum != bs_),
                        OP_LOGE(context_->GetNodeName(),
                                "input weight element num should be equal to the product of input x dims before the "
                                "dim axis, got %ld, expected %ld.",
                                weightElementNum, bs_),
                        return ge::GRAPH_FAILED);
            hasWeight_ = true;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluArch35Tiling::CheckGroupIndexInfo()
{
    auto groupIndexDesc = context_->GetOptionalInputDesc(GROUP_INDEX_INDEX);
    if (groupIndexDesc != nullptr) {
        auto groupIndexDtype = groupIndexDesc->GetDataType();
        OP_CHECK_IF((groupIndexDtype != ge::DT_INT64),
                    OP_LOGE(context_->GetNodeName(), "input group_index dtype should be INT64, got %s.",
                            ge::TypeUtils::DataTypeToSerialString(groupIndexDtype).c_str()),
                    return ge::GRAPH_FAILED);
        auto groupIndexShape = context_->GetOptionalInputShape(GROUP_INDEX_INDEX);
        if (groupIndexShape != nullptr) {
            auto groupIndexStorageShape = groupIndexShape->GetStorageShape();
            OP_CHECK_IF((groupIndexStorageShape.GetDimNum() != 1),
                        OP_LOGE(context_->GetNodeName(), "input group_index dim num should be 1, got %zu.",
                                groupIndexStorageShape.GetDimNum()),
                        return ge::GRAPH_FAILED);
            g_ = ShapeElementNum(groupIndexStorageShape);
            // Empty tensor is not supported: a passed group_index must have a positive element count.
            OP_CHECK_IF((g_ <= 0),
                        OP_LOGE(context_->GetNodeName(),
                                "input group_index is empty tensor, which is not supported, got element num %ld.", g_),
                        return ge::GRAPH_FAILED);
            hasGroupIndex_ = true;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluArch35Tiling::CheckOutputInfo()
{
    auto yDesc = context_->GetOutputDesc(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    auto yDtype = yDesc->GetDataType();
    OP_CHECK_IF(
        (yDtype != xDtype_),
        OP_LOGE(context_->GetNodeName(), "output y dtype should be same as input x, got y dtype %s, x dtype %s.",
                ge::TypeUtils::DataTypeToSerialString(yDtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str()),
        return ge::GRAPH_FAILED);

    auto yShape = context_->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    auto yStorageShape = yShape->GetStorageShape();
    OP_CHECK_IF((static_cast<int64_t>(yStorageShape.GetDimNum()) != xDims_),
                OP_LOGE(context_->GetNodeName(),
                        "output y dim num should be same as input x, got y dim num %zu, x dim num %ld.",
                        yStorageShape.GetDimNum(), xDims_),
                return ge::GRAPH_FAILED);
    for (int64_t i = 0; i < xDims_; ++i) {
        int64_t expectedDim = (i == cutDim_) ? cutDimSize_ / NUM_TWO : 0;
        if (i == cutDim_) {
            OP_CHECK_IF((yStorageShape.GetDim(i) != expectedDim),
                        OP_LOGE(context_->GetNodeName(),
                                "output y dim[%ld] should be input x dim[%ld] / %ld, got y dim %ld, expected %ld.", i,
                                i, NUM_TWO, yStorageShape.GetDim(i), expectedDim),
                        return ge::GRAPH_FAILED);
        } else {
            auto shapeX = context_->GetInputShape(X_INDEX);
            OP_CHECK_IF((yStorageShape.GetDim(i) != shapeX->GetStorageShape().GetDim(i)),
                        OP_LOGE(context_->GetNodeName(),
                                "output y dim[%ld] should be equal to input x dim[%ld], got y dim %ld, x dim %ld.", i,
                                i, yStorageShape.GetDim(i), shapeX->GetStorageShape().GetDim(i)),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluArch35Tiling::CalcGroupIndexTiling()
{
    if (!hasGroupIndex_) {
        return ge::GRAPH_SUCCESS;
    }

    gFactor_ = g_;
    int64_t groupIndexSize = RoundUp(gFactor_, BLOCK_SIZE / static_cast<int64_t>(sizeof(int64_t))) * DOUBLE_BUFFER *
                             static_cast<int64_t>(sizeof(int64_t));
    int64_t groupIndexSumSize = BLOCK_SIZE;
    if (groupIndexSize + groupIndexSumSize <= static_cast<int64_t>(ubSize_)) {
        gLoop_ = 1;
        tailGFactor_ = gFactor_;
        return ge::GRAPH_SUCCESS;
    }

    int64_t base = 2;
    int64_t maxBase = std::max(g_, base);
    while (base <= maxBase) {
        gFactor_ = CeilDiv(g_, base);
        groupIndexSize = RoundUp(gFactor_, BLOCK_SIZE / static_cast<int64_t>(sizeof(int64_t))) * DOUBLE_BUFFER *
                         static_cast<int64_t>(sizeof(int64_t));
        if (groupIndexSize + groupIndexSumSize < static_cast<int64_t>(ubSize_)) {
            break;
        }
        base++;
    }
    gFactor_ = std::max(gFactor_, static_cast<int64_t>(1));
    if (gFactor_ > CACHE_LINE_SIZE / static_cast<int64_t>(sizeof(int64_t))) {
        gFactor_ = DownAlign(gFactor_, CACHE_LINE_SIZE / static_cast<int64_t>(sizeof(int64_t)));
        gFactor_ = std::max(gFactor_, static_cast<int64_t>(1));
    }
    gLoop_ = CeilDiv(g_, gFactor_);
    tailGFactor_ = g_ % gFactor_ == 0 ? gFactor_ : g_ % gFactor_;
    return ge::GRAPH_SUCCESS;
}

void SituGluArch35Tiling::InitCoreTiling()
{
    rowOfFormerBlock_ = CeilDiv(bs_, static_cast<int64_t>(coreNum_));
    usedCoreNums_ = std::min(CeilDiv(bs_, rowOfFormerBlock_), static_cast<int64_t>(coreNum_));
    rowOfTailBlock_ = bs_ - (usedCoreNums_ - 1) * rowOfFormerBlock_;
}

void SituGluArch35Tiling::SetFullDTiling()
{
    dLoop_ = 1;
    dFactor_ = splitD_;
    tailDFactor_ = dFactor_;
}

void SituGluArch35Tiling::SetSplitDTiling()
{
    dLoop_ = CeilDiv(splitD_, dFactor_);
    tailDFactor_ = splitD_ % dFactor_ == 0 ? dFactor_ : splitD_ % dFactor_;
}

void SituGluArch35Tiling::SetRowLoopTiling()
{
    rowLoopOfFormerBlock_ = CeilDiv(rowOfFormerBlock_, rowFactor_);
    rowLoopOfTailBlock_ = CeilDiv(rowOfTailBlock_, rowFactor_);
    tailRowFactorOfFormerBlock_ = rowOfFormerBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfFormerBlock_ % rowFactor_;
    tailRowFactorOfTailBlock_ = rowOfTailBlock_ % rowFactor_ == 0 ? rowFactor_ : rowOfTailBlock_ % rowFactor_;
}

int64_t SituGluArch35Tiling::AddWeightSize(int64_t totalSize, int64_t rowFactor) const
{
    return hasWeight_ ? totalSize + RoundUp(rowFactor, B32_ALIGN_NUM) * B32_BYTES * DOUBLE_BUFFER : totalSize;
}

int64_t SituGluArch35Tiling::CalcTotalSize(int64_t rowFactor, int64_t dFactor) const
{
    // gate, up and y share the x dtype (2 bytes for fp16/bf16, 4 bytes for float32).
    int64_t alignNum = BLOCK_SIZE / xElemBytes_;
    int64_t bufBytes = rowFactor * RoundUp(dFactor, alignNum) * xElemBytes_ * DOUBLE_BUFFER;
    int64_t totalSize = bufBytes + bufBytes + bufBytes; // gate + up + y
    return AddWeightSize(totalSize, rowFactor);
}

void SituGluArch35Tiling::CalcDAndRowFactorTiling(int64_t rowOnceLoop, int64_t dStep)
{
    rowFactor_ = rowOnceLoop;
    if (CalcTotalSize(rowOnceLoop, splitD_) <= static_cast<int64_t>(ubSize_)) {
        SetFullDTiling();
    } else {
        int64_t base = 1;
        int64_t maxBase = CeilDiv(splitD_, dStep);
        dFactor_ = dStep;
        while (base <= maxBase) {
            int64_t tryDFactor = base * dStep;
            if (tryDFactor > splitD_) {
                tryDFactor = splitD_;
            }
            if (CalcTotalSize(rowOnceLoop, tryDFactor) > static_cast<int64_t>(ubSize_)) {
                break;
            }
            dFactor_ = tryDFactor;
            if (tryDFactor == splitD_) {
                break;
            }
            base++;
        }
        SetSplitDTiling();
    }

    if (dFactor_ == splitD_) {
        int64_t lo = 1;
        int64_t hi = rowOfFormerBlock_;
        while (lo < hi) {
            int64_t mid = lo + (hi - lo + 1) / 2;
            if (CalcTotalSize(mid, dFactor_) <= static_cast<int64_t>(ubSize_)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        rowFactor_ = lo;
    }

    SetRowLoopTiling();
}

void SituGluArch35Tiling::SetEmptyTiling()
{
    // Zero workload: one core is launched whose row loop count is 0, so the kernel returns without
    // touching global memory. rowFactor/dFactor stay positive to keep kernel queue buffers valid.
    // Group-index tiling (gFactor/gLoop) is still computed by CalcGroupIndexTiling so the kernel
    // derives realBs = min(sum(group_index), bs) = 0 and exits from the group path as well. The
    // kernel also returns directly when splitD is 0, which covers d == 0 with a non-empty
    // group_index (realBs > 0 recomputes non-zero row loops in that path).
    rowOfFormerBlock_ = 0;
    rowOfTailBlock_ = 0;
    rowLoopOfFormerBlock_ = 0;
    rowLoopOfTailBlock_ = 0;
    tailRowFactorOfFormerBlock_ = 0;
    tailRowFactorOfTailBlock_ = 0;
    rowFactor_ = 1;
    dLoop_ = 1;
    dFactor_ = std::max(splitD_, static_cast<int64_t>(1));
    tailDFactor_ = dFactor_;
    usedCoreNums_ = 1;
}

ge::graphStatus SituGluArch35Tiling::CalcOpTiling()
{
    if (CalcGroupIndexTiling() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (bs_ == 0 || d_ == 0) {
        SetEmptyTiling();
        return ge::GRAPH_SUCCESS;
    }
    InitCoreTiling();
    int64_t rowOnceLoop = std::min(rowOfFormerBlock_, static_cast<int64_t>(1));
    int64_t dChunk = ASCEND950_CACHE_LINE_BYTES / xElemBytes_; // elements per cacheline
    CalcDAndRowFactorTiling(rowOnceLoop, dChunk);
    return ge::GRAPH_SUCCESS;
}

void SituGluArch35Tiling::FillTilingData()
{
    tilingData_.set_dimBatchSize(bs_);
    tilingData_.set_dim2H(d_);
    tilingData_.set_splitD(splitD_);
    tilingData_.set_rowOfFormerBlock(rowOfFormerBlock_);
    tilingData_.set_rowOfTailBlock(rowOfTailBlock_);
    tilingData_.set_rowLoopOfFormerBlock(rowLoopOfFormerBlock_);
    tilingData_.set_rowLoopOfTailBlock(rowLoopOfTailBlock_);
    tilingData_.set_rowFactor(rowFactor_);
    tilingData_.set_tailRowFactorOfFormerBlock(tailRowFactorOfFormerBlock_);
    tilingData_.set_tailRowFactorOfTailBlock(tailRowFactorOfTailBlock_);
    tilingData_.set_dLoop(dLoop_);
    tilingData_.set_dFactor(dFactor_);
    tilingData_.set_tailDFactor(tailDFactor_);
    tilingData_.set_beta(beta_);
    tilingData_.set_linearBeta(linearBeta_);
    tilingData_.set_activateLeft(activateLeft_);
    tilingData_.set_highPrecision(highPrecision_);
    tilingData_.set_g(g_);
    tilingData_.set_ubSize(ubSize_);
    tilingData_.set_gLoop(gLoop_);
    tilingData_.set_gFactor(gFactor_);
    tilingData_.set_tailGFactor(tailGFactor_);
    tilingData_.set_coreNumAll(coreNum_);
    // A2-only fields are zeroed for clarity on the arch35 path.
    tilingData_.set_isLongH(0);
    tilingData_.set_ubMaxPair(0);
}

void SituGluArch35Tiling::PrintTilingInfo()
{
    OP_LOGD(context_->GetNodeName(),
            "SituGluArch35Tiling shape: bs:%ld, d:%ld, splitD:%ld, g:%ld, hasGroupIndex:%d, hasWeight:%d.", bs_, d_,
            splitD_, g_, static_cast<int32_t>(hasGroupIndex_), static_cast<int32_t>(hasWeight_));
    OP_LOGD(context_->GetNodeName(),
            "SituGluArch35Tiling rowTiling: rowOfFormerBlock:%ld, rowOfTailBlock:%ld, rowLoopOfFormerBlock:%ld, "
            "rowLoopOfTailBlock:%ld, rowFactor:%ld, tailRowFactorOfFormerBlock:%ld, tailRowFactorOfTailBlock:%ld.",
            rowOfFormerBlock_, rowOfTailBlock_, rowLoopOfFormerBlock_, rowLoopOfTailBlock_, rowFactor_,
            tailRowFactorOfFormerBlock_, tailRowFactorOfTailBlock_);
    OP_LOGD(context_->GetNodeName(),
            "SituGluArch35Tiling attrs: beta:%f, linearBeta:%f, activateLeft:%ld, highPrecision:%ld.", beta_,
            linearBeta_, activateLeft_, highPrecision_);
}

ge::graphStatus SituGluArch35Tiling::DoTiling()
{
    if (GetShapeAttrsInfo() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (CalcOpTiling() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    FillTilingData();
    PrintTilingInfo();

    context_->SetTilingKey(SITU_GLU_TILING_KEY);
    if (hasGroupIndex_) {
        context_->SetBlockDim(coreNum_);
    } else {
        context_->SetBlockDim(usedCoreNums_);
    }
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    OP_LOGD(context_->GetNodeName(), "SituGluArch35Tiling done: blockDim:%lu, workspaceSize:%ldB.",
            hasGroupIndex_ ? coreNum_ : usedCoreNums_, workspaceSize_);
    return ge::GRAPH_SUCCESS;
}
} // namespace

ge::graphStatus Tiling4SituGluArch35(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("SituGlu", "Tiling context is null"), return ge::GRAPH_FAILED);
    SituGluArch35Tiling tiling(context);
    if (tiling.Init() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    return tiling.DoTiling();
}
} // namespace optiling
