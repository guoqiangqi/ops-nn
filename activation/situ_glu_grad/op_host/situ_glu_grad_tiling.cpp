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
 * \file situ_glu_grad_tiling.cpp
 * \brief
 */
#include <graph/utils/type_utils.h>
#include "situ_glu_grad_tiling.h"

using Ops::NN::Optiling::TilingRegistry;
using namespace ge;
namespace optiling {
constexpr int64_t GRADY_INDEX = 0;
constexpr int64_t X_INDEX = 1;
constexpr int64_t WEIGHT_INDEX = 2;
constexpr int64_t GROUP_INDEX_INDEX = 3;
constexpr int64_t GRADX_INDEX = 0;
constexpr int64_t GRAD_WEIGHT_OUT_INDEX = 1;
constexpr int64_t DIM_INDEX = 0;
constexpr int64_t BETA_INDEX = 1;
constexpr int64_t LINEAR_BETA_INDEX = 2;
constexpr int64_t ACTIVATE_LEFT_INDEX = 3;
constexpr uint64_t WORKSPACE_SIZE = 16 * 1024 * 1024;

constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t SWI_FACTOR = 2;
constexpr int64_t BLOCK_ELEM = BLOCK_SIZE / sizeof(float);
constexpr int64_t UB_RESERVE = 1024;
// Min dimH on the ShortH path (dimH * dtypeSize must be 32B-aligned): fp32 -> 8, fp16/bf16 -> 16
constexpr int64_t MIN_DIM_H_SHORT_FP32 = 8;
constexpr int64_t MIN_DIM_H_SHORT_FP16 = 16;

// fp32: gradYQueue(DB2*1=2) + xQueue(DB2*2=4) + gradXQueue(1*2=2) + 5 tmpBufs = 13 floats/pair
constexpr int64_t FLOATS_PER_PAIR_FP32 = 13;
// fp16/bf16: gradYQueue(2T) + xQueue(4T) + gradXQueue(2T) = 8T + gateF+upF+gradYF+5tmp = 8 float bufs
constexpr int64_t MIXED_TBUFS = 8; // gateF + upF + gradYF + tmp1..tmp5

constexpr float BETA_DEFAULT = 1.0f;
constexpr float LINEAR_BETA_DEFAULT = 0.0f;
constexpr bool ACTIVATE_LEFT_DEFAULT = true;

static const std::set<ge::DataType> SUPPORT_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};

ge::graphStatus SituGluGradTiling::GetShapeAttrsInfo() { return ge::GRAPH_SUCCESS; }

ge::graphStatus SituGluGradTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        auto compileInfoPtr = context_->GetCompileInfo<SituGluGradCompileInfo>();
        OP_CHECK_IF(compileInfoPtr == nullptr,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "compile info", "null",
                                                          "compile info is null"),
                    return ge::GRAPH_FAILED);
        coreNumAll_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNumAll_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatForm;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
        ubSize_ = ubSizePlatForm;
        socVersion_ = ascendcPlatform.GetSocVersion();
    }
    return ge::GRAPH_SUCCESS;
}

bool SituGluGradTiling::IsCapable()
{
    if (socVersion_ != platform_ascendc::SocVersion::ASCEND910_93 &&
        socVersion_ != platform_ascendc::SocVersion::ASCEND910B &&
        socVersion_ != platform_ascendc::SocVersion::ASCEND950) {
        return false;
    }
    return true;
}

ge::graphStatus SituGluGradTiling::DoOpTiling()
{
    if (GetShapeAttrsInfoInner() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (CountMaxPair() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    tilingKey_ = 1;
    tilingData_.set_coreNumAll(coreNumAll_);
    tilingData_.set_dimBatchSize(dimBatchSize_);
    tilingData_.set_dim2H(dim2H_);
    tilingData_.set_isLongH(isLongH_);
    tilingData_.set_ubMaxPair(ubMaxPair_);
    tilingData_.set_beta(beta_);
    tilingData_.set_linearBeta(linearBeta_);
    tilingData_.set_activateLeft(activateLeft_);
    tilingData_.set_hasWeight(hasWeight_);
    tilingData_.set_hasGradW(hasGradW_);
    tilingData_.set_groupIndexG(groupIndexG_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGradTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus SituGluGradTiling::GetWorkspaceSize()
{
    workspaceSize_ = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGradTiling::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(coreNumAll_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

uint64_t SituGluGradTiling::GetTilingKey() const { return tilingKey_; }

void SituGluGradTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "tilingKey_: " << tilingKey_;
    info << ", coreNumAll: " << tilingData_.get_coreNumAll();
    info << ", ubSize_: " << ubSize_;
    info << ", xDims_: " << xDims_;
    info << ", cutDim_: " << cutDim_;
    info << ", dimBatchSize: " << tilingData_.get_dimBatchSize();
    info << ", dim2H: " << tilingData_.get_dim2H();
    info << ", isLongH: " << tilingData_.get_isLongH();
    info << ", beta: " << tilingData_.get_beta();
    info << ", linearBeta: " << tilingData_.get_linearBeta();
    info << ", activateLeft: " << tilingData_.get_activateLeft();
    info << ", ubMaxPair: " << tilingData_.get_ubMaxPair();
    info << ", hasWeight: " << tilingData_.get_hasWeight();
    info << ", hasGradW: " << tilingData_.get_hasGradW();
    info << ", groupIndexG: " << tilingData_.get_groupIndexG();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus SituGluGradTiling::GetShapeAttrsInfoInner()
{
    if (CheckAndGetXAndAttrs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckGradY() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckAndGetOptionalParams() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// Optional weight / group_index inputs and the grad_weight output are only supported on ascend950;
// the A2 (910b/910_93) path rejects them instead of silently ignoring, so A2 behavior is unchanged.
ge::graphStatus SituGluGradTiling::CheckAndGetOptionalParams()
{
    auto weightDesc = context_->GetOptionalInputDesc(WEIGHT_INDEX);
    auto weightShape = context_->GetOptionalInputShape(WEIGHT_INDEX);
    if (weightDesc != nullptr && weightShape != nullptr) {
        OP_CHECK_IF((weightDesc->GetDataType() != ge::DT_FLOAT),
                    OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "weight",
                                              ge::TypeUtils::DataTypeToSerialString(weightDesc->GetDataType()).c_str(),
                                              "float32"),
                    return ge::GRAPH_FAILED);
        const gert::Shape& storageShape = weightShape->GetStorageShape();
        int64_t weightElementNum = 1;
        for (size_t i = 0; i < storageShape.GetDimNum(); i++) {
            weightElementNum *= storageShape.GetDim(i);
        }
        OP_CHECK_IF((weightElementNum != dimBatchSize_),
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        context_->GetNodeName(), "weight", std::to_string(weightElementNum).c_str(),
                        "The element num of weight must be equal to the product of x dims before the dim axis."),
                    return ge::GRAPH_FAILED);
        hasWeight_ = 1;
    }

    auto groupIndexDesc = context_->GetOptionalInputDesc(GROUP_INDEX_INDEX);
    auto groupIndexShape = context_->GetOptionalInputShape(GROUP_INDEX_INDEX);
    if (groupIndexDesc != nullptr && groupIndexShape != nullptr) {
        OP_CHECK_IF((groupIndexDesc->GetDataType() != ge::DT_INT64),
                    OP_LOGE_FOR_INVALID_DTYPE(
                        context_->GetNodeName(), "group_index",
                        ge::TypeUtils::DataTypeToSerialString(groupIndexDesc->GetDataType()).c_str(), "int64"),
                    return ge::GRAPH_FAILED);
        const gert::Shape& storageShape = groupIndexShape->GetStorageShape();
        OP_CHECK_IF((storageShape.GetDimNum() != 1),
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "group_index",
                                                             std::to_string(storageShape.GetDimNum()).c_str(),
                                                             "The group_index must be 1D."),
                    return ge::GRAPH_FAILED);
        groupIndexG_ = storageShape.GetDim(0);
        OP_CHECK_IF((groupIndexG_ <= 0),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "group_index",
                                                          std::to_string(groupIndexG_).c_str(),
                                                          "The group_index must be non-empty."),
                    return ge::GRAPH_FAILED);
    }

    // grad_weight is only meaningful when the weight input exists (no weight in forward means no weight
    // gradient chain); hasGradW therefore requires hasWeight. An empty (numel == 0) or unknown-shape
    // grad_weight output is treated as "not requested": aclnn callers pass an empty placeholder tensor,
    // and in graph mode an unconnected optional output may still carry a (positive) placeholder shape,
    // which is harmless because it is simply not consumed when hasWeight == 0.
    auto gradWeightShape = context_->GetOutputShape(GRAD_WEIGHT_OUT_INDEX);
    if (hasWeight_ == 1 && gradWeightShape != nullptr) {
        const gert::Shape& storageShape = gradWeightShape->GetStorageShape();
        int64_t gradWeightElementNum = 1;
        bool shapeKnown = storageShape.GetDimNum() > 0;
        for (size_t i = 0; shapeKnown && i < storageShape.GetDimNum(); i++) {
            int64_t dimVal = storageShape.GetDim(i);
            if (dimVal < 0) {
                shapeKnown = false;
                break;
            }
            gradWeightElementNum *= dimVal;
        }
        if (shapeKnown && gradWeightElementNum > 0) {
            OP_CHECK_IF((gradWeightElementNum != dimBatchSize_),
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                            context_->GetNodeName(), "grad_weight", std::to_string(gradWeightElementNum).c_str(),
                            "The element num of grad_weight must be equal to the product of x dims before the dim "
                            "axis."),
                        return ge::GRAPH_FAILED);
            hasGradW_ = 1;
        }
    }

    bool isRegBase = (socVersion_ == platform_ascendc::SocVersion::ASCEND950);
    OP_CHECK_IF((!isRegBase && hasWeight_ == 1),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "weight", "present",
                                                      "input weight is only supported on ascend950."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((!isRegBase && groupIndexG_ > 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "group_index", "present",
                                                      "input group_index is only supported on ascend950."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((!isRegBase && hasGradW_ == 1),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "grad_weight", "present",
                                                      "output grad_weight is only supported on ascend950."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGradTiling::CheckAndGetXAndAttrs()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* attrDim = attrs->GetAttrPointer<int>(DIM_INDEX);
    cutDim_ = attrDim == nullptr ? -1 : *attrDim;
    auto* attrBeta = attrs->GetAttrPointer<float>(BETA_INDEX);
    beta_ = attrBeta == nullptr ? BETA_DEFAULT : *attrBeta;
    auto* attrLinearBeta = attrs->GetAttrPointer<float>(LINEAR_BETA_INDEX);
    linearBeta_ = attrLinearBeta == nullptr ? LINEAR_BETA_DEFAULT : *attrLinearBeta;
    auto* attrActivateLeft = attrs->GetAttrPointer<bool>(ACTIVATE_LEFT_INDEX);
    bool activateLeft = attrActivateLeft == nullptr ? ACTIVATE_LEFT_DEFAULT : *attrActivateLeft;
    activateLeft_ = activateLeft ? 1 : 0;

    auto shapeX = context_->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeX);
    const gert::Shape& inputShapeX = shapeX->GetStorageShape();
    xDims_ = inputShapeX.GetDimNum();
    OP_CHECK_IF((cutDim_ > (xDims_ - 1) || cutDim_ < -1 * xDims_),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "dim", std::to_string(cutDim_).c_str(),
                    ("dim should be in [-" + std::to_string(xDims_) + ", " + std::to_string(xDims_ - 1) + "]").c_str()),
                return ge::GRAPH_FAILED);
    cutDim_ = cutDim_ < 0 ? (cutDim_ + xDims_) : cutDim_;
    cutDimSize_ = inputShapeX.GetDim(cutDim_);
    if (xDims_ == 1) {
        dimBatchSize_ = 1;
        dim2H_ = inputShapeX.GetDim(0);
    } else {
        for (int64_t i = 0; i < cutDim_; i++) {
            dimBatchSize_ *= inputShapeX.GetDim(i);
        }
        for (int64_t j = cutDim_; j < xDims_; j++) {
            dim2H_ *= inputShapeX.GetDim(j);
        }
    }
    OP_CHECK_IF(
        (cutDimSize_ % 2 == 1),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(cutDimSize_).c_str(),
                                                 "x[dim] should be divisible by 2."),
        return ge::GRAPH_FAILED);
    auto descX = context_->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, descX);
    xDtype_ = descX->GetDataType();
    OP_CHECK_IF(
        (SUPPORT_DTYPE.find(xDtype_) == SUPPORT_DTYPE.end()),
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str(),
                                  "float32/float16/bfloat16"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGradTiling::CheckGradY() const
{
    auto shapeGradY = context_->GetInputShape(GRADY_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeGradY);
    const gert::Shape& inputShapeGradY = shapeGradY->GetStorageShape();
    int64_t gradYDims = inputShapeGradY.GetDimNum();
    auto descGradY = context_->GetInputDesc(GRADY_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, descGradY);
    auto gradYDtype = descGradY->GetDataType();
    OP_CHECK_IF((gradYDims != xDims_),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "grad_y", std::to_string(gradYDims).c_str(),
                    "the number of dimensions of grad_y should be equal to dimensions of x."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (inputShapeGradY.GetDim(cutDim_) != (cutDimSize_ / SWI_FACTOR)),
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            context_->GetNodeName(), "grad_y", std::to_string(inputShapeGradY.GetDim(cutDim_)).c_str(),
            ("grad_y[dim] should be x[dim] divided by 2, expected " + std::to_string(cutDimSize_ / SWI_FACTOR) + ".")
                .c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((gradYDtype != xDtype_),
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "grad_y",
                                          ge::TypeUtils::DataTypeToSerialString(gradYDtype).c_str(),
                                          ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGradTiling::CountMaxPair()
{
    ubMaxPair_ = 1;
    int64_t numerator = static_cast<int64_t>(ubSize_) - UB_RESERVE;
    // hasGradW adds one fp32 tmp buffer (partial = gradY*U*A) per pair on both paths
    int64_t extraFloatBufs = hasGradW_;
    int64_t bytesPerPair = (FLOATS_PER_PAIR_FP32 + extraFloatBufs) * static_cast<int64_t>(sizeof(float));
    int64_t alignElem = BLOCK_ELEM;
    if (xDtype_ == ge::DT_FLOAT16 || xDtype_ == ge::DT_BF16) {
        // T-typed queues: gradYQ(2T) + xQ(4T) + gradXQ(2T) = 8T
        // float bufs: gateF+upF+gradYF+5tmp = 8 float bufs
        bytesPerPair = SWI_FACTOR * SWI_FACTOR * static_cast<int64_t>(sizeof(int16_t)) // gradYQueue: DB2*1*T
                       + SWI_FACTOR * SWI_FACTOR * SWI_FACTOR * static_cast<int64_t>(sizeof(int16_t)) // xQueue: DB2*2*T
                       + SWI_FACTOR * static_cast<int64_t>(sizeof(int16_t)) // gradXQueue: 1*2*T
                       + (MIXED_TBUFS + extraFloatBufs) * static_cast<int64_t>(sizeof(float));
        alignElem = BLOCK_SIZE / static_cast<int64_t>(sizeof(int16_t));
    }
    ubMaxPair_ = numerator / bytesPerPair;
    ubMaxPair_ = ubMaxPair_ / alignElem * alignElem;
    if (hasWeight_ == 1) {
        // weight value queue: rows-per-tile floats, worst case on the ShortH path with the smallest
        // 32B-aligned dimH. Shrink ubMaxPair until the total footprint fits the UB budget.
        int64_t minDimH = (xDtype_ == ge::DT_FLOAT) ? MIN_DIM_H_SHORT_FP32 : MIN_DIM_H_SHORT_FP16;
        auto weightBufBytes = [minDimH](int64_t ubMaxPair) -> int64_t {
            int64_t maxRows = ubMaxPair / minDimH;
            if (maxRows < 1) {
                maxRows = 1;
            }
            return (maxRows * static_cast<int64_t>(sizeof(float)) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        };
        while (ubMaxPair_ > 0 && ubMaxPair_ * bytesPerPair + weightBufBytes(ubMaxPair_) > numerator) {
            ubMaxPair_ -= alignElem;
        }
    }
    OP_CHECK_IF(
        (numerator <= 0 || ubMaxPair_ <= 0),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "ubMaxPair", std::to_string(ubMaxPair_).c_str(),
                                              "Input not supported, ub size is too small."),
        return ge::GRAPH_FAILED);
    int64_t dimH = dim2H_ / SWI_FACTOR;
    int64_t dsize = (xDtype_ == ge::DT_FLOAT16 || xDtype_ == ge::DT_BF16) ? static_cast<int64_t>(sizeof(int16_t)) :
                                                                            static_cast<int64_t>(sizeof(float));
    bool halfRowAligned = (dimH * dsize) % BLOCK_SIZE == 0;
    isLongH_ = (ubMaxPair_ < dimH || !halfRowAligned) ? 1 : 0;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("SituGluGrad", SituGluGradTiling, 20000);

ge::graphStatus TilingForSituGluGrad(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepareForSituGluGrad(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForSituGluGrad enter.");
    auto compileInfo = context->GetCompiledInfo<SituGluGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfo->coreNum <= 0),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "coreNum",
                                              std::to_string(compileInfo->coreNum).c_str(), "Get core num failed."),
        return ge::GRAPH_FAILED);

    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = ubSize;
    OP_CHECK_IF(
        (compileInfo->ubSize <= 0),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ubSize",
                                              std::to_string(compileInfo->ubSize).c_str(), "Get ub size failed."),
        return ge::GRAPH_FAILED);

    OP_LOGD(context, "TilingPrepareForSituGluGrad exit.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SituGluGrad)
    .Tiling(TilingForSituGluGrad)
    .TilingParse<SituGluGradCompileInfo>(TilingPrepareForSituGluGrad);
} // namespace optiling
