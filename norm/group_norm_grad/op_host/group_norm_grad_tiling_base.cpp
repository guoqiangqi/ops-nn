/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_tiling_base.cpp
 * \brief group_norm_grad regbase tiling 公共基类实现
 */

#include "group_norm_grad_tiling.h"

namespace optiling {
const std::unordered_map<ge::DataType, uint32_t> GroupNormGradTilingBase::DATA_TYPE_TO_INT{
    {ge::DataType::DT_FLOAT, 1}, {ge::DataType::DT_FLOAT16, 2}, {ge::DataType::DT_BF16, 3}};

ge::graphStatus GroupNormGradTilingBase::GetPlatformInfo()
{
    OP_LOGD(opName, "Tiling initializing.");
    // Get compileInfo
    auto compileInfo = context_->GetCompileInfo<GroupNormGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    ubSize_ = compileInfo->ubSizePlatForm;
    OP_TILING_CHECK((ubSize_ <= 0), OP_LOGE(context_->GetNodeName(), "ubSize should be greater than zero."),
                    return ge::GRAPH_FAILED);
    coreNum_ = compileInfo->totalCoreNum;
    OP_TILING_CHECK((coreNum_ <= 0), OP_LOGE(context_->GetNodeName(), "core num should be greater than zero."),
                    return ge::GRAPH_FAILED);
    vectorLen_ = compileInfo->vectorLen / sizeof(float);
    OP_TILING_CHECK((vectorLen_ <= 0), OP_LOGE(context_->GetNodeName(), "vectorLen should be greater than zero."),
                    return ge::GRAPH_FAILED);
    sysWorkspaceSize_ = compileInfo->sysWorkspaceSize;
    isRegBase_ = compileInfo->isRegBase;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradTilingBase::GetShapeAttrsInfo()
{
    auto dyDesc = context_->GetInputDesc(INPUT_IDX_DY);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dyDesc);
    tTypeStr_ = dyDesc->GetDataType();
    auto dyShape = context_->GetInputShape(INPUT_IDX_DY)->GetStorageShape();
    OP_TILING_CHECK(InputCheck(dyShape) == ge::GRAPH_FAILED, OP_LOGE(context_->GetNodeName(), "Input check failed."),
                    return ge::GRAPH_FAILED);

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const int64_t* gValue = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gValue);
    OP_TILING_CHECK((*gValue <= 0),
                    OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "num_groups", std::to_string(*gValue).c_str(),
                                              "bigger than 0"),
                    return ge::GRAPH_FAILED);
    G_ = static_cast<int64_t>(*gValue);
    N_ = dyShape.GetDim(DIM0);
    C_ = dyShape.GetDim(DIM1);
    CPerG_ = C_ / G_;
    OP_TILING_CHECK(ParamsCheck() == ge::GRAPH_FAILED, OP_LOGE(context_->GetNodeName(), "Params check failed."),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradTilingBase::InputCheck(gert::Shape& dyShape)
{
    auto xDesc = context_->GetInputDesc(INPUT_IDX_X);
    auto dxDesc = context_->GetOutputDesc(OUTPUT_IDX_DX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dxDesc);
    auto xShape = context_->GetInputShape(INPUT_IDX_X)->GetStorageShape();
    auto dxShape = context_->GetOutputShape(OUTPUT_IDX_DX)->GetStorageShape();
    ge::DataType xDtypeStr = xDesc->GetDataType();
    ge::DataType dxDtypeStr = dxDesc->GetDataType();
    OP_TILING_CHECK((tTypeStr_ != dxDtypeStr || dxDtypeStr != xDtypeStr),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "dy, dx and x",
                                                           (ge::TypeUtils::DataTypeToSerialString(tTypeStr_) + ", " +
                                                            ge::TypeUtils::DataTypeToSerialString(dxDtypeStr) +
                                                            " and " + ge::TypeUtils::DataTypeToSerialString(xDtypeStr))
                                                               .c_str(),
                                                           "The dtypes of dy, dx and x must be same"),
                    return ge::GRAPH_FAILED);
    auto iter = DATA_TYPE_TO_INT.find(tTypeStr_);
    if (iter == DATA_TYPE_TO_INT.end()) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x",
                                  ge::TypeUtils::DataTypeToSerialString(tTypeStr_).c_str(),
                                  "float32, float16 or bfloat16");
        return ge::GRAPH_FAILED;
    }
    if (dyShape != dxShape || dxShape != xShape) {
        std::string incorrectShapes = Ops::Base::ToString(xShape) + ", " + Ops::Base::ToString(dyShape) + " and " +
                                      Ops::Base::ToString(dxShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "x, dy and dx", incorrectShapes.c_str(),
                                               "The shapes of x, dy and dx must be the same");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t dimIdx = 0; dimIdx < dyShape.GetDimNum(); dimIdx++) {
        auto currShape = dyShape.GetDim(dimIdx);
        if (currShape < 1) {
            std::string errMsg = Ops::Base::ToString(dyShape);
            std::string reasonMsg = "All axes of dy must be greater or equal to 1. Currently, dim[" +
                                    std::to_string(currShape) + "] of dy does not meet the condition";
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "dy", errMsg.c_str(), reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }
    }
    auto dimNum = dyShape.GetDimNum();
    if (dimNum < MIN_X_DIM) {
        std::string incorrectDims = std::to_string(dimNum) + ", " + std::to_string(dimNum) + " and " +
                                    std::to_string(dimNum);
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context_->GetNodeName(), "x, dy and dx", incorrectDims.c_str(),
                                                  "The shape dims of x, dy and dx must be at least 2");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradTilingBase::ParamsCheck()
{
    // C / G must not be zero, and C must be an integer multiple of G
    // while also not exceeding the operator's current carrying capacity.
    auto dyShape = context_->GetInputShape(INPUT_IDX_DY)->GetStorageShape();
    if (CPerG_ == 0 || C_ % G_ != 0 || CPerG_ > UPPER_CARRYING_LIMIT) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "dy", Ops::Base::ToString(dyShape).c_str(),
            ("The C axis(first axis) of parameter dy must can be completely divided into num_groups(" +
             std::to_string(G_) +
             ") uniform groups, "
             "and each group must not be empty or exceed the operator's current carrying capacity( " +
             std::to_string(UPPER_CARRYING_LIMIT) + ")")
                .c_str());
        return ge::GRAPH_FAILED;
    }
    auto gammaDesc = context_->GetInputDesc(INPUT_IDX_GAMMA);
    auto meanDesc = context_->GetInputDesc(INPUT_IDX_MEAN);
    auto rstdDesc = context_->GetInputDesc(INPUT_IDX_RSTD);
    auto dGammaDesc = context_->GetOutputDesc(OUTPUT_IDX_DGAMMA);
    auto dBetaDesc = context_->GetOutputDesc(OUTPUT_IDX_DBETA);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gammaDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, rstdDesc);
    auto gammaShape = context_->GetInputShape(INPUT_IDX_GAMMA)->GetStorageShape();
    auto meanShape = context_->GetInputShape(INPUT_IDX_MEAN)->GetStorageShape();
    auto rstdShape = context_->GetInputShape(INPUT_IDX_RSTD)->GetStorageShape();
    uTypeStr_ = gammaDesc->GetDataType();
    ge::DataType meanDtypeStr = meanDesc->GetDataType();
    ge::DataType rstdDtypeStr = rstdDesc->GetDataType();
    ge::DataType dGammaDtypeStr = dGammaDesc->GetDataType();
    ge::DataType dBetaDtypeStr = dBetaDesc->GetDataType();
    int64_t gammaSize = 1;
    for (uint32_t dimIdx = 0; dimIdx < gammaShape.GetDimNum(); dimIdx++) {
        gammaSize *= gammaShape.GetDim(dimIdx);
    }
    OP_TILING_CHECK(
        gammaShape.GetDimNum() != 1 || gammaSize != this->C_,
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
            context_->GetNodeName(), "gammaSize", Ops::Base::ToString(gammaShape).c_str(),
            ("The shape size of gamma must be the same as C(dim[1] of dy), where C is " + std::to_string(this->C_))
                .c_str()),
        return ge::GRAPH_FAILED);
    int64_t meanSize = 1;
    for (uint32_t dimIdx = 0; dimIdx < meanShape.GetDimNum(); dimIdx++) {
        meanSize *= meanShape.GetDim(dimIdx);
    }
    int64_t rstdSize = 1;
    for (uint32_t dimIdx = 0; dimIdx < rstdShape.GetDimNum(); dimIdx++) {
        rstdSize *= rstdShape.GetDim(dimIdx);
    }
    auto iter = DATA_TYPE_TO_INT.find(uTypeStr_);
    if (iter == DATA_TYPE_TO_INT.end()) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "gamma",
                                  ge::TypeUtils::DataTypeToSerialString(uTypeStr_).c_str(),
                                  "float32, float16 or bfloat16");
        return ge::GRAPH_FAILED;
    }
    if (meanDtypeStr != rstdDtypeStr || rstdDtypeStr != dGammaDtypeStr || dGammaDtypeStr != dBetaDtypeStr ||
        dBetaDtypeStr != uTypeStr_) {
        std::string dtypesMsg = ge::TypeUtils::DataTypeToSerialString(rstdDtypeStr) + " , " +
                                ge::TypeUtils::DataTypeToSerialString(meanDtypeStr) + " , " +
                                ge::TypeUtils::DataTypeToSerialString(uTypeStr_) + " , " +
                                ge::TypeUtils::DataTypeToSerialString(dBetaDtypeStr) + " and " +
                                ge::TypeUtils::DataTypeToSerialString(dGammaDtypeStr);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "rstd, mean, gamma, dbeta and dgamma",
                                               dtypesMsg.c_str(),
                                               "The dtypes of rstd, mean, gamma, dbeta and dgamma must be the same");
        return ge::GRAPH_FAILED;
    }
    OP_TILING_CHECK((tTypeStr_ == ge::DT_FLOAT && (uTypeStr_ == ge::DT_FLOAT16 || uTypeStr_ == ge::DT_BF16)),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context_->GetNodeName(), "mean and rstd",
                        (ge::TypeUtils::DataTypeToSerialString(uTypeStr_) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(uTypeStr_))
                            .c_str(),
                        "The dtype of mean and rstd must be float when the dtype of x/dy/dx is float"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(meanSize != rstdSize || meanSize != this->N_ * this->G_,
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        context_->GetNodeName(), "mean and rstd",
                        (std::to_string(meanSize) + " and " + std::to_string(rstdSize)).c_str(),
                        ("The shape sizes of mean and rstd must be N * G, where N is dim[0] of dy, G is num_groups, "
                         "got N = " +
                         std::to_string(this->N_) + ", G = " + std::to_string(this->G_))
                            .c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool GroupNormGradTilingBase::IsCapable() { return true; }

ge::graphStatus GroupNormGradTilingBase::DoOpTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus GroupNormGradTilingBase::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t GroupNormGradTilingBase::GetTilingKey() const { return 0; }

ge::graphStatus GroupNormGradTilingBase::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus GroupNormGradTilingBase::PostTiling() { return ge::GRAPH_SUCCESS; }
} // namespace optiling
