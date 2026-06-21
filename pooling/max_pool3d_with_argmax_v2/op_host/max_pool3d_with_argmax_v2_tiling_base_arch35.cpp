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
 * \file max_pool3d_with_argmax_v2_tiling_base_arch35.cpp
 * \brief Common base class implementation for MaxPool3DWithArgmaxV2 arch35 tiling
 */

#include "max_pool3d_with_argmax_v2_tiling_base_arch35.h"
#include "error_util.h"
#include "op_host/tiling_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"

namespace optiling
{

ge::graphStatus MaxPool3DWithArgmaxV2Arch35BaseTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const MaxPool3DWithArgmaxV2CompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        coreNum = compileInfoPtr->coreNum;
        ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = ubSizePlatform;
    }
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2Arch35BaseTiling::ValidatePlatformAndInput()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        return ge::GRAPH_PARAM_INVALID;
    }

    auto inputX = context_->GetInputShape(MP3D_INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = Ops::NN::OpTiling::EnsureNotScalar(inputX->GetStorageShape());
    if (inputShape.GetDimNum() != MP3D_NCDHW_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(
            context_->GetNodeName(), "x", std::to_string(inputShape.GetDimNum()).c_str(),
            std::to_string(MP3D_NCDHW_DIMS).c_str());
        return ge::GRAPH_FAILED;
    }
    if (inputShape.GetShapeSize() <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE(
            context_->GetNodeName(), "x", std::to_string(inputShape.GetShapeSize()).c_str(), "greater than 0");
        return ge::GRAPH_FAILED;
    }

    auto inputDesc = context_->GetInputDesc(MP3D_INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(
            context_->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(dtype).c_str(),
            "BFLOAT16, FLOAT16 or FLOAT32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2Arch35BaseTiling::ParseShapeAndFormat()
{
    auto inputX = context_->GetInputShape(MP3D_INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = Ops::NN::OpTiling::EnsureNotScalar(inputX->GetStorageShape());

    auto outX = context_->GetOutputShape(MP3D_OUTPUT_IDX_VAL);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = Ops::NN::OpTiling::EnsureNotScalar(outX->GetStorageShape());

    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);
    std::string inputFormatStr("NCDHW");
    const char* inputFormat = runtimeAttrs->GetAttrPointer<char>(MP3D_FORMAT_POS);
    if (inputFormat != nullptr) {
        inputFormatStr = inputFormat;
    }

    int d_dim = MP3D_DIM_D;
    int h_dim = MP3D_DIM_H;
    int w_dim = MP3D_DIM_W;

    if (inputFormatStr == "NCDHW") {
        inputData.inputFormat = ge::Format::FORMAT_NCDHW;
        inputData.batches = inputShape.GetDim(MP3D_DIM_N) * inputShape.GetDim(MP3D_DIM_C);
        inputData.nInput = inputShape.GetDim(MP3D_DIM_N);
        inputData.cInput = inputShape.GetDim(MP3D_DIM_C);
    } else {
        return ge::GRAPH_PARAM_INVALID;
    }

    if (outShape.GetDim(d_dim) < 1 || outShape.GetDim(h_dim) < 1 || outShape.GetDim(w_dim) < 1) {
        std::string dimMsg = "{" + std::to_string(outShape.GetDim(d_dim)) + ", " +
                             std::to_string(outShape.GetDim(h_dim)) + ", " + std::to_string(outShape.GetDim(w_dim)) +
                             "}";
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context_->GetNodeName(), "outShape", dimMsg.c_str(), "all axes of out must be greater than or equal to 1");
        return ge::GRAPH_FAILED;
    }

    inputData.inputShape = array<uint64_t, DHW_DIMS>{
        uint64_t(inputShape.GetDim(d_dim)), uint64_t(inputShape.GetDim(h_dim)), uint64_t(inputShape.GetDim(w_dim))};
    inputData.outShape = array<uint64_t, DHW_DIMS>{
        uint64_t(outShape.GetDim(d_dim)), uint64_t(outShape.GetDim(h_dim)), uint64_t(outShape.GetDim(w_dim))};

    auto outputIndicesDesc = context_->GetOutputDesc(MP3D_OUTPUT_IDX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputIndicesDesc);
    auto indicesDtype = outputIndicesDesc->GetDataType();
    OP_CHECK_IF(
        inputShape.GetDim(d_dim) * inputShape.GetDim(h_dim) * inputShape.GetDim(w_dim) >
                static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
            indicesDtype != ge::DT_INT64,
        OP_LOGI(
            context_->GetNodeName(),
            "The value of D*H*W exceeds INT32_MAX, the data type of indices should be DT_INT64"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2Arch35BaseTiling::ValidateOutputShape()
{
    auto outX = context_->GetOutputShape(MP3D_OUTPUT_IDX_VAL);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = Ops::NN::OpTiling::EnsureNotScalar(outX->GetStorageShape());

    auto indicesX = context_->GetOutputShape(MP3D_OUTPUT_IDX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesX);
    auto indicesShape = Ops::NN::OpTiling::EnsureNotScalar(indicesX->GetStorageShape());

    if (indicesShape != outShape) {
        std::string shapeMsg = Ops::Base::ToString(indicesShape) + " and " + Ops::Base::ToString(outShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "indicesShape and outShape", shapeMsg.c_str(),
            "The shape of indices must be the same as the shape of out");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2Arch35BaseTiling::ParseKernelStrideAttrs()
{
    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);

    int32_t dValue = 0;
    int32_t hValue = 0;
    int32_t wValue = 0;
    const gert::TypedContinuousVector<int64_t>* kernelSize = runtimeAttrs->GetListInt(MP3D_KERNEL_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    dValue = *(kernelSize->GetData());
    hValue = *(kernelSize->GetData() + 1);
    wValue = *(kernelSize->GetData() + MP3D_DIM_D);
    inputData.kernelSize = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    if (dValue <= 0 || hValue <= 0 || wValue <= 0) {
        std::string attrMsg =
            "{" + std::to_string(dValue) + ", " + std::to_string(hValue) + ", " + std::to_string(wValue) + "}";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "ksize", attrMsg.c_str(),
            "all values of ksize must be greater than or equal to 1");
        return ge::GRAPH_FAILED;
    }

    int32_t kdValue = dValue;
    int32_t khValue = hValue;
    int32_t kwValue = wValue;
    (void)kdValue;
    (void)khValue;
    (void)kwValue;

    const gert::TypedContinuousVector<int64_t>* stride = runtimeAttrs->GetListInt(MP3D_STRIDE_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stride);
    dValue = *(stride->GetData());
    hValue = *(stride->GetData() + 1);
    wValue = *(stride->GetData() + MP3D_DIM_D);
    inputData.stride = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    if (hValue <= 0 || wValue <= 0 || dValue <= 0) {
        std::string attrMsg =
            "{" + std::to_string(dValue) + ", " + std::to_string(hValue) + ", " + std::to_string(wValue) + "}";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "strides", attrMsg.c_str(),
            "all values of strides must be greater than or equal to 1");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2Arch35BaseTiling::ParsePadDilationAttrs()
{
    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);

    int32_t dValue = 0;
    int32_t hValue = 0;
    int32_t wValue = 0;
    const gert::TypedContinuousVector<int64_t>* padding = runtimeAttrs->GetListInt(MP3D_PADDING_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padding);
    dValue = *(padding->GetData());
    hValue = *(padding->GetData() + 1);
    wValue = *(padding->GetData() + MP3D_DIM_D);
    inputData.pad = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    if (hValue > static_cast<int32_t>(inputData.kernelSize[H_DIM]) / 2 ||
        wValue > static_cast<int32_t>(inputData.kernelSize[W_DIM]) / 2 ||
        dValue > static_cast<int32_t>(inputData.kernelSize[D_DIM]) / 2) {
        std::string attrMsg = "pad {" + std::to_string(dValue) + ", " + std::to_string(hValue) + ", " +
                              std::to_string(wValue) + "}, kernel_size {" +
                              std::to_string(inputData.kernelSize[D_DIM]) + ", " +
                              std::to_string(inputData.kernelSize[H_DIM]) + ", " +
                              std::to_string(inputData.kernelSize[W_DIM]) + "}";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "pads", attrMsg.c_str(),
            "each value of pads must be less than or equal to half of the corresponding kernel_size value");
        return ge::GRAPH_FAILED;
    }

    inputData.dilation = array<uint64_t, DHW_DIMS>{1, 1, 1};
    dValue = 1;
    hValue = 1;
    wValue = 1;
    const gert::TypedContinuousVector<int64_t>* dilation = runtimeAttrs->GetListInt(MP3D_DILATION_POS);
    if (dilation != nullptr) {
        dValue = *(dilation->GetData());
        hValue = *(dilation->GetData() + 1);
        wValue = *(dilation->GetData() + MP3D_DIM_D);
        inputData.dilation = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
        if (dValue <= 0 || hValue <= 0 || wValue <= 0) {
            std::string attrMsg =
                "{" + std::to_string(dValue) + ", " + std::to_string(hValue) + ", " + std::to_string(wValue) + "}";
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                context_->GetNodeName(), "dilation", attrMsg.c_str(),
                "all values of dilation must be greater than or equal to 1");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2Arch35BaseTiling::ParseCeilModeAndDtype()
{
    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);

    inputData.ceilMode = false;
    const bool* ceilModePtr = runtimeAttrs->GetAttrPointer<bool>(MP3D_CEIL_POS);
    if (ceilModePtr != nullptr) {
        inputData.ceilMode = *ceilModePtr;
    }

    int indexDtype = MP3D_TYPE_INT32;
    const int* indexDtypePtr = runtimeAttrs->GetAttrPointer<int>(MP3D_DTYPE_POS);
    if (indexDtypePtr != nullptr) {
        indexDtype = *indexDtypePtr;
    }
    switch (indexDtype) {
        case MP3D_TYPE_INT32:
            inputData.indexDtype = ge::DataType::DT_INT32;
            break;
        case MP3D_TYPE_INT64:
            inputData.indexDtype = ge::DataType::DT_INT64;
            break;
        default:
            inputData.indexDtype = ge::DataType::DT_INT32;
            break;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2Arch35BaseTiling::GetShapeAttrsInfo()
{
    ge::graphStatus ret = ValidatePlatformAndInput();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = ParseShapeAndFormat();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = ValidateOutputShape();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = ParseKernelStrideAttrs();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = ParsePadDilationAttrs();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = ParseCeilModeAndDtype();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling