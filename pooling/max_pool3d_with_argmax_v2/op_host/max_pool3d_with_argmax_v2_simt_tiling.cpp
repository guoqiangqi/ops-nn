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
 * \file max_pool3d_with_argmax_v2_simt_tiling.cpp
 * \brief
 */

#include <cctype>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_with_argmax_v2_simt_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "op_host/tiling_util.h"

using namespace ge;

namespace optiling{

bool MaxPool3DWithArgmaxV2TilingSIMT::IsCapable()
{
    return true;
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::GetShapeAttrsInfo()
{
    // Use base class for common platform and input validation
    ge::graphStatus ret = ValidatePlatformAndInput();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // SIMT-specific: supports both NCDHW and NDHWC formats
    auto runtimeAttrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);
    const char* data_format = runtimeAttrs->GetAttrPointer<char>(MP3D_FORMAT_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, data_format);
    inputData.data_format = data_format;
    std::transform(inputData.data_format.begin(), inputData.data_format.end(), inputData.data_format.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (!(inputData.data_format == "ndhwc" || inputData.data_format == "ncdhw")) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(context_->GetNodeName(), "data_format", data_format,
            "the value of data_format must be NDHWC or NCDHW");
        return ge::GRAPH_FAILED;
    }

    auto inputX = context_->GetInputShape(MP3D_INPUT_IDX_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = Ops::NN::OpTiling::EnsureNotScalar(inputX->GetStorageShape());

    auto outX = context_->GetOutputShape(MP3D_OUTPUT_IDX_VAL);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = Ops::NN::OpTiling::EnsureNotScalar(outX->GetStorageShape());

    auto indicesX = context_->GetOutputShape(MP3D_OUTPUT_IDX_INDICES);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, indicesX);
    auto indicesShape = Ops::NN::OpTiling::EnsureNotScalar(indicesX->GetStorageShape());

    if (inputShape.GetDimNum() != MP3D_NCDHW_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x",
            (std::to_string(inputShape.GetDimNum()) + "D").c_str(), std::to_string(MP3D_NCDHW_DIMS).c_str());
        return ge::GRAPH_FAILED;
    }

    if (inputData.data_format == "ndhwc") {
        nDimPos = MP3D_DIM_N;
        cDimPos = MP3D_DIM_W;
        dDimPos = MP3D_DIM_D;
        hDimPos = MP3D_DIM_H;
        wDimPos = MP3D_DIM_C;
    }
    inputData.inputShape =
        array<uint64_t, MP3D_NCDHW_DIMS>{uint64_t(inputShape.GetDim(nDimPos)), uint64_t(inputShape.GetDim(cDimPos)),
                                   uint64_t(inputShape.GetDim(dDimPos)), uint64_t(inputShape.GetDim(hDimPos)), uint64_t(inputShape.GetDim(wDimPos))};
    inputData.outShape =
        array<uint64_t, MP3D_NCDHW_DIMS>{uint64_t(inputShape.GetDim(nDimPos)), uint64_t(inputShape.GetDim(cDimPos)),
                                   uint64_t(outShape.GetDim(dDimPos)), uint64_t(outShape.GetDim(hDimPos)), uint64_t(outShape.GetDim(wDimPos))};
    auto inputDesc = context_->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x",
            ge::TypeUtils::DataTypeToSerialString(dtype).c_str(),
            "BF16, FLOAT16 or FLOAT");
        return ge::GRAPH_FAILED;
    }
    if (indicesShape != outShape) {
        std::string shapeMsg = Ops::Base::ToString(indicesShape) + " and " + Ops::Base::ToString(outShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "indicesShape and outShape", shapeMsg.c_str(),
            "The shape of indices must be the same as the shape of out.");
        return ge::GRAPH_FAILED;
    }

    // Parse kernel, stride, padding, dilation, ceilMode from runtime attrs
    const gert::TypedContinuousVector<int64_t>* kernelSize = runtimeAttrs->GetListInt(MP3D_KERNEL_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    int32_t kSizeD = *(kernelSize->GetData());
    int32_t kSizeH = *(kernelSize->GetData() + SIMT_H_LOCATION);
    int32_t kSizeW = *(kernelSize->GetData() + SIMT_W_LOCATION);
    inputData.kernelSize = array<uint64_t, DHW_DIMS>{uint64_t(kSizeD), uint64_t(kSizeH), uint64_t(kSizeW)};
    const gert::TypedContinuousVector<int64_t>* stride = runtimeAttrs->GetListInt(MP3D_STRIDE_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, stride);
    uint64_t strideD = *(stride->GetData());
    uint64_t strideH = *(stride->GetData() + SIMT_H_LOCATION);
    uint64_t strideW = *(stride->GetData() + SIMT_W_LOCATION);
    inputData.stride = array<uint64_t, DHW_DIMS>{strideD, strideH, strideW};
    const gert::TypedContinuousVector<int64_t>* padding = runtimeAttrs->GetListInt(MP3D_PADDING_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, padding);
    int32_t padsD = *(padding->GetData());
    int32_t padsH = *(padding->GetData() + SIMT_H_LOCATION);
    int32_t padsW = *(padding->GetData() + SIMT_W_LOCATION);
    if ((padsD * 2 > kSizeD || padsH * 2 > kSizeH || padsW * 2 > kSizeW)) {
        std::string attrMsg = "pad {" + std::to_string(padsD) + ", " + std::to_string(padsH) + ", " +
                              std::to_string(padsW) + "}, ksize {" + std::to_string(kSizeD) + ", " +
                              std::to_string(kSizeH) + ", " + std::to_string(kSizeW) + "}";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "pads", attrMsg.c_str(),
            "each value of pads must be less than or equal to half of the corresponding ksize value");
        return ge::GRAPH_FAILED;
    }
    inputData.pad = array<uint64_t, DHW_DIMS>{uint64_t(padsD), uint64_t(padsH), uint64_t(padsW)};
    const gert::TypedContinuousVector<int64_t>* dilation = runtimeAttrs->GetListInt(MP3D_DILATION_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, dilation);
    uint64_t dilationD = *(dilation->GetData());
    uint64_t dilationH = *(dilation->GetData() + SIMT_H_LOCATION);
    uint64_t dilationW = *(dilation->GetData() + SIMT_W_LOCATION);
    inputData.dilation =
        array<uint64_t, DHW_DIMS>{dilationD, dilationH, dilationW};
    inputData.ceilMode = *runtimeAttrs->GetAttrPointer<bool>(MP3D_CEIL_POS);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::DoOpTiling()
{
    tilingData_->nDim = inputData.inputShape[MP3D_DIM_N];
    tilingData_->cDim = inputData.inputShape[MP3D_DIM_C];
    tilingData_->dInDim = inputData.inputShape[MP3D_DIM_D];
    tilingData_->hInDim = inputData.inputShape[MP3D_DIM_H];
    tilingData_->wInDim = inputData.inputShape[MP3D_DIM_W];
    tilingData_->dOutDim = inputData.outShape[MP3D_DIM_D];
    tilingData_->hOutDim = inputData.outShape[MP3D_DIM_H];
    tilingData_->wOutDim = inputData.outShape[MP3D_DIM_W];
    tilingData_->kSizeD = inputData.kernelSize[D_DIM];
    tilingData_->kSizeH = inputData.kernelSize[H_DIM];
    tilingData_->kSizeW = inputData.kernelSize[W_DIM];
    tilingData_->stridesD = inputData.stride[D_DIM];
    tilingData_->stridesH = inputData.stride[H_DIM];
    tilingData_->stridesW = inputData.stride[W_DIM];
    tilingData_->padD = inputData.pad[D_DIM];
    tilingData_->padH = inputData.pad[H_DIM];
    tilingData_->padW = inputData.pad[W_DIM];
    tilingData_->dilationD = inputData.dilation[D_DIM];
    tilingData_->dilationH = inputData.dilation[H_DIM];
    tilingData_->dilationW = inputData.dilation[W_DIM];
    tilingData_->ceilMode = inputData.ceilMode;
    outputDataCount = tilingData_->nDim * tilingData_->cDim * tilingData_->dOutDim * tilingData_->hOutDim * tilingData_->wOutDim;
    int64_t threads = std::min(outputDataCount, SIMT_DEFAULT_THREAD_NUM);
    isThreadNum512 = tilingData_->kSizeD * tilingData_->kSizeH * tilingData_->kSizeW >= SIMT_KERNEL_SIZE_THRESHOLD && outputDataCount > SIMT_MAX_THREAD_NUM * coreNum;
    bool isFp32NoOverlap = (dtype == ge::DataType::DT_FLOAT);
    if (isFp32NoOverlap) {
        int64_t noOverlapCount = 0;
        for (int64_t dim = 0; dim < DHW_DIMS; dim++) {
            if (inputData.stride[dim] >= inputData.kernelSize[dim]) {
                noOverlapCount++;
            }
        }
        isFp32NoOverlap = (noOverlapCount == DHW_DIMS);
    }
    isFp32NoOverlap = isFp32NoOverlap && (outputDataCount > SIMT_MAX_THREAD_NUM * coreNum);
    isThreadNum512 = isThreadNum512 || isFp32NoOverlap;
    if (isThreadNum512) {
        threads = SIMT_MAX_THREAD_NUM;
    }
    int64_t blockNum = Ops::Base::CeilDiv(outputDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum));
    context_->SetBlockDim(blockNum);
    tilingData_->threadNums = threads;
    tilingData_->blockNums = blockNum;
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPool3DWithArgmaxV2TilingSIMT::GetTilingKey() const
{
    bool isNcdhw = (inputData.data_format == "ncdhw");
    bool isInt32 = (outputDataCount <= SIMT_MAX_INT32);
    bool isThreadNum256 = !isThreadNum512;

    int idx = (isNcdhw ? 0 : 1) * SIMT_ONE_TEMPLATE_NUM +
              (isInt32 ? 0 : 1) * SIMT_DATA_TYPE_NUM +
              (isThreadNum256 ? 0 : 1);

    static const uint64_t keyTable[SIMT_TWO_TEMPLATE_NUM] = {
        SIMT_NCDHW_TILING_KEY_INT32_T256,  // ncdhw, int32, 256
        SIMT_NCDHW_TILING_KEY_INT32_T512,  // ncdhw, int32, 512
        SIMT_NCDHW_TILING_KEY_INT64_T256,  // ncdhw, int64, 256
        SIMT_NCDHW_TILING_KEY_INT64_T256,  // ncdhw, int64, 256
        SIMT_NDHWC_TILING_KEY_INT32_T256,  // ndhwc, int32, 256
        SIMT_NDHWC_TILING_KEY_INT32_T512,  // ndhwc, int32, 512
        SIMT_NDHWC_TILING_KEY_INT64_T256,  // ndhwc, int64, 256
        SIMT_NDHWC_TILING_KEY_INT64_T256   // ndhwc, int64, 256
    };

    return keyTable[idx];
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::GetWorkspaceSize()
{
    auto sys_workspace = SIMT_SYS_WORKSPACE_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(sys_workspace);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2TilingSIMT::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

void MaxPool3DWithArgmaxV2TilingSIMT::DumpTilingInfo()
{
    std::string str;
    str += " threadNums:" + std::to_string(tilingData_->threadNums);
    str += " blockNums:" + std::to_string(tilingData_->blockNums);
    str += " nDim:" + std::to_string(tilingData_->nDim);
    str += " cDim:" + std::to_string(tilingData_->cDim);
    str += " dInDim:" + std::to_string(tilingData_->dInDim);
    str += " hInDim:" + std::to_string(tilingData_->hInDim);
    str += " wInDim:" + std::to_string(tilingData_->wInDim);
    str += " dOutDim:" + std::to_string(tilingData_->dOutDim);
    str += " hOutDim:" + std::to_string(tilingData_->hOutDim);
    str += " wOutDim:" + std::to_string(tilingData_->wOutDim);
    str += " kSizeD:" + std::to_string(tilingData_->kSizeD);
    str += " kSizeH:" + std::to_string(tilingData_->kSizeH);
    str += " kSizeW:" + std::to_string(tilingData_->kSizeW);
    str += " stridesD:" + std::to_string(tilingData_->stridesD);
    str += " stridesH:" + std::to_string(tilingData_->stridesH);
    str += " stridesW:" + std::to_string(tilingData_->stridesW);
    str += " padD:" + std::to_string(tilingData_->padD);
    str += " padH:" + std::to_string(tilingData_->padH);
    str += " padW:" + std::to_string(tilingData_->padW);
    str += " dilationD:" + std::to_string(tilingData_->dilationD);
    str += " dilationH:" + std::to_string(tilingData_->dilationH);
    str += " dilationW:" + std::to_string(tilingData_->dilationW);
    str += " ceilMode:" + std::to_string(tilingData_->ceilMode);
    OP_LOGI(context_, "%s", str.c_str());
}
REGISTER_TILING_TEMPLATE("MaxPool3DWithArgmaxV2", MaxPool3DWithArgmaxV2TilingSIMT, 4);
}  // namespace optiling