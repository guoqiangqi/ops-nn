/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_big_kernel_tiling.cpp
 * \brief NDHWC vector big-kernel tiling template for MaxPool3DGrad.
 *
 * Two-phase design (mirrors the SIMT fallback algorithm, vectorized over C):
 *  phase 1: per output window, recompute argmax into workspace (int32 DHW-flat index per channel);
 *  phase 2: per input position, accumulate grads of covering windows whose argmax points at it.
 */

#include "max_pool3d_grad_ndhwc_big_kernel_tiling.h"
#include <algorithm>

namespace optiling {
namespace {
constexpr int64_t NDHWC_N_POS = 0;
constexpr int64_t NDHWC_D_POS = 1;
constexpr int64_t NDHWC_H_POS = 2;
constexpr int64_t NDHWC_W_POS = 3;
constexpr int64_t NDHWC_C_POS = 4;
constexpr int64_t MAX_INT32_LIMIT = 2147483647;
constexpr int64_t UB_BLOCK_BYTES = 32;
constexpr int64_t MAX_STAGING_WINDOWS = 1024;
constexpr int64_t UB_RESERVE_BYTES = 64 * 1024;
static constexpr uint32_t BATCH_MODE = 1;
constexpr size_t PADS_SIZE = 6;
constexpr size_t NDBIG_DHW_DIMS = 3;

static const gert::Shape g_vec_1_shape = {1};

static const gert::Shape& EnsureNotScalar(const gert::Shape& inShape)
{
    if (inShape.IsScalar()) {
        return g_vec_1_shape;
    }
    return inShape;
}
} // namespace

bool MaxPool3DGradNDHWCBigKernelTiling::IsCapable()
{
    if (inputData.data_format != "ndhwc") {
        return false;
    }
    int64_t inputCount = static_cast<int64_t>(inputData.inputShape[N_DIM_]) * inputData.inputShape[C_DIM_] *
                         inputData.inputShape[D_DIM_] * inputData.inputShape[H_DIM_] * inputData.inputShape[W_DIM_];
    if (inputCount > MAX_INT32_LIMIT || gradsCount_ > MAX_INT32_LIMIT) {
        return false;
    }
    int64_t dtypeSize = ge::GetSizeByDataType(dtype);
    if (inputData.inputShape[C_DIM_] * dtypeSize % UB_BLOCK_BYTES != 0) {
        return false;
    }
    constexpr int64_t vRegBytes = 256;
    int64_t vRegElems = vRegBytes / dtypeSize;
    int64_t cDim = static_cast<int64_t>(inputData.inputShape[C_DIM_]);
    int64_t cAlign = (cDim + vRegElems - 1) / vRegElems * vRegElems;
    int64_t avail = ubSize - UB_RESERVE_BYTES;
    int64_t baseBytes = cAlign * (8 + dtypeSize);
    int64_t rowChunkBytes = cAlign * dtypeSize;
    if (avail < baseBytes + rowChunkBytes) {
        return false;
    }
    wFactor_ = (avail - baseBytes) / rowChunkBytes;
    int64_t wFactorCap = inputData.kernelSize[2] > 0 ? inputData.kernelSize[2] : 1;
    wFactor_ = wFactor_ < wFactorCap ? wFactor_ : wFactorCap;
    if (wFactor_ < 1) {
        wFactor_ = 1;
    }
    int64_t hChunkBytes = wFactor_ * cAlign * dtypeSize;
    hFactor_ = (avail - baseBytes - DOUB * hChunkBytes) / hChunkBytes;
    int64_t hFactorCap = inputData.kernelSize[1] > 0 ? inputData.kernelSize[1] : 1;
    hFactor_ = hFactor_ < hFactorCap ? hFactor_ : hFactorCap;
    if (hFactor_ < 1) {
        hFactor_ = 1;
    }
    int64_t rowBytes = hFactor_ * hChunkBytes;
    int64_t rowMaxBytes = rowBytes > cAlign * static_cast<int64_t>(sizeof(int32_t)) ?
                              rowBytes :
                              cAlign * static_cast<int64_t>(sizeof(int32_t));
    int64_t stageBudget = avail - baseBytes - DOUB * rowMaxBytes;
    onceArgmaxCnt_ = stageBudget / (cDim * static_cast<int64_t>(sizeof(int32_t)));
    if (onceArgmaxCnt_ < 1) {
        onceArgmaxCnt_ = 1;
    }
    if (onceArgmaxCnt_ > MAX_STAGING_WINDOWS) {
        onceArgmaxCnt_ = MAX_STAGING_WINDOWS;
    }
    int64_t needUb = baseBytes + DOUB * rowMaxBytes + onceArgmaxCnt_ * cDim * sizeof(int32_t);
    return needUb <= avail;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const Tiling4Pool3DGradCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
                    return ge::GRAPH_FAILED);
        coreNum = static_cast<int64_t>(compileInfoPtr->totalCoreNum);
        ubSize = static_cast<int64_t>(compileInfoPtr->maxUbSize);
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = static_cast<int64_t>(ubSizePlatform);
    }
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::GetShapeAttrsInfo()
{
    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);
    const char* dataFormat = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dataFormat);
    inputData.data_format = dataFormat;
    std::transform(inputData.data_format.begin(), inputData.data_format.end(), inputData.data_format.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (inputData.data_format != "ndhwc") {
        return ge::GRAPH_SUCCESS;
    }

    auto inputX = context_->GetInputShape(FIRPOS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = EnsureNotScalar(inputX->GetStorageShape());
    auto inputGrad = context_->GetInputShape(THIPOS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputGrad);
    auto gradShape = EnsureNotScalar(inputGrad->GetStorageShape());
    auto outX = context_->GetOutputShape(FIRPOS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = EnsureNotScalar(outX->GetStorageShape());
    if (inputShape.GetDimNum() != NCDHW_DIMS || gradShape.GetDimNum() != NCDHW_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM("MaxPool3DGrad", "x", std::to_string(inputShape.GetDimNum()).c_str(), "5");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < NCDHW_DIMS; i++) {
        if (inputShape.GetDim(i) == 0 || gradShape.GetDim(i) == 0 || outShape.GetDim(i) == 0) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON("MaxPool3DGrad", "x/orig_y/grads/y dims", "dim is zero",
                                                   "all dims must be positive");
            return ge::GRAPH_FAILED;
        }
    }

    inputData.inputShape = std::array<uint64_t, NCDHW_DIMS>{
        uint64_t(inputShape.GetDim(NDHWC_N_POS)), uint64_t(inputShape.GetDim(NDHWC_C_POS)),
        uint64_t(inputShape.GetDim(NDHWC_D_POS)), uint64_t(inputShape.GetDim(NDHWC_H_POS)),
        uint64_t(inputShape.GetDim(NDHWC_W_POS))};
    inputData.gradShape = std::array<uint64_t, NCDHW_DIMS>{
        uint64_t(gradShape.GetDim(NDHWC_N_POS)), uint64_t(gradShape.GetDim(NDHWC_C_POS)),
        uint64_t(gradShape.GetDim(NDHWC_D_POS)), uint64_t(gradShape.GetDim(NDHWC_H_POS)),
        uint64_t(gradShape.GetDim(NDHWC_W_POS))};
    inputData.outShape = std::array<uint64_t, NCDHW_DIMS>{
        uint64_t(outShape.GetDim(NDHWC_N_POS)), uint64_t(outShape.GetDim(NDHWC_C_POS)),
        uint64_t(outShape.GetDim(NDHWC_D_POS)), uint64_t(outShape.GetDim(NDHWC_H_POS)),
        uint64_t(outShape.GetDim(NDHWC_W_POS))};
    outShapeSize = outShape.GetShapeSize();
    gradsCount_ = static_cast<int64_t>(inputData.inputShape[N_DIM_]) * inputData.inputShape[C_DIM_] *
                  inputData.gradShape[D_DIM_] * inputData.gradShape[H_DIM_] * inputData.gradShape[W_DIM_];

    auto inputDesc = context_->GetInputDesc(FIRPOS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        std::string dtypeStr = std::to_string(static_cast<int32_t>(dtype));
        OP_LOGE_FOR_INVALID_DTYPE("MaxPool3DGrad", "x", dtypeStr.c_str(), "[DT_FLOAT, DT_FLOAT16, DT_BF16]");
        return ge::GRAPH_FAILED;
    }

    const gert::TypedContinuousVector<int64_t>* kernelSize = runtimeAttrs->GetListInt(KERNEL_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    inputData.kernelSize = std::array<uint64_t, NDBIG_DHW_DIMS>{uint64_t(kernelSize->GetData()[NDHWC_D_POS]),
                                                                uint64_t(kernelSize->GetData()[NDHWC_H_POS]),
                                                                uint64_t(kernelSize->GetData()[NDHWC_W_POS])};
    const gert::TypedContinuousVector<int64_t>* stride = runtimeAttrs->GetListInt(STRIDE_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stride);
    inputData.stride = std::array<uint64_t, NDBIG_DHW_DIMS>{uint64_t(stride->GetData()[NDHWC_D_POS]),
                                                            uint64_t(stride->GetData()[NDHWC_H_POS]),
                                                            uint64_t(stride->GetData()[NDHWC_W_POS])};
    if (kernelSize->GetSize() != NCDHW_DIMS || stride->GetSize() != NCDHW_DIMS) {
        OP_LOGE_FOR_INVALID_LISTSIZE("MaxPool3DGrad", "Length of ksize/strides",
                                     std::to_string(kernelSize->GetSize()).c_str(), "5");
        return ge::GRAPH_FAILED;
    }
    if (inputData.kernelSize[0] == 0 || inputData.kernelSize[1] == 0 || inputData.kernelSize[2] == 0 ||
        inputData.stride[0] == 0 || inputData.stride[1] == 0 || inputData.stride[2] == 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON("MaxPool3DGrad", "ksize/strides D,H,W", "some value is zero",
                                               "ksize and strides must be positive");
        return ge::GRAPH_FAILED;
    }

    const char* padMode = runtimeAttrs->GetAttrPointer<char>(PADDING_MODE_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padMode);
    std::string padModeStr = padMode;
    uint64_t padsD = 0;
    uint64_t padsH = 0;
    uint64_t padsW = 0;
    if (padModeStr == "SAME") {
        int64_t dPadNeed = std::max(int64_t{0}, int64_t((gradShape.GetDim(NDHWC_D_POS) - 1) * inputData.stride[0] +
                                                        inputData.kernelSize[0] - inputShape.GetDim(NDHWC_D_POS)));
        int64_t hPadNeed = std::max(int64_t{0}, int64_t((gradShape.GetDim(NDHWC_H_POS) - 1) * inputData.stride[1] +
                                                        inputData.kernelSize[1] - inputShape.GetDim(NDHWC_H_POS)));
        int64_t wPadNeed = std::max(int64_t{0}, int64_t((gradShape.GetDim(NDHWC_W_POS) - 1) * inputData.stride[2] +
                                                        inputData.kernelSize[2] - inputShape.GetDim(NDHWC_W_POS)));
        padsD = uint64_t(dPadNeed / DOUB);
        padsH = uint64_t(hPadNeed / DOUB);
        padsW = uint64_t(wPadNeed / DOUB);
    } else if (padModeStr == "CALCULATED") {
        auto padsList = runtimeAttrs->GetListInt(PADDING_POS);
        OP_CHECK_NULL_WITH_CONTEXT(context_, padsList);
        if (padsList->GetSize() != PADS_SIZE) {
            OP_LOGE_FOR_INVALID_LISTSIZE("MaxPool3DGrad", "Length of pads", std::to_string(padsList->GetSize()).c_str(),
                                         "6");
            return ge::GRAPH_FAILED;
        }
        auto padsVector = padsList->GetData();
        padsD = padsVector[0];
        padsH = padsVector[2];
        padsW = padsVector[4];
    }
    if (padsD * DOUB > inputData.kernelSize[0] || padsH * DOUB > inputData.kernelSize[1] ||
        padsW * DOUB > inputData.kernelSize[2]) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            "MaxPool3DGrad", "dPad, hPad, wPad",
            (std::to_string(padsD) + ", " + std::to_string(padsH) + ", " + std::to_string(padsW)).c_str(),
            "pad should be smaller than or equal to half of kernel size");
        return ge::GRAPH_FAILED;
    }
    inputData.pad = std::array<uint64_t, NDBIG_DHW_DIMS>{padsD, padsH, padsW};
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::DoOpTiling()
{
    int64_t argmaxTotal = static_cast<int64_t>(inputData.inputShape[N_DIM_]) * inputData.gradShape[D_DIM_] *
                          inputData.gradShape[H_DIM_] * inputData.gradShape[W_DIM_];
    tilingData_->argmaxBlockFactor = argmaxTotal / coreNum;
    tilingData_->argmaxBlockTail = argmaxTotal - tilingData_->argmaxBlockFactor * coreNum;
    tilingData_->argmaxCoreNum = tilingData_->argmaxBlockFactor == 0 ? tilingData_->argmaxBlockTail : coreNum;

    int64_t gradTotal = static_cast<int64_t>(inputData.inputShape[N_DIM_]) * inputData.inputShape[D_DIM_] *
                        inputData.inputShape[H_DIM_] * inputData.inputShape[W_DIM_];
    tilingData_->gradBlockFactor = gradTotal / coreNum;
    tilingData_->gradBlockTail = gradTotal - tilingData_->gradBlockFactor * coreNum;
    tilingData_->gradCoreNum = tilingData_->gradBlockFactor == 0 ? tilingData_->gradBlockTail : coreNum;

    tilingData_->usedCoreNum = std::max(tilingData_->argmaxCoreNum, tilingData_->gradCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::DoLibApiTiling()
{
    tilingData_->nDim = inputData.inputShape[N_DIM_];
    tilingData_->cDim = inputData.inputShape[C_DIM_];
    tilingData_->dInDim = inputData.inputShape[D_DIM_];
    tilingData_->hInDim = inputData.inputShape[H_DIM_];
    tilingData_->wInDim = inputData.inputShape[W_DIM_];
    tilingData_->dOutDim = inputData.gradShape[D_DIM_];
    tilingData_->hOutDim = inputData.gradShape[H_DIM_];
    tilingData_->wOutDim = inputData.gradShape[W_DIM_];
    tilingData_->kSizeD = inputData.kernelSize[0];
    tilingData_->kSizeH = inputData.kernelSize[1];
    tilingData_->kSizeW = inputData.kernelSize[2];
    tilingData_->stridesD = inputData.stride[0];
    tilingData_->stridesH = inputData.stride[1];
    tilingData_->stridesW = inputData.stride[2];
    tilingData_->padD = inputData.pad[0];
    tilingData_->padH = inputData.pad[1];
    tilingData_->padW = inputData.pad[2];
    tilingData_->wFactor = wFactor_;
    tilingData_->hFactor = hFactor_;
    tilingData_->onceArgmaxCnt = onceArgmaxCnt_;
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPool3DGradNDHWCBigKernelTiling::GetTilingKey() const { return GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0); }

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + static_cast<size_t>(gradsCount_) * sizeof(int32_t);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCBigKernelTiling::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(std::max(tilingData_->usedCoreNum, int64_t{1})));
    context_->SetScheduleMode(BATCH_MODE);
    if (sizeof(MaxPool3DGradNDHWCBigKernelTilingData) > context_->GetRawTilingData()->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void MaxPool3DGradNDHWCBigKernelTiling::DumpTilingInfo()
{
    std::string str;
    str += "nDim:" + std::to_string(tilingData_->nDim);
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
    str += " argmaxCoreNum:" + std::to_string(tilingData_->argmaxCoreNum);
    str += " gradCoreNum:" + std::to_string(tilingData_->gradCoreNum);
    str += " usedCoreNum:" + std::to_string(tilingData_->usedCoreNum);
    str += " wFactor:" + std::to_string(tilingData_->wFactor);
    str += " hFactor:" + std::to_string(tilingData_->hFactor);
    str += " onceArgmaxCnt:" + std::to_string(tilingData_->onceArgmaxCnt);
    OP_LOGI(context_, "%s", str.c_str());
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCBigKernelTiling, 4);

} // namespace optiling
