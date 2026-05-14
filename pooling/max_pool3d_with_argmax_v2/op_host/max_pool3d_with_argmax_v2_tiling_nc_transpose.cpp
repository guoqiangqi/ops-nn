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
 * \file max_pool3d_with_argmax_v2_nc_transpose_tiling.cpp
 * \brief NC transpose tiling for arch35: optimized for large NC + small kernel scenarios
 */

#include <cctype>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_with_argmax_v2_nc_transpose_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "op_host/tiling_util.h"

namespace optiling
{
static constexpr int64_t FLOAT16_OR_BF16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t CACHE_LINE_SIZE = 128;
static constexpr int64_t TRANS_ALIGN = 16;

static constexpr int64_t NCDHW_DIMS = 5;
static constexpr int64_t INPUT_IDX_X = 0;
static constexpr int64_t KERNEL_POS = 0;
static constexpr int64_t STRIDE_POS = 1;
static constexpr int64_t PADDING_POS = 2;
static constexpr int64_t DILATION_POS = 3;
static constexpr int64_t CEIL_POS = 4;
static constexpr int64_t FORMAT_POS = 5;
static constexpr int64_t DTYPE_POS = 6;

static const int32_t MP_MAX_3D_DIM_ZERO = 0;
static const int32_t MP_MAX_3D_DIM_ONE = 1;
static const int32_t MP_MAX_3D_DIM_TWO = 2;
static const int32_t MP_MAX_3D_DIM_THREE = 3;
static const int32_t MP_MAX_3D_DIM_FOUR = 4;
static const int64_t MP_MAX_3D_TYPE_INT32 = 3;
static const int64_t MP_MAX_3D_TYPE_INT64 = 9;

static constexpr int64_t NC_TRANSPOSE_NO_PAD_KEY = 500001;
static constexpr int64_t NC_TRANSPOSE_PAD_KEY = 500002;
// Kernel volume threshold: only enable NC transpose for small kernels
static constexpr int64_t MAX_KERNEL_VOLUME = 32;
// Minimum NC to justify the transpose overhead
static constexpr int64_t MIN_NC_FOR_TRANSPOSE = 48 * 64;
static constexpr int64_t DILATION_THRESHOLD = 1;
static constexpr int64_t NUM_64 = 64;

static const gert::Shape g_vec_1_shape_nct = {1};

static const gert::Shape& EnsureNotScalarNct(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape_nct;
    }
    return in_shape;
}

ge::graphStatus MaxPool3DWithArgmaxV2NcTransposeTiling::GetPlatformInfo()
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
    OP_CHECK_IF(
        coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2NcTransposeTiling::GetShapeAttrsInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        return ge::GRAPH_PARAM_INVALID;
    }

    auto inputX = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = EnsureNotScalarNct(inputX->GetStorageShape());
    OP_CHECK_IF(inputShape.GetDimNum() != NCDHW_DIMS,
                OP_LOGE(context_->GetNodeName(),
                        "MaxPool3DWithArgmaxV2NcTranspose: input shape dim = %zu, should be 5",
                        inputShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputShape.GetShapeSize() <= 0,
                OP_LOGE(context_->GetNodeName(),
                        "MaxPool3DWithArgmaxV2NcTranspose: input shape size %ld <= 0",
                        inputShape.GetShapeSize()),
                return ge::GRAPH_FAILED);

    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        OP_LOGE(context_->GetNodeName(), "MaxPool3DWithArgmaxV2NcTranspose: invalid dtype");
        return ge::GRAPH_FAILED;
    }

    auto outX = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = EnsureNotScalarNct(outX->GetStorageShape());

    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);
    std::string inputFormatStr("NCDHW");
    const char* inputFormat = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    if (inputFormat != nullptr) {
        inputFormatStr = inputFormat;
    }
    if (inputFormatStr != "NCDHW") {
        return ge::GRAPH_PARAM_INVALID;
    }
    inputData.inputFormat = ge::Format::FORMAT_NCDHW;
    inputData.batches = inputShape.GetDim(MP_MAX_3D_DIM_ZERO) * inputShape.GetDim(MP_MAX_3D_DIM_ONE);
    inputData.nInput = inputShape.GetDim(MP_MAX_3D_DIM_ZERO);
    inputData.cInput = inputShape.GetDim(MP_MAX_3D_DIM_ONE);

    int d_dim = MP_MAX_3D_DIM_TWO;
    int h_dim = MP_MAX_3D_DIM_THREE;
    int w_dim = MP_MAX_3D_DIM_FOUR;

    inputData.inputShape =
        array<uint64_t, DHW_DIMS>{uint64_t(inputShape.GetDim(d_dim)), uint64_t(inputShape.GetDim(h_dim)),
                                  uint64_t(inputShape.GetDim(w_dim))};
    inputData.outShape =
        array<uint64_t, DHW_DIMS>{uint64_t(outShape.GetDim(d_dim)), uint64_t(outShape.GetDim(h_dim)),
                                  uint64_t(outShape.GetDim(w_dim))};

    int32_t dValue = 0;
    int32_t hValue = 0;
    int32_t wValue = 0;
    const gert::TypedContinuousVector<int64_t>* kernelSize = runtimeAttrs->GetListInt(KERNEL_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    dValue = *(kernelSize->GetData());
    hValue = *(kernelSize->GetData() + 1);
    wValue = *(kernelSize->GetData() + MP_MAX_3D_DIM_TWO);
    inputData.kernelSize = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    OP_CHECK_IF(
        dValue <= 0 || hValue <= 0 || wValue <= 0,
        OP_LOGE(context_->GetNodeName(),
                "MaxPool3DWithArgmaxV2NcTranspose: not support kernel shape [%d,%d,%d]", dValue, hValue, wValue),
        return ge::GRAPH_FAILED);

    const gert::TypedContinuousVector<int64_t>* stride = runtimeAttrs->GetListInt(STRIDE_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stride);
    dValue = *(stride->GetData());
    hValue = *(stride->GetData() + 1);
    wValue = *(stride->GetData() + MP_MAX_3D_DIM_TWO);
    inputData.stride = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    OP_CHECK_IF(
        hValue <= 0 || wValue <= 0 || dValue <= 0,
        OP_LOGE(context_->GetNodeName(),
                "MaxPool3DWithArgmaxV2NcTranspose: not support stride [%d,%d,%d]", dValue, hValue, wValue),
        return ge::GRAPH_FAILED);

    const gert::TypedContinuousVector<int64_t>* padding = runtimeAttrs->GetListInt(PADDING_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padding);
    dValue = *(padding->GetData());
    hValue = *(padding->GetData() + 1);
    wValue = *(padding->GetData() + MP_MAX_3D_DIM_TWO);
    inputData.pad = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};

    inputData.dilation = array<uint64_t, DHW_DIMS>{1, 1, 1};
    const gert::TypedContinuousVector<int64_t>* dilation = runtimeAttrs->GetListInt(DILATION_POS);
    if (dilation != nullptr) {
        dValue = *(dilation->GetData());
        hValue = *(dilation->GetData() + 1);
        wValue = *(dilation->GetData() + MP_MAX_3D_DIM_TWO);
        inputData.dilation = array<uint64_t, DHW_DIMS>{uint64_t(dValue), uint64_t(hValue), uint64_t(wValue)};
    }

    inputData.ceilMode = false;
    const bool* ceilModePtr = runtimeAttrs->GetAttrPointer<bool>(CEIL_POS);
    if (ceilModePtr != nullptr) {
        inputData.ceilMode = *ceilModePtr;
    }

    int indexDtype = 3;
    const int* indexDtypePtr = runtimeAttrs->GetAttrPointer<int>(DTYPE_POS);
    if (indexDtypePtr != nullptr) {
        indexDtype = *indexDtypePtr;
    }
    switch (indexDtype) {
        case MP_MAX_3D_TYPE_INT32:
            inputData.indexDtype = ge::DataType::DT_INT32;
            break;
        case MP_MAX_3D_TYPE_INT64:
            inputData.indexDtype = ge::DataType::DT_INT64;
            break;
        default:
            inputData.indexDtype = ge::DataType::DT_INT32;
            break;
    }
    return ge::GRAPH_SUCCESS;
}

void MaxPool3DWithArgmaxV2NcTransposeTiling::InitializationVars()
{
    baseData_.inputBytes = dtype == ge::DataType::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_OR_BF16_SIZE;
    baseData_.indexBytes = inputData.indexDtype == ge::DataType::DT_INT32 ? INT32_SIZE : INT64_SIZE;
    baseData_.availableUb = ubSize;
    baseData_.totalCoreNum = coreNum;
    baseData_.oneBlockNumT1 = Ops::Base::GetUbBlockSize(context_) / baseData_.inputBytes;
    baseData_.oneBlockNumT2 = Ops::Base::GetUbBlockSize(context_) / baseData_.indexBytes;
    baseData_.vlNumT1 = Ops::Base::GetVRegSize(context_) / baseData_.inputBytes;

    baseData_.padFront = inputData.pad[D_DIM];
    baseData_.padTop = inputData.pad[H_DIM];
    baseData_.padLeft = inputData.pad[W_DIM];
    baseData_.dInput = inputData.inputShape[D_DIM];
    baseData_.hInput = inputData.inputShape[H_DIM];
    baseData_.wInput = inputData.inputShape[W_DIM];
    baseData_.dOutput = inputData.outShape[D_DIM];
    baseData_.hOutput = inputData.outShape[H_DIM];
    baseData_.wOutput = inputData.outShape[W_DIM];
    baseData_.dStride = inputData.stride[D_DIM];
    baseData_.hStride = inputData.stride[H_DIM];
    baseData_.wStride = inputData.stride[W_DIM];
    baseData_.dKernel = inputData.kernelSize[D_DIM];
    baseData_.hKernel = inputData.kernelSize[H_DIM];
    baseData_.wKernel = inputData.kernelSize[W_DIM];
    baseData_.highAxisTotal = inputData.batches;
    baseData_.isPad = 0;
    if (baseData_.padTop != 0 || baseData_.padFront != 0 || baseData_.padLeft != 0) {
        baseData_.isPad = 1;
    }
    if (inputData.ceilMode && baseData_.isPad == 0) {
        if (((baseData_.wOutput - 1) * baseData_.wStride + baseData_.wKernel) != baseData_.wInput ||
            ((baseData_.hOutput - 1) * baseData_.hStride + baseData_.hKernel) != baseData_.hInput ||
            ((baseData_.dOutput - 1) * baseData_.dStride + baseData_.dKernel) != baseData_.dInput) {
            baseData_.isPad = 1;
        }
    }
}

bool MaxPool3DWithArgmaxV2NcTransposeTiling::IsCapable()
{
    // Only for NCDHW format, no dilation
    if (inputData.dilation[D_DIM] > DILATION_THRESHOLD || inputData.dilation[H_DIM] > DILATION_THRESHOLD ||
        inputData.dilation[W_DIM] > DILATION_THRESHOLD || inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }

    // Not support bf16: NC transpose kernel uses std::is_same<T1, float> to choose TransposeB32/B16,
    // and lacks bf16-specific handling (CastBF16ToF32 etc.) that other templates have.
    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    if (inputDesc->GetDataType() == ge::DataType::DT_BF16) {
        OP_LOGI(context_->GetNodeName(), "NcTranspose: bf16 not supported, fallback to other templates");
        return false;
    }

    // Only support int32 index dtype: kernel uses int32_t for argmax buffer and Cast to int32.
    auto outputDesc = context_->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    if (outputDesc->GetDataType() != ge::DataType::DT_INT32) {
        OP_LOGI(context_->GetNodeName(), "NcTranspose: only int32 index supported, got %d", outputDesc->GetDataType());
        return false;
    }

    InitializationVars();

    // Only for small kernel + large NC scenarios
    int64_t kernelVolume = baseData_.dKernel * baseData_.hKernel * baseData_.wKernel;
    if (kernelVolume > MAX_KERNEL_VOLUME) {
        return false;
    }
    if (baseData_.highAxisTotal < MIN_NC_FOR_TRANSPOSE) {
        return false;
    }

    // ncInner is fixed to vlNumT1 (the vector register length)
    splitData_.ncInner = baseData_.vlNumT1;
    // NC must be >= vlNumT1 / 2 to be worth transposing
    if (baseData_.highAxisTotal < splitData_.ncInner / DOUBLE) {
        return false;
    }

    // Check that the minimum tile (ncInner * 1 output per dim) fits in UB
    splitData_.dOutputInner = 1;
    splitData_.hOutputInner = 1;
    splitData_.wOutputInner = 1;
    DoBufferCalculate();
    if (splitData_.totalBufferSize > baseData_.availableUb) {
        return false;
    }

    // Delta value range check: delta is stored in T1 (fp16/bf16/fp32) precision.
    // For fp16/bf16, max representable value is ~65504. If max delta exceeds this,
    // the delta will overflow to Inf, causing incorrect argmax results after Cast.
    // Max delta = (dKernel-1)*hInput*wInput + (hKernel-1)*wInput + (wKernel-1)
    int64_t maxDelta = (baseData_.dKernel - 1) * baseData_.hInput * baseData_.wInput +
                       (baseData_.hKernel - 1) * baseData_.wInput + (baseData_.wKernel - 1);
    if (baseData_.inputBytes == FLOAT16_OR_BF16_SIZE && maxDelta > 65504) {
        OP_LOGI(context_->GetNodeName(),
                "NcTranspose: maxDelta=%ld exceeds fp16/bf16 range, fallback", maxDelta);
        return false;
    }

    OP_LOGI(context_->GetNodeName(),
            "NcTranspose IsCapable: NC=%ld, kernelVolume=%ld, vlNumT1=%ld, maxDelta=%ld",
            baseData_.highAxisTotal, kernelVolume, baseData_.vlNumT1, maxDelta);
    return true;
}

uint64_t MaxPool3DWithArgmaxV2NcTransposeTiling::GetTilingKey() const
{
    if (baseData_.isPad == 1) {
        return NC_TRANSPOSE_PAD_KEY;
    }
    return NC_TRANSPOSE_NO_PAD_KEY;
}

void MaxPool3DWithArgmaxV2NcTransposeTiling::DoBufferCalculate()
{
    // Input spatial dimensions for the current tile
    splitData_.dInputInner = (splitData_.dOutputInner - 1) * baseData_.dStride + baseData_.dKernel;
    splitData_.hInputInner = (splitData_.hOutputInner - 1) * baseData_.hStride + baseData_.hKernel;
    splitData_.wInputInner = (splitData_.wOutputInner - 1) * baseData_.wStride + baseData_.wKernel;

    int64_t wInputInnerAligned = Ops::Base::CeilAlign(splitData_.wInputInner, baseData_.oneBlockNumT1);
    int64_t ncInnerAligned = Ops::Base::CeilAlign(splitData_.ncInner, static_cast<int64_t>(TRANS_ALIGN));

    // inputBuffer: [ncInner, dInputInner, hInputInner, wInputInnerAligned] in T1 bytes
    splitData_.inputBufferSize =
        splitData_.ncInner * splitData_.dInputInner * splitData_.hInputInner * wInputInnerAligned * baseData_.inputBytes;

    // output spatial size (needed for transBuffer sizing)
    int64_t outputSpatialSize = splitData_.dOutputInner * splitData_.hOutputInner * splitData_.wOutputInner;
    int64_t outputSpatialAligned = Ops::Base::CeilAlign(outputSpatialSize, static_cast<int64_t>(TRANS_ALIGN));

    // transBuffer: after transpose [dInputInner * hInputInner * wInputInnerAligned, ncInnerAligned]
    // Also used in CopyOut to hold both transposed max and argmax simultaneously.
    // Must be large enough for: max(inputTranspose, outputMaxTranspose + outputArgmaxTranspose)
    int64_t inputTransSize =
        splitData_.dInputInner * splitData_.hInputInner * wInputInnerAligned * ncInnerAligned * baseData_.inputBytes;
    int64_t outputTransSize = ncInnerAligned * outputSpatialAligned * (baseData_.inputBytes + baseData_.indexBytes);
    splitData_.transBufferSize = std::max(inputTransSize, outputTransSize);

    // maxValueBuffer: [dOutputInner * hOutputInner * wOutputInner, ncInnerAligned] in T1 bytes (transposed layout)
    splitData_.maxValueBufferSize = outputSpatialAligned * ncInnerAligned * baseData_.inputBytes;

    // argmaxBuffer: [dOutputInner * hOutputInner * wOutputInner, ncInnerAligned] in int32 bytes (transposed layout)
    splitData_.argmaxBufferSize = outputSpatialAligned * ncInnerAligned * INT32_SIZE;

    // transIndexBuffer: used in GatherMaxArgmax for delta pre-compute.
    // Batch Cast now reuses transInputBuf_ as fp32 scratch, so no fp32Temp needed here.
    int64_t kernelVolume = baseData_.dKernel * baseData_.hKernel * baseData_.wKernel;
    int64_t deltaSlots = kernelVolume * baseData_.vlNumT1 * baseData_.inputBytes;
    splitData_.transIndexBufferSize = deltaSlots;

    // Total: inputBuffer (in que) + transBuffer (calc buf) + maxValueBuffer (out que) + argmaxBuffer (out que)
    //      + transIndexBuffer (dedicated argmax inverse-transpose buf)
    // Padding is handled by clipping kernel bounds in GatherMaxArgmax, no extra buffer needed.
    int64_t totalSize = splitData_.inputBufferSize + splitData_.transBufferSize +
                        splitData_.maxValueBufferSize + splitData_.argmaxBufferSize +
                        splitData_.transIndexBufferSize;
    splitData_.totalBufferSize = totalSize;
}

bool MaxPool3DWithArgmaxV2NcTransposeTiling::IsMeetTargetCoreNum() const
{
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(baseData_.dOutput, splitData_.dOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(baseData_.hOutput, splitData_.hOutputInner);
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(baseData_.wOutput, splitData_.wOutputInner);
    int64_t tmpNCOutputOuter = Ops::Base::CeilDiv(baseData_.highAxisTotal, splitData_.ncInner);
    return tmpWOutputOuter * tmpHOutputOuter * tmpDOutputOuter * tmpNCOutputOuter >= NUM_64;
}

bool MaxPool3DWithArgmaxV2NcTransposeTiling::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData_.totalBufferSize <= baseData_.availableUb;
}

void MaxPool3DWithArgmaxV2NcTransposeTiling::BinarySearch(int64_t start, int64_t end, int64_t* value)
{
    int64_t left = start;
    int64_t right = end;
    int64_t bestSplit = 1;

    while (left <= right) {
        int64_t mid = left + (right - left) / DOUBLE;
        *value = mid;
        if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
            bestSplit = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    *value = bestSplit;
}

bool MaxPool3DWithArgmaxV2NcTransposeTiling::TrySplitNC()
{
    // NC transpose template: ncInner is fixed to vlNumT1
    splitData_.ncInner = baseData_.vlNumT1;
    splitData_.dOutputInner = baseData_.dOutput;
    splitData_.hOutputInner = baseData_.hOutput;
    splitData_.wOutputInner = baseData_.wOutput;
    if (IsMeetUBSize()) {
        return true;
    }
    return false;
}

bool MaxPool3DWithArgmaxV2NcTransposeTiling::TrySplitD()
{
    splitData_.ncInner = baseData_.vlNumT1;
    splitData_.dOutputInner = 1;
    splitData_.hOutputInner = baseData_.hOutput;
    splitData_.wOutputInner = baseData_.wOutput;
    if (IsMeetUBSize()) {
        BinarySearch(1, baseData_.dOutput, &splitData_.dOutputInner);
        return true;
    }
    return false;
}

bool MaxPool3DWithArgmaxV2NcTransposeTiling::TrySplitH()
{
    splitData_.ncInner = baseData_.vlNumT1;
    splitData_.dOutputInner = 1;
    splitData_.hOutputInner = 1;
    splitData_.wOutputInner = baseData_.wOutput;
    // Try with relaxed core count: maximize spatial tile
    if (IsMeetUBSize()) {
        // Binary search for max hOutputInner (ignore core count)
        int64_t left = 1;
        int64_t right = baseData_.hOutput;
        int64_t bestH = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / DOUBLE;
            splitData_.hOutputInner = mid;
            if (IsMeetUBSize()) {
                bestH = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData_.hOutputInner = bestH;
        return true;
    }
    return false;
}

bool MaxPool3DWithArgmaxV2NcTransposeTiling::TrySplitW()
{
    splitData_.ncInner = baseData_.vlNumT1;
    splitData_.dOutputInner = 1;
    splitData_.hOutputInner = 1;
    splitData_.wOutputInner = 1;
    // Relax core count constraint: maximize wOutputInner to reduce CopyIn/CopyOut overhead
    if (IsMeetUBSize()) {
        // Binary search for max wOutputInner that fits in UB (ignore core count target)
        int64_t left = 1;
        int64_t right = baseData_.wOutput;
        int64_t bestW = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / DOUBLE;
            splitData_.wOutputInner = mid;
            if (IsMeetUBSize()) {
                bestW = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData_.wOutputInner = bestW;
        return true;
    }
    return false;
}

void MaxPool3DWithArgmaxV2NcTransposeTiling::SearchBestTiling()
{
    if (TrySplitNC()) {
        return;
    }
    if (TrySplitD()) {
        return;
    }
    if (TrySplitH()) {
        return;
    }
    if (TrySplitW()) {
        return;
    }
}

void MaxPool3DWithArgmaxV2NcTransposeTiling::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData_.wOutputOuter = Ops::Base::CeilDiv(baseData_.wOutput, splitData_.wOutputInner);
    int64_t tempWTail = baseData_.wOutput % splitData_.wOutputInner;
    splitData_.wOutputTail = tempWTail == 0 ? splitData_.wOutputInner : tempWTail;

    splitData_.hOutputOuter = Ops::Base::CeilDiv(baseData_.hOutput, splitData_.hOutputInner);
    int64_t tempHTail = baseData_.hOutput % splitData_.hOutputInner;
    splitData_.hOutputTail = tempHTail == 0 ? splitData_.hOutputInner : tempHTail;

    splitData_.dOutputOuter = Ops::Base::CeilDiv(baseData_.dOutput, splitData_.dOutputInner);
    int64_t tempDTail = baseData_.dOutput % splitData_.dOutputInner;
    splitData_.dOutputTail = tempDTail == 0 ? splitData_.dOutputInner : tempDTail;

    splitData_.ncOuter = Ops::Base::CeilDiv(baseData_.highAxisTotal, splitData_.ncInner);
    int64_t tempNcTail = baseData_.highAxisTotal % splitData_.ncInner;
    splitData_.ncTail = tempNcTail == 0 ? splitData_.ncInner : tempNcTail;
}

void MaxPool3DWithArgmaxV2NcTransposeTiling::DoBlockTiling()
{
    splitData_.totalBaseBlockNum =
        splitData_.ncOuter * splitData_.dOutputOuter * splitData_.hOutputOuter * splitData_.wOutputOuter;
    splitData_.normalCoreProcessNum =
        Ops::Base::CeilDiv(splitData_.totalBaseBlockNum, baseData_.totalCoreNum);
    splitData_.usedCoreNum =
        Ops::Base::CeilDiv(splitData_.totalBaseBlockNum, splitData_.normalCoreProcessNum);
    splitData_.tailCoreProcessNum =
        splitData_.totalBaseBlockNum - splitData_.normalCoreProcessNum * (splitData_.usedCoreNum - 1);
}

void MaxPool3DWithArgmaxV2NcTransposeTiling::SetTilingData()
{
    tilingData_->dInput = baseData_.dInput;
    tilingData_->hInput = baseData_.hInput;
    tilingData_->wInput = baseData_.wInput;
    tilingData_->dOutput = baseData_.dOutput;
    tilingData_->hOutput = baseData_.hOutput;
    tilingData_->wOutput = baseData_.wOutput;
    tilingData_->dKernel = baseData_.dKernel;
    tilingData_->hKernel = baseData_.hKernel;
    tilingData_->wKernel = baseData_.wKernel;
    tilingData_->dStride = baseData_.dStride;
    tilingData_->hStride = baseData_.hStride;
    tilingData_->wStride = baseData_.wStride;
    tilingData_->padFront = baseData_.padFront;
    tilingData_->padTop = baseData_.padTop;
    tilingData_->padLeft = baseData_.padLeft;
    tilingData_->ncInner = splitData_.ncInner;
    tilingData_->ncTail = splitData_.ncTail;
    tilingData_->ncOuter = splitData_.ncOuter;
    tilingData_->dOutputInner = splitData_.dOutputInner;
    tilingData_->dOutputTail = splitData_.dOutputTail;
    tilingData_->dOutputOuter = splitData_.dOutputOuter;
    tilingData_->hOutputInner = splitData_.hOutputInner;
    tilingData_->hOutputTail = splitData_.hOutputTail;
    tilingData_->hOutputOuter = splitData_.hOutputOuter;
    tilingData_->wOutputInner = splitData_.wOutputInner;
    tilingData_->wOutputTail = splitData_.wOutputTail;
    tilingData_->wOutputOuter = splitData_.wOutputOuter;
    tilingData_->normalCoreProcessNum = splitData_.normalCoreProcessNum;
    tilingData_->tailCoreProcessNum = splitData_.tailCoreProcessNum;
    tilingData_->usedCoreNum = splitData_.usedCoreNum;
    tilingData_->inputBufferSize = splitData_.inputBufferSize;
    tilingData_->transBufferSize = splitData_.transBufferSize;
    tilingData_->maxValueBufferSize = splitData_.maxValueBufferSize;
    tilingData_->argmaxBufferSize = splitData_.argmaxBufferSize;
    tilingData_->transIndexBufferSize = splitData_.transIndexBufferSize;
    tilingData_->isPad = baseData_.isPad;
}

ge::graphStatus MaxPool3DWithArgmaxV2NcTransposeTiling::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    OP_LOGI(context_->GetNodeName(),
            "NcTranspose tiling: ncInner=%ld, ncTail=%ld, ncOuter=%ld, "
            "dOut[%ld/%ld/%ld], hOut[%ld/%ld/%ld], wOut[%ld/%ld/%ld], "
            "usedCore=%ld, normalProc=%ld, tailProc=%ld, isPad=%ld, "
            "buf[input=%ld trans=%ld max=%ld argmax=%ld index=%ld total=%ld] availableUb=%ld",
            splitData_.ncInner, splitData_.ncTail, splitData_.ncOuter,
            splitData_.dOutputInner, splitData_.dOutputTail, splitData_.dOutputOuter,
            splitData_.hOutputInner, splitData_.hOutputTail, splitData_.hOutputOuter,
            splitData_.wOutputInner, splitData_.wOutputTail, splitData_.wOutputOuter,
            splitData_.usedCoreNum, splitData_.normalCoreProcessNum, splitData_.tailCoreProcessNum,
            baseData_.isPad,
            splitData_.inputBufferSize, splitData_.transBufferSize, splitData_.maxValueBufferSize,
            splitData_.argmaxBufferSize, splitData_.transIndexBufferSize, splitData_.totalBufferSize,
            baseData_.availableUb);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2NcTransposeTiling::PostTiling()
{
    context_->SetBlockDim(tilingData_->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

// Priority 0: same as Gather, but Gather's IsCapable excludes small-kernel+large-NC cases,
// so NC transpose will be the only matching template for those scenarios.
REGISTER_TILING_TEMPLATE("MaxPool3DWithArgmaxV2", MaxPool3DWithArgmaxV2NcTransposeTiling, 2);

}  // namespace optiling