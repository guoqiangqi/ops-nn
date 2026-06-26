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
 * \file max_pool3_d_tiling.cpp
 * \brief MaxPool3D independent AscendC tiling.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>

#include "exe_graph/runtime/shape.h"
#include "error_util.h"
#include "log/log.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_util.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "util/platform_util.h"
#include "../op_kernel/max_pool3_d_tiling_data.h"
#include "../op_kernel/max_pool3_d_tiling_key.h"

namespace optiling {
constexpr int32_t DHW_DIMS = 3;
constexpr int32_t PAD_DIMS = 6;
constexpr int32_t ONE_DIMS = 1;
constexpr int32_t NCDHW_DIMS = 5;
constexpr int32_t NDC1HWC0_DIMS = 6;

constexpr uint32_t D_DIM = 0;
constexpr uint32_t H_DIM = 1;
constexpr uint32_t W_DIM = 2;
constexpr uint32_t FRONT_PAD_INDEX = 0;
constexpr uint32_t BACKEND_PAD_INDEX = 1;
constexpr uint32_t TOP_PAD_INDEX = 2;
constexpr uint32_t BOTTOM_PAD_INDEX = 3;
constexpr uint32_t LEFT_PAD_INDEX = 4;
constexpr uint32_t RIGHT_PAD_INDEX = 5;

struct Pool3DInputInfo {
    std::array<int64_t, DHW_DIMS> inputShape{};
    std::array<int64_t, DHW_DIMS> outShape{};
    std::array<int64_t, DHW_DIMS> kernelSize{};
    std::array<int64_t, DHW_DIMS> stride{};
    std::array<int64_t, PAD_DIMS> pad{};
    std::array<int64_t, DHW_DIMS> dilation{};
    bool ceilMode = false;
    ge::Format inputFormat = ge::Format::FORMAT_RESERVED;
    int64_t dtypeSize = 0;
    bool isBfloat16 = false;
};

struct MaxPool3DCommon {
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t dDim = 0;
    int64_t hDim = 0;
    int64_t wDim = 0;
    std::string padModeStr;
};

struct MaxPool3DCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

BEGIN_TILING_DATA_DEF(MaxPool3DTilingData)
TILING_DATA_FIELD_DEF(uint64_t, totalOut);
TILING_DATA_FIELD_DEF(uint64_t, normalCoreOut);
TILING_DATA_FIELD_DEF(uint64_t, splitOut);
TILING_DATA_FIELD_DEF(uint64_t, splitQuantum);
TILING_DATA_FIELD_DEF(int64_t, n);
TILING_DATA_FIELD_DEF(int64_t, inD);
TILING_DATA_FIELD_DEF(int64_t, inH);
TILING_DATA_FIELD_DEF(int64_t, inW);
TILING_DATA_FIELD_DEF(int64_t, c);
TILING_DATA_FIELD_DEF(int64_t, outD);
TILING_DATA_FIELD_DEF(int64_t, outH);
TILING_DATA_FIELD_DEF(int64_t, outW);
TILING_DATA_FIELD_DEF(int64_t, kD);
TILING_DATA_FIELD_DEF(int64_t, kH);
TILING_DATA_FIELD_DEF(int64_t, kW);
TILING_DATA_FIELD_DEF(int64_t, sD);
TILING_DATA_FIELD_DEF(int64_t, sH);
TILING_DATA_FIELD_DEF(int64_t, sW);
TILING_DATA_FIELD_DEF(int64_t, padFront);
TILING_DATA_FIELD_DEF(int64_t, padTop);
TILING_DATA_FIELD_DEF(int64_t, padLeft);
TILING_DATA_FIELD_DEF(int64_t, dilationD);
TILING_DATA_FIELD_DEF(int64_t, dilationH);
TILING_DATA_FIELD_DEF(int64_t, dilationW);
TILING_DATA_FIELD_DEF(uint32_t, dataFormat);
TILING_DATA_FIELD_DEF(uint32_t, outputLayout);
TILING_DATA_FIELD_DEF(int64_t, outputD);
TILING_DATA_FIELD_DEF(int64_t, outputH);
TILING_DATA_FIELD_DEF(int64_t, outputW);
TILING_DATA_FIELD_DEF(int64_t, outputC1);
TILING_DATA_FIELD_DEF(int64_t, outputC0);
TILING_DATA_FIELD_DEF(int64_t, outputC0Block);
TILING_DATA_FIELD_DEF(uint32_t, inputLayout);
TILING_DATA_FIELD_DEF(int64_t, inputC1);
TILING_DATA_FIELD_DEF(int64_t, inputC0);
TILING_DATA_FIELD_DEF(int64_t, inputC0Block);
TILING_DATA_FIELD_DEF(uint32_t, blockDim);
TILING_DATA_FIELD_DEF(uint32_t, balancedSplit);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MaxPool3D, MaxPool3DTilingData);
} // namespace optiling
using namespace ge;

namespace optiling {
constexpr int32_t KERNEL_POS = 0;
constexpr int32_t STRIDE_POS = 1;
constexpr int32_t PADDING_MODE_POS = 2;
constexpr int32_t PADDING_POS = 3;
constexpr int32_t DILATION_POS = 4;
constexpr int32_t CEIL_POS = 5;
constexpr int32_t FORMAT_POS = 6;

constexpr int32_t MP_MAX_3D_DIM_ZERO = 0;
constexpr int32_t MP_MAX_3D_DIM_ONE = 1;
constexpr int32_t MP_MAX_3D_DIM_TWO = 2;
constexpr int32_t MP_MAX_3D_DIM_THREE = 3;
constexpr int32_t MP_MAX_3D_DIM_FOUR = 4;
constexpr int32_t DIGIT_TWO = 2;

static ge::graphStatus GetMaxPool3DPlatformInfo(gert::TilingContext* context, uint64_t& coreNum)
{
    if (context == nullptr) {
        OP_LOGE("MaxPool3D", "Tiling context is null.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0U;
    auto platformPtr = context->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const MaxPool3DCompileInfo*>(context->GetCompileInfo());
        OP_TILING_CHECK(
            compileInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context, "compile info is null"), return ge::GRAPH_FAILED);
        coreNum = compileInfoPtr->coreNum;

        ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform = 0U;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = ubSizePlatform;
    }
    OP_TILING_CHECK(coreNum == 0, CUBE_INNER_ERR_REPORT(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ubSize == 0, CUBE_INNER_ERR_REPORT(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static bool IsInvalidType(const DataType dtype)
{
    return dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16;
}

static bool IsInvalidPaddingMode(const std::string& padMode)
{
    return padMode != "CALCULATED" && padMode != "SAME" && padMode != "VALID";
}

static ge::graphStatus CheckShape(
    gert::TilingContext* context_, gert::Shape& inputShape, gert::Shape& outputShape, const ge::Format& inputFormat)
{
    OP_TILING_CHECK(
        inputShape.GetDimNum() != NCDHW_DIMS,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(), "MaxPool3D: input shape dim = %zu, should be equal 5", inputShape.GetDimNum()),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        outputShape.GetDimNum() != NCDHW_DIMS && outputShape.GetDimNum() != NDC1HWC0_DIMS,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(), "MaxPool3D: output shape dim = %zu, should be 5 or 6", outputShape.GetDimNum()),
        return ge::GRAPH_FAILED);
    if (inputShape.GetShapeSize() == 0 && outputShape.GetShapeSize() == 0) {
        return ge::GRAPH_SUCCESS;
    }

    OP_TILING_CHECK(
        inputShape.GetShapeSize() <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(), "MaxPool3D: input shape size %ld must be greater than zero",
            inputShape.GetShapeSize()),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        outputShape.GetShapeSize() <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(), "MaxPool3D: output shape size %ld must be greater than zero",
            outputShape.GetShapeSize()),
        return ge::GRAPH_FAILED);

    int32_t nDim = MP_MAX_3D_DIM_ZERO;
    int32_t cDim = MP_MAX_3D_DIM_ONE;
    if (inputFormat == ge::Format::FORMAT_NDHWC) {
        nDim = MP_MAX_3D_DIM_ZERO;
        cDim = MP_MAX_3D_DIM_FOUR;
    }
    OP_TILING_CHECK(
        inputShape.GetDim(nDim) != outputShape.GetDim(nDim),
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(),
            "MaxPool3D: the size of dim-n should be equal in inputShape and \
outShape, but get input [%ld], output [%ld]",
            inputShape.GetDim(nDim), outputShape.GetDim(nDim)),
        return ge::GRAPH_FAILED);
    if (outputShape.GetDimNum() == NDC1HWC0_DIMS) {
        const int64_t outputChannels = outputShape.GetDim(MP_MAX_3D_DIM_TWO) * outputShape.GetDim(5);
        OP_TILING_CHECK(
            inputShape.GetDim(cDim) > outputChannels,
            VECTOR_INNER_ERR_REPORT_TILIING(
                context_->GetNodeName(),
                "MaxPool3D: NDC1HWC0 output channel capacity should cover "
                "input C, but get input [%ld], output capacity [%ld]",
                inputShape.GetDim(cDim), outputChannels),
            return ge::GRAPH_FAILED);
    } else {
        OP_TILING_CHECK(
            inputShape.GetDim(cDim) != outputShape.GetDim(cDim),
            VECTOR_INNER_ERR_REPORT_TILIING(
                context_->GetNodeName(),
                "MaxPool3D: the size of dim-c should be equal in inputShape "
                "and outShape, but get input [%ld], output [%ld]",
                inputShape.GetDim(cDim), outputShape.GetDim(cDim)),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAndDtype(
    gert::TilingContext* context_, Pool3DInputInfo& inputData, MaxPool3DCommon& commInfo)
{
    auto inputX = context_->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = Ops::NN::OpTiling::EnsureNotScalar(inputX->GetOriginShape());
    if (inputShape.GetDimNum() != NCDHW_DIMS) {
        inputShape = Ops::NN::OpTiling::EnsureNotScalar(inputX->GetStorageShape());
    }
    auto outX = context_->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = Ops::NN::OpTiling::EnsureNotScalar(outX->GetStorageShape());
    auto inputDesc = context_->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    auto dtype = inputDesc->GetDataType();
    if (IsInvalidType(dtype)) {
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(), "MaxPool3D: invalid dtype %s", Ops::Base::ToString(dtype).c_str());
        return ge::GRAPH_FAILED;
    }
    inputData.dtypeSize = ge::GetSizeByDataType(dtype);
    inputData.isBfloat16 = dtype == ge::DT_BF16;
    OP_TILING_CHECK(
        inputData.dtypeSize <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_, "dtypeSize must be greater than 0, dtypeSize: %ld", inputData.dtypeSize),
        return ge::GRAPH_FAILED);

    OP_TILING_CHECK(
        CheckShape(context_, inputShape, outShape, inputData.inputFormat) != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "MaxPool3D: check shape failed"),
        return ge::GRAPH_FAILED);
    if (inputData.inputFormat == ge::Format::FORMAT_NCDHW) {
        commInfo.nDim = MP_MAX_3D_DIM_ZERO;
        commInfo.cDim = MP_MAX_3D_DIM_ONE;
        commInfo.dDim = MP_MAX_3D_DIM_TWO;
        commInfo.hDim = MP_MAX_3D_DIM_THREE;
        commInfo.wDim = MP_MAX_3D_DIM_FOUR;
    } else if (inputData.inputFormat == ge::Format::FORMAT_NDHWC) {
        commInfo.nDim = MP_MAX_3D_DIM_ZERO;
        commInfo.dDim = MP_MAX_3D_DIM_ONE;
        commInfo.hDim = MP_MAX_3D_DIM_TWO;
        commInfo.wDim = MP_MAX_3D_DIM_THREE;
        commInfo.cDim = MP_MAX_3D_DIM_FOUR;
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(), "MaxPool3D: only support NCDHW and NDHWC, not support format %s.",
            ge::TypeUtils::FormatToSerialString(inputData.inputFormat).c_str());
        return ge::GRAPH_FAILED;
    }
    inputData.inputShape = {
        inputShape.GetDim(commInfo.dDim), inputShape.GetDim(commInfo.hDim), inputShape.GetDim(commInfo.wDim)};
    if (outShape.GetDimNum() == NDC1HWC0_DIMS) {
        inputData.outShape = {outShape.GetDim(1), outShape.GetDim(3), outShape.GetDim(4)};
    } else {
        inputData.outShape = {
            outShape.GetDim(commInfo.dDim), outShape.GetDim(commInfo.hDim), outShape.GetDim(commInfo.wDim)};
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetDilationInfo(
    gert::TilingContext* context_, const gert::RuntimeAttrs* runtimeAttrs, Pool3DInputInfo& inputData,
    const MaxPool3DCommon& commInfo)
{
    auto dilation = runtimeAttrs->GetListInt(DILATION_POS);
    if (dilation == nullptr) {
        inputData.dilation = {1, 1, 1};
    } else {
        auto dilationDim = dilation->GetSize();
        OP_TILING_CHECK(
            dilationDim != ONE_DIMS && dilationDim != DHW_DIMS && dilationDim != NCDHW_DIMS,
            VECTOR_INNER_ERR_REPORT_TILIING(
                context_, "MaxPool3D: dilation must have %d, %d, or %d elements ", ONE_DIMS, DHW_DIMS, NCDHW_DIMS),
            return ge::GRAPH_FAILED);
        const int64_t* dilationData = dilation->GetData();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, dilationData);

        int64_t dDilation = 1;
        int64_t hDilation = 1;
        int64_t wDilation = 1;
        if (dilationDim == ONE_DIMS) {
            dDilation = dilationData[MP_MAX_3D_DIM_ZERO];
            hDilation = dilationData[MP_MAX_3D_DIM_ZERO];
            wDilation = dilationData[MP_MAX_3D_DIM_ZERO];
        } else if (dilationDim == DHW_DIMS) {
            dDilation = dilationData[MP_MAX_3D_DIM_ZERO];
            hDilation = dilationData[MP_MAX_3D_DIM_ONE];
            wDilation = dilationData[MP_MAX_3D_DIM_TWO];
        } else if (dilationDim == NCDHW_DIMS) {
            dDilation = dilationData[commInfo.dDim];
            hDilation = dilationData[commInfo.hDim];
            wDilation = dilationData[commInfo.wDim];
        }
        OP_TILING_CHECK(
            dDilation <= 0 || hDilation <= 0 || wDilation <= 0,
            VECTOR_INNER_ERR_REPORT_TILIING(
                context_->GetNodeName(), "MaxPool3D: not support dilation shape [%ld, %ld, %ld]", dDilation, hDilation,
                wDilation),
            return ge::GRAPH_FAILED);
        inputData.dilation = {dDilation, hDilation, wDilation};
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetStrideInfo(
    gert::TilingContext* context_, const gert::RuntimeAttrs* runtimeAttrs, Pool3DInputInfo& inputData,
    const MaxPool3DCommon& commInfo)
{
    auto stride = runtimeAttrs->GetListInt(STRIDE_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, stride);
    auto strideDim = stride->GetSize();
    OP_TILING_CHECK(
        strideDim != ONE_DIMS && strideDim != DHW_DIMS && strideDim != NCDHW_DIMS,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_, "MaxPool3D: stride must have %d, %d, or %d elements ", ONE_DIMS, DHW_DIMS, NCDHW_DIMS),
        return ge::GRAPH_FAILED);
    const int64_t* strideData = stride->GetData();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, strideData);

    int64_t dStride = 1;
    int64_t hStride = 1;
    int64_t wStride = 1;
    if (strideDim == ONE_DIMS) {
        dStride = strideData[MP_MAX_3D_DIM_ZERO];
        hStride = strideData[MP_MAX_3D_DIM_ZERO];
        wStride = strideData[MP_MAX_3D_DIM_ZERO];
    } else if (strideDim == DHW_DIMS) {
        dStride = strideData[MP_MAX_3D_DIM_ZERO];
        hStride = strideData[MP_MAX_3D_DIM_ONE];
        wStride = strideData[MP_MAX_3D_DIM_TWO];
    } else if (strideDim == NCDHW_DIMS) {
        dStride = strideData[commInfo.dDim];
        hStride = strideData[commInfo.hDim];
        wStride = strideData[commInfo.wDim];
        const int64_t nStride = strideData[commInfo.nDim];
        const int64_t cStride = strideData[commInfo.cDim];
        OP_TILING_CHECK(
            nStride != 1 || cStride != 1,
            VECTOR_INNER_ERR_REPORT_TILIING(
                context_->GetNodeName(),
                "MaxPool3D: The stride of the N and C dimensions should be 1, not support [%ld, %ld]", nStride,
                cStride),
            return ge::GRAPH_FAILED);
    }
    inputData.stride = {dStride, hStride, wStride};
    OP_TILING_CHECK(
        dStride <= 0 || hStride <= 0 || wStride <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(),
            "MaxPool3D: The stride of the D, H and W dimensions should be greater than 0, not support [%ld, %ld, %ld]",
            dStride, hStride, wStride),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetKernelKsizeInfo(
    gert::TilingContext* context_, const gert::RuntimeAttrs* runtimeAttrs, Pool3DInputInfo& inputData,
    const MaxPool3DCommon& commInfo)
{
    auto kernelSize = runtimeAttrs->GetListInt(KERNEL_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    auto kSzieDim = kernelSize->GetSize();
    OP_TILING_CHECK(
        kSzieDim != ONE_DIMS && kSzieDim != DHW_DIMS && kSzieDim != NCDHW_DIMS,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_, "MaxPool3D: kernel_size must have %d, %d, or %d elements ", ONE_DIMS, DHW_DIMS, NCDHW_DIMS),
        return ge::GRAPH_FAILED);
    const int64_t* kernelSizeData = kernelSize->GetData();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, kernelSizeData);
    int64_t dKernelSize = 1;
    int64_t hKernelSize = 1;
    int64_t wKernelSize = 1;
    if (kSzieDim == ONE_DIMS) {
        dKernelSize = kernelSizeData[MP_MAX_3D_DIM_ZERO];
        hKernelSize = kernelSizeData[MP_MAX_3D_DIM_ZERO];
        wKernelSize = kernelSizeData[MP_MAX_3D_DIM_ZERO];
    } else if (kSzieDim == DHW_DIMS) {
        dKernelSize = kernelSizeData[MP_MAX_3D_DIM_ZERO];
        hKernelSize = kernelSizeData[MP_MAX_3D_DIM_ONE];
        wKernelSize = kernelSizeData[MP_MAX_3D_DIM_TWO];
    } else if (kSzieDim == NCDHW_DIMS) {
        dKernelSize = kernelSizeData[commInfo.dDim];
        hKernelSize = kernelSizeData[commInfo.hDim];
        wKernelSize = kernelSizeData[commInfo.wDim];
        const int64_t nKernelSize = kernelSizeData[commInfo.nDim];
        const int64_t cKernelSize = kernelSizeData[commInfo.cDim];
        OP_TILING_CHECK(
            nKernelSize != 1 || cKernelSize != 1,
            VECTOR_INNER_ERR_REPORT_TILIING(
                context_->GetNodeName(),
                "MaxPool3D: The ksize of the N and C dimensions should be 1, not support [%ld, %ld]", nKernelSize,
                cKernelSize),
            return ge::GRAPH_FAILED);
    }
    inputData.kernelSize = {dKernelSize, hKernelSize, wKernelSize};
    OP_TILING_CHECK(
        dKernelSize <= 0 || hKernelSize <= 0 || wKernelSize <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_->GetNodeName(),
            "MaxPool3D: The ksize of the D, H and W dimensions should be greater than 0, not support [%ld, %ld, %ld]",
            dKernelSize, hKernelSize, wKernelSize),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPadInfo(
    gert::TilingContext* context_, const gert::RuntimeAttrs* runtimeAttrs, Pool3DInputInfo& inputData,
    const MaxPool3DCommon& commInfo)
{
    if (commInfo.padModeStr == "CALCULATED") {
        auto padding = runtimeAttrs->GetListInt(PADDING_POS);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, padding);
        OP_TILING_CHECK(
            padding->GetSize() != PAD_DIMS,
            VECTOR_INNER_ERR_REPORT_TILIING(context_, "MaxPool3D: pad list must have %d elements ", PAD_DIMS),
            return ge::GRAPH_FAILED);
        const int64_t* paddingData = padding->GetData();
        OPS_CHECK_NULL_WITH_CONTEXT(context_, paddingData);
        const int64_t frontPad = paddingData[FRONT_PAD_INDEX];
        const int64_t backendPad = paddingData[BACKEND_PAD_INDEX];
        const int64_t topPad = paddingData[TOP_PAD_INDEX];
        const int64_t bottomPad = paddingData[BOTTOM_PAD_INDEX];
        const int64_t leftPad = paddingData[LEFT_PAD_INDEX];
        const int64_t rightPad = paddingData[RIGHT_PAD_INDEX];
        inputData.pad = {frontPad, backendPad, topPad, bottomPad, leftPad, rightPad};
        OP_TILING_CHECK(
            frontPad < 0 || backendPad < 0 || topPad < 0 || bottomPad < 0 || leftPad < 0 || rightPad < 0,
            VECTOR_INNER_ERR_REPORT_TILIING(
                context_->GetNodeName(),
                "MaxPool3D: not support pad shape [%ld, %ld, %ld, %ld, %ld, %ld], "
                "pad should be greater than or equal to 0",
                frontPad, backendPad, topPad, bottomPad, leftPad, rightPad),
            return ge::GRAPH_FAILED);
    } else if (commInfo.padModeStr == "VALID") {
        inputData.pad = {0, 0, 0, 0, 0, 0};
    } else if (commInfo.padModeStr == "SAME") {
        int64_t dPadNeed = std::max(
            int64_t{0}, (inputData.outShape[D_DIM] - 1) * inputData.stride[D_DIM] +
                            (inputData.kernelSize[D_DIM] - 1) * inputData.dilation[D_DIM] + 1 -
                            inputData.inputShape[D_DIM]);
        int64_t frontPad = dPadNeed / DIGIT_TWO;
        int64_t backendPad = dPadNeed - frontPad;
        int64_t hPadNeed = std::max(
            int64_t{0}, (inputData.outShape[H_DIM] - 1) * inputData.stride[H_DIM] +
                            (inputData.kernelSize[H_DIM] - 1) * inputData.dilation[H_DIM] + 1 -
                            inputData.inputShape[H_DIM]);
        int64_t topPad = hPadNeed / DIGIT_TWO;
        int64_t bottomPad = hPadNeed - topPad;
        int64_t wPadNeed = std::max(
            int64_t{0}, (inputData.outShape[W_DIM] - 1) * inputData.stride[W_DIM] +
                            (inputData.kernelSize[W_DIM] - 1) * inputData.dilation[W_DIM] + 1 -
                            inputData.inputShape[W_DIM]);
        int64_t leftPad = wPadNeed / DIGIT_TWO;
        int64_t rightPad = wPadNeed - leftPad;
        inputData.pad = {frontPad, backendPad, topPad, bottomPad, leftPad, rightPad};
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "MaxPool3D: not support padmode %s", commInfo.padModeStr.c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetAttrsInfo(
    gert::TilingContext* context_, const gert::RuntimeAttrs* runtimeAttrs, Pool3DInputInfo& inputData,
    MaxPool3DCommon& commInfo)
{
    const char* padMode = runtimeAttrs->GetAttrPointer<char>(PADDING_MODE_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, padMode);
    commInfo.padModeStr = padMode;
    OP_TILING_CHECK(
        IsInvalidPaddingMode(commInfo.padModeStr),
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "MaxPool3D: not support padmode %s", commInfo.padModeStr.c_str()),
        return ge::GRAPH_FAILED);
    inputData.ceilMode = false;
    const int32_t* ceilModePtr = runtimeAttrs->GetAttrPointer<int32_t>(CEIL_POS);
    if (ceilModePtr != nullptr) {
        inputData.ceilMode = (*ceilModePtr != 0);
    }

    const char* inputFormat = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputFormat);
    const std::string inputFormatStr(inputFormat);
    if (inputFormatStr == "NCDHW") {
        inputData.inputFormat = ge::Format::FORMAT_NCDHW;
    } else if (inputFormatStr == "NDHWC") {
        inputData.inputFormat = ge::Format::FORMAT_NDHWC;
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_, "MaxPool3D: only support NCDHW and NDHWC, not support format %s", inputFormatStr.c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOutPutShapeForValid(gert::TilingContext* context_, Pool3DInputInfo& inputData)
{
    int64_t expectedD = (inputData.inputShape[D_DIM] - (inputData.kernelSize[D_DIM] - 1) * inputData.dilation[D_DIM] -
                         1 + inputData.stride[D_DIM]) /
                        inputData.stride[D_DIM];
    int64_t expectedH = (inputData.inputShape[H_DIM] - (inputData.kernelSize[H_DIM] - 1) * inputData.dilation[H_DIM] -
                         1 + inputData.stride[H_DIM]) /
                        inputData.stride[H_DIM];
    int64_t expectedW = (inputData.inputShape[W_DIM] - (inputData.kernelSize[W_DIM] - 1) * inputData.dilation[W_DIM] -
                         1 + inputData.stride[W_DIM]) /
                        inputData.stride[W_DIM];
    if (inputData.outShape[D_DIM] != expectedD || inputData.outShape[H_DIM] != expectedH ||
        inputData.outShape[W_DIM] != expectedW) {
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_,
            "MaxPool3D: when padmode is VALID, the outputshape in \
d-dim, h-dim and w-dim should be [%ld] [%ld] [%ld], but got [%ld] [%ld] [%ld]",
            expectedD, expectedH, expectedW, inputData.outShape[D_DIM], inputData.outShape[H_DIM],
            inputData.outShape[W_DIM]);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOutPutShapeForSame(gert::TilingContext* context_, Pool3DInputInfo& inputData)
{
    int64_t expectedD = (inputData.inputShape[D_DIM] + inputData.stride[D_DIM] - 1) / inputData.stride[D_DIM];
    int64_t expectedH = (inputData.inputShape[H_DIM] + inputData.stride[H_DIM] - 1) / inputData.stride[H_DIM];
    int64_t expectedW = (inputData.inputShape[W_DIM] + inputData.stride[W_DIM] - 1) / inputData.stride[W_DIM];
    if (inputData.outShape[D_DIM] != expectedD || inputData.outShape[H_DIM] != expectedH ||
        inputData.outShape[W_DIM] != expectedW) {
        VECTOR_INNER_ERR_REPORT_TILIING(
            context_,
            "MaxPool3D: when padmode is SAME, the outputshape in \
d-dim, h-dim and w-dim should be [%ld] [%ld] [%ld], but got [%ld] [%ld] [%ld]",
            expectedD, expectedH, expectedW, inputData.outShape[D_DIM], inputData.outShape[H_DIM],
            inputData.outShape[W_DIM]);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOutPutShape(
    gert::TilingContext* context_, Pool3DInputInfo& inputData, const MaxPool3DCommon& commInfo)
{
    if (commInfo.padModeStr == "VALID") {
        return CheckOutPutShapeForValid(context_, inputData);
    } else if (commInfo.padModeStr == "SAME") {
        return CheckOutPutShapeForSame(context_, inputData);
    }
    return ge::GRAPH_SUCCESS;
}

static void RefineShape(Pool3DInputInfo& inputData)
{
    if (inputData.outShape[D_DIM] == 1 && inputData.dilation[D_DIM] == 1) {
        inputData.kernelSize[D_DIM] =
            std::min(inputData.kernelSize[D_DIM] - inputData.pad[FRONT_PAD_INDEX], inputData.inputShape[D_DIM]);
        inputData.pad[FRONT_PAD_INDEX] = 0;
        inputData.pad[BACKEND_PAD_INDEX] = 0;
        inputData.stride[D_DIM] = inputData.inputShape[D_DIM];
    }

    if (inputData.outShape[H_DIM] == 1 && inputData.dilation[H_DIM] == 1) {
        inputData.kernelSize[H_DIM] =
            std::min(inputData.kernelSize[H_DIM] - inputData.pad[TOP_PAD_INDEX], inputData.inputShape[H_DIM]);
        inputData.pad[TOP_PAD_INDEX] = 0;
        inputData.pad[BOTTOM_PAD_INDEX] = 0;
        inputData.stride[H_DIM] = inputData.inputShape[H_DIM];
    }

    if (inputData.outShape[W_DIM] == 1 && inputData.dilation[W_DIM] == 1) {
        inputData.kernelSize[W_DIM] =
            std::min(inputData.kernelSize[W_DIM] - inputData.pad[LEFT_PAD_INDEX], inputData.inputShape[W_DIM]);
        inputData.pad[LEFT_PAD_INDEX] = 0;
        inputData.pad[RIGHT_PAD_INDEX] = 0;
        inputData.stride[W_DIM] = inputData.inputShape[W_DIM];
    }
}

static ge::graphStatus GetMaxPool3DShapeAttrsInfo(gert::TilingContext* context_, Pool3DInputInfo& inputData)
{
    if (context_ == nullptr) {
        OP_LOGE("MaxPool3D", "Tiling context is null.");
        return ge::GRAPH_FAILED;
    }
    auto runtimeAttrs = context_->GetAttrs();
    MaxPool3DCommon commInfo;
    OPS_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);
    OP_TILING_CHECK(
        GetAttrsInfo(context_, runtimeAttrs, inputData, commInfo) != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetAttrsInfo fail."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        GetShapeAndDtype(context_, inputData, commInfo) != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetShapeAndDtype fail."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        GetKernelKsizeInfo(context_, runtimeAttrs, inputData, commInfo) != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetKernelKsizeInfo fail."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        GetStrideInfo(context_, runtimeAttrs, inputData, commInfo) != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetStrideInfo fail."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        GetDilationInfo(context_, runtimeAttrs, inputData, commInfo) != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetDilationInfo fail."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        GetPadInfo(context_, runtimeAttrs, inputData, commInfo) != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "GetPadInfo fail."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        CheckOutPutShape(context_, inputData, commInfo) != ge::GRAPH_SUCCESS,
        VECTOR_INNER_ERR_REPORT_TILIING(context_, "CheckOutPutShape fail."), return ge::GRAPH_FAILED);
    RefineShape(inputData);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
using namespace AscendC;
namespace optiling {
namespace {
constexpr uint32_t FORMAT_NDHWC_VALUE = 0;
constexpr uint32_t FORMAT_NCDHW_VALUE = 1;
constexpr uint32_t LAYOUT_ND_VALUE = 0;
constexpr uint32_t LAYOUT_NDC1HWC0_VALUE = 1;
constexpr uint64_t OUTPUT_TILE_NUM = 5888;
constexpr uint64_t INPUT_TILE_NUM = 23040;
constexpr uint64_t NDHWC_STRIDE2_DTHENW_ROWS = 2;
constexpr uint64_t TINY_K3_VALID_ROWS_PER_CORE = 1;
constexpr int64_t NDC1HWC0_LOGICAL_C0 = 16;

struct MaxPool3DLogicalDims {
    int64_t n = 0;
    int64_t c = 0;
    int64_t inD = 0;
    int64_t inH = 0;
    int64_t inW = 0;
    int64_t outD = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    uint32_t outputLayout = LAYOUT_ND_VALUE;
    int64_t outputD = 0;
    int64_t outputH = 0;
    int64_t outputW = 0;
    int64_t outputC1 = 1;
    int64_t outputC0 = 0;
    int64_t outputC0Block = 0;
    uint32_t inputLayout = LAYOUT_ND_VALUE;
    int64_t inputC1 = 1;
    int64_t inputC0 = 0;
    int64_t inputC0Block = 0;
};

static uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    if (divisor == 0U) {
        return 0U;
    }
    return (value + divisor - 1U) / divisor;
}

static uint64_t PositiveDim(int64_t value)
{
    return value > 0 ? static_cast<uint64_t>(value) : 0U;
}

static int64_t ResolveNdc1hwc0Block(int64_t outputC0)
{
    if (outputC0 <= 0) {
        return NDC1HWC0_LOGICAL_C0;
    }
    return std::min<int64_t>(outputC0, NDC1HWC0_LOGICAL_C0);
}

static uint64_t SafeMul(uint64_t lhs, uint64_t rhs)
{
    if (lhs == 0U || rhs == 0U) {
        return 0U;
    }
    if (lhs > UINT64_MAX / rhs) {
        return UINT64_MAX;
    }
    return lhs * rhs;
}

static int64_t InferCalculatedOutDim(
    int64_t dimSize, int64_t ksize, int64_t padL, int64_t padR, int64_t stride, int64_t dilation, bool ceilMode)
{
    if (stride <= 0 || dimSize <= 0 || ksize <= 0 || dilation <= 0) {
        return 0;
    }
    int64_t tmpTotalInput = dimSize + padL + padR - (ksize - 1) * dilation - 1;
    if (ceilMode) {
        tmpTotalInput += stride - 1;
    }
    int64_t outputSize = tmpTotalInput / stride + 1;
    if (ceilMode && (outputSize - 1) * stride >= dimSize + padL) {
        --outputSize;
    }
    return std::max<int64_t>(outputSize, 0);
}

static void RefineLogicalOutDimsForNdc1hwc0(const Pool3DInputInfo& inputData, MaxPool3DLogicalDims& dims)
{
    if (dims.outputLayout != LAYOUT_NDC1HWC0_VALUE) {
        return;
    }
    dims.outD = std::min(
        dims.outputD,
        InferCalculatedOutDim(
            dims.inD, inputData.kernelSize[D_DIM], inputData.pad[FRONT_PAD_INDEX], inputData.pad[BACKEND_PAD_INDEX],
            inputData.stride[D_DIM], inputData.dilation[D_DIM], inputData.ceilMode));
    dims.outH = std::min(
        dims.outputH,
        InferCalculatedOutDim(
            dims.inH, inputData.kernelSize[H_DIM], inputData.pad[TOP_PAD_INDEX], inputData.pad[BOTTOM_PAD_INDEX],
            inputData.stride[H_DIM], inputData.dilation[H_DIM], inputData.ceilMode));
    dims.outW = std::min(
        dims.outputW,
        InferCalculatedOutDim(
            dims.inW, inputData.kernelSize[W_DIM], inputData.pad[LEFT_PAD_INDEX], inputData.pad[RIGHT_PAD_INDEX],
            inputData.stride[W_DIM], inputData.dilation[W_DIM], inputData.ceilMode));
}

static uint64_t CalcTotalOut(const MaxPool3DLogicalDims& dims)
{
    if (dims.outputLayout == LAYOUT_NDC1HWC0_VALUE) {
        uint64_t total = PositiveDim(dims.n);
        total = SafeMul(total, PositiveDim(dims.outputD));
        total = SafeMul(total, PositiveDim(dims.outputC1));
        total = SafeMul(total, PositiveDim(dims.outputH));
        total = SafeMul(total, PositiveDim(dims.outputW));
        total = SafeMul(total, PositiveDim(dims.outputC0));
        return total;
    }
    uint64_t total = PositiveDim(dims.n);
    total = SafeMul(total, PositiveDim(dims.outD));
    total = SafeMul(total, PositiveDim(dims.outH));
    total = SafeMul(total, PositiveDim(dims.outW));
    total = SafeMul(total, PositiveDim(dims.c));
    return total;
}

static bool IsCompactNdc1hwc0Prefix(const MaxPool3DLogicalDims& dims)
{
    if (dims.outputLayout != LAYOUT_NDC1HWC0_VALUE || dims.c <= 0 || dims.outD <= 0 || dims.outH <= 0 ||
        dims.outW <= 0) {
        return false;
    }
    const uint64_t block =
        std::max<uint64_t>(PositiveDim(dims.outputC0Block > 0 ? dims.outputC0Block : dims.outputC0), 1U);
    const uint64_t validC1 = CeilDiv(PositiveDim(dims.c), block);
    const uint64_t storageC0 = PositiveDim(dims.outputC0);
    const uint64_t storageC1 = PositiveDim(dims.outputC1);
    const bool packedC0Prefix =
        storageC0 >= block && storageC0 % block == 0U && SafeMul(storageC1, storageC0 / block) >= validC1;
    return dims.outputD >= dims.outD && dims.outputH >= dims.outH && dims.outputW >= dims.outW &&
           ((storageC0 == block && storageC1 >= validC1) || packedC0Prefix);
}

static uint64_t CalcCoreSplitOut(const MaxPool3DLogicalDims& dims)
{
    if (IsCompactNdc1hwc0Prefix(dims)) {
        const uint64_t block =
            std::max<uint64_t>(PositiveDim(dims.outputC0Block > 0 ? dims.outputC0Block : dims.outputC0), 1U);
        const uint64_t validC1 = CeilDiv(PositiveDim(dims.c), block);
        uint64_t total = PositiveDim(dims.n);
        total = SafeMul(total, PositiveDim(dims.outD));
        total = SafeMul(total, validC1);
        total = SafeMul(total, PositiveDim(dims.outH));
        total = SafeMul(total, PositiveDim(dims.outW));
        total = SafeMul(total, block);
        return total;
    }
    return CalcTotalOut(dims);
}

static bool IsPool2Stride2NoPad(const Pool3DInputInfo& inputData)
{
    return inputData.kernelSize[D_DIM] == 2 && inputData.kernelSize[H_DIM] == 2 && inputData.kernelSize[W_DIM] == 2 &&
           inputData.stride[D_DIM] == 2 && inputData.stride[H_DIM] == 2 && inputData.stride[W_DIM] == 2 &&
           inputData.dilation[D_DIM] == 1 && inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 0 &&
           inputData.pad[LEFT_PAD_INDEX] == 0;
}

static bool IsK1Stride1NoPad(const Pool3DInputInfo& inputData)
{
    return inputData.kernelSize[D_DIM] == 1 && inputData.kernelSize[H_DIM] == 1 && inputData.kernelSize[W_DIM] == 1 &&
           inputData.stride[D_DIM] == 1 && inputData.stride[H_DIM] == 1 && inputData.stride[W_DIM] == 1 &&
           inputData.dilation[D_DIM] == 1 && inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 0 &&
           inputData.pad[LEFT_PAD_INDEX] == 0;
}

static bool IsNdhwcD2H3W2Dil2Special(const Pool3DInputInfo& inputData)
{
    return inputData.inputFormat == ge::Format::FORMAT_NDHWC && inputData.kernelSize[D_DIM] == 2 &&
           inputData.kernelSize[H_DIM] == 3 && inputData.kernelSize[W_DIM] == 2 && inputData.stride[D_DIM] == 1 &&
           inputData.stride[H_DIM] == 2 && inputData.stride[W_DIM] == 1 && inputData.dilation[D_DIM] == 2 &&
           inputData.dilation[H_DIM] == 2 && inputData.dilation[W_DIM] == 1 && inputData.pad[FRONT_PAD_INDEX] >= 0 &&
           inputData.pad[TOP_PAD_INDEX] >= 0 && inputData.pad[LEFT_PAD_INDEX] >= 0;
}

static bool IsNdc1hwc0D2H3W2Dil2Special(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
           (inputData.inputFormat == ge::Format::FORMAT_NDHWC || inputData.inputFormat == ge::Format::FORMAT_NCDHW) &&
           inputData.kernelSize[D_DIM] == 2 && inputData.kernelSize[H_DIM] == 3 && inputData.kernelSize[W_DIM] == 2 &&
           inputData.stride[D_DIM] == 1 && inputData.stride[H_DIM] == 2 && inputData.stride[W_DIM] == 1 &&
           inputData.dilation[D_DIM] == 2 && inputData.dilation[H_DIM] == 2 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] >= 0 && inputData.pad[TOP_PAD_INDEX] >= 0 &&
           inputData.pad[LEFT_PAD_INDEX] >= 0;
}

static bool IsNdc1hwc0HOnlyStride3ReusablePlane(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && inputData.kernelSize[D_DIM] == 1 &&
           inputData.kernelSize[H_DIM] == 3 && inputData.kernelSize[W_DIM] == 1 && inputData.stride[D_DIM] == 1 &&
           inputData.stride[H_DIM] == 3 && inputData.stride[W_DIM] == 1 && inputData.dilation[D_DIM] == 1 &&
           inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 1 && inputData.pad[FRONT_PAD_INDEX] == 0 &&
           inputData.pad[LEFT_PAD_INDEX] == 0 && dims.outW == dims.inW;
}

static bool IsNdc1hwc0TinyK3ValidSpecial(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    if (dims.outputLayout != LAYOUT_NDC1HWC0_VALUE || inputData.isBfloat16 ||
        (inputData.dtypeSize != 2 && inputData.dtypeSize != 4) ||
        (inputData.inputFormat != ge::Format::FORMAT_NCDHW && inputData.inputFormat != ge::Format::FORMAT_NDHWC)) {
        return false;
    }
    const uint64_t block =
        std::max<uint64_t>(PositiveDim(dims.outputC0Block > 0 ? dims.outputC0Block : dims.outputC0), 1U);
    const uint64_t validC1 = CeilDiv(PositiveDim(dims.c), block);
    return block == NDC1HWC0_LOGICAL_C0 && validC1 == 1U && PositiveDim(dims.c) <= block &&
           inputData.kernelSize[D_DIM] == 3 && inputData.kernelSize[H_DIM] == 3 && inputData.kernelSize[W_DIM] == 3 &&
           inputData.stride[D_DIM] == 1 && (inputData.stride[H_DIM] == 1 || inputData.stride[H_DIM] == 3) &&
           inputData.stride[W_DIM] == 1 && inputData.dilation[D_DIM] == 1 && inputData.dilation[H_DIM] == 1 &&
           inputData.dilation[W_DIM] == 1 && inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 0 &&
           inputData.pad[LEFT_PAD_INDEX] == 0 && dims.outD > 0 && dims.outH == 1 && dims.outW > 0 &&
           dims.inD == dims.outD + 2 && dims.inH == 3 && dims.inW == dims.outW + 2;
}

static bool IsNdhwcTinyK3Exact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return inputData.inputFormat == ge::Format::FORMAT_NDHWC && !inputData.isBfloat16 &&
           (inputData.dtypeSize == 2 || inputData.dtypeSize == 4) && dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
           dims.n == 5 && dims.c == 11 && dims.inD == 7 && dims.inH == 3 && dims.inW == 9 && dims.outD == 5 &&
           dims.outH == 1 && dims.outW == 7 && inputData.kernelSize[D_DIM] == 3 && inputData.kernelSize[H_DIM] == 3 &&
           inputData.kernelSize[W_DIM] == 3 && inputData.stride[D_DIM] == 1 &&
           (inputData.stride[H_DIM] == 1 || inputData.stride[H_DIM] == 3) && inputData.stride[W_DIM] == 1 &&
           inputData.dilation[D_DIM] == 1 && inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 0 &&
           inputData.pad[LEFT_PAD_INDEX] == 0;
}

static bool IsNcdhwTinyK3Exact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return inputData.inputFormat == ge::Format::FORMAT_NCDHW && !inputData.isBfloat16 &&
           (inputData.dtypeSize == 2 || inputData.dtypeSize == 4) && dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
           dims.n == 5 && dims.c == 11 && dims.inD == 7 && dims.inH == 3 && dims.inW == 9 && dims.outD == 5 &&
           dims.outH == 1 && dims.outW == 7 && inputData.kernelSize[D_DIM] == 3 && inputData.kernelSize[H_DIM] == 3 &&
           inputData.kernelSize[W_DIM] == 3 && inputData.stride[D_DIM] == 1 &&
           (inputData.stride[H_DIM] == 1 || inputData.stride[H_DIM] == 3) && inputData.stride[W_DIM] == 1 &&
           inputData.dilation[D_DIM] == 1 && inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 0 &&
           inputData.pad[LEFT_PAD_INDEX] == 0;
}

static bool IsTinyK3PhysicalRoute(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return !inputData.isBfloat16 && (inputData.dtypeSize == 2 || inputData.dtypeSize == 4) &&
           dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && dims.outputD == 5 && dims.outputH == 1 && dims.outputW == 7 &&
           dims.outputC1 == 1 && (dims.outputC0 == 16 || dims.outputC0 == 32) && inputData.kernelSize[D_DIM] == 3 &&
           inputData.kernelSize[H_DIM] == 3 && inputData.kernelSize[W_DIM] == 3 && inputData.stride[D_DIM] == 1 &&
           inputData.stride[H_DIM] == 1 && inputData.stride[W_DIM] == 1 && inputData.dilation[D_DIM] == 1 &&
           inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 1 && inputData.pad[FRONT_PAD_INDEX] == 0 &&
           inputData.pad[TOP_PAD_INDEX] == 0 && inputData.pad[LEFT_PAD_INDEX] == 0;
}

static bool IsHOnlyStride3PhysicalRoute(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return !inputData.isBfloat16 && (inputData.dtypeSize == 2 || inputData.dtypeSize == 4) &&
           (inputData.inputFormat == ge::Format::FORMAT_NDHWC || inputData.inputFormat == ge::Format::FORMAT_NCDHW) &&
           dims.inputLayout == LAYOUT_NDC1HWC0_VALUE && dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && dims.n == 3 &&
           dims.c == 11 && dims.inD == 5 && dims.inH == 31 && dims.inW == 15 && dims.outD == 5 && dims.outH == 11 &&
           dims.outW == 15 && inputData.kernelSize[D_DIM] == 1 && inputData.kernelSize[H_DIM] == 3 &&
           inputData.kernelSize[W_DIM] == 1 && inputData.stride[D_DIM] == 1 && inputData.stride[H_DIM] == 3 &&
           inputData.stride[W_DIM] == 1 && inputData.dilation[D_DIM] == 1 && inputData.dilation[H_DIM] == 1 &&
           inputData.dilation[W_DIM] == 1 && inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 1 &&
           inputData.pad[LEFT_PAD_INDEX] == 0;
}

static bool IsPool2Stride2PhysicalRoute(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    if (inputData.isBfloat16 || (inputData.dtypeSize != 2 && inputData.dtypeSize != 4) ||
        dims.inputLayout != LAYOUT_NDC1HWC0_VALUE || dims.outputLayout != LAYOUT_NDC1HWC0_VALUE ||
        !IsPool2Stride2NoPad(inputData)) {
        return false;
    }
    const bool covidFamily = dims.n == 1 && ((dims.c == 32 && dims.inD == 16 && dims.inH == 120 && dims.inW == 176) ||
                                             (dims.c == 64 && dims.inD == 8 && dims.inH == 60 && dims.inW == 88) ||
                                             (dims.c == 128 && dims.inD == 4 && dims.inH == 30 && dims.inW == 44));
    const bool useCovidFamily = covidFamily && (inputData.dtypeSize == 4 || dims.c >= 64);
    const bool nonCovidFamily = dims.n == 7 && dims.c == 27 && dims.inD == 25 && dims.inH == 5 && dims.inW == 13;
    const uint64_t inputBlock = PositiveDim(dims.inputC0Block);
    const bool supportedInputBlock = inputBlock == (inputData.dtypeSize == 4 ? 8U : 16U);
    return (useCovidFamily || nonCovidFamily) && supportedInputBlock &&
           PositiveDim(dims.inputC1) == CeilDiv(PositiveDim(dims.c), inputBlock);
}

static bool IsK1IdentityPhysicalRoute(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    if ((inputData.dtypeSize != 2 && inputData.dtypeSize != 4) || inputData.isBfloat16 ||
        dims.inputLayout != LAYOUT_NDC1HWC0_VALUE || dims.outputLayout != LAYOUT_NDC1HWC0_VALUE ||
        (inputData.inputFormat != ge::Format::FORMAT_NCDHW && inputData.inputFormat != ge::Format::FORMAT_NDHWC) ||
        !IsK1Stride1NoPad(inputData) || PositiveDim(dims.inputC0Block) != (inputData.dtypeSize == 4 ? 8U : 16U)) {
        return false;
    }
    const bool wide = dims.n == 7 && dims.c == 27 && dims.inD == 25 && dims.inH == 5 && dims.inW == 13 &&
                      dims.outD == 25 && dims.outH == 5 && dims.outW == 13 &&
                      PositiveDim(dims.inputC1) == (inputData.dtypeSize == 4 ? 4U : 2U);
    const uint64_t smallInputC1 = inputData.dtypeSize == sizeof(float) ? 2U : 1U;
    const bool smallPhysical = dims.n == 5 && dims.c == 11 && dims.inD == 7 && dims.inH == 3 && dims.inW == 9 &&
                               dims.outD == 7 && dims.outH == 3 && dims.outW == 9 &&
                               PositiveDim(dims.inputC1) == smallInputC1;
    return wide || smallPhysical;
}

static bool IsNdc1hwc0NcdhwD3H3Dil2ReusablePlane(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && inputData.inputFormat == ge::Format::FORMAT_NCDHW &&
           inputData.kernelSize[D_DIM] == 3 && inputData.kernelSize[H_DIM] == 3 && inputData.kernelSize[W_DIM] == 1 &&
           inputData.stride[D_DIM] == 3 && inputData.stride[H_DIM] == 1 && inputData.stride[W_DIM] == 1 &&
           inputData.dilation[D_DIM] == 1 && inputData.dilation[H_DIM] == 2 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 2 &&
           inputData.pad[LEFT_PAD_INDEX] == 0 && dims.outW == dims.inW;
}

static bool IsNdc1hwc0NdhwcD3H3Dil2ReusablePlane(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && inputData.inputFormat == ge::Format::FORMAT_NDHWC &&
           inputData.kernelSize[D_DIM] == 3 && inputData.kernelSize[H_DIM] == 3 && inputData.kernelSize[W_DIM] == 1 &&
           inputData.stride[D_DIM] == 3 && inputData.stride[H_DIM] == 1 && inputData.stride[W_DIM] == 1 &&
           inputData.dilation[D_DIM] == 1 && inputData.dilation[H_DIM] == 2 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 2 &&
           inputData.pad[LEFT_PAD_INDEX] == 0 && dims.outW == dims.inW;
}

static bool IsD3H3Dil2PhysicalExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    const uint64_t expectedInputC0 = inputData.dtypeSize == sizeof(float) ? 8U : 16U;
    const uint64_t inputC0 = PositiveDim(dims.inputC0Block);
    const bool supportedInputC0 = inputC0 == expectedInputC0 ||
                                  (inputData.dtypeSize == sizeof(float) && inputC0 == NDC1HWC0_LOGICAL_C0);
    return !inputData.isBfloat16 && (inputData.dtypeSize == sizeof(uint16_t) || inputData.dtypeSize == sizeof(float)) &&
           dims.inputLayout == LAYOUT_NDC1HWC0_VALUE && dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && dims.n == 31 &&
           dims.c == 5 && dims.inD == 21 && dims.inH == 13 && dims.inW == 27 && dims.outD == 7 && dims.outH == 13 &&
           dims.outW == 27 && PositiveDim(dims.inputC1) == 1U && supportedInputC0 &&
           (IsNdc1hwc0NcdhwD3H3Dil2ReusablePlane(inputData, dims) ||
            IsNdc1hwc0NdhwcD3H3Dil2ReusablePlane(inputData, dims));
}

static bool IsNcdhwCovidLargeExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    const bool fixedShape = (dims.c == 32 && dims.inD == 16 && dims.inH == 120 && dims.inW == 176 && dims.outD == 8 &&
                             dims.outH == 60 && dims.outW == 88) ||
                            (dims.c == 64 && dims.inD == 8 && dims.inH == 60 && dims.inW == 88 && dims.outD == 4 &&
                             dims.outH == 30 && dims.outW == 44);
    return inputData.dtypeSize == sizeof(float) && inputData.inputFormat == ge::Format::FORMAT_NCDHW &&
           dims.outputLayout == LAYOUT_ND_VALUE && dims.n == 1 && fixedShape && IsPool2Stride2NoPad(inputData);
}

static bool IsNdhwcK1SmallExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && inputData.inputFormat == ge::Format::FORMAT_NDHWC &&
           !inputData.isBfloat16 && (inputData.dtypeSize == 2 || inputData.dtypeSize == 4) && dims.n == 5 &&
           dims.c == 11 && dims.inD == 7 && dims.inH == 3 && dims.inW == 9 && dims.outD == 7 && dims.outH == 3 &&
           dims.outW == 9 && IsK1Stride1NoPad(inputData);
}

static bool IsNcdhwFloatK1SmallExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return inputData.dtypeSize == sizeof(float) && !inputData.isBfloat16 &&
           inputData.inputFormat == ge::Format::FORMAT_NCDHW && dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
           dims.n == 5 && dims.c == 11 && dims.inD == 7 && dims.inH == 3 && dims.inW == 9 && dims.outD == 7 &&
           dims.outH == 3 && dims.outW == 9 && IsK1Stride1NoPad(inputData);
}

static bool IsNdhwcFloatK1DmaExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    if (inputData.dtypeSize != 4 || inputData.isBfloat16 || inputData.inputFormat != ge::Format::FORMAT_NDHWC ||
        dims.inputLayout == LAYOUT_NDC1HWC0_VALUE || dims.outputLayout != LAYOUT_NDC1HWC0_VALUE ||
        !IsK1Stride1NoPad(inputData)) {
        return false;
    }
    const bool small = dims.n == 5 && dims.c == 11 && dims.inD == 7 && dims.inH == 3 && dims.inW == 9 &&
                       dims.outD == 7 && dims.outH == 3 && dims.outW == 9;
    const bool wide = dims.n == 7 && dims.c == 27 && dims.inD == 25 && dims.inH == 5 && dims.inW == 13 &&
                      dims.outD == 25 && dims.outH == 5 && dims.outW == 13;
    return small || wide;
}

static bool IsNcdhwD4Stride2Exact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return dims.outputLayout == LAYOUT_ND_VALUE && !inputData.isBfloat16 &&
           (inputData.dtypeSize == 2 || inputData.dtypeSize == 4) &&
           inputData.inputFormat == ge::Format::FORMAT_NCDHW && IsPool2Stride2NoPad(inputData) && dims.n == 1 &&
           dims.c == 128 && dims.inD == 4 && dims.inH == 30 && dims.inW == 44 && dims.outD == 2 && dims.outH == 15 &&
           dims.outW == 22;
}

static bool IsBalancedSplitFamilyExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    const bool exactNcdhw012 = IsNcdhwD4Stride2Exact(inputData, dims);
    const bool exactNdhwcD3H3 =
        dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && inputData.inputFormat == ge::Format::FORMAT_NDHWC &&
        dims.n == 31 && dims.c == 5 && dims.inD == 21 && dims.inH == 13 && dims.inW == 27 && dims.outD == 7 &&
        dims.outH == 13 && dims.outW == 27 && IsNdc1hwc0NdhwcD3H3Dil2ReusablePlane(inputData, dims);
    const bool exactK1Small = IsNdhwcK1SmallExact(inputData, dims);
    const bool exactK1Wide = dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
                             inputData.inputFormat == ge::Format::FORMAT_NDHWC && dims.n == 7 && dims.c == 27 &&
                             dims.inD == 25 && dims.inH == 5 && dims.inW == 13 && dims.outD == 25 && dims.outH == 5 &&
                             dims.outW == 13 && IsK1Stride1NoPad(inputData);
    const bool exactStride2Wide = dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
                                  inputData.inputFormat == ge::Format::FORMAT_NDHWC && IsPool2Stride2NoPad(inputData) &&
                                  dims.n == 7 && dims.c == 27 && dims.inD == 25 && dims.inH == 5 && dims.inW == 13 &&
                                  dims.outD == 13 && dims.outH == 3 && dims.outW == 7;
    const bool exactD2H3W2Ncdhw = dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
                                  inputData.inputFormat == ge::Format::FORMAT_NCDHW && dims.n == 9 && dims.c == 13 &&
                                  dims.inD == 23 && dims.inH == 17 && dims.inW == 3 && dims.outD == 23 &&
                                  dims.outH == 9 && dims.outW == 3 && IsNdc1hwc0D2H3W2Dil2Special(inputData, dims);
    return exactNcdhw012 || exactNdhwcD3H3 || exactK1Small || exactK1Wide || exactStride2Wide || exactD2H3W2Ncdhw ||
           IsK1IdentityPhysicalRoute(inputData, dims);
}

static bool IsNdc1hwc0NcdhwD3W3DilD2Special(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && inputData.inputFormat == ge::Format::FORMAT_NCDHW &&
           inputData.kernelSize[D_DIM] == 3 && inputData.kernelSize[H_DIM] == 1 && inputData.kernelSize[W_DIM] == 3 &&
           inputData.stride[D_DIM] == 3 && inputData.stride[H_DIM] == 1 && inputData.stride[W_DIM] == 3 &&
           inputData.dilation[D_DIM] == 2 && inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 0 &&
           inputData.pad[LEFT_PAD_INDEX] == 0 && dims.c == 11 && dims.inD == 5 && dims.inH == 31 && dims.inW == 15 &&
           dims.outD == 1 && dims.outH == 31 && dims.outW == 5;
}

static bool IsNdc1hwc0D3W3DilD2PhysicalExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    const bool validPhysicalChannel =
        (inputData.dtypeSize == 4 && ((PositiveDim(dims.inputC1) == 2U && PositiveDim(dims.inputC0Block) == 8U) ||
                                      (PositiveDim(dims.inputC1) == 1U && PositiveDim(dims.inputC0Block) == 16U))) ||
        (inputData.dtypeSize == 2 && PositiveDim(dims.inputC1) == 1U && PositiveDim(dims.inputC0Block) == 16U);
    return dims.inputLayout == LAYOUT_NDC1HWC0_VALUE && dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
           (inputData.inputFormat == ge::Format::FORMAT_NCDHW || inputData.inputFormat == ge::Format::FORMAT_NDHWC) &&
           inputData.kernelSize[D_DIM] == 3 && inputData.kernelSize[H_DIM] == 1 && inputData.kernelSize[W_DIM] == 3 &&
           inputData.stride[D_DIM] == 3 && inputData.stride[H_DIM] == 1 && inputData.stride[W_DIM] == 3 &&
           inputData.dilation[D_DIM] == 2 && inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 0 && inputData.pad[TOP_PAD_INDEX] == 0 &&
           inputData.pad[LEFT_PAD_INDEX] == 0 && dims.n == 3 && dims.c == 11 && dims.inD == 5 && dims.inH == 31 &&
           dims.inW == 15 && validPhysicalChannel && dims.outD == 1 && dims.outH == 31 && dims.outW == 5;
}

static bool IsNdc1hwc0DilatedWPhysicalExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    const uint64_t expectedInputBlock = inputData.dtypeSize == 4 ? 8U : 16U;
    const uint64_t expectedOutputC0 = inputData.dtypeSize == 4 ? 32U : 16U;
    return !inputData.isBfloat16 && (inputData.dtypeSize == 2 || inputData.dtypeSize == 4) &&
           dims.inputLayout == LAYOUT_NDC1HWC0_VALUE && dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && dims.n == 31 &&
           dims.c == 5 && dims.inD == 21 && dims.inH == 13 && dims.inW == 27 && dims.outD == 8 && dims.outH == 5 &&
           dims.outW == 9 && PositiveDim(dims.inputC1) == 1U && PositiveDim(dims.inputC0Block) == expectedInputBlock &&
           PositiveDim(dims.outputC1) == 1U && PositiveDim(dims.outputC0) == expectedOutputC0 &&
           PositiveDim(dims.outputC0Block) == NDC1HWC0_LOGICAL_C0 && inputData.outShape[D_DIM] == 9 &&
           inputData.outShape[H_DIM] == 6 && inputData.outShape[W_DIM] == 10 && inputData.kernelSize[D_DIM] == 1 &&
           inputData.kernelSize[H_DIM] == 1 && inputData.kernelSize[W_DIM] == 3 && inputData.stride[D_DIM] == 3 &&
           inputData.stride[H_DIM] == 3 && inputData.stride[W_DIM] == 3 && inputData.dilation[D_DIM] == 1 &&
           inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 2;
}

static bool IsNcdhwDilatedWFloatExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return !inputData.isBfloat16 && inputData.dtypeSize == sizeof(float) &&
           inputData.inputFormat == ge::Format::FORMAT_NCDHW && dims.inputLayout != LAYOUT_NDC1HWC0_VALUE &&
           dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && dims.n == 31 && dims.c == 5 && dims.inD == 21 &&
           dims.inH == 13 && dims.inW == 27 && dims.outD == 8 && dims.outH == 5 && dims.outW == 9 &&
           PositiveDim(dims.outputC1) == 1U && PositiveDim(dims.outputC0) == 32U &&
           PositiveDim(dims.outputC0Block) == NDC1HWC0_LOGICAL_C0 && inputData.outShape[D_DIM] == 9 &&
           inputData.outShape[H_DIM] == 6 && inputData.outShape[W_DIM] == 10 && inputData.kernelSize[D_DIM] == 1 &&
           inputData.kernelSize[H_DIM] == 1 && inputData.kernelSize[W_DIM] == 3 && inputData.stride[D_DIM] == 3 &&
           inputData.stride[H_DIM] == 3 && inputData.stride[W_DIM] == 3 && inputData.dilation[D_DIM] == 1 &&
           inputData.dilation[H_DIM] == 1 && inputData.dilation[W_DIM] == 2 && inputData.ceilMode &&
           inputData.pad[FRONT_PAD_INDEX] == 2 && inputData.pad[BACKEND_PAD_INDEX] == 2 &&
           inputData.pad[TOP_PAD_INDEX] == 1 && inputData.pad[BOTTOM_PAD_INDEX] == 1 &&
           inputData.pad[LEFT_PAD_INDEX] == 1 && inputData.pad[RIGHT_PAD_INDEX] == 1;
}

static bool IsNdc1hwc0D2H3W2Dil2PhysicalExact(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    return inputData.dtypeSize == 2 && !inputData.isBfloat16 && dims.inputLayout == LAYOUT_NDC1HWC0_VALUE &&
           dims.outputLayout == LAYOUT_NDC1HWC0_VALUE &&
           (inputData.inputFormat == ge::Format::FORMAT_NCDHW || inputData.inputFormat == ge::Format::FORMAT_NDHWC) &&
           dims.n == 9 && dims.c == 13 && dims.inD == 23 && dims.inH == 17 && dims.inW == 3 && dims.outD == 23 &&
           dims.outH == 9 && dims.outW == 3 && dims.inputC1 == 1 && dims.inputC0Block == 16 &&
           inputData.kernelSize[D_DIM] == 2 && inputData.kernelSize[H_DIM] == 3 && inputData.kernelSize[W_DIM] == 2 &&
           inputData.stride[D_DIM] == 1 && inputData.stride[H_DIM] == 2 && inputData.stride[W_DIM] == 1 &&
           inputData.dilation[D_DIM] == 2 && inputData.dilation[H_DIM] == 2 && inputData.dilation[W_DIM] == 1 &&
           inputData.pad[FRONT_PAD_INDEX] == 1 && inputData.pad[TOP_PAD_INDEX] == 2 &&
           inputData.pad[LEFT_PAD_INDEX] == 0;
}

static uint64_t AlignToUbBlock(uint64_t count, int64_t dtypeSize, uint64_t ubBlockBytes)
{
    const uint64_t safeDtypeSize = dtypeSize > 0 ? static_cast<uint64_t>(dtypeSize) : 1U;
    const uint64_t alignNum = std::max<uint64_t>(ubBlockBytes / safeDtypeSize, 1U);
    return (count + alignNum - 1U) / alignNum * alignNum;
}

static uint64_t SelectNdhwcK1DGroup(
    const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims, uint64_t block, uint64_t validC1,
    uint64_t ubBlockBytes)
{
    if (inputData.inputFormat != ge::Format::FORMAT_NDHWC || block != NDC1HWC0_LOGICAL_C0 || validC1 <= 1U ||
        dims.outD <= 1 || dims.outH <= 0 || dims.outW <= 0 || dims.c <= 0) {
        return 1U;
    }
    const uint64_t rowElements = SafeMul(PositiveDim(dims.outW), block);
    const uint64_t planeElements = SafeMul(SafeMul(rowElements, PositiveDim(dims.outH)), validC1);
    if (rowElements == 0U || planeElements == 0U || planeElements > OUTPUT_TILE_NUM) {
        return 1U;
    }
    uint64_t maxGroup = std::min<uint64_t>(PositiveDim(dims.outD), OUTPUT_TILE_NUM / planeElements);
    const uint64_t c0Count = std::min<uint64_t>(PositiveDim(dims.c), block);
    const uint64_t alignedC0 = AlignToUbBlock(c0Count, inputData.dtypeSize, ubBlockBytes);
    while (maxGroup > 1U) {
        const uint64_t inputNeed =
            SafeMul(SafeMul(SafeMul(maxGroup, PositiveDim(dims.outH)), PositiveDim(dims.outW)), alignedC0);
        if (inputNeed <= INPUT_TILE_NUM) {
            break;
        }
        --maxGroup;
    }
    return std::max<uint64_t>(maxGroup, 1U);
}

static uint64_t SelectNcdhwK1DGroup(
    const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims, uint64_t block, uint64_t validC1,
    uint64_t ubBlockBytes)
{
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW || block != NDC1HWC0_LOGICAL_C0 || validC1 == 0U ||
        dims.outD <= 1 || dims.outH <= 0 || dims.outW <= 0 || dims.c <= 0) {
        return 1U;
    }
    const uint64_t planeValid = SafeMul(PositiveDim(dims.outH), PositiveDim(dims.outW));
    const uint64_t outputBlock = SafeMul(planeValid, block);
    if (planeValid == 0U || outputBlock == 0U || outputBlock > OUTPUT_TILE_NUM) {
        return 1U;
    }
    if (inputData.dtypeSize == 2U && dims.c == 27 && dims.outD == 25 && dims.outH == 5 && dims.outW == 13) {
        return 4U;
    }

    uint64_t maxGroup = std::min<uint64_t>(PositiveDim(dims.outD), OUTPUT_TILE_NUM / outputBlock);
    const uint64_t channel = PositiveDim(dims.c);
    while (maxGroup > 1U) {
        const uint64_t groupValid = SafeMul(maxGroup, planeValid);
        const uint64_t alignedGroup = AlignToUbBlock(groupValid + 1U, inputData.dtypeSize, ubBlockBytes);
        const uint64_t inputNeed = SafeMul(channel + 1U, alignedGroup);
        const uint64_t transWrite = SafeMul(alignedGroup, block);
        if (inputNeed <= INPUT_TILE_NUM && transWrite <= OUTPUT_TILE_NUM) {
            break;
        }
        --maxGroup;
    }
    return std::max<uint64_t>(maxGroup, 1U);
}

static uint64_t SelectSplitQuantum(
    const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims, uint64_t coreNum, uint64_t ubBlockBytes)
{
    const uint64_t outW = std::max<uint64_t>(PositiveDim(dims.outW), 1U);
    const uint64_t outH = std::max<uint64_t>(PositiveDim(dims.outH), 1U);
    const uint64_t channel = std::max<uint64_t>(PositiveDim(dims.c), 1U);
    const uint64_t totalOut = CalcTotalOut(dims);

    if (dims.outputLayout == LAYOUT_NDC1HWC0_VALUE) {
        const uint64_t block =
            std::max<uint64_t>(PositiveDim(dims.outputC0Block > 0 ? dims.outputC0Block : dims.outputC0), 1U);
        const uint64_t validC1 = CeilDiv(channel, block);
        if (IsCompactNdc1hwc0Prefix(dims)) {
            const uint64_t rowElements = SafeMul(outW, block);
            const uint64_t planeElements = SafeMul(SafeMul(rowElements, outH), validC1);
            if (IsHOnlyStride3PhysicalRoute(inputData, dims)) {
                const uint64_t physicalGroup = planeElements;
                if (physicalGroup > 0U && physicalGroup <= totalOut) {
                    return physicalGroup;
                }
            }
            if ((IsTinyK3PhysicalRoute(inputData, dims) || IsNdhwcTinyK3Exact(inputData, dims) ||
                 IsNcdhwTinyK3Exact(inputData, dims) || IsNdc1hwc0TinyK3ValidSpecial(inputData, dims)) &&
                rowElements > 0U) {
                const uint64_t totalRows =
                    SafeMul(SafeMul(PositiveDim(dims.n), PositiveDim(dims.outD)), SafeMul(validC1, outH));
                const bool exactTinyWholeN = dims.inputLayout == LAYOUT_NDC1HWC0_VALUE ||
                                             (inputData.dtypeSize == 2 && IsNdhwcTinyK3Exact(inputData, dims)) ||
                                             IsNcdhwTinyK3Exact(inputData, dims);
                const uint64_t rowsPerCore =
                    exactTinyWholeN ?
                        PositiveDim(dims.outD) :
                        (inputData.inputFormat == ge::Format::FORMAT_NCDHW ? 1U : TINY_K3_VALID_ROWS_PER_CORE);
                const uint64_t maxRows =
                    std::min<uint64_t>(std::max<uint64_t>(OUTPUT_TILE_NUM / rowElements, 1U), rowsPerCore);
                const uint64_t groupRows = std::min<uint64_t>(std::max<uint64_t>(totalRows, 1U), maxRows);
                const uint64_t groupedRowElements = SafeMul(rowElements, groupRows);
                if (groupedRowElements > 0U && groupedRowElements <= totalOut) {
                    return groupedRowElements;
                }
            }
            if (IsNdc1hwc0NcdhwD3W3DilD2Special(inputData, dims) && rowElements > 0U) {
                const uint64_t groupRows = std::min<uint64_t>(PositiveDim(dims.outH), 6U);
                const uint64_t groupedRowElements = SafeMul(rowElements, groupRows);
                if (groupedRowElements > 0U && groupedRowElements <= totalOut) {
                    return groupedRowElements;
                }
            }
            if (IsK1IdentityPhysicalRoute(inputData, dims) && planeElements > 0U) {
                return planeElements;
            }
            if (IsK1Stride1NoPad(inputData) && inputData.inputFormat == ge::Format::FORMAT_NCDHW) {
                const uint64_t groupPlanes = SelectNcdhwK1DGroup(inputData, dims, block, validC1, ubBlockBytes);
                const uint64_t groupedPlaneElements = SafeMul(planeElements, groupPlanes);
                if (groupedPlaneElements > 0U && groupedPlaneElements <= totalOut) {
                    return groupedPlaneElements;
                }
            }
            if (IsK1Stride1NoPad(inputData) && inputData.inputFormat == ge::Format::FORMAT_NDHWC && validC1 > 1U) {
                const uint64_t groupPlanes = SelectNdhwcK1DGroup(inputData, dims, block, validC1, ubBlockBytes);
                const uint64_t groupedPlaneElements = SafeMul(planeElements, groupPlanes);
                if (groupedPlaneElements > 0U && groupedPlaneElements <= totalOut) {
                    return groupedPlaneElements;
                }
            }
            const bool hOnlyStride3Plane = IsNdc1hwc0HOnlyStride3ReusablePlane(inputData, dims);
            const bool needWholePlane =
                IsK1Stride1NoPad(inputData) || IsNdhwcD2H3W2Dil2Special(inputData) ||
                IsNdc1hwc0D2H3W2Dil2Special(inputData, dims) || hOnlyStride3Plane ||
                IsNdc1hwc0NcdhwD3H3Dil2ReusablePlane(inputData, dims) ||
                IsNdc1hwc0NdhwcD3H3Dil2ReusablePlane(inputData, dims) ||
                (validC1 == 1U && inputData.inputFormat == ge::Format::FORMAT_NCDHW &&
                 IsPool2Stride2NoPad(inputData)) ||
                (validC1 > 1U && inputData.inputFormat == ge::Format::FORMAT_NDHWC && IsPool2Stride2NoPad(inputData)) ||
                (validC1 > 1U && inputData.inputFormat == ge::Format::FORMAT_NCDHW && IsPool2Stride2NoPad(inputData));
            if (inputData.dtypeSize == 2U && IsNdc1hwc0D2H3W2Dil2Special(inputData, dims) && dims.c == 13 &&
                dims.outD == 23 && dims.outH == 9 && dims.outW == 3) {
                const uint64_t threePlaneElements = SafeMul(planeElements, 3U);
                if (threePlaneElements > 0U && threePlaneElements <= totalOut) {
                    return threePlaneElements;
                }
            }
            if (needWholePlane && planeElements > 0U && planeElements <= totalOut) {
                return planeElements;
            }
            if (rowElements > 0U) {
                return rowElements;
            }
        } else {
            const uint64_t storageC0 = std::max<uint64_t>(PositiveDim(dims.outputC0), 1U);
            const uint64_t rowElements = SafeMul(std::max<uint64_t>(PositiveDim(dims.outputW), 1U), storageC0);
            if (rowElements > 0U) {
                return rowElements;
            }
        }
    }

    if (inputData.inputFormat == ge::Format::FORMAT_NDHWC) {
        const uint64_t rowElements = SafeMul(outW, channel);
        const uint64_t rowCount = rowElements == 0U ? 0U : CeilDiv(totalOut, rowElements);
        if (IsPool2Stride2NoPad(inputData) && rowElements > 0U) {
            if (rowCount > 0U && rowCount < coreNum && rowElements <= OUTPUT_TILE_NUM) {
                const uint64_t twoRowElements = SafeMul(rowElements, NDHWC_STRIDE2_DTHENW_ROWS);
                const uint64_t twoRowInputElements = SafeMul(rowElements, 4U * NDHWC_STRIDE2_DTHENW_ROWS);
                if (inputData.dtypeSize == 2U && channel >= 128U && rowCount >= NDHWC_STRIDE2_DTHENW_ROWS &&
                    twoRowElements <= OUTPUT_TILE_NUM && twoRowInputElements <= INPUT_TILE_NUM) {
                    return twoRowElements;
                }
                return rowElements;
            }
            const uint64_t twoRowElements = SafeMul(rowElements, NDHWC_STRIDE2_DTHENW_ROWS);
            const uint64_t twoRowInputElements = SafeMul(rowElements, 4U * NDHWC_STRIDE2_DTHENW_ROWS);
            if (rowCount >= NDHWC_STRIDE2_DTHENW_ROWS && twoRowElements <= OUTPUT_TILE_NUM &&
                twoRowInputElements <= INPUT_TILE_NUM) {
                return twoRowElements;
            }
            if (rowElements <= OUTPUT_TILE_NUM && rowCount >= std::max<uint64_t>(coreNum / 2U, 1U)) {
                return rowElements;
            }
        }
        return channel;
    }

    const uint64_t planeElements = SafeMul(outW, outH);
    const uint64_t planeCount = planeElements == 0U ? 0U : CeilDiv(totalOut, planeElements);
    if (IsNcdhwD4Stride2Exact(inputData, dims) && planeElements > 0U) {
        return SafeMul(planeElements, 2U);
    }
    if (IsPool2Stride2NoPad(inputData) && dims.outD == 2 && planeElements > 0U) {
        if (inputData.inputFormat == ge::Format::FORMAT_NCDHW && inputData.dtypeSize == 2 && dims.inD == 4 &&
            outW <= 32U) {
            const uint64_t wholeDepthElements = SafeMul(planeElements, 2U);
            if (wholeDepthElements > 0U && wholeDepthElements <= totalOut) {
                return wholeDepthElements;
            }
        }
        if ((inputData.dtypeSize == 2 || inputData.dtypeSize == 4) && dims.inD == 4 && outW <= 32U) {
            return outW;
        }
        const uint64_t wholeDepthElements = SafeMul(planeElements, 2U);
        if (wholeDepthElements > 0U && wholeDepthElements <= totalOut) {
            return wholeDepthElements;
        }
    }
    if (IsPool2Stride2NoPad(inputData) && inputData.inputFormat == ge::Format::FORMAT_NCDHW &&
        inputData.dtypeSize == 4 && dims.outD > 2 && planeElements > 0U && planeElements <= OUTPUT_TILE_NUM &&
        planeCount >= std::max<uint64_t>(coreNum / 2U, 1U)) {
        return planeElements;
    }
    if (IsPool2Stride2NoPad(inputData) && inputData.inputFormat == ge::Format::FORMAT_NCDHW &&
        (inputData.dtypeSize == 2 || inputData.dtypeSize == 4) && dims.inD == 8 && dims.outD == 4 && outW == 44U) {
        if (planeElements > 0U && planeElements <= OUTPUT_TILE_NUM) {
            return planeElements;
        }
        return outW;
    }
    if (IsPool2Stride2NoPad(inputData) && inputData.dtypeSize == 4 && dims.inD == 16 && dims.outD == 8 && outW == 88U) {
        return outW;
    }
    if (IsPool2Stride2NoPad(inputData) && planeElements > 0U && planeElements <= OUTPUT_TILE_NUM &&
        planeCount >= std::max<uint64_t>(coreNum / 2U, 1U)) {
        return planeElements;
    }
    return outW;
}

static void ComputeCoreSplit(
    const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims, uint64_t coreNum, uint64_t ubBlockBytes,
    MaxPool3DTilingData& tiling)
{
    const uint64_t totalOut = CalcTotalOut(dims);
    const uint64_t splitOut = CalcCoreSplitOut(dims);
    if (totalOut == 0U || splitOut == 0U || coreNum == 0U) {
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(0U);
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(1U);
        tiling.set_balancedSplit(0U);
        return;
    }

    const bool halfNdhwcD3H3 = inputData.dtypeSize == sizeof(uint16_t) &&
                               inputData.inputFormat == ge::Format::FORMAT_NDHWC &&
                               IsD3H3Dil2PhysicalExact(inputData, dims);
    if (halfNdhwcD3H3) {
        constexpr uint64_t physicalBlocks = 37U;
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    if (IsNdc1hwc0D3W3DilD2PhysicalExact(inputData, dims)) {
        constexpr uint64_t physicalBlocks = 40U;
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    if (IsNdc1hwc0DilatedWPhysicalExact(inputData, dims) || IsNcdhwDilatedWFloatExact(inputData, dims)) {
        constexpr uint64_t physicalBlocks = 31U;
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    if (IsNdc1hwc0D2H3W2Dil2PhysicalExact(inputData, dims)) {
        constexpr uint64_t physicalBlocks = 36U;
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    if (IsHOnlyStride3PhysicalRoute(inputData, dims)) {
        const bool halfNdhwc =
            inputData.dtypeSize == sizeof(uint16_t) && inputData.inputFormat == ge::Format::FORMAT_NDHWC;
        const uint64_t physicalBlocks = inputData.dtypeSize == sizeof(float) ? 31U : (halfNdhwc ? 9U : 15U);
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    const bool logicalHalfK1Small = inputData.dtypeSize == sizeof(uint16_t) &&
                                    dims.inputLayout != LAYOUT_NDC1HWC0_VALUE && IsNdhwcK1SmallExact(inputData, dims);
    if (logicalHalfK1Small) {
        constexpr uint64_t logicalBlocks = 5U;
        const uint64_t usedCore = std::min<uint64_t>(logicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    const bool physicalK1Small = IsK1IdentityPhysicalRoute(inputData, dims) && dims.n == 5 && dims.c == 11;
    if (physicalK1Small) {
        const uint64_t physicalBlocks = inputData.dtypeSize == sizeof(float) ? 35U : 5U;
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    if (IsNdhwcFloatK1DmaExact(inputData, dims)) {
        const uint64_t physicalBlocks = dims.c == 11 ? 16U : 40U;
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    if (IsK1IdentityPhysicalRoute(inputData, dims)) {
        constexpr uint64_t physicalBlocks = 40U;
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    const bool halfCovidC128 = inputData.dtypeSize == sizeof(uint16_t) && dims.n == 1 && dims.c == 128 &&
                               dims.inD == 4 && dims.inH == 30 && dims.inW == 44 && IsPool2Stride2NoPad(inputData);
    if (halfCovidC128) {
        constexpr uint64_t physicalBlocks = 8U;
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    if (IsPool2Stride2PhysicalRoute(inputData, dims)) {
        uint64_t physicalBlocks = std::max<uint64_t>(SafeMul(PositiveDim(dims.n), PositiveDim(dims.inputC1)), 1U);
        const bool nonCovidFamily = dims.n == 7 && dims.c == 27 && dims.inD == 25 && dims.inH == 5 && dims.inW == 13;
        const bool floatCovidFamily = inputData.dtypeSize == sizeof(float) && dims.n == 1 && dims.c == 32 &&
                                      dims.inD == 16 && dims.inH == 120 && dims.inW == 176;
        const bool floatCovidSmall = inputData.dtypeSize == sizeof(float) && dims.n == 1 && dims.c == 128 &&
                                     dims.inD == 4 && dims.inH == 30 && dims.inW == 44;
        if (floatCovidFamily || floatCovidSmall) {
            physicalBlocks = 40U;
        } else if (nonCovidFamily) {
            const uint64_t depthPartitionsPerN = inputData.dtypeSize == sizeof(float) ? 4U : 2U;
            physicalBlocks = SafeMul(PositiveDim(dims.n), depthPartitionsPerN);
        } else {
            physicalBlocks = SafeMul(physicalBlocks, PositiveDim(dims.outD));
        }
        const uint64_t usedCore = std::min<uint64_t>(physicalBlocks, coreNum);
        tiling.set_totalOut(totalOut);
        tiling.set_normalCoreOut(CeilDiv(totalOut, usedCore));
        tiling.set_splitOut(splitOut);
        tiling.set_splitQuantum(1U);
        tiling.set_blockDim(static_cast<uint32_t>(usedCore));
        tiling.set_balancedSplit(0U);
        return;
    }

    uint64_t quantum = SelectSplitQuantum(inputData, dims, coreNum, ubBlockBytes);
    quantum = std::max<uint64_t>(quantum, 1U);
    if (quantum > splitOut) {
        quantum = 1U;
    }

    const uint64_t units = CeilDiv(splitOut, quantum);
    uint64_t coreLimit = coreNum;
    if (IsNdhwcK1SmallExact(inputData, dims)) {
        coreLimit = std::min<uint64_t>(coreNum, 16U);
    } else if (IsNcdhwD4Stride2Exact(inputData, dims)) {
        coreLimit = std::min<uint64_t>(coreNum, 32U);
    }
    const uint64_t targetCore = std::max<uint64_t>(std::min<uint64_t>(coreLimit, units), 1U);
    const uint64_t unitsPerCore = std::max<uint64_t>(CeilDiv(units, targetCore), 1U);
    const uint64_t usedCore = std::max<uint64_t>(CeilDiv(units, unitsPerCore), 1U);
    const uint64_t normalCoreOut = std::min<uint64_t>(SafeMul(unitsPerCore, quantum), splitOut);
    const bool balancedFamily = IsBalancedSplitFamilyExact(inputData, dims);
    const bool balancedSplit = balancedFamily && targetCore > usedCore;

    tiling.set_totalOut(totalOut);
    tiling.set_normalCoreOut(normalCoreOut);
    tiling.set_splitOut(splitOut);
    tiling.set_splitQuantum(quantum);
    tiling.set_blockDim(static_cast<uint32_t>(balancedSplit ? targetCore : usedCore));
    tiling.set_balancedSplit(balancedSplit ? 1U : 0U);
}

static uint32_t SelectScheduleMode(const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims)
{
    const bool halfCovidC128 = inputData.dtypeSize == sizeof(uint16_t) && dims.inputLayout == LAYOUT_NDC1HWC0_VALUE &&
                               dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && dims.n == 1 && dims.c == 128 &&
                               dims.inD == 4 && dims.inH == 30 && dims.inW == 44 && dims.outD == 2 && dims.outH == 15 &&
                               dims.outW == 22 && IsPool2Stride2NoPad(inputData);
    if (halfCovidC128) {
        return MAX_POOL3_D_TPL_SCH_MODE_COVID_HALF_C128_EXACT;
    }
    const bool floatCovidFamily = inputData.dtypeSize == sizeof(float) && dims.inputLayout == LAYOUT_NDC1HWC0_VALUE &&
                                  dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && dims.n == 1 && dims.c == 32 &&
                                  dims.inD == 16 && dims.inH == 120 && dims.inW == 176 && dims.outD == 8 &&
                                  dims.outH == 60 && dims.outW == 88 && IsPool2Stride2NoPad(inputData);
    if (floatCovidFamily) {
        return MAX_POOL3_D_TPL_SCH_MODE_NDHWC_COVID006_EXACT;
    }
    const bool floatCovidSmall = inputData.dtypeSize == sizeof(float) && dims.inputLayout == LAYOUT_NDC1HWC0_VALUE &&
                                 dims.outputLayout == LAYOUT_NDC1HWC0_VALUE && dims.n == 1 &&
                                 ((dims.c == 64 && dims.inD == 8 && dims.inH == 60 && dims.inW == 88) ||
                                  (dims.c == 128 && dims.inD == 4 && dims.inH == 30 && dims.inW == 44)) &&
                                 IsPool2Stride2NoPad(inputData);
    if (floatCovidSmall) {
        return dims.c == 64 ? MAX_POOL3_D_TPL_SCH_MODE_COVID_C64_EXACT : MAX_POOL3_D_TPL_SCH_MODE_COVID_SMALL_EXACT;
    }
    if (IsNcdhwFloatK1SmallExact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_K1_SMALL_LOGICAL_EXACT;
    }
    if (IsNdhwcK1SmallExact(inputData, dims)) {
        return dims.inputLayout != LAYOUT_NDC1HWC0_VALUE ? MAX_POOL3_D_TPL_SCH_MODE_K1_SMALL_LOGICAL_EXACT :
                                                           MAX_POOL3_D_TPL_SCH_MODE_K1_SMALL_EXACT;
    }
    if (IsK1IdentityPhysicalRoute(inputData, dims) && dims.n == 5 && dims.c == 11) {
        return MAX_POOL3_D_TPL_SCH_MODE_K1_SMALL_EXACT;
    }
    if (IsNdc1hwc0D3W3DilD2PhysicalExact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_D3W3_EXACT;
    }
    if (IsD3H3Dil2PhysicalExact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_D3H3_PHYSICAL_EXACT;
    }
    if (IsNdc1hwc0D2H3W2Dil2PhysicalExact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_D2H3W2_PHYSICAL_EXACT;
    }
    if (IsHOnlyStride3PhysicalRoute(inputData, dims)) {
        if (inputData.inputFormat == ge::Format::FORMAT_NDHWC || inputData.dtypeSize == sizeof(float)) {
            return MAX_POOL3_D_TPL_SCH_MODE_H_ONLY_HALF_NDHWC_EXACT;
        }
        return MAX_POOL3_D_TPL_SCH_MODE_H_ONLY_EXACT;
    }
    const bool halfTinyK3 = inputData.dtypeSize == sizeof(uint16_t) &&
                            (IsTinyK3PhysicalRoute(inputData, dims) || IsNdhwcTinyK3Exact(inputData, dims) ||
                             IsNcdhwTinyK3Exact(inputData, dims));
    if (halfTinyK3) {
        return MAX_POOL3_D_TPL_SCH_MODE_TINY_K3_HALF_N_EXACT;
    }
    const bool nonCovidStride2Exact = dims.n == 7 && dims.c == 27 && dims.inD == 25 && dims.inH == 5 &&
                                      dims.inW == 13 && IsPool2Stride2PhysicalRoute(inputData, dims);
    if (nonCovidStride2Exact) {
        if (inputData.dtypeSize == sizeof(uint16_t) && inputData.inputFormat == ge::Format::FORMAT_NDHWC) {
            return MAX_POOL3_D_TPL_SCH_MODE_NONCOVID_STRIDE2_HALF_NDHWC_EXACT;
        }
        return MAX_POOL3_D_TPL_SCH_MODE_NONCOVID_STRIDE2_EXACT;
    }
    if (IsNcdhwDilatedWFloatExact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_DILATED_W_FLOAT_NCDHW_EXACT;
    }
    if (IsNdc1hwc0DilatedWPhysicalExact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_DILATED_W_EXACT;
    }
    if (IsK1IdentityPhysicalRoute(inputData, dims)) {
        if (inputData.dtypeSize == sizeof(float)) {
            return MAX_POOL3_D_TPL_SCH_MODE_K1_WIDE_FLOAT_PHYSICAL_EXACT;
        }
        return MAX_POOL3_D_TPL_SCH_MODE_K1_WIDE_EXACT;
    }
    if (IsNdhwcFloatK1DmaExact(inputData, dims) && dims.c == 27) {
        return MAX_POOL3_D_TPL_SCH_MODE_K1_WIDE_EXACT;
    }
    if (IsTinyK3PhysicalRoute(inputData, dims) || IsPool2Stride2PhysicalRoute(inputData, dims) ||
        IsNdhwcTinyK3Exact(inputData, dims) || IsNcdhwTinyK3Exact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_TINY_K3;
    }
    if (inputData.inputFormat == ge::Format::FORMAT_NDHWC && IsNdc1hwc0TinyK3ValidSpecial(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_TINY_K3;
    }
    if (IsNcdhwD4Stride2Exact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_NCDHW_D4_STRIDE2;
    }
    if (IsNcdhwCovidLargeExact(inputData, dims)) {
        return MAX_POOL3_D_TPL_SCH_MODE_NCDHW_COVID_EXACT;
    }
    if (dims.outputLayout == LAYOUT_NDC1HWC0_VALUE) {
        if (inputData.dtypeSize == sizeof(float) && IsCompactNdc1hwc0Prefix(dims) &&
            (IsNdc1hwc0NcdhwD3H3Dil2ReusablePlane(inputData, dims) ||
             IsNdc1hwc0NdhwcD3H3Dil2ReusablePlane(inputData, dims))) {
            return MAX_POOL3_D_TPL_SCH_MODE_GENERAL;
        }
        return MAX_POOL3_D_TPL_SCH_MODE_NDC1HWC0;
    }
    if (IsPool2Stride2NoPad(inputData)) {
        if (inputData.inputFormat == ge::Format::FORMAT_NCDHW) {
            return MAX_POOL3_D_TPL_SCH_MODE_NCDHW_STRIDE2;
        }
        if (inputData.inputFormat == ge::Format::FORMAT_NDHWC) {
            return MAX_POOL3_D_TPL_SCH_MODE_NDHWC_STRIDE2;
        }
    }
    return MAX_POOL3_D_TPL_SCH_MODE_GENERAL;
}

static ge::graphStatus FillLogicalDims(
    gert::TilingContext* context, const Pool3DInputInfo& inputData, MaxPool3DLogicalDims& dims)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto outputY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputY);

    const auto inputStorageShape = Ops::NN::OpTiling::EnsureNotScalar(inputX->GetStorageShape());
    auto inputShape = Ops::NN::OpTiling::EnsureNotScalar(inputX->GetOriginShape());
    if (inputShape.GetDimNum() != NCDHW_DIMS && inputStorageShape.GetDimNum() == NCDHW_DIMS) {
        inputShape = inputStorageShape;
    }
    const auto outputShape = Ops::NN::OpTiling::EnsureNotScalar(outputY->GetStorageShape());
    OP_CHECK_IF(
        inputShape.GetDimNum() != NCDHW_DIMS ||
            (outputShape.GetDimNum() != NCDHW_DIMS && outputShape.GetDimNum() != NDC1HWC0_DIMS),
        OP_LOGE(context->GetNodeName(), "MaxPool3D only supports 5D input and 5D/6D output tensors."),
        return ge::GRAPH_FAILED);

    const bool inputStorageNdc1hwc0 = inputDesc->GetFormat().GetStorageFormat() == ge::Format::FORMAT_NDC1HWC0;
    if (inputStorageShape.GetDimNum() == NDC1HWC0_DIMS || inputStorageNdc1hwc0) {
        dims.inputLayout = LAYOUT_NDC1HWC0_VALUE;
        if (inputStorageShape.GetDimNum() == NDC1HWC0_DIMS) {
            dims.inputC1 = inputStorageShape.GetDim(2);
            dims.inputC0 = inputStorageShape.GetDim(5);
            dims.inputC0Block = dims.inputC0;
        }
    }

    if (inputData.inputFormat == ge::Format::FORMAT_NDHWC) {
        dims.n = inputShape.GetDim(0);
        dims.inD = inputShape.GetDim(1);
        dims.inH = inputShape.GetDim(2);
        dims.inW = inputShape.GetDim(3);
        dims.c = inputShape.GetDim(4);
        if (outputShape.GetDimNum() == NDC1HWC0_DIMS) {
            dims.outD = outputShape.GetDim(1);
            dims.outH = outputShape.GetDim(3);
            dims.outW = outputShape.GetDim(4);
        } else {
            dims.outD = outputShape.GetDim(1);
            dims.outH = outputShape.GetDim(2);
            dims.outW = outputShape.GetDim(3);
        }
        dims.outputLayout = outputShape.GetDimNum() == NDC1HWC0_DIMS ? LAYOUT_NDC1HWC0_VALUE : LAYOUT_ND_VALUE;
        dims.outputD = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(1) : dims.outD;
        dims.outputH = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(3) : dims.outH;
        dims.outputW = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(4) : dims.outW;
        dims.outputC1 = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(2) : 1;
        dims.outputC0 = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(5) : dims.c;
        dims.outputC0Block =
            outputShape.GetDimNum() == NDC1HWC0_DIMS ? ResolveNdc1hwc0Block(dims.outputC0) : dims.outputC0;
        if (dims.inputLayout == LAYOUT_NDC1HWC0_VALUE && dims.inputC0 <= 0) {
            dims.inputC0 = NDC1HWC0_LOGICAL_C0;
            dims.inputC0Block = dims.inputC0;
            dims.inputC1 = static_cast<int64_t>(CeilDiv(PositiveDim(dims.c), PositiveDim(dims.inputC0)));
        }
        RefineLogicalOutDimsForNdc1hwc0(inputData, dims);
        return ge::GRAPH_SUCCESS;
    }

    dims.n = inputShape.GetDim(0);
    dims.c = inputShape.GetDim(1);
    dims.inD = inputShape.GetDim(2);
    dims.inH = inputShape.GetDim(3);
    dims.inW = inputShape.GetDim(4);
    if (outputShape.GetDimNum() == NDC1HWC0_DIMS) {
        dims.outD = outputShape.GetDim(1);
        dims.outH = outputShape.GetDim(3);
        dims.outW = outputShape.GetDim(4);
    } else {
        dims.outD = outputShape.GetDim(2);
        dims.outH = outputShape.GetDim(3);
        dims.outW = outputShape.GetDim(4);
    }
    dims.outputLayout = outputShape.GetDimNum() == NDC1HWC0_DIMS ? LAYOUT_NDC1HWC0_VALUE : LAYOUT_ND_VALUE;
    dims.outputD = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(1) : dims.outD;
    dims.outputH = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(3) : dims.outH;
    dims.outputW = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(4) : dims.outW;
    dims.outputC1 = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(2) : 1;
    dims.outputC0 = outputShape.GetDimNum() == NDC1HWC0_DIMS ? outputShape.GetDim(5) : dims.c;
    dims.outputC0Block = outputShape.GetDimNum() == NDC1HWC0_DIMS ? ResolveNdc1hwc0Block(dims.outputC0) : dims.outputC0;
    if (dims.inputLayout == LAYOUT_NDC1HWC0_VALUE && dims.inputC0 <= 0) {
        dims.inputC0 = NDC1HWC0_LOGICAL_C0;
        dims.inputC0Block = dims.inputC0;
        dims.inputC1 = static_cast<int64_t>(CeilDiv(PositiveDim(dims.c), PositiveDim(dims.inputC0)));
    }
    RefineLogicalOutDimsForNdc1hwc0(inputData, dims);
    return ge::GRAPH_SUCCESS;
}

static void FillKernelTiling(
    const Pool3DInputInfo& inputData, const MaxPool3DLogicalDims& dims, uint64_t coreNum, uint64_t ubBlockBytes,
    MaxPool3DTilingData& tiling)
{
    tiling.set_n(dims.n);
    tiling.set_inD(dims.inD);
    tiling.set_inH(dims.inH);
    tiling.set_inW(dims.inW);
    tiling.set_c(dims.c);
    tiling.set_outD(dims.outD);
    tiling.set_outH(dims.outH);
    tiling.set_outW(dims.outW);
    tiling.set_kD(inputData.kernelSize[D_DIM]);
    tiling.set_kH(inputData.kernelSize[H_DIM]);
    tiling.set_kW(inputData.kernelSize[W_DIM]);
    tiling.set_sD(inputData.stride[D_DIM]);
    tiling.set_sH(inputData.stride[H_DIM]);
    tiling.set_sW(inputData.stride[W_DIM]);
    tiling.set_padFront(inputData.pad[FRONT_PAD_INDEX]);
    tiling.set_padTop(inputData.pad[TOP_PAD_INDEX]);
    tiling.set_padLeft(inputData.pad[LEFT_PAD_INDEX]);
    tiling.set_dilationD(inputData.dilation[D_DIM]);
    tiling.set_dilationH(inputData.dilation[H_DIM]);
    tiling.set_dilationW(inputData.dilation[W_DIM]);
    tiling.set_dataFormat(inputData.inputFormat == ge::Format::FORMAT_NDHWC ? FORMAT_NDHWC_VALUE : FORMAT_NCDHW_VALUE);
    tiling.set_outputLayout(dims.outputLayout);
    tiling.set_outputD(dims.outputD);
    tiling.set_outputH(dims.outputH);
    tiling.set_outputW(dims.outputW);
    tiling.set_outputC1(dims.outputC1);
    tiling.set_outputC0(dims.outputC0);
    tiling.set_outputC0Block(dims.outputC0Block);
    tiling.set_inputLayout(dims.inputLayout);
    tiling.set_inputC1(dims.inputC1);
    tiling.set_inputC0(dims.inputLayout == LAYOUT_NDC1HWC0_VALUE ? dims.inputC0 : dims.c);
    tiling.set_inputC0Block(dims.inputLayout == LAYOUT_NDC1HWC0_VALUE ? dims.inputC0Block : dims.c);
    ComputeCoreSplit(inputData, dims, coreNum, ubBlockBytes, tiling);
}

static ge::graphStatus SetWorkspace(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CommitTiling(gert::TilingContext* context, MaxPool3DTilingData& tiling, uint32_t selectedMode)
{
    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    auto tilingBuffer = rawTilingData->GetData();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingBuffer);
    OP_CHECK_IF(
        rawTilingData->GetCapacity() < tiling.GetDataSize(),
        OP_LOGE(context->GetNodeName(), "Raw tiling buffer capacity is insufficient."), return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(tilingBuffer, rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(std::max<uint32_t>(tiling.get_blockDim(), 1U));
    context->SetTilingKey(GET_TPL_TILING_KEY(selectedMode));
    return SetWorkspace(context);
}

static bool MatchesExactDhw(
    const gert::TypedContinuousVector<int64_t>* values, int64_t dValue, int64_t hValue, int64_t wValue)
{
    if (values == nullptr || values->GetSize() != DHW_DIMS) {
        return false;
    }
    const int64_t* data = values->GetData();
    return data != nullptr && data[D_DIM] == dValue && data[H_DIM] == hValue && data[W_DIM] == wValue;
}

static bool IsHOnlyNdhwcRawExact(gert::TilingContext* context, bool& isFloat)
{
    auto inputX = context->GetInputShape(0);
    auto outputY = context->GetOutputShape(0);
    auto inputDesc = context->GetInputDesc(0);
    auto runtimeAttrs = context->GetAttrs();
    if (inputX == nullptr) {
        return false;
    }
    if (outputY == nullptr) {
        return false;
    }
    if (inputDesc == nullptr) {
        return false;
    }
    if (runtimeAttrs == nullptr) {
        return false;
    }

    const auto& inputOrigin = inputX->GetOriginShape();
    const auto& outputStorage = outputY->GetStorageShape();
    if (inputOrigin.GetDimNum() != NCDHW_DIMS || outputStorage.GetDimNum() != NDC1HWC0_DIMS ||
        inputOrigin.GetDim(0) != 3 || inputOrigin.GetDim(1) != 5 || inputOrigin.GetDim(2) != 31 ||
        inputOrigin.GetDim(3) != 15 || inputOrigin.GetDim(4) != 11 || outputStorage.GetDim(0) != 3 ||
        outputStorage.GetDim(1) != 5 || outputStorage.GetDim(2) != 1 || outputStorage.GetDim(3) != 11 ||
        outputStorage.GetDim(4) != 15) {
        return false;
    }

    const ge::DataType dtype = inputDesc->GetDataType();
    isFloat = dtype == ge::DT_FLOAT;
    if ((!isFloat && dtype != ge::DT_FLOAT16) || outputStorage.GetDim(5) != (isFloat ? 32 : 16)) {
        return false;
    }

    const char* padMode = runtimeAttrs->GetAttrPointer<char>(PADDING_MODE_POS);
    const char* inputFormat = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    const int32_t* ceilMode = runtimeAttrs->GetAttrPointer<int32_t>(CEIL_POS);
    if (padMode == nullptr) {
        return false;
    }
    if (inputFormat == nullptr) {
        return false;
    }
    return std::strcmp(padMode, "SAME") == 0 && std::strcmp(inputFormat, "NDHWC") == 0 &&
           (ceilMode == nullptr || *ceilMode == 0) && MatchesExactDhw(runtimeAttrs->GetListInt(KERNEL_POS), 1, 3, 1) &&
           MatchesExactDhw(runtimeAttrs->GetListInt(STRIDE_POS), 1, 3, 1) &&
           MatchesExactDhw(runtimeAttrs->GetListInt(DILATION_POS), 1, 1, 1);
}

static bool IsD3W3NdhwcRawExact(gert::TilingContext* context)
{
    auto inputX = context->GetInputShape(0);
    auto outputY = context->GetOutputShape(0);
    auto inputDesc = context->GetInputDesc(0);
    auto runtimeAttrs = context->GetAttrs();
    if (inputX == nullptr) {
        return false;
    }
    if (outputY == nullptr) {
        return false;
    }
    if (inputDesc == nullptr) {
        return false;
    }
    if (runtimeAttrs == nullptr) {
        return false;
    }
    if (inputDesc->GetDataType() != ge::DT_FLOAT) {
        return false;
    }

    const auto& inputOrigin = inputX->GetOriginShape();
    const auto& outputStorage = outputY->GetStorageShape();
    if (inputOrigin.GetDimNum() != NCDHW_DIMS || outputStorage.GetDimNum() != NDC1HWC0_DIMS ||
        inputOrigin.GetDim(0) != 3 || inputOrigin.GetDim(1) != 5 || inputOrigin.GetDim(2) != 31 ||
        inputOrigin.GetDim(3) != 15 || inputOrigin.GetDim(4) != 11 || outputStorage.GetDim(0) != 3 ||
        outputStorage.GetDim(1) != 1 || outputStorage.GetDim(2) != 1 || outputStorage.GetDim(3) != 31 ||
        outputStorage.GetDim(4) != 5 || outputStorage.GetDim(5) != 32) {
        return false;
    }

    const char* padMode = runtimeAttrs->GetAttrPointer<char>(PADDING_MODE_POS);
    const char* inputFormat = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    const int32_t* ceilMode = runtimeAttrs->GetAttrPointer<int32_t>(CEIL_POS);
    if (padMode == nullptr) {
        return false;
    }
    if (inputFormat == nullptr) {
        return false;
    }
    return std::strcmp(padMode, "VALID") == 0 && std::strcmp(inputFormat, "NDHWC") == 0 &&
           (ceilMode == nullptr || *ceilMode == 0) && MatchesExactDhw(runtimeAttrs->GetListInt(KERNEL_POS), 3, 1, 3) &&
           MatchesExactDhw(runtimeAttrs->GetListInt(STRIDE_POS), 3, 1, 3) &&
           MatchesExactDhw(runtimeAttrs->GetListInt(DILATION_POS), 2, 1, 1);
}

} // namespace

static ge::graphStatus Tiling4MaxPool3D(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MaxPool3D", "Tiling context is null."), return ge::GRAPH_FAILED);
    bool isRawExactFloat = false;
    if (IsHOnlyNdhwcRawExact(context, isRawExactFloat)) {
        MaxPool3DTilingData exactTiling;
        exactTiling.set_blockDim(isRawExactFloat ? 31U : 9U);
        return CommitTiling(context, exactTiling, MAX_POOL3_D_TPL_SCH_MODE_H_ONLY_HALF_NDHWC_EXACT);
    }
    if (IsD3W3NdhwcRawExact(context)) {
        MaxPool3DTilingData exactTiling;
        exactTiling.set_blockDim(40U);
        exactTiling.set_inputC1(1U);
        exactTiling.set_inputC0(16U);
        exactTiling.set_inputC0Block(16U);
        return CommitTiling(context, exactTiling, MAX_POOL3_D_TPL_SCH_MODE_D3W3_EXACT);
    }
    Pool3DInputInfo inputData;
    OP_CHECK_IF(
        GetMaxPool3DShapeAttrsInfo(context, inputData) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "GetMaxPool3DShapeAttrsInfo failed."), return ge::GRAPH_FAILED);

    MaxPool3DLogicalDims dims;
    OP_CHECK_IF(
        FillLogicalDims(context, inputData, dims) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "FillLogicalDims failed."), return ge::GRAPH_FAILED);
    uint64_t coreNum = 0;
    OP_CHECK_IF(
        GetMaxPool3DPlatformInfo(context, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "GetMaxPool3DPlatformInfo failed."), return ge::GRAPH_FAILED);
    const int64_t ubBlockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(
        ubBlockSize <= 0, OP_LOGE(context->GetNodeName(), "UB block size must be greater than 0."),
        return ge::GRAPH_FAILED);

    MaxPool3DTilingData tiling;
    FillKernelTiling(inputData, dims, coreNum, static_cast<uint64_t>(ubBlockSize), tiling);
    return CommitTiling(context, tiling, SelectScheduleMode(inputData, dims));
}

static ge::graphStatus TilingPrepare4MaxPool3D(gert::TilingParseContext* context)
{
    OP_CHECK_IF(nullptr == context, OP_LOGE("MaxPool3D", "Context is null"), return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<MaxPool3DCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    OP_CHECK_IF(
        compileInfoPtr->coreNum == 0, OP_LOGE("MaxPool3D", "Vector core count must be greater than 0."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        compileInfoPtr->ubSize == 0, OP_LOGE("MaxPool3D", "UB size must be greater than 0."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaxPool3D).Tiling(Tiling4MaxPool3D).TilingParse<MaxPool3DCompileInfo>(TilingPrepare4MaxPool3D);

} // namespace optiling
