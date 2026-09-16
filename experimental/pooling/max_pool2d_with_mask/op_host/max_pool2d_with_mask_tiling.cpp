/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/max_pool2d_with_mask_tiling_data.h"
#include "../op_kernel/max_pool2d_with_mask_tiling_key.h"
#include "max_pool2d_with_mask_util.h"

namespace optiling {

using Ops::Base::CeilDiv;

constexpr uint32_t WS_SYS_SIZE = 0U;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus MaxPool2dWithMaskTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    auto inputShape = inputShapePtr->GetStorageShape();
    int64_t rank = inputShape.GetDimNum();
    OP_CHECK_IF(rank != 3 && rank != 4, OP_LOGE(context, "input must be 3D or 4D"), return ge::GRAPH_FAILED);

    int64_t n = 1;
    int64_t c = inputShape.GetDim(0);
    int64_t h = inputShape.GetDim(1);
    int64_t w = inputShape.GetDim(2);
    if (rank == 4) {
        n = inputShape.GetDim(0);
        c = inputShape.GetDim(1);
        h = inputShape.GetDim(2);
        w = inputShape.GetDim(3);
    }

    auto outShapePtr = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShapePtr);
    auto outShape = outShapePtr->GetStorageShape();
    int64_t ho = outShape.GetDim(rank == 4 ? 2 : 1);
    int64_t wo = outShape.GetDim(rank == 4 ? 3 : 2);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto* kernelSizeList = attrs->GetListInt(ATTR_KERNEL_SIZE);
    const auto* strideList = attrs->GetListInt(ATTR_STRIDE);
    const auto* paddingList = attrs->GetListInt(ATTR_PADDING);
    const auto* dilationList = attrs->GetListInt(ATTR_DILATION);
    OP_CHECK_NULL_WITH_CONTEXT(context, kernelSizeList);
    OP_CHECK_NULL_WITH_CONTEXT(context, strideList);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddingList);
    OP_CHECK_NULL_WITH_CONTEXT(context, dilationList);

    int64_t kH = 0;
    int64_t kW = 0;
    MakePair(kernelSizeList->GetData(), kernelSizeList->GetSize(), 1, kH, kW);
    int64_t sH = 0;
    int64_t sW = 0;
    MakePair(strideList->GetData(), strideList->GetSize(), kH, sH, sW);
    int64_t pH = 0;
    int64_t pW = 0;
    MakePair(paddingList->GetData(), paddingList->GetSize(), 0, pH, pW);
    int64_t dH = 1;
    int64_t dW = 1;
    MakePair(dilationList->GetData(), dilationList->GetSize(), 1, dH, dW);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    int64_t ctSize = 4; // kernel always computes in float32
    int64_t dtypeSize = (dataType == ge::DT_FLOAT) ? 4 : 2;

    int64_t totalSlices = n * c;
    int64_t slicesPerCore = CeilDiv(totalSlices, coreNum);
    int64_t usedCoreNum = CeilDiv(totalSlices, slicesPerCore);
    if (usedCoreNum <= 0) {
        usedCoreNum = 1;
    }

    int64_t ctAlignElems = 32 / ctSize;
    int64_t dataStart = (pW + ctAlignElems - 1) / ctAlignElems * ctAlignElems;
    int64_t paddedRowLen = dataStart + (wo - 1) * sW + (kW - 1) - pW + 1;
    int64_t paddedRowAligned = (paddedRowLen + ctAlignElems - 1) / ctAlignElems * ctAlignElems;
    int64_t cmpAlignElems = 256 / ctSize;
    int64_t woAligned = (wo + cmpAlignElems - 1) / cmpAlignElems * cmpAlignElems;
    int64_t maskBitsBytes = (woAligned + 7) / 8;
    int64_t maskBytes = (maskBitsBytes + 255) / 256 * 256;
    if (maskBytes < 256) {
        maskBytes = 256;
    }

    // Estimate UB usage for one additional output row and pick the biggest
    // outputRowsPerTile that fits into UB.
    constexpr int64_t UB_RESERVE = 4096;
    int64_t ubAvailable = static_cast<int64_t>(ubSize) - UB_RESERVE;
    int64_t baseRows = dH * (kH - 1) + 1;
    // Scratch buffers: maxVal (ctSize) + val (ctSize) + offset (4) + ramp (4) per aligned elem.
    int64_t scratchBytes = woAligned * (ctSize * 2 + 8) + maskBytes + 32;
    int64_t outputRowsPerTile = 1;
    for (int64_t r = 1; r <= ho; ++r) {
        int64_t inputRows = baseRows + (r - 1) * sH;
        int64_t inputBytes = inputRows * paddedRowAligned * ctSize;
        int64_t rawBytes = 0;
        if (dataType != ge::DT_FLOAT) {
            int64_t tAlignElems = 32 / dtypeSize;
            int64_t wAligned = (w + tAlignElems - 1) / tAlignElems * tAlignElems;
            rawBytes = inputRows * wAligned * dtypeSize;
        }
        int64_t outBytes = r * woAligned * (dtypeSize + static_cast<int64_t>(sizeof(int32_t)));
        int64_t totalBytes = inputBytes + rawBytes + outBytes + scratchBytes;
        if (totalBytes <= ubAvailable) {
            outputRowsPerTile = r;
        } else {
            break;
        }
    }

    MaxPool2dWithMaskTilingData* tiling = context->GetTilingData<MaxPool2dWithMaskTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(MaxPool2dWithMaskTilingData), 0, sizeof(MaxPool2dWithMaskTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->batchSize = n;
    tiling->channels = c;
    tiling->inputHeight = h;
    tiling->inputWidth = w;
    tiling->outputHeight = ho;
    tiling->outputWidth = wo;
    tiling->kernelH = static_cast<int32_t>(kH);
    tiling->kernelW = static_cast<int32_t>(kW);
    tiling->strideH = static_cast<int32_t>(sH);
    tiling->strideW = static_cast<int32_t>(sW);
    tiling->padH = static_cast<int32_t>(pH);
    tiling->padW = static_cast<int32_t>(pW);
    tiling->dilationH = static_cast<int32_t>(dH);
    tiling->dilationW = static_cast<int32_t>(dW);
    tiling->totalSlices = totalSlices;
    tiling->slicesPerCore = slicesPerCore;
    tiling->outputRowsPerTile = outputRowsPerTile;

    context->SetBlockDim(usedCoreNum);

    if (dataType == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(MAXPOOL2DMASK_TPL_SCH_MODE_FP16));
    } else if (dataType == ge::DT_FLOAT) {
        context->SetTilingKey(GET_TPL_TILING_KEY(MAXPOOL2DMASK_TPL_SCH_MODE_FP32));
    } else if (dataType == ge::DT_BF16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(MAXPOOL2DMASK_TPL_SCH_MODE_BF16));
    } else {
        OP_LOGE(context, "unsupported dtype on arch22");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMaxPool2dWithMask([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MaxPool2dWithMaskCompileInfo {};

IMPL_OP_OPTILING(MaxPool2dWithMask)
    .Tiling(MaxPool2dWithMaskTilingFunc)
    .TilingParse<MaxPool2dWithMaskCompileInfo>(TilingParseForMaxPool2dWithMask);

} // namespace optiling
