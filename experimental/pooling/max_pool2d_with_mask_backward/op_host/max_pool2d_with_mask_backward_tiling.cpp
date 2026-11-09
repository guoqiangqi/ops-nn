/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#include <algorithm>
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_common/op_host/util/platform_util.h"
#include "max_pool2d_with_mask_backward_geometry.h"
namespace optiling {
static bool Pair(const gert::TypedContinuousVector<int64_t>* a, int64_t* v, const int64_t* fallback = nullptr)
{
    if (!a) return false;
    if (a->GetSize() == 0 && fallback) { v[0] = fallback[0]; v[1] = fallback[1]; return true; }
    if (a->GetSize() != 1 && a->GetSize() != 2) return false;
    v[0] = a->GetData()[0]; v[1] = a->GetData()[a->GetSize() - 1];
    return true;
}
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    int64_t shapes[3][4];
    for (size_t i = 0; i < 3; ++i) {
        auto* shape = context->GetInputShape(i);
        if (!shape || shape->GetStorageShape().GetDimNum() != 4) return ge::GRAPH_FAILED;
        for (size_t j = 0; j < 4; ++j) shapes[i][j] = shape->GetStorageShape().GetDim(j);
    }
    const auto* attrs = context->GetAttrs();
    int64_t k[2], s[2], p[2], d[2];
    if (!attrs || !Pair(attrs->GetListInt(0), k) || !Pair(attrs->GetListInt(1), s, k) ||
        !Pair(attrs->GetListInt(2), p) || !Pair(attrs->GetListInt(3), d)) return ge::GRAPH_FAILED;
    auto* data = context->GetTilingData<MaxPool2dWithMaskBackwardTilingData>();
    const bool* ceil = attrs->GetBool(4);
    if (!data || !maxpool_backward::Geometry(shapes[1], shapes[0], shapes[2], k, s, p, d, ceil && *ceil, *data))
        return ge::GRAPH_FAILED;
    if (!context->GetPlatformInfo()) return ge::GRAPH_FAILED;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t cores = platform.GetCoreNum();
    if (cores <= 0) return ge::GRAPH_FAILED;
    const int64_t total = data->planes * data->inputSpatial;
    data->tileElements = std::min<int64_t>(2048, std::max<int64_t>(128, ((total + cores - 1) / cores + 15) / 16 * 16));
    context->SetBlockDim(std::min(cores, (total + data->tileElements - 1) / data->tileElements));
    const int64_t maxHalo = (8192 - data->tileElements - 64) / 2;
    // With stride one and symmetric same padding, each candidate is a fixed
    // flattened offset. Width >= kernel width makes offsets distinct and
    // guarantees wrapped columns cannot select the current input coordinate.
    const bool vectorPath = platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P &&
        data->strideH == 1 && data->strideW == 1 &&
        data->inputHeight == data->outputHeight && data->inputWidth == data->outputWidth &&
        data->inputWidth >= data->kernelW && data->padW <= maxHalo &&
        data->padH <= (maxHalo - data->padW) / data->inputWidth;
    data->candidateRows = data->kernelH / data->strideH + (data->kernelH % data->strideH != 0);
    data->candidateCols = data->kernelW / data->strideW + (data->kernelW % data->strideW != 0);
    const int64_t rows = (data->tileElements + 63 + data->inputWidth - 2) / data->inputWidth + 1;
    const int64_t rowSpan = (rows - 1) / data->strideH + ((rows - 1) % data->strideH != 0);
    // The bounded floating quotient in the vector map is separated from every
    // integer boundary by half an input unit; larger coordinates use key 0.
    const bool generalVector = platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P &&
        data->inputHeight + data->padH + 2048 < 65536 &&
        data->inputWidth + data->padW + 2048 < 65536 &&
        data->outputWidth <= 8192 && data->candidateCols <= data->outputWidth &&
        data->candidateRows <= 8192 / data->outputWidth &&
        (rowSpan + data->candidateRows) * data->outputWidth + 2 * data->candidateCols + 64 <= 8192;
    // DataCopyPad writes only the logical row bytes. Transposing groups of 16
    // channels makes every spatial position a contiguous vector block.
    const bool channels = platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P &&
        !vectorPath && total >= 65536 && data->inputWidth <= 512 &&
        data->strideW >= 2 && data->strideW <= 8 && data->outputWidth <= 256 &&
        data->candidateRows <= 512 / data->outputWidth && data->inputSpatial <= INT32_MAX / 4;
    if (channels) context->SetBlockDim(std::min(cores, ((data->planes + 15) / 16) * data->inputHeight));
    // A bounded horizontal dependency interval replaces the complete row.
    // The worst-case number of columns is floor((width + kernelW - 2) / strideW) + 1.
    const bool tiledStride = data->strideW >= 2 && data->strideW <= 8;
    const int64_t maxColumns = tiledStride ? std::min<int64_t>(256, 512 / data->candidateRows / 16 * 16) : 0;
    const int64_t tileWidth = maxColumns > 0 ?
        std::min<int64_t>(512, maxColumns * data->strideW - data->kernelW + 1) / 16 * 16 : 0;
    // Prefer the general vector path for low-plane inputs when its cache fits.
    // Otherwise use bounded horizontal dependencies even with channel padding,
    // rather than scanning complete output rows through the scalar fallback.
    const bool channelTiles = platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P &&
        !vectorPath && !channels && total >= 65536 && (data->planes >= 8 || !generalVector) && tileWidth >= 16 &&
        data->strideW >= 2 && data->strideW <= 8 && data->inputSpatial <= INT32_MAX / 4 &&
        data->outputSpatial <= UINT32_MAX / 4;
    if (channelTiles) {
        data->tileElements = tileWidth;
        const int64_t widthTiles = (data->inputWidth + tileWidth - 1) / tileWidth;
        context->SetBlockDim(std::min(cores, ((data->planes + 15) / 16) * widthTiles * data->inputHeight));
    }
    const bool nonOverlap = platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P &&
        total >= 65536 && data->planes >= 8 && data->strideW >= 2 && data->strideW <= 8 &&
        data->kernelH <= data->strideH && data->kernelW <= data->strideW &&
        data->inputSpatial <= INT32_MAX / 4 && data->outputSpatial <= UINT32_MAX / 4;
    bool rowBatch = false;
    if (nonOverlap) {
        const int64_t widthTiles = (data->inputWidth + 511) / 512;
        context->SetBlockDim(std::min(cores, ((data->planes + 15) / 16) * widthTiles * data->inputHeight));
        const int64_t widthUnits = (data->inputWidth + 15) / 16;
        const int64_t cacheSpatial = (widthUnits / widthTiles + (widthUnits % widthTiles != 0)) * 16;
        const int64_t available = ((180 * 1024 - 3 * cacheSpatial * 16 * 4 - cacheSpatial * 16 / 8 - 256) /
            (2 * 16 * 4) - 16) / 16 * 16;
        rowBatch = widthTiles == 1 && data->strideH >= 2 &&
            std::min<int64_t>(1008, available) / cacheSpatial >= data->strideH;
    }
    const auto* gradDesc = context->GetInputDesc(0);
    const bool halfType = gradDesc && (gradDesc->GetDataType() == ge::DT_FLOAT16 ||
        gradDesc->GetDataType() == ge::DT_BF16);
    const int64_t largeMaxHalo = (8192 - 4096 - 64) / 2;
    const bool largeUnit = vectorPath && halfType && total >= cores * 4096 * 4 &&
        data->padW <= largeMaxHalo && data->padH <= (largeMaxHalo - data->padW) / data->inputWidth;
    if (largeUnit) {
        data->tileElements = 4096;
        context->SetBlockDim(std::min(cores, (total + 4095) / 4096));
    }
    context->SetTilingKey(vectorPath ? (largeUnit ? 7 : 1) : (rowBatch ? 6 : (nonOverlap ? 5 :
        (channels ? 3 : (channelTiles ? 4 : (generalVector ? 2 : 0))))));
    // A2 narrow/tall planes with at most four contributors per position.
    // Keep all other geometries on their existing independent paths.
    const bool narrowTall = platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P &&
        data->planes < 16 && data->inputWidth <= 32 && data->inputHeight / data->inputWidth >= 32 &&
        total >= 65536 && data->inputWidth >= data->kernelW &&
        data->strideH > 1 && data->strideH < data->kernelH && data->candidateRows == 2 &&
        data->strideW > 1 && data->strideW < data->kernelW && data->candidateCols == 2 &&
        data->outputWidth >= 2 && data->inputHeight + data->padH + 2048 < 65536;
    if (narrowTall) {
        const int64_t tileRows = 2048 / data->inputWidth / data->strideH * data->strideH;
        const int64_t paddedRows = (2048 + 63 + data->inputWidth - 1) / data->inputWidth;
        const int64_t cacheRows = (paddedRows + data->strideH - 1) / data->strideH + 2;
        if (tileRows > 0 && cacheRows * data->outputWidth + 3 + 63 <= 2048) {
            data->tileElements = tileRows * data->inputWidth;
            const int64_t tasks = data->planes * ((data->inputHeight + tileRows - 1) / tileRows);
            context->SetBlockDim(std::min(cores, tasks));
            context->SetTilingKey(20);
        }
    }
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
struct MaxPool2dWithMaskBackwardCompileInfo {};
static ge::graphStatus TilingParse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MaxPool2dWithMaskBackward).Tiling(Tiling)
    .TilingParse<MaxPool2dWithMaskBackwardCompileInfo>(TilingParse);
}
