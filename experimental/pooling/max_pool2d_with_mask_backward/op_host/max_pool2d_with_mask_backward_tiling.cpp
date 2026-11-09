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
    // FP32 compares encode every valid index exactly; aligned channel planes
    // permit bounded DMA without sharing an output cache line between cores.
    const bool m200Unit = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        data->strideH == 1 && data->strideW == 1 && data->inputSpatial <= (1 << 24) &&
        data->inputSpatial % 32 == 0 && data->inputHeight == data->outputHeight &&
        data->inputWidth == data->outputWidth && data->inputWidth >= data->kernelW &&
        data->padW <= 2000 && data->padH <= (2000 - data->padW) / data->inputWidth;
    const int64_t m200Rows = (2048 + data->inputWidth - 2) / data->inputWidth + 1;
    const int64_t m200Span = (m200Rows - 1 + data->strideH - 1) / data->strideH;
    const bool m200General = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        data->inputSpatial >= 512 && data->inputSpatial <= (1 << 24) && data->outputSpatial <= (1 << 24) && total >= 4096 &&
        data->inputHeight + data->padH + 2048 < 65536 && data->inputWidth + data->padW + 2048 < 65536 &&
        ((data->inputHeight - 1 + data->padH) / data->strideH) * data->outputWidth +
            (data->inputWidth - 1 + data->padW) / data->strideW <= (1 << 24) &&
        data->candidateCols <= data->outputWidth &&
        (m200Span + data->candidateRows) * data->outputWidth + 2 * data->candidateCols + 80 <= 8192;
    if (m200General) {
        data->tileElements = 2048;
        context->SetBlockDim(std::min(cores, (total + 2047) / 2048));
        context->SetTilingKey(10);
    }
    const bool m200UnitGeneral = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        data->strideH == 1 && data->strideW == 1 && data->inputSpatial <= (1 << 24) &&
        data->inputSpatial >= 512 && total >= 4096 && data->inputHeight == data->outputHeight &&
        data->inputWidth == data->outputWidth && data->inputWidth >= data->kernelW &&
        data->padW <= 2000 && data->padH <= (2000 - data->padW) / data->inputWidth;
    if (m200UnitGeneral) {
        data->tileElements = 4096;
        context->SetBlockDim(std::min(cores, (total + 4095) / 4096));
        context->SetTilingKey(11);
    }
    if (m200Unit) {
        data->tileElements = 4096;
        context->SetBlockDim(std::min(cores, data->planes * ((data->inputSpatial + 4095) / 4096)));
        context->SetTilingKey(9);
    }
    const int64_t periodicTile = data->inputSpatial <= 4096 && data->inputSpatial % 64 == 0 ? data->inputSpatial :
        (data->inputSpatial <= 4096 && total >= cores * 4096 ? 4096 : 2048);
    const int64_t periodicRows = data->inputWidth <= 64 ? (periodicTile + data->inputWidth - 2) / data->inputWidth + 1 : 1;
    const int64_t periodicSpan = (periodicRows - 1) / data->strideH + ((periodicRows - 1) % data->strideH != 0);
    const bool m200Periodic = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        (data->strideH > 1 || data->strideW > 1) && data->inputWidth <= 64 &&
        data->strideH <= 512 / data->inputWidth && data->inputSpatial >= 512 &&
        data->inputSpatial <= (1 << 24) && data->outputSpatial <= (1 << 24) && total >= 16384 &&
        data->padH < 65536 - 4608 && data->inputHeight < 65536 - 4608 - data->padH &&
        data->candidateCols <= data->outputWidth &&
        (periodicSpan + data->candidateRows) * data->outputWidth + 2 * data->candidateCols + 80 <= 4096;
    if (m200Periodic) {
        data->tileElements = periodicTile;
        context->SetBlockDim(std::min(cores, (total + periodicTile - 1) / periodicTile));
        context->SetTilingKey(12);
    }
    // Global output ownership also covers unaligned input rows and planes.
    const int64_t rankCapacity = context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT ? 2624 : 2560;
    const int64_t rankRows = (6976 + data->inputWidth - 2) / data->inputWidth + 1;
    // Bound integer intermediates of the persistent q-origin template and
    // valid within-window displacements before using FP32 coordinates.
    const bool rankOriginSafe = [&]() {
        if (data->inputWidth > 2048 || data->strideH > 65536 ||
            data->strideW > data->inputWidth || data->outputWidth > (1 << 24) ||
            data->kernelH > (1 << 21) / data->inputWidth) return false;
        const int64_t rowFactor = data->strideH * data->inputWidth - data->strideW * data->outputWidth;
        const int64_t absRowFactor = rowFactor < 0 ? -rowFactor : rowFactor;
        const int64_t maxAbsRow = std::max((16 + data->outputWidth - 1) / data->outputWidth,
            (rankCapacity + 47) / data->outputWidth);
        return maxAbsRow * absRowFactor + (rankCapacity + 47) * data->strideW <= (1 << 22);
    }();
    const int64_t rankQAlignment = data->outputWidth % 16 == 0 ? 16 :
        (data->outputWidth % 8 == 0 ? 8 : (data->outputWidth % 4 == 0 ? 4 :
        (data->outputWidth % 2 == 0 ? 2 : 1)));
    const bool m200GlobalRank = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        data->inputSpatial >= 512 && data->inputSpatial <= (1 << 21) &&
        data->outputSpatial <= (1 << 24) &&
        ((data->inputSpatial >= 4096 && total >= 65536) ||
         (data->inputSpatial <= 4096 && data->inputSpatial % 64 != 0 && total >= 16384 && data->planes >= 8)) &&
        data->candidateRows <= 2 && data->candidateCols <= 2 &&
        data->kernelW <= data->inputWidth && data->strideW <= data->inputWidth &&
        data->inputWidth <= 2048 && (data->strideH <= 2048 / data->inputWidth || rankOriginSafe) &&
        data->inputHeight + data->padH + 6976 < 65536 &&
        data->inputWidth + data->padW + 6976 < 65536 &&
        data->strideH <= 65536 && data->strideW <= 65536 &&
        ((((rankRows + data->kernelH + data->strideH - 2) / data->strideH) * data->outputWidth + 79 - rankQAlignment) / 64) * 64 <= rankCapacity;
    if (m200GlobalRank) {
        data->tileElements = 6976;
        context->SetBlockDim(std::min(cores, (total + 6975) / 6976));
        context->SetTilingKey(16);
    }
    const int64_t orderedTile = halfType ? 11264 : 12288;
    const int64_t orderedCap = halfType ? 1728 : 1920;
    const int64_t maxOrderedSourceRows = (orderedCap - 78) / data->outputWidth;
    const bool m200OrderedScatter = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        total >= 65536 && total <= (1 << 30) && data->planes <= (1 << 30) / data->outputSpatial &&
        data->inputWidth % 64 == 0 && data->inputWidth <= 2048 &&
        data->outputWidth <= 2048 && data->inputSpatial <= (1 << 21) && data->outputSpatial <= (1 << 23) / data->strideW &&
        data->strideH >= 2 && data->strideW >= 2 && data->strideH <= 8 && data->strideW <= 8 &&
        data->kernelH <= 2 * data->strideH && data->kernelW <= 2 * data->strideW;
    if (m200OrderedScatter && (!halfType || !m200GlobalRank)) {
        const int64_t rows = std::min(orderedTile / data->inputWidth,
            maxOrderedSourceRows * data->strideH - data->kernelH + 1);
        if (rows > 0) {
            const int64_t tile = rows * data->inputWidth;
            data->tileElements = tile;
            context->SetTilingKey(14);
            context->SetBlockDim(std::min(cores, data->planes * ((data->inputSpatial + tile - 1) / tile)));
        }
    }
    if (m200OrderedScatter && !halfType && data->kernelH == data->strideH + 1 &&
        data->strideH >= 3) {
        const int64_t maxSourceRows = (2176 - 78) / data->outputWidth;
        const int64_t rows = std::min(int64_t(16384) / data->inputWidth,
            maxSourceRows * data->strideH - data->kernelH + 1);
        const int64_t upperElements = ((rows + data->strideH - 1) / data->strideH) * data->inputWidth;
        // Each compressed row corresponds to one output row; all coordinates
        // and correction products remain exact within the existing spatial bound.
        if (rows > 0 && upperElements <= 6016) {
            const int64_t tile = rows * data->inputWidth;
            data->tileElements = tile;
            context->SetTilingKey(23);
            context->SetBlockDim(std::min(cores, data->planes * ((data->inputSpatial + tile - 1) / tile)));
        }
    }
    if (platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        data->inputSpatial >= 512 && data->inputSpatial <= 4096 && data->inputSpatial % 64 == 0 &&
        data->outputSpatial <= 2048 && data->outputSpatial <= data->inputSpatial && data->outputSpatial % 16 == 0 &&
        data->planes >= 8 && data->inputWidth % 8 == 0 && data->candidateRows <= 6 && data->candidateCols <= 6 &&
        data->padH < 65536 - data->inputHeight && data->padW < 65536 - data->inputWidth &&
        data->strideW <= 65536 && data->strideH <= 512 / data->inputWidth / data->candidateRows) {
        const int64_t groups = data->candidateRows * data->candidateCols;
        const int64_t period = data->inputWidth * data->strideH * data->candidateRows;
        const int64_t q = (data->outputSpatial + 63) / 64 * 64;
        // Budget FP32 as the larger supported type, including all aligned slots.
        const int64_t bytes = (2 * groups * data->inputSpatial + 4 * data->inputSpatial + 8 * q) * 4 + 1024;
        if (groups >= 2 && groups <= 6 && period % 64 == 0 && period <= data->inputSpatial && bytes <= 248 * 1024) {
            data->tileElements = data->inputSpatial;
            context->SetBlockDim(std::min(cores, data->planes));
            context->SetTilingKey(15);
        }
    }
    const int64_t sixRankRows = (4352 + data->inputWidth - 2) / data->inputWidth + 1;
    const bool m200SixRank = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        data->inputSpatial >= 4096 && data->inputSpatial <= (1 << 21) &&
        data->outputSpatial <= (1 << 24) && total >= 16384 &&
        data->strideH == 1 && data->candidateRows == 3 && data->candidateCols == 2 &&
        data->kernelW <= data->inputWidth && data->strideW <= data->inputWidth && data->inputWidth <= 2048 &&
        data->inputHeight + data->padH + 4352 < 65536 &&
        data->inputWidth + data->padW + 4352 < 65536 && data->strideW <= 65536 &&
        ((((sixRankRows + data->kernelH + data->strideH - 2) / data->strideH) * data->outputWidth + 78) / 64) * 64 <= 3072;
    if (m200SixRank) {
        data->tileElements = 4352;
        context->SetBlockDim(std::min(cores, (total + 4351) / 4352));
        context->SetTilingKey(19);
    }
    const int64_t scatterTile = halfType ? 27648 : 18432;
    const int64_t scatterCapacity = halfType ? 7424 : 6144;
    const int64_t scatterRows = (scatterTile + data->inputWidth - 2) / data->inputWidth + 1;
    const bool m200GlobalScatter = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        total >= 65536 && data->inputSpatial <= (1 << 24) &&
        data->kernelH <= data->strideH && data->kernelW <= data->strideW &&
        data->inputHeight < 65536 && data->inputWidth < 65536 &&
        data->padH < 65536 && data->padW < 65536 &&
        data->kernelH < 65536 && data->kernelW < 65536 &&
        data->strideH < 65536 && data->strideW < 65536 && data->outputWidth <= scatterCapacity &&
        ((((scatterRows + data->kernelH + data->strideH - 2) / data->strideH) *
            data->outputWidth + 78) / 64) * 64 <= scatterCapacity;
    if (m200GlobalScatter) {
        data->tileElements = scatterTile;
        context->SetBlockDim(std::min(cores, (total + scatterTile - 1) / scatterTile));
        context->SetTilingKey(21);
    }
    // Disjoint windows permit scatter into an owned block of complete input rows.
    // Row groups align both output stores (64B for either dtype) and source DMA.
    const int64_t destinationAlignment = halfType ? 32 : 16;
    const int64_t sourceAlignment = halfType ? 16 : 8;
    const bool m200NonOverlap = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        data->kernelH == data->strideH && data->kernelW == data->strideW &&
        data->padH == 0 && data->padW == 0 &&
        data->strideW >= 2 && data->strideW <= 8 &&
        data->inputHeight == data->outputHeight * data->strideH &&
        (data->outputWidth == data->inputWidth / data->strideW ||
         data->outputWidth == (data->inputWidth + data->strideW - 1) / data->strideW) &&
        data->inputSpatial <= 16777216 && data->inputSpatial % destinationAlignment == 0 && data->outputSpatial % sourceAlignment == 0 &&
        data->strideH <= 18432 / data->inputWidth && data->outputWidth <= 4096 &&
        data->strideH * data->strideW >= 4;
    if (m200NonOverlap) {
        const int64_t rowBlock = data->strideH * data->inputWidth;
        int64_t rowGroup = 1;
        while ((rowBlock * rowGroup) % destinationAlignment != 0 || (data->outputWidth * rowGroup) % sourceAlignment != 0) rowGroup *= 2;
        const int64_t rows = std::min<int64_t>(18432 / rowBlock, 4096 / data->outputWidth) / rowGroup * rowGroup;
        if (rows > 0) {
            const int64_t tile = rows * rowBlock;
            data->tileElements = tile;
            context->SetTilingKey(8);
            context->SetBlockDim(std::min(cores, data->planes * ((data->inputSpatial + tile - 1) / tile)));
        }
    }
    // Preserve the existing aligned-row fast path. Amortize the fixed buffers
    // only where at least one full group of 64 window rows is available.
    const bool m200AlignedWindows = halfType && !m200NonOverlap && data->inputHeight >= 128 &&
        platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P &&
        data->kernelH == 2 && data->kernelW == 2 &&
        data->strideH == 2 && data->strideW == 2 && data->padH == 0 && data->padW == 0 &&
        data->inputWidth >= 32 && data->inputWidth <= 257 &&
        data->outputHeight == (data->inputHeight + 1) / 2 &&
        data->outputWidth == (data->inputWidth + 1) / 2 &&
        data->inputSpatial <= (1 << 24) && data->outputSpatial % 16 == 0 &&
        total >= 65536 && total % 32 == 0;
    if (m200AlignedWindows) {
        data->tileElements = 128 * data->inputWidth;
        context->SetTilingKey(24);
        context->SetBlockDim(std::min(cores, data->planes * ((data->outputHeight + 63) / 64)));
    }
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}
struct MaxPool2dWithMaskBackwardCompileInfo {};
static ge::graphStatus TilingParse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MaxPool2dWithMaskBackward).Tiling(Tiling)
    .TilingParse<MaxPool2dWithMaskBackwardCompileInfo>(TilingParse);
}
