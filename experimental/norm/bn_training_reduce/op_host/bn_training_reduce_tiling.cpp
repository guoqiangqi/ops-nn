/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstring>

#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "util/platform_util.h"

#include "../op_kernel/bn_training_reduce_tiling_data.h"
#include "../op_kernel/bn_training_reduce_tiling_key.h"

namespace optiling {
namespace {
constexpr uint32_t T_SMALL = 1024U;
constexpr uint64_t UB_RESERVED_BYTES = 512ULL;

constexpr uint32_t FORMAT_ID_ND = 0U;
constexpr uint32_t FORMAT_ID_NCHW = 1U;
constexpr uint32_t FORMAT_ID_NHWC = 2U;
constexpr uint32_t FORMAT_ID_NCDHW = 3U;
constexpr uint32_t FORMAT_ID_NC1HWC0 = 4U;
constexpr uint32_t FORMAT_ID_NDC1HWC0 = 5U;

struct BnTrainingReduceCompileInfo {
};

static inline uint32_t SafeDim(const gert::Shape *shape, size_t idx)
{
    return (idx >= shape->GetDimNum()) ? 1U : static_cast<uint32_t>(shape->GetDim(idx));
}

static inline uint32_t SafeMul(uint32_t a, uint32_t b)
{
    return (a == 0U || b == 0U) ? 0U : a * b;
}

static inline uint32_t CeilDiv(uint32_t a, uint32_t b, gert::TilingContext *context)
{
    OP_CHECK_IF(b == 0U, OP_LOGE(context, "CeilDiv: divisor is zero"), return 0U);
    return (a + b - 1U) / b;
}

static inline uint32_t RoundDownAlign(uint32_t value, uint32_t align)
{
    return (align == 0U) ? value : (value / align) * align;
}

static inline uint32_t RoundUpAlign(uint32_t value, uint32_t align)
{
    if (align == 0U) {
        return value;
    }
    return ((value + align - 1U) / align) * align;
}

static inline uint32_t Clamp(uint32_t value, uint32_t minVal, uint32_t maxVal)
{
    return std::max(minVal, std::min(value, maxVal));
}

static inline uint32_t GetFormatId(ge::Format format)
{
    switch (format) {
        case ge::FORMAT_NCHW:
            return FORMAT_ID_NCHW;
        case ge::FORMAT_NHWC:
            return FORMAT_ID_NHWC;
        case ge::FORMAT_NCDHW:
            return FORMAT_ID_NCDHW;
        case ge::FORMAT_NC1HWC0:
            return FORMAT_ID_NC1HWC0;
        case ge::FORMAT_NDC1HWC0:
            return FORMAT_ID_NDC1HWC0;
        case ge::FORMAT_ND:
        default:
            return FORMAT_ID_ND;
    }
}

static inline uint32_t GetDtypeId(ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT16) {
        return BNTR_DTYPE_FP16;
    }
    if (dtype == ge::DT_BF16) {
        return BNTR_DTYPE_BF16;
    }
    return BNTR_DTYPE_FP32;
}

static inline uint32_t GetInputBytes(ge::DataType dtype)
{
    return (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) ? 2U : 4U;
}

static uint32_t CalcReduceTile(
    uint64_t ubUsable,
    uint32_t inputBytes,
    uint32_t vectorBlock,
    uint32_t reduceVal,
    bool useDoubleBuffer)
{
    const uint32_t bufferNum = useDoubleBuffer ? 2U : 1U;

    // raw + fp32 + sq + reduceTmp
    const uint64_t bytesPerElem = static_cast<uint64_t>(inputBytes) + 4ULL + 4ULL + 4ULL;
    uint64_t elem = ubUsable / (static_cast<uint64_t>(bufferNum) * bytesPerElem);
    uint32_t tile = static_cast<uint32_t>(std::max<uint64_t>(1ULL, elem));

    tile = RoundDownAlign(tile, vectorBlock);
    if (tile == 0U) {
        tile = vectorBlock;
    }
    tile = std::min(tile, reduceVal);
    if (tile == 0U) {
        tile = reduceVal;
    }
    return tile;
}

static uint32_t CalcSpatialTile(
    uint64_t ubUsable,
    uint32_t inputBytes,
    uint32_t channelBlock,
    uint32_t vectorBlock,
    uint32_t reduceVal,
    bool useDoubleBuffer)
{
    const uint32_t bufferNum = useDoubleBuffer ? 2U : 1U;

    // raw + fp32 + sq
    const uint64_t perRowBytes =
        static_cast<uint64_t>(channelBlock) *
        (static_cast<uint64_t>(inputBytes) + 4ULL + 4ULL);

    // 常驻：acc_sum + acc_sq
    const uint64_t residentBytes =
        static_cast<uint64_t>(channelBlock) * 4ULL * 2ULL;

    uint64_t tile = 1ULL;
    if (perRowBytes > 0U && ubUsable > residentBytes) {
        tile = (ubUsable - residentBytes) / (static_cast<uint64_t>(bufferNum) * perRowBytes);
    }

    uint32_t spatialTile = static_cast<uint32_t>(std::max<uint64_t>(1ULL, tile));
    spatialTile = std::min(spatialTile, reduceVal);

    // NHWC 走大 tile 档位，减少小循环
    if (spatialTile >= 512U) {
        spatialTile = 512U;
    } else if (spatialTile >= 256U) {
        spatialTile = 256U;
    } else if (spatialTile >= 128U) {
        spatialTile = 128U;
    } else if (spatialTile >= 64U) {
        spatialTile = 64U;
    } else {
        spatialTile = std::min<uint32_t>(reduceVal, 32U);
    }

    (void)vectorBlock;
    return spatialTile;
}

}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is null"), return ge::GRAPH_FAILED);

    BnTrainingReduceTilingData *tiling = context->GetTilingData<BnTrainingReduceTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(
        memset_s(tiling, sizeof(BnTrainingReduceTilingData), 0, sizeof(BnTrainingReduceTilingData)) != EOK,
        OP_LOGE(context, "memset tiling data failed"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape *inputShape = context->GetInputShape(0);
    OP_CHECK_IF(inputShape == nullptr, OP_LOGE(context, "inputShape is null"), return ge::GRAPH_FAILED);

    auto *inputTensor = context->GetInputTensor(0);
    OP_CHECK_IF(inputTensor == nullptr, OP_LOGE(context, "inputTensor is null"), return ge::GRAPH_FAILED);

    const auto format = inputTensor->GetOriginFormat();
    const auto dtype = inputTensor->GetDataType();
    const auto &storageShape = inputShape->GetStorageShape();

    uint32_t n = SafeDim(&storageShape, 0U);
    uint32_t c = 1U;
    uint32_t d = 1U;
    uint32_t h = 1U;
    uint32_t w = 1U;
    uint32_t c0 = 1U;

    uint32_t channelsVal = 1U;
    uint32_t reduceVal = 1U;
    uint32_t outerBlocks = 1U;
    uint32_t formatId = GetFormatId(format);

    if (format == ge::FORMAT_NCHW) {
        c = SafeDim(&storageShape, 1U);
        h = SafeDim(&storageShape, 2U);
        w = SafeDim(&storageShape, 3U);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(h, w));
        outerBlocks = c;
    } else if (format == ge::FORMAT_NHWC) {
        h = SafeDim(&storageShape, 1U);
        w = SafeDim(&storageShape, 2U);
        c = SafeDim(&storageShape, 3U);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(h, w));
        outerBlocks = c;
    } else if (format == ge::FORMAT_NCDHW) {
        c = SafeDim(&storageShape, 1U);
        d = SafeDim(&storageShape, 2U);
        h = SafeDim(&storageShape, 3U);
        w = SafeDim(&storageShape, 4U);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(d, SafeMul(h, w)));
        outerBlocks = c;
    } else if (format == ge::FORMAT_NC1HWC0) {
        c = SafeDim(&storageShape, 1U);     // C1
        h = SafeDim(&storageShape, 2U);
        w = SafeDim(&storageShape, 3U);
        c0 = SafeDim(&storageShape, 4U);
        channelsVal = SafeMul(c, c0);
        reduceVal = SafeMul(n, SafeMul(h, w));
        outerBlocks = c;
    } else if (format == ge::FORMAT_NDC1HWC0) {
        d = SafeDim(&storageShape, 1U);
        c = SafeDim(&storageShape, 2U);     // C1
        h = SafeDim(&storageShape, 3U);
        w = SafeDim(&storageShape, 4U);
        c0 = SafeDim(&storageShape, 5U);
        channelsVal = SafeMul(c, c0);
        reduceVal = SafeMul(n, SafeMul(d, SafeMul(h, w)));
        outerBlocks = c;
    } else {
        const size_t dimCount = storageShape.GetDimNum();
        channelsVal = (dimCount == 0U) ? 1U : SafeDim(&storageShape, 0U);
        reduceVal = 1U;
        for (size_t i = 1U; i < dimCount; ++i) {
            reduceVal = SafeMul(reduceVal, SafeDim(&storageShape, i));
        }
        outerBlocks = channelsVal;
    }

    OP_CHECK_IF(channelsVal == 0U, OP_LOGE(context, "channelsVal is zero"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(reduceVal == 0U, OP_LOGE(context, "reduceVal is zero"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(outerBlocks == 0U, OP_LOGE(context, "outerBlocks is zero"), return ge::GRAPH_FAILED);

    auto *platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platformInfo is null"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    uint32_t coreNum = ascendcPlatform.GetCoreNumAic();
    OP_CHECK_IF(coreNum == 0U, OP_LOGE(context, "AIC coreNum is zero"), return ge::GRAPH_FAILED);

    const uint32_t blockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(blockSize == 0U, OP_LOGE(context, "blockSize is zero"), return ge::GRAPH_FAILED);

    const uint32_t inputBytes = GetInputBytes(dtype);
    const uint32_t dtypeId = GetDtypeId(dtype);
    const uint32_t vectorBlock = std::max<uint32_t>(1U, 32U / std::max<uint32_t>(1U, inputBytes));

    uint64_t ubSize = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0U, OP_LOGE(context, "ubSize is zero"), return ge::GRAPH_FAILED);

    const uint64_t ubUsable = (ubSize > UB_RESERVED_BYTES) ? (ubSize - UB_RESERVED_BYTES) : ubSize;
    const bool useDoubleBuffer = (reduceVal >= 2048U);

    uint32_t channelBlock = 1U;
    uint32_t runtimetilingKey = BNTR_KEY_FALLBACK;
    uint32_t groupId = 0U;

    if (format == ge::FORMAT_NCHW || format == ge::FORMAT_NCDHW) {
        groupId = 0U;
        uint32_t guessed = Clamp(RoundDownAlign(std::max<uint32_t>(8U, blockSize / sizeof(float)), 8U), 8U, 64U);
        channelBlock = std::min(channelsVal, guessed);
        if (channelBlock == 0U) {
            channelBlock = 1U;
        }
        runtimetilingKey = GET_TPL_TILING_KEY(groupId, (reduceVal > T_SMALL) ? 1U : 0U);
    } else if (format == ge::FORMAT_NHWC) {
        groupId = 1U;

        // NHWC：优先让 channelBlock 贴真实 C，避免尾块
        if (channelsVal <= 16U) {
            channelBlock = channelsVal;
        } else if (channelsVal <= 32U) {
            channelBlock = 16U;
        } else if (channelsVal <= 64U) {
            channelBlock = 32U;
        } else {
            channelBlock = 64U;
        }

        channelBlock = std::min(channelsVal, channelBlock);

        runtimetilingKey = GET_TPL_TILING_KEY(groupId, (reduceVal > T_SMALL) ? 1U : 0U);
    } else if (format == ge::FORMAT_NC1HWC0 || format == ge::FORMAT_NDC1HWC0) {
        groupId = 2U;
        channelBlock = std::max<uint32_t>(1U, c0);
        runtimetilingKey = GET_TPL_TILING_KEY(groupId, (reduceVal > T_SMALL) ? 1U : 0U);
    } else {
        channelBlock = 1U;
        runtimetilingKey = BNTR_KEY_FALLBACK;
    }

    const uint32_t channelBlockNum =
        (format == ge::FORMAT_NC1HWC0 || format == ge::FORMAT_NDC1HWC0)
            ? outerBlocks
            : std::max<uint32_t>(1U, CeilDiv(channelsVal, channelBlock, context));

    uint32_t coreUsed = std::min<uint32_t>(coreNum, channelBlockNum);
    coreUsed = std::max<uint32_t>(1U, coreUsed);

    const uint32_t q = channelBlockNum / coreUsed;
    const uint32_t r = channelBlockNum % coreUsed;

    const uint32_t coreData = q + 1U;
    const uint32_t coreTail = q;
    const uint32_t tailChan = r;

    const uint32_t reduceTile = CalcReduceTile(
        ubUsable, inputBytes, vectorBlock, reduceVal, useDoubleBuffer);

    const uint32_t spatialTile = CalcSpatialTile(
        ubUsable, inputBytes, channelBlock, vectorBlock, reduceVal, useDoubleBuffer);

    tiling->tiling_key = runtimetilingKey;
    tiling->core_num = coreNum;
    tiling->used_core_num = coreUsed;
    tiling->channels = channelsVal;
    tiling->reduce_dim = reduceVal;

    tiling->reduce_tile = reduceTile;
    tiling->reduce_tile_num = CeilDiv(reduceVal, reduceTile, context);
    tiling->reduce_tail = reduceVal % reduceTile;

    tiling->spatial_tile = spatialTile;
    tiling->spatial_tile_num = CeilDiv(reduceVal, spatialTile, context);
    tiling->spatial_tail = reduceVal % spatialTile;

    tiling->use_double_buffer = useDoubleBuffer ? 1U : 0U;
    tiling->vector_block = vectorBlock;

    tiling->core_data = coreData;
    tiling->core_tail = coreTail;
    tiling->tail_chan = tailChan;

    tiling->channel_block = channelBlock;
    tiling->channel_block_num = channelBlockNum;

    tiling->dtype_id = dtypeId;
    tiling->format_id = formatId;

    tiling->n_dim = n;
    tiling->c_dim = c;
    tiling->d_dim = d;
    tiling->h_dim = h;
    tiling->w_dim = w;
    tiling->c0_dim = c0;

    context->SetTilingKey(0U);
    context->SetBlockDim(coreUsed);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBnTrainingReduce([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BnTrainingReduce)
    .Tiling(TilingFunc)
    .TilingParse<BnTrainingReduceCompileInfo>(TilingParseForBnTrainingReduce);

}  // namespace optiling