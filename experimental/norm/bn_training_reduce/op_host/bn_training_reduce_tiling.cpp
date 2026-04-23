/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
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

constexpr uint32_t T_SMALL = 1024;
constexpr uint64_t UB_RESERVED_BYTES = 256;

struct BnTrainingReduceCompileInfo {
};

inline uint32_t SafeDim(const gert::Shape *shape, size_t idx)
{
    return (idx >= shape->GetDimNum()) ? 1U : static_cast<uint32_t>(shape->GetDim(idx));
}

inline uint32_t SafeMul(uint32_t a, uint32_t b)
{
    return (a == 0U || b == 0U) ? 0U : a * b;
}

inline uint32_t CeilDiv(uint32_t a, uint32_t b, gert::TilingContext *context)
{
    OP_CHECK_IF(b == 0U, OP_LOGE(context, "CeilDiv: divisor is zero"), return 0U);
    return (a + b - 1U) / b;
}

inline uint32_t RoundDownAlign(uint32_t value, uint32_t align)
{
    return (align == 0U) ? value : (value / align) * align;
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

    uint32_t n = SafeDim(&storageShape, 0);
    uint32_t c = SafeDim(&storageShape, 1);
    uint32_t d = 1U;
    uint32_t h = 1U;
    uint32_t w = 1U;
    uint32_t c0 = 1U;

    uint32_t channelsVal = 1U;
    uint32_t reduceVal = 1U;
    uint32_t formatGroup = 0U;
    uint32_t formatId = 0U;

    if (format == ge::FORMAT_NCHW) {
        formatId = 1U;
        c = SafeDim(&storageShape, 1);
        h = SafeDim(&storageShape, 2);
        w = SafeDim(&storageShape, 3);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(h, w));
    } else if (format == ge::FORMAT_NHWC) {
        formatId = 2U;
        h = SafeDim(&storageShape, 1);
        w = SafeDim(&storageShape, 2);
        c = SafeDim(&storageShape, 3);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(h, w));
    } else if (format == ge::FORMAT_NCDHW) {
        formatId = 3U;
        c = SafeDim(&storageShape, 1);
        d = SafeDim(&storageShape, 2);
        h = SafeDim(&storageShape, 3);
        w = SafeDim(&storageShape, 4);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(d, SafeMul(h, w)));
    } else if (format == ge::FORMAT_NC1HWC0) {
        formatId = 4U;
        formatGroup = 1U;
        c = SafeDim(&storageShape, 1);
        h = SafeDim(&storageShape, 2);
        w = SafeDim(&storageShape, 3);
        c0 = SafeDim(&storageShape, 4);
        channelsVal = SafeMul(c, c0);
        reduceVal = SafeMul(n, SafeMul(h, w));
    } else if (format == ge::FORMAT_NDC1HWC0) {
        formatId = 5U;
        formatGroup = 1U;
        d = SafeDim(&storageShape, 1);
        c = SafeDim(&storageShape, 2);
        h = SafeDim(&storageShape, 3);
        w = SafeDim(&storageShape, 4);
        c0 = SafeDim(&storageShape, 5);
        channelsVal = SafeMul(c, c0);
        reduceVal = SafeMul(n, SafeMul(d, SafeMul(h, w)));
    } else {
        const size_t dimCount = storageShape.GetDimNum();
        channelsVal = (dimCount == 0U) ? 1U : SafeDim(&storageShape, 0);
        reduceVal = 1U;
        for (size_t i = 1; i < dimCount; ++i) {
            reduceVal = SafeMul(reduceVal, SafeDim(&storageShape, i));
        }
        formatId = 0U;
        formatGroup = 0U;
    }

    OP_CHECK_IF(channelsVal == 0U, OP_LOGE(context, "channelsVal is zero"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(reduceVal == 0U, OP_LOGE(context, "reduceVal is zero"), return ge::GRAPH_FAILED);

    auto *platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platformInfo is null"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = ascendcPlatform.GetCoreNumAic();
    }
    OP_CHECK_IF(coreNum == 0U, OP_LOGE(context, "coreNum is zero"), return ge::GRAPH_FAILED);

    const uint32_t blockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(blockSize == 0U, OP_LOGE(context, "blockSize is zero"), return ge::GRAPH_FAILED);

    uint32_t channelAlign = std::max<uint32_t>(1U, blockSize / sizeof(float));
    if (channelAlign == 0U) {
        channelAlign = 8U;
    }

    // packed 格式按完整 C0 分块，避免把一个 C0 tile 拆成两半
    uint32_t channelBlock = channelAlign;

    if (format == ge::FORMAT_NC1HWC0 || format == ge::FORMAT_NDC1HWC0) {
        channelBlock = std::max<uint32_t>(1U, c0);
    } else if (format == ge::FORMAT_NHWC) {
        channelBlock = channelsVal;
    }

    const uint32_t channelBlockNum = std::max<uint32_t>(1U, CeilDiv(channelsVal, channelBlock, context));
    uint32_t coreUsed = std::min<uint32_t>(coreNum, channelBlockNum);
    coreUsed = std::max<uint32_t>(1U, coreUsed);

    const uint32_t q = channelBlockNum / coreUsed;
    const uint32_t r = channelBlockNum % coreUsed;

    const uint32_t coreData = q + 1U;
    const uint32_t coreTail = q;
    const uint32_t tailChan = r;

    uint32_t inputBytes = 4U;
    uint32_t dtypeId = BNTR_DTYPE_FP32;
    if (dtype == ge::DT_FLOAT16) {
        inputBytes = 2U;
        dtypeId = BNTR_DTYPE_FP16;
    } else if (dtype == ge::DT_BF16) {
        inputBytes = 2U;
        dtypeId = BNTR_DTYPE_BF16;
    }

    uint64_t ubSize = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0U, OP_LOGE(context, "ubSize is zero"), return ge::GRAPH_FAILED);

    const uint32_t alignElem = std::max<uint32_t>(1U, 32U / inputBytes);
    const uint32_t bufferNum = (reduceVal > T_SMALL) ? 2U : 1U;
    const uint64_t ubUsable = (ubSize > UB_RESERVED_BYTES) ? (ubSize - UB_RESERVED_BYTES) : ubSize;

    uint64_t maxElem = ubUsable / (static_cast<uint64_t>(bufferNum) * inputBytes);
    uint32_t reduceTile = static_cast<uint32_t>(std::max<uint64_t>(1ULL, maxElem));

    reduceTile = RoundDownAlign(reduceTile, alignElem);
    reduceTile = std::min<uint32_t>(reduceTile, reduceVal);
    if (reduceTile == 0U) {
        reduceTile = 1U;
    }

    const uint32_t reduceTileNum = CeilDiv(reduceVal, reduceTile, context);
    const uint32_t reduceTail = reduceVal % reduceTile;
    const uint32_t useDoubleBuffer = (bufferNum == 2U && reduceVal > reduceTile) ? 1U : 0U;

    // const uint32_t sizeClass = (reduceVal > T_SMALL) ? 1U : 0U;
    // const uint32_t tilingKey = GET_TPL_TILING_KEY(formatGroup, sizeClass);
    // context->SetTilingKey(tilingKey);

    tiling->core_num=coreUsed;
    tiling->channels=channelsVal;
    tiling->reduce_dim=reduceVal;

    tiling->reduce_tile=reduceTile;
    tiling->reduce_tile_num=reduceTileNum;
    tiling->reduce_tail=reduceTail;
    tiling->use_double_buffer=useDoubleBuffer;

    tiling->core_data=coreData;
    tiling->core_tail=coreTail;
    tiling->tail_chan=tailChan;

    tiling->channel_block=channelBlock;
    tiling->dtype_id=dtypeId;
    tiling->format_id=formatId;
    tiling->n_dim=n;
    tiling->c_dim=c;
    tiling->d_dim=d;
    tiling->h_dim=h;
    tiling->w_dim=w;
    tiling->c0_dim=c0;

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