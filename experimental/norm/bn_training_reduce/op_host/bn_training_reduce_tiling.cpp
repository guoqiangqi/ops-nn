/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "util/platform_util.h"

#include "../op_kernel/bn_training_reduce_tiling_data.h"
#include "../op_kernel/bn_training_reduce_tiling_key.h"

#include <algorithm>

namespace optiling
{
namespace
{

constexpr uint32_t T_SMALL = 1024;
constexpr uint64_t UB_RESERVED_BYTES = 256;

inline uint32_t SafeDim(const gert::Shape *shape, size_t idx)
{
    return (idx >= shape->GetDimNum()) ? 1U : static_cast<uint32_t>(shape->GetDim(idx));
}

inline uint32_t SafeMul(uint32_t a, uint32_t b)
{
    return (a == 0 || b == 0) ? 0U : a * b;
}

inline uint32_t CeilDiv(uint32_t a, uint32_t b, gert::TilingContext *context)
{
    OP_CHECK_IF(b == 0, OP_LOGE(context, "CeilDiv: divisor is zero"), return 0);
    return (a + b - 1) / b;
}

inline uint32_t RoundDownAlign(uint32_t value, uint32_t align)
{
    return (align == 0) ? value : (value / align) * align;
}

} // namespace

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is null"), return ge::GRAPH_FAILED);

    const gert::StorageShape *inputShape = context->GetInputShape(0);
    OP_CHECK_IF(inputShape == nullptr, OP_LOGE(context, "inputShape is null"), return ge::GRAPH_FAILED);

    auto format = context->GetInputTensor(0)->GetOriginFormat();
    auto dtype = context->GetInputTensor(0)->GetDataType();

    // const auto shape = inputShape->GetStorageShape();
    // const auto &dimNum = shape.GetDimNum();
    const auto &storageShape = inputShape->GetStorageShape();

    uint32_t n = SafeDim(&storageShape, 0);
    uint32_t c = SafeDim(&storageShape, 1);
    uint32_t d = 1;
    uint32_t h = 1;
    uint32_t w = 1;
    uint32_t c0 = 1;

    uint32_t channelsVal = 1;
    uint32_t reduceVal = 1;
    uint32_t formatGroup = 0;
    uint32_t formatId = 0;

    // ===== format解析 =====
    if (format == ge::FORMAT_NCHW)
    {
        formatId = 1;
        c = SafeDim(&storageShape, 1);
        h = SafeDim(&storageShape, 2);
        w = SafeDim(&storageShape, 3);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(h, w));
    }
    else if (format == ge::FORMAT_NHWC)
    {
        formatId = 2;
        h = SafeDim(&storageShape, 1);
        w = SafeDim(&storageShape, 2);
        c = SafeDim(&storageShape, 3);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(h, w));
    }
    else if (format == ge::FORMAT_NCDHW)
    {
        formatId = 3;
        c = SafeDim(&storageShape, 1);
        d = SafeDim(&storageShape, 2);
        h = SafeDim(&storageShape, 3);
        w = SafeDim(&storageShape, 4);
        channelsVal = c;
        reduceVal = SafeMul(n, SafeMul(d, SafeMul(h, w)));
    }
    else if (format == ge::FORMAT_NC1HWC0)
    {
        formatId = 4;
        formatGroup = 1;
        c = SafeDim(&storageShape, 1);
        h = SafeDim(&storageShape, 2);
        w = SafeDim(&storageShape, 3);
        c0 = SafeDim(&storageShape, 4);
        channelsVal = SafeMul(c, c0);
        reduceVal = SafeMul(n, SafeMul(h, w));
    }
    else if (format == ge::FORMAT_NDC1HWC0)
    {
        formatId = 5;
        formatGroup = 1;
        d = SafeDim(&storageShape, 1);
        c = SafeDim(&storageShape, 2);
        h = SafeDim(&storageShape, 3);
        w = SafeDim(&storageShape, 4);
        c0 = SafeDim(&storageShape, 5);
        channelsVal = SafeMul(c, c0);
        reduceVal = SafeMul(n, SafeMul(d, SafeMul(h, w)));
    }
    else
    {
        size_t dimCount = storageShape.GetDimNum();
        channelsVal = (dimCount == 0) ? 1U : SafeDim(&storageShape, 0);
        reduceVal = 1;
        for (size_t i = 1; i < dimCount; ++i)
        {
            reduceVal = SafeMul(reduceVal, SafeDim(&storageShape, i));
        }
    }

    OP_CHECK_IF(channelsVal <= 0, OP_LOGE(context, "invalid channelsVal"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(reduceVal <= 0, OP_LOGE(context, "invalid reduceVal"), return ge::GRAPH_FAILED);

    // ===== 平台信息 =====
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platformInfo is null"), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0)
    {
        coreNum = ascendcPlatform.GetCoreNumAic();
    }
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "invalid coreNum"), return ge::GRAPH_FAILED);

    uint32_t blockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(blockSize <= 0, OP_LOGE(context, "invalid blockSize"), return ge::GRAPH_FAILED);

    // uint32_t channelAlign = std::max<uint32_t>(1U, blockSize / sizeof(float));
    constexpr uint32_t CHANNEL_ALIGN_BLOCK = 8; 
    uint32_t channelAlign = CHANNEL_ALIGN_BLOCK;

    uint32_t channelBlockNum = std::max<uint32_t>(1U, CeilDiv(channelsVal, channelAlign, context));
    uint32_t coreUsed = std::min<uint32_t>(coreNum, channelBlockNum);
    coreUsed = std::max<uint32_t>(1U, coreUsed);

    uint32_t q = channelBlockNum / coreUsed;
    uint32_t r = channelBlockNum % coreUsed;

    uint32_t coreData = q + 1;
    uint32_t coreTail = q;
    uint32_t tailChan = r;

    // ===== dtype =====
    uint32_t inputBytes = 4;
    uint32_t dtypeId = BNTR_DTYPE_FP32;

    if (dtype == ge::DT_FLOAT16)
    {
        inputBytes = 2;
        dtypeId = BNTR_DTYPE_FP16;
    }
    else if (dtype == ge::DT_BF16)
    {
        inputBytes = 2;
        dtypeId = BNTR_DTYPE_BF16;
    }

    // ===== UB计算 =====
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "invalid ubSize"), return ge::GRAPH_FAILED);

    uint32_t alignElem = std::max<uint32_t>(1U, 32U / inputBytes);

    uint32_t bufferNum = (reduceVal > T_SMALL) ? 2U : 1U;
    uint64_t ubUsable = (ubSize > UB_RESERVED_BYTES) ? (ubSize - UB_RESERVED_BYTES) : ubSize;

    uint64_t maxElem = ubUsable / (static_cast<uint64_t>(bufferNum) * inputBytes);
    uint32_t reduceTile = static_cast<uint32_t>(std::max<uint64_t>(1ULL, maxElem));

    reduceTile = RoundDownAlign(reduceTile, alignElem);
    reduceTile = std::min<uint32_t>(reduceTile, reduceVal);

    uint32_t reduceTileNum = CeilDiv(reduceVal, reduceTile, context);
    uint32_t reduceTail = reduceVal % reduceTile;

    uint32_t useDoubleBuffer = (bufferNum == 2U && reduceVal > reduceTile) ? 1U : 0U;

    // ===== tilingKey（已去魔法数字）=====
    uint32_t sizeClass = (reduceVal > T_SMALL) ? 1U : 0U;
    uint32_t tilingKey = GET_TPL_TILING_KEY(formatGroup, sizeClass);

    context->SetTilingKey(tilingKey);

    // ===== 填充tiling =====
    BnTrainingReduceTilingData tiling;

    tiling.set_core_num(coreUsed);
    tiling.set_channels(channelsVal);
    tiling.set_reduce_dim(reduceVal);

    tiling.set_reduce_tile(reduceTile);
    tiling.set_reduce_tile_num(reduceTileNum);
    tiling.set_reduce_tail(reduceTail);
    tiling.set_use_double_buffer(useDoubleBuffer);

    tiling.set_core_data(coreData);
    tiling.set_core_tail(coreTail);
    tiling.set_tail_chan(tailChan);

    tiling.set_channel_block(channelAlign);
    tiling.set_dtype_id(dtypeId);
    tiling.set_format_id(formatId);

    tiling.set_n_dim(n);
    tiling.set_c_dim(c);
    tiling.set_d_dim(d);
    tiling.set_h_dim(h);
    tiling.set_w_dim(w);
    tiling.set_c0_dim(c0);

    context->SetBlockDim(coreUsed);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BnTrainingReduce).Tiling(TilingFunc);

} // namespace optiling