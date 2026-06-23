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
 * \file adaptive_avg_pool2d_nhwc_tiling.cpp
 * \brief
 */

#include "adaptive_avg_pool2d_nhwc_tiling.h"
#include <sstream>

namespace optiling {

static constexpr uint32_t RESERVED_UB_SIZE = 10U * 1024U;
static constexpr uint32_t INDEX_BUF_SIZE = 3U * 1024U;
static constexpr uint32_t INDEX_BUF_NUM = 4;

static constexpr int32_t MODE_SPLIT_C = 3;
static constexpr int32_t MODE_SPLIT_W = 4;
static constexpr int32_t MODE_MULTI_W = 5;

static constexpr int64_t BLOCK_SIZE = 32;
static constexpr int64_t MAX_INPUT_TILE_NUM = 4095;
static constexpr int64_t MAX_INPUT_W_NUM = 4095;
static constexpr int64_t FLOAT32_BYTES = 4;
static constexpr int64_t FLOAT16_BYTES = 2;

bool AdaptiveAvgPool2dNhwcTiling::IsCapable()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool2dNhwcTiling IsCapable check.");
    // NHWC format: data layout is [N, H, W, C]
    // This mode is suitable when format is NHWC
    if (input_.dataFormat != ge::Format::FORMAT_NHWC && input_.dataFormat != ge::Format::FORMAT_NDHWC) {
        return false;
    }
    return true;
}

void AdaptiveAvgPool2dNhwcTiling::ComputeCoreTilingStrategy()
{
    uint64_t outputNum = nhwcInfo_.dimN * nhwcInfo_.outH * nhwcInfo_.outW;
    uint64_t coreNum = input_.coreNum;

    if (outputNum < coreNum) {
        nhwcInfo_.formerNum = outputNum;
        nhwcInfo_.tailNum = 0UL;
        nhwcInfo_.formerLength = 1UL;
        nhwcInfo_.tailLength = 0UL;
        nhwcInfo_.coreNums = outputNum;
    } else if (outputNum % coreNum == 0UL) {
        nhwcInfo_.formerNum = coreNum;
        nhwcInfo_.tailNum = 0UL;
        nhwcInfo_.formerLength = outputNum / coreNum;
        nhwcInfo_.tailLength = 0UL;
        nhwcInfo_.coreNums = coreNum;
    } else {
        nhwcInfo_.formerNum = outputNum % coreNum;
        nhwcInfo_.tailNum = coreNum - nhwcInfo_.formerNum;
        nhwcInfo_.formerLength = outputNum / coreNum + 1UL;
        nhwcInfo_.tailLength = outputNum / coreNum;
        nhwcInfo_.coreNums = coreNum;
    }
}

void AdaptiveAvgPool2dNhwcTiling::ComputeUBTilingStrategy()
{
    int32_t dataTypeSize = input_.xDtype == ge::DT_FLOAT ? FLOAT32_BYTES : FLOAT16_BYTES;
    int32_t needCast = input_.xDtype == ge::DT_FLOAT ? 0 : 1;

    nhwcInfo_.maxWindowWLength = (nhwcInfo_.outW + nhwcInfo_.inW + nhwcInfo_.outW - 1UL) / nhwcInfo_.outW;

    uint64_t ubSize = input_.ubSize - RESERVED_UB_SIZE - INDEX_BUF_SIZE;
    uint64_t alignNum = static_cast<uint64_t>(BLOCK_SIZE) / dataTypeSize;
    uint64_t tileLen =
        ubSize /
        (2UL * static_cast<uint64_t>(dataTypeSize) + sizeof(float) * static_cast<uint64_t>(1 + needCast)) / alignNum *
        alignNum;
    uint64_t alignC = (nhwcInfo_.dimC + alignNum - 1UL) / alignNum * alignNum;

    uint64_t doubleC = 2UL * alignC;
    if (doubleC > tileLen) {
        nhwcInfo_.modeKey = MODE_SPLIT_C;
        nhwcInfo_.cTileLength = alignC > tileLen ? tileLen : alignC;
        uint64_t tileTailLen = nhwcInfo_.dimC % nhwcInfo_.cTileLength;
        nhwcInfo_.atomicAddNum = (tileTailLen < alignNum) && (tileTailLen != 0UL) ? 1UL : 0UL;
        return;
    }

    if (nhwcInfo_.dimC < alignNum) {
        nhwcInfo_.atomicAddNum = (alignC - 1UL) / nhwcInfo_.dimC;
    }

    uint64_t inputTileNum = (ubSize / alignC - static_cast<uint64_t>(dataTypeSize) -
                             sizeof(float) * static_cast<uint64_t>(1 + needCast)) /
                            static_cast<uint64_t>(dataTypeSize);
    if (inputTileNum < nhwcInfo_.maxWindowWLength) {
        nhwcInfo_.modeKey = MODE_SPLIT_W;
        nhwcInfo_.inputTileNum = inputTileNum < static_cast<uint64_t>(MAX_INPUT_TILE_NUM) ?
                                     inputTileNum :
                                     static_cast<uint64_t>(MAX_INPUT_TILE_NUM);
        return;
    }

    uint64_t windowWNum = (ubSize / alignC - sizeof(float) * needCast) /
                          ((nhwcInfo_.maxWindowWLength + 1UL) * static_cast<uint64_t>(dataTypeSize) + sizeof(float));

    nhwcInfo_.modeKey = MODE_MULTI_W;
    windowWNum = windowWNum * nhwcInfo_.maxWindowWLength < static_cast<uint64_t>(MAX_INPUT_W_NUM) ?
                     windowWNum :
                     static_cast<uint64_t>(MAX_INPUT_W_NUM) / nhwcInfo_.maxWindowWLength;
    nhwcInfo_.windowWNum = windowWNum < nhwcInfo_.outW ? windowWNum : nhwcInfo_.outW;

    if (windowWNum == 0UL) {
        nhwcInfo_.modeKey = MODE_SPLIT_C;
        nhwcInfo_.cTileLength = alignC > tileLen ? tileLen : alignC;
    }
}

void AdaptiveAvgPool2dNhwcTiling::SetTilingData()
{
    AdaptiveAvgPool2dNhwcTilingData* tilingData = context_->GetTilingData<AdaptiveAvgPool2dNhwcTilingData>();
    tilingData->dimC = nhwcInfo_.dimC;
    tilingData->cTileLength = nhwcInfo_.cTileLength;
    tilingData->inH = nhwcInfo_.inH;
    tilingData->inW = nhwcInfo_.inW;
    tilingData->outH = nhwcInfo_.outH;
    tilingData->outW = nhwcInfo_.outW;
    tilingData->formerLength = nhwcInfo_.formerLength;
    tilingData->formerNum = nhwcInfo_.formerNum;
    tilingData->tailLength = nhwcInfo_.tailLength;
    tilingData->tailNum = nhwcInfo_.tailNum;
    tilingData->indexBufLen = nhwcInfo_.indexBufLen;
    tilingData->windowWNum = nhwcInfo_.windowWNum;
    tilingData->maxWindowWLength = nhwcInfo_.maxWindowWLength;
    tilingData->inputTileNum = nhwcInfo_.inputTileNum;
    tilingData->atomicAddNum = nhwcInfo_.atomicAddNum;
}

void AdaptiveAvgPool2dNhwcTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "modeKey: " << nhwcInfo_.modeKey;
    info << ", coreNums: " << nhwcInfo_.coreNums;
    info << ", dimC: " << nhwcInfo_.dimC;
    info << ", cTileLength: " << nhwcInfo_.cTileLength;
    info << ", inH: " << nhwcInfo_.inH;
    info << ", inW: " << nhwcInfo_.inW;
    info << ", outH: " << nhwcInfo_.outH;
    info << ", outW: " << nhwcInfo_.outW;
    info << ", formerLength: " << nhwcInfo_.formerLength;
    info << ", formerNum: " << nhwcInfo_.formerNum;
    info << ", tailLength: " << nhwcInfo_.tailLength;
    info << ", tailNum: " << nhwcInfo_.tailNum;
    info << ", indexBufLen: " << nhwcInfo_.indexBufLen;
    info << ", windowWNum: " << nhwcInfo_.windowWNum;
    info << ", maxWindowWLength: " << nhwcInfo_.maxWindowWLength;
    info << ", inputTileNum: " << nhwcInfo_.inputTileNum;
    info << ", atomicAddNum: " << nhwcInfo_.atomicAddNum;
    info << std::endl;

    OP_LOGI("AdaptiveAvgPool2dNhwc", "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool2dNhwcTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool2dNhwcTiling DoOpTiling start.");

    nhwcInfo_.dimN = input_.nIn;
    nhwcInfo_.dimC = input_.cIn;
    nhwcInfo_.inH = input_.hIn;
    nhwcInfo_.inW = input_.wIn;
    nhwcInfo_.outH = input_.hOut;
    nhwcInfo_.outW = input_.wOut;
    nhwcInfo_.indexBufLen = static_cast<uint64_t>(INDEX_BUF_SIZE) / static_cast<uint64_t>(INDEX_BUF_NUM) / sizeof(int64_t);

    ComputeCoreTilingStrategy();
    ComputeUBTilingStrategy();
    SetTilingData();
    PrintTilingData();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dNhwcTiling::PostTiling()
{
    context_->SetBlockDim(nhwcInfo_.coreNums);
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool2dNhwcTiling::GetTilingKey() const
{
    switch (nhwcInfo_.modeKey) {
        case MODE_SPLIT_C:
            return GET_TPL_TILING_KEY(TPL_SPLIT_C_KERNEL, TPL_INT32_UINT32, TPL_NC_FACTOR_64, TPL_BIG_KERNEL_NDDMA);
        case MODE_SPLIT_W:
            return GET_TPL_TILING_KEY(TPL_SPLIT_W_KERNEL, TPL_INT32_UINT32, TPL_NC_FACTOR_64, TPL_BIG_KERNEL_NDDMA);
        case MODE_MULTI_W:
            return GET_TPL_TILING_KEY(TPL_MULTI_W_KERNEL, TPL_INT32_UINT32, TPL_NC_FACTOR_64, TPL_BIG_KERNEL_NDDMA);
        default:
            return GET_TPL_TILING_KEY(TPL_SPLIT_C_KERNEL, TPL_INT32_UINT32, TPL_NC_FACTOR_64, TPL_BIG_KERNEL_NDDMA);
    }
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dNhwcTiling, 0);

} // namespace optiling