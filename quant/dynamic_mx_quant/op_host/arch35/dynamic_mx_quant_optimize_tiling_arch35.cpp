/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file dynamic_mx_quant_optimize_tiling.cpp
 * \brief
 */
#include "dynamic_mx_quant_tiling_arch35.h"
#include <cmath>
#include "platform/platform_info.h"

using namespace std;
using namespace ge;
using namespace AscendC;

namespace optiling {
constexpr int64_t INDEX_ATTR_AXIS = 0;
constexpr int64_t INDEX_ATTR_ROUND_MODE = 1;
constexpr int64_t INDEX_ATTR_DST_DTYPE = 2;
constexpr int64_t INDEX_ATTR_BLOCK_SIZE = 3;
constexpr int64_t INDEX_ATTR_SCALE_ALG = 4;
constexpr int64_t BYTES_OF_INPUT_TYPE = 2;
constexpr int64_t MAX_BYTES_OF_OUTPUT_TYPE = 1;
constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_FOUR = 4;
constexpr int64_t DIGIT_TEN_THOUSAND = 10000;
constexpr int64_t DIGIT_THOUSAND = 1000;
constexpr int64_t DIGIT_HUNDRED = 100;
constexpr int64_t DIGIT_TEN = 10;
constexpr int64_t N_BUFFER = 2;
constexpr int64_t EXIST_NODE_NUM = 3;
constexpr int64_t ATTR_BLOCK_SIZE = 32;
constexpr int64_t AXIS_NUM_AFTER_MERGE = 3;
constexpr int64_t NEW_SHAPE_INDEX_TWO = 2;
constexpr int64_t WORKSPACE_SIZE = 32;
constexpr int64_t WORKSPACE_ALIGN_SIZE = 512;
constexpr int64_t OPTIMISE_MAX_BLOCK_SIZE = 320;
constexpr int64_t DYNAMIC_MX_QUANT_MAX_BLOCK_SIZE = 1024;
constexpr int64_t NUM_TWO = 2;
const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};
const std::set<ge::DataType> INPUT_FP16_DTYPE_SET = {ge::DT_FLOAT16};
// FLOATX_EYMZ: Total bit of one float is X, in which first 1 bit for sign, following Y bit for exponent and Z bit for
// mantissa.
const std::set<ge::DataType> Y_SUPPORT_DTYPE_SET = {
    ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP4_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP8_SET = {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> OUTPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};
constexpr int64_t DIM1_BLOCK_COUNT = 8;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t TAIL_TILING_KEY_DIGIT = 4;
constexpr int64_t SINGLE_LOOP_MIN_COLS = 128;
constexpr int64_t N_ALIGN32 = 32;
constexpr int64_t N_ALIGN64 = 64;
constexpr int64_t N_ALIGN128 = 128;
constexpr int64_t RESERVED_UB_SIZE = 1024;
constexpr int64_t BLOCK_PER_GROUP = 2;
constexpr int64_t UINT16_BYTES_SIZE = 2;
constexpr int64_t UINT8_BYTES_SIZE = 1;

template <typename T>
static inline uint64_t GetRemainder(uint64_t num, T div)
{
    return div == 0 ? div : num % div;
}

// tilingParam的其他所有值SettilingParam_
ge::graphStatus DynamicMxQuantOptimzieTiling::DoTiling()
{
    OP_LOGD(context_->GetnodeName(), "Enter DynamicMxQuantOptimzieTiling DoTiling.");

    OP_CHECK_IF(
        SettilingParam_() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "DynamicMxQuantOptimzieTiling SettilingParam_ Failed"),
        return ge::GRAPH_FAILED);

    SetTilingKey();
    SetTilingData();
    PrintTilingData();
    if (tilingData.GetDataSize() > context_->GetRawTilingData()->GetCapacity()) {
        OP_LOGD(context_->GetNodeName(), "Tiling DataSize Greater than capacity, please check.");
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    OP_LOGD(context_->GetNodeName(), "Tiling usedCoreNum is %lu.", tilingParam_.usedCoreNum);
    context_->SetBlockDim(tilingParam_.usedCoreNum);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = tilingParam_.workspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicMxQuantOptimzieTiling::SetTilingParam()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicMxQuantOptimzieTiling SetTilingParam.");

    auto xShapePtr = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    // 调整axis取值，使其始终为非负整数
    tilingParam_.axis = tilingParam_.axis >= 0 ? tilingParam_.axis : tilingParam_.axis + xShape.GetDimNum();
    // 获取量化轴输入的shape大小
    int64_t dimSize = xShape.GetDim(tilingParam_.axis);
    if (dimSize < tilingParam_.blockSize) {
        tilingParam_.blockSize = dimSize;
    }
    for (int64_t i = 0; i < tilingParam_.axis; i++) {
        tilingParam_.preAxisSize *= xShape.GetDim(i);
    }
    // 得到量化轴除blockSize的余数
    tilingParam_.tailBlockSize = GetRemainder(dimSize, tilingParam_.blockSize);
    // 如果非对齐，则需要Pad
    tilingParam_.isPad = tilingParam_.tailBlockSize != 0;
    // 如果等于0，将尾轴设置成blockSize
    if (tilingParam_.tailBlockSize == 0) {
        tilingParam_.tailBlockSize = tilingParam_.blockSize;
    }

    tilingParam_.quantAxisSize = dimSize;
    for (size_t i = tilingParam_.axis + 1; i < xShape.GetDimNum(); i++) {
        tilingParam_.postAxisSize *= xShape.GetDim(i);
    }
    // 对齐量化轴和尾轴
    tilingParam_.nAlignNum = N_ALIGN128;
    CalShapeAlign();
    // 一次ub可以算多少个group
    CalGroupNumForUb();
    if (tilingParam_.groupPerUb == 0) {
        tilingParam_.isOptimize = false;
        OP_LOGD(context_->GetNodeName(), "Shape too large to fit the optimal template.");
        return ge::GRAPH_FAILED;
    }
    // 分核
    SplitCore();
    // 量化轴是否需要补block
    tilingParam_.quantAxisIsOdd = Ops::Base::CeilDiv(tilingParam_.quantAxisSize, tilingParam_.blockSize) % NUM_TWO;

    return ge::GRAPH_SUCCESS;
}

void DynamicMxQuantOptimzieTiling::CalGroupNumForUb()
{
    uint64_t xUbSize = tilingParam_.nAlignNum * tilingParam_.blockSize * BLOCK_PER_GROUP * BYTES_OF_INPUT_TYPE;
    uint64_t yUbSize = tilingParam_.nAlignNum * tilingParam_.blockSize * BLOCK_PER_GROUP * MAX_BYTES_OF_OUTPUT_TYPE;
    uint64_t scaleUbSize = BLOCK_PER_GROUP * tilingParam_.nAlignNum * UINT8_BYTES_SIZE; // scale is fp8
    if (tilingParam_.postAxisSize > N_ALIGN128) {
        uint64_t tmpBufferUbSize = BLOCK_PER_GROUP * tilingParam_.nAlignNum * UINT16_BYTES_SIZE;     // for 1 / scale
        uint64_t tmpScaleBufferUbSize = BLOCK_PER_GROUP * tilingParam_.nAlignNum * UINT8_BYTES_SIZE; // for scale interleave
        tilingParam_.groupPerUb = (tilingParam_.ubSize - RESERVED_UB_SIZE) / N_BUFFER /
                                  (xUbSize + yUbSize + scaleUbSize + tmpBufferUbSize + tmpScaleBufferUbSize);
    } else {
        tilingParam_.groupPerUb =
            (tilingParam_.ubSize - RESERVED_UB_SIZE) / N_BUFFER / (xUbSize + yUbSize + scaleUbSize);
    }
}

void DynamicMxQuantOptimzieTiling::SplitCore()
{
    /*
       分核逻辑：
       小尾轴：以group为单位分核，group指竖直方向相邻两个block块
       大尾轴：以groupPerUb块的block的大小为单位分核
    */
    if (tilingParam_.postAxisSize <= N_ALIGN128) { // 小尾轴
        tilingParam_.totalGroupNum =
            tilingParam_.preAxisSize * tilingParam_.mAlignGroupSize * tilingParam_.nAlignBlockSize;
        tilingParam_.groupPerCore = Ops::Base::CeilDiv(tilingParam_.totalGroupNum, tilingParam_.totalCoreNum);
        tilingParam_.groupPerTail = tilingParam_.totalGroupNum % tilingParam_.groupPerCore;
        tilingParam_.usedCoreNum = Ops::Base::CeilDiv(tilingParam_.totalGroupNum, tilingParam_.groupPerCore);
        tilingParam_.totalBlockNum = tilingParam_.totalGroupNum * BLOCK_PER_GROUP;

        if (tilingParam_.groupPerUb * NUM_TWO * tilingParam_.usedCoreNum < tilingParam_.totalBlockNum) {
            tilingParam_.blockNumPerTask = tilingParam_.groupPerUb * NUM_TWO;
        } else {
            tilingParam_.blockNumPerTask = Ops::Base::CeilAlign(
                Ops::Base::CeilDiv(tilingParam_.totalBlockNum, tilingParam_.usedCoreNum), BLOCK_PER_GROUP);
        }
        tilingParam_.totalTaskNum = Ops::Base::CeilDiv(tilingParam_.totalBlockNum, tilingParam_.blockNumPerTask);

        // 尾轴是否需要补
        tilingParam_.needPadPostAxis = tilingParam_.postAxisSize % tilingParam_.nAlignNum != 0;
    } else { // 大尾轴
        tilingParam_.nAlignBlockSize = Ops::Base::CeilDiv(tilingParam_.postAxisSize, N_ALIGN128);
        tilingParam_.mAlignBlockSize =
            Ops::Base::CeilDiv(tilingParam_.quantAxisSize, tilingParam_.groupPerUb * NUM_TWO * tilingParam_.blockSize);
        tilingParam_.totalTaskNum =
            tilingParam_.preAxisSize * tilingParam_.nAlignBlockSize * tilingParam_.mAlignBlockSize;
        tilingParam_.usedCoreNum = std::min(tilingParam_.totalCoreNum, tilingParam_.totalTaskNum);
        tilingParam_.rowPerHeadCore = Ops::Base::CeilDiv(tilingParam_.totalTaskNum, tilingParam_.totalCoreNum);
        tilingParam_.rowPerTailCore = tilingParam_.totalTaskNum / tilingParam_.totalCoreNum;
    }
}

ge::graphStatus DynamicMxQuantOptimzieTiling::CalShapeAlign()
{
    // 量化轴对齐blockSize后元素个数, 量化轴包含的block块个数
    tilingParam_.mAlignSize = Ops::Base::CeilAlign(tilingParam_.quantAxisSize, tilingParam_.blockSize);
    tilingParam_.mAlignBlockSize = Ops::Base::CeilDiv(tilingParam_.quantAxisSize, tilingParam_.blockSize);

    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputYPtr);
    auto yDtype = outputYPtr->GetDataType();
    // 融合尾轴对齐32,64,128三档后元素个数和包含块个数
    if (tilingParam_.postAxisSize <= N_ALIGN32) {
        tilingParam_.nAlignNum = N_ALIGN32;
    } else if (tilingParam_.postAxisSize <= N_ALIGN64) {
        tilingParam_.nAlignNum = N_ALIGN64;
    } else {
        tilingParam_.nAlignNum = N_ALIGN128;
    }
    if (tilingParam_.nAlignNum == N_ALIGN32 && (Y_SUPPORT_DTYPE_FP4_SET.count(yDtype) != 0)) {
        tilingParam_.nAlignNum = N_ALIGN64;
    }
    // 尾轴对齐之后的元素个数
    tilingParam_.nAlignSize = Ops::Base::CeilAlign(tilingParam_.postAxisSize, tilingParam_.nAlignNum);
    tilingParam_.nAlignBlockSize = Ops::Base::CeilDiv(tilingParam_.postAxisSize, tilingParam_.nAlignNum);
    // 量化轴可分的group的个数
    tilingParam_.mAlignGroupSize = Ops::Base::CeilDiv(tilingParam_.quantAxisSize, tilingParam_.blockSize * NUM_TWO);

    return ge::GRAPH_SUCCESS;
}

void DynamicMxQuantOptimzieTiling::SetTilingKey()
{
    // 万位数为1、2，本别代表融合尾轴大于128和融合尾轴小于等于128
    int64_t tenThousandDigit = tilingParam_.postAxisSize <= N_ALIGN128 ? DIGIT_ONE : DIGIT_TWO;
    tilingParam_.tilingKey = tenThousandDigit * DIGIT_TEN_THOUSAND;
}

void DynamicMxQuantOptimzieTiling::SetTilingData()
{
    tilingData.set_totalCoreNum(tilingParam_.totalCoreNum);
    tilingData.set_usedCoreNum(tilingParam_.usedCoreNum);
    tilingData.set_roundMode(tilingParam_.roundMode);
    tilingData.set_dstType(tilingParam_.dstType);
    tilingData.set_blockSize(tilingParam_.blockSize);
    int64_t isPad = tilingParam_.isPad ? 1 : 0;
    tilingData.set_isPad(isPad);
    tilingData.set_scaleAlg(tilingParam_.scaleAlg);
    tilingData.set_tailBlockSize(tilingParam_.tailBlockSize);
    tilingData.set_tilingKey(tilingParam_.tilingKey);
    tilingData.set_quantAxisSize(tilingParam_.quantAxisSize);
    tilingData.set_preAxisSize(tilingParam_.preAxisSize);
    tilingData.set_postAxisSize(tilingParam_.postAxisSize);
    tilingData.set_mAlignSize(tilingParam_.mAlignSize);
    tilingData.set_nAlignSize(tilingParam_.nAlignSize);
    tilingData.set_mAlignBlockSize(tilingParam_.mAlignBlockSize);
    tilingData.set_nAlignBlockSize(tilingParam_.nAlignBlockSize);
    tilingData.set_mAlignGroupSize(tilingParam_.mAlignGroupSize);
    tilingData.set_quantAxisIsOdd(tilingParam_.quantAxisIsOdd);
    tilingData.set_totalGroupNum(tilingParam_.totalGroupNum);
    tilingData.set_groupPerCore(tilingParam_.groupPerCore);
    tilingData.set_groupPerTail(tilingParam_.groupPerTail);
    tilingData.set_groupPerUb(tilingParam_.groupPerUb);
    tilingData.set_totalBlockNum(tilingParam_.totalBlockNum);
    tilingData.set_blockNumPerTask(tilingParam_.blockNumPerTask);
    tilingData.set_totalTaskNum(tilingParam_.totalTaskNum);
    tilingData.set_rowPerHeadCore(tilingParam_.rowPerHeadCore);
    tilingData.set_rowPerTailCore(tilingParam_.rowPerTailCore);
    int64_t needPadPostAxis = tilingParam_.needPadPostAxis ? 1 : 0;
    tilingData.set_needPadPostAxis(needPadPostAxis);
}

void DynamicMxQuantOptimzieTiling::PrintTilingData()
{
    OP_LOGI(
        context_->GetNodeName(),
        "TilingData totalCoreNum: %ld, usedCoreNum: %ld, roundMode: %ld, dstType: %ld, "
        "blockSize: %ld, isPad: %ld, tailBlockSize: %ld, scaleAlg: %ld, tilingKey: %ld, "
        "quantAxisSize: %ld, preAxisSize: %ld, postAxisSize: %ld, mAlignSize: %ld, "
        "nAlignSize: %ld, mAlignBlockSize: %ld, nAlignBlockSize: %ld, mAlignGroupSize: %ld, "
        "quantAxisIsOdd: %ld, totalGroupNum: %ld, groupPerCore: %ld, "
        "groupPerTail: %ld, groupPerUb: %ld, totalBlockNum: %ld, "
        "blockNumPerTask: %ld, totalTaskNum: %ld, needPadPostAxis: %ld.",
        tilingData.get_totalCoreNum(), tilingData.get_usedCoreNum(), tilingData.get_roundMode(),
        tilingData.get_dstType(), tilingData.get_blockSize(), tilingData.get_isPad(), tilingData.get_tailBlockSize(),
        tilingData.get_scaleAlg(), tilingData.get_tilingKey(), tilingData.get_quantAxisSize(),
        tilingData.get_preAxisSize(), tilingData.get_postAxisSize(), tilingData.get_mAlignSize(),
        tilingData.get_nAlignSize(), tilingData.get_mAlignBlockSize(), tilingData.get_nAlignBlockSize(),
        tilingData.get_mAlignGroupSize(), tilingData.get_quantAxisIsOdd(), tilingData.get_totalGroupNum(),
        tilingData.get_groupPerCore(), tilingData.get_groupPerTail(), tilingData.get_groupPerUb(),
        tilingData.get_totalBlockNum(), tilingData.get_blockNumPerTask(), tilingData.get_totalTaskNum(),
        tilingData.get_needPadPostAxis());
}

} // namespace optiling
