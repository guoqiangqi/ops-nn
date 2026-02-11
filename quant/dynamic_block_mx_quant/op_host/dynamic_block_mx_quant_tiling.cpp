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
 * \file dynamic_block_mx_quant_tiling.cpp
 * \brief
 */

#include "dynamic_block_mx_quant_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "error_util.h"
#include "util/math_util.h"
#include "quant/dynamic_block_mx_quant/op_kernel/arch35/dynamic_block_mx_quant_struct.h"

using namespace std;
using namespace ge;
using namespace AscendC;
using namespace DynamicBlockMxQuantOp;

namespace optiling {
constexpr int64_t INDEX_ATTR_ROUND_MODE = 0;
constexpr int64_t INDEX_ATTR_DST_DTYPE = 1;
constexpr int64_t BYTES_OF_INPUT_TYPE = 2;
constexpr int64_t BYTES_OF_RECIPROCAL_SCALE_TYPE = 2;
constexpr int64_t BYTES_OF_OUTPUT_Y_TYPE = 1;
constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_THOUSAND = 1000;
constexpr int64_t DIGIT_HUNDRED = 100;
constexpr int64_t DIGIT_TEN = 10;
constexpr int64_t N_BUFFER = 2;
constexpr int64_t EXIST_NODE_NUM = 3;
constexpr int64_t AXIS_NUM_AFTER_MERGE = 3;
constexpr int64_t NEW_SHAPE_INDEX_TWO = 2;
constexpr int64_t WORKSPACE_SIZE = 0;
constexpr int64_t DIGIT_32 = 32;
const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};
const std::set<ge::DataType> INPUT_FP16_DTYPE_SET = {ge::DT_FLOAT16};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_SET = {
    ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP4_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP8_SET = {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> MX_SCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t ROW_BLOCK_SIZE = 32;
constexpr int64_t COL_BLOCK_SIZE = 32;
constexpr int64_t TAIL_TILING_KEY_DIGIT = 4;
constexpr int64_t SINGLE_LOOP_MIN_COLS = 128;
constexpr int64_t RESERVED_UB_SIZE = 1024; // 预留空间

RoundModeList DynamicBlockMxQuantTiling::GetRoundMode(const std::string& roundMode)
{
    if (roundMode == "rint") {
        return RoundModeList::MODE_RINT;
    } else if (roundMode == "round") {
        return RoundModeList::MODE_ROUND;
    } else if (roundMode == "floor") {
        return RoundModeList::MODE_FLOOR;
    }
    return RoundModeList::MODE_UNDEFINED;
}

// roundMode, dstType
ge::graphStatus DynamicBlockMxQuantTiling::GetAttr()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputYPtr);
    auto yDtype = outputYPtr->GetDataType();
    auto* attrRoundMode = attrs->GetAttrPointer<char>(INDEX_ATTR_ROUND_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrRoundMode);
    std::string roundModeStr = attrRoundMode;
    RoundModeList roundMode = GetRoundMode(roundModeStr);
    OP_CHECK_IF(
        (roundMode == RoundModeList::MODE_UNDEFINED),
        OP_LOGE(
            context_->GetNodeName(), "invalid round_mode:%s; round_mode should be one of {rint, floor, round}",
            attrRoundMode),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (Y_SUPPORT_DTYPE_FP8_SET.count(yDtype) != 0 && roundMode != RoundModeList::MODE_RINT),
        OP_LOGE(
            context_->GetNodeName(),
            "When output y's data type is FLOAT8_E4M3FN/FLOAT8_E5M2, round_mode:[%s] only support rint, please check.",
            attrRoundMode),
        return ge::GRAPH_FAILED);
    tilingParams.roundMode = static_cast<int64_t>(roundMode);

    auto* attrDstType = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_DST_DTYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrDstType);
    tilingParams.dstType = static_cast<int64_t>(*attrDstType);
    int checkDstType = static_cast<int>(*attrDstType);
    OP_CHECK_IF(
        (yDtype == ge::DT_FLOAT4_E2M1 && checkDstType != 40) || (yDtype == ge::DT_FLOAT4_E1M2 && checkDstType != 41) ||
            (yDtype == ge::DT_FLOAT8_E4M3FN && checkDstType != 36) ||
            (yDtype == ge::DT_FLOAT8_E5M2 && checkDstType != 35),
        OP_LOGE(
            context_->GetNodeName(),
            "y's data type [%s] and dst_type [%ld] is not corresponded, y's data type: "
            "FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2 correspond to dst_type: 40/41/36/35, please check.",
            Ops::Base::ToString(yDtype).c_str(), tilingParams.dstType),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::CheckDtype() const
{
    auto inputXPtr = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXPtr);
    auto xDtype = inputXPtr->GetDataType();
    OP_CHECK_IF(
        INPUT_SUPPORT_DTYPE_SET.count(xDtype) == 0,
        OP_LOGE(
            context_->GetNodeName(),
            "Input x's data type only support FLOAT16 and BFLOAT16 currently, but x is [%s], please check.",
            Ops::Base::ToString(xDtype).c_str()),
        return ge::GRAPH_FAILED);

    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputYPtr);
    auto yDtype = outputYPtr->GetDataType();
    OP_CHECK_IF(
        Y_SUPPORT_DTYPE_SET.count(yDtype) == 0,
        OP_LOGE(
            context_->GetNodeName(),
            "Output y's data type only support FLOAT4_E2M1/FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2 currently, but y is "
            "[%s], please "
            "check.",
            Ops::Base::ToString(yDtype).c_str()),
        return ge::GRAPH_FAILED);

    auto outputMxScale1Ptr = context_->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputMxScale1Ptr);
    auto scale1Dtype = outputMxScale1Ptr->GetDataType();
    OP_CHECK_IF(
        MX_SCALE_SUPPORT_DTYPE_SET.count(scale1Dtype) == 0,
        OP_LOGE(
            context_->GetNodeName(),
            "Output mxscale1's data type only support FLOAT8_E8M0 currently, but scale is [%s], please check.",
            Ops::Base::ToString(scale1Dtype).c_str()),
        return ge::GRAPH_FAILED);

    auto outputMxScale2Ptr = context_->GetOutputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputMxScale2Ptr);
    auto scale2Dtype = outputMxScale2Ptr->GetDataType();
    OP_CHECK_IF(
        MX_SCALE_SUPPORT_DTYPE_SET.count(scale2Dtype) == 0,
        OP_LOGE(
            context_->GetNodeName(),
            "Output mxscale2's data type only support FLOAT8_E8M0 currently, but scale is [%s], please check.",
            Ops::Base::ToString(scale2Dtype).c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::CheckShape() const
{
    auto xShapePtr = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();

    OP_CHECK_IF(
        xShape.GetDimNum() != 2 && xShape.GetDimNum() != 3,
        OP_LOGE(
            context_->GetNodeName(),
            "The shape is invalid, axis num [%ld] should be 2 or 3, please check.",
            static_cast<int64_t>(xShape.GetDimNum())),
        return ge::GRAPH_FAILED);

    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputYPtr);
    auto yDtype = outputYPtr->GetDataType();

    OP_CHECK_IF(
        xShape.GetDim(xShape.GetDimNum() - 1) % DIGIT_TWO != 0 && Y_SUPPORT_DTYPE_FP4_SET.count(yDtype) != 0,
        OP_LOGE(
            context_->GetNodeName(),
            "When output y's data type is FLOAT4_E2M1/FLOAT4_E1M2, the last axis should be even, please check."),
        return ge::GRAPH_FAILED);

    auto yShapePtr = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShapePtr);
    auto yShape = yShapePtr->GetStorageShape();

    OP_CHECK_IF(
        xShape != yShape,
        OP_LOGE(
            context_->GetNodeName(),
            "The shape of output y:%s must be same with shape of input x:%s, please check.",
            Shape2String(yShape).c_str(), Shape2String(xShape).c_str()),
        return ge::GRAPH_FAILED);

    auto mxScale1ShapePtr = context_->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, mxScale1ShapePtr);
    auto mxScale1Shape = mxScale1ShapePtr->GetStorageShape();

    auto mxScale2ShapePtr = context_->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, mxScale2ShapePtr);
    auto mxScale2Shape = mxScale2ShapePtr->GetStorageShape();

    auto newScale1Shape = xShape;
    newScale1Shape.SetDim(xShape.GetDimNum() - DIGIT_ONE, Ops::Base::CeilDiv(xShape.GetDim(xShape.GetDimNum() - DIGIT_ONE), DIGIT_32));

    auto newScale2Shape = xShape;
    newScale2Shape.SetDim(
        xShape.GetDimNum() - DIGIT_TWO, Ops::Base::CeilDiv(xShape.GetDim(xShape.GetDimNum() - DIGIT_TWO), DIGIT_32));

    OP_CHECK_IF(
        newScale1Shape != mxScale1Shape,
        OP_LOGE(
            context_->GetNodeName(), "The shape of output mxscale1 %s is incorrect, correct shape is %s, please check.",
            Shape2String(mxScale1Shape).c_str(), Shape2String(newScale1Shape).c_str()),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        newScale2Shape != mxScale2Shape,
        OP_LOGE(
            context_->GetNodeName(), "The shape of output mxscale2 %s is incorrect, correct shape is %s, please check.",
            Shape2String(mxScale2Shape).c_str(), Shape2String(newScale2Shape).c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// totalCoreNum，ubSize，workspaceSize
ge::graphStatus DynamicBlockMxQuantTiling::GetPlatformInfo()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicBlockMxQuantTiling GetPlatformInfo.");

    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    tilingParams.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (tilingParams.totalCoreNum <= 0), OP_LOGE(context_->GetNodeName(), "Failed to core num."),
        return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    tilingParams.ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF(
        (tilingParams.ubSize <= 0), OP_LOGE(context_->GetNodeName(), "Failed to get ub size."),
        return ge::GRAPH_FAILED);
    tilingParams.workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::CalcAxisSize()
{
    auto xShapePtr = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();

    if (xShape.GetDimNum() == 2) {
        tilingParams.batchNum = 1;
        tilingParams.rowNum = xShape.GetDim(0);
        tilingParams.colNum = xShape.GetDim(xShape.GetDimNum() - 1);
    }
    else {
        tilingParams.batchNum = xShape.GetDim(0);
        tilingParams.rowNum = xShape.GetDim(1);
        tilingParams.colNum = xShape.GetDim(2);
    }

    tilingParams.singleBatchRowBlockLoopNum = Ops::Base::CeilDiv(tilingParams.rowNum, ROW_BLOCK_SIZE);
    tilingParams.rowBlockLoopNum = tilingParams.singleBatchRowBlockLoopNum * tilingParams.batchNum;
    tilingParams.colBlockLoopNum = Ops::Base::CeilDiv(tilingParams.colNum, COL_BLOCK_SIZE);

    return ge::GRAPH_SUCCESS;
}

inline static int64_t CalcPerBlockUbSize() {
    // 每个block需要的临时ub大小
    int64_t perBlockTmpUbSize = 0;
    // 每个block需要的ub大小
    int64_t perBlockUbSize = 0;
    // input and output size
    perBlockTmpUbSize += ROW_BLOCK_SIZE * COL_BLOCK_SIZE * (BYTES_OF_INPUT_TYPE + BYTES_OF_OUTPUT_Y_TYPE + BYTES_OF_RECIPROCAL_SCALE_TYPE);
    // scale size
    perBlockUbSize = perBlockTmpUbSize + BLOCK_SIZE * DIGIT_TWO;

    return perBlockUbSize;
}

// ub能处理的基本块
void DynamicBlockMxQuantTiling::SplitCore()
{
    // 每个block需要的临时ub大小
    int64_t perBlockTmpUbSize = 0;
    // 每个block需要的ub大小
    int64_t perBlockUbSize = 0;
    // input and output size
    perBlockTmpUbSize += ROW_BLOCK_SIZE * COL_BLOCK_SIZE * (BYTES_OF_INPUT_TYPE + BYTES_OF_OUTPUT_Y_TYPE + BYTES_OF_RECIPROCAL_SCALE_TYPE);
    // scale size
    perBlockUbSize = perBlockTmpUbSize + BLOCK_SIZE * DIGIT_TWO;

    perBlockUbSize = perBlockUbSize != 0 ? perBlockUbSize : 1;

    int64_t maxUbAvailable = (tilingParams.ubSize - RESERVED_UB_SIZE)/ N_BUFFER / perBlockUbSize;
    
    tilingParams.colUbBlockLoopNum = maxUbAvailable < tilingParams.normalCoreColTileNum ?
                                        maxUbAvailable : tilingParams.normalCoreColTileNum;
    maxUbAvailable = maxUbAvailable / tilingParams.colUbBlockLoopNum;
    tilingParams.rowUbBlockLoopNum =
        maxUbAvailable > tilingParams.normalCoreRowTileNum ? tilingParams.normalCoreRowTileNum : maxUbAvailable;
    tilingParams.rowUbFactor = tilingParams.rowUbBlockLoopNum * tilingParams.blockSizeRow;
    tilingParams.colUbFactor = tilingParams.colUbBlockLoopNum * tilingParams.blockSizeCol;
}

std::set<int64_t> FindUniqueCut(int64_t usedCoreNum)
{
    std::set<int64_t> result;
    int64_t upbound = std::ceil(std::sqrt(usedCoreNum) + 1);

    for (int64_t m = 1; m < upbound; m++) {
        int64_t y = usedCoreNum / m;
        result.insert(m);
        result.insert(y);
    }
    return result;
}

ge::graphStatus DynamicBlockMxQuantTiling::AutoTiling()
{
    OP_LOGD("AutoTiling", "DynamicBlockMxQuant AutoTiling Enter.");

    // 计算可用核数
    tilingParams.usedCoreNum =
        std::min(tilingParams.totalCoreNum, tilingParams.rowBlockLoopNum * tilingParams.colBlockLoopNum);
    tilingParams.usedCoreNum = tilingParams.usedCoreNum == 0 ? 1 : tilingParams.usedCoreNum;

    // 查找切分的组合
    std::set<int64_t> cutSet = FindUniqueCut(tilingParams.usedCoreNum);
    std::vector<std::vector<int64_t>> allTiling;

    // 行方向切分，枚举 m 的取值
    for (int64_t m : cutSet) {
        if (m > tilingParams.rowBlockLoopNum) {
            continue;
        }

        int64_t n = tilingParams.usedCoreNum / m;
        n = n < 1 ? 1 : n;
        if (n > tilingParams.colBlockLoopNum) {
            continue;
        }

        int64_t rowNormalBlock = Ops::Base::CeilDiv(tilingParams.rowBlockLoopNum, m);
        int64_t colNormalBlock = Ops::Base::CeilDiv(tilingParams.colBlockLoopNum, n);

        int64_t delta = rowNormalBlock * colNormalBlock;
        if (m * n == static_cast<int64_t>(tilingParams.usedCoreNum)) {
            if (tilingParams.rowBlockLoopNum % m == 0 && tilingParams.colBlockLoopNum % n == 0) {
                tilingParams.rowTileNum = m;
                tilingParams.colTileNum = n;
                // return ge::GRAPH_SUCCESS;
            } else if (tilingParams.rowBlockLoopNum % m == 0) {
                delta = delta - rowNormalBlock * (tilingParams.colBlockLoopNum % colNormalBlock);
            } else if (tilingParams.colBlockLoopNum % n == 0) {
                delta = delta - (tilingParams.rowBlockLoopNum % rowNormalBlock) * n;
            } else {
                delta = delta -
                        (tilingParams.rowBlockLoopNum % rowNormalBlock) * (tilingParams.colBlockLoopNum % colNormalBlock);
            }
        }

        allTiling.push_back({m, n, m * n, delta});
    }

    // 排序以选择最合适的切分
    std::sort(allTiling.begin(), allTiling.end(), [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
        constexpr int NIndex = 1;
        constexpr int DeltaIndex = 3;
        return std::make_pair(a[DeltaIndex], a[NIndex]) < std::make_pair(b[DeltaIndex], b[NIndex]);
    });

    tilingParams.rowTileNum = static_cast<uint16_t>(allTiling[0][0]);
    tilingParams.colTileNum = static_cast<uint16_t>(allTiling[0][1]);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::DoTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicBlockMxQuantTiling DoTiling.");

    OP_CHECK_IF(
        GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "The platforminfo get failed"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        CheckDtype() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "The data type check failed."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetAttr() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "The attr get failed."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        CheckShape() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "The shape check failed."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        SetTilingParams() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "DynamicBlockMxQuantTiling SetTilingParams failed"),
        return ge::GRAPH_FAILED);

    SetTilingKey();
    SetTilingData();
    PrintTilingData();

    OP_LOGD(context_->GetNodeName(), "Tiling usedCoreNum is %lu.", tilingParams.usedCoreNum);
    context_->SetBlockDim(tilingParams.usedCoreNum);

    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    auto rawTilingData = context_->GetRawTilingData();
    if (tilingData.GetDataSize() > rawTilingData->GetCapacity()) {
        OP_LOGE(context_->GetNodeName(), "Tiling DataSize Greater than capacity, please check.");
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = tilingParams.workspaceSize;

    return ge::GRAPH_SUCCESS;
}

// ???
ge::graphStatus DynamicBlockMxQuantTiling::SetTilingParams()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicBlockMxQuantTiling SetTilingParams.");
    
    CalcAxisSize();
    AutoTiling();

    tilingParams.usedCoreNum = tilingParams.rowTileNum * tilingParams.colTileNum;

    tilingParams.normalCoreRowTileNum = Ops::Base::CeilDiv(tilingParams.rowBlockLoopNum, tilingParams.rowTileNum);
    tilingParams.normalCoreColTileNum = Ops::Base::CeilDiv(tilingParams.colBlockLoopNum, tilingParams.colTileNum);

    tilingParams.tailCoreRowTileNum = Ops::Base::FloorDiv(tilingParams.rowBlockLoopNum, tilingParams.rowTileNum);
    tilingParams.tailCoreColTileNum = Ops::Base::FloorDiv(tilingParams.colBlockLoopNum, tilingParams.colTileNum);

    tilingParams.rowNormalCoreNum =
        tilingParams.rowBlockLoopNum - tilingParams.rowTileNum * tilingParams.tailCoreRowTileNum;
    tilingParams.colNormalCoreNum =
        tilingParams.colBlockLoopNum - tilingParams.colTileNum * tilingParams.tailCoreColTileNum;

    tilingParams.rowNormalCoreNum =
        tilingParams.rowNormalCoreNum == 0 ? tilingParams.rowTileNum : tilingParams.rowNormalCoreNum;
    tilingParams.colNormalCoreNum =
        tilingParams.colNormalCoreNum == 0 ? tilingParams.colTileNum : tilingParams.colNormalCoreNum;

    tilingParams.rowTailCoreNum = tilingParams.rowTileNum - tilingParams.rowNormalCoreNum;
    tilingParams.colTailCoreNum = tilingParams.colTileNum - tilingParams.colNormalCoreNum;
    tilingParams.blockSizeRow = ROW_BLOCK_SIZE;
    tilingParams.blockSizeCol = COL_BLOCK_SIZE;

    SplitCore();
    return ge::GRAPH_SUCCESS;
}

void DynamicBlockMxQuantTiling::SetTilingKey()
{
    if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_ROUND)) {
        roundMode_ = TPL_ROUND;
    } else if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_FLOOR)) {
        roundMode_ = TPL_FLOOR;
    } else if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_RINT)) {
        roundMode_ = TPL_RINT;
    }

    int64_t tilingKey = GET_TPL_TILING_KEY(roundMode_);
    OP_LOGD(context_->GetNodeName(), "roundMode is %ld", roundMode_);
    context_->SetTilingKey(tilingKey);
}

void DynamicBlockMxQuantTiling::SetTilingData()
{
    tilingData.set_tilingKey(tilingParams.tilingKey);
    tilingData.set_totalCoreNum(tilingParams.totalCoreNum);
    tilingData.set_usedCoreNum(tilingParams.usedCoreNum);
    tilingData.set_ubSize(tilingParams.ubSize);
    tilingData.set_vfLen(tilingParams.vfLen);
    tilingData.set_roundMode(tilingParams.roundMode);
    tilingData.set_dstType(tilingParams.dstType);
    tilingData.set_batchNum(tilingParams.batchNum);
    tilingData.set_rowNum(tilingParams.rowNum);
    tilingData.set_colNum(tilingParams.colNum);
    tilingData.set_singleBatchRowBlockLoopNum(tilingParams.singleBatchRowBlockLoopNum);
    tilingData.set_rowBlockLoopNum(tilingParams.rowBlockLoopNum);
    tilingData.set_colBlockLoopNum(tilingParams.colBlockLoopNum);
    tilingData.set_rowUbBlockLoopNum(tilingParams.rowUbBlockLoopNum);
    tilingData.set_colUbBlockLoopNum(tilingParams.colUbBlockLoopNum);
    tilingData.set_rowUbFactor(tilingParams.rowUbFactor);
    tilingData.set_colUbFactor(tilingParams.colUbFactor);
    tilingData.set_rowTileNum(tilingParams.rowTileNum);
    tilingData.set_colTileNum(tilingParams.colTileNum);
    tilingData.set_normalCoreRowTileNum(tilingParams.normalCoreRowTileNum);
    tilingData.set_normalCoreColTileNum(tilingParams.normalCoreColTileNum);
    tilingData.set_tailCoreRowTileNum(tilingParams.tailCoreRowTileNum);
    tilingData.set_tailCoreColTileNum(tilingParams.tailCoreColTileNum);
    tilingData.set_rowNormalCoreNum(tilingParams.rowNormalCoreNum);
    tilingData.set_colNormalCoreNum(tilingParams.colNormalCoreNum);
    tilingData.set_rowTailCoreNum(tilingParams.rowTailCoreNum);
    tilingData.set_colTailCoreNum(tilingParams.colTailCoreNum);
}

void DynamicBlockMxQuantTiling::PrintTilingData()
{
    OP_LOGD(
        context_->GetNodeName(),
        "TilingData tilingKey: %ld, totalCoreNum: %ld, usedCoreNum: %ld, ubSize: %ld, vfLen: %ld, roundMode: %ld, "
        "dstType: %ld, batchNum: %ld, rowNum: %ld, colNum: %ld, singleBatchRowBlockLoopNum: %ld, rowBlockLoopNum: %ld, "
        "colBlockLoopNum: %ld, rowUbBlockLoopNum: %ld, colUbBlockLoopNum: %ld, rowUbFactor: %ld, colUbFactor: %ld, "
        "rowTileNum: %ld, colTileNum: %ld, normalCoreRowTileNum: %ld, normalCoreColTileNum: %ld, tailCoreRowTileNum: %ld, "
        "tailCoreColTileNum: %ld, rowNormalCoreNum: %ld, colNormalCoreNum: %ld, rowTailCoreNum: %ld, colTailCoreNum: %ld ",
        tilingData.get_tilingKey(), tilingData.get_totalCoreNum(), tilingData.get_usedCoreNum(), tilingData.get_ubSize(),
        tilingData.get_vfLen(), tilingData.get_roundMode(), tilingData.get_dstType(), tilingData.get_batchNum(), 
        tilingData.get_rowNum(), tilingData.get_colNum(), tilingData.get_singleBatchRowBlockLoopNum(), tilingData.get_rowBlockLoopNum(), 
        tilingData.get_colBlockLoopNum(), tilingData.get_rowUbBlockLoopNum(), tilingData.get_colUbBlockLoopNum(), tilingData.get_rowUbFactor(), 
        tilingData.get_colUbFactor(), tilingData.get_rowTileNum(), tilingData.get_colTileNum(), tilingData.get_normalCoreRowTileNum(),
        tilingData.get_normalCoreColTileNum(), tilingData.get_tailCoreRowTileNum(), tilingData.get_tailCoreColTileNum(), 
        tilingData.get_rowNormalCoreNum(), tilingData.get_colNormalCoreNum(), tilingData.get_rowTailCoreNum(), tilingData.get_colTailCoreNum());
}

static ge::graphStatus TilingForDynamicBlockMxQuant(gert::TilingContext* context)
{
    OP_LOGD("DynamicBlockMxQuantTiling", "Enter TilingForDynamicBlockMxQuantTiling");

    OP_CHECK_IF(
        context == nullptr, OP_LOGE("DynamicBlockMxQuantTiling", "Tiling context is null."),
        return ge::GRAPH_FAILED);

    DynamicBlockMxQuantTiling mxQunatTiling(context);
    return mxQunatTiling.DoTiling();
}

static ge::graphStatus TilingPrepareForDynamicBlockMxQuant(gert::TilingParseContext* context)
{
    OP_LOGD("DynamicBlockMxQuantTiling", "Enter TilingPrepareForDynamicBlockMxQuantTiling");

    OP_CHECK_IF(
        context == nullptr, OP_LOGE("DynamicBlockMxQuantTiling", "TilingParse context is null."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DynamicBlockMxQuant)
    .Tiling(TilingForDynamicBlockMxQuant)
    .TilingParse<DynamicBlockMxQuantCompileInfo>(TilingPrepareForDynamicBlockMxQuant);

} // namespace optiling