/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fake_mx_quant_tiling.cpp
 * \brief
 */
#include "fake_mx_quant_tiling.h"
#include "../op_kernel/arch35/fake_mx_quant_tilingdata.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "error_util.h"
#include "register/tilingdata_base.h"

using namespace ge;

namespace optiling {
constexpr int64_t INDEX_ATTR_ROUND_MODE = 0;
constexpr int64_t INDEX_ATTR_QUANT_DATA_DTYPE = 1;
constexpr int64_t INDEX_ATTR_SCALE_ALG = 2;
constexpr int64_t INDEX_ATTR_DST_MAX_VALUE = 3;
constexpr int64_t DT_FLOAT4_E2M1_TYPE = 40;
constexpr int64_t DT_FLOAT4_E1M2_TYPE = 41;
constexpr int64_t DT_FLOAT8_E5M2_TYPE = 35;
constexpr int64_t DT_FLOAT8_E4M3FN_TYPE = 36;
constexpr int64_t DIGIT_ZERO = 0;
constexpr float DIGIT_ZERO_FLOAT = 0.0;
constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_THREE = 3;
constexpr int64_t DIGIT_FOUR = 4;
constexpr float DIGIT_SIX_FLOAT = 6.0;
constexpr int64_t DIGIT_TEN = 10;
constexpr float DIGIT_TWELVE_FLOAT = 12.0;
constexpr int64_t DIGIT_THIRTYTWO = 32;
constexpr int64_t DIGIT_HUNDRED = 100;
constexpr int64_t DIGIT_TWOHUNDREDFIFTYSIX = 256;
constexpr int64_t WORKSPACE_SIZE = 0; // 置0
constexpr int64_t BYTES_OF_INPUT_TYPE = 2;
constexpr int64_t BYTES_OF_OUTPUT_TYPE = 2;
constexpr int64_t BYTES_OF_SCALE_TYPE = 2;
constexpr int64_t BYTES_OF_INVERSE_SCALE_TYPE = 2;
constexpr int64_t DB_BUFFER = 2;
const std::set<ge::DataType> INPUT_X_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};
const std::set<ge::DataType> OUTPUT_Y_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};

inline static ge::graphStatus FakeMxQuantSetTilingData(gert::TilingContext* context, FakeMxQuantTilingData& tilingData)
{
    uint64_t tilingDataSize = sizeof(tilingData);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetRawTilingData());
    auto rawTilingData = context->GetRawTilingData();
    errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(),
        reinterpret_cast<void *>(&tilingData), tilingDataSize);
        if (ret != EOK) {
            OP_LOGE(context->GetNodeName(), "memcpy_s failed, ret = %d", ret);
            return ge::GRAPH_FAILED;
        }
        context->GetRawTilingData()->SetDataSize(tilingDataSize);
    return ge::GRAPH_SUCCESS;
}

inline static void PrintTilingData(const gert::TilingContext* context, FakeMxQuantTilingData& tilingData)
{
    OP_LOGI(
        context,
        "tilingData is tilingKey:%ld, ubSize:%ld, vfLen:%ld, roundMode:%ld, quantDataType:%ld, scaleAlg:%ld, dstTypeMax:%f, "
        "invDstTypeMax:%f, blockSize:%ld, totalCoreNum:%ld, usedCoreNum:%ld, colTileNum:%ld, rowTileNum:%ld, rowNum:%ld, colNum:%ld, "
        "colNormalBlockNum:%ld, colTailLen:%ld, rowNormalBlockNum:%ld, rowTailLen:%ld, maxUbBlockNum:%ld",
        tilingData.tilingKey, tilingData.ubSize, tilingData.vfLen, tilingData.roundMode, tilingData.quantDataType,
        tilingData.scaleAlg, tilingData.dstTypeMax, tilingData.invDstTypeMax, tilingData.blockSize, tilingData.totalCoreNum,
        tilingData.usedCoreNum, tilingData.colTileNum, tilingData.rowTileNum, tilingData.rowNum, tilingData.colNum,
        tilingData.colNormalBlockNum, tilingData.colTailLen, tilingData.rowNormalBlockNum, tilingData.rowTailLen, tilingData.maxUbBlockNum);
}

static RoundModeList GetRoundMode(const std::string& roundMode)
{
    if (roundMode == "rint") {
        return RoundModeList::MODE_RINT;
    }
    if (roundMode == "round") {
        return RoundModeList::MODE_ROUND;
    }
    if (roundMode == "floor") {
        return RoundModeList::MODE_FLOOR;
    }
    return RoundModeList::MODE_UNDEFINED;
}

static ge::graphStatus GetAttr(const gert::TilingContext* context, FakeMxQuantTilingParam& tilingParam)
{
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto inputXPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputXPtr);
    auto inDtype = inputXPtr->GetDataType();

    auto* attrRoundMode = attrs->GetAttrPointer<char>(INDEX_ATTR_ROUND_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrRoundMode);
    std::string roundModeStr = attrRoundMode;
    RoundModeList roundMode = GetRoundMode(roundModeStr);
    tilingParam.roundMode = static_cast<int64_t>(roundMode);
    
    auto* attrQuantDataType = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_QUANT_DATA_DTYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrQuantDataType);
    tilingParam.quantDataType = static_cast<int64_t>(*attrQuantDataType);

    auto* attrScaleAlg = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_SCALE_ALG);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrScaleAlg);
    tilingParam.scaleAlg = static_cast<int64_t>(*attrScaleAlg);

    auto* attrDstMaxValue = attrs->GetAttrPointer<float>(INDEX_ATTR_DST_MAX_VALUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrDstMaxValue);
    tilingParam.dstTypeMax = static_cast<float>(*attrDstMaxValue);

    OP_CHECK_IF(
        (tilingParam.quantDataType != DT_FLOAT4_E2M1_TYPE && tilingParam.quantDataType != DT_FLOAT4_E1M2_TYPE &&
            tilingParam.quantDataType != DT_FLOAT8_E5M2_TYPE && tilingParam.quantDataType != DT_FLOAT8_E4M3FN_TYPE),
        OP_LOGE(context, "invalid quant_data_type: %ld. quant_data_type only support DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, "
            "DT_FLOAT8_E5M2 or DT_FLOAT8_E4M3FN currently", tilingParam.quantDataType),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        ((tilingParam.quantDataType == DT_FLOAT8_E5M2_TYPE || tilingParam.quantDataType == DT_FLOAT8_E4M3FN_TYPE) &&
            roundMode != RoundModeList::MODE_RINT),
        OP_LOGE(context, "invalid round_mode: %s. quant_data_type DT_FLOAT8 only support rint currently", attrRoundMode),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        ((tilingParam.quantDataType == DT_FLOAT4_E2M1_TYPE || tilingParam.quantDataType == DT_FLOAT4_E1M2_TYPE) &&
            roundMode != RoundModeList::MODE_RINT && roundMode != RoundModeList::MODE_FLOOR &&
            roundMode != RoundModeList::MODE_ROUND),
        OP_LOGE(context, "invalid round_mode: %s. quant_data_type DT_FLOAT4 only support rint, floor or round currently",
            attrRoundMode),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        (tilingParam.scaleAlg != DIGIT_ZERO && tilingParam.scaleAlg != DIGIT_ONE && tilingParam.scaleAlg != DIGIT_TWO),
        OP_LOGE(context, "invalid scale_alg: %ld. scale_alg only support 0, 1 or 2 currently", tilingParam.scaleAlg),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (tilingParam.quantDataType == DT_FLOAT4_E2M1_TYPE && tilingParam.scaleAlg != DIGIT_ZERO &&
            tilingParam.scaleAlg != DIGIT_TWO),
        OP_LOGE(context, "When x dtype is DT_FLOAT4_E2M1, scale_alg only support 0 or 2 currently"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        (tilingParam.quantDataType == DT_FLOAT4_E1M2_TYPE && tilingParam.scaleAlg != DIGIT_ZERO),
        OP_LOGE(context, "When x dtype is DT_FLOAT4_E1M2, scale_alg only support 0 currently"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        ((tilingParam.quantDataType == DT_FLOAT8_E4M3FN_TYPE || tilingParam.quantDataType == DT_FLOAT8_E5M2_TYPE) &&
            tilingParam.scaleAlg != DIGIT_ZERO && tilingParam.scaleAlg != DIGIT_ONE),
        OP_LOGE(context, "When x dtype is DT_FLOAT8, scale_alg only support 0 or 1 currently"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        (tilingParam.scaleAlg == DIGIT_TWO && tilingParam.quantDataType != DT_FLOAT4_E2M1_TYPE &&
            tilingParam.dstTypeMax != DIGIT_ZERO_FLOAT),
        OP_LOGE(context, "When scaleAlg is 2, dstTypeMax can only be set in DT_FLOAT4_E2M1 quantDataType currently"),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        (tilingParam.scaleAlg != DIGIT_TWO && tilingParam.dstTypeMax != DIGIT_ZERO_FLOAT),
        OP_LOGE(context, "When scaleAlg is not 2, dstTypeMax only support 0 currently"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (tilingParam.scaleAlg == DIGIT_TWO && tilingParam.quantDataType ==  DT_FLOAT4_E2M1_TYPE &&
            tilingParam.dstTypeMax != DIGIT_ZERO_FLOAT && (tilingParam.dstTypeMax < DIGIT_SIX_FLOAT || tilingParam.dstTypeMax > DIGIT_TWELVE_FLOAT)),
        OP_LOGE(context, "When scaleAlg is 2 and x dtype is DT_FLOAT4_E2M1, dstTypeMax only support from 6 to 12 currently"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckDtype(const gert::TilingContext* context)
{
    auto inputXPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputXPtr);
    auto xDtype = inputXPtr->GetDataType();
    OP_CHECK_IF(
        INPUT_X_SUPPORT_DTYPE_SET.count(xDtype) == 0,
        OP_LOGE(context, "Input x dtype only support float16 and bfloat16 currently, please check."),
        return ge::GRAPH_FAILED);

    auto outputYPtr = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputYPtr);
    auto yDtype = outputYPtr->GetDataType();
    OP_CHECK_IF(
        OUTPUT_Y_SUPPORT_DTYPE_SET.count(yDtype) == 0,
        OP_LOGE(context, "Output y dtype only support float16 and bfloat16 currently, please check."),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        static_cast<int64_t>(xDtype) != static_cast<int64_t>(yDtype), 
        OP_LOGE(context, "Output y dtype must be same as input x dtype, please check."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckShape(const gert::TilingContext* context)
{
    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();

    auto outputYPtr = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputYPtr);
    auto yShape = outputYPtr->GetStorageShape();

    OP_CHECK_IF(
        xShape != yShape,
        OP_LOGE(context, "The shape of output y must be same with the shape of input x, please check."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        static_cast<int64_t>(xShape.GetDimNum()) != DIGIT_TWO && static_cast<int64_t>(xShape.GetDimNum()) != DIGIT_THREE,
        OP_LOGE(context, "The shape of x dim should be 2 or 3, please check."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

inline static void CalcTilingKey(DataType inputType, FakeMxQuantTilingParam& tilingParam)
{
    // 百位数为1、2，分别表示输入类型是float16、bfloat16
    int64_t hundredDigit = inputType == DT_FLOAT16 ? DIGIT_ONE : DIGIT_TWO;
    int64_t tenDigit = 0;
    if (tilingParam.quantDataType == DT_FLOAT4_E2M1_TYPE) {
        tenDigit = DIGIT_ONE;
    } else if (tilingParam.quantDataType == DT_FLOAT4_E1M2_TYPE) {
        tenDigit = DIGIT_TWO;
    } else if (tilingParam.quantDataType == DT_FLOAT8_E4M3FN_TYPE) {
        tenDigit = DIGIT_THREE;
    } else if (tilingParam.quantDataType == DT_FLOAT8_E5M2_TYPE) {
        tenDigit = DIGIT_FOUR;
    }
    int64_t digit = 0;
    if (tilingParam.scaleAlg == DIGIT_ZERO) {
        digit = DIGIT_ZERO;
    } else if (tilingParam.scaleAlg == DIGIT_ONE) {
        digit = DIGIT_ONE;
    } else if (tilingParam.scaleAlg == DIGIT_TWO) {
        digit = DIGIT_TWO;
    }
    tilingParam.tilingKey = hundredDigit * DIGIT_HUNDRED + tenDigit * DIGIT_TEN + digit * DIGIT_ONE;
}

static void CalcAxisSize(FakeMxQuantTilingParam& tilingParam, const gert::Shape& xShape)
{
    if (xShape.GetDimNum() == DIGIT_TWO) {
        tilingParam.rowNum = xShape.GetDim(0);
        tilingParam.colNum = xShape.GetDim(1);
    } else if (xShape.GetDimNum() == DIGIT_THREE) {
        tilingParam.rowNum = xShape.GetDim(0) * xShape.GetDim(1);
        tilingParam.colNum = xShape.GetDim(2);
    }

    tilingParam.rowBlockLoopNum = Ops::Base::CeilDiv(tilingParam.rowNum, DIGIT_ONE);
    tilingParam.colBlockLoopNum = Ops::Base::CeilDiv(tilingParam.colNum, DIGIT_TWOHUNDREDFIFTYSIX);
}

std::set<int64_t> FindSplitCombo(int64_t usedCoreNum)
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

static void AutoTiling(FakeMxQuantTilingParam& tilingParam)
{
    OP_LOGD("AutoTiling", "FakeMxQuant AutoTiling Enter.");
    // 计算可用核数
    tilingParam.usedCoreNum =
        std::min(tilingParam.totalCoreNum, tilingParam.rowBlockLoopNum * tilingParam.colBlockLoopNum);
    tilingParam.usedCoreNum = tilingParam.usedCoreNum == 0 ? 1 : tilingParam.usedCoreNum;

    // 查找切分的组合
    std::set<int64_t> cutSet = FindSplitCombo(tilingParam.usedCoreNum);
    std::vector<std::vector<int64_t>> allTiling;

    // 行方向切分，枚举m的取值
    for (int64_t m : cutSet) {
        if (m > tilingParam.rowBlockLoopNum) {
            continue;
        }
        int64_t n = tilingParam.usedCoreNum / m;
        n = n < 1 ? 1 : n;
        if (n > tilingParam.colBlockLoopNum) {
            continue;
        }

        int64_t rowNormalBlockNum = Ops::Base::CeilDiv(tilingParam.rowBlockLoopNum, m);
        int64_t colNormalBlockNum = Ops::Base::CeilDiv(tilingParam.colBlockLoopNum, n);
        int64_t delta = rowNormalBlockNum * colNormalBlockNum;
        if (m * n == static_cast<int64_t>(tilingParam.usedCoreNum)) {
            if (tilingParam.rowBlockLoopNum % m == 0 && tilingParam.colBlockLoopNum % n == 0) {
                tilingParam.rowTileNum = m;
                tilingParam.colTileNum = n;
                return;
            } else if (tilingParam.rowBlockLoopNum % m == 0) {
                delta = delta - rowNormalBlockNum * (tilingParam.colBlockLoopNum % colNormalBlockNum);
            } else if (tilingParam.colBlockLoopNum % n == 0) {
                delta = delta - (tilingParam.rowBlockLoopNum % rowNormalBlockNum) * colNormalBlockNum;
            } else {
                delta = delta - (tilingParam.rowBlockLoopNum % rowNormalBlockNum) *
                    (tilingParam.colBlockLoopNum % colNormalBlockNum);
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

    tilingParam.rowTileNum = static_cast<uint16_t>(allTiling[0][0]);
    tilingParam.colTileNum = static_cast<uint16_t>(allTiling[0][1]);
}

static ge::graphStatus DoTiling(const gert::TilingContext* context, FakeMxQuantTilingParam& tilingParam)
{
    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    CalcAxisSize(tilingParam, xShape);

    auto inputXPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputXPtr);
    auto inDtype = inputXPtr->GetDataType();

    tilingParam.blockSize = DIGIT_THIRTYTWO;
    // 先切多核
    AutoTiling(tilingParam);
    tilingParam.rowNormalBlockNum = Ops::Base::CeilDiv(tilingParam.rowBlockLoopNum, tilingParam.rowTileNum);
    tilingParam.colNormalBlockNum = Ops::Base::CeilDiv(tilingParam.colBlockLoopNum, tilingParam.colTileNum);
    tilingParam.rowTileNum = Ops::Base::CeilDiv(tilingParam.rowBlockLoopNum, tilingParam.rowNormalBlockNum);
    tilingParam.colTileNum = Ops::Base::CeilDiv(tilingParam.colBlockLoopNum, tilingParam.colNormalBlockNum);
    tilingParam.usedCoreNum = tilingParam.rowTileNum * tilingParam.colTileNum;
    tilingParam.rowTailLen = tilingParam.rowNum - (tilingParam.rowNormalBlockNum * DIGIT_ONE *
        (tilingParam.rowTileNum - DIGIT_ONE));
    tilingParam.colTailLen = tilingParam.colNum - (tilingParam.colNormalBlockNum * DIGIT_TWOHUNDREDFIFTYSIX *
        (tilingParam.colTileNum - DIGIT_ONE));
    
    // 计算UB可以放下的block（1×32）数量
    // maxUbBlockNum * blockSize * (BYTES_OF_INPUT_TYPE + BYTES_OF_OUTPUT_TYPE) +
    // maxUbBlockNum * (BYTES_OF_INPUT_TYPE + BYTES_OF_SCALE_TYPE + BYTES_OF_INVERSE_SCALE_TYPE)
    // <= ubSize / DB_BUFFER
    tilingParam.maxUbBlockNum = tilingParam.ubSize / DB_BUFFER / (tilingParam.blockSize * (BYTES_OF_INPUT_TYPE +
        BYTES_OF_OUTPUT_TYPE) + (BYTES_OF_INPUT_TYPE + BYTES_OF_SCALE_TYPE + BYTES_OF_INVERSE_SCALE_TYPE));

    CalcTilingKey(inDtype, tilingParam);

    return ge::GRAPH_SUCCESS;
}

inline static void SetTilingData(FakeMxQuantTilingData& tilingData, const FakeMxQuantTilingParam& tilingParam)
{
    tilingData.tilingKey = tilingParam.tilingKey;
    tilingData.ubSize = tilingParam.ubSize;
    tilingData.vfLen = tilingParam.vfLen;
    tilingData.roundMode = tilingParam.roundMode;
    tilingData.quantDataType = tilingParam.quantDataType;
    tilingData.scaleAlg = tilingParam.scaleAlg;
    tilingData.dstTypeMax = tilingParam.dstTypeMax;
    tilingData.invDstTypeMax = tilingParam.invDstTypeMax;
    tilingData.blockSize = tilingParam.blockSize;
    tilingData.totalCoreNum = tilingParam.totalCoreNum;
    tilingData.usedCoreNum = tilingParam.usedCoreNum;
    tilingData.colTileNum = tilingParam.colTileNum;
    tilingData.rowTileNum = tilingParam.rowTileNum;
    tilingData.rowNum = tilingParam.rowNum;
    tilingData.colNum = tilingParam.colNum;
    tilingData.colNormalBlockNum = tilingParam.colNormalBlockNum;
    tilingData.colTailLen = tilingParam.colTailLen;
    tilingData.rowNormalBlockNum = tilingParam.rowNormalBlockNum;
    tilingData.rowTailLen = tilingParam.rowTailLen;
    tilingData.maxUbBlockNum = tilingParam.maxUbBlockNum;
}

ge::graphStatus Tiling4FakeMxQuant(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling4FakeMxQuant running begin.");
    FakeMxQuantTilingParam tilingParam;

    OP_CHECK_IF(
        CheckDtype(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "The dtype check failed."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetAttr(context, tilingParam) != ge::GRAPH_SUCCESS, OP_LOGE(context, "The attr get failed."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        CheckShape(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "The shape check failed."),
        return ge::GRAPH_FAILED);

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    tilingParam.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((tilingParam.totalCoreNum <= 0), OP_LOGE(context, "Failed to get core num."), return ge::GRAPH_FAILED);

    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    tilingParam.ubSize = static_cast<int64_t>(ubSize);
    tilingParam.vfLen = Ops::Base::GetVRegSize(context);
    OP_CHECK_IF((tilingParam.ubSize <= 0), OP_LOGE(context, "Failed to get ub size."), return ge::GRAPH_FAILED);

    if (tilingParam.dstTypeMax != 0.0) {
        tilingParam.invDstTypeMax = 1.0 / tilingParam.dstTypeMax;
    }

    FakeMxQuantTilingData tilingData;
    OP_CHECK_IF(
        DoTiling(context, tilingParam) != ge::GRAPH_SUCCESS, OP_LOGE(context, "Dotiling failed."),
        return ge::GRAPH_FAILED);

    SetTilingData(tilingData, tilingParam);
    OP_CHECK_IF(
        FakeMxQuantSetTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "FakeMxQuantSetTilingData set tiling data failed."), return ge::GRAPH_FAILED);

    context->SetBlockDim(tilingData.usedCoreNum);
    context->SetTilingKey(tilingData.tilingKey);
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = WORKSPACE_SIZE;

    PrintTilingData(context, tilingData);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4FakeMxQuant(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepare4FakeMxQuant entering.");
    return ge::GRAPH_SUCCESS;
}

// register tiling interface of the FakeMxQuant op.
IMPL_OP_OPTILING(FakeMxQuant)
    .Tiling(Tiling4FakeMxQuant)
    .TilingParse<FakeMxQuantCompileInfo>(TilingPrepare4FakeMxQuant);
} // namespace optiling