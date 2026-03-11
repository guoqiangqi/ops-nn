/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_mx_quant_tiling_arch35.cpp
 * \brief Tiling implementation for SwiGLU + MX quantization
 */

#include "swiglu_mx_quant_tiling_arch35.h"
#include <cmath>
#include <sstream>
#include "platform/platform_info.h"
#include "util/math_util.h"

using namespace std;
using namespace ge;
using namespace AscendC;

namespace optiling {

// ==================== 常量定义 ====================
constexpr int64_t INDEX_ATTR_ACTIVATE_DIM = 0;
constexpr int64_t INDEX_ATTR_ACTIVATE_LEFT = 1;
constexpr int64_t INDEX_ATTR_SWIGLU_MODE = 2;
constexpr int64_t INDEX_ATTR_CLAMP_LIMIT = 3;
constexpr int64_t INDEX_ATTR_GLU_ALPHA = 4;
constexpr int64_t INDEX_ATTR_GLU_BIAS = 5;
constexpr int64_t INDEX_ATTR_GROUP_MODE = 6;
constexpr int64_t INDEX_ATTR_AXIS = 7;
constexpr int64_t INDEX_ATTR_DST_TYPE = 8;
constexpr int64_t INDEX_ATTR_ROUND_MODE = 9;
constexpr int64_t INDEX_ATTR_SCALE_ALG = 10;
constexpr int64_t INDEX_ATTR_MAX_DTYPE_VALUE = 11;

constexpr int64_t BYTES_OF_INT16 = 2;
constexpr int64_t BYTES_OF_FP16 = 2;
constexpr int64_t BYTES_OF_FP32 = 4;
constexpr int64_t BYTES_OF_FP8 = 1;
constexpr int64_t RESERVED_UB_SIZE = 32;
constexpr int64_t BASIC_X = 256;
constexpr int64_t BASIC_Y = 1;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t TILING_KEY_BASE = 1000;
constexpr size_t INPUT_GROUP_INDEX = 1;

// 支持的数据类型集合
const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_SET = {
    ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> SCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};

// ==================== 辅助函数 ====================

template <typename T>
static std::string Shape2String(const T& shape)
{
    std::ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
}

static RoundModeList GetRoundModeEnum(const std::string& roundMode)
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

// ==================== Phase 2: 属性解析 ====================

static ge::graphStatus ParseAttrs(
    const gert::TilingContext* context,
    SwigluMxQuantAttrParam& attrParam)
{
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // Get activate_dim (int type)
    auto* attrActivateDim = attrs->GetAttrPointer<int>(INDEX_ATTR_ACTIVATE_DIM);
    attrParam.activateDim = (attrActivateDim != nullptr) ? static_cast<int64_t>(*attrActivateDim) : -1;
    OP_LOGD(context->GetNodeName(), "attr activate_dim = %ld", attrParam.activateDim);

    // Get activate_left (bool type)
    auto* attrActivateLeft = attrs->GetAttrPointer<bool>(INDEX_ATTR_ACTIVATE_LEFT);
    attrParam.activateLeft = (attrActivateLeft != nullptr) ? *attrActivateLeft : false;
    OP_LOGD(context->GetNodeName(), "attr activate_left = %d", attrParam.activateLeft);

    // Get swiglu_mode (int type)
    auto* attrSwigluMode = attrs->GetAttrPointer<int>(INDEX_ATTR_SWIGLU_MODE);
    attrParam.swigluMode = (attrSwigluMode != nullptr) ? static_cast<int64_t>(*attrSwigluMode) : 0;
    OP_LOGD(context->GetNodeName(), "attr swiglu_mode = %ld", attrParam.swigluMode);

    // Get clamp_limit (float type)
    auto* attrClampLimit = attrs->GetAttrPointer<float>(INDEX_ATTR_CLAMP_LIMIT);
    attrParam.clampLimit = (attrClampLimit != nullptr) ? *attrClampLimit : 7.0f;
    OP_LOGD(context->GetNodeName(), "attr clamp_limit = %f", attrParam.clampLimit);

    // Get glu_alpha (float type)
    auto* attrGluAlpha = attrs->GetAttrPointer<float>(INDEX_ATTR_GLU_ALPHA);
    attrParam.gluAlpha = (attrGluAlpha != nullptr) ? *attrGluAlpha : 1.702f;
    OP_LOGD(context->GetNodeName(), "attr glu_alpha = %f", attrParam.gluAlpha);

    // Get glu_bias (float type)
    auto* attrGluBias = attrs->GetAttrPointer<float>(INDEX_ATTR_GLU_BIAS);
    attrParam.gluBias = (attrGluBias != nullptr) ? *attrGluBias : 1.0f;
    OP_LOGD(context->GetNodeName(), "attr glu_bias = %f", attrParam.gluBias);

    // Get axis (int type)
    auto* attrAxis = attrs->GetAttrPointer<int>(INDEX_ATTR_AXIS);
    attrParam.axis = (attrAxis != nullptr) ? static_cast<int64_t>(*attrAxis) : -1;
    OP_LOGD(context->GetNodeName(), "attr axis = %ld", attrParam.axis);

    // Get dst_type (int type)
    auto* attrDstType = attrs->GetAttrPointer<int>(INDEX_ATTR_DST_TYPE);
    attrParam.dstType = (attrDstType != nullptr) ? static_cast<int64_t>(*attrDstType) : 40;
    OP_LOGD(context->GetNodeName(), "attr dst_type = %ld", attrParam.dstType);

    // Get round_mode (string type, stored as const char*)
    const char* attrRoundMode = attrs->GetAttrPointer<char>(INDEX_ATTR_ROUND_MODE);
    std::string roundModeStr = (attrRoundMode != nullptr) ? attrRoundMode : "rint";
    auto roundMode = GetRoundModeEnum(roundModeStr);
    OP_CHECK_IF((roundMode == RoundModeList::MODE_UNDEFINED),
        OP_LOGE(context->GetNodeName(), "Invalid round_mode: %s", roundModeStr.c_str()),
        return ge::GRAPH_FAILED);
    attrParam.roundMode = static_cast<int64_t>(roundMode);
    OP_LOGD(context->GetNodeName(), "attr round_mode = %s -> %ld", roundModeStr.c_str(), attrParam.roundMode);

    // Get scale_alg (int type)
    auto* attrScaleAlg = attrs->GetAttrPointer<int>(INDEX_ATTR_SCALE_ALG);
    attrParam.scaleAlg = (attrScaleAlg != nullptr) ? static_cast<int64_t>(*attrScaleAlg) : 0;
    OP_LOGD(context->GetNodeName(), "attr scale_alg = %ld", attrParam.scaleAlg);

    // Get max_dtype_value (float type)
    auto* attrMaxDtypeValue = attrs->GetAttrPointer<float>(INDEX_ATTR_MAX_DTYPE_VALUE);
    attrParam.maxDtypeValue = (attrMaxDtypeValue != nullptr) ? *attrMaxDtypeValue : 0.0f;
    OP_LOGD(context->GetNodeName(), "attr max_dtype_value = %f", attrParam.maxDtypeValue);

    // Get group_mode (int type)
    auto* attrGroupMode = attrs->GetAttrPointer<int>(INDEX_ATTR_GROUP_MODE);
    attrParam.groupMode = (attrGroupMode != nullptr) ? static_cast<int64_t>(*attrGroupMode) : 0;
    OP_LOGD(context->GetNodeName(), "attr group_mode = %ld", attrParam.groupMode);

    // blockSize is fixed to 32
    attrParam.blockSize = BLOCK_SIZE;

    // Check constraints: only support activate_dim=-1 and axis=-1 currently
    OP_CHECK_IF((attrParam.activateDim != -1),
        OP_LOGE(context->GetNodeName(), "Only activate_dim=-1 is supported currently, but got %ld.", attrParam.activateDim),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF((attrParam.axis != -1),
        OP_LOGE(context->GetNodeName(), "Only axis=-1 is supported currently, but got %ld.", attrParam.axis),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ==================== Phase 2: 输出校验 ====================

static ge::graphStatus ValidateOutput(
    const gert::TilingContext* context,
    SwigluMxQuantOutputInfo& outputInfo)
{
    // Check y dtype
    auto yDtype = context->GetOutputDesc(0)->GetDataType();
    OP_CHECK_IF((Y_SUPPORT_DTYPE_SET.find(yDtype) == Y_SUPPORT_DTYPE_SET.end()),
        OP_LOGE(context->GetNodeName(), "Output y dtype %d is not supported.", static_cast<int>(yDtype)),
        return ge::GRAPH_FAILED);
    outputInfo.yDtype = yDtype;

    // Check mxscale dtype
    auto mxscaleDtype = context->GetOutputDesc(1)->GetDataType();
    OP_CHECK_IF((SCALE_SUPPORT_DTYPE_SET.find(mxscaleDtype) == SCALE_SUPPORT_DTYPE_SET.end()),
        OP_LOGE(context->GetNodeName(), "Output mxscale dtype %d is not supported.", static_cast<int>(mxscaleDtype)),
        return ge::GRAPH_FAILED);
    outputInfo.mxscaleDtype = mxscaleDtype;

    return ge::GRAPH_SUCCESS;
}

// ==================== Phase 3: 输入校验 ====================

static ge::graphStatus ValidateInput(
    const gert::TilingContext* context,
    SwigluMxQuantInputInfo& inputInfo)
{
    // Check x dtype
    auto xDtype = context->GetInputDesc(0)->GetDataType();
    OP_CHECK_IF((INPUT_SUPPORT_DTYPE_SET.find(xDtype) == INPUT_SUPPORT_DTYPE_SET.end()),
        OP_LOGE(context->GetNodeName(), "Input x dtype %d is not supported.", static_cast<int>(xDtype)),
        return ge::GRAPH_FAILED);
    inputInfo.xDtype = xDtype;

    // Get input shape
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    int64_t dimNum = static_cast<int64_t>(xShape->GetStorageShape().GetDimNum());
    OP_LOGI(context->GetNodeName(), "Input x shape = %s", Shape2String(xShape->GetStorageShape()).c_str());

    OP_CHECK_IF((dimNum < 2),
        OP_LOGE(context->GetNodeName(), "Input dimension must be at least 2, but got %ld.", dimNum),
        return ge::GRAPH_FAILED);
    // reshape逻辑
    // axis处理
    // Extract dimensions
    inputInfo.inputDimY = xShape->GetStorageShape().GetDim(dimNum - 2);

    inputInfo.inputDimX = xShape->GetStorageShape().GetDim(dimNum - 1);
    inputInfo.outputDimX = inputInfo.inputDimX / 2;
    //校验缺少

    OP_LOGI(context->GetNodeName(), "inputDimX=%ld, inputDimY=%ld, outputDimX=%ld",
            inputInfo.inputDimX, inputInfo.inputDimY, inputInfo.outputDimX);

    // Detect optional input group_index
    inputInfo.groupIndexNum = 0;  // 初始值为 0
    auto groupIndexDesc = context->GetOptionalInputDesc(INPUT_GROUP_INDEX);
    if (groupIndexDesc != nullptr) {
        auto groupIndexDtype = groupIndexDesc->GetDataType();
        if (groupIndexDtype == ge::DT_INT32) {
            inputInfo.groupIndexType = 1;
            OP_LOGI(context->GetNodeName(), "group_index exists with type int32");
        } else if (groupIndexDtype == ge::DT_INT64) {
            inputInfo.groupIndexType = 2;
            OP_LOGI(context->GetNodeName(), "group_index exists with type int64");
        } else {
            OP_LOGE(context->GetNodeName(), "group_index has unsupported dtype %d", static_cast<int>(groupIndexDtype));
            return ge::GRAPH_FAILED;
        }

        // 获取 group_index 的 shape 并校验维度必须为 1
        auto groupIndexShape = context->GetOptionalInputShape(INPUT_GROUP_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, groupIndexShape);
        size_t groupIndexDimNum = groupIndexShape->GetStorageShape().GetDimNum();
        OP_CHECK_IF(groupIndexDimNum != 1,
            OP_LOGE(context->GetNodeName(), "group_index dimension must be 1, but got %zu", groupIndexDimNum),
            return ge::GRAPH_FAILED);
        inputInfo.groupIndexNum = groupIndexShape->GetStorageShape().GetDim(0);
        OP_LOGI(context->GetNodeName(), "group_index exists with shape[0]=%ld", inputInfo.groupIndexNum);
    } else {
        inputInfo.groupIndexType = 0;
        OP_LOGI(context->GetNodeName(), "group_index does not exist");
    }
        return ge::GRAPH_SUCCESS;
}

// ==================== Phase 4: Tiling 计算 ====================

static ge::graphStatus CalculateTiling(
    const SwigluMxQuantCompileInfo& compileInfo,
    const SwigluMxQuantInputInfo& inputInfo,
    SwigluMxQuantTilingResult& tilingResult)
{   //没有考虑db
    // Set basic block parameters
    tilingResult.basicX = BASIC_X;
    tilingResult.basicY = BASIC_Y;

    // Calculate available UB size
    int64_t availableUB = compileInfo.ubSize - RESERVED_UB_SIZE;

    // UB capacity calculation per iteration:
    // - group_reserve: 32 bytes (fixed)
    // - reciprocal_scale[8]: 16 bytes (FP16)
    // - max_exp[8]: 16 bytes (int16)
    // - Input x: basicY * basicX * 2 * 2 bytes (FP16)
    // - SwiGLU output: basicY * basicX * 2 bytes (FP16)
    // - Output y: basicY * basicX * 1 bytes (FP8)
    // - Scale: basicY * basicX / 32 * 4 bytes (FP32)
    int64_t bytesPerIteration = 0;
    // group_reserve
    int32_t db = 2;
    bytesPerIteration += tilingResult.basicY * tilingResult.basicX * 2 * BYTES_OF_FP16 * db;  // Input x
    bytesPerIteration += tilingResult.basicY * tilingResult.basicX / BLOCK_SIZE * BYTES_OF_FP16;                     // reciprocal_scale[8]
    bytesPerIteration += tilingResult.basicY * tilingResult.basicX / BLOCK_SIZE * BYTES_OF_INT16;                    // max_exp[8]
    bytesPerIteration += tilingResult.basicY * tilingResult.basicX * BYTES_OF_FP16;      // SwiGLU
    bytesPerIteration += (tilingResult.basicY * tilingResult.basicX  / 2) * db;       // Output y 除以2是因为fp4占0.5字节
    bytesPerIteration += tilingResult.basicY * tilingResult.basicX / BLOCK_SIZE * BYTES_OF_FP8 * db;  // Output Scale

    // Calculate how many basic blocks can fit in UB
    int64_t ubTotalBasicBlock = availableUB / bytesPerIteration;
    OP_LOGI("!!!!! PRINT", "ubTotalBasicBlock %ld", ubTotalBasicBlock);
    OP_CHECK_IF(ubTotalBasicBlock <= 0,
        OP_LOGE("TILING DATA", "ubTotalBasicBlock <= 0"),
        return ge::GRAPH_FAILED);

    // Calculate basic blocks per row
    int64_t basicPerRow = Ops::Base::CeilDiv(inputInfo.outputDimX, tilingResult.basicX);
    OP_LOGI("!!!!! PRINT", "basicPerRow %ld", basicPerRow);

    if (ubTotalBasicBlock >= basicPerRow) {
        // Full-load scenario: entire row fits in UB
        tilingResult.maxBasicNumUbDimX = basicPerRow;
        tilingResult.maxBasicNumUbDimY = Ops::Base::FloorDiv(ubTotalBasicBlock, basicPerRow); //不能位0
        tilingResult.ubLoopPerRow = 1;
        tilingResult.ubTailPerRow = inputInfo.outputDimX; // 不对  
        tilingResult.isFullLoad = 1;
    } else {
        // Non-full-load scenario
        tilingResult.maxBasicNumUbDimX = ubTotalBasicBlock;
        tilingResult.maxBasicNumUbDimY = 1;
        tilingResult.ubLoopPerRow = Ops::Base::CeilDiv(basicPerRow, tilingResult.maxBasicNumUbDimX);
        tilingResult.ubTailPerRow = inputInfo.outputDimX -
            (tilingResult.ubLoopPerRow - 1) * tilingResult.maxBasicNumUbDimX * tilingResult.basicX;
        tilingResult.isFullLoad = 0;
    }

    // Calculate inter-core split strategy
    int64_t basicPerCol = Ops::Base::CeilDiv(inputInfo.inputDimY, tilingResult.basicY);
    tilingResult.usedCoreNum = std::min(basicPerCol, compileInfo.totalCoreNum);

    // Tail core parameters
    int64_t tailCoreBasicNumDimY = Ops::Base::FloorDiv(basicPerCol, tilingResult.usedCoreNum); // factor
    int64_t tailCoreLoopTimes = Ops::Base::CeilDiv(tailCoreBasicNumDimY, tilingResult.maxBasicNumUbDimY);
    int64_t tailCoreLastLoopBasicNum =  tailCoreBasicNumDimY - (tailCoreLoopTimes - 1) * tilingResult.maxBasicNumUbDimY;
    // Front core parameters
    tilingResult.frontCoreNum = basicPerCol % tilingResult.usedCoreNum;
    tilingResult.frontCoreBasicNumDimY = tailCoreBasicNumDimY + 1;
    tilingResult.frontCoreLoopTimes = Ops::Base::CeilDiv(tilingResult.frontCoreBasicNumDimY, tilingResult.maxBasicNumUbDimY);
    tilingResult.frontCoreLastLoopBasicNum = tilingResult.frontCoreBasicNumDimY - (tilingResult.frontCoreLoopTimes - 1) * tilingResult.maxBasicNumUbDimY;

    tilingResult.tailCoreBasicNumDimY = tailCoreBasicNumDimY;
    tilingResult.tailCoreLoopTimes = tailCoreLoopTimes;
    tilingResult.tailCoreLastLoopBasicNum = tailCoreLastLoopBasicNum;

    return ge::GRAPH_SUCCESS;
}

// ==================== Phase 5: 结果设置 ====================

static int64_t CalculateTilingKey(const SwigluMxQuantAttrParam& attrParam)
{
    // TilingKey = 1000 + groupIndexType * 100 + activateDimIndex * 10 + axisIndex
    // - groupIndexType: 0=不存在, 1=int32, 2=int64
    // - activateDimIndex: 0=activate_dim=-1, 1=activate_dim=-2
    // - axisIndex: 0=axis=-1, 1=axis=-2
    int64_t activateDimIndex = (attrParam.activateDim == -1) ? 0 : 1;
    int64_t axisIndex = (attrParam.axis == -1) ? 0 : 1;
    return TILING_KEY_BASE + attrParam.groupIndexType * 100 + activateDimIndex * 10 + axisIndex;
}

static void FillTilingData(
    const SwigluMxQuantAttrParam& attrParam,
    const SwigluMxQuantInputInfo& inputInfo,
    const SwigluMxQuantTilingResult& tilingResult,
    SwigluMxQuantTilingData* tilingData)
{
    // Basic parameters
    tilingData->usedCoreNum = tilingResult.usedCoreNum;

    // Data shape (from inputInfo)
    tilingData->inputDimX = inputInfo.inputDimX;
    tilingData->inputDimY = inputInfo.inputDimY;
    tilingData->outputDimX = inputInfo.outputDimX;

    // Memory allocation
    tilingData->basicX = tilingResult.basicX;
    tilingData->basicY = tilingResult.basicY;
    tilingData->maxBasicNumUbDimX = tilingResult.maxBasicNumUbDimX;
    tilingData->maxBasicNumUbDimY = tilingResult.maxBasicNumUbDimY;
    tilingData->ubLoopPerRow = tilingResult.ubLoopPerRow;
    tilingData->ubTailPerRow = tilingResult.ubTailPerRow;
    tilingData->isFullLoad = tilingResult.isFullLoad;

    // Inter-core split
    tilingData->frontCoreNum = tilingResult.frontCoreNum;
    tilingData->frontCoreBasicNumDimY = tilingResult.frontCoreBasicNumDimY;
    tilingData->frontCoreLoopTimes = tilingResult.frontCoreLoopTimes;
    tilingData->frontCoreLastLoopBasicNum = tilingResult.frontCoreLastLoopBasicNum;
    tilingData->tailCoreBasicNumDimY = tilingResult.tailCoreBasicNumDimY;
    tilingData->tailCoreLoopTimes = tilingResult.tailCoreLoopTimes;
    tilingData->tailCoreLastLoopBasicNum = tilingResult.tailCoreLastLoopBasicNum;

    // SwiGLU parameters
    tilingData->activateLeft = attrParam.activateLeft ? 1 : 0;
    tilingData->swigluMode = attrParam.swigluMode;
    tilingData->clampLimit = attrParam.clampLimit;
    tilingData->gluAlpha = attrParam.gluAlpha;
    tilingData->gluBias = attrParam.gluBias;

    // Quantization parameters
    tilingData->dstType = attrParam.dstType;
    tilingData->roundMode = attrParam.roundMode;
    tilingData->blockSize = attrParam.blockSize;
    tilingData->scaleAlg = attrParam.scaleAlg;
    tilingData->maxDtypeValue = attrParam.maxDtypeValue;
    tilingData->groupMode = attrParam.groupMode;
    tilingData->groupIndexNum = inputInfo.groupIndexNum;
}

static void PrintTilingData(
    const gert::TilingContext* context,
    const SwigluMxQuantTilingData* tilingData)
{
    OP_LOGI(context->GetNodeName(),
        "TilingData: usedCoreNum=%lu, inputDimX=%lu, inputDimY=%lu, outputDimX=%lu, "
        "basicX=%lu, basicY=%lu, maxBasicNumUbDimX=%lu, maxBasicNumUbDimY=%lu, "
        "ubLoopPerRow=%lu, ubTailPerRow=%lu, isFullLoad=%lu, "
        "frontCoreNum=%lu, frontCoreBasicNumDimY=%lu, frontCoreLoopTimes=%lu, frontCoreLastLoopBasicNum=%lu, "
        "tailCoreBasicNumDimY=%lu, tailCoreLoopTimes=%lu, tailCoreLastLoopBasicNum=%lu, scaleAlg=%ld, roundmode=%ld, "
        "groupIndexNum=%ld, swigluMode=%ld, activateLeft=%ld, clampLimit=%f, gluBias=%f, gluAlpha=%f",
        tilingData->usedCoreNum, tilingData->inputDimX, tilingData->inputDimY, tilingData->outputDimX,
        tilingData->basicX, tilingData->basicY, tilingData->maxBasicNumUbDimX, tilingData->maxBasicNumUbDimY,
        tilingData->ubLoopPerRow, tilingData->ubTailPerRow, tilingData->isFullLoad,
        tilingData->frontCoreNum, tilingData->frontCoreBasicNumDimY, tilingData->frontCoreLoopTimes,
        tilingData->frontCoreLastLoopBasicNum,
        tilingData->tailCoreBasicNumDimY, tilingData->tailCoreLoopTimes, tilingData->tailCoreLastLoopBasicNum,
        tilingData->scaleAlg, tilingData->tilingData->roundMode, tilingData->groupIndexNum, tilingData->swigluMode,
        tilingData->activateLeft, tilingData->clampLimit, tilingData->gluBias, tilingData->gluAlpha);
}

// ==================== TilingPrepare（获取芯片信息）====================

static ge::graphStatus GetNpuInfo(gert::TilingContext* context, SwigluMxQuantCompileInfo& compileInfo)
{
    OP_LOGD(context->GetNodeName(), "GetNpuInfo begin.");

    // Get platform info
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    // Get core num
    compileInfo.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo.totalCoreNum <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get core num."),
        return ge::GRAPH_FAILED);

    // Get UB size
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo.ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF((compileInfo.ubSize <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get UB size."),
        return ge::GRAPH_FAILED);

    OP_LOGI(context->GetNodeName(), "CompileInfo: totalCoreNum=%ld, ubSize=%ld",
            compileInfo.totalCoreNum, compileInfo.ubSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4SwigluMxQuant(gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// ==================== 主 Tiling 函数 ====================

ge::graphStatus Tiling4SwigluMxQuant(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "!!!!! Tiling4SwigluMxQuant begin.");

    // ===== Phase 0: 获取芯片信息 =====
    SwigluMxQuantCompileInfo compileInfo;
    OP_CHECK_IF(GetNpuInfo(context, compileInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Failed to get NPU info."),
        return ge::GRAPH_FAILED);

    // ===== Phase 1: 校验输入并解析形状 =====
    SwigluMxQuantInputInfo inputInfo;
    OP_CHECK_IF(ValidateInput(context, inputInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Input validation failed."),
        return ge::GRAPH_FAILED);

    // ===== Phase 2: 解析属性 =====
    SwigluMxQuantAttrParam attrParam;
    OP_CHECK_IF(ParseAttrs(context, attrParam) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Failed to parse attributes."),
        return ge::GRAPH_FAILED);

    // Copy groupIndexType from inputInfo to attrParam for TilingKey calculation
    attrParam.groupIndexType = inputInfo.groupIndexType;

    // ===== Phase 3: 校验输出 =====
    SwigluMxQuantOutputInfo outputInfo;
    OP_CHECK_IF(ValidateOutput(context, outputInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Output validation failed."),
        return ge::GRAPH_FAILED);

    // ===== Phase 4: Tiling 计算 =====
    SwigluMxQuantTilingResult tilingResult;
    OP_CHECK_IF(CalculateTiling(compileInfo, inputInfo, tilingResult) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Tiling calculation failed."),
        return ge::GRAPH_FAILED);

    // ===== Phase 5: 设置结果 =====
    SwigluMxQuantTilingData* tilingData{nullptr};
  
        tilingData = context->GetTilingData<SwigluMxQuantTilingData>();
        OP_CHECK_IF(tilingData == nullptr, OP_LOGE(context, "get tilingdata ptr failed"),
            return ge::GRAPH_FAILED);

    OP_CHECK_IF((memset_s(tilingData, sizeof(SwigluMxQuantTilingData), 0, sizeof(SwigluMxQuantTilingData)) != EOK),
        OP_LOGE(context->GetNodeName(), "memset tilingData failed"),
        return ge::GRAPH_FAILED);

    FillTilingData(attrParam, inputInfo, tilingResult, tilingData);

    // Set TilingKey and BlockDim
    int64_t tilingKey = CalculateTilingKey(attrParam);
    context->SetTilingKey(tilingKey);
    // usedCoreNum 有group设置成allcorenum
    context->SetBlockDim(static_cast<uint64_t>(tilingResult.usedCoreNum));

    // Set workspace
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t usrWorkspaceSize = 0;  // 根据算子逻辑，如果不需要额外工作空间则为 0

    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = usrWorkspaceSize + sysWorkspaceSize;

    PrintTilingData(context, tilingData);

    OP_LOGI(context->GetNodeName(), "!!!!! Tiling4SwigluMxQuant done. TilingKey=%ld, BlockDim=%ld",
            tilingKey, tilingResult.usedCoreNum);

    return ge::GRAPH_SUCCESS;
}

// ==================== 注册 Tiling 接口 ====================

IMPL_OP_OPTILING(SwigluMxQuant)
    .Tiling(Tiling4SwigluMxQuant)
    .TilingParse<SwigluMxQuantCompileInfo>(TilingPrepare4SwigluMxQuant);

} // namespace optiling
