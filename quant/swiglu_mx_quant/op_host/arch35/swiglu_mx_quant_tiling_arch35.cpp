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
 * \file swiglu_mx_quant_tiling_arch35.cpp
 * \brief Tiling implementation for SwiGLU + MX quantization
 */

#include "swiglu_mx_quant_tiling_arch35.h"
#include <cmath>
#include "platform/platform_info.h"
#include "util/math_util.h"

using namespace std;
using namespace ge;
using namespace AscendC;

namespace optiling {
constexpr int64_t INDEX_ATTR_ACTIVATE_LEFT = 0;
constexpr int64_t INDEX_ATTR_ACTIVATE_DIM = 1;
constexpr int64_t INDEX_ATTR_SWIGLU_MODE = 2;
constexpr int64_t INDEX_ATTR_CLAMP_LIMIT = 3;
constexpr int64_t INDEX_ATTR_GLU_ALPHA = 4;
constexpr int64_t INDEX_ATTR_GLU_BIAS = 5;
constexpr int64_t INDEX_ATTR_AXIS = 6;
constexpr int64_t INDEX_ATTR_DST_TYPE = 7;
constexpr int64_t INDEX_ATTR_ROUND_MODE = 8;
constexpr int64_t INDEX_ATTR_SCALE_ALG = 9;
constexpr int64_t INDEX_ATTR_MAX_DTYPE_VALUE = 10;
constexpr int64_t INDEX_ATTR_GROUP_MODE = 11;
constexpr int64_t BYTES_OF_INT64 = 8;
constexpr int64_t BYTES_OF_INT16 = 2;   // int16_t (用于 max_exp)
constexpr int64_t BYTES_OF_FP16 = 2;
constexpr int64_t BYTES_OF_HALF = 2;    // FP16 (用于 reciprocal_scale 和 act)
constexpr int64_t BYTES_OF_FP32 = 4;
constexpr int64_t BYTES_OF_FP8 = 1;
constexpr int64_t RESERVED_UB_SIZE = 32 * 1024;  // Reserved UB space
constexpr int64_t BASIC_X = 256;  // Basic block size in -1 axis
constexpr int64_t BASIC_Y = 1;    // Basic block size in -2 axis
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t TILING_KEY_BASE = 1000;  // Updated base value for new TilingKey design
constexpr size_t MAX_DIM_NUM = 7;

const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_SET = {
    ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> SCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};

template <typename T>
static inline uint64_t GetRemainder(uint64_t num, T div)
{
    return div == 0 ? div : num % div;
}

template <typename T>
std::string Shape2String(const T& shape)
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

inline static ge::graphStatus SwigluMxQuantSetTilingData(
    gert::TilingContext* context, SwigluMxQuantTilingData& tilingData)
{
    size_t dataSize = sizeof(SwigluMxQuantTilingData);
    if (dataSize > context->GetRawTilingData()->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    memcpy(context->GetRawTilingData()->GetData(), &tilingData, dataSize);
    context->GetRawTilingData()->SetDataSize(dataSize);
    return ge::GRAPH_SUCCESS;
}


// ============== Static Helper Functions ==============


static ge::graphStatus CheckDtype(const gert::TilingContext* context)
{
    // Check data types
    auto x_dtype = context->GetInputTensor(0)->GetDataType();
    OP_CHECK_IF((INPUT_SUPPORT_DTYPE_SET.find(x_dtype) == INPUT_SUPPORT_DTYPE_SET.end()),
        OP_LOGE(context->GetNodeName(), "Input x dtype %d is not supported.", static_cast<int>(x_dtype)),
        return ge::GRAPH_FAILED);

    auto y_dtype = context->GetOutputDesc(0)->GetDataType();
    OP_CHECK_IF((Y_SUPPORT_DTYPE_SET.find(y_dtype) == Y_SUPPORT_DTYPE_SET.end()),
        OP_LOGE(context->GetNodeName(), "Output y dtype %d is not supported.", static_cast<int>(y_dtype)),
        return ge::GRAPH_FAILED);

    auto scale_dtype = context->GetOutputDesc(1)->GetDataType();
    OP_CHECK_IF((SCALE_SUPPORT_DTYPE_SET.find(scale_dtype) == SCALE_SUPPORT_DTYPE_SET.end()),
        OP_LOGE(context->GetNodeName(), "Output scale dtype %d is not supported.", static_cast<int>(scale_dtype)),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetAttr(const gert::TilingContext* context, SwigluMxQuantTilingParam& tilingParam)
{
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // Get activate_left (reserved)
    auto* attrActivateLeft = attrs->GetAttrPointer<bool>(INDEX_ATTR_ACTIVATE_LEFT);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrActivateLeft);
    tilingParam.activateLeft = *attrActivateLeft;
    OP_LOGD(context->GetNodeName(), "The attr activate_left is %d", tilingParam.activateLeft);

    // Get activate_dim
    auto* attrActivateDim = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_ACTIVATE_DIM);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrActivateDim);
    tilingParam.activateDim = static_cast<int64_t>(*attrActivateDim);
    OP_LOGD(context->GetNodeName(), "The attr activate_dim is %ld", tilingParam.activateDim);

    // Get swiglu_mode (reserved)
    auto* attrSwigluMode = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_SWIGLU_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrSwigluMode);
    tilingParam.swigluMode = static_cast<int64_t>(*attrSwigluMode);
    OP_LOGD(context->GetNodeName(), "The attr swiglu_mode is %ld", tilingParam.swigluMode);

    // Get clamp_limit (reserved, float)
    auto* attrClampLimit = attrs->GetAttrPointer<float>(INDEX_ATTR_CLAMP_LIMIT);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrClampLimit);
    tilingParam.clampLimit = *attrClampLimit;
    OP_LOGD(context->GetNodeName(), "The attr clamp_limit is %f", tilingParam.clampLimit);

    // Get glu_alpha (reserved, float)
    auto* attrGluAlpha = attrs->GetAttrPointer<float>(INDEX_ATTR_GLU_ALPHA);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrGluAlpha);
    tilingParam.gluAlpha = *attrGluAlpha;
    OP_LOGD(context->GetNodeName(), "The attr glu_alpha is %f", tilingParam.gluAlpha);

    // Get glu_bias (reserved, float)
    auto* attrGluBias = attrs->GetAttrPointer<float>(INDEX_ATTR_GLU_BIAS);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrGluBias);
    tilingParam.gluBias = *attrGluBias;
    OP_LOGD(context->GetNodeName(), "The attr glu_bias is %f", tilingParam.gluBias);

    // Get axis
    auto* attrAxis = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_AXIS);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrAxis);
    tilingParam.axis = static_cast<int64_t>(*attrAxis);
    OP_LOGD(context->GetNodeName(), "The attr axis is %ld", tilingParam.axis);

    // Get dst_type
    auto* attrDstType = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_DST_TYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrDstType);
    tilingParam.dstType = static_cast<int64_t>(*attrDstType);
    OP_LOGD(context->GetNodeName(), "The attr dst_type is %ld", tilingParam.dstType);

    // Get round_mode
    auto* attrRoundMode = attrs->GetAttrPointer<std::string>(INDEX_ATTR_ROUND_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrRoundMode);
    auto roundMode = static_cast<RoundModeList>(GetRoundMode(*attrRoundMode));
    OP_CHECK_IF((roundMode == RoundModeList::MODE_UNDEFINED),
        OP_LOGE(context->GetNodeName(), "Invalid round_mode: %s; round_mode should be one of {rint, floor, round}",
                attrRoundMode->c_str()),
        return ge::GRAPH_FAILED);
    tilingParam.roundMode = static_cast<int64_t>(roundMode);
    OP_LOGD(context->GetNodeName(), "The attr round_mode is %s, roundMode is %ld",
            attrRoundMode->c_str(), tilingParam.roundMode);

    // Get scale_alg
    auto* attrScaleAlg = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_SCALE_ALG);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrScaleAlg);
    tilingParam.scaleAlg = static_cast<int64_t>(*attrScaleAlg);
    OP_LOGD(context->GetNodeName(), "The attr scale_alg is %ld", tilingParam.scaleAlg);

    // Get max_dtype_value (reserved, float)
    auto* attrMaxDtypeValue = attrs->GetAttrPointer<float>(INDEX_ATTR_MAX_DTYPE_VALUE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrMaxDtypeValue);
    tilingParam.maxDtypeValue = *attrMaxDtypeValue;
    OP_LOGD(context->GetNodeName(), "The attr max_dtype_value is %f", tilingParam.maxDtypeValue);

    // Get group_mode
    auto* attrGroupMode = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_GROUP_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrGroupMode);
    tilingParam.groupMode = static_cast<int64_t>(*attrGroupMode);
    OP_LOGD(context->GetNodeName(), "The attr group_mode is %ld", tilingParam.groupMode);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckShape(const gert::TilingContext* context)
{
    auto x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    int64_t dim_num = static_cast<int64_t>(x_shape->GetStorageShape().GetDimNum());
    OP_CHECK_IF((dim_num < 1),
        OP_LOGE(context->GetNodeName(), "Input dimension must be at least 1, but got %ld.", dim_num),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static void SetTilingKey(SwigluMxQuantTilingParam& tilingParam)
{
    // Calculate TilingKey according to README.md (line 252-259):
    // tilingkey = 1000 + groupIndexIndex * 100 + activateDimIndex * 10 + axisIndex
    //
    // Components:
    // - groupIndexIndex: 0=group_index不存在, 1=group_index为int32, 2=group_index为int64
    // - activateDimIndex: 0=activate_dim=-1 (尾轴激活), 1=activate_dim=-2 (倒数第二轴激活)
    // - axisIndex: 0=axis=-1 (尾轴量化), 1=axis=-2 (倒数第二轴量化)
    //
    // Examples:
    // - 1000: group_index不存在 + activate_dim=-1 + axis=-1
    // - 1100: group_index=int32 + activate_dim=-1 + axis=-1
    // - 1200: group_index=int64 + activate_dim=-1 + axis=-1

    int64_t groupIndexIndex = tilingParam.groupIndexType;  // 0, 1, or 2
    int64_t activateDimIndex = (tilingParam.activateDim == -1) ? 0 : 1;
    int64_t axisIndex = (tilingParam.axis == -1) ? 0 : 1;

    tilingParam.tilingKey = 1000 + groupIndexIndex * 100 + activateDimIndex * 10 + axisIndex;
}

static void SetTilingData(const SwigluMxQuantTilingParam& tilingParam,
                          SwigluMxQuantTilingData& tilingData)
{
    // Set tiling data
    tilingData.usedCoreNum = tilingParam.usedCoreNum;
    tilingData.inputDimX = tilingParam.inputDimX;
    tilingData.inputDimY = tilingParam.inputDimY;
    tilingData.outputDimX = tilingParam.outputDimX;
    tilingData.basicX = tilingParam.basicX;
    tilingData.basicY = tilingParam.basicY;
    tilingData.maxBasicNumUbDimX = tilingParam.maxBasicNumUbDimX;
    tilingData.maxBasicNumUbDimY = tilingParam.maxBasicNumUbDimY;
    tilingData.ubLoopPerRow = tilingParam.ubLoopPerRow;
    tilingData.ubTailPerRow = tilingParam.ubTailPerRow;
    tilingData.isFullLoad = tilingParam.isFullLoad;

    // Set inter-core split parameters
    tilingData.frontCoreNum = tilingParam.frontCoreNum;
    tilingData.frontCoreBasicNumDimY = tilingParam.frontCoreBasicNumDimY;
    tilingData.frontCoreLoopTimes = tilingParam.frontCoreLoopTimes;
    tilingData.frontCoreLastLoopBasicNum = tilingParam.frontCoreLastLoopBasicNum;
    tilingData.tailCoreBasicNumDimY = tilingParam.tailCoreBasicNumDimY;
    tilingData.tailCoreLoopTimes = tilingParam.tailCoreLoopTimes;
    tilingData.tailCoreLastLoopBasicNum = tilingParam.tailCoreLastLoopBasicNum;

    // Set SwiGLU related parameters (reserved)
    tilingData.activateLeft = tilingParam.activateLeft ? 1 : 0;
    tilingData.swiGluMode = tilingParam.swigluMode;
    tilingData.clampLimit = tilingParam.clampLimit;
    tilingData.gluAlpha = tilingParam.gluAlpha;
    tilingData.gluBias = tilingParam.gluBias;

    // Set quantization related parameters
    tilingData.dstType = tilingParam.dstType;
    tilingData.roundMode = tilingParam.roundMode;
    tilingData.blockSize = tilingParam.blockSize;
    tilingData.scaleAlg = tilingParam.scaleAlg;
    tilingData.maxDtypeValue = tilingParam.maxDtypeValue;
    tilingData.groupMode = tilingParam.groupMode;
}

static void PrintTilingData(const gert::TilingContext* context, const SwigluMxQuantTilingData& tilingData)
{
    OP_LOGI(
        context->GetNodeName(),
        "tilingData is usedCoreNum:%lu, inputDimX:%lu, inputDimY:%lu, outputDimX:%lu, "
        "basicX:%lu, basicY:%lu, maxBasicNumUbDimX:%lu, maxBasicNumUbDimY:%lu, ubLoopPerRow:%lu, ubTailPerRow:%lu, "
        "isFullLoad:%lu, frontCoreNum:%lu, frontCoreBasicNumDimY:%lu, frontCoreLoopTimes:%lu, frontCoreLastLoopBasicNum:%lu, "
        "tailCoreBasicNumDimY:%lu, tailCoreLoopTimes:%lu, tailCoreLastLoopBasicNum:%lu, "
        "activateLeft:%lu, swiGluMode:%lu, clampLimit:%f, gluAlpha:%f, gluBias:%f, "
        "dstType:%lu, roundMode:%lu, blockSize:%lu, scaleAlg:%lu, maxDtypeValue:%f, groupMode:%lu",
        tilingData.usedCoreNum,
        tilingData.inputDimX, tilingData.inputDimY, tilingData.outputDimX,
        tilingData.basicX, tilingData.basicY,
        tilingData.maxBasicNumUbDimX, tilingData.maxBasicNumUbDimY,
        tilingData.ubLoopPerRow, tilingData.ubTailPerRow,
        tilingData.isFullLoad, tilingData.frontCoreNum,
        tilingData.frontCoreBasicNumDimY, tilingData.frontCoreLoopTimes,
        tilingData.frontCoreLastLoopBasicNum,
        tilingData.tailCoreBasicNumDimY, tilingData.tailCoreLoopTimes,
        tilingData.tailCoreLastLoopBasicNum,
        tilingData.activateLeft, tilingData.swiGluMode,
        tilingData.clampLimit, tilingData.gluAlpha, tilingData.gluBias,
        tilingData.dstType, tilingData.roundMode,
        tilingData.blockSize, tilingData.scaleAlg,
        tilingData.maxDtypeValue, tilingData.groupMode);
}

static RoundModeList GetRoundMode(const std::string& roundMode)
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

static ge::graphStatus SetTilingParams(const gert::TilingContext* context, SwigluMxQuantTilingParam& tilingParam)
{
    // Calculate basic block parameters
    tilingParam.basicX = BASIC_X;
    tilingParam.basicY = BASIC_Y;

    // Calculate available UB size
    int64_t availableUB = tilingParam.ubSize - RESERVED_UB_SIZE;

    // UB capacity calculation based on README.md line 292-306:
    // - y_fp8_ub[256]: 256p bytes
    // - scale_fp32_ub[8]: 8p bytes
    // - reciprocal_scale[8]: 16p bytes (FP16)
    // - max_exp[8]: 16p bytes (int16, for OCP algorithm)
    // - act_fp16_ub[256]: 512p bytes (SwiGLU result in FP16)
    // - x_fp16_ub[512]: 1024p bytes
    // Total: 1832p bytes + 32 bytes (group_reserve)
    int64_t bytesPerIteration = 0;

    // tmp buffer (fixed overhead, independent of basic blocks)
    bytesPerIteration += 32;                   // group_reserve (fixed 32 bytes)
    bytesPerIteration += 8 * BYTES_OF_HALF;    // reciprocal_scale[8] (FP16, 16 bytes)
    bytesPerIteration += 8 * BYTES_OF_INT16;   // max_exp[8] (int16, 16 bytes)

    // Existing buffers (per basic block)
    bytesPerIteration += tilingParam.basicY * tilingParam.basicX * 2 * BYTES_OF_FP16;  // Input x (512p)
    bytesPerIteration += tilingParam.basicY * tilingParam.basicX * BYTES_OF_FP16;      // SwiGLU output (FP16, 256p)
    bytesPerIteration += tilingParam.basicY * tilingParam.basicX * BYTES_OF_FP8;       // Output y (256p)
    bytesPerIteration += tilingParam.basicY * tilingParam.basicX / BLOCK_SIZE * BYTES_OF_FP32;  // Scale (8p)

    // Calculate how many basic blocks can fit in UB
    int64_t ubTotalBasicBlock = availableUB / bytesPerIteration;
    OP_LOGI(context->GetNodeName(), "availableUB=%ld, bytesPerIteration=%ld, ubTotalBasicBlock=%ld",
            availableUB, bytesPerIteration, ubTotalBasicBlock);

    // Calculate basic blocks per row
    int64_t basicPerRow = Ops::Base::CeilDiv(tilingParam.outputDimX, tilingParam.basicX);

    if (ubTotalBasicBlock >= basicPerRow) {
        // Full-load scenario: entire row fits in UB
        tilingParam.maxBasicNumUbDimX = basicPerRow;
        tilingParam.maxBasicNumUbDimY = Ops::Base::FloorDiv(ubTotalBasicBlock, basicPerRow);
        tilingParam.ubLoopPerRow = 0;  // Not used in full-load
        tilingParam.ubTailPerRow = 0;  // Not used in full-load
        tilingParam.isFullLoad = 1;   // Set to full-load scenario
        OP_LOGI(context->GetNodeName(), "Full-load scenario: maxBasicNumUbDimX=%ld, maxBasicNumUbDimY=%ld",
                tilingParam.maxBasicNumUbDimX, tilingParam.maxBasicNumUbDimY);
    } else {
        // Non-full-load scenario: need multiple UB loops per row
        tilingParam.maxBasicNumUbDimX = ubTotalBasicBlock;
        tilingParam.maxBasicNumUbDimY = 1;
        tilingParam.ubLoopPerRow = Ops::Base::CeilDiv(basicPerRow, tilingParam.maxBasicNumUbDimX);
        tilingParam.ubTailPerRow = tilingParam.outputDimX -
            (tilingParam.ubLoopPerRow - 1) * tilingParam.maxBasicNumUbDimX * tilingParam.basicX;
        tilingParam.isFullLoad = 0;   // Set to non-full-load scenario
        OP_LOGI(context->GetNodeName(), "Non-full-load scenario: maxBasicNumUbDimX=%ld, ubLoopPerRow=%ld, ubTailPerRow=%ld",
                tilingParam.maxBasicNumUbDimX, tilingParam.ubLoopPerRow, tilingParam.ubTailPerRow);
    }

    // Calculate inter-core split strategy (B × S combined axis split)
    int64_t basicPerCol = Ops::Base::CeilDiv(tilingParam.inputDimY, tilingParam.basicY);

    // Get platform info to get total core num
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int64_t totalCoreNum = ascendcPlatform.GetCoreNumAiv();

    // Calculate used core num
    tilingParam.usedCoreNum = std::min(basicPerCol, totalCoreNum);

    // Calculate tail core parameters
    int64_t tailCoreBasicNumDimY = Ops::Base::FloorDiv(basicPerCol, tilingParam.usedCoreNum);
    int64_t tailCoreLoopTimes = Ops::Base::CeilDiv(tailCoreBasicNumDimY, tilingParam.maxBasicNumUbDimY);
    int64_t tailCoreLastLoopBasicNum = (tailCoreLoopTimes > 0)
        ? tailCoreBasicNumDimY - (tailCoreLoopTimes - 1) * tilingParam.maxBasicNumUbDimY
        : 0;

    // Calculate front core parameters
    int64_t frontCoreNum = basicPerCol % tilingParam.usedCoreNum;
    int64_t frontCoreBasicNumDimY = tailCoreBasicNumDimY + 1;
    int64_t frontCoreLoopTimes = Ops::Base::CeilDiv(frontCoreBasicNumDimY, tilingParam.maxBasicNumUbDimY);
    int64_t frontCoreLastLoopBasicNum = (frontCoreLoopTimes > 0)
        ? frontCoreBasicNumDimY - (frontCoreLoopTimes - 1) * tilingParam.maxBasicNumUbDimY : 0;

    // Store inter-core split parameters
    tilingParam.frontCoreNum = frontCoreNum;
    tilingParam.frontCoreBasicNumDimY = frontCoreBasicNumDimY;
    tilingParam.frontCoreLoopTimes = frontCoreLoopTimes;
    tilingParam.frontCoreLastLoopBasicNum = frontCoreLastLoopBasicNum;
    tilingParam.tailCoreBasicNumDimY = tailCoreBasicNumDimY;
    tilingParam.tailCoreLoopTimes = tailCoreLoopTimes;
    tilingParam.tailCoreLastLoopBasicNum = tailCoreLastLoopBasicNum;

    OP_LOGI(context->GetNodeName(),
            "inter-core split: basicPerCol=%ld, usedCoreNum=%ld, "
            "frontCoreNum=%ld, frontCoreBasicNumDimY=%ld, frontCoreLoopTimes=%ld, frontCoreLastLoopBasicNum=%ld, "
            "tailCoreNum=%ld, tailCoreBasicNumDimY=%ld, tailCoreLoopTimes=%ld, tailCoreLastLoopBasicNum=%ld",
            basicPerCol, tilingParam.usedCoreNum,
            frontCoreNum, frontCoreBasicNumDimY, frontCoreLoopTimes, frontCoreLastLoopBasicNum,
            tilingParam.usedCoreNum - frontCoreNum, tailCoreBasicNumDimY, tailCoreLoopTimes, tailCoreLastLoopBasicNum);

    return ge::GRAPH_SUCCESS;
}

// ============== Main Tiling Function ==============

ge::graphStatus Tiling4SwigluMxQuant(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4SwigluMxQuant running begin.");

    SwigluMxQuantTilingParam tilingParam;

    // Check data types
    OP_CHECK_IF(
        CheckDtype(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "The data type check failed."),
        return ge::GRAPH_FAILED);

    // Detect group_index existence and type (optional input)
    // group_index is at input index 1 (0=x, 1=group_index)
    constexpr int64_t INPUT_GROUP_INDEX = 1;
    auto groupIndexDesc = context->GetOptionalInputDesc(INPUT_GROUP_INDEX);
    if (groupIndexDesc != nullptr) {
        // group_index exists
        auto groupIndexDtype = groupIndexDesc->GetDataType();
        if (groupIndexDtype == ge::DT_INT32) {
            tilingParam.groupIndexType = 1;  // int32
            OP_LOGI(context->GetNodeName(), "group_index exists with type int32");
        } else if (groupIndexDtype == ge::DT_INT64) {
            tilingParam.groupIndexType = 2;  // int64
            OP_LOGI(context->GetNodeName(), "group_index exists with type int64");
        } else {
            OP_LOGE(context->GetNodeName(), "group_index has unsupported dtype %d",
                    static_cast<int>(groupIndexDtype));
            return ge::GRAPH_FAILED;
        }
    } else {
        // group_index does not exist
        tilingParam.groupIndexType = 0;
        OP_LOGI(context->GetNodeName(), "group_index does not exist (optional input)");
    }

    // Get attributes
    OP_CHECK_IF(
        GetAttr(context, tilingParam) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Failed to get attributes."),
        return ge::GRAPH_FAILED);

    // Get input shape
    auto x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    OP_LOGI(context->GetNodeName(), "Input x shape is %s", Shape2String(x_shape->GetStorageShape()).c_str());

    // For current implementation: only support dim=-1 and axis=-1
    // Assume input shape is [batch, seq_len, hidden_dim * 2]
    int64_t dim_num = static_cast<int64_t>(x_shape->GetStorageShape().GetDimNum());

    // Extract dimensions for tiling
    // inputDimY: -2 axis dimension (seq_len if 3D)
    // inputDimX: -1 axis dimension (hidden_dim * 2 if 3D)
    // outputDimX: -1 axis dimension after SwiGLU (hidden_dim if 3D)

    if (dim_num >= 2) {
        tilingParam.inputDimY = x_shape->GetStorageShape().GetDim(dim_num - 2);
    } else {
        tilingParam.inputDimY = 1;
    }

    tilingParam.inputDimX = x_shape->GetStorageShape().GetDim(dim_num - 1);
    tilingParam.outputDimX = tilingParam.inputDimX / 2;  // After SwiGLU split

    OP_LOGI(context->GetNodeName(), "inputDimX=%ld, inputDimY=%ld, outputDimX=%ld",
            tilingParam.inputDimX, tilingParam.inputDimY, tilingParam.outputDimX);

    // Check shape
    OP_CHECK_IF(
        CheckShape(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "The shape check failed."),
        return ge::GRAPH_FAILED);

    // Check constraints
    OP_CHECK_IF(
        (tilingParam.activateDim != -1),
        OP_LOGE(context->GetNodeName(), "Only activate_dim=-1 is supported currently."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (tilingParam.axis != -1),
        OP_LOGE(context->GetNodeName(), "Only axis=-1 is supported currently."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (tilingParam.blockSize != 32),
        OP_LOGE(context->GetNodeName(), "Only blockSize=32 is supported currently."),
        return ge::GRAPH_FAILED);

    // Get platform info
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int64_t totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (totalCoreNum <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get core num."),
        return ge::GRAPH_FAILED);

    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    tilingParam.ubSize = static_cast<int64_t>(ubSize);

    OP_CHECK_IF(
        (tilingParam.ubSize <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get ub size."),
        return ge::GRAPH_FAILED);

    // Set tiling params
    OP_CHECK_IF(
        SetTilingParams(context, tilingParam) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "Failed to set tiling params."),
        return ge::GRAPH_FAILED);

    // Set tiling key
    SetTilingKey(tilingParam);
    OP_LOGI(context->GetNodeName(), "TilingKey: %ld (groupIndexType=%ld, activateDim=%ld, axis=%ld)",
            tilingParam.tilingKey, tilingParam.groupIndexType,
            tilingParam.activateDim, tilingParam.axis);

    // Create and set tiling data
    SwigluMxQuantTilingData tilingData;
    OP_CHECK_IF(
        (memset_s(&tilingData, sizeof(SwigluMxQuantTilingData), 0, sizeof(SwigluMxQuantTilingData)) != EOK),
        OP_LOGE(context->GetNodeName(), "memset tilingdata failed"),
        return ge::GRAPH_FAILED);
    //SetTilingData(tilingParam, tilingData);

    // Save tiling data
   // OP_CHECK_IF(
     //   SwigluMxQuantSetTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
       // OP_LOGE(context->GetNodeName(), "Failed to set tiling data."),
       // return ge::GRAPH_FAILED);

    // Set tiling key to kernel
    context->SetTilingKey(tilingParam.tilingKey);
    context_->SetBlockDim(64);
    OP_LOGI(context->GetNodeName(), "TilingKey set to %ld", tilingParam.tilingKey);

    // Set workspace
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    size_t work = static_cast<size_t>(16 * 1024 * 1024);
    workspaces[0] = work;

   // PrintTilingData(context, tilingData);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4SwigluMxQuant(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepare4SwigluMxQuant entering.");
    return ge::GRAPH_SUCCESS;
}

// Register tiling interface of the SwigluMxQuant op.
IMPL_OP_OPTILING(SwigluMxQuant)
    .Tiling(Tiling4SwigluMxQuant)
    .TilingParse<SwigluMxQuantCompileInfo>(TilingPrepare4SwigluMxQuant);

} // namespace optiling
