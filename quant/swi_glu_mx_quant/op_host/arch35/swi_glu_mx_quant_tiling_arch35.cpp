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
 * \file swi_glu_mx_quant_tiling_arch35.cpp
 * \brief Tiling implementation for SwiGLU + MX quantization
 */

#include "swi_glu_mx_quant_tiling_arch35.h"
#include <cmath>
#include "platform/platform_info.h"
#include "util/math_util.h"

using namespace std;
using namespace ge;
using namespace AscendC;

namespace optiling {
constexpr int64_t INDEX_ATTR_ACTIVATE_DIM = 0;
constexpr int64_t INDEX_ATTR_AXIS = 1;
constexpr int64_t INDEX_ATTR_ROUND_MODE = 2;
constexpr int64_t INDEX_ATTR_DST_TYPE = 3;
constexpr int64_t INDEX_ATTR_BLOCK_SIZE = 4;
constexpr int64_t INDEX_ATTR_SCALE_ALG = 5;
constexpr int64_t BYTES_OF_INT64 = 8;
constexpr int64_t BYTES_OF_FP16 = 2;
constexpr int64_t BYTES_OF_HALF = 2;  // FP16
constexpr int64_t BYTES_OF_FP32 = 4;
constexpr int64_t BYTES_OF_FP8 = 1;
constexpr int64_t RESERVED_UB_SIZE = 32 * 1024;  // Reserved UB space
constexpr int64_t BASIC_X = 256;  // Basic block size in -1 axis
constexpr int64_t BASIC_Y = 1;    // Basic block size in -2 axis
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t TILING_KEY_BASE = 100;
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

inline static ge::graphStatus SwiGluMxQuantSetTilingData(
    gert::TilingContext* context, SwiGluMxQuantTilingData& tilingData)
{
    if (tilingData.GetDataSize() > context->GetRawTilingData()->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

inline static void PrintTilingData(const gert::TilingContext* context, SwiGluMxQuantTilingData& tilingData)
{
    OP_LOGI(
        context->GetNodeName(),
        "tilingData is totalCoreNum:%ld, usedCoreNum:%ld, inputDimX:%ld, inputDimY:%ld, outputDimX:%ld, "
        "basicX:%ld, basicY:%ld, maxBasicNumUbDimX:%ld, maxBasicNumUbDimY:%ld, ubLoopPerRow:%ld, ubTailPerRow:%ld, "
        "frontCoreBasicNumDimY:%ld, frontCoreLoopTimes:%ld, frontCoreLastLoopBasicNum:%ld, "
        "tailCoreBasicNumDimY:%ld, tailCoreLoopTimes:%ld, tailCoreLastLoopBasicNum:%ld, "
        "dstType:%ld, roundMode:%ld, blockSize:%ld, scaleAlg:%ld, tilingKey:%lu",
        tilingData.get_totalCoreNum(), tilingData.get_usedCoreNum(),
        tilingData.get_inputDimX(), tilingData.get_inputDimY(), tilingData.get_outputDimX(),
        tilingData.get_basicX(), tilingData.get_basicY(),
        tilingData.get_maxBasicNumUbDimX(), tilingData.get_maxBasicNumUbDimY(),
        tilingData.get_ubLoopPerRow(), tilingData.get_ubTailPerRow(),
        tilingData.get_frontCoreBasicNumDimY(), tilingData.get_frontCoreLoopTimes(),
        tilingData.get_frontCoreLastLoopBasicNum(),
        tilingData.get_tailCoreBasicNumDimY(), tilingData.get_tailCoreLoopTimes(),
        tilingData.get_tailCoreLastLoopBasicNum(),
        tilingData.get_dstType(), tilingData.get_roundMode(),
        tilingData.get_blockSize(), tilingData.get_scaleAlg(),
        tilingData.get_tilingKey());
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

static ge::graphStatus GetAttr(const gert::TilingContext* context, SwiGluMxQuantTilingParam& tilingParam)
{
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto* attrActivateDim = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_ACTIVATE_DIM);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrActivateDim);
    tilingParam.activateDim = static_cast<int64_t>(*attrActivateDim);
    OP_LOGD(context->GetNodeName(), "The attr activate_dim is %ld", tilingParam.activateDim);

    auto* attrAxis = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_AXIS);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrAxis);
    tilingParam.axis = static_cast<int64_t>(*attrAxis);
    OP_LOGD(context->GetNodeName(), "The attr axis is %ld", tilingParam.axis);

    auto* attrRoundMode = attrs->GetAttrPointer<std::string>(INDEX_ATTR_ROUND_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrRoundMode);
    auto roundMode = static_cast<RoundModeList>(GetRoundMode(*attrRoundMode));
    tilingParam.roundMode = static_cast<int64_t>(roundMode);
    OP_LOGD(context->GetNodeName(), "The attr round_mode is %s, roundMode is %ld",
            attrRoundMode->c_str(), tilingParam.roundMode);

    auto* attrDstType = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_DST_TYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrDstType);
    tilingParam.dstType = static_cast<int64_t>(*attrDstType);
    OP_LOGD(context->GetNodeName(), "The attr dst_type is %ld", tilingParam.dstType);

    auto* attrBlockSize = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_BLOCK_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrBlockSize);
    tilingParam.blockSize = static_cast<int64_t>(*attrBlockSize);
    OP_LOGD(context->GetNodeName(), "The attr blockSize is %ld", tilingParam.blockSize);

    auto* attrScaleAlg = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_SCALE_ALG);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrScaleAlg);
    tilingParam.scaleAlg = static_cast<int64_t>(*attrScaleAlg);
    OP_LOGD(context->GetNodeName(), "The attr scale_alg is %ld", tilingParam.scaleAlg);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwiGluMxQuantTiling::GetShapeAttrsInfo()
{
    // Get input shape
    auto x_shape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, x_shape);
    OP_LOGI(context_->GetNodeName(), "Input x shape is %s", Shape2String(*x_shape).c_str());

    // For current implementation: only support dim=-1 and axis=-1
    // Assume input shape is [batch, seq_len, hidden_dim * 2]
    int64_t dim_num = static_cast<int64_t>(x_shape->GetDimNum());

    if (dim_num < 1) {
        OP_LOGE(context_->GetNodeName(), "Input dimension must be at least 1, but got %ld.", dim_num);
        return ge::GRAPH_FAILED;
    }

    // Extract dimensions for tiling
    // inputDimY: -2 axis dimension (seq_len if 3D)
    // inputDimX: -1 axis dimension (hidden_dim * 2 if 3D)
    // outputDimX: -1 axis dimension after SwiGLU (hidden_dim if 3D)

    if (dim_num >= 2) {
        tilingParams.inputDimY = x_shape->GetDim(dim_num - 2);
    } else {
        tilingParams.inputDimY = 1;
    }

    tilingParams.inputDimX = x_shape->GetDim(dim_num - 1);
    tilingParams.outputDimX = tilingParams.inputDimX / 2;  // After SwiGLU split

    OP_LOGI(context_->GetNodeName(), "inputDimX=%ld, inputDimY=%ld, outputDimX=%ld",
            tilingParams.inputDimX, tilingParams.inputDimY, tilingParams.outputDimX);

    return GetAttr(context_, tilingParams);
}

ge::graphStatus SwiGluMxQuantTiling::GetPlatformInfo()
{
    auto socVersion = context_->GetSocInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, socVersion);

    auto aiCoreNum = socVersion->GetAiCoreNum();
    tilingParams.totalCoreNum = aiCoreNum;
    OP_LOGI(context_->GetNodeName(), "totalCoreNum=%ld", tilingParams.totalCoreNum);

    auto ubSize = socVersion->GetUbSize();
    tilingParams.ubSize = ubSize;
    OP_LOGI(context_->GetNodeName(), "ubSize=%ld", tilingParams.ubSize);

    return ge::GRAPH_SUCCESS;
}

bool SwiGluMxQuantTiling::IsCapable()
{
    // Check data types
    auto x_dtype = context_->GetInputDataType(0);
    if (INPUT_SUPPORT_DTYPE_SET.find(x_dtype) == INPUT_SUPPORT_DTYPE_SET.end()) {
        OP_LOGE(context_->GetNodeName(), "Input x dtype %d is not supported.", static_cast<int>(x_dtype));
        return false;
    }

    auto y_dtype = context_->GetOutputDataType(0);
    if (Y_SUPPORT_DTYPE_SET.find(y_dtype) == Y_SUPPORT_DTYPE_SET.end()) {
        OP_LOGE(context_->GetNodeName(), "Output y dtype %d is not supported.", static_cast<int>(y_dtype));
        return false;
    }

    auto scale_dtype = context_->GetOutputDataType(1);
    if (SCALE_SUPPORT_DTYPE_SET.find(scale_dtype) == SCALE_SUPPORT_DTYPE_SET.end()) {
        OP_LOGE(context_->GetNodeName(), "Output scale dtype %d is not supported.", static_cast<int>(scale_dtype));
        return false;
    }

    // Check constraints
    if (tilingParams.activateDim != -1) {
        OP_LOGE(context_->GetNodeName(), "Only activate_dim=-1 is supported currently.");
        return false;
    }

    if (tilingParams.axis != -1) {
        OP_LOGE(context_->GetNodeName(), "Only axis=-1 is supported currently.");
        return false;
    }

    if (tilingParams.blockSize != 32) {
        OP_LOGE(context_->GetNodeName(), "Only blockSize=32 is supported currently.");
        return false;
    }

    return true;
}

ge::graphStatus SwiGluMxQuantTiling::DoOpTiling()
{
    // Calculate basic block parameters
    tilingParams.basicX = BASIC_X;
    tilingParams.basicY = BASIC_Y;

    // Calculate available UB size
    int64_t availableUB = tilingParams.ubSize - RESERVED_UB_SIZE;

    // UB space calculation for single iteration (processing maxBasicNumUbDimY * maxBasicNumUbDimX basic blocks)
    // Each basic block: basicY * basicX output elements
    // Input: 2 * basicY * basicX FP16 elements (for SwiGLU)
    // Intermediate: basicY * basicX FP32 elements (SwiGLU output)
    // Output y: basicY * basicX FP8 elements
    // Output scale: basicY * basicX / blockSize FP32 elements
    // tmp buffer (fixed size)
    int64_t bytesPerIteration = 0;
    // tmp buffer (fixed overhead, independent of basic blocks)
    bytesPerIteration += 512 * BYTES_OF_INT64;  // group_reserve[512]
    bytesPerIteration += 8 * BYTES_OF_HALF;     // reciprocal_scale[8] (FP16)
    // Existing buffers (per basic block)
    bytesPerIteration += tilingParams.basicY * tilingParams.basicX * 2 * BYTES_OF_FP16;  // Input x
    bytesPerIteration += tilingParams.basicY * tilingParams.basicX * BYTES_OF_FP32;      // SwiGLU output
    bytesPerIteration += tilingParams.basicY * tilingParams.basicX * BYTES_OF_FP8;       // Output y
    bytesPerIteration += tilingParams.basicY * tilingParams.basicX / BLOCK_SIZE * BYTES_OF_FP32;  // Scale

    // Calculate how many basic blocks can fit in UB
    int64_t ubTotalBasicBlock = availableUB / bytesPerIteration;
    OP_LOGI(context_->GetNodeName(), "availableUB=%ld, bytesPerIteration=%ld, ubTotalBasicBlock=%ld",
            availableUB, bytesPerIteration, ubTotalBasicBlock);

    // Calculate basic blocks per row
    int64_t basicPerRow = Ops::Base::CeilDiv(tilingParams.outputDimX, tilingParams.basicX);

    if (ubTotalBasicBlock >= basicPerRow) {
        // Full-load scenario: entire row fits in UB
        tilingParams.maxBasicNumUbDimX = basicPerRow;
        tilingParams.maxBasicNumUbDimY = Ops::Base::FloorDiv(ubTotalBasicBlock, basicPerRow);
        tilingParams.ubLoopPerRow = 0;  // Not used in full-load
        tilingParams.ubTailPerRow = 0;  // Not used in full-load
        OP_LOGI(context_->GetNodeName(), "Full-load scenario: maxBasicNumUbDimX=%ld, maxBasicNumUbDimY=%ld",
                tilingParams.maxBasicNumUbDimX, tilingParams.maxBasicNumUbDimY);
    } else {
        // Non-full-load scenario: need multiple UB loops per row
        tilingParams.maxBasicNumUbDimX = ubTotalBasicBlock;
        tilingParams.maxBasicNumUbDimY = 1;
        tilingParams.ubLoopPerRow = Ops::Base::CeilDiv(basicPerRow, tilingParams.maxBasicNumUbDimX);
        tilingParams.ubTailPerRow = tilingParams.outputDimX -
            (tilingParams.ubLoopPerRow - 1) * tilingParams.maxBasicNumUbDimX * tilingParams.basicX;
        OP_LOGI(context_->GetNodeName(), "Non-full-load scenario: maxBasicNumUbDimX=%ld, ubLoopPerRow=%ld, ubTailPerRow=%ld",
                tilingParams.maxBasicNumUbDimX, tilingParams.ubLoopPerRow, tilingParams.ubTailPerRow);
    }

    // Calculate inter-core split strategy (B × S combined axis split)
    int64_t basicPerCol = Ops::Base::CeilDiv(tilingParams.inputDimY, tilingParams.basicY);

    // Calculate front core parameters
    int64_t frontCoreBasicNumDimY = Ops::Base::CeilDiv(basicPerCol, tilingParams.totalCoreNum);
    tilingParams.usedCoreNum = Ops::Base::CeilDiv(basicPerCol, frontCoreBasicNumDimY);
    int64_t frontCoreLoopTimes = Ops::Base::CeilDiv(frontCoreBasicNumDimY, tilingParams.maxBasicNumUbDimY);
    int64_t frontCoreLastLoopBasicNum = (frontCoreLoopTimes > 0)
        ? frontCoreBasicNumDimY - (frontCoreLoopTimes - 1) * tilingParams.maxBasicNumUbDimY
        : 0;

    // Calculate tail core parameters
    int64_t tailCoreBasicNumDimY = basicPerCol - (tilingParams.usedCoreNum - 1) * frontCoreBasicNumDimY;
    int64_t tailCoreLoopTimes = Ops::Base::CeilDiv(tailCoreBasicNumDimY, tilingParams.maxBasicNumUbDimY);
    int64_t tailCoreLastLoopBasicNum = (tailCoreLoopTimes > 0)
        ? tailCoreBasicNumDimY - (tailCoreLoopTimes - 1) * tilingParams.maxBasicNumUbDimY
        : 0;

    // Store inter-core split parameters
    tilingParams.frontCoreBasicNumDimY = frontCoreBasicNumDimY;
    tilingParams.frontCoreLoopTimes = frontCoreLoopTimes;
    tilingParams.frontCoreLastLoopBasicNum = frontCoreLastLoopBasicNum;
    tilingParams.tailCoreBasicNumDimY = tailCoreBasicNumDimY;
    tilingParams.tailCoreLoopTimes = tailCoreLoopTimes;
    tilingParams.tailCoreLastLoopBasicNum = tailCoreLastLoopBasicNum;

    OP_LOGI(context_->GetNodeName(),
            "inter-core split: basicPerCol=%ld, usedCoreNum=%ld, "
            "frontCoreBasicNumDimY=%ld, frontCoreLoopTimes=%ld, frontCoreLastLoopBasicNum=%ld, "
            "tailCoreBasicNumDimY=%ld, tailCoreLoopTimes=%ld, tailCoreLastLoopBasicNum=%ld",
            basicPerCol, tilingParams.usedCoreNum,
            frontCoreBasicNumDimY, frontCoreLoopTimes, frontCoreLastLoopBasicNum,
            tailCoreBasicNumDimY, tailCoreLoopTimes, tailCoreLastLoopBasicNum);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwiGluMxQuantTiling::DoLibApiTiling()
{
    // Not using atvoss, using Regbase
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwiGluMxQuantTiling::GetWorkspaceSize()
{
    context_->SetWorkspaceSize(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwiGluMxQuantTiling::PostTiling()
{
    // Set tiling data
    tilingData.set_totalCoreNum(tilingParams.totalCoreNum);
    tilingData.set_usedCoreNum(tilingParams.usedCoreNum);
    tilingData.set_inputDimX(tilingParams.inputDimX);
    tilingData.set_inputDimY(tilingParams.inputDimY);
    tilingData.set_outputDimX(tilingParams.outputDimX);
    tilingData.set_basicX(tilingParams.basicX);
    tilingData.set_basicY(tilingParams.basicY);
    tilingData.set_maxBasicNumUbDimX(tilingParams.maxBasicNumUbDimX);
    tilingData.set_maxBasicNumUbDimY(tilingParams.maxBasicNumUbDimY);
    tilingData.set_ubLoopPerRow(tilingParams.ubLoopPerRow);
    tilingData.set_ubTailPerRow(tilingParams.ubTailPerRow);

    // Set inter-core split parameters
    tilingData.set_frontCoreBasicNumDimY(tilingParams.frontCoreBasicNumDimY);
    tilingData.set_frontCoreLoopTimes(tilingParams.frontCoreLoopTimes);
    tilingData.set_frontCoreLastLoopBasicNum(tilingParams.frontCoreLastLoopBasicNum);
    tilingData.set_tailCoreBasicNumDimY(tilingParams.tailCoreBasicNumDimY);
    tilingData.set_tailCoreLoopTimes(tilingParams.tailCoreLoopTimes);
    tilingData.set_tailCoreLastLoopBasicNum(tilingParams.tailCoreLastLoopBasicNum);

    tilingData.set_activateLeft(0);  // Reserved
    tilingData.set_swiGluMode(0);    // Reserved
    tilingData.set_clampLimit(0);    // Reserved
    tilingData.set_gluAlpha(0);      // Reserved
    tilingData.set_gluBias(0);       // Reserved
    tilingData.set_dstType(tilingParams.dstType);
    tilingData.set_roundMode(tilingParams.roundMode);
    tilingData.set_blockSize(tilingParams.blockSize);
    tilingData.set_scaleAlg(tilingParams.scaleAlg);

    // Calculate TilingKey: 100 + activateDimIndex * 10 + axisIndex
    // activateDimIndex: 0 for -1, 1 for -2
    // axisIndex: 0 for -1, 1 for -2
    int64_t activateDimIndex = (tilingParams.activateDim == -1) ? 0 : 1;
    int64_t axisIndex = (tilingParams.axis == -1) ? 0 : 1;
    tilingParams.tilingKey = 100 + activateDimIndex * 10 + axisIndex;
    tilingData.set_tilingKey(tilingParams.tilingKey);

    auto ret = SwiGluMxQuantSetTilingData(context_, tilingData);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "Failed to set tiling data.");
        return ret;
    }

    PrintTilingData(context_, tilingData);

    return ge::GRAPH_SUCCESS;
}

uint64_t SwiGluMxQuantTiling::GetTilingKey() const
{
    return tilingParams.tilingKey;
}

// Register tiling class
REGISTER_TILING_IMPL_CLASS(SwiGluMxQuant, SwiGluMxQuantTiling)
    .TilingInterface(TilingInterface::TYPE_CREATOR);

} // namespace optiling
