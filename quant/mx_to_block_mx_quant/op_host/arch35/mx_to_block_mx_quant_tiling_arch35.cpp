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
 * \file mx_to_block_mx_quant_tiling_arch35.cpp
 * \brief Tiling implementation for MxToBlockMxQuant operator.
 */

#include "mx_to_block_mx_quant_tiling_arch35.h"
#include "quant/mx_to_block_mx_quant/op_kernel/arch35/mx_to_block_mx_quant_tilingdata.h"
#include "quant/mx_to_block_mx_quant/op_kernel/arch35/mx_to_block_mx_quant_struct.h"
#include <cmath>
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

using namespace std;
using namespace ge;
using namespace Ops::Base;
using namespace MxToBlockMxQuantOp;

namespace optiling {

constexpr int64_t INDEX_ATTR_DST_TYPE = 0;
constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t MAX_DIM_NUM = 3;
constexpr int64_t MIN_DIM_NUM = 2;
constexpr int64_t SPLIT_M = 64;
constexpr int64_t SPLIT_N = 512;
constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DST_TYPE_FP8_E5M2 = 35;
constexpr int64_t DST_TYPE_FP8_E4M3FN = 36;
constexpr int64_t MXSCALE_NUM_ALIGN32 = 32;
constexpr int64_t SIZEOF_FP4 = 0.5;
constexpr int64_t SIZEOF_FP8 = 1;
constexpr int64_t SIZEOF_SCALE = 1;
constexpr int64_t SIZEOF_UINT8 = 1;
constexpr int64_t SCALE_TMP_SIZE = 256;
constexpr int64_t DIM_OFFSET_3 = 3;

const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2};
const std::set<ge::DataType> MXSCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN};
const std::set<ge::DataType> SCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};
const std::set<int64_t> DST_TYPE_SUPPORT_SET = {DST_TYPE_FP8_E5M2, DST_TYPE_FP8_E4M3FN};

inline static ge::graphStatus MxToBlockMxQuantSetTilingData(gert::TilingContext* context, MxToBlockMxQuantTilingData& tilingData)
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

static ge::graphStatus CheckDtype(const gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "CheckDtype begin.");
    auto inputXPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputXPtr);
    OP_CHECK_IF(INPUT_SUPPORT_DTYPE_SET.count(inputXPtr->GetDataType()) == 0,
        OP_LOGE(context->GetNodeName(), "Input x dtype not supported."), return ge::GRAPH_FAILED);

    auto inputMxscalePtr = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputMxscalePtr);
    OP_CHECK_IF(MXSCALE_SUPPORT_DTYPE_SET.count(inputMxscalePtr->GetDataType()) == 0,
        OP_LOGE(context->GetNodeName(), "Input mxscale dtype not supported."), return ge::GRAPH_FAILED);

    auto outputYPtr = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputYPtr);
    OP_CHECK_IF(Y_SUPPORT_DTYPE_SET.count(outputYPtr->GetDataType()) == 0,
        OP_LOGE(context->GetNodeName(), "Output y dtype not supported."), return ge::GRAPH_FAILED);

    auto outputScale1Ptr = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputScale1Ptr);
    OP_CHECK_IF(SCALE_SUPPORT_DTYPE_SET.count(outputScale1Ptr->GetDataType()) == 0,
        OP_LOGE(context->GetNodeName(), "Output scale1 dtype not supported."), return ge::GRAPH_FAILED);

    auto outputScale2Ptr = context->GetOutputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputScale2Ptr);
    OP_CHECK_IF(SCALE_SUPPORT_DTYPE_SET.count(outputScale2Ptr->GetDataType()) == 0,
        OP_LOGE(context->GetNodeName(), "Output scale2 dtype not supported."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetAttr(const gert::TilingContext* context, MxToBlockMxQuantTilingParam& tilingParam)
{
    OP_LOGD(context->GetNodeName(), "GetAttr begin.");
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto* attrDstType = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_DST_TYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrDstType);
    tilingParam.dstType = static_cast<int64_t>(*attrDstType);

    OP_CHECK_IF(DST_TYPE_SUPPORT_SET.count(tilingParam.dstType) == 0,
        OP_LOGE(context->GetNodeName(),
            "dst_type[%ld] only support 35(FLOAT8_E5M2)/36(FLOAT8_E4M3FN).", tilingParam.dstType),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}


static ge::graphStatus CheckShape(const gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "CheckShape begin.");
    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();

    OP_CHECK_IF(xShape.GetDimNum() < MIN_DIM_NUM || xShape.GetDimNum() > MAX_DIM_NUM,
        OP_LOGE(context->GetNodeName(), "Input x rank[%zu] should be in [2, 3].", xShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    if (xShape.GetDim(xShape.GetDimNum() - 1) % DIGIT_TWO != 0) {
        OP_LOGE(context->GetNodeName(), "The last dimension must be even.");
        return ge::GRAPH_FAILED;
    }

    int64_t secondLastDim = xShape.GetDim(xShape.GetDimNum() - DIGIT_TWO);
    OP_CHECK_IF(secondLastDim % BLOCK_SIZE != 0,
        OP_LOGE(context->GetNodeName(), "The -2 dim[%ld] must be multiple of 32.", secondLastDim),
        return ge::GRAPH_FAILED);

    // mxscale shape check
    auto mxScaleShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxScaleShapePtr);
    auto mxScaleShape = mxScaleShapePtr->GetStorageShape();

    auto expectedMxScaleShape = xShape;
    int64_t mxScaleAxisDim =
        (Ops::Base::CeilDiv(xShape.GetDim(xShape.GetDimNum() - 1), BLOCK_SIZE) + DIGIT_ONE) / DIGIT_TWO;
    expectedMxScaleShape.SetDim(xShape.GetDimNum() - 1, mxScaleAxisDim);
    expectedMxScaleShape.AppendDim(DIGIT_TWO);
    OP_CHECK_IF(expectedMxScaleShape != mxScaleShape,
        OP_LOGE(context->GetNodeName(), "Input mxscale shape %s incorrect, expected %s.",
            Shape2String(mxScaleShape).c_str(), Shape2String(expectedMxScaleShape).c_str()),
        return ge::GRAPH_FAILED);

    // y shape == x shape
    auto yShapePtr = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShapePtr);
    OP_CHECK_IF(yShapePtr->GetStorageShape() != xShape,
        OP_LOGE(context->GetNodeName(), "Output y shape must be same with input x shape."),
        return ge::GRAPH_FAILED);

    // scale1: rank=rank(x)+1, [-3]=Ceil(x[-2],32), [-2]=mxscale[-2]*32, [-1]=2
    auto scale1ShapePtr = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale1ShapePtr);
    auto scale1Shape = scale1ShapePtr->GetStorageShape();
    OP_CHECK_IF(scale1Shape.GetDimNum() != xShape.GetDimNum() + 1,
        OP_LOGE(context->GetNodeName(), "Output scale1 rank incorrect."), return ge::GRAPH_FAILED);
    int64_t expectedScale1Dim3 = Ops::Base::CeilDiv(secondLastDim, BLOCK_SIZE);
    int64_t expectedScale1Dim2 = mxScaleShape.GetDim(mxScaleShape.GetDimNum() - DIGIT_TWO) * BLOCK_SIZE;
    OP_CHECK_IF(
        scale1Shape.GetDim(scale1Shape.GetDimNum() - DIM_OFFSET_3) != expectedScale1Dim3 ||
            scale1Shape.GetDim(scale1Shape.GetDimNum() - DIGIT_TWO) != expectedScale1Dim2 ||
            scale1Shape.GetDim(scale1Shape.GetDimNum() - 1) != DIGIT_TWO,
        OP_LOGE(context->GetNodeName(), "Output scale1 shape %s incorrect.", Shape2String(scale1Shape).c_str()),
        return ge::GRAPH_FAILED);

    // scale2: rank=rank(x)+1, [-3]=((Ceil(x[-1],32)+1)/2)*2*32, [-2]=mxscale[-2], [-1]=2
    auto scale2ShapePtr = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale2ShapePtr);
    auto scale2Shape = scale2ShapePtr->GetStorageShape();
    OP_CHECK_IF(scale2Shape.GetDimNum() != xShape.GetDimNum() + 1,
        OP_LOGE(context->GetNodeName(), "Output scale2 rank incorrect."), return ge::GRAPH_FAILED);
    int64_t expectedScale2Dim3 =
        ((Ops::Base::CeilDiv(xShape.GetDim(xShape.GetDimNum() - 1), BLOCK_SIZE) + DIGIT_ONE) / DIGIT_TWO)
            * DIGIT_TWO * BLOCK_SIZE;
    int64_t expectedScale2Dim2 = mxScaleShape.GetDim(mxScaleShape.GetDimNum() - DIGIT_TWO);
    OP_CHECK_IF(
        scale2Shape.GetDim(scale2Shape.GetDimNum() - DIM_OFFSET_3) != expectedScale2Dim3 ||
            scale2Shape.GetDim(scale2Shape.GetDimNum() - DIGIT_TWO) != expectedScale2Dim2 ||
            scale2Shape.GetDim(scale2Shape.GetDimNum() - 1) != DIGIT_TWO,
        OP_LOGE(context->GetNodeName(), "Output scale2 shape %s incorrect.", Shape2String(scale2Shape).c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatInfo(const gert::TilingContext* context, MxToBlockMxQuantTilingParam& tilingParam)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    tilingParam.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(tilingParam.totalCoreNum <= 0,
        OP_LOGE(context->GetNodeName(), "Failed to get core num."), return ge::GRAPH_FAILED);

    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    tilingParam.ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF(tilingParam.ubSize <= 0,
        OP_LOGE(context->GetNodeName(), "Failed to get ub size."), return ge::GRAPH_FAILED);

    tilingParam.vfLen = Ops::Base::GetVRegSize(context);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MxToBlockMxQuantTiling::SetTilingParams()
{
    tilingData_.ubSize = tilingParam_.ubSize;
    tilingData_.dstType = tilingParam_.dstType;
    tilingData_.totalCoreNum = tilingParam_.totalCoreNum;
    tilingData_.usedCoreNum = tilingParam_.usedCoreNum;
    tilingData_.rowTileNum = tilingParam_.rowTileNum;
    tilingData_.colTileNum = tilingParam_.colTileNum;
    tilingData_.rowNum = tilingParam_.rowNum;
    tilingData_.colNum = tilingParam_.colNum;
    tilingData_.colNormalBlockNum = tilingParam_.colNormalBlockNum;
    tilingData_.colTailLen = tilingParam_.colTailLen;
    tilingData_.rowNormalBlockNum = tilingParam_.rowNormalBlockNum;
    tilingData_.rowTailLen = tilingParam_.rowTailLen;
    tilingData_.maxUbBlockNum = tilingParam_.maxUbBlockNum;

     uint64_t tilingDataSize = sizeof(tilingData_);
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    auto rawTilingData = context_->GetRawTilingData();
    errno_t ret = memcpy_s(
        rawTilingData->GetData(), rawTilingData->GetCapacity(), reinterpret_cast<void*>(&tilingData_), tilingDataSize);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret = %d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);

    return ge::GRAPH_SUCCESS;
}

void MxToBlockMxQuantTiling::PrintTilingData()
{
    OP_LOGI(context_->GetNodeName(),
        "tilingData is ubSize:%ld, dstType:%ld, totalCoreNum:%ld, usedCoreNum:%ld, rowTileNum:%ld, colTileNum:%ld, "
        "rowNum:%ld, colNum:%ld, colNormalBlockNum:%ld, colTailLen:%ld, rowNormalBlockNum:%ld, rowTailLen:%ld, maxUbBlockNum:%ld.",
        tilingData_.ubSize, tilingData_.dstType, tilingData_.totalCoreNum, tilingData_.usedCoreNum, tilingData_.rowTileNum, tilingData_.colTileNum,
        tilingData_.rowNum, tilingData_.colNum, tilingData_.colNormalBlockNum, tilingData_.colTailLen, tilingData_.rowNormalBlockNum, tilingData_.rowTailLen,
        tilingData_.maxUbBlockNum);
}

std::set<int64_t> MxToBlockMxQuantTiling::FindSplitCombo(int64_t usedCoreNum) const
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

ge::graphStatus MxToBlockMxQuantTiling::AutoTiling()
{
    tilingParam_.usedCoreNum =
        std::min(tilingParam_.totalCoreNum, tilingParam_.rowBlockLoopNum * tilingParam_.colBlockLoopNum);
    tilingParam_.usedCoreNum = tilingParam_.usedCoreNum == 0 ? 1 : tilingParam_.usedCoreNum;

    std::set<int64_t> cutSet = FindSplitCombo(tilingParam_.usedCoreNum);
    std::vector<std::vector<int64_t>> allTiling;

    for (int64_t m : cutSet) {
        if (m > tilingParam_.rowBlockLoopNum) {
            break;
        }
        int64_t n = tilingParam_.usedCoreNum / m;
        n = n < 1 ? 1 : n;
        if (n > tilingParam_.colBlockLoopNum) {
            continue;
        }

        int64_t rowNormalBlockNum = Ops::Base::CeilDiv(tilingParam_.rowBlockLoopNum, m);
        int64_t colNormalBlockNum = Ops::Base::CeilDiv(tilingParam_.colBlockLoopNum, n);
        int64_t delta = rowNormalBlockNum * colNormalBlockNum;
        if (m * n == tilingParam_.usedCoreNum) {
            if (tilingParam_.rowBlockLoopNum % m == 0 && tilingParam_.colBlockLoopNum % n == 0) {
                delta = 0;
            } else if (tilingParam_.rowBlockLoopNum % m == 0) {
                delta = delta - rowNormalBlockNum * (tilingParam_.colBlockLoopNum % colNormalBlockNum);
            } else if (tilingParam_.colBlockLoopNum % n == 0) {
                delta = delta - (tilingParam_.rowBlockLoopNum % rowNormalBlockNum) * colNormalBlockNum;
            } else {
                delta = delta - (tilingParam_.rowBlockLoopNum % rowNormalBlockNum) *
                                    (tilingParam_.colBlockLoopNum % colNormalBlockNum);
            }
        }

        allTiling.push_back({m, n, m * n, delta});
    }

    if (allTiling.empty()) {
        OP_LOGE(context_->GetNodeName(), "Failed to find valid tiling split combination.");
        return ge::GRAPH_FAILED;
    }

    std::sort(allTiling.begin(), allTiling.end(), [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
        constexpr int FirstIndex = 1;
        constexpr int DeltaIndex = 3;
        return std::make_pair(a[DeltaIndex], a[FirstIndex]) < std::make_pair(b[DeltaIndex], b[FirstIndex]);
    });

    tilingParam_.rowTileNum = allTiling[0][0];
    tilingParam_.colTileNum = allTiling[0][1];

    return ge::GRAPH_SUCCESS;
}

void MxToBlockMxQuantTiling::CalcAxisSize(const gert::Shape& xShape)
{
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        tilingParam_.rowNum *= xShape.GetDim(i);
    }
    tilingParam_.colNum = xShape.GetDim(xShape.GetDimNum() - 1);
}

int64_t MxToBlockMxQuantTiling::CalcBytesPerBlock() const
{
    // Db * maxUbBlockNum * (splitM*splitN*(sizeof(X)+sizeof(Y)) + splitM*mxscaleNumAlign32*sizeof(scale)
    //   + Ceil(splitM,32)*splitN*sizeof(scale1) + splitM*mxscaleNumAlign32*sizeof(scale2))
    //   + 256*sizeof(uint8_t) <= ubSize
    // Returns bytes per one UB block (without Db and maxUbBlockNum factor).
    int64_t bytesPerBlock =
        (SPLIT_M * SPLIT_N * (SIZEOF_FP4 + SIZEOF_FP8) +
        SPLIT_M * MXSCALE_NUM_ALIGN32 * SIZEOF_SCALE +
        Ops::Base::CeilDiv(SPLIT_M, BLOCK_SIZE) * SPLIT_N * SIZEOF_SCALE +
        SPLIT_M * MXSCALE_NUM_ALIGN32 * SIZEOF_SCALE) * DB_BUFFER +
        SCALE_TMP_SIZE * SIZEOF_UINT8;
    return bytesPerBlock;
}

void MxToBlockMxQuantTiling::CalcTilingKey()
{
    // rowMode: 0 = row dimension is multiple of 64 (aligned), 1 = not aligned (has tail rows)
    uint64_t rowMode = (tilingParam_.rowNum % SPLIT_M == 0) ? TPL_ROW_ALIGNED : TPL_ROW_NOT_ALIGNED;
    int64_t tilingKey = GET_TPL_TILING_KEY(rowMode);
    context_->SetTilingKey(tilingKey);
}

ge::graphStatus MxToBlockMxQuantTiling::DoTiling()
{
    OP_LOGD(context_->GetNodeName(), "MxToBlockMxQuantTiling DoTiling entering.");

    auto xShapePtr = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    CalcAxisSize(xShape);

    tilingParam_.rowBlockLoopNum = Ops::Base::CeilDiv(tilingParam_.rowNum, SPLIT_M);
    tilingParam_.colBlockLoopNum = Ops::Base::CeilDiv(tilingParam_.colNum, SPLIT_N);

    OP_CHECK_IF(
        AutoTiling() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "The auto tiling failed."), return ge::GRAPH_FAILED);

    tilingParam_.rowNormalBlockNum = Ops::Base::CeilDiv(tilingParam_.rowBlockLoopNum, tilingParam_.rowTileNum);
    tilingParam_.colNormalBlockNum = Ops::Base::CeilDiv(tilingParam_.colBlockLoopNum, tilingParam_.colTileNum);
    tilingParam_.rowTileNum = Ops::Base::CeilDiv(tilingParam_.rowBlockLoopNum, tilingParam_.rowNormalBlockNum);
    tilingParam_.colTileNum = Ops::Base::CeilDiv(tilingParam_.colBlockLoopNum, tilingParam_.colNormalBlockNum);
    tilingParam_.usedCoreNum = tilingParam_.rowTileNum * tilingParam_.colTileNum;
    tilingParam_.rowTailLen =
        tilingParam_.rowNum - (tilingParam_.rowNormalBlockNum * SPLIT_M * (tilingParam_.rowTileNum - DIGIT_ONE));
    tilingParam_.colTailLen =
        tilingParam_.colNum - (tilingParam_.colNormalBlockNum * SPLIT_N * (tilingParam_.colTileNum - DIGIT_ONE));

    int64_t bytesPerBlock = CalcBytesPerBlock();
    tilingParam_.maxUbBlockNum = tilingParam_.ubSize / bytesPerBlock;
    if (tilingParam_.maxUbBlockNum < 1) {
        tilingParam_.maxUbBlockNum = 1;
    }

    CalcTilingKey();

    OP_CHECK_IF(
        SetTilingParams() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_, "MxToBlockMxQuantTiling set tiling data failed."), return ge::GRAPH_FAILED);

    context_->SetBlockDim(tilingData_.usedCoreNum);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = 0;

    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4MxToBlockMxQuant(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4MxToBlockMxQuant begin.");

    OP_CHECK_IF(CheckDtype(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "CheckDtype failed."), return ge::GRAPH_FAILED);

    MxToBlockMxQuantTilingParam tilingParam;
    OP_CHECK_IF(GetAttr(context, tilingParam) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "GetAttr failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckShape(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "CheckShape failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetPlatInfo(context, tilingParam) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "GetPlatInfo failed."), return ge::GRAPH_FAILED);

    MxToBlockMxQuantTiling tiling(context, tilingParam);
    OP_CHECK_IF(tiling.DoTiling() != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "DoTiling failed."), return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "Tiling4MxToBlockMxQuant end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4MxToBlockMxQuant(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepare4MxToBlockMxQuant entering.");
    return ge::GRAPH_SUCCESS;
}

// Register tiling interface of the AntiMxQuant op.
IMPL_OP_OPTILING(MxToBlockMxQuant)
    .Tiling(Tiling4MxToBlockMxQuant)
    .TilingParse<MxToBlockMxQuantCompileInfo>(TilingPrepare4MxToBlockMxQuant);

} // namespace optiling