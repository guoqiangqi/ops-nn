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
 * \file mx_to_block_mx_quant_tiling_arch35.cpp
 * \brief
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
constexpr int64_t SIZEOF_FP8 = 1;
constexpr int64_t SIZEOF_SCALE = 1;
constexpr int64_t SIZEOF_UINT8 = 1;
constexpr int64_t SCALE_OUT_TMP_SIZE = 256;
constexpr int64_t DIM_OFFSET_3 = 3;

const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2};
const std::set<ge::DataType> MXSCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E5M2, ge::DT_FLOAT8_E4M3FN};
const std::set<ge::DataType> SCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};
const std::set<int64_t> DST_TYPE_SUPPORT_SET = {DST_TYPE_FP8_E5M2, DST_TYPE_FP8_E4M3FN};

inline static ge::graphStatus MxToBlockMxQuantSetTilingData(gert::TilingContext* context,
    MxToBlockMxQuantTilingData& tilingData)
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

    auto outputYPtr = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputYPtr);
    auto yDtype = outputYPtr->GetDataType();

    OP_CHECK_IF(DST_TYPE_SUPPORT_SET.count(tilingParam.dstType) == 0,
        OP_LOGE(context->GetNodeName(),
            "dst_type[%ld] only support 35(FLOAT8_E5M2)/36(FLOAT8_E4M3FN).", tilingParam.dstType),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF((yDtype == ge::DT_FLOAT8_E5M2 && tilingParam.dstType != 35) ||
        (yDtype == ge::DT_FLOAT8_E4M3FN && tilingParam.dstType != 36),
        OP_LOGE(context->GetNodeName(),
            "y's data type[%s] and dst_type[%ld] is not corresponded, y's data type: "
            "FLOAT8_E5M2/FLOAT8_E4M3FN correspond to dst_type: 35/36, please check.",
            Ops::Base::ToString(static_cast<ge::DataType>(yDtype)).c_str(), tilingParam.dstType),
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

    // 放宽 -2 轴约束：原要求 secondLastDim % 64 == 0，现允许任意正整数。
    // 不对齐场景（M % 64 != 0）由 rowMode=1 (NOT_ALIGNED) 兜底切分模板处理。
    int64_t secondLastDim = xShape.GetDim(xShape.GetDimNum() - DIGIT_TWO);
    OP_CHECK_IF(secondLastDim <= 0,
        OP_LOGE(context->GetNodeName(), "The -2 dim[%ld] must be positive.", secondLastDim),
        return ge::GRAPH_FAILED);

    auto mxScaleShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxScaleShapePtr);
    auto mxScaleShape = mxScaleShapePtr->GetStorageShape();

    auto expectedMxScaleShape = xShape;
    int64_t mxScaleAxisDim =
        (CeilDiv(xShape.GetDim(xShape.GetDimNum() - 1), BLOCK_SIZE) + DIGIT_ONE) / DIGIT_TWO;
    expectedMxScaleShape.SetDim(xShape.GetDimNum() - 1, mxScaleAxisDim);
    expectedMxScaleShape.AppendDim(DIGIT_TWO);
    OP_CHECK_IF(expectedMxScaleShape != mxScaleShape,
        OP_LOGE(context->GetNodeName(), "Input mxscale shape %s incorrect, expected %s.",
            Shape2String(mxScaleShape).c_str(), Shape2String(expectedMxScaleShape).c_str()),
        return ge::GRAPH_FAILED);

    auto yShapePtr = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShapePtr);
    OP_CHECK_IF(yShapePtr->GetStorageShape() != xShape,
        OP_LOGE(context->GetNodeName(), "Output y shape must be same with input x shape."),
        return ge::GRAPH_FAILED);

    auto scale1ShapePtr = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale1ShapePtr);
    auto scale1Shape = scale1ShapePtr->GetStorageShape();
    OP_CHECK_IF(scale1Shape.GetDimNum() != xShape.GetDimNum() + 1,
        OP_LOGE(context->GetNodeName(), "Output scale1 rank incorrect."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(scale1Shape != mxScaleShape,
        OP_LOGE(context->GetNodeName(), "Output scale2 shape %s incorrect, expected %s.",
            Shape2String(scale1Shape).c_str(), Shape2String(mxScaleShape).c_str()),
        return ge::GRAPH_FAILED);

    auto scale2ShapePtr = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, scale2ShapePtr);
    auto scale2Shape = scale2ShapePtr->GetStorageShape();
    OP_CHECK_IF(scale2Shape.GetDimNum() != xShape.GetDimNum() + 1,
        OP_LOGE(context->GetNodeName(), "Output scale2 rank incorrect."), return ge::GRAPH_FAILED);
    int64_t expectedScale2Dim3 =
        ((CeilDiv(xShape.GetDim(xShape.GetDimNum() - DIGIT_TWO), BLOCK_SIZE) + DIGIT_ONE) / DIGIT_TWO)
            * DIGIT_TWO / DIGIT_TWO;
    int64_t expectedScale2Dim2 = xShape.GetDim(xShape.GetDimNum() - DIGIT_ONE);
    OP_CHECK_IF(xShape.GetDimNum() == 3 && scale2Shape.GetDim(0) != xShape.GetDim(0),
        OP_LOGE(context->GetNodeName(), "Output scale2 shape %s incorrect.",
            Shape2String(scale2Shape).c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        scale2Shape.GetDim(scale2Shape.GetDimNum() - DIM_OFFSET_3) != expectedScale2Dim3 ||
            scale2Shape.GetDim(scale2Shape.GetDimNum() - DIGIT_TWO) != expectedScale2Dim2 ||
            scale2Shape.GetDim(scale2Shape.GetDimNum() - 1) != DIGIT_TWO,
        OP_LOGE(context->GetNodeName(), "Output scale2 shape %s incorrect.",
            Shape2String(scale2Shape).c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatInfo(const gert::TilingContext* context, MxToBlockMxQuantTilingParam& tilingParam)
{
    OP_LOGD(context->GetNodeName(), "GetPlatInfo begin.");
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

static void CalcAxisSize(MxToBlockMxQuantTilingParam& tilingParam, const gert::Shape& xShape)
{
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        tilingParam.rowNum *= xShape.GetDim(i);
    }
    tilingParam.colNum = xShape.GetDim(xShape.GetDimNum() - 1);
}

static int64_t CalcBytesPerBlock()
{
    int64_t bytesPerBlock =
        DB_BUFFER * (SPLIT_M * SPLIT_N / DIGIT_TWO +
        SPLIT_M * SPLIT_N * SIZEOF_FP8 +
        SPLIT_M * MXSCALE_NUM_ALIGN32 * SIZEOF_SCALE +
        SPLIT_M * MXSCALE_NUM_ALIGN32 * SIZEOF_SCALE +
        CeilDiv(SPLIT_M, BLOCK_SIZE) * SPLIT_N * SIZEOF_SCALE) +
        SPLIT_M * BLOCK_SIZE * DIGIT_TWO * SIZEOF_UINT8 +
        SCALE_OUT_TMP_SIZE * SIZEOF_UINT8 +
        CeilDiv(SPLIT_M, BLOCK_SIZE) * SPLIT_N * SIZEOF_SCALE;
    return bytesPerBlock;
}

static std::set<int64_t> FindSplitCombo(int64_t usedCoreNum)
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

static ge::graphStatus AutoTiling(const gert::TilingContext* context, MxToBlockMxQuantTilingParam& tilingParam)
{
    tilingParam.usedCoreNum =
        std::min(tilingParam.totalCoreNum, tilingParam.rowBlockLoopNum * tilingParam.colBlockLoopNum);
    tilingParam.usedCoreNum = tilingParam.usedCoreNum == 0 ? 1 : tilingParam.usedCoreNum;

    std::set<int64_t> cutSet = FindSplitCombo(tilingParam.usedCoreNum);
    std::vector<std::vector<int64_t>> allTiling;

    for (int64_t m : cutSet) {
        if (m > tilingParam.rowBlockLoopNum) {
            break;
        }
        int64_t n = tilingParam.usedCoreNum / m;
        n = n < 1 ? 1 : n;
        if (n > tilingParam.colBlockLoopNum) {
            continue;
        }

        int64_t rowNormalBlockNum = CeilDiv(tilingParam.rowBlockLoopNum, m);
        int64_t colNormalBlockNum = CeilDiv(tilingParam.colBlockLoopNum, n);
        int64_t delta = rowNormalBlockNum * colNormalBlockNum;
        if (m * n == tilingParam.usedCoreNum) {
            if (tilingParam.rowBlockLoopNum % m == 0 && tilingParam.colBlockLoopNum % n == 0) {
                delta = 0;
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

    if (allTiling.empty()) {
        OP_LOGE(context->GetNodeName(), "Failed to find valid tiling split combination.");
        return ge::GRAPH_FAILED;
    }

    std::sort(allTiling.begin(), allTiling.end(),
        [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
            constexpr int FirstIndex = 1;
            constexpr int DeltaIndex = 3;
            return std::make_pair(a[DeltaIndex], a[FirstIndex]) <
                   std::make_pair(b[DeltaIndex], b[FirstIndex]);
        });

    tilingParam.rowTileNum = allTiling[0][0];
    tilingParam.colTileNum = allTiling[0][1];

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DoTiling(const gert::TilingContext* context, MxToBlockMxQuantTilingParam& tilingParam)
{
    OP_LOGD(context->GetNodeName(), "DoTiling begin.");

    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    auto mxscaleShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxscaleShapePtr);
    auto mxscaleShape = mxscaleShapePtr->GetStorageShape();

    CalcAxisSize(tilingParam, xShape);
    if (xShape.GetDimNum() > 2) {
        tilingParam.batchNum = xShape.GetDim(xShape.GetDimNum() - 3);
    } else {
        tilingParam.batchNum = 1;
    }

    int64_t combineRowNum = 1;
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        combineRowNum *= xShape.GetDim(i);
    }
    tilingParam.rowBlockLoopNum = CeilDiv(combineRowNum, SPLIT_M);
    tilingParam.colBlockLoopNum = CeilDiv(tilingParam.colNum, SPLIT_N);

    OP_CHECK_IF(AutoTiling(context, tilingParam) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "The auto tiling failed."), return ge::GRAPH_FAILED);

    tilingParam.rowNormalBlockNum = CeilDiv(tilingParam.rowBlockLoopNum, tilingParam.rowTileNum);
    tilingParam.colNormalBlockNum = CeilDiv(tilingParam.colBlockLoopNum, tilingParam.colTileNum);
    tilingParam.rowTileNum = CeilDiv(tilingParam.rowBlockLoopNum, tilingParam.rowNormalBlockNum);
    tilingParam.colTileNum = CeilDiv(tilingParam.colBlockLoopNum, tilingParam.colNormalBlockNum);
    tilingParam.usedCoreNum = tilingParam.rowTileNum * tilingParam.colTileNum;
    tilingParam.rowTailLen = tilingParam.rowNum -
        (tilingParam.rowNormalBlockNum * SPLIT_M * (tilingParam.rowTileNum - DIGIT_ONE));
    tilingParam.colTailLen =
        tilingParam.colNum - (tilingParam.colNormalBlockNum * SPLIT_N * (tilingParam.colTileNum - DIGIT_ONE));

    int64_t bytesPerBlock = CalcBytesPerBlock();
    int64_t scaleSizePerBlock = SPLIT_M * MXSCALE_NUM_ALIGN32 * SIZEOF_SCALE;
    int64_t ubRemainSize = tilingParam.ubSize - (bytesPerBlock - DB_BUFFER * scaleSizePerBlock);
    tilingParam.scaleMaxUbBlockNum = ubRemainSize / (DB_BUFFER * scaleSizePerBlock);

    tilingParam.rowBlockNumPerBatch = CeilDiv(tilingParam.batchNum, SPLIT_M);
    tilingParam.rowBlockNum = tilingParam.rowBlockNumPerBatch * tilingParam.batchNum;
    tilingParam.colBlockNum = CeilDiv(tilingParam.colNum, SPLIT_N);

    tilingParam.colScaleNum = mxscaleShape.GetDim(mxscaleShape.GetDimNum() - 1) *
        mxscaleShape.GetDim(mxscaleShape.GetDimNum() - 2);

    // 原模板（ALIGNED）显式置 rowMode=0，供 SetTilingKeyParam 路由。
    tilingParam.rowMode = 0; // TPL_ROW_ALIGNED

    return ge::GRAPH_SUCCESS;
}

// 兜底切分模板（rowMode=1, NOT_ALIGNED）：-2 轴非 64 倍数场景。
// 独立从 xShape 取 M/B/K，不复用 CalcAxisSize 合并的 rowNum（CL-07）。
// 分核策略：totalBlockNum = B * CeilDiv(M,64) * CeilDiv(K,512)；former/tail 模式，前 usedCoreNum-1 个头核各处理 floor(total/N) 块，1 个尾核处理剩余。
static ge::graphStatus DoTilingFallback(const gert::TilingContext* context,
    MxToBlockMxQuantTilingParam& tilingParam)
{
    OP_LOGD(context->GetNodeName(), "DoTilingFallback begin (rowMode=NOT_ALIGNED).");

    auto xShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    auto mxscaleShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mxscaleShapePtr);
    auto mxscaleShape = mxscaleShapePtr->GetStorageShape();

    // 独立取 M/B/K，不复用 CalcAxisSize 的合并 rowNum（CL-07）。
    int64_t M = xShape.GetDim(xShape.GetDimNum() - DIGIT_TWO); // 单 batch 行数
    int64_t B = (xShape.GetDimNum() == DIM_OFFSET_3) ? xShape.GetDim(xShape.GetDimNum() - DIM_OFFSET_3) : 1;
    int64_t K = xShape.GetDim(xShape.GetDimNum() - DIGIT_ONE); // 列数

    // 基本块切分（每 batch 独立 Ceil，不跨 batch 合并行）。
    int64_t rowBlockNumPerBatch = CeilDiv(M, SPLIT_M);
    int64_t colBlockNumPerBatch = CeilDiv(K, SPLIT_N);
    // 尾块长度：M%64==0 时为 64，K%512==0 时为 512（CL-02 同构 colTailLen）。
    int64_t rowTailLenPerBatch = M - (rowBlockNumPerBatch - DIGIT_ONE) * SPLIT_M;
    int64_t colTailLenPerBatch = K - (colBlockNumPerBatch - DIGIT_ONE) * SPLIT_N;

    int64_t totalBlockNum = B * rowBlockNumPerBatch * colBlockNumPerBatch;

    int64_t usedCoreNum = std::min(tilingParam.totalCoreNum, totalBlockNum);
    usedCoreNum = (usedCoreNum == 0) ? 1 : usedCoreNum;
    int64_t headCoreBlockNum = CeilDiv(totalBlockNum, usedCoreNum);                                  // 每个头核块数（floor，前重）
    int64_t tailCoreBlockNum = totalBlockNum - headCoreBlockNum * (usedCoreNum - DIGIT_ONE); // 尾核块数（承担余数，后轻，恒 >= 1）

    tilingParam.batchNum = B;
    tilingParam.rowNum = M;          // 兜底模板 rowNum 为单 batch 行数（非合并）
    tilingParam.colNum = K;
    tilingParam.usedCoreNum = usedCoreNum;

    // 兜底模板专用字段。
    tilingParam.rowMode = 1; // TPL_ROW_NOT_ALIGNED
    tilingParam.rowBlockNumPerBatch = rowBlockNumPerBatch;
    tilingParam.colBlockNumPerBatch = colBlockNumPerBatch;
    tilingParam.rowTailLenPerBatch = rowTailLenPerBatch;
    tilingParam.colTailLenPerBatch = colTailLenPerBatch;
    tilingParam.totalBlockNum = totalBlockNum;
    tilingParam.headCoreBlockNum = headCoreBlockNum;
    tilingParam.tailCoreBlockNum = tailCoreBlockNum;

    tilingParam.colScaleNum = mxscaleShape.GetDim(mxscaleShape.GetDimNum() - 1) *
        mxscaleShape.GetDim(mxscaleShape.GetDimNum() - DIGIT_TWO);

    return ge::GRAPH_SUCCESS;
}

inline static ge::graphStatus SetTilingKeyParam(gert::TilingContext* context,
    const MxToBlockMxQuantTilingParam& tilingParam)
{
    uint64_t mode = static_cast<uint64_t>(tilingParam.rowMode);
    int64_t tilingKey = GET_TPL_TILING_KEY(mode);
    OP_LOGD(context->GetNodeName(), "mode is %lu", mode);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

inline static ge::graphStatus SetTilingData(const MxToBlockMxQuantTilingParam& tilingParam,
    MxToBlockMxQuantTilingData& tilingData)
{
    tilingData.ubSize = tilingParam.ubSize;
    tilingData.dstType = tilingParam.dstType;
    tilingData.totalCoreNum = tilingParam.totalCoreNum;
    tilingData.usedCoreNum = tilingParam.usedCoreNum;
    tilingData.rowTileNum = tilingParam.rowTileNum;
    tilingData.colTileNum = tilingParam.colTileNum;
    tilingData.batchNum = tilingParam.batchNum;
    tilingData.rowNum = tilingParam.rowNum;
    tilingData.colNum = tilingParam.colNum;
    tilingData.colNormalBlockNum = tilingParam.colNormalBlockNum;
    tilingData.colTailLen = tilingParam.colTailLen;
    tilingData.rowNormalBlockNum = tilingParam.rowNormalBlockNum;
    tilingData.rowTailLen = tilingParam.rowTailLen;
    tilingData.rowBlockNumPerBatch = tilingParam.rowBlockNumPerBatch;
    tilingData.rowBlockNum = tilingParam.rowBlockNum;
    tilingData.colBlockNum = tilingParam.colBlockNum;
    tilingData.colScaleNum = tilingParam.colScaleNum;
    tilingData.scaleMaxUbBlockNum = tilingParam.scaleMaxUbBlockNum;

    // 兜底模板字段填充（两套模板共用此函数；rowMode=0 时这些字段为默认 0，不影响原模板 kernel 消费）。
    // 注：rowBlockNumPerBatch 已在上方赋值（与原模板共用同名字段），此处不重复赋值。
    tilingData.rowMode = tilingParam.rowMode;
    tilingData.colBlockNumPerBatch = tilingParam.colBlockNumPerBatch;
    tilingData.rowTailLenPerBatch = tilingParam.rowTailLenPerBatch;
    tilingData.colTailLenPerBatch = tilingParam.colTailLenPerBatch;
    tilingData.totalBlockNum = tilingParam.totalBlockNum;
    tilingData.headCoreBlockNum = tilingParam.headCoreBlockNum;
    tilingData.tailCoreBlockNum = tilingParam.tailCoreBlockNum;
    return ge::GRAPH_SUCCESS;
}

inline static void PrintTilingData(const gert::TilingContext* context,
    MxToBlockMxQuantTilingData& tilingData)
{
    OP_LOGI(context->GetNodeName(),
        "tilingData is ubSize:%ld, dstType:%ld, totalCoreNum:%ld, usedCoreNum:%ld, "
        "rowTileNum:%ld, colTileNum:%ld, batchNum:%ld, rowNum:%ld, colNum:%ld, "
        "colNormalBlockNum:%ld, colTailLen:%ld, rowNormalBlockNum:%ld, rowTailLen:%ld, "
        "rowBlockNumPerBatch:%ld, rowBlockNum:%ld, colBlockNum:%ld, "
        "colScaleNum:%ld, scaleMaxUbBlockNum:%ld, "
        "rowMode:%ld, "
        "colBlockNumPerBatch:%ld, rowTailLenPerBatch:%ld, colTailLenPerBatch:%ld, "
        "totalBlockNum:%ld, headCoreBlockNum:%ld, tailCoreBlockNum:%ld.",
        tilingData.ubSize, tilingData.dstType, tilingData.totalCoreNum, tilingData.usedCoreNum,
        tilingData.rowTileNum, tilingData.colTileNum, tilingData.batchNum, tilingData.rowNum, tilingData.colNum,
        tilingData.colNormalBlockNum, tilingData.colTailLen, tilingData.rowNormalBlockNum, tilingData.rowTailLen,
        tilingData.rowBlockNumPerBatch, tilingData.rowBlockNum, tilingData.colBlockNum,
        tilingData.colScaleNum, tilingData.scaleMaxUbBlockNum,
        tilingData.rowMode,
        tilingData.colBlockNumPerBatch, tilingData.rowTailLenPerBatch, tilingData.colTailLenPerBatch,
        tilingData.totalBlockNum, tilingData.headCoreBlockNum, tilingData.tailCoreBlockNum);
}

ge::graphStatus Tiling4MxToBlockMxQuant(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4MxToBlockMxQuant running begin.");

    MxToBlockMxQuantTilingParam tilingParam;

    OP_CHECK_IF(CheckDtype(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "The data type check failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetAttr(context, tilingParam) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "The attr get failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckShape(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "The shape check failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetPlatInfo(context, tilingParam) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "GetPlatInfo failed."), return ge::GRAPH_FAILED);

    MxToBlockMxQuantTilingData tilingData = {};

    // mode 判定：用单 batch M=xShape[-2]（3D/2D 一致，CL-06）。
    // M % 64 == 0 → rowMode=0 走原 DoTiling（行为完全不变）；否则 rowMode=1 走 DoTilingFallback。
    auto xShapePtrForMode = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtrForMode);
    auto xShapeForMode = xShapePtrForMode->GetStorageShape();
    int64_t MForMode = xShapeForMode.GetDim(xShapeForMode.GetDimNum() - DIGIT_TWO);
    if (MForMode % (BLOCK_SIZE * DIGIT_TWO) == 0) {
        // 原模板：M 是 64 倍数，DoTiling 逻辑完全不动。
        OP_CHECK_IF(DoTiling(context, tilingParam) != ge::GRAPH_SUCCESS,
            OP_LOGE(context->GetNodeName(), "DoTiling failed."), return ge::GRAPH_FAILED);
    } else {
        // 兜底模板：M 非 64 倍数。
        OP_CHECK_IF(DoTilingFallback(context, tilingParam) != ge::GRAPH_SUCCESS,
            OP_LOGE(context->GetNodeName(), "DoTilingFallback failed."), return ge::GRAPH_FAILED);
    }

    SetTilingKeyParam(context, tilingParam);
    SetTilingData(tilingParam, tilingData);
    OP_CHECK_IF(MxToBlockMxQuantSetTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "MxToBlockMxQuantSetTilingData set tiling data fail."),
        return ge::GRAPH_FAILED);

    context->SetBlockDim(tilingData.usedCoreNum);
    size_t *workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;
    PrintTilingData(context, tilingData);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4MxToBlockMxQuant(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepare4MxToBlockMxQuant entering.");
    return ge::GRAPH_SUCCESS;
}

// Register tiling interface of the MxToBlockMxQuant op.
IMPL_OP_OPTILING(MxToBlockMxQuant)
    .Tiling(Tiling4MxToBlockMxQuant)
    .TilingParse<MxToBlockMxQuantCompileInfo>(TilingPrepare4MxToBlockMxQuant);

} // namespace optiling
