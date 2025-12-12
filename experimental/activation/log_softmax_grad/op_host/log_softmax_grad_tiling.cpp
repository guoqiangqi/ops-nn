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
 * \file log_softmax_grad_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/log_softmax_grad_tiling_data.h"
#include "../op_kernel/log_softmax_grad_tiling_key.h"

namespace optiling {
using namespace ge;
using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

struct LogSoftmaxGradCompileInfo {};

constexpr uint64_t BLOCK_SIZE = 32;    // Byte
constexpr uint64_t REPEAT_SIZE = 256;  // Byte
constexpr uint64_t MAX_REPEAT_TIME = 255;
constexpr uint64_t BUFFER_NUM = 2;                       // 是否开启Double buffer
constexpr uint64_t REDUCE_BUF_NUM = 3 * BUFFER_NUM + 1;  // 需要REDUCE且为float时将UB总体分成几份
constexpr uint64_t NO_REDUCE_BUF_NUM = 3 * BUFFER_NUM;   // 不需要Reduce时将UB总体分成几份
constexpr uint64_t TRANS_ROW_UNIT = 16;
constexpr uint64_t BPE_4 = 4;
constexpr uint64_t BPE_2 = 2;
constexpr uint64_t DY_IDX = 0;
constexpr uint64_t X_IDX = 1;
constexpr uint64_t Z_IDX = 0;

static graphStatus TilingParseForLogSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return GRAPH_NULL_PTR);
    return GRAPH_SUCCESS;
}

static graphStatus CheckParams(const gert::TilingContext* context) {
    const auto dyShapePtr = context->GetInputShape(DY_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShapePtr);
    const auto xShapePtr = context->GetInputShape(X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    const auto zShapePtr = context->GetOutputShape(Z_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, zShapePtr);
    const auto dyDescPtr = context->GetInputDesc(DY_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyDescPtr);
    const auto xDescPtr = context->GetInputDesc(X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDescPtr);
    const auto zDescPtr = context->GetInputDesc(Z_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, zDescPtr);

    const auto dyShape = dyShapePtr->GetStorageShape();
    const auto xShape = xShapePtr->GetStorageShape();
    const auto zShape = zShapePtr->GetStorageShape();
    OP_CHECK_IF(dyShape != xShape, OP_LOGE(context, "dy and x shape must be the same"), return GRAPH_FAILED);
    OP_CHECK_IF(dyShape != zShape, OP_LOGE(context, "dy and z shape must be the same"), return GRAPH_FAILED);

    const auto dyDtype = dyDescPtr->GetDataType();
    const auto xDtype = xDescPtr->GetDataType();
    const auto zDtype = zDescPtr->GetDataType();
    OP_CHECK_IF(dyDtype != xDtype, OP_LOGE(context, "dy and x dtype must be the same"), return GRAPH_FAILED);
    OP_CHECK_IF(dyDtype != zDtype, OP_LOGE(context, "dy and z dtype must be the same"), return GRAPH_FAILED);
    OP_CHECK_IF(dyDtype != DataType::DT_FLOAT && dyDtype != DataType::DT_BF16 && dyDtype != DataType::DT_FLOAT16,
                OP_LOGE(context, "Dtype only support float32, float16 or bfloat16"), return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

static graphStatus GetUbSizeAndCoreNum(const gert::TilingContext* context, uint64_t& ubSize, uint64_t& coreNum) {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "Invalid coreNum, must > 0"), return GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "Invalid ubSize, must > 0"), return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static graphStatus SetWorkspaceSize(gert::TilingContext* context, const size_t usrSize = 0) {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return GRAPH_SUCCESS;
}

static graphStatus GetReduceAxes(const gert::TilingContext* context, const int64_t dimNum,
                                 std::set<int64_t>& reduceAxes) {
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto axesPtr = attrs->GetListInt(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesPtr);
    const size_t axesSize = axesPtr->GetSize();
    OP_CHECK_IF(axesSize == 0, OP_LOGE(context, "Invalid attr 'axis', axis size is 0"), return GRAPH_FAILED);
    const int64_t* axesData = axesPtr->GetData();
    OP_CHECK_NULL_WITH_CONTEXT(context, axesData);

    for (size_t i = 0; i < axesSize; i++) {
        const auto dimVal = axesData[i] >= 0 ? axesData[i] : dimNum + axesData[i];
        OP_CHECK_IF(dimVal < 0 || dimVal >= dimNum,
                    OP_LOGE(context, "Invalid reduce dim, axesData[%zu]: %ld", i, axesData[i]), return GRAPH_FAILED);
        reduceAxes.insert(dimVal);
    }

    // 如果存在多个 reduce 轴，为了符合算子语义，这些轴必须是连续的，比如 reduceAxes = [3, 4, 5]
    auto preIter = reduceAxes.begin();
    auto curIter = reduceAxes.begin();
    for (curIter++; curIter != reduceAxes.end(); ++curIter, ++preIter) {
        OP_CHECK_IF(*curIter != *preIter + 1,
                    OP_LOGE(context, "Reduce dims should be continuous, %ld != %ld + 1", *curIter, *preIter),
                    return GRAPH_FAILED);
    }

    return GRAPH_SUCCESS;
}

static graphStatus LogSoftmaxGradTilingFunc(gert::TilingContext* context) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return GRAPH_NULL_PTR);
    LogSoftmaxGradTilingData* tilingData = context->GetTilingData<LogSoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);

    auto ret = CheckParams(context);
    OP_CHECK_IF(ret != GRAPH_SUCCESS, OP_LOGE(context, "CheckParams failed"), return GRAPH_FAILED);

    uint64_t ubSize, coreNum;
    ret = GetUbSizeAndCoreNum(context, ubSize, coreNum);
    OP_CHECK_IF(ret != GRAPH_SUCCESS, OP_LOGE(context, "GetUbSizeAndCoreNum failed"), return GRAPH_FAILED);
    OP_LOGD(context, "ubSize: %lu, coreNum: %lu", ubSize, coreNum);

    // 上面的CheckParams函数会校验参数的合理性，这里无需重复校验
    const gert::Shape& inShape = context->GetInputShape(DY_IDX)->GetStorageShape();
    const DataType inDtype = context->GetInputDesc(DY_IDX)->GetDataType();
    const int32_t inBpe = GetSizeByDataType(inDtype);
    const int64_t dimNum = static_cast<int64_t>(inShape.GetDimNum());
    std::set<int64_t> reduceAxes;
    ret = GetReduceAxes(context, dimNum, reduceAxes);
    OP_CHECK_IF(ret != GRAPH_SUCCESS, OP_LOGE(context, "GetReduceAxes failed"), return GRAPH_FAILED);

    // 合并轴
    uint64_t mergedDim0 = 1, mergedDim1 = 1, mergedDim2 = 1;
    int64_t axisStart = *(reduceAxes.begin()), axisEnd = *(reduceAxes.rbegin()) + 1;
    for (int64_t i = 0; i < axisStart; i++) {
        mergedDim0 *= inShape.GetDim(i);
    }
    for (int64_t i = axisStart; i < axisEnd; i++) {
        mergedDim1 *= inShape.GetDim(i);
    }
    for (int64_t i = axisEnd; i < dimNum; i++) {
        mergedDim2 *= inShape.GetDim(i);
    }
    uint64_t totalElems = mergedDim0 * mergedDim1 * mergedDim2;
    uint64_t usedCoreNum = std::min(mergedDim0, coreNum);

    // BPE直接按照float32的计算，因为中间计算都是float32
    uint64_t ubMaxElems = FloorAlign(ubSize / REDUCE_BUF_NUM, BLOCK_SIZE) / BPE_4;
    // BPE为2时，因为要将数据搬运到LocalTensor的后半部分，需要使用ubMaxElems做偏移，以下代码保证偏移位置是BLOCK_SIZE的整数倍
    ubMaxElems = FloorAlign(ubMaxElems * inBpe, BLOCK_SIZE) / inBpe;
    uint64_t dim2Tile = std::min(MAX_REPEAT_TIME, mergedDim2);
    uint64_t dim2TileAlign = CeilAlign(dim2Tile, BLOCK_SIZE / inBpe);
    // kernel内部涉及转置，将[16,8]的float转置为[8,16]，所以这里强制dim1Tile要对齐16，保证UB不会越界
    uint64_t dim1Tile = FloorAlign(ubMaxElems / dim2TileAlign, TRANS_ROW_UNIT);
    dim1Tile = std::min(dim1Tile, MAX_REPEAT_TIME);
    dim1Tile = std::min(dim1Tile, mergedDim1);

    uint64_t dim1Val = DIM1_GT_1;
    if (mergedDim1 == 1) {
        dim1Val = DIM1_EQ_1;
        ubMaxElems = FloorAlign(ubSize / NO_REDUCE_BUF_NUM, BLOCK_SIZE) / BPE_4;
        ubMaxElems = FloorAlign(ubMaxElems * inBpe, BLOCK_SIZE) / inBpe;
        uint64_t needCoreNum = CeilDiv(totalElems, ubMaxElems);
        usedCoreNum = std::min(needCoreNum, coreNum);
    }

    OP_LOGD(context,
            "TilingData info, ubMaxElems: %lu, mergedDim0: %lu, mergedDim1: %lu, mergedDim2: %lu, dim1Tile: %lu, "
            "dim2Tile: %lu, totalElems: %lu, usedCoreNum: %lu",
            ubMaxElems, mergedDim0, mergedDim1, mergedDim2, dim1Tile, dim2Tile, totalElems, usedCoreNum);

    // 设置tiling数据
    tilingData->ubMaxElems = ubMaxElems;
    tilingData->mergedDim0 = mergedDim0;
    tilingData->mergedDim1 = mergedDim1;
    tilingData->mergedDim2 = mergedDim2;
    tilingData->dim1Tile = dim1Tile;
    tilingData->dim2Tile = dim2Tile;
    tilingData->totalElems = totalElems;
    tilingData->dim1LoopTime = mergedDim1 / dim1Tile;
    tilingData->dim1Remained = mergedDim1 % dim1Tile;
    tilingData->dim2LoopTime = mergedDim2 / dim2Tile;
    tilingData->dim2Remained = mergedDim2 % dim2Tile;
    uint64_t tilingKey = GET_TPL_TILING_KEY(dim1Val);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(usedCoreNum);

    OP_CHECK_IF(SetWorkspaceSize(context) != GRAPH_SUCCESS, OP_LOGE(context, "SetWorkspaceSize failed"),
                return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LogSoftmaxGrad)
    .Tiling(LogSoftmaxGradTilingFunc)
    .TilingParse<LogSoftmaxGradCompileInfo>(TilingParseForLogSoftmaxGrad);
}  // namespace optiling
