/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v2_tiling.cpp
 * \brief LogSoftmaxV2 tiling source file
 */

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_util.h"
#include "log/log.h"

#include "../op_kernel/log_softmax_v2_tiling_data.h"
#include "../op_kernel/log_softmax_v2_tiling_key.h"


namespace optiling {

struct LogSoftmaxV2CompileInfo {};

constexpr uint64_t TILING_KEY_FP16 = 1;
constexpr uint64_t TILING_KEY_FP32 = 2;
constexpr uint64_t TILING_KEY_BF16 = 3;

class LogSoftmaxV2Tiling {
public:
    explicit LogSoftmaxV2Tiling(gert::TilingContext *context)
        : tilingCtx_(context) {}

    ge::graphStatus Run();

private:
    ge::graphStatus SetTilingKey();
    ge::graphStatus DoTiling();

private:
    gert::TilingContext *tilingCtx_ {nullptr};
    ge::DataType dataType_ {ge::DT_UNDEFINED};
};

ge::graphStatus LogSoftmaxV2Tiling::SetTilingKey()
{
    auto *inputDesc = tilingCtx_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, inputDesc);
    dataType_ = inputDesc->GetDataType();

    uint64_t tilingKey = 0;
    if (dataType_ == ge::DT_FLOAT16) {
        tilingKey = TILING_KEY_FP16;
    } else if (dataType_ == ge::DT_FLOAT) {
        tilingKey = TILING_KEY_FP32;
    } else if (dataType_ == ge::DT_BF16) {
        tilingKey = TILING_KEY_BF16;
    } else {
        OP_LOGE(tilingCtx_, "LogSoftmaxV2 only supports fp16/fp32/bf16.");
        return ge::GRAPH_FAILED;
    }

    tilingCtx_->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxV2Tiling::DoTiling()
{
    // 1. 取输入 shape
    auto *shapeHandle = tilingCtx_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, shapeHandle);
    gert::Shape inputShape = shapeHandle->GetOriginShape();

    const size_t rank = static_cast<size_t>(inputShape.GetDimNum());
    if (rank == 0) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV2: rank must > 0.");
        return ge::GRAPH_FAILED;
    }

    // 2. 取 attrs，注意这里是 GetAttrs()，不是 GetOpAttr()
    auto *attrs = tilingCtx_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, attrs);

    // 目前这个算子只有一个 attr，就是 axis/axes，
    // 放在 attr 列表的第 0 个位置，所以用 index = 0 取
    constexpr uint32_t AXIS_ATTR_INDEX = 0;
    const int64_t *axisPtr = attrs->GetAttrPointer<int64_t>(AXIS_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, axisPtr);

    int32_t axis = static_cast<int32_t>(*axisPtr);
    // 允许负轴：[-rank, rank-1]
    if (axis < 0) {
        axis += static_cast<int32_t>(rank);
    }
    if (axis < 0 || axis >= static_cast<int32_t>(rank)) {
        OP_LOGE(tilingCtx_,
                "LogSoftmaxV2: axis %d out of range [0, %zu).",
                axis, rank);
        return ge::GRAPH_FAILED;
    }

    // 3. 计算 outerSize / axisSize / innerSize / totalSize
    int64_t outerSize = 1;
    for (int32_t i = 0; i < axis; ++i) {
        int64_t d = inputShape.GetDim(i);
        if (d <= 0) {
            OP_LOGE(tilingCtx_, "LogSoftmaxV2: invalid dim %ld at %d.", d, i);
            return ge::GRAPH_FAILED;
        }
        outerSize *= d;
    }

    int64_t axisSize = inputShape.GetDim(axis);
    if (axisSize <= 0) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV2: axis dim must > 0, got %ld.", axisSize);
        return ge::GRAPH_FAILED;
    }

    int64_t innerSize = 1;
    for (size_t i = static_cast<size_t>(axis) + 1; i < rank; ++i) {
        int64_t d = inputShape.GetDim(i);
        if (d <= 0) {
            OP_LOGE(tilingCtx_, "LogSoftmaxV2: invalid dim %ld at %zu.", d, i);
            return ge::GRAPH_FAILED;
        }
        innerSize *= d;
    }

    int64_t totalSize  = outerSize * axisSize * innerSize;
    int64_t totalLines = outerSize * innerSize;
    if (totalLines <= 0) {
        totalLines = 1;
    }

    // 4. 计算需要用多少个 AICore
    auto platformInfo =
        platform_ascendc::PlatformAscendC(tilingCtx_->GetPlatformInfo());
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    uint32_t needCoreNum =
        static_cast<uint32_t>(std::min<int64_t>(totalLines, coreNum));
    if (needCoreNum == 0) {
        needCoreNum = 1;
    }

    // 5. 填充 tilingData —— 直接使用 kernel 侧的 struct
    LogSoftmaxV2TilingData *tilingData =
        tilingCtx_->GetTilingData<LogSoftmaxV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, tilingData);

    tilingData->totalSize   = totalSize;
    tilingData->outerSize   = outerSize;
    tilingData->axisSize    = axisSize;
    tilingData->innerSize   = innerSize;
    tilingData->needCoreNum = needCoreNum;
    tilingData->axis        = axis;

    // 本算子不需要额外 workspace
    size_t *workspaceSizes = tilingCtx_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, workspaceSizes);
    workspaceSizes[0] = 0;


    OP_LOGD(tilingCtx_,
            "LogSoftmaxV2 tiling done. totalSize=%ld outer=%ld axis=%ld inner=%ld "
            "lines=%ld needCoreNum=%u axisIdx=%d",
            totalSize, outerSize, axisSize, innerSize, totalLines, needCoreNum, axis);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxV2Tiling::Run()
{
    auto ret = SetTilingKey();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    return DoTiling();
}

// ---------------- 注册给 optiling ----------------

static ge::graphStatus TilingLogSoftmaxV2(gert::TilingContext *context)
{
    LogSoftmaxV2Tiling obj(context);
    return obj.Run();
}

static ge::graphStatus
TilingPrepare4LogSoftmaxV2([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LogSoftmaxV2)
    .Tiling(TilingLogSoftmaxV2)
    .TilingParse<LogSoftmaxV2CompileInfo>(TilingPrepare4LogSoftmaxV2);

} // namespace optiling
