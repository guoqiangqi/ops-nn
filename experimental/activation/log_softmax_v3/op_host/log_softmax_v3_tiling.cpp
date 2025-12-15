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
 * \file log_softmax_v3_tiling.cpp
 * \brief LogSoftmaxV3 tiling source file
 */

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_util.h"
#include "log/log.h"

#include <algorithm>
#include <cstdint>

// ✅ 必须引入 aclIntArray 定义（别自己猜布局）
// 不同版本 CANN 头可能路径不同，用 __has_include 兼容
#if __has_include("acl/acl_base.h")
  #include "acl/acl_base.h"
#elif __has_include("acl/acl.h")
  #include "acl/acl.h"
#endif

#include "../op_kernel/log_softmax_v3_tiling_data.h"
#include "../op_kernel/log_softmax_v3_tiling_key.h"

namespace optiling {

struct LogSoftmaxV3CompileInfo {};

class LogSoftmaxV3Tiling {
public:
    explicit LogSoftmaxV3Tiling(gert::TilingContext *context) : tilingCtx_(context) {}
    ge::graphStatus Run();

private:
    ge::graphStatus SetTilingKey();
    ge::graphStatus DoTiling();
    bool GetAxisFromAttrs(size_t rank, int32_t &axisOut) const;

private:
    gert::TilingContext *tilingCtx_{nullptr};
    ge::DataType dataType_{ge::DT_UNDEFINED};
};

static inline bool IsValidDim(int64_t d) { return d > 0; }

ge::graphStatus LogSoftmaxV3Tiling::SetTilingKey()
{
    auto *inputDesc = tilingCtx_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, inputDesc);
    dataType_ = inputDesc->GetDataType();

    uint64_t tilingKey = 0;
    if (dataType_ == ge::DT_FLOAT16) {
        tilingKey = LOGSOFTMAX_V3_TILING_KEY_FP16;
    } else if (dataType_ == ge::DT_FLOAT) {
        tilingKey = LOGSOFTMAX_V3_TILING_KEY_FP32;
    } else {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3 only supports fp16/fp32 (bf16 off).");
        return ge::GRAPH_FAILED;
    }

    tilingCtx_->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

bool LogSoftmaxV3Tiling::GetAxisFromAttrs(size_t rank, int32_t &axisOut) const
{
    // attr 顺序只有一个 axes，所以 index=0
    auto *attrs = tilingCtx_->GetAttrs();
    if (attrs == nullptr || rank == 0) return false;

    // ✅ 正确方式：直接按 aclIntArray 取
    const aclIntArray *axes = attrs->GetAttrPointer<aclIntArray>(0);
    if (axes == nullptr || axes->size == 0 || axes->data == nullptr) {
        // 默认 -1
        axisOut = static_cast<int32_t>(rank - 1);
        return true;
    }

    int64_t axis64 = axes->data[0]; // 只支持单轴
    if (axis64 < 0) axis64 += static_cast<int64_t>(rank);
    if (axis64 < 0 || axis64 >= static_cast<int64_t>(rank)) return false;

    axisOut = static_cast<int32_t>(axis64);
    return true;
}

ge::graphStatus LogSoftmaxV3Tiling::DoTiling()
{
    auto *shapeHandle = tilingCtx_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, shapeHandle);
    gert::Shape inputShape = shapeHandle->GetOriginShape();

    const size_t rank = static_cast<size_t>(inputShape.GetDimNum());
    if (rank == 0) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3: rank must > 0.");
        return ge::GRAPH_FAILED;
    }

    int32_t axis = -1;
    if (!GetAxisFromAttrs(rank, axis)) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3: cannot parse axes attr.");
        return ge::GRAPH_FAILED;
    }

    int64_t outerSize = 1;
    for (int32_t i = 0; i < axis; ++i) {
        int64_t d = inputShape.GetDim(i);
        if (!IsValidDim(d)) {
            OP_LOGE(tilingCtx_, "LogSoftmaxV3: invalid dim %ld at %d.", d, i);
            return ge::GRAPH_FAILED;
        }
        outerSize *= d;
    }

    int64_t axisSize = inputShape.GetDim(axis);
    if (!IsValidDim(axisSize)) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3: axis dim must > 0, got %ld.", axisSize);
        return ge::GRAPH_FAILED;
    }

    int64_t innerSize = 1;
    for (size_t i = static_cast<size_t>(axis) + 1; i < rank; ++i) {
        int64_t d = inputShape.GetDim(static_cast<int32_t>(i));
        if (!IsValidDim(d)) {
            OP_LOGE(tilingCtx_, "LogSoftmaxV3: invalid dim %ld at %zu.", d, i);
            return ge::GRAPH_FAILED;
        }
        innerSize *= d;
    }

    int64_t totalSize  = outerSize * axisSize * innerSize;
    int64_t totalLines = outerSize * innerSize;
    if (totalLines <= 0) totalLines = 1;

    auto platformInfo = platform_ascendc::PlatformAscendC(tilingCtx_->GetPlatformInfo());
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    uint32_t needCoreNum = static_cast<uint32_t>(std::min<int64_t>(totalLines, coreNum));
    if (needCoreNum == 0) needCoreNum = 1;

    LogSoftmaxV3TilingData *tilingData = tilingCtx_->GetTilingData<LogSoftmaxV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, tilingData);

    tilingData->totalSize   = totalSize;
    tilingData->outerSize   = outerSize;
    tilingData->axisSize    = axisSize;
    tilingData->innerSize   = innerSize;
    tilingData->needCoreNum = needCoreNum;
    tilingData->axis        = axis;

    tilingCtx_->SetBlockDim(needCoreNum);

    size_t *workspaceSizes = tilingCtx_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, workspaceSizes);
    workspaceSizes[0] = 0;

    OP_LOGD(tilingCtx_,
            "LogSoftmaxV3 tiling done. total=%ld outer=%ld axisSize=%ld inner=%ld lines=%ld cores=%u axis=%d",
            totalSize, outerSize, axisSize, innerSize, totalLines, needCoreNum, axis);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxV3Tiling::Run()
{
    auto ret = SetTilingKey();
    if (ret != ge::GRAPH_SUCCESS) return ret;
    return DoTiling();
}

static ge::graphStatus TilingLogSoftmaxV3(gert::TilingContext *context)
{
    LogSoftmaxV3Tiling obj(context);
    return obj.Run();
}

static ge::graphStatus TilingPrepare4LogSoftmaxV3([[maybe_unused]] gert::TilingParseContext *context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LogSoftmaxV3)
    .Tiling(TilingLogSoftmaxV3)
    .TilingParse<LogSoftmaxV3CompileInfo>(TilingPrepare4LogSoftmaxV3);

} // namespace optiling
