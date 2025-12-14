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

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_util.h"
#include "log/log.h"

#include <algorithm>
#include <cstdint>
#include <cstddef>

#include "../op_kernel/log_softmax_v3_tiling_data.h"
#include "../op_kernel/log_softmax_v3_tiling_key.h"

namespace optiling {

struct LogSoftmaxV3CompileInfo {};

constexpr uint64_t TILING_KEY_FP16 = 1;
constexpr uint64_t TILING_KEY_FP32 = 2;
constexpr uint64_t TILING_KEY_BF16 = 3;

class LogSoftmaxV3Tiling {
public:
    explicit LogSoftmaxV3Tiling(gert::TilingContext *context) : tilingCtx_(context) {}
    ge::graphStatus Run();

private:
    ge::graphStatus SetTilingKey();
    ge::graphStatus DoTiling();

private:
    gert::TilingContext *tilingCtx_{nullptr};
    ge::DataType dataType_{ge::DT_UNDEFINED};
};



ge::graphStatus LogSoftmaxV3Tiling::SetTilingKey()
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
        OP_LOGE(tilingCtx_, "LogSoftmaxV3 only supports fp16/fp32/bf16.");
        return ge::GRAPH_FAILED;
    }

    tilingCtx_->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static inline bool IsValidDim(int64_t d) { return d > 0; }
namespace {
// SFINAE: 兼容不同版本 RuntimeAttrs 是否有 GetAttrSize
template <typename Attrs>
static auto TryGetAttrSize(const Attrs* a, size_t idx, int)
    -> decltype(a->GetAttrSize(idx), size_t{}) {
    return a->GetAttrSize(idx);
}
template <typename Attrs>
static size_t TryGetAttrSize(const Attrs*, size_t, long) { return 0; }

// 判断一个 candidate 是否像 axis
static inline bool IsAxisCandidate(int64_t v, size_t rank)
{
    return (v >= -static_cast<int64_t>(rank)) && (v < static_cast<int64_t>(rank));
}

template <typename Attrs>
static bool ExtractAxisFromOneIndex(const Attrs* attrs, size_t idx, size_t rank, int32_t& axisOut)
{
    if (attrs == nullptr || rank == 0) return false;

    // 先按 int64
    if (const int64_t* p64 = attrs->template GetAttrPointer<int64_t>(idx)) {
        size_t bytes  = TryGetAttrSize(attrs, idx, 0);
        size_t elemCnt = (bytes > 0) ? (bytes / sizeof(int64_t)) : 0;

        int64_t cand = p64[0];

        // ✅ 兼容 listint: [len, axis] / [axis]
        if (elemCnt >= 2) {
            int64_t maybeLen  = p64[0];
            int64_t maybeAxis = p64[1];
            if (maybeLen >= 1 && maybeLen <= static_cast<int64_t>(rank) && IsAxisCandidate(maybeAxis, rank)) {
                cand = maybeAxis;
            }
        } else {
            // elemCnt 不可得时，也尝试 p64[1]
            if (!IsAxisCandidate(cand, rank) && IsAxisCandidate(p64[1], rank)) {
                cand = p64[1];
            }
        }

        if (!IsAxisCandidate(cand, rank)) return false;

        int32_t axis = static_cast<int32_t>(cand);
        if (axis < 0) axis += static_cast<int32_t>(rank);
        if (axis < 0 || axis >= static_cast<int32_t>(rank)) return false;

        axisOut = axis;
        return true;
    }

    // 再按 int32
    if (const int32_t* p32 = attrs->template GetAttrPointer<int32_t>(idx)) {
        int64_t cand = static_cast<int64_t>(p32[0]);
        if (!IsAxisCandidate(cand, rank)) return false;

        int32_t axis = static_cast<int32_t>(cand);
        if (axis < 0) axis += static_cast<int32_t>(rank);
        if (axis < 0 || axis >= static_cast<int32_t>(rank)) return false;

        axisOut = axis;
        return true;
    }

    return false;
}

template <typename Attrs>
static bool GetAxisFromAttrsAutoIndex(const Attrs* attrs, size_t rank, int32_t& axisOut)
{
    // 一般这种 op attr 很少，扫 8~16 个足够
    constexpr size_t MAX_SCAN = 16;
    for (size_t i = 0; i < MAX_SCAN; ++i) {
        if (ExtractAxisFromOneIndex(attrs, i, rank, axisOut)) {
            return true;
        }
    }
    return false;
}
} // anonymous namespace

ge::graphStatus LogSoftmaxV3Tiling::DoTiling()
{
    // 1) 输入 shape
    auto *shapeHandle = tilingCtx_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, shapeHandle);
    gert::Shape inputShape = shapeHandle->GetOriginShape();

    const size_t rank = static_cast<size_t>(inputShape.GetDimNum());
    if (rank == 0) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3: rank must > 0.");
        return ge::GRAPH_FAILED;
    }

    // 2) attrs：axes(listint)
    auto *attrs = tilingCtx_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, attrs);

    int32_t axis = -1;
    if (!GetAxisFromAttrsAutoIndex(attrs, rank, axis)) {
        OP_LOGE(tilingCtx_, "LogSoftmaxV3: cannot parse axis from attrs.");
        return ge::GRAPH_FAILED;
    }


    // 3) outer/axis/inner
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

    // 4) core 分配
    auto platformInfo = platform_ascendc::PlatformAscendC(tilingCtx_->GetPlatformInfo());
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    uint32_t needCoreNum = static_cast<uint32_t>(std::min<int64_t>(totalLines, coreNum));
    if (needCoreNum == 0) needCoreNum = 1;

    // 5) 写 tiling data
    LogSoftmaxV3TilingData *tilingData = tilingCtx_->GetTilingData<LogSoftmaxV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingCtx_, tilingData);

    tilingData->totalSize   = totalSize;
    tilingData->outerSize   = outerSize;
    tilingData->axisSize    = axisSize;
    tilingData->innerSize   = innerSize;
    tilingData->needCoreNum = needCoreNum;
    tilingData->axis        = axis;

    tilingCtx_->SetBlockDim(needCoreNum);

    // workspace = 0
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
