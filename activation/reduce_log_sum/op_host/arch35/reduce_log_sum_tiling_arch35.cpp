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
 * \file reduce_log_sum_tiling_arch35.cpp
 * \brief ReduceLogSum tiling implementation for arch35 (Ascend950)
 *
 * Complete tiling algorithm following reduce-normal-pattern-design.md.
 * Steps:
 *   1. GetPlatformInfo — coreNum, ubSize, blockSize, cacheLineSize
 *   2. ParseAxesTensor — empty -> all-reduce, normalize negative, dedup
 *   3. Pattern preprocessing — drop-size-1, fuse, pad-leading-A, pad-ARA
 *   4. Empty tensor detection — EMPTY_A (usedCoreNum=0), EMPTY_R (chunked output)
 *   5. UB partitioning — ComputeUbFactorTailR / ComputeUbFactorTailA
 *   6. Multi-core splitting — aLoopCntTotal, big/small core balance
 *   7. Fill TilingData, SetTilingKey, SetBlockDim, SetWorkspace(0)
 *   8. OP_LOGI dump all fields
 */

#include "reduce_log_sum_tiling_arch35.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"
#include "util/platform_util.h"

// Kernel-side tiling data and tiling key structs
#include "op_kernel/arch35/reduce_log_sum_tiling_data.h"
#include "op_kernel/arch35/reduce_log_sum_tiling_key.h"

using namespace ge;

namespace optiling {

// ─── Input/output index constants (match op_def order) ───
static constexpr int64_t kInputXIdxHost = 0;
static constexpr int64_t kInputAxesIdxHost = 1;

// ─── Utility functions ───

static inline int64_t CeilDiv(int64_t a, int64_t b)
{
    if (b <= 0)
        return a;
    return (a + b - 1) / b;
}

static inline int64_t FloorDiv(int64_t a, int64_t b)
{
    if (b <= 0)
        return a;
    return a / b;
}

static inline int64_t CeilAlign(int64_t x, int64_t align)
{
    if (align <= 0)
        return x;
    return (x + align - 1) / align * align;
}

static inline int64_t FloorAlign(int64_t x, int64_t align)
{
    if (align <= 0)
        return x;
    return (x / align) * align;
}

// ─── AxisInfo for pattern preprocessing ───

struct AxisInfo {
    int64_t shape;
    int64_t stride;
    bool isR;
};

struct TilingState {
    // Platform info
    int64_t coreNum;
    uint64_t ubSize;
    int64_t blockSize;
    int64_t cacheLineSize;
    int64_t dtypeSize;
    int64_t bsElem;

    // Pattern state
    std::vector<AxisInfo> axes;
    int64_t axisNum;
    bool isTailR;

    // Axis arrays
    int64_t axisShape[REDUCE_LOG_SUM_MAX_AXIS];
    int64_t axisStride[REDUCE_LOG_SUM_MAX_AXIS];

    // UB partition
    int32_t aSplitAxisIdx;
    int32_t rSplitAxisIdx;
    int64_t aUbFactor;
    int64_t aUbFactorAlign;
    int64_t rUbFactor;
    int64_t rUbFactorAlign;
    int64_t innerAProd;
    int64_t innerAProdAlign;
    int64_t innerRProd;
    int64_t innerRProdAlign;

    // Multi-core
    int64_t aLoopCntTotal;
    int64_t aSplitChunkCnt;
    int64_t outerAProd;
    int64_t aBigCoreLoopCnt;
    int64_t aSmallCoreLoopCnt;
    int32_t aBigCoreCnt;
    int32_t usedCoreNum;

    // R loop
    int64_t rLoopCntTotal;

    // UB budget (intermediate)
    int64_t ubAvailable;
    int64_t aUnit;
    int64_t aOnlyBytes;
    int64_t bytesPerRElem;
    int64_t rIMax;

    // Derived
    int64_t totalA;
    int64_t cacheLineSizeElem;
};

// ─── Axis helpers ───

static int64_t LastAAxisIdx(const std::vector<AxisInfo>& axes)
{
    for (int64_t i = static_cast<int64_t>(axes.size()) - 1; i >= 0; i--) {
        if (!axes[i].isR)
            return i;
    }
    return -1;
}

static int64_t LastRAxisIdx(const std::vector<AxisInfo>& axes)
{
    for (int64_t i = static_cast<int64_t>(axes.size()) - 1; i >= 0; i--) {
        if (axes[i].isR)
            return i;
    }
    return -1;
}

static int64_t PrevAAxisIdx(const std::vector<AxisInfo>& axes, int64_t currentA)
{
    for (int64_t i = currentA - 1; i >= 0; i--) {
        if (!axes[i].isR)
            return i;
    }
    return -1;
}

static int64_t PrevRAxisIdx(const std::vector<AxisInfo>& axes, int64_t currentR)
{
    for (int64_t i = currentR - 1; i >= 0; i--) {
        if (axes[i].isR)
            return i;
    }
    return -1;
}

// ─── Step 1: GetPlatformInfo ───

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, TilingState& state)
{
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    state.coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(state.coreNum == 0, OP_LOGE(context, "GetCoreNumAiv returned 0"), return GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "GetCoreMemSize(UB) returned 0"), return GRAPH_FAILED);
    state.ubSize = ubSize;

    state.blockSize = Ops::Base::GetUbBlockSize(context);
    OP_CHECK_IF(state.blockSize == 0, OP_LOGE(context, "GetUbBlockSize returned 0"), return GRAPH_FAILED);
    state.bsElem = state.blockSize / static_cast<int64_t>(sizeof(float));

    state.cacheLineSize = Ops::Base::GetCacheLineSize(context);
    OP_CHECK_IF(state.cacheLineSize == 0, OP_LOGE(context, "GetCacheLineSize returned 0"), return GRAPH_FAILED);

    state.ubAvailable = static_cast<int64_t>(state.ubSize) - kReduceLogSumCacheBufBytes;
    if (state.ubAvailable <= 0) {
        OP_LOGE(context, "ubAvailable=%ld <= 0 after subtracting cacheBuf", state.ubAvailable);
        return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
}

// ─── Step 2: ParseAxesTensor ───

static ge::graphStatus ParseAxesTensor(gert::TilingContext* context, TilingState& state, std::vector<int64_t>& axesOut)
{
    auto inputAxesShape = context->GetInputShape(kInputAxesIdxHost);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputAxesShape);
    auto axesStorageShape = inputAxesShape->GetStorageShape();
    int64_t axesNum = static_cast<int64_t>(axesStorageShape.GetShapeSize());

    auto xShape = context->GetInputShape(kInputXIdxHost);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto xStorageShape = xShape->GetStorageShape();
    int64_t xRank = static_cast<int64_t>(xStorageShape.GetDimNum());

    if (axesNum == 0) {
        // Empty axes -> all-reduce [0..rank-1]
        axesOut.resize(xRank);
        for (int64_t i = 0; i < xRank; i++) {
            axesOut[i] = i;
        }
        return GRAPH_SUCCESS;
    }

    const gert::Tensor* axesTensor = context->GetInputTensor(kInputAxesIdxHost);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesTensor);

    ge::DataType axesDtype = axesTensor->GetDataType();
    std::set<int64_t> seen;

    if (axesDtype == ge::DT_INT32) {
        const int32_t* data = static_cast<const int32_t*>(axesTensor->GetData());
        OP_CHECK_NULL_WITH_CONTEXT(context, data);
        for (int64_t i = 0; i < axesNum; i++) {
            int64_t v = static_cast<int64_t>(data[i]);
            if (v < -xRank || v >= xRank) {
                OP_LOGE(context, "Axis %ld out of range [-%ld, %ld]", v, xRank, xRank - 1);
                return GRAPH_FAILED;
            }
            if (v < 0)
                v += xRank;
            if (seen.count(v) > 0) {
                OP_LOGE(context, "Duplicate axis %ld", v);
                return GRAPH_FAILED;
            }
            seen.insert(v);
            axesOut.push_back(v);
        }
    } else if (axesDtype == ge::DT_INT64) {
        const int64_t* data = static_cast<const int64_t*>(axesTensor->GetData());
        OP_CHECK_NULL_WITH_CONTEXT(context, data);
        for (int64_t i = 0; i < axesNum; i++) {
            int64_t v = data[i];
            if (v < -xRank || v >= xRank) {
                OP_LOGE(context, "Axis %ld out of range [-%ld, %ld]", v, xRank, xRank - 1);
                return GRAPH_FAILED;
            }
            if (v < 0)
                v += xRank;
            if (seen.count(v) > 0) {
                OP_LOGE(context, "Duplicate axis %ld", v);
                return GRAPH_FAILED;
            }
            seen.insert(v);
            axesOut.push_back(v);
        }
    } else {
        OP_LOGE(context, "Unsupported axes dtype %d", static_cast<int>(axesDtype));
        return GRAPH_FAILED;
    }

    return GRAPH_SUCCESS;
}

// ─── Step 3: Pattern preprocessing ───

static ge::graphStatus BuildAxisInfo(gert::TilingContext* context, TilingState& state,
                                     const std::vector<int64_t>& axesList, std::vector<AxisInfo>& axesOut)
{
    auto xShape = context->GetInputShape(kInputXIdxHost);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto xStorageShape = xShape->GetStorageShape();
    int64_t rank = static_cast<int64_t>(xStorageShape.GetDimNum());

    std::vector<bool> isReduce(rank, false);
    for (int64_t ax : axesList) {
        isReduce[ax] = true;
    }

    // Compute strides (row-major contiguous: innermost stride = 1)
    std::vector<int64_t> strides(rank, 1);
    for (int64_t i = rank - 2; i >= 0; i--) {
        strides[i] = strides[i + 1] * static_cast<int64_t>(xStorageShape.GetDim(i + 1));
    }

    axesOut.clear();
    for (int64_t i = 0; i < rank; i++) {
        AxisInfo ai;
        ai.shape = static_cast<int64_t>(xStorageShape.GetDim(i));
        ai.stride = strides[i];
        ai.isR = isReduce[i];
        axesOut.push_back(ai);
    }

    return GRAPH_SUCCESS;
}

static void DropSizeOneAxes(std::vector<AxisInfo>& axes)
{
    std::vector<AxisInfo> result;
    for (const auto& ax : axes) {
        if (ax.shape != 1) {
            result.push_back(ax);
        }
    }
    // Keep placeholder A=1 if all removed
    if (result.empty()) {
        AxisInfo placeholder;
        placeholder.shape = 1;
        placeholder.stride = 1;
        placeholder.isR = false;
        result.push_back(placeholder);
    }
    axes = std::move(result);
}

static void FuseAxes(std::vector<AxisInfo>& axes)
{
    if (axes.empty())
        return;
    std::vector<AxisInfo> result;
    result.push_back(axes[0]);
    for (size_t i = 1; i < axes.size(); i++) {
        AxisInfo& last = result.back();
        if (last.isR == axes[i].isR) {
            last.shape *= axes[i].shape;
            // Keep outermost stride
        } else {
            result.push_back(axes[i]);
        }
    }
    axes = std::move(result);
}

static void PadLeadingOneA(std::vector<AxisInfo>& axes)
{
    if (axes.empty())
        return;
    if (axes[0].isR) {
        AxisInfo leadingA;
        leadingA.shape = 1;
        leadingA.stride = 0;
        leadingA.isR = false;
        axes.insert(axes.begin(), leadingA);
    }
}

static void PadAraIfPureA(std::vector<AxisInfo>& axes)
{
    if (axes.empty())
        return;
    bool hasR = false;
    for (const auto& ax : axes) {
        if (ax.isR) {
            hasR = true;
            break;
        }
    }
    if (!hasR) {
        AxisInfo aOne, rOne;
        aOne.shape = 1;
        aOne.stride = 0;
        aOne.isR = false;
        rOne.shape = 1;
        rOne.stride = 0;
        rOne.isR = true;
        axes.insert(axes.begin(), {aOne, rOne});
    }
}

static ge::graphStatus PreprocessPattern(gert::TilingContext* context, TilingState& state,
                                         const std::vector<int64_t>& axesList)
{
    std::vector<AxisInfo> axes;
    OP_CHECK_IF(BuildAxisInfo(context, state, axesList, axes) != GRAPH_SUCCESS,
                OP_LOGE(context, "BuildAxisInfo failed"), return GRAPH_FAILED);

    DropSizeOneAxes(axes);
    FuseAxes(axes);
    PadLeadingOneA(axes);
    PadAraIfPureA(axes);

    int64_t axisNum = static_cast<int64_t>(axes.size());
    if (axisNum < 2 || axisNum > REDUCE_LOG_SUM_MAX_AXIS) {
        OP_LOGE(context, "Invalid axisNum %ld after preprocessing (expected 2..%d)", axisNum, REDUCE_LOG_SUM_MAX_AXIS);
        return GRAPH_FAILED;
    }

    state.axes = axes;
    state.axisNum = axisNum;
    state.isTailR = (axisNum % 2 == 0);

    // Fill axisShape/axisStride arrays and recompute strides from innermost outward
    int64_t innerProd = 1;
    for (int64_t i = axisNum - 1; i >= 0; i--) {
        state.axisShape[i] = axes[i].shape;
        state.axisStride[i] = innerProd;
        innerProd *= axes[i].shape;
    }
    // Fill remaining with 1/0
    for (int64_t i = axisNum; i < REDUCE_LOG_SUM_MAX_AXIS; i++) {
        state.axisShape[i] = 1;
        state.axisStride[i] = 0;
    }

    // Compute totalA
    state.totalA = 1;
    for (int64_t i = 0; i < axisNum; i++) {
        if (!axes[i].isR) {
            state.totalA *= axes[i].shape;
        }
    }

    return GRAPH_SUCCESS;
}

// ─── Step 4: Empty tensor detection ───

static bool DetectEmptyTensor(const TilingState& state, bool& isEmptyA, bool& isEmptyR)
{
    isEmptyA = false;
    isEmptyR = false;
    bool anyRZero = false;
    for (int64_t i = 0; i < state.axisNum; i++) {
        if (state.axisShape[i] == 0) {
            if (!state.axes[i].isR) {
                isEmptyA = true;
                return true;
            }
            anyRZero = true;
        }
    }
    if (anyRZero) {
        isEmptyR = true;
        return true;
    }
    return false;
}

static ge::graphStatus FillEmptyATilingData(gert::TilingContext* context, const TilingState& state)
{
    ReduceLogSumTilingData* tiling = context->GetTilingData<ReduceLogSumTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    (void)memset_s(tiling, sizeof(ReduceLogSumTilingData), 0, sizeof(ReduceLogSumTilingData));

    tiling->axisNum = static_cast<int32_t>(state.axisNum);
    tiling->usedCoreNum = 0;

    context->SetBlockDim(1);
    context->SetTilingKey(GET_TPL_TILING_KEY(REDUCE_LOG_SUM_EMPTY_TAILA));

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;

    OP_LOGI(context, "EMPTY_A: usedCoreNum=0, SetBlockDim=1, tilingKey=EMPTY_TAILA");
    return GRAPH_SUCCESS;
}

static ge::graphStatus ComputeEmptyRTiling(gert::TilingContext* context, TilingState& state)
{
    // Compute aTotal (product of all A axes)
    int64_t aTotal = 1;
    for (int64_t i = 0; i < state.axisNum; i++) {
        if (!state.axes[i].isR) {
            aTotal *= state.axisShape[i];
        }
    }

    // Chunk size: 4KB min, 64KB max
    int64_t maxChunkBytes = 64 * 1024;
    int64_t minChunkBytes = 4 * 1024;
    int64_t targetChunkSize = aTotal * state.dtypeSize;
    int64_t aUbFactor, chunkCnt;

    if (targetChunkSize <= maxChunkBytes) {
        aUbFactor = aTotal;
        chunkCnt = 1;
    } else {
        int64_t maxChunkElems = maxChunkBytes / state.dtypeSize;
        aUbFactor = std::min(maxChunkElems, aTotal);
        int64_t minChunkElems = minChunkBytes / state.dtypeSize;
        if (aUbFactor < minChunkElems && aTotal > minChunkElems) {
            aUbFactor = minChunkElems;
        }
        chunkCnt = CeilDiv(aTotal, aUbFactor);
    }

    // Multi-core split
    if (state.coreNum > 0) {
        int64_t aSmallCoreLoopCnt = chunkCnt / state.coreNum;
        int64_t aBigCoreCnt = chunkCnt % state.coreNum;
        int64_t aBigCoreLoopCnt = aSmallCoreLoopCnt + (aBigCoreCnt > 0 ? 1 : 0);
        int32_t usedCoreNum = (aSmallCoreLoopCnt > 0) ? static_cast<int32_t>(state.coreNum) :
                                                        static_cast<int32_t>(aBigCoreCnt);
        if (usedCoreNum == 0)
            usedCoreNum = 1;

        ReduceLogSumTilingData* tiling = context->GetTilingData<ReduceLogSumTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        (void)memset_s(tiling, sizeof(ReduceLogSumTilingData), 0, sizeof(ReduceLogSumTilingData));

        tiling->axisNum = static_cast<int32_t>(state.axisNum);
        tiling->axisShape[0] = aTotal;
        tiling->aUbFactor = aUbFactor;
        tiling->aLoopCntTotal = chunkCnt;
        tiling->aSplitChunkCnt = chunkCnt;
        tiling->aBigCoreLoopCnt = aBigCoreLoopCnt;
        tiling->aSmallCoreLoopCnt = aSmallCoreLoopCnt;
        tiling->aBigCoreCnt = static_cast<int32_t>(aBigCoreCnt);
        tiling->usedCoreNum = usedCoreNum;
        tiling->postReduceUbSize = CeilAlign(aUbFactor * state.dtypeSize, state.blockSize);
        tiling->tmpBufUbSize = CeilAlign(aUbFactor * static_cast<int64_t>(sizeof(float)), state.blockSize);
        tiling->cacheBufUbSize = 0;

        context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
        context->SetTilingKey(GET_TPL_TILING_KEY(REDUCE_LOG_SUM_EMPTY_TAILA));

        size_t* workspace = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
        workspace[0] = 0;

        OP_LOGI(context, "EMPTY_R: aTotal=%ld, aUbFactor=%ld, chunkCnt=%ld, usedCoreNum=%d", aTotal, aUbFactor,
                chunkCnt, usedCoreNum);
        OP_LOGI(context, "TilingData(EMPTY_R): axisNum=%d, axisShape[0]=%ld, aUbFactor=%ld", tiling->axisNum,
                tiling->axisShape[0], tiling->aUbFactor);
    }

    return GRAPH_SUCCESS;
}

// ─── Step 5a: ComputeUbFactorTailR ───

static ge::graphStatus ComputeUbFactorTailR(gert::TilingContext* context, TilingState& state)
{
    int64_t lastA = LastAAxisIdx(state.axes);
    int64_t lastR = LastRAxisIdx(state.axes);
    if (lastA < 0 || lastR < 0) {
        OP_LOGE(context, "TailR: Cannot find A/R axes");
        return GRAPH_FAILED;
    }

    // Step 1: Determine aSplitAxisIdx and aUbFactor
    int64_t maxInnerAInitElem = state.cacheLineSize / state.dtypeSize;
    int64_t atmp = std::min(maxInnerAInitElem, CeilDiv(state.totalA, state.coreNum));
    if (atmp < 1)
        atmp = 1;

    state.innerAProd = 1;
    state.innerAProdAlign = 1;
    state.aSplitAxisIdx = static_cast<int32_t>(lastA);

    while (state.axisShape[state.aSplitAxisIdx] * state.innerAProdAlign < atmp) {
        int64_t prevA = PrevAAxisIdx(state.axes, state.aSplitAxisIdx);
        if (prevA < 0)
            break;
        // Tail-R: LastA is NOT burst tail (R is burst tail), no CeilAlign
        state.innerAProdAlign *= state.axisShape[state.aSplitAxisIdx];
        state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
        state.aSplitAxisIdx = static_cast<int32_t>(prevA);
    }

    state.aUbFactor = CeilDiv(atmp, state.innerAProdAlign);
    state.aUbFactor = std::min(state.aUbFactor, state.axisShape[state.aSplitAxisIdx]);
    state.aUbFactorAlign = state.aUbFactor; // Tail-R: A is not burst tail

    // Step 2: Determine rSplitAxisIdx and rUbFactor
    state.aUnit = state.aUbFactorAlign * state.innerAProdAlign;
    state.aOnlyBytes = kReduceLogSumNumOut * state.aUnit * state.dtypeSize;
    state.bytesPerRElem = (kReduceLogSumPreInDbDepth * kReduceLogSumNumPreReuse) * state.dtypeSize +
                          2 * static_cast<int64_t>(sizeof(float));
    state.rIMax = (state.ubAvailable - state.aOnlyBytes) / (state.aUnit * state.bytesPerRElem);
    if (state.rIMax < 1) {
        OP_LOGE(context, "TailR: rIMax=%ld < 1, UB exhausted", state.rIMax);
        return GRAPH_FAILED;
    }

    state.innerRProd = 1;
    state.innerRProdAlign = 1;
    state.rSplitAxisIdx = static_cast<int32_t>(lastR);

    // Climb from inner R outward
    while (state.axisShape[state.rSplitAxisIdx] * state.innerRProdAlign <= state.rIMax) {
        int64_t prevR = PrevRAxisIdx(state.axes, state.rSplitAxisIdx);
        if (prevR < 0)
            break;

        if (state.rSplitAxisIdx == lastR) {
            state.innerRProdAlign *= CeilAlign(state.axisShape[state.rSplitAxisIdx], state.bsElem);
            state.innerRProd *= state.axisShape[state.rSplitAxisIdx];
        } else {
            state.innerRProdAlign *= state.axisShape[state.rSplitAxisIdx];
            state.innerRProd *= state.axisShape[state.rSplitAxisIdx];
        }
        state.rSplitAxisIdx = static_cast<int32_t>(prevR);
    }

    // Handle current rSplit
    if (state.rSplitAxisIdx == lastR) {
        state.innerRProdAlign *= CeilAlign(state.axisShape[state.rSplitAxisIdx], state.bsElem);
        state.innerRProd *= state.axisShape[state.rSplitAxisIdx];
    } else {
        state.innerRProdAlign *= state.axisShape[state.rSplitAxisIdx];
        state.innerRProd *= state.axisShape[state.rSplitAxisIdx];
    }

    state.rUbFactor = state.rIMax / state.innerRProdAlign;
    state.rUbFactor = std::min(state.rUbFactor, state.axisShape[state.rSplitAxisIdx]);

    // FloorAlign when split on burst tail and partial
    if (state.rSplitAxisIdx == lastR && state.rUbFactor < state.axisShape[state.rSplitAxisIdx]) {
        state.rUbFactor = FloorAlign(state.rUbFactor, state.bsElem);
        if (state.rUbFactor == 0) {
            OP_LOGE(context, "TailR: rUbFactor FloorAlign to 0");
            return GRAPH_FAILED;
        }
    }

    // rUbFactorAlign
    if (state.rSplitAxisIdx == lastR) {
        state.rUbFactorAlign = CeilAlign(state.rUbFactor, state.bsElem);
    } else {
        state.rUbFactorAlign = state.rUbFactor;
    }

    // Step 3: Expand A if R fully loaded
    bool rFullyLoaded = (state.rUbFactor == state.axisShape[state.rSplitAxisIdx]);
    bool noMoreOuterR = true;
    if (state.rSplitAxisIdx >= 1) {
        int64_t pr = PrevRAxisIdx(state.axes, state.rSplitAxisIdx);
        noMoreOuterR = (pr < 0);
    }

    if (rFullyLoaded && noMoreOuterR) {
        int64_t rPadded = state.rUbFactorAlign * state.innerRProdAlign;
        int64_t coeff = rPadded * state.bytesPerRElem + kReduceLogSumNumOut * state.dtypeSize;
        if (coeff > 0) {
            int64_t atmpNew = state.ubAvailable / coeff;
            atmpNew = std::min(atmpNew, state.totalA);
            atmpNew = std::min(atmpNew,
                               static_cast<int64_t>(kReduceLogSumCacheBufBytes) / static_cast<int64_t>(sizeof(float)));
            if (atmpNew > state.aUbFactor * state.innerAProdAlign) {
                // Redo A climb
                state.innerAProd = 1;
                state.innerAProdAlign = 1;
                state.aSplitAxisIdx = static_cast<int32_t>(lastA);
                while (state.axisShape[state.aSplitAxisIdx] * state.innerAProdAlign < atmpNew) {
                    int64_t prevA = PrevAAxisIdx(state.axes, state.aSplitAxisIdx);
                    if (prevA < 0)
                        break;
                    state.innerAProdAlign *= state.axisShape[state.aSplitAxisIdx];
                    state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
                    state.aSplitAxisIdx = static_cast<int32_t>(prevA);
                }
                int64_t aTotalUb = std::min(atmpNew / state.innerAProdAlign, state.axisShape[state.aSplitAxisIdx]);
                if (aTotalUb < 1)
                    return GRAPH_FAILED;
                // Tail-R: aSplit NOT burst tail
                state.aUbFactor = aTotalUb;
                state.aUbFactorAlign = aTotalUb;
            }
        }
    }

    return GRAPH_SUCCESS;
}

// ─── Step 5b: ComputeUbFactorTailA ───

static ge::graphStatus ComputeUbFactorTailA(gert::TilingContext* context, TilingState& state)
{
    int64_t lastA = LastAAxisIdx(state.axes);
    int64_t lastR = LastRAxisIdx(state.axes);
    if (lastA < 0 || lastR < 0) {
        OP_LOGE(context, "TailA: Cannot find A/R axes");
        return GRAPH_FAILED;
    }

    // Step 1: Determine aSplitAxisIdx and aUbFactor (atmp = cacheLineSize / DT_size)
    int64_t atmp = state.cacheLineSize / state.dtypeSize;
    if (atmp < 1)
        atmp = 1;

    state.innerAProd = 1;
    state.innerAProdAlign = 1;
    state.aSplitAxisIdx = static_cast<int32_t>(lastA);

    while (state.axisShape[state.aSplitAxisIdx] * state.innerAProdAlign < atmp) {
        int64_t prevA = PrevAAxisIdx(state.axes, state.aSplitAxisIdx);
        if (prevA < 0)
            break;

        if (state.aSplitAxisIdx == lastA) {
            state.innerAProdAlign *= CeilAlign(state.axisShape[state.aSplitAxisIdx], state.bsElem);
            state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
        } else {
            state.innerAProdAlign *= state.axisShape[state.aSplitAxisIdx];
            state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
        }
        state.aSplitAxisIdx = static_cast<int32_t>(prevA);
    }

    // Handle current aSplit
    bool aSplitIsLastA = (state.aSplitAxisIdx == lastA);
    if (aSplitIsLastA) {
        state.innerAProdAlign *= CeilAlign(state.axisShape[state.aSplitAxisIdx], state.bsElem);
        state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
    } else {
        state.innerAProdAlign *= state.axisShape[state.aSplitAxisIdx];
        state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
    }

    state.aUbFactor = CeilDiv(atmp, state.innerAProdAlign);
    state.aUbFactor = std::min(state.aUbFactor, state.axisShape[state.aSplitAxisIdx]);

    if (aSplitIsLastA) {
        state.aUbFactorAlign = CeilAlign(state.aUbFactor, state.bsElem);
    } else {
        state.aUbFactorAlign = state.aUbFactor;
    }

    // Step 2: Determine rSplitAxisIdx and rUbFactor
    state.aUnit = state.aUbFactorAlign * state.innerAProdAlign;
    state.aOnlyBytes = kReduceLogSumNumOut * state.aUnit * state.dtypeSize;
    state.bytesPerRElem = (kReduceLogSumPreInDbDepth * kReduceLogSumNumPreReuse) * state.dtypeSize +
                          2 * static_cast<int64_t>(sizeof(float));
    state.rIMax = (state.ubAvailable - state.aOnlyBytes) / (state.aUnit * state.bytesPerRElem);
    if (state.rIMax < 1) {
        OP_LOGE(context, "TailA: rIMax=%ld < 1, UB exhausted", state.rIMax);
        return GRAPH_FAILED;
    }

    state.innerRProd = 1;
    state.innerRProdAlign = 1;
    state.rSplitAxisIdx = static_cast<int32_t>(lastR);

    while (state.axisShape[state.rSplitAxisIdx] * state.innerRProdAlign <= state.rIMax) {
        int64_t prevR = PrevRAxisIdx(state.axes, state.rSplitAxisIdx);
        if (prevR < 0)
            break;
        // Tail-A: R is not burst tail, no CeilAlign
        state.innerRProdAlign *= state.axisShape[state.rSplitAxisIdx];
        state.innerRProd *= state.axisShape[state.rSplitAxisIdx];
        state.rSplitAxisIdx = static_cast<int32_t>(prevR);
    }

    state.innerRProdAlign *= state.axisShape[state.rSplitAxisIdx];
    state.innerRProd *= state.axisShape[state.rSplitAxisIdx];

    state.rUbFactor = state.rIMax / state.innerRProdAlign;
    state.rUbFactor = std::min(state.rUbFactor, state.axisShape[state.rSplitAxisIdx]);
    state.rUbFactorAlign = state.rUbFactor; // Tail-A: R not burst tail

    // Step 3: Expand A if R fully loaded
    bool rFullyLoaded = (state.rUbFactor == state.axisShape[state.rSplitAxisIdx]);
    bool noMoreOuterR = true;
    if (state.rSplitAxisIdx >= 1) {
        int64_t pr = PrevRAxisIdx(state.axes, state.rSplitAxisIdx);
        noMoreOuterR = (pr < 0);
    }

    if (rFullyLoaded && noMoreOuterR) {
        int64_t rPadded = state.rUbFactorAlign * state.innerRProdAlign;
        int64_t coeff = rPadded * state.bytesPerRElem + kReduceLogSumNumOut * state.dtypeSize;
        if (coeff > 0) {
            int64_t atmpNew = state.ubAvailable / coeff;
            atmpNew = std::min(atmpNew, state.totalA);
            atmpNew = std::min(atmpNew,
                               static_cast<int64_t>(kReduceLogSumCacheBufBytes) / static_cast<int64_t>(sizeof(float)));

            if (atmpNew > state.aUbFactor * state.innerAProdAlign) {
                // Redo A climb
                state.innerAProd = 1;
                state.innerAProdAlign = 1;
                state.aSplitAxisIdx = static_cast<int32_t>(lastA);
                while (state.axisShape[state.aSplitAxisIdx] * state.innerAProdAlign < atmpNew) {
                    int64_t prevA = PrevAAxisIdx(state.axes, state.aSplitAxisIdx);
                    if (prevA < 0)
                        break;
                    if (state.aSplitAxisIdx == lastA) {
                        state.innerAProdAlign *= CeilAlign(state.axisShape[state.aSplitAxisIdx], state.bsElem);
                        state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
                    } else {
                        state.innerAProdAlign *= state.axisShape[state.aSplitAxisIdx];
                        state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
                    }
                    state.aSplitAxisIdx = static_cast<int32_t>(prevA);
                }

                bool newIsLastA = (state.aSplitAxisIdx == lastA);
                if (newIsLastA) {
                    state.innerAProdAlign *= CeilAlign(state.axisShape[state.aSplitAxisIdx], state.bsElem);
                    state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
                } else {
                    state.innerAProdAlign *= state.axisShape[state.aSplitAxisIdx];
                    state.innerAProd *= state.axisShape[state.aSplitAxisIdx];
                }

                int64_t aTotalUb = atmpNew / state.innerAProdAlign;
                aTotalUb = std::min(aTotalUb, state.axisShape[state.aSplitAxisIdx]);
                if (aTotalUb < 1)
                    return GRAPH_FAILED;

                if (newIsLastA) {
                    int64_t aFloor = FloorAlign(aTotalUb, state.bsElem);
                    if (aFloor == 0)
                        return GRAPH_FAILED;
                    state.aUbFactor = aFloor;
                    state.aUbFactorAlign = CeilAlign(aFloor, state.bsElem);
                } else {
                    state.aUbFactor = aTotalUb;
                    state.aUbFactorAlign = aTotalUb;
                }
            }
        }
    }

    return GRAPH_SUCCESS;
}

// ─── Step 6: Multi-core splitting ───

static void ComputeMultiCoreSplit(TilingState& state)
{
    state.aSplitChunkCnt = CeilDiv(state.axisShape[state.aSplitAxisIdx], state.aUbFactor);

    state.outerAProd = 1;
    for (int64_t i = 0; i < state.aSplitAxisIdx; i++) {
        if (!state.axes[i].isR) {
            state.outerAProd *= state.axisShape[i];
        }
    }

    state.aLoopCntTotal = state.outerAProd * state.aSplitChunkCnt;

    if (state.coreNum > 0) {
        state.aSmallCoreLoopCnt = state.aLoopCntTotal / state.coreNum;
        state.aBigCoreCnt = static_cast<int32_t>(state.aLoopCntTotal % state.coreNum);
        state.aBigCoreLoopCnt = state.aSmallCoreLoopCnt + (state.aBigCoreCnt > 0 ? 1 : 0);
        state.usedCoreNum = (state.aSmallCoreLoopCnt > 0) ? static_cast<int32_t>(state.coreNum) : state.aBigCoreCnt;
    } else {
        state.aSmallCoreLoopCnt = state.aLoopCntTotal;
        state.aBigCoreCnt = 0;
        state.aBigCoreLoopCnt = state.aLoopCntTotal;
        state.usedCoreNum = 1;
    }
    if (state.usedCoreNum == 0)
        state.usedCoreNum = 1;
}

// ─── Step 7: Compute rLoopCntTotal ───

static void ComputeRLoopCntTotal(TilingState& state)
{
    int64_t outerRProd = 1;
    for (int64_t i = 0; i < state.rSplitAxisIdx; i++) {
        if (state.axes[i].isR) {
            outerRProd *= state.axisShape[i];
        }
    }
    state.rLoopCntTotal = outerRProd * CeilDiv(state.axisShape[state.rSplitAxisIdx], state.rUbFactor);
}

// ─── Step 8: Fill TilingData ───

static void FillTilingData(ReduceLogSumTilingData* tiling, const TilingState& state)
{
    tiling->axisNum = static_cast<int32_t>(state.axisNum);
    tiling->reserved0 = 0;
    for (int32_t i = 0; i < REDUCE_LOG_SUM_MAX_AXIS; i++) {
        tiling->axisShape[i] = state.axisShape[i];
        tiling->axisStride[i] = state.axisStride[i];
    }

    tiling->aLoopCntTotal = state.aLoopCntTotal;
    tiling->aSplitChunkCnt = state.aSplitChunkCnt;
    tiling->aBigCoreLoopCnt = state.aBigCoreLoopCnt;
    tiling->aSmallCoreLoopCnt = state.aSmallCoreLoopCnt;
    tiling->aBigCoreCnt = state.aBigCoreCnt;
    tiling->usedCoreNum = state.usedCoreNum;

    tiling->aSplitAxisIdx = state.aSplitAxisIdx;
    tiling->rSplitAxisIdx = state.rSplitAxisIdx;
    tiling->aUbFactor = state.aUbFactor;
    tiling->aUbFactorAlign = state.aUbFactorAlign;
    tiling->rUbFactor = state.rUbFactor;
    tiling->rUbFactorAlign = state.rUbFactorAlign;
    tiling->innerAProd = state.innerAProd;
    tiling->innerAProdAlign = state.innerAProdAlign;
    tiling->innerRProd = state.innerRProd;
    tiling->innerRProdAlign = state.innerRProdAlign;

    tiling->rLoopCntTotal = state.rLoopCntTotal;

    int64_t unit = state.aUbFactorAlign * state.innerAProdAlign * state.rUbFactorAlign * state.innerRProdAlign;
    int64_t aTotal = state.aUbFactorAlign * state.innerAProdAlign;

    tiling->preReduceUbSize = CeilAlign(unit * state.dtypeSize, state.blockSize);
    tiling->postReduceUbSize = CeilAlign(aTotal * state.dtypeSize, state.blockSize);
    tiling->tmpBufUbSize = CeilAlign(unit * static_cast<int64_t>(sizeof(float)), state.blockSize);
    tiling->cacheBufUbSize = kReduceLogSumCacheBufBytes;
}

// ─── Logging ───

static void LogTilingData(gert::TilingContext* context, const ReduceLogSumTilingData* tiling)
{
    OP_LOGI(context, "=== ReduceLogSum TilingData ===");
    OP_LOGI(context, "axisNum=%d", tiling->axisNum);
    OP_LOGI(context, "axisShape=[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld]", tiling->axisShape[0], tiling->axisShape[1],
            tiling->axisShape[2], tiling->axisShape[3], tiling->axisShape[4], tiling->axisShape[5],
            tiling->axisShape[6], tiling->axisShape[7], tiling->axisShape[8]);
    OP_LOGI(context, "axisStride=[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld]", tiling->axisStride[0], tiling->axisStride[1],
            tiling->axisStride[2], tiling->axisStride[3], tiling->axisStride[4], tiling->axisStride[5],
            tiling->axisStride[6], tiling->axisStride[7], tiling->axisStride[8]);
    OP_LOGI(context, "aLoopCntTotal=%ld, aSplitChunkCnt=%ld", tiling->aLoopCntTotal, tiling->aSplitChunkCnt);
    OP_LOGI(context, "aBigCoreLoopCnt=%ld, aSmallCoreLoopCnt=%ld, aBigCoreCnt=%d, usedCoreNum=%d",
            tiling->aBigCoreLoopCnt, tiling->aSmallCoreLoopCnt, tiling->aBigCoreCnt, tiling->usedCoreNum);
    OP_LOGI(context, "aSplitAxisIdx=%d, rSplitAxisIdx=%d", tiling->aSplitAxisIdx, tiling->rSplitAxisIdx);
    OP_LOGI(context, "aUbFactor=%ld, aUbFactorAlign=%ld", tiling->aUbFactor, tiling->aUbFactorAlign);
    OP_LOGI(context, "rUbFactor=%ld, rUbFactorAlign=%ld", tiling->rUbFactor, tiling->rUbFactorAlign);
    OP_LOGI(context, "innerAProd=%ld, innerAProdAlign=%ld", tiling->innerAProd, tiling->innerAProdAlign);
    OP_LOGI(context, "innerRProd=%ld, innerRProdAlign=%ld", tiling->innerRProd, tiling->innerRProdAlign);
    OP_LOGI(context, "rLoopCntTotal=%ld", tiling->rLoopCntTotal);
    OP_LOGI(context, "preReduceUbSize=%ld, postReduceUbSize=%ld, tmpBufUbSize=%ld, cacheBufUbSize=%ld",
            tiling->preReduceUbSize, tiling->postReduceUbSize, tiling->tmpBufUbSize, tiling->cacheBufUbSize);
}

// ─── Main tiling function ───

static ge::graphStatus ReduceLogSumTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context, "Begin ReduceLogSumTilingFunc");

    // 1. Platform info
    TilingState state;
    OP_CHECK_IF(GetPlatformInfo(context, state) != GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo failed"),
                return GRAPH_FAILED);

    // 2. Dtype info
    auto inputDesc = context->GetInputDesc(kInputXIdxHost);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    state.dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));
    state.cacheLineSizeElem = state.cacheLineSize / state.dtypeSize;

    if (dataType != ge::DT_BF16 && dataType != ge::DT_FLOAT16 && dataType != ge::DT_FLOAT) {
        OP_LOGE(context, "Unsupported dtype %d", static_cast<int>(dataType));
        return GRAPH_FAILED;
    }

    // 3. Parse axes
    std::vector<int64_t> axesList;
    OP_CHECK_IF(ParseAxesTensor(context, state, axesList) != GRAPH_SUCCESS, OP_LOGE(context, "ParseAxesTensor failed"),
                return GRAPH_FAILED);

    // 4. Pattern preprocessing
    OP_CHECK_IF(PreprocessPattern(context, state, axesList) != GRAPH_SUCCESS,
                OP_LOGE(context, "PreprocessPattern failed"), return GRAPH_FAILED);

    // 5. Empty tensor detection
    bool isEmptyA = false, isEmptyR = false;
    if (DetectEmptyTensor(state, isEmptyA, isEmptyR)) {
        if (isEmptyA) {
            return FillEmptyATilingData(context, state);
        }
        return ComputeEmptyRTiling(context, state);
    }

    // 6. UB partitioning
    if (state.isTailR) {
        OP_CHECK_IF(ComputeUbFactorTailR(context, state) != GRAPH_SUCCESS,
                    OP_LOGE(context, "ComputeUbFactorTailR failed"), return GRAPH_FAILED);
    } else {
        OP_CHECK_IF(ComputeUbFactorTailA(context, state) != GRAPH_SUCCESS,
                    OP_LOGE(context, "ComputeUbFactorTailA failed"), return GRAPH_FAILED);
    }

    // 7. Multi-core splitting
    ComputeMultiCoreSplit(state);

    // 8. R loop count
    ComputeRLoopCntTotal(state);

    // 9. Fill tiling data
    ReduceLogSumTilingData* tiling = context->GetTilingData<ReduceLogSumTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    (void)memset_s(tiling, sizeof(ReduceLogSumTilingData), 0, sizeof(ReduceLogSumTilingData));
    FillTilingData(tiling, state);

    // 10. Set tiling key, block dim, workspace
    uint64_t tilingKey = 0;
    if (state.isTailR) {
        tilingKey = GET_TPL_TILING_KEY(REDUCE_LOG_SUM_NORMAL_TAILR);
    } else {
        tilingKey = GET_TPL_TILING_KEY(REDUCE_LOG_SUM_NORMAL_TAILA);
    }
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(static_cast<uint32_t>(state.usedCoreNum));

    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;

    // 11. Log
    LogTilingData(context, tiling);

    OP_LOGI(context, "End ReduceLogSumTilingFunc: isTailR=%d, axisNum=%ld, usedCoreNum=%d", state.isTailR,
            state.axisNum, state.usedCoreNum);

    return GRAPH_SUCCESS;
}

// ─── Tiling parse function ───

static ge::graphStatus TilingParseForReduceLogSum([[maybe_unused]] gert::TilingParseContext* context)
{
    return GRAPH_SUCCESS;
}

// ─── Registration ───

IMPL_OP_OPTILING(ReduceLogSum)
    .Tiling(ReduceLogSumTilingFunc)
    .TilingParse(TilingParseForReduceLogSum)
    .TilingInputsDataDependency({1});

// Explicit entry point for unit test invocation
ge::graphStatus TilingReduceLogSumArch35(gert::TilingContext* context) { return ReduceLogSumTilingFunc(context); }

} // namespace optiling
