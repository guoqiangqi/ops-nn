/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
/*! \file max_pool3d_tiling.cpp
 *  \brief Ascend 910B3 attribute validation and host tiling for V14-1.
 */

#include <algorithm>
#include <cstdint>
#include <string>

#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../op_kernel/max_pool3d_tiling_data.h"
#include "../op_kernel/max_pool3d_tiling_key.h"

namespace optiling {
namespace {
constexpr size_t INPUT_X = 0;
constexpr size_t OUTPUT_Y = 0;
constexpr size_t ATTR_KSIZE = 0;
constexpr size_t ATTR_STRIDES = 1;
constexpr size_t ATTR_PADDING = 2;
constexpr size_t ATTR_PADS = 3;
constexpr size_t ATTR_DILATION = 4;
constexpr size_t ATTR_CEIL_MODE = 5;
constexpr size_t ATTR_DATA_FORMAT = 6;
constexpr uint32_t FORMAT_NDHWC_KEY = 0;
constexpr uint32_t FORMAT_NCDHW_KEY = 1;
constexpr uint32_t FP32_TILING_KEY = 0;
constexpr uint32_t FP16_TILING_KEY = 1;
constexpr uint32_t BF16_TILING_KEY = 2;
constexpr uint64_t MIN_OUTPUTS_PER_CORE = 64;
constexpr uint64_t CACHE_LINE_BYTES = 64;
constexpr uint64_t DATA_COPY_ALIGNMENT_BYTES = 32;
constexpr uint64_t DEBUG_WORKSPACE_BYTES = 64 * 8 * sizeof(uint64_t);
constexpr uint64_t GENERIC_TILE_BUFFER_BYTES = 16 * 1024;
constexpr uint64_t NCDHW_WHOLE_CHANNEL_BUFFER_BYTES = 8 * 1024;
constexpr uint64_t NCDHW_ROW_GROUP_TARGET_BYTES = 64;
constexpr uint64_t NCDHW_ROW_GROUP_LARGE_TARGET_BYTES = 128;
constexpr uint64_t MIN_NCDHW_ROW_GROUP_BLOCK_DIVISOR = 2;
// The existing FP32 spatial path is faster than the generic queue pipeline for
// very small reductions (case_001). Keep those workloads on the legacy path.
constexpr uint64_t MIN_NDHWC_GENERIC_REDUCTION_ELEMENTS = 64 * 1024;

uint64_t RoundUpBytes(uint64_t bytes, uint64_t alignment)
{
    return ((bytes + alignment - 1) / alignment) * alignment;
}

struct MaxPool3dCompileInfo {};

struct Spatial3D {
    uint64_t d;
    uint64_t h;
    uint64_t w;
};

struct Padding3D {
    uint64_t front;
    uint64_t back;
    uint64_t top;
    uint64_t bottom;
    uint64_t left;
    uint64_t right;
};

struct TilingParams {
    uint64_t n;
    uint64_t d;
    uint64_t h;
    uint64_t w;
    uint64_t c;
    Spatial3D kernel;
    Spatial3D stride;
    Spatial3D dilation;
    Spatial3D output;
    Padding3D padding;
    uint32_t format;
    uint32_t dataTypeKey;
    uint32_t dataTypeBytes;
    uint32_t coreNum;
};

struct TilePlan {
    uint32_t strategyId;
    uint32_t outputW;
    uint32_t channel;
    uint32_t inputW;
    uint64_t totalTiles;
};

uint64_t CeilDiv(uint64_t value, uint64_t divisor)
{
    return value / divisor + (value % divisor != 0 ? 1 : 0);
}

uint64_t EffectiveKernel(uint64_t kernel, uint64_t dilation)
{
    return (kernel - 1) * dilation + 1;
}

uint64_t Gcd(uint64_t left, uint64_t right)
{
    while (right != 0) {
        const uint64_t next = left % right;
        left = right;
        right = next;
    }
    return left == 0 ? 1 : left;
}

bool ParseSpatial(const gert::ContinuousVector *value, bool ncdhw, Spatial3D &result)
{
    if (value == nullptr) {
        return false;
    }
    const auto size = value->GetSize();
    const auto data = reinterpret_cast<const int64_t *>(value->GetData());
    int64_t d = 0;
    int64_t h = 0;
    int64_t w = 0;
    if (size == 1) {
        d = h = w = data[0];
    } else if (size == 3) {
        d = data[0];
        h = data[1];
        w = data[2];
    } else if (size == 5) {
        if ((ncdhw && (data[0] != 1 || data[1] != 1)) ||
            (!ncdhw && (data[0] != 1 || data[4] != 1))) {
            return false;
        }
        d = data[ncdhw ? 2 : 1];
        h = data[ncdhw ? 3 : 2];
        w = data[ncdhw ? 4 : 3];
    } else {
        return false;
    }
    if (d <= 0 || h <= 0 || w <= 0) {
        return false;
    }
    result = {static_cast<uint64_t>(d), static_cast<uint64_t>(h), static_cast<uint64_t>(w)};
    return true;
}

bool ParsePads(const gert::ContinuousVector *value, Padding3D &pads)
{
    if (value == nullptr || value->GetSize() != 6) {
        return false;
    }
    const auto data = reinterpret_cast<const int64_t *>(value->GetData());
    for (size_t i = 0; i < 6; ++i) {
        if (data[i] < 0) {
            return false;
        }
    }
    pads = {
        static_cast<uint64_t>(data[0]), static_cast<uint64_t>(data[1]),
        static_cast<uint64_t>(data[2]), static_cast<uint64_t>(data[3]),
        static_cast<uint64_t>(data[4]), static_cast<uint64_t>(data[5])};
    return true;
}

void CalculateSame(uint64_t input, uint64_t kernel, uint64_t stride,
                   uint64_t &output, uint64_t &before, uint64_t &after)
{
    output = CeilDiv(input, stride);
    const uint64_t needed = output == 0 ? 0 : (output - 1) * stride + kernel;
    const uint64_t total = needed > input ? needed - input : 0;
    before = total / 2;
    after = total - before;
}

bool ResolvePaddingAndOutput(const std::string &mode, const gert::ContinuousVector *padsValue,
                             bool ceilMode, const TilingParams &input, Padding3D &pads,
                             Spatial3D &output)
{
    const Spatial3D effective{
        EffectiveKernel(input.kernel.d, input.dilation.d),
        EffectiveKernel(input.kernel.h, input.dilation.h),
        EffectiveKernel(input.kernel.w, input.dilation.w)};
    pads = {0, 0, 0, 0, 0, 0};
    if (mode == "SAME") {
        CalculateSame(input.d, effective.d, input.stride.d, output.d, pads.front, pads.back);
        CalculateSame(input.h, effective.h, input.stride.h, output.h, pads.top, pads.bottom);
        CalculateSame(input.w, effective.w, input.stride.w, output.w, pads.left, pads.right);
        return true;
    }
    if (mode == "CALCULATED") {
        if (!ParsePads(padsValue, pads)) {
            return false;
        }
        if (pads.front >= input.kernel.d || pads.back >= input.kernel.d ||
            pads.top >= input.kernel.h || pads.bottom >= input.kernel.h ||
            pads.left >= input.kernel.w || pads.right >= input.kernel.w) {
            return false;
        }
    } else if (mode != "VALID") {
        return false;
    }

    const uint64_t paddedD = input.d + pads.front + pads.back;
    const uint64_t paddedH = input.h + pads.top + pads.bottom;
    const uint64_t paddedW = input.w + pads.left + pads.right;
    if (paddedD < effective.d || paddedH < effective.h || paddedW < effective.w) {
        return false;
    }
    auto outputDim = [ceilMode](uint64_t padded, uint64_t kernel, uint64_t stride,
                                uint64_t inputSize, uint64_t padBefore) {
        uint64_t result = (ceilMode ? CeilDiv(padded - kernel, stride)
                                    : (padded - kernel) / stride) + 1;
        if (ceilMode && result > 0 && (result - 1) * stride >= inputSize + padBefore) {
            --result;
        }
        return result;
    };
    output = {
        outputDim(paddedD, effective.d, input.stride.d, input.d, pads.front),
        outputDim(paddedH, effective.h, input.stride.h, input.h, pads.top),
        outputDim(paddedW, effective.w, input.stride.w, input.w, pads.left)};
    return true;
}

bool HasZeroPadding(const Padding3D &padding)
{
    return padding.front == 0 && padding.back == 0 &&
           padding.top == 0 && padding.bottom == 0 &&
           padding.left == 0 && padding.right == 0;
}

bool IsFullyInBounds(const TilingParams &params)
{
    if (params.output.d == 0 || params.output.h == 0 || params.output.w == 0) {
        return false;
    }
    const uint64_t lastD =
        (params.output.d - 1) * params.stride.d +
        (params.kernel.d - 1) * params.dilation.d;
    const uint64_t lastH =
        (params.output.h - 1) * params.stride.h +
        (params.kernel.h - 1) * params.dilation.h;
    const uint64_t lastW =
        (params.output.w - 1) * params.stride.w +
        (params.kernel.w - 1) * params.dilation.w;
    return lastD < params.d && lastH < params.h && lastW < params.w;
}

uint64_t CalculateNcdhwInputSpan(uint64_t outputW, const TilingParams &params)
{
    if (outputW == 0) {
        return 0;
    }
    return (outputW - 1) * params.stride.w +
           (params.kernel.w - 1) * params.dilation.w + 1;
}

TilePlan SelectNcdhwWholeChannelPlan(const TilingParams &params)
{
    TilePlan plan{MAX_POOL3D_STRATEGY_LEGACY, 0, 0, 0, 0};
    if (params.format != FORMAT_NCDHW_KEY ||
        params.dataTypeKey != FP32_TILING_KEY ||
        params.stride.d != 1 || params.stride.h != 1 ||
        params.stride.w != 1) {
        return plan;
    }

    const uint64_t inputChannelBytes =
        params.d * params.h * params.w * params.dataTypeBytes;
    const uint64_t outputChannelBytes =
        params.output.d * params.output.h * params.output.w *
        params.dataTypeBytes;
    if (inputChannelBytes == 0 || outputChannelBytes == 0 ||
        inputChannelBytes > NCDHW_WHOLE_CHANNEL_BUFFER_BYTES ||
        outputChannelBytes > NCDHW_WHOLE_CHANNEL_BUFFER_BYTES ||
        inputChannelBytes % DATA_COPY_ALIGNMENT_BYTES != 0 ||
        outputChannelBytes % CACHE_LINE_BYTES != 0 ||
        params.n * params.c < params.coreNum) {
        return plan;
    }

    plan.strategyId = MAX_POOL3D_STRATEGY_NCDHW_WHOLE_CHANNEL;
    plan.outputW = static_cast<uint32_t>(
        params.output.d * params.output.h * params.output.w);
    plan.channel = 1;
    plan.inputW = static_cast<uint32_t>(params.d * params.h * params.w);
    plan.totalTiles = params.n * params.c;
    return plan;
}

TilePlan SelectNcdhwOutDPlanePlan(const TilingParams &params)
{
    TilePlan plan{MAX_POOL3D_STRATEGY_LEGACY, 0, 0, 0, 0};
    if (params.format != FORMAT_NCDHW_KEY ||
        params.dataTypeKey != FP32_TILING_KEY ||
        params.stride.d != 1 || params.stride.h != 1 ||
        params.stride.w != 1 ||
        params.kernel.d != 2 || params.kernel.h != 2 ||
        params.kernel.w != 2 ||
        params.dilation.d != 2 || params.dilation.h != 2 ||
        params.dilation.w != 2) {
        return plan;
    }

    const uint64_t inputPlaneBytes =
        params.h * params.w * params.dataTypeBytes;
    const uint64_t paddedOutputRowBytes = RoundUpBytes(
        params.output.w * params.dataTypeBytes, DATA_COPY_ALIGNMENT_BYTES);
    const uint64_t outputPlaneBytes =
        params.output.h * paddedOutputRowBytes;
    if (inputPlaneBytes == 0 || outputPlaneBytes == 0 ||
        inputPlaneBytes % DATA_COPY_ALIGNMENT_BYTES != 0 ||
        (params.w * params.dataTypeBytes) % DATA_COPY_ALIGNMENT_BYTES != 0 ||
        inputPlaneBytes > GENERIC_TILE_BUFFER_BYTES ||
        outputPlaneBytes > GENERIC_TILE_BUFFER_BYTES ||
        params.output.w > params.w ||
        params.n * params.c * params.output.d == 0) {
        return plan;
    }

    plan.strategyId = MAX_POOL3D_STRATEGY_NCDHW_OUTD_PLANE;
    plan.outputW = static_cast<uint32_t>(params.output.w);
    plan.channel = 1;
    plan.inputW = static_cast<uint32_t>(params.h * params.w);
    plan.totalTiles = params.n * params.c * params.output.d;
    return plan;
}

TilePlan SelectNcdhwRowGroupPlan(const TilingParams &params)
{
    TilePlan plan{MAX_POOL3D_STRATEGY_LEGACY, 0, 0, 0, 0};
    if (params.format != FORMAT_NCDHW_KEY ||
        params.dataTypeKey == BF16_TILING_KEY ||
        params.stride.d != 1 || params.stride.h != 1 ||
        params.stride.w != 1) {
        return plan;
    }

    const uint64_t inputRowBytes = params.w * params.dataTypeBytes;
    if (inputRowBytes == 0) {
        return plan;
    }

    uint64_t rowsPerGroup = 0;
    const uint64_t targetBytes[] = {
        NCDHW_ROW_GROUP_LARGE_TARGET_BYTES,
        NCDHW_ROW_GROUP_TARGET_BYTES
    };
    for (uint64_t targetByte : targetBytes) {
        if (inputRowBytes >= targetByte || targetByte % inputRowBytes != 0) {
            continue;
        }
        const uint64_t candidateRows = targetByte / inputRowBytes;
        const uint64_t candidateInputRows =
            candidateRows + (params.kernel.h - 1) * params.dilation.h;
        if (candidateRows >= 2 && candidateRows <= params.output.h &&
            candidateInputRows <= params.h) {
            rowsPerGroup = candidateRows;
            break;
        }
    }
    if (rowsPerGroup == 0) {
        return plan;
    }

    const uint64_t inputRowsPerGroup =
        rowsPerGroup + (params.kernel.h - 1) * params.dilation.h;
    const uint64_t planeTaskCount =
        params.n * params.c * params.output.d;
    const uint64_t maxAlignmentPrefix =
        DATA_COPY_ALIGNMENT_BYTES - params.dataTypeBytes;
    const uint64_t groupedInputBytes =
        inputRowsPerGroup * inputRowBytes + maxAlignmentPrefix;
    const uint64_t outputRowBytes = RoundUpBytes(
        params.output.w * params.dataTypeBytes, DATA_COPY_ALIGNMENT_BYTES);
    const uint64_t planeOutputBytes =
        params.output.h * params.output.w * params.dataTypeBytes;
    uint64_t safeBlockDim = std::min<uint64_t>(planeTaskCount, params.coreNum);
    if (planeOutputBytes % CACHE_LINE_BYTES != 0) {
        const uint64_t taskGroup =
            CACHE_LINE_BYTES / Gcd(planeOutputBytes, CACHE_LINE_BYTES);
        safeBlockDim = std::min<uint64_t>(
            safeBlockDim, CeilDiv(planeTaskCount, taskGroup));
    }
    if (planeTaskCount == 0 ||
        (params.dataTypeKey == FP32_TILING_KEY &&
         safeBlockDim * MIN_NCDHW_ROW_GROUP_BLOCK_DIVISOR < params.coreNum) ||
        groupedInputBytes > GENERIC_TILE_BUFFER_BYTES ||
        outputRowBytes > GENERIC_TILE_BUFFER_BYTES) {
        return plan;
    }

    plan.strategyId = MAX_POOL3D_STRATEGY_NCDHW_ROW_GROUP;
    plan.outputW = static_cast<uint32_t>(rowsPerGroup);
    plan.channel = 1;
    plan.inputW = static_cast<uint32_t>(params.w);
    plan.totalTiles = planeTaskCount;
    return plan;
}

TilePlan SelectNcdhwRowVectorPlan(const TilingParams &params)
{
    TilePlan plan{MAX_POOL3D_STRATEGY_LEGACY, 0, 0, 0, 0};
    if (params.format != FORMAT_NCDHW_KEY ||
        params.dataTypeKey != FP32_TILING_KEY ||
        params.stride.d != 1 || params.stride.h != 1 ||
        params.stride.w != 1) {
        return plan;
    }

    const uint64_t inputRowBytes = params.w * params.dataTypeBytes;
    const uint64_t paddedOutputRowBytes = RoundUpBytes(
        params.output.w * params.dataTypeBytes, DATA_COPY_ALIGNMENT_BYTES);
    if (inputRowBytes == 0 ||
        inputRowBytes % DATA_COPY_ALIGNMENT_BYTES != 0 ||
        inputRowBytes > GENERIC_TILE_BUFFER_BYTES ||
        paddedOutputRowBytes > GENERIC_TILE_BUFFER_BYTES ||
        params.output.w > params.w) {
        return plan;
    }

    plan.strategyId = MAX_POOL3D_STRATEGY_NCDHW_ROW_VECTOR;
    plan.outputW = static_cast<uint32_t>(params.output.w);
    plan.channel = 1;
    plan.inputW = static_cast<uint32_t>(params.w);
    plan.totalTiles =
        params.n * params.c * params.output.d * params.output.h;
    return plan;
}

TilePlan SelectTilePlan(const TilingParams &params)
{
    TilePlan plan{MAX_POOL3D_STRATEGY_LEGACY, 0, 0, 0, 0};
    if (params.dataTypeKey == BF16_TILING_KEY || !HasZeroPadding(params.padding) ||
        !IsFullyInBounds(params)) {
        return plan;
    }

    if (params.format == FORMAT_NDHWC_KEY) {
        if (params.stride.w != 1) {
            return plan;
        }
        const uint64_t reductionElements =
            params.n * params.output.d * params.output.h * params.output.w *
            params.c * params.kernel.d * params.kernel.h * params.kernel.w;
        if (params.dataTypeKey == FP32_TILING_KEY &&
            reductionElements < MIN_NDHWC_GENERIC_REDUCTION_ELEMENTS) {
            return plan;
        }
        const uint64_t channelBytes = params.c * params.dataTypeBytes;
        if (channelBytes < 32 || channelBytes % 32 != 0 ||
            channelBytes > GENERIC_TILE_BUFFER_BYTES) {
            return plan;
        }
        const uint64_t widthOverhead =
            (params.kernel.w - 1) * params.dilation.w;
        uint64_t candidate = std::min<uint64_t>(
            params.output.w, GENERIC_TILE_BUFFER_BYTES / channelBytes);
        while (candidate > 0) {
            const uint64_t inputW = candidate + widthOverhead;
            if (inputW * channelBytes <= GENERIC_TILE_BUFFER_BYTES &&
                params.output.w % candidate == 0) {
                plan.strategyId = MAX_POOL3D_STRATEGY_NDHWC_TILE;
                plan.outputW = static_cast<uint32_t>(candidate);
                plan.channel = static_cast<uint32_t>(params.c);
                plan.inputW = static_cast<uint32_t>(inputW);
                const uint64_t tilesPerRow = params.output.w / candidate;
                plan.totalTiles =
                    params.n * params.output.d * params.output.h * tilesPerRow;
                return plan;
            }
            --candidate;
        }
        return plan;
    }

    const TilePlan wholeChannelPlan = SelectNcdhwWholeChannelPlan(params);
    if (wholeChannelPlan.strategyId != MAX_POOL3D_STRATEGY_LEGACY) {
        return wholeChannelPlan;
    }

    const TilePlan rowGroupPlan = SelectNcdhwRowGroupPlan(params);
    if (rowGroupPlan.strategyId != MAX_POOL3D_STRATEGY_LEGACY) {
        return rowGroupPlan;
    }

    const TilePlan rowVectorPlan = SelectNcdhwRowVectorPlan(params);
    if (rowVectorPlan.strategyId != MAX_POOL3D_STRATEGY_LEGACY) {
        return rowVectorPlan;
    }

    const TilePlan outDPlanePlan = SelectNcdhwOutDPlanePlan(params);
    if (outDPlanePlan.strategyId != MAX_POOL3D_STRATEGY_LEGACY) {
        return outDPlanePlan;
    }

    const uint64_t inputRowBytes = params.w * params.dataTypeBytes;
    if (inputRowBytes % 32 != 0) {
        return plan;
    }
    uint64_t candidate = std::min<uint64_t>(
        params.output.w, GENERIC_TILE_BUFFER_BYTES / params.dataTypeBytes);
    while (candidate > 0) {
        const uint64_t inputW = CalculateNcdhwInputSpan(candidate, params);
        const uint64_t inputBytes = inputW * params.dataTypeBytes;
        const uint64_t tileStartBytes =
            candidate * params.stride.w * params.dataTypeBytes;
        const bool oneTilePerRow = candidate == params.output.w;
        if (params.output.w % candidate == 0 && inputBytes % 32 == 0 &&
            inputBytes <= GENERIC_TILE_BUFFER_BYTES &&
            (oneTilePerRow || tileStartBytes % 32 == 0)) {
            plan.strategyId = MAX_POOL3D_STRATEGY_NCDHW_TILE;
            plan.outputW = static_cast<uint32_t>(candidate);
            plan.channel = 1;
            plan.inputW = static_cast<uint32_t>(inputW);
            const uint64_t tilesPerRow = params.output.w / candidate;
            plan.totalTiles =
                params.n * params.c * params.output.d * params.output.h * tilesPerRow;
            return plan;
        }
        --candidate;
    }
    return plan;
}

uint32_t SelectNcdhwTileBlockDim(const TilingParams &params,
                                 const TilePlan &plan)
{
    uint64_t blocks = std::min<uint64_t>(plan.totalTiles, params.coreNum);
    const uint64_t outputRowBytes = params.output.w * params.dataTypeBytes;
    if (outputRowBytes % CACHE_LINE_BYTES != 0) {
        const uint64_t taskGroup =
            CACHE_LINE_BYTES / Gcd(outputRowBytes, CACHE_LINE_BYTES);
        const uint64_t rowTaskCount =
            params.n * params.c * params.output.d * params.output.h;
        const uint64_t groupCount = CeilDiv(rowTaskCount, taskGroup);
        blocks = std::min<uint64_t>(blocks, std::max<uint64_t>(1, groupCount));
    }
    return static_cast<uint32_t>(std::max<uint64_t>(1, blocks));
}

uint32_t SelectNcdhwRowGroupBlockDim(const TilingParams &params,
                                     const TilePlan &plan)
{
    uint64_t blocks = std::min<uint64_t>(plan.totalTiles, params.coreNum);
    const uint64_t planeOutputBytes =
        params.output.h * params.output.w * params.dataTypeBytes;
    if (planeOutputBytes % CACHE_LINE_BYTES != 0) {
        const uint64_t taskGroup =
            CACHE_LINE_BYTES / Gcd(planeOutputBytes, CACHE_LINE_BYTES);
        const uint64_t groupCount = CeilDiv(plan.totalTiles, taskGroup);
        blocks = std::min<uint64_t>(blocks, std::max<uint64_t>(1, groupCount));
    }
    return static_cast<uint32_t>(std::max<uint64_t>(1, blocks));
}

uint32_t SelectNcdhwOutDPlaneBlockDim(const TilingParams &params,
                                      const TilePlan &plan)
{
    uint64_t blocks = std::min<uint64_t>(plan.totalTiles, params.coreNum);
    const uint64_t outputPlaneBytes =
        params.output.h * params.output.w * params.dataTypeBytes;
    if (outputPlaneBytes % CACHE_LINE_BYTES != 0) {
        const uint64_t taskGroup =
            CACHE_LINE_BYTES / Gcd(outputPlaneBytes, CACHE_LINE_BYTES);
        const uint64_t groupCount = CeilDiv(plan.totalTiles, taskGroup);
        blocks = std::min<uint64_t>(blocks, std::max<uint64_t>(1, groupCount));
    }
    return static_cast<uint32_t>(std::max<uint64_t>(1, blocks));
}

uint32_t SelectNcdhwRowVectorBlockDim(const TilingParams &params,
                                      const TilePlan &plan)
{
    uint64_t blocks = std::min<uint64_t>(plan.totalTiles, params.coreNum);
    const uint64_t outputRowBytes =
        params.output.w * params.dataTypeBytes;
    if (outputRowBytes % CACHE_LINE_BYTES != 0) {
        const uint64_t taskGroup =
            CACHE_LINE_BYTES / Gcd(outputRowBytes, CACHE_LINE_BYTES);
        const uint64_t groupCount = CeilDiv(plan.totalTiles, taskGroup);
        blocks = std::min<uint64_t>(blocks, std::max<uint64_t>(1, groupCount));
    }
    return static_cast<uint32_t>(std::max<uint64_t>(1, blocks));
}

uint32_t SelectBlockDim(const TilingParams &params, const TilePlan &plan)
{
    if (plan.strategyId != MAX_POOL3D_STRATEGY_LEGACY) {
        if (plan.strategyId == MAX_POOL3D_STRATEGY_NCDHW_TILE) {
            return SelectNcdhwTileBlockDim(params, plan);
        }
        if (plan.strategyId == MAX_POOL3D_STRATEGY_NCDHW_ROW_VECTOR) {
            return SelectNcdhwRowVectorBlockDim(params, plan);
        }
        if (plan.strategyId == MAX_POOL3D_STRATEGY_NCDHW_OUTD_PLANE) {
            return SelectNcdhwOutDPlaneBlockDim(params, plan);
        }
        if (plan.strategyId == MAX_POOL3D_STRATEGY_NCDHW_ROW_GROUP) {
            return SelectNcdhwRowGroupBlockDim(params, plan);
        }
        return static_cast<uint32_t>(std::max<uint64_t>(
            1, std::min<uint64_t>(plan.totalTiles, params.coreNum)));
    }
    const uint64_t outputLength =
        params.n * params.output.d * params.output.h * params.output.w * params.c;
    uint64_t blocks = std::max<uint64_t>(1, CeilDiv(outputLength, MIN_OUTPUTS_PER_CORE));
    blocks = std::min<uint64_t>(blocks, params.coreNum);

    // Keep cache-line ownership intact for the NDHWC channel-tail path.
    const uint64_t rowBytes = params.c * params.dataTypeBytes;
    if (params.format == FORMAT_NDHWC_KEY && rowBytes % CACHE_LINE_BYTES != 0) {
        const uint64_t taskGroup = CACHE_LINE_BYTES / Gcd(rowBytes, CACHE_LINE_BYTES);
        const uint64_t spatialTasks =
            params.n * params.output.d * params.output.h * params.output.w;
        blocks = std::min<uint64_t>(blocks, std::max<uint64_t>(1, CeilDiv(spatialTasks, taskGroup)));
    }
    return static_cast<uint32_t>(std::max<uint64_t>(1, blocks));
}

bool ReadDataType(const ge::DataType dataType, uint32_t &key, uint32_t &bytes)
{
    if (dataType == ge::DT_FLOAT) {
        key = FP32_TILING_KEY;
        bytes = 4;
    } else if (dataType == ge::DT_FLOAT16) {
        key = FP16_TILING_KEY;
        bytes = 2;
    } else if (dataType == ge::DT_BF16) {
        key = BF16_TILING_KEY;
        bytes = 2;
    } else {
        return false;
    }
    return true;
}

ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto xShapeInfo = context->GetInputShape(INPUT_X);
    const auto yShapeInfo = context->GetOutputShape(OUTPUT_Y);
    const auto xDesc = context->GetInputDesc(INPUT_X);
    const auto attrs = context->GetAttrs();
    if (xShapeInfo == nullptr || yShapeInfo == nullptr || xDesc == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape xShape = xShapeInfo->GetStorageShape();
    if (xShape.GetDimNum() != 5) {
        return ge::GRAPH_FAILED;
    }
    const std::string dataFormat = attrs->GetStr(ATTR_DATA_FORMAT);
    const bool ncdhw = dataFormat == "NCDHW";
    if (!ncdhw && dataFormat != "NDHWC") {
        return ge::GRAPH_FAILED;
    }

    TilingParams params{};
    params.format = ncdhw ? FORMAT_NCDHW_KEY : FORMAT_NDHWC_KEY;
    params.n = xShape.GetDim(0);
    params.c = xShape.GetDim(ncdhw ? 1 : 4);
    params.d = xShape.GetDim(ncdhw ? 2 : 1);
    params.h = xShape.GetDim(ncdhw ? 3 : 2);
    params.w = xShape.GetDim(ncdhw ? 4 : 3);

    if (!ParseSpatial(attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_KSIZE), ncdhw, params.kernel) ||
        !ParseSpatial(attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_STRIDES), ncdhw, params.stride) ||
        !ParseSpatial(attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_DILATION), ncdhw, params.dilation) ||
        !ReadDataType(xDesc->GetDataType(), params.dataTypeKey, params.dataTypeBytes)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t *ceilModeValue = attrs->GetAttrPointer<int64_t>(ATTR_CEIL_MODE);
    const bool ceilMode = ceilModeValue != nullptr && *ceilModeValue != 0;
    const std::string padding = attrs->GetStr(ATTR_PADDING);
    if ((ceilModeValue != nullptr && (*ceilModeValue < 0 || *ceilModeValue > 1)) ||
        (ceilMode && padding != "CALCULATED") ||
        params.kernel.d * params.kernel.h * params.kernel.w > 255 ||
        params.stride.d >= 64 || params.stride.h >= 64 || params.stride.w >= 64) {
        return ge::GRAPH_FAILED;
    }
    if (!ResolvePaddingAndOutput(
            padding,
            attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_PADS),
            ceilMode, params, params.padding, params.output)) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t coreNum = platform.GetCoreNum();
    if (coreNum <= 0) {
        return ge::GRAPH_FAILED;
    }
    params.coreNum = static_cast<uint32_t>(coreNum);
    const TilePlan tilePlan = SelectTilePlan(params);
    const uint32_t blockDim = SelectBlockDim(params, tilePlan);

    MaxPool3dTilingData *tiling = context->GetTilingData<MaxPool3dTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *tiling = {};
    tiling->n = params.n;
    tiling->d = params.d;
    tiling->h = params.h;
    tiling->w = params.w;
    tiling->c = params.c;
    tiling->kd = params.kernel.d;
    tiling->kh = params.kernel.h;
    tiling->kw = params.kernel.w;
    tiling->sd = params.stride.d;
    tiling->sh = params.stride.h;
    tiling->sw = params.stride.w;
    tiling->dd = params.dilation.d;
    tiling->dh = params.dilation.h;
    tiling->dw = params.dilation.w;
    tiling->od = params.output.d;
    tiling->oh = params.output.h;
    tiling->ow = params.output.w;
    tiling->padFront = params.padding.front;
    tiling->padBack = params.padding.back;
    tiling->padTop = params.padding.top;
    tiling->padBottom = params.padding.bottom;
    tiling->padLeft = params.padding.left;
    tiling->padRight = params.padding.right;
    tiling->dataFormat = params.format;
    tiling->blockDim = blockDim;
    tiling->strategyId = tilePlan.strategyId;
    tiling->tileOutputW = tilePlan.outputW;
    tiling->tileChannel = tilePlan.channel;
    tiling->tileInputW = tilePlan.inputW;
    tiling->tilesPerCore = tilePlan.totalTiles == 0
        ? 0
        : static_cast<uint32_t>(CeilDiv(tilePlan.totalTiles, blockDim));
    tiling->bufferNum = tilePlan.strategyId == MAX_POOL3D_STRATEGY_LEGACY
        ? 1
        : 2;

    uint64_t tilingKey = GET_TPL_TILING_KEY(MAX_POOL3D_SCH_MODE_FLOAT);
    if (params.dataTypeKey == FP16_TILING_KEY) {
        tilingKey = GET_TPL_TILING_KEY(MAX_POOL3D_SCH_MODE_FLOAT16);
    } else if (params.dataTypeKey == BF16_TILING_KEY) {
        tilingKey = GET_TPL_TILING_KEY(MAX_POOL3D_SCH_MODE_BF16);
    }
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);
    size_t *workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = std::max<size_t>(
        DEBUG_WORKSPACE_BYTES,
        platform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParse(gert::TilingParseContext *context)
{
    return context == nullptr ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(MaxPool3d)
    .Tiling(TilingFunc)
    .TilingParse<MaxPool3dCompileInfo>(TilingParse);
}  // namespace optiling
