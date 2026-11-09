/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "bn_training_reduce_tiling_public.h"
#include "bn_training_reduce_tbe_tiling.h"
#include <algorithm>
#include <limits>
#include "op_common/op_host/util/math_util.h"

namespace optiling {
namespace {
constexpr int64_t kFp32Bytes = 4;
constexpr int64_t kFp16Bytes = 2;
constexpr int64_t kVectorBytes = 256;
constexpr int32_t kMinInputRank = 2;
constexpr int32_t kNchwMaxRank = 4;
constexpr int32_t kNhwcRank = 4;
constexpr int32_t kNcdhwRank = 5;
using Ops::Base::CeilDiv;
bool TryMulNonNegative(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0 || (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool TryCeilAlignNonNegative(int64_t value, int64_t alignment, int64_t& result)
{
    if (value < 0 || alignment <= 0) {
        return false;
    }
    return TryMulNonNegative(CeilDiv(value, alignment), alignment, result);
}

int64_t DTypeSize(BNTrainingReducePublicDType dtype)
{
    switch (dtype) {
        case BNTrainingReducePublicDType::FLOAT16:
        case BNTrainingReducePublicDType::BFLOAT16:
            return kFp16Bytes;
        case BNTrainingReducePublicDType::FLOAT32:
            return kFp32Bytes;
        default:
            return 0;
    }
}

size_t ChannelIndex(BNTrainingReducePublicFormat format)
{
    return format == BNTrainingReducePublicFormat::NHWC ? 3U : 1U;
}

int64_t ChannelSize(const BNTrainingReducePublicInputs& inputs) { return inputs.shape[ChannelIndex(inputs.format)]; }

bool IsSupportedFormatAndRank(const BNTrainingReducePublicInputs& inputs)
{
    switch (inputs.format) {
        case BNTrainingReducePublicFormat::NCHW:
            return inputs.rank >= kMinInputRank && inputs.rank <= kNchwMaxRank;
        case BNTrainingReducePublicFormat::NHWC:
            return inputs.rank == kNhwcRank;
        case BNTrainingReducePublicFormat::NCDHW:
            return inputs.rank == kNcdhwRank;
        default:
            return false;
    }
}

BNTrainingReducePublicStatus ValidateInputsImpl(const BNTrainingReducePublicInputs& inputs)
{
    if (!inputs.inputPresent) {
        return BNTrainingReducePublicStatus::NULL_INPUT;
    }
    if (!IsSupportedFormatAndRank(inputs)) {
        return BNTrainingReducePublicStatus::SHAPE_MISMATCH;
    }
    const auto shapeEnd = inputs.shape.begin() + inputs.rank;
    if (std::any_of(inputs.shape.begin(), shapeEnd, [](int64_t dim) { return dim < 0; })) {
        return BNTrainingReducePublicStatus::SHAPE_MISMATCH;
    }
    if (DTypeSize(inputs.inputDtype) == 0) {
        return BNTrainingReducePublicStatus::DTYPE_NOT_SUPPORTED;
    }
    const int64_t channels = ChannelSize(inputs);
    if (inputs.sumRank != 1 || inputs.sumDim0 != channels || inputs.squareSumRank != 1 ||
        inputs.squareSumDim0 != channels) {
        return BNTrainingReducePublicStatus::SHAPE_MISMATCH;
    }
    if (inputs.sumDtype != BNTrainingReducePublicDType::FLOAT32 ||
        inputs.squareSumDtype != BNTrainingReducePublicDType::FLOAT32) {
        return BNTrainingReducePublicStatus::DTYPE_NOT_SUPPORTED;
    }
    if (inputs.coreNum <= 0 || inputs.coreNum > std::numeric_limits<int32_t>::max() || inputs.ubSize <= 0 ||
        inputs.blockSize <= 0 || inputs.cacheLineSize <= 0 || inputs.vectorSize != kVectorBytes ||
        inputs.blockSize < DTypeSize(inputs.inputDtype)) {
        return BNTrainingReducePublicStatus::TILING_FAILED;
    }
    return BNTrainingReducePublicStatus::SUCCESS;
}

BNTrainingReduceEmptyKind ClassifyEmpty(const BNTrainingReducePublicInputs& inputs)
{
    const size_t channelIndex = ChannelIndex(inputs.format);
    if (inputs.shape[channelIndex] == 0) {
        return BNTrainingReduceEmptyKind::EMPTY_A;
    }
    for (size_t i = 0; i < static_cast<size_t>(inputs.rank); ++i) {
        if (i != channelIndex && inputs.shape[i] == 0) {
            return BNTrainingReduceEmptyKind::EMPTY_R;
        }
    }
    return BNTrainingReduceEmptyKind::NORMAL;
}

BNTrainingReducePublicResult ComputeEmptyTiling(const BNTrainingReducePublicInputs& inputs,
                                                BNTrainingReduceEmptyKind emptyKind)
{
    BNTrainingReducePublicResult result;
    result.status = BNTrainingReducePublicStatus::SUCCESS;
    result.tilingKey = static_cast<int64_t>(BNTrainingReduceTilingKey::EMPTY);
    result.workspaceSize = inputs.systemWorkspaceSize;
    result.scheduleMode = 0;
    if (emptyKind == BNTrainingReduceEmptyKind::EMPTY_A) {
        result.blockDim = 1;
        return result;
    }

    constexpr int64_t kMaxSingleBufBytes = 64 * 1024;
    constexpr int64_t kMinBytesPerCore = 4 * 1024;
    const int64_t channels = ChannelSize(inputs);
    const int64_t maxFactor = std::min(inputs.ubSize / kFp32Bytes, kMaxSingleBufBytes / kFp32Bytes);
    if (maxFactor <= 0) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return result;
    }
    const int64_t minFactor = CeilDiv(kMinBytesPerCore, kFp32Bytes);
    const int64_t factor = std::min(std::min(std::max(minFactor, CeilDiv(channels, inputs.coreNum)), maxFactor),
                                    channels);
    const int64_t loops = CeilDiv(channels, factor);
    const int64_t smallLoops = loops / inputs.coreNum;
    const int32_t bigCores = static_cast<int32_t>(loops % inputs.coreNum);
    const int32_t usedCores = smallLoops > 0 ? static_cast<int32_t>(inputs.coreNum) : bigCores;
    auto& td = result.tilingData;
    td.axisShape[0] = channels;
    td.usedCoreNum = usedCores;
    td.aLoopCntTotal = loops;
    td.aSplitChunkCnt = loops;
    td.aBigCoreLoopCnt = smallLoops + (bigCores > 0 ? 1 : 0);
    td.aSmallCoreLoopCnt = smallLoops;
    td.aBigCoreCnt = bigCores;
    td.aUbFactor = factor;
    int64_t rawPostBytes = 0;
    if (!TryMulNonNegative(factor, kFp32Bytes, rawPostBytes) ||
        !TryCeilAlignNonNegative(rawPostBytes, inputs.blockSize, td.postReduceUbSize)) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return result;
    }
    result.blockDim = static_cast<uint32_t>(std::max(usedCores, 1));
    return result;
}

BNTrainingReducePublicResult ComputeAllRoutes(const BNTrainingReducePublicInputs& inputs)
{
    BNTrainingReducePublicResult result;
    result.status = ValidateInputsImpl(inputs);
    if (result.status != BNTrainingReducePublicStatus::SUCCESS) {
        return result;
    }
    const auto empty = ClassifyEmpty(inputs);
    if (empty != BNTrainingReduceEmptyKind::NORMAL) {
        return ComputeEmptyTiling(inputs, empty);
    }
    const bool tailR = inputs.format != BNTrainingReducePublicFormat::NHWC;
    int64_t shape[3] = {inputs.shape[0], ChannelSize(inputs), 1};
    if (tailR) {
        for (int32_t i = 2; i < inputs.rank; ++i) {
            if (!TryMulNonNegative(shape[2], inputs.shape[i], shape[2])) {
                result.status = BNTrainingReducePublicStatus::TILING_FAILED;
                return result;
            }
        }
    } else {
        for (int32_t i = 1; i < inputs.rank - 1; ++i) {
            if (!TryMulNonNegative(shape[0], inputs.shape[i], shape[0])) {
                result.status = BNTrainingReducePublicStatus::TILING_FAILED;
                return result;
            }
        }
    }
    auto& td = result.tilingData;
    BnTbe::Solver solver;
    if (!solver.Run(shape, tailR ? 3 : 2, inputs.coreNum, inputs.ubSize,
                    inputs.inputDtype == BNTrainingReducePublicDType::FLOAT32, td.tbe)) {
        result.status = BNTrainingReducePublicStatus::TILING_FAILED;
        return result;
    }
    const bool group = td.tbe.schedule != 0;
    result.tilingKey = (tailR ? 4 : 0) + (group ? 1 : 0) + (group && inputs.deterministic ? 8 : 0);
    result.blockDim = td.tbe.blockDim;
    result.workspaceSize = inputs.systemWorkspaceSize;
    if (group && inputs.deterministic) {
        int64_t workspaceBytes = 0;
        if (!TryMulNonNegative(td.tbe.blockDim, ChannelSize(inputs), workspaceBytes) ||
            !TryMulNonNegative(workspaceBytes, 2 * kFp32Bytes, workspaceBytes) ||
            static_cast<size_t>(workspaceBytes) > std::numeric_limits<size_t>::max() - result.workspaceSize) {
            result.status = BNTrainingReducePublicStatus::TILING_FAILED;
            return result;
        }
        result.workspaceSize += static_cast<size_t>(workspaceBytes);
    }
    result.scheduleMode = group ? 1 : 0;
    return result;
}

} // namespace

BNTrainingReducePublicStatus ValidateBNTrainingReducePublicInputs(const BNTrainingReducePublicInputs& inputs)
{
    return ValidateInputsImpl(inputs);
}

BNTrainingReducePublicResult ComputeBNTrainingReducePublicTiling(const BNTrainingReducePublicInputs& inputs)
{
    return ComputeAllRoutes(inputs);
}

} // namespace optiling
