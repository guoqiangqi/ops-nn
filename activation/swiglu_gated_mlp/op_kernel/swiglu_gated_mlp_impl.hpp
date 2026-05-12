/**
 * Copyright (c) 2026 联通（广东）产业互联网有限公司.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_gated_mlp_impl.hpp
 * \brief Standalone staged SwigluGatedMlp implementation.
 */

#ifndef OP_KERNEL_SWIGLU_GATED_MLP_IMPL_HPP_
#define OP_KERNEL_SWIGLU_GATED_MLP_IMPL_HPP_

#include <type_traits>

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "../common/matmul_act/matmul/kernel/kernel_matmul.h"
#include "glu_tiling_kernel.hpp"

using namespace AscendC;

namespace swiglu_gated_mlp_kernel {

constexpr uint64_t WG_MLP_SYS_WORKSPACE_BYTES = 16UL * 1024UL * 1024UL;

__aicore__ inline constexpr MatmulConfig GetSwigluGatedMlpMmConfig()
{
    return GetMDLConfig(false, false, 0, false, false, false, true);
}

constexpr MatmulConfig WG_MLP_MM_CFG = GetSwigluGatedMlpMmConfig();

template <typename T>
__aicore__ inline T ZeroValue()
{
    return static_cast<T>(0.0f);
}

template <typename T>
__aicore__ inline float ScalarToFloat(T value)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        return AscendC::ToFloat(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T>
__aicore__ inline T ScalarFromFloat(float value)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        return AscendC::ToBfloat16(value);
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
__aicore__ inline T ScalarMin(T a, T b)
{
    return (a < b) ? a : b;
}

template <typename T>
__aicore__ inline T ScalarMax(T a, T b)
{
    return (a > b) ? a : b;
}

__aicore__ inline float SwigluGatedMlpSigmoidApprox(float x)
{
    if (x >= 8.0f) {
        return 0.999664664f;
    }
    if (x <= -8.0f) {
        return 0.000335350f;
    }
    const float ax = (x >= 0.0f) ? x : -x;
    if (ax <= 1.0f) {
        const float x2 = x * x;
        return 0.5f + x * (0.25f - x2 * (0.020833333f - x2 * 0.002083333f));
    }
    return 0.5f * (x / (1.0f + ax)) + 0.5f;
}

template <typename T>
class SwigluGatedMlpCubeMatmulStage {
public:
    __aicore__ SwigluGatedMlpCubeMatmulStage() = default;
    __aicore__ ~SwigluGatedMlpCubeMatmulStage() = default;

    __aicore__ void Init(GM_ADDR xGm, GM_ADDR weightGm, GM_ADDR yGm, const SwigluGatedMlpTilingData &tilingData)
    {
        tiling_.Parse(tilingData);
        xGm_ = xGm;
        weightGm_ = weightGm;
        yGm_ = yGm;
    }

    __aicore__ void Process()
    {
        if ASCEND_IS_AIV {
            return;
        }
        if (tiling_.totalRows == 0 || tiling_.hiddenSize == 0 || tiling_.outSize == 0) {
            return;
        }

        if (tiling_.totalRows >= 128U) {
            RunMatmul<Act::Gemm::_128>();
        } else if (tiling_.totalRows >= 64U) {
            RunMatmul<Act::Gemm::_64>();
        } else if (tiling_.totalRows >= 32U) {
            RunMatmul<Act::Gemm::_32>();
        } else {
            RunMatmul<Act::Gemm::_16>();
        }
    }

private:
    template <typename MTile>
    __aicore__ void RunMatmul()
    {
        using L1TileShape = AscendC::Shape<MTile, Act::Gemm::_256, Act::Gemm::_64>;
        using L0TileShape = AscendC::Shape<MTile, Act::Gemm::_256, Act::Gemm::_64>;
        using Scheduler = Act::Gemm::IterateKScheduler;
        using BlockMmad = Act::Gemm::Block::BlockMmadBuilder<
            T, Act::Gemm::layout::RowMajor,
            T, Act::Gemm::layout::RowMajor,
            T, Act::Gemm::layout::RowMajor,
            T, Act::Gemm::layout::RowMajor,
            L1TileShape, L0TileShape, Scheduler,
            Act::Gemm::MatmulMultiBlockWithLayout<>>;
        using Epilogue = Act::Gemm::Block::BlockEpilogueEmpty;
        using MatmulKernel = Act::Gemm::Kernel::KernelMatmul<Act::Gemm::MatmulShape, BlockMmad, Epilogue, Scheduler>;
        using MmadArgs = typename BlockMmad::Arguments;
        using EpilogueArgs = typename Epilogue::Arguments;
        using Arguments = typename MatmulKernel::Arguments;
        using Params = typename MatmulKernel::Params;

        MmadArgs mmArgs{xGm_, weightGm_, yGm_, nullptr};
        EpilogueArgs epilogueArgs{};
        Arguments args{
            {static_cast<int64_t>(tiling_.totalRows), static_cast<int64_t>(tiling_.outSize),
             static_cast<int64_t>(tiling_.hiddenSize), 1},
            mmArgs,
            epilogueArgs};
        Params params = MatmulKernel::InitParams(args, nullptr);
        TPipe pipe;
        MatmulKernel op;
        op(params);
    }

    GluTilingInfo tiling_ {};
    GM_ADDR xGm_ = nullptr;
    GM_ADDR weightGm_ = nullptr;
    GM_ADDR yGm_ = nullptr;
};

template <typename T>
class SwigluGatedMlpScalarMatmulStage {
public:
    __aicore__ SwigluGatedMlpScalarMatmulStage() = default;
    __aicore__ ~SwigluGatedMlpScalarMatmulStage() = default;

    __aicore__ void Init(GM_ADDR xGm, GM_ADDR weightGm, GM_ADDR yGm, const SwigluGatedMlpTilingData &tilingData)
    {
        tiling_.Parse(tilingData);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(xGm), tiling_.totalRows * tiling_.hiddenSize);
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(weightGm), tiling_.hiddenSize * tiling_.outSize);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(yGm), tiling_.totalRows * tiling_.outSize);
    }

    __aicore__ void Process()
    {
        if (tiling_.totalRows == 0 || tiling_.hiddenSize == 0 || tiling_.outSize == 0) {
            return;
        }

        constexpr uint64_t rowBlock = 4U;
        constexpr uint64_t colBlock = 8U;
        const uint64_t rowTiles = DivCeil<uint64_t>(tiling_.totalRows, rowBlock);
        const uint64_t colTiles = DivCeil<uint64_t>(tiling_.outSize, colBlock);
        const uint64_t total = rowTiles * colTiles;
        const uint64_t blockNum = ScalarMax<uint64_t>(1U, static_cast<uint64_t>(tiling_.usedCoreNum));
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());

        for (uint64_t tileIdx = blockIdx; tileIdx < total; tileIdx += blockNum) {
            const uint64_t rowTile = tileIdx / colTiles;
            const uint64_t rowStart = rowTile * rowBlock;
            const uint64_t colStart = (tileIdx - rowTile * colTiles) * colBlock;
            const uint64_t curRows = ScalarMin<uint64_t>(rowBlock, tiling_.totalRows - rowStart);
            const uint64_t curCols = ScalarMin<uint64_t>(colBlock, tiling_.outSize - colStart);

            if (curRows == rowBlock && curCols == colBlock) {
                float acc[4][8];
                for (uint64_t r = 0; r < 4U; ++r) {
                    for (uint64_t c = 0; c < 8U; ++c) {
                        acc[r][c] = 0.0f;
                    }
                }
                const uint64_t row0Base = rowStart * tiling_.hiddenSize;
                const uint64_t row1Base = row0Base + tiling_.hiddenSize;
                const uint64_t row2Base = row1Base + tiling_.hiddenSize;
                const uint64_t row3Base = row2Base + tiling_.hiddenSize;
                for (uint64_t k = 0; k < tiling_.hiddenSize; ++k) {
                    const float a0 = ScalarToFloat<T>(xGm_.GetValue(row0Base + k));
                    const float a1 = ScalarToFloat<T>(xGm_.GetValue(row1Base + k));
                    const float a2 = ScalarToFloat<T>(xGm_.GetValue(row2Base + k));
                    const float a3 = ScalarToFloat<T>(xGm_.GetValue(row3Base + k));
                    const uint64_t weightBase = k * tiling_.outSize + colStart;
                    const float w0 = ScalarToFloat<T>(weightGm_.GetValue(weightBase));
                    const float w1 = ScalarToFloat<T>(weightGm_.GetValue(weightBase + 1U));
                    const float w2 = ScalarToFloat<T>(weightGm_.GetValue(weightBase + 2U));
                    const float w3 = ScalarToFloat<T>(weightGm_.GetValue(weightBase + 3U));
                    const float w4 = ScalarToFloat<T>(weightGm_.GetValue(weightBase + 4U));
                    const float w5 = ScalarToFloat<T>(weightGm_.GetValue(weightBase + 5U));
                    const float w6 = ScalarToFloat<T>(weightGm_.GetValue(weightBase + 6U));
                    const float w7 = ScalarToFloat<T>(weightGm_.GetValue(weightBase + 7U));
                    acc[0][0] += a0 * w0;
                    acc[0][1] += a0 * w1;
                    acc[0][2] += a0 * w2;
                    acc[0][3] += a0 * w3;
                    acc[0][4] += a0 * w4;
                    acc[0][5] += a0 * w5;
                    acc[0][6] += a0 * w6;
                    acc[0][7] += a0 * w7;
                    acc[1][0] += a1 * w0;
                    acc[1][1] += a1 * w1;
                    acc[1][2] += a1 * w2;
                    acc[1][3] += a1 * w3;
                    acc[1][4] += a1 * w4;
                    acc[1][5] += a1 * w5;
                    acc[1][6] += a1 * w6;
                    acc[1][7] += a1 * w7;
                    acc[2][0] += a2 * w0;
                    acc[2][1] += a2 * w1;
                    acc[2][2] += a2 * w2;
                    acc[2][3] += a2 * w3;
                    acc[2][4] += a2 * w4;
                    acc[2][5] += a2 * w5;
                    acc[2][6] += a2 * w6;
                    acc[2][7] += a2 * w7;
                    acc[3][0] += a3 * w0;
                    acc[3][1] += a3 * w1;
                    acc[3][2] += a3 * w2;
                    acc[3][3] += a3 * w3;
                    acc[3][4] += a3 * w4;
                    acc[3][5] += a3 * w5;
                    acc[3][6] += a3 * w6;
                    acc[3][7] += a3 * w7;
                }

                for (uint64_t r = 0; r < 4U; ++r) {
                    const uint64_t outBase = (rowStart + r) * tiling_.outSize + colStart;
                    yGm_.SetValue(outBase, ScalarFromFloat<T>(acc[r][0]));
                    yGm_.SetValue(outBase + 1U, ScalarFromFloat<T>(acc[r][1]));
                    yGm_.SetValue(outBase + 2U, ScalarFromFloat<T>(acc[r][2]));
                    yGm_.SetValue(outBase + 3U, ScalarFromFloat<T>(acc[r][3]));
                    yGm_.SetValue(outBase + 4U, ScalarFromFloat<T>(acc[r][4]));
                    yGm_.SetValue(outBase + 5U, ScalarFromFloat<T>(acc[r][5]));
                    yGm_.SetValue(outBase + 6U, ScalarFromFloat<T>(acc[r][6]));
                    yGm_.SetValue(outBase + 7U, ScalarFromFloat<T>(acc[r][7]));
                }
                continue;
            }

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            float acc4 = 0.0f;
            float acc5 = 0.0f;
            float acc6 = 0.0f;
            float acc7 = 0.0f;
            for (uint64_t rowOffset = 0; rowOffset < curRows; ++rowOffset) {
                const uint64_t row = rowStart + rowOffset;
                acc0 = 0.0f;
                acc1 = 0.0f;
                acc2 = 0.0f;
                acc3 = 0.0f;
                acc4 = 0.0f;
                acc5 = 0.0f;
                acc6 = 0.0f;
                acc7 = 0.0f;
                for (uint64_t k = 0; k < tiling_.hiddenSize; ++k) {
                    const float a = ScalarToFloat<T>(xGm_.GetValue(row * tiling_.hiddenSize + k));
                    const uint64_t weightBase = k * tiling_.outSize + colStart;
                    if (curCols > 0U) {
                        acc0 += a * ScalarToFloat<T>(weightGm_.GetValue(weightBase));
                    }
                    if (curCols > 1U) {
                        acc1 += a * ScalarToFloat<T>(weightGm_.GetValue(weightBase + 1U));
                    }
                    if (curCols > 2U) {
                        acc2 += a * ScalarToFloat<T>(weightGm_.GetValue(weightBase + 2U));
                    }
                    if (curCols > 3U) {
                        acc3 += a * ScalarToFloat<T>(weightGm_.GetValue(weightBase + 3U));
                    }
                    if (curCols > 4U) {
                        acc4 += a * ScalarToFloat<T>(weightGm_.GetValue(weightBase + 4U));
                    }
                    if (curCols > 5U) {
                        acc5 += a * ScalarToFloat<T>(weightGm_.GetValue(weightBase + 5U));
                    }
                    if (curCols > 6U) {
                        acc6 += a * ScalarToFloat<T>(weightGm_.GetValue(weightBase + 6U));
                    }
                    if (curCols > 7U) {
                        acc7 += a * ScalarToFloat<T>(weightGm_.GetValue(weightBase + 7U));
                    }
                }

                const uint64_t outBase = row * tiling_.outSize + colStart;
                if (curCols > 0U) {
                    yGm_.SetValue(outBase, ScalarFromFloat<T>(acc0));
                }
                if (curCols > 1U) {
                    yGm_.SetValue(outBase + 1U, ScalarFromFloat<T>(acc1));
                }
                if (curCols > 2U) {
                    yGm_.SetValue(outBase + 2U, ScalarFromFloat<T>(acc2));
                }
                if (curCols > 3U) {
                    yGm_.SetValue(outBase + 3U, ScalarFromFloat<T>(acc3));
                }
                if (curCols > 4U) {
                    yGm_.SetValue(outBase + 4U, ScalarFromFloat<T>(acc4));
                }
                if (curCols > 5U) {
                    yGm_.SetValue(outBase + 5U, ScalarFromFloat<T>(acc5));
                }
                if (curCols > 6U) {
                    yGm_.SetValue(outBase + 6U, ScalarFromFloat<T>(acc6));
                }
                if (curCols > 7U) {
                    yGm_.SetValue(outBase + 7U, ScalarFromFloat<T>(acc7));
                }
            }
        }
    }

private:
    GluTilingInfo tiling_ {};
    GlobalTensor<T> xGm_;
    GlobalTensor<T> weightGm_;
    GlobalTensor<T> yGm_;
};

class SwigluGatedMlpFusedFloatStage {
public:
    __aicore__ SwigluGatedMlpFusedFloatStage() = default;
    __aicore__ ~SwigluGatedMlpFusedFloatStage() = default;

    __aicore__ void Init(GM_ADDR xGm, GM_ADDR gateUpWeightGm, GM_ADDR downWeightGm, GM_ADDR yGm,
        GM_ADDR workspaceGm, const SwigluGatedMlpTilingData &tilingData)
    {
        tiling_.Parse(tilingData);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(xGm), tiling_.totalRows * tiling_.hiddenSize);
        gateUpWeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gateUpWeightGm),
            tiling_.hiddenSize * tiling_.gateUpSize);
        downWeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(downWeightGm),
            tiling_.intermediateSize * tiling_.outSize);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(yGm), tiling_.totalRows * tiling_.outSize);
        (void)workspaceGm;
    }

    __aicore__ void Process()
    {
        if (tiling_.totalRows == 0 || tiling_.hiddenSize == 0 ||
            tiling_.intermediateSize == 0 || tiling_.outSize == 0) {
            return;
        }

        const uint64_t blockNum = ScalarMax<uint64_t>(1U, static_cast<uint64_t>(tiling_.usedCoreNum));
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        for (uint64_t row = blockIdx; row < tiling_.totalRows; row += blockNum) {
            ComputeOutput(row);
        }
    }

private:
    __aicore__ static float SigmoidScalar(float x)
    {
        return SwigluGatedMlpSigmoidApprox(x);
    }

    __aicore__ void ComputeOutput(uint64_t row)
    {
        for (uint64_t col = 0; col < tiling_.outSize; ++col) {
            float acc = 0.0f;
            for (uint64_t k = 0; k < tiling_.intermediateSize; ++k) {
                float gate = 0.0f;
                float up = 0.0f;
                for (uint64_t h = 0; h < tiling_.hiddenSize; ++h) {
                    const float x = xGm_.GetValue(row * tiling_.hiddenSize + h);
                    gate += x * gateUpWeightGm_.GetValue(h * tiling_.gateUpSize + k);
                    up += x * gateUpWeightGm_.GetValue(h * tiling_.gateUpSize + tiling_.intermediateSize + k);
                }
                acc += gate * SigmoidScalar(gate) * up * downWeightGm_.GetValue(k * tiling_.outSize + col);
            }
            yGm_.SetValue(row * tiling_.outSize + col, acc);
        }
    }

    GluTilingInfo tiling_ {};
    GlobalTensor<float> xGm_;
    GlobalTensor<float> gateUpWeightGm_;
    GlobalTensor<float> downWeightGm_;
    GlobalTensor<float> yGm_;
};

template <typename T>
class SwigluGatedMlpScalarSwigluStage {
public:
    __aicore__ SwigluGatedMlpScalarSwigluStage() = default;
    __aicore__ ~SwigluGatedMlpScalarSwigluStage() = default;

    __aicore__ void Init(GM_ADDR gateUpGm, GM_ADDR hiddenGm, const SwigluGatedMlpTilingData &tilingData)
    {
        tiling_.Parse(tilingData);
        gateUpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gateUpGm), tiling_.totalRows * tiling_.gateUpSize);
        hiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(hiddenGm),
            tiling_.totalRows * tiling_.intermediateSize);
    }

    __aicore__ void Process()
    {
        if (tiling_.totalRows == 0 || tiling_.intermediateSize == 0) {
            return;
        }

        const uint64_t total = tiling_.totalRows * tiling_.intermediateSize;
        const uint64_t blockNum = ScalarMax<uint64_t>(1U, static_cast<uint64_t>(tiling_.usedCoreNum));
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());

        for (uint64_t idx = blockIdx; idx < total; idx += blockNum) {
            const uint64_t row = idx / tiling_.intermediateSize;
            const uint64_t col = idx - row * tiling_.intermediateSize;
            const uint64_t gateOffset = row * tiling_.gateUpSize + col;
            const float gate = ScalarToFloat<T>(gateUpGm_.GetValue(gateOffset));
            const float up = ScalarToFloat<T>(gateUpGm_.GetValue(gateOffset + tiling_.intermediateSize));
            const float out = gate * SwigluGatedMlpSigmoidApprox(gate) * up;
            hiddenGm_.SetValue(row * tiling_.intermediateSize + col, ScalarFromFloat<T>(out));
        }
    }

private:
    GluTilingInfo tiling_ {};
    GlobalTensor<T> gateUpGm_;
    GlobalTensor<T> hiddenGm_;
};

template <typename T, int BUFFER_NUM>
class SwigluGatedMlpSwigluStage {
public:
    __aicore__ SwigluGatedMlpSwigluStage() = default;
    __aicore__ ~SwigluGatedMlpSwigluStage() = default;

    __aicore__ void Init(GM_ADDR gateUpGm, GM_ADDR hiddenGm, const SwigluGatedMlpTilingData &tilingData)
    {
        tiling_.Parse(tilingData);
        gateUpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gateUpGm), tiling_.totalRows * tiling_.gateUpSize);
        hiddenGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(hiddenGm),
            tiling_.totalRows * tiling_.intermediateSize);

        alignElems_ = (tiling_.dtypeSize == 0) ? 1U : ScalarMax<uint32_t>(1U, 32U / tiling_.dtypeSize);
        baseRows_ = ScalarMax<uint32_t>(1U, tiling_.swiBaseRows);
        baseCols_ = ScalarMax<uint32_t>(1U, tiling_.swiBaseCols);
        alignedBaseCols_ = AlignUp<uint32_t>(baseCols_, alignElems_);
        tileLength_ = static_cast<uint64_t>(baseRows_) * static_cast<uint64_t>(alignedBaseCols_);

        pipe_.InitBuffer(gateQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(upQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(calcBuf_, tileLength_ * sizeof(float) * 3U);
    }

    __aicore__ void Process()
    {
        if (tiling_.totalRows == 0 || tiling_.intermediateSize == 0) {
            return;
        }

        const uint64_t rowTiles = DivCeil<uint64_t>(tiling_.totalRows, static_cast<uint64_t>(baseRows_));
        const uint64_t colTiles = DivCeil<uint64_t>(tiling_.intermediateSize, static_cast<uint64_t>(baseCols_));
        const uint64_t totalTiles = rowTiles * colTiles;
        uint64_t blockNum = ScalarMax<uint64_t>(1U, static_cast<uint64_t>(GetBlockNum()));
        if ASCEND_IS_AIV {
            blockNum *= ScalarMax<uint64_t>(1U, static_cast<uint64_t>(GetTaskRation()));
        }
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());

        for (uint64_t tileIdx = blockIdx; tileIdx < totalTiles; tileIdx += blockNum) {
            const uint64_t rowTile = tileIdx / colTiles;
            const uint64_t colTile = tileIdx % colTiles;
            const uint64_t rowStart = rowTile * static_cast<uint64_t>(baseRows_);
            const uint64_t colStart = colTile * static_cast<uint64_t>(baseCols_);
            const uint32_t curRows = static_cast<uint32_t>(
                ScalarMin<uint64_t>(static_cast<uint64_t>(baseRows_), tiling_.totalRows - rowStart));
            const uint32_t curCols = static_cast<uint32_t>(
                ScalarMin<uint64_t>(static_cast<uint64_t>(baseCols_), tiling_.intermediateSize - colStart));
            const uint32_t alignedCols = AlignUp<uint32_t>(curCols, alignElems_);
            const uint64_t calcLen = static_cast<uint64_t>(curRows) * static_cast<uint64_t>(alignedCols);
            CopyIn(rowStart, colStart, curRows, curCols, alignedCols);
            Compute(calcLen);
            CopyOut(rowStart, colStart, curRows, curCols, alignedCols);
        }
    }

private:
    __aicore__ void CopyIn(uint64_t rowStart, uint64_t colStart, uint32_t curRows, uint32_t curCols,
        uint32_t alignedCols)
    {
        LocalTensor<T> gateLocal = gateQueue_.template AllocTensor<T>();
        LocalTensor<T> upLocal = upQueue_.template AllocTensor<T>();

        const uint64_t gateOffset = rowStart * tiling_.gateUpSize + colStart;
        const uint64_t upOffset = gateOffset + tiling_.intermediateSize;
        const uint32_t rightPad = static_cast<uint32_t>(alignedCols - curCols);
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(curCols * sizeof(T)),
            static_cast<uint32_t>((tiling_.gateUpSize - curCols) * sizeof(T)),
            static_cast<uint32_t>(rightPad * sizeof(T)),
            0};
        DataCopyPadExtParams<T> padParams{rightPad != 0U, 0, static_cast<uint8_t>(rightPad), ZeroValue<T>()};

        DataCopyPad(gateLocal, gateUpGm_[gateOffset], copyParams, padParams);
        DataCopyPad(upLocal, gateUpGm_[upOffset], copyParams, padParams);
        gateQueue_.template EnQue<T>(gateLocal);
        upQueue_.template EnQue<T>(upLocal);
    }

    __aicore__ void Compute(uint64_t calcLen)
    {
        LocalTensor<T> gateLocal = gateQueue_.template DeQue<T>();
        LocalTensor<T> upLocal = upQueue_.template DeQue<T>();
        LocalTensor<T> outLocal = outQueue_.template AllocTensor<T>();

        if constexpr (std::is_same_v<T, float>) {
            LocalTensor<float> tmp = calcBuf_.Get<float>();
            Sigmoid(tmp, gateLocal, calcLen);
            PipeBarrier<PIPE_V>();
            Mul(tmp, tmp, gateLocal, calcLen);
            PipeBarrier<PIPE_V>();
            Mul(outLocal, tmp, upLocal, calcLen);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<float> gateFp32 = calcBuf_.Get<float>();
            LocalTensor<float> upFp32 = gateFp32[calcLen];
            LocalTensor<float> tmp = upFp32[calcLen];

            Cast(gateFp32, gateLocal, RoundMode::CAST_NONE, calcLen);
            PipeBarrier<PIPE_V>();
            Cast(upFp32, upLocal, RoundMode::CAST_NONE, calcLen);
            PipeBarrier<PIPE_V>();
            Sigmoid(tmp, gateFp32, calcLen);
            PipeBarrier<PIPE_V>();
            Mul(gateFp32, gateFp32, tmp, calcLen);
            PipeBarrier<PIPE_V>();
            Mul(tmp, gateFp32, upFp32, calcLen);
            PipeBarrier<PIPE_V>();
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                Cast(outLocal, tmp, RoundMode::CAST_RINT, calcLen);
            } else {
                Cast(outLocal, tmp, RoundMode::CAST_NONE, calcLen);
            }
            PipeBarrier<PIPE_V>();
        }

        gateQueue_.template FreeTensor<T>(gateLocal);
        upQueue_.template FreeTensor<T>(upLocal);
        outQueue_.template EnQue<T>(outLocal);
    }

    __aicore__ void CopyOut(uint64_t rowStart, uint64_t colStart, uint32_t curRows, uint32_t curCols,
        uint32_t alignedCols)
    {
        LocalTensor<T> outLocal = outQueue_.template DeQue<T>();
        const uint64_t outOffset = rowStart * tiling_.intermediateSize + colStart;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows),
            static_cast<uint32_t>(curCols * sizeof(T)),
            static_cast<uint32_t>((alignedCols - curCols) * sizeof(T)),
            static_cast<uint32_t>((tiling_.intermediateSize - curCols) * sizeof(T)),
            0};
        DataCopyPad(hiddenGm_[outOffset], outLocal, copyParams);
        outQueue_.template FreeTensor<T>(outLocal);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gateQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> upQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue_;
    TBuf<TPosition::VECCALC> calcBuf_;

    GluTilingInfo tiling_ {};
    GlobalTensor<T> gateUpGm_;
    GlobalTensor<T> hiddenGm_;

    uint32_t alignElems_ = 1;
    uint32_t baseRows_ = 1;
    uint32_t baseCols_ = 1;
    uint32_t alignedBaseCols_ = 1;
    uint64_t tileLength_ = 1;
};

template <int BUFFER_NUM>
class SwigluGatedMlpKernelFp16 : public SwigluGatedMlpSwigluStage<half, BUFFER_NUM> {
};

template <int BUFFER_NUM>
class SwigluGatedMlpKernelFp32 : public SwigluGatedMlpSwigluStage<float, BUFFER_NUM> {
};

template <int BUFFER_NUM>
class SwigluGatedMlpKernelBf16 : public SwigluGatedMlpSwigluStage<bfloat16_t, BUFFER_NUM> {
};

}  // namespace swiglu_gated_mlp_kernel

#endif  // OP_KERNEL_SWIGLU_GATED_MLP_IMPL_HPP_
