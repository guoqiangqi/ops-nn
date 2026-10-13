/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file gmsq_int4_weight_to_int8_preprocess.h
 * \brief Expand packed signed int4 grouped weights to an int8 NZ workspace.
 *
 * Based on ops/gmm/grouped_matmul (arch35 int4_weight_to_int8_preprocess.h,
 * namespace renamed to GMSQ to keep the fusion operator self-contained). The legacy C0=64
 * path batches adjacent K blocks and skips empty experts to avoid a small-M fixed-cost floor.
 * Business weights
 * arrive as the legacy C0=64 KN-NZ int4 layout (torch int32 5D
 * (E, ceil(N/64), ceil(K/16), 16, 8) carrier reinterpreted as INT4), which is served by
 * ConvertNzTile (inputTransposedNz=false, inputNzC032=false).
 *
 * ND weights are expanded linearly; A5 C0=32 KN-NZ and special ENK-NZ inputs are also
 * supported for completeness.
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include <kernel_basic_intf.h>
#else
#include <kernel_operator.h>
#include <kernel_operator_intf.h>
#endif
#include <blaze/gemm/utils/common_utils.h>
#include <blaze/gemm/utils/layout_utils.h>

namespace GMSQ::INT4_PREPROCESS {

using AscendC::int4b_t;
using Blaze::Gemm::IsTrans;
using Blaze::Gemm::IsWeightNz;

template <class LayoutB_>
class Int4WeightToInt8Preprocess {
public:
    using LayoutB = LayoutB_;

    struct Params {
        GM_ADDR weightGmAddr{nullptr};
        GM_ADDR workspaceGmAddr{nullptr};
        GM_ADDR groupListGmAddr{nullptr};
        uint64_t groupNum{0};
        uint64_t n{0};
        uint64_t k{0};
        uint8_t groupListType{0};
        // The V5 special format stores logical [E, N, K] as INT4 NZ. The
        // expanded workspace is always the standard INT8 [E, K, N] NZ layout.
        bool inputTransposedNz{false};
        // A5 npu_format_cast(INT8 NZ) + npu_convert_weight_to_int4pack produces
        // an INT32 carrier with C0=4. ACLNN reinterprets it as logical INT4
        // C0=32 without moving bytes. This applies to both normal KN-NZ and
        // special ENK-NZ inputs.
        bool inputNzC032{false};
    };

    __aicore__ inline Int4WeightToInt8Preprocess() {}
    __aicore__ inline ~Int4WeightToInt8Preprocess() {}

    __aicore__ inline void Init(const Params &params, AscendC::TPipe *pipe)
    {
        groupNum_ = params.groupNum;
        n_ = params.n;
        k_ = params.k;
        groupListType_ = params.groupListType;
        inputTransposedNz_ = params.inputTransposedNz;
        inputNzC032_ = params.inputNzC032;
        if constexpr (WEIGHT_NZ) {
            nzInputInnerAxis_ = inputNzC032_ ? NZ_INT8_INNER_AXIS : NZ_INT4_INNER_AXIS;
            nzOutputWideBlockCount_ = CeilDiv(n_, static_cast<uint64_t>(NZ_INT8_INNER_AXIS));
            nzOutputNarrowBlockCount_ = CeilDiv(k_, static_cast<uint64_t>(NZ_NARROW_AXIS));
            if (inputTransposedNz_) {
                nzInputWideBlockCount_ = CeilDiv(k_, static_cast<uint64_t>(nzInputInnerAxis_));
                nzInputNarrowBlockCount_ = CeilDiv(n_, static_cast<uint64_t>(NZ_NARROW_AXIS));
                workItemCount_ = groupNum_ * nzInputWideBlockCount_ * nzOutputWideBlockCount_;
            } else if (inputNzC032_) {
                elementCount_ =
                    groupNum_ * nzOutputWideBlockCount_ * nzOutputNarrowBlockCount_ * NZ_OUTPUT_TILE_ELEMENTS;
                workItemCount_ = CeilDiv(elementCount_, static_cast<uint64_t>(NZ_LINEAR_TILE_ELEMENTS));
            } else {
                nzInputWideBlockCount_ = CeilDiv(n_, static_cast<uint64_t>(NZ_INT4_INNER_AXIS));
                nzInputNarrowBlockCount_ = CeilDiv(k_, static_cast<uint64_t>(NZ_NARROW_AXIS));
                // Legacy C0=64 NZ is contiguous along the K-block axis. Process a batch
                // of K blocks per queue/cast/DMA transaction instead of paying that
                // setup cost for every 16x64 tile. For the production 3584x6144x14
                // weight this reduces work items from 301056 to 5376.
                nzInputNarrowBatchCount_ =
                    CeilDiv(nzInputNarrowBlockCount_, static_cast<uint64_t>(NZ_K_BLOCKS_PER_BATCH));
                workItemCount_ = groupNum_ * nzInputWideBlockCount_ * nzInputNarrowBatchCount_;
            }
        } else {
            elementCount_ = groupNum_ * n_ * k_;
            workItemCount_ = CeilDiv(elementCount_, static_cast<uint64_t>(LINEAR_TILE_ELEMENTS));
        }
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int4b_t *>(params.weightGmAddr));
        workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(params.workspaceGmAddr));
        groupListGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(params.groupListGmAddr), groupNum_);
        if ASCEND_IS_AIV {
            pipe->InitBuffer(weightQueue_, 1, LOCAL_TILE_ELEMENTS / INT4_ELEMENTS_PER_BYTE);
            pipe->InitBuffer(outputQueue_, 1, LOCAL_TILE_ELEMENTS * sizeof(int8_t));
            pipe->InitBuffer(castBuffer_, LOCAL_TILE_ELEMENTS * sizeof(half));
            if constexpr (WEIGHT_NZ) {
                pipe->InitBuffer(nzTransposeBuffer_, NZ_OUTPUT_TILE_ELEMENTS * sizeof(int8_t));
            }
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            return;
        }
        if (workItemCount_ == 0) {
            return;
        }

        const uint64_t taskIdx = AscendC::GetBlockIdx();
        const uint64_t taskCount = static_cast<uint64_t>(AscendC::GetBlockNum()) * AscendC::GetTaskRation();
        if (taskCount == 0) {
            return;
        }
        for (uint64_t workItemIdx = taskIdx; workItemIdx < workItemCount_; workItemIdx += taskCount) {
            if constexpr (WEIGHT_NZ) {
                if (inputTransposedNz_) {
                    ConvertTransposedNzTile(workItemIdx);
                } else if (inputNzC032_) {
                    const uint64_t elementOffset = workItemIdx * NZ_LINEAR_TILE_ELEMENTS;
                    const uint32_t actualElements = static_cast<uint32_t>(
                        Min(elementCount_ - elementOffset, static_cast<uint64_t>(NZ_LINEAR_TILE_ELEMENTS)));
                    ConvertLinearTile(elementOffset, actualElements);
                } else {
                    const uint64_t blocksPerGroup = nzInputWideBlockCount_ * nzInputNarrowBatchCount_;
                    const uint64_t groupIdx = workItemIdx / blocksPerGroup;
                    // The GMM never reads an empty expert's weight. Avoid expanding it,
                    // which is especially important for decode/small-M routing.
                    if (IsGroupActive(groupIdx)) {
                        ConvertNzTileBatch(workItemIdx);
                    }
                }
            } else {
                const uint64_t elementOffset = workItemIdx * LINEAR_TILE_ELEMENTS;
                const uint32_t actualElements = static_cast<uint32_t>(
                    Min(elementCount_ - elementOffset, static_cast<uint64_t>(LINEAR_TILE_ELEMENTS)));
                ConvertLinearTile(elementOffset, actualElements);
            }
        }
    }

    __aicore__ inline void operator()(const Params &params, AscendC::TPipe *pipe)
    {
        Init(params, pipe);
        Process();
    }

private:
    static constexpr uint32_t DATA_BLOCK_BYTES = 32;
    static constexpr uint32_t INT4_ELEMENTS_PER_BYTE = 2;
    static constexpr uint32_t INT4_ELEMENTS_PER_BLOCK = DATA_BLOCK_BYTES * INT4_ELEMENTS_PER_BYTE;
    static constexpr uint32_t LINEAR_TILE_ELEMENTS = 24 * 1024;
    static constexpr uint32_t NZ_NARROW_AXIS = 16;
    static constexpr uint32_t NZ_INT4_INNER_AXIS = 64;
    static constexpr uint32_t NZ_INT8_INNER_AXIS = 32;
    static constexpr uint32_t NZ_INPUT_TILE_ELEMENTS = NZ_NARROW_AXIS * NZ_INT4_INNER_AXIS;
    static constexpr uint32_t NZ_OUTPUT_TILE_ELEMENTS = NZ_NARROW_AXIS * NZ_INT8_INNER_AXIS;
    static constexpr uint32_t NZ_LINEAR_TILE_ELEMENTS = 2 * NZ_INPUT_TILE_ELEMENTS;
    // K=3584 has 224 K16 blocks. A batch of 56 makes exactly four batches per
    // N64 block while keeping the stage-0 UB footprint below 200 KiB:
    // 28 KiB packed input + 56 KiB int8 output + 112 KiB half cast + 512 B.
    static constexpr uint32_t NZ_K_BLOCKS_PER_BATCH = 56;
    static constexpr uint32_t NZ_BATCH_ELEMENTS = NZ_K_BLOCKS_PER_BATCH * NZ_INPUT_TILE_ELEMENTS;
    static constexpr bool WEIGHT_NZ = IsWeightNz<LayoutB>::value;
    static constexpr bool TRANS_B = IsTrans<LayoutB>::value;
    static constexpr uint32_t LOCAL_TILE_ELEMENTS =
        WEIGHT_NZ ? (NZ_BATCH_ELEMENTS > NZ_LINEAR_TILE_ELEMENTS ? NZ_BATCH_ELEMENTS : NZ_LINEAR_TILE_ELEMENTS) :
                    LINEAR_TILE_ELEMENTS;

    template <class T>
    __aicore__ inline static T Min(T lhs, T rhs)
    {
        return lhs < rhs ? lhs : rhs;
    }

    template <class T>
    __aicore__ inline static T CeilDiv(T value, T divisor)
    {
        return (value + divisor - 1) / divisor;
    }

    __aicore__ inline void ConvertLinearTile(uint64_t elementOffset, uint32_t actualElements)
    {
        const uint32_t alignedElements =
            static_cast<uint32_t>(CeilDiv(actualElements, INT4_ELEMENTS_PER_BLOCK) * INT4_ELEMENTS_PER_BLOCK);
        auto weightLocal = weightQueue_.AllocTensor<int4b_t>();
        const AscendC::DataCopyExtParams copyInParams{
            1, static_cast<uint32_t>(CeilDiv(actualElements, INT4_ELEMENTS_PER_BYTE)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int4b_t> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(weightLocal, weightGm_[elementOffset], copyInParams, padParams);
        weightQueue_.EnQue(weightLocal);

        weightLocal = weightQueue_.DeQue<int4b_t>();
        auto outputLocal = outputQueue_.AllocTensor<int8_t>();
        auto castLocal = castBuffer_.Get<half>();
        AscendC::Cast(castLocal, weightLocal, AscendC::RoundMode::CAST_NONE, alignedElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outputLocal, castLocal, AscendC::RoundMode::CAST_NONE, alignedElements);
        outputQueue_.EnQue(outputLocal);
        weightQueue_.FreeTensor(weightLocal);

        outputLocal = outputQueue_.DeQue<int8_t>();
        const AscendC::DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(actualElements * sizeof(int8_t)), 0, 0,
                                                       0};
        AscendC::DataCopyPad(workspaceGm_[elementOffset], outputLocal, copyOutParams);
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline bool IsGroupActive(uint64_t groupIdx)
    {
        const int64_t groupEndOrLength = groupListGm_.GetValue(groupIdx);
        if (groupListType_ == 1U) {
            return groupEndOrLength > 0;
        }
        const int64_t groupBegin = groupIdx == 0 ? 0 : groupListGm_.GetValue(groupIdx - 1);
        return groupEndOrLength > groupBegin;
    }

    __aicore__ inline void ConvertNzTileBatch(uint64_t workItemIdx)
    {
        const uint64_t blocksPerGroup = nzInputWideBlockCount_ * nzInputNarrowBatchCount_;
        const uint64_t groupIdx = workItemIdx / blocksPerGroup;
        const uint64_t blockInGroup = workItemIdx % blocksPerGroup;
        const uint64_t wideBlockIdx = blockInGroup / nzInputNarrowBatchCount_;
        const uint64_t narrowBatchIdx = blockInGroup % nzInputNarrowBatchCount_;
        const uint64_t firstNarrowBlockIdx = narrowBatchIdx * NZ_K_BLOCKS_PER_BATCH;
        const uint32_t actualKBlocks = static_cast<uint32_t>(Min(
            nzInputNarrowBlockCount_ - firstNarrowBlockIdx, static_cast<uint64_t>(NZ_K_BLOCKS_PER_BATCH)));
        const uint32_t actualElements = actualKBlocks * NZ_INPUT_TILE_ELEMENTS;
        const uint64_t inputElementOffset =
            ((groupIdx * nzInputWideBlockCount_ + wideBlockIdx) * nzInputNarrowBlockCount_ + firstNarrowBlockIdx) *
            NZ_INPUT_TILE_ELEMENTS;

        auto weightLocal = weightQueue_.AllocTensor<int4b_t>();
        const AscendC::DataCopyExtParams copyInParams{
            1, static_cast<uint32_t>(actualElements / INT4_ELEMENTS_PER_BYTE), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int4b_t> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(weightLocal, weightGm_[inputElementOffset], copyInParams, padParams);
        weightQueue_.EnQue(weightLocal);

        weightLocal = weightQueue_.DeQue<int4b_t>();
        auto outputLocal = outputQueue_.AllocTensor<int8_t>();
        auto castLocal = castBuffer_.Get<half>();
        AscendC::Cast(castLocal, weightLocal, AscendC::RoundMode::CAST_NONE, actualElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outputLocal, castLocal, AscendC::RoundMode::CAST_NONE, actualElements);
        outputQueue_.EnQue(outputLocal);
        weightQueue_.FreeTensor(weightLocal);

        outputLocal = outputQueue_.DeQue<int8_t>();
        const uint64_t firstOutputWideBlock = wideBlockIdx * 2;
        CopyNzHalfBatchToGm(outputLocal, groupIdx, firstNarrowBlockIdx, firstOutputWideBlock, 0, actualKBlocks);
        if (firstOutputWideBlock + 1 < nzOutputWideBlockCount_) {
            CopyNzHalfBatchToGm(outputLocal, groupIdx, firstNarrowBlockIdx, firstOutputWideBlock + 1,
                                NZ_INT8_INNER_AXIS, actualKBlocks);
        }
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline void ConvertTransposedNzTile(uint64_t workItemIdx)
    {
        const uint64_t blocksPerGroup = nzInputWideBlockCount_ * nzOutputWideBlockCount_;
        const uint64_t groupIdx = workItemIdx / blocksPerGroup;
        const uint64_t blockInGroup = workItemIdx % blocksPerGroup;
        const uint64_t inputKBlockIdx = blockInGroup / nzOutputWideBlockCount_;
        const uint64_t outputN32BlockIdx = blockInGroup % nzOutputWideBlockCount_;
        const uint64_t firstInputN16BlockIdx = outputN32BlockIdx * 2;
        const uint32_t validNHalves =
            static_cast<uint32_t>(Min(nzInputNarrowBlockCount_ - firstInputN16BlockIdx, static_cast<uint64_t>(2)));

        auto weightLocal = weightQueue_.AllocTensor<int4b_t>();
        const uint32_t inputTileElements = NZ_NARROW_AXIS * nzInputInnerAxis_;
        const AscendC::DataCopyExtParams copyInParams{1, inputTileElements / INT4_ELEMENTS_PER_BYTE, 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int4b_t> padParams{false, 0, 0, 0};
        for (uint32_t halfIdx = 0; halfIdx < validNHalves; ++halfIdx) {
            const uint64_t inputElementOffset =
                ((groupIdx * nzInputWideBlockCount_ + inputKBlockIdx) * nzInputNarrowBlockCount_ +
                 firstInputN16BlockIdx + halfIdx) *
                inputTileElements;
            AscendC::DataCopyPad(weightLocal[halfIdx * inputTileElements], weightGm_[inputElementOffset], copyInParams,
                                 padParams);
        }
        weightQueue_.EnQue(weightLocal);

        weightLocal = weightQueue_.DeQue<int4b_t>();
        auto sourceLocal = outputQueue_.AllocTensor<int8_t>();
        auto castLocal = castBuffer_.Get<half>();
        const uint32_t castElements = validNHalves * inputTileElements;
        AscendC::Cast(castLocal, weightLocal, AscendC::RoundMode::CAST_NONE, castElements);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(sourceLocal, castLocal, AscendC::RoundMode::CAST_NONE, castElements);
        outputQueue_.EnQue(sourceLocal);
        weightQueue_.FreeTensor(weightLocal);

        sourceLocal = outputQueue_.DeQue<int8_t>();
        auto outputLocal = nzTransposeBuffer_.Get<int8_t>();
        const uint64_t firstK = inputKBlockIdx * nzInputInnerAxis_;
        const uint32_t kPartCount = nzInputInnerAxis_ / NZ_NARROW_AXIS;
        for (uint32_t kPart = 0; kPart < kPartCount; ++kPart) {
            const uint64_t outputK16BlockIdx = inputKBlockIdx * kPartCount + kPart;
            if (outputK16BlockIdx >= nzOutputNarrowBlockCount_) {
                break;
            }
            AscendC::Duplicate(outputLocal, static_cast<int8_t>(0), NZ_OUTPUT_TILE_ELEMENTS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            const uint32_t validK =
                static_cast<uint32_t>(Min(k_ - firstK - kPart * NZ_NARROW_AXIS, static_cast<uint64_t>(NZ_NARROW_AXIS)));
            const uint64_t firstN = outputN32BlockIdx * NZ_INT8_INNER_AXIS;
            const uint32_t validN = static_cast<uint32_t>(Min(n_ - firstN, static_cast<uint64_t>(NZ_INT8_INNER_AXIS)));
            for (uint32_t kIdx = 0; kIdx < validK; ++kIdx) {
                for (uint32_t nIdx = 0; nIdx < validN; ++nIdx) {
                    const uint32_t halfIdx = nIdx / NZ_NARROW_AXIS;
                    const uint32_t nInHalf = nIdx % NZ_NARROW_AXIS;
                    const uint32_t sourceOffset =
                        halfIdx * inputTileElements + nInHalf * nzInputInnerAxis_ + kPart * NZ_NARROW_AXIS + kIdx;
                    outputLocal.SetValue(kIdx * NZ_INT8_INNER_AXIS + nIdx, sourceLocal.GetValue(sourceOffset));
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            const uint64_t outputElementOffset =
                ((groupIdx * nzOutputWideBlockCount_ + outputN32BlockIdx) * nzOutputNarrowBlockCount_ +
                 outputK16BlockIdx) *
                NZ_OUTPUT_TILE_ELEMENTS;
            const AscendC::DataCopyExtParams copyOutParams{1, NZ_OUTPUT_TILE_ELEMENTS * sizeof(int8_t), 0, 0, 0};
            AscendC::DataCopyPad(workspaceGm_[outputElementOffset], outputLocal, copyOutParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }
        outputQueue_.FreeTensor(sourceLocal);
    }

    __aicore__ inline void CopyNzHalfBatchToGm(AscendC::LocalTensor<int8_t> outputLocal, uint64_t groupIdx,
                                               uint64_t firstNarrowBlockIdx, uint64_t outputWideBlockIdx,
                                               uint32_t localElementOffset, uint32_t kBlockCount)
    {
        const uint64_t outputElementOffset =
            ((groupIdx * nzOutputWideBlockCount_ + outputWideBlockIdx) * nzOutputNarrowBlockCount_ +
             firstNarrowBlockIdx) * NZ_OUTPUT_TILE_ELEMENTS;
        // Each source row contains 64 int8 values. Across adjacent K blocks the
        // selected 32-value halves form one regular 2D DMA: blockLen=32 B,
        // srcStride=32 B, dstStride=0. Thus the whole batch needs one MTE3 op.
        const AscendC::DataCopyExtParams copyOutParams{
            static_cast<uint16_t>(kBlockCount * NZ_NARROW_AXIS),
            NZ_INT8_INNER_AXIS * sizeof(int8_t), 1, 0, 0};
        AscendC::DataCopyPad(workspaceGm_[outputElementOffset], outputLocal[localElementOffset], copyOutParams);
    }

    AscendC::GlobalTensor<int4b_t> weightGm_;
    AscendC::GlobalTensor<int8_t> workspaceGm_;
    AscendC::GlobalTensor<int64_t> groupListGm_;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> weightQueue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outputQueue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> castBuffer_;
    AscendC::TBuf<AscendC::TPosition::VECOUT> nzTransposeBuffer_;
    uint64_t groupNum_{0};
    uint64_t n_{0};
    uint64_t k_{0};
    uint64_t elementCount_{0};
    uint64_t workItemCount_{0};
    uint64_t nzInputWideBlockCount_{0};
    uint64_t nzInputNarrowBlockCount_{0};
    uint64_t nzInputNarrowBatchCount_{0};
    uint64_t nzOutputWideBlockCount_{0};
    uint64_t nzOutputNarrowBlockCount_{0};
    uint32_t nzInputInnerAxis_{NZ_INT4_INNER_AXIS};
    uint8_t groupListType_{0};
    bool inputTransposedNz_{false};
    bool inputNzC032_{false};
};

} // namespace GMSQ::INT4_PREPROCESS
