/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fusion_mul.h
 * \brief
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "../../utils/common_utils.h"
#include "../../utils/device_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {
template <typename DataTypeOut_, typename DataTypeIn_>
class FusionMul {
public:
    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;
    __aicore__ inline FusionMul(){};

    struct Arguments {
        GM_ADDR inputGmAddr{nullptr};
    };

    struct Params {
        GM_ADDR inputGmAddr{nullptr};
        bool x3BatchBroadcast{false};
        int64_t x3M{0};
    };

    static constexpr uint16_t ZERO_FLAG = 0;
    static const int32_t FIRST_DIM = 0;
    static const int32_t SECOND_DIM = 1;
    static const int32_t THIRD_DIM = 2;
    AscendC::LocalTensor<DataTypeIn> inputLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::GlobalTensor<DataTypeIn> inputGlobal_;
    int64_t stageSize_{0};
    int64_t ubCalcM_{0};
    int64_t ubCalcN_{0};
    int64_t strideN_{0};
    bool needNdDma_{false};
    bool fixp1v2_{false};
    bool x3BatchBroadcast_{false};
    int64_t x3M_{0};

    template <class LocalTensor>
    __aicore__ inline void Init(Params const& params, LocalTensor ubTensor, int64_t ubCalcM, int64_t ubCalcN,
                                int64_t& ubOffset, int64_t& stageSize, uint64_t m = 0, bool needNdDma = false)
    {
        static constexpr int64_t stageNum = 2;
        inputGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ DataTypeIn*>(params.inputGmAddr));
        int64_t lastUBSize = AscendC::TOTAL_UB_SIZE - ubOffset * sizeof(DataTypeIn);
        ASCENDC_ASSERT((lastUBSize > ubCalcN * sizeof(DataTypeIn)), {
            KERNEL_LOG(KERNEL_ERROR, , "ub size limit %ld, %ld!", lastUBSize, ubCalcN * sizeof(DataTypeIn));
        });
        stageSize_ = AscendC::Std::min(
            static_cast<int64_t>(lastUBSize / stageNum / sizeof(DataTypeIn_) / ubCalcN * ubCalcN), ubCalcM * ubCalcN);
        needNdDma_ = needNdDma;
        x3BatchBroadcast_ = params.x3BatchBroadcast;
        x3M_ = params.x3M;
        if (needNdDma_) {
            int64_t batchSize = m * ubCalcN;
            stageSize_ = stageSize_ / batchSize * batchSize;
        }
        if (m > 0) {
            fixp1v2_ = true;
        }
        inputLocal_ = ubTensor[ubOffset];
        ubOffset += stageSize_;
        stageSize = stageSize_;
    }

    __aicore__ inline void operator()(const AscendC::LocalTensor<DataTypeIn>& srcLocal,
                                      AscendC::LocalTensor<DataTypeOut>& outputLocal, int64_t offset, int64_t curAivM,
                                      int64_t curAivN, int strideN, int64_t stageSize)
    {
        int64_t curAivNAlign = fixp1v2_ ? CeilAlign(curAivN, AscendC::BLOCK_CUBE) : AlignBlock<DataTypeIn>(curAivN);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
        if (!needNdDma_) {
            uint16_t blockCount = static_cast<uint16_t>(stageSize / curAivNAlign);
            uint32_t blockLen = static_cast<uint32_t>(curAivN * sizeof(DataTypeOut));
            uint32_t srcStride = static_cast<uint32_t>((strideN - curAivN) * sizeof(DataTypeIn));
            uint32_t dstStride =
                fixp1v2_ ? static_cast<uint32_t>((curAivNAlign - curAivN) * sizeof(DataTypeOut) / UB_ALIGN_SIZE) : 0;
            AscendC::DataCopyExtParams copyParams{blockCount, blockLen, srcStride, dstStride, 0};
            AscendC::DataCopyPadExtParams<DataTypeIn> padParams{true, 0, 0, 0};
            if (!x3BatchBroadcast_ || x3M_ <= 0) {
                AscendC::DataCopyPad(inputLocal_, inputGlobal_[offset], copyParams, padParams);
            } else {
                int64_t rowCount = stageSize / curAivNAlign;
                int64_t colOffset = offset % strideN;
                int64_t rowOffset = offset / strideN;
                for (int64_t row = 0; row < rowCount;) {
                    int64_t x3Row = (rowOffset + row) % x3M_;
                    int64_t segRows = AscendC::Std::min(rowCount - row, x3M_ - x3Row);
                    int64_t x3Offset = x3Row * strideN + colOffset;
                    AscendC::DataCopyExtParams segmentCopyParams{
                        static_cast<uint16_t>(segRows), blockLen, srcStride, dstStride, 0};
                    AscendC::DataCopyPad(inputLocal_[row * curAivNAlign], inputGlobal_[x3Offset], segmentCopyParams,
                        padParams);
                    row += segRows;
                }
            }
        } else {
            int64_t curBatch = stageSize / curAivNAlign / curAivM;
            AscendC::MultiCopyParams<DataTypeIn, DIM_SIZE_THREE> ndDmaParams;
            ndDmaParams.loopInfo.loopSrcStride[FIRST_DIM] = 1;
            ndDmaParams.loopInfo.loopSrcStride[SECOND_DIM] = static_cast<uint32_t>(strideN);
            ndDmaParams.loopInfo.loopSrcStride[THIRD_DIM] = 0;
            ndDmaParams.loopInfo.loopDstStride[FIRST_DIM] = 1;
            ndDmaParams.loopInfo.loopDstStride[SECOND_DIM] = static_cast<uint32_t>(curAivNAlign);
            ndDmaParams.loopInfo.loopDstStride[THIRD_DIM] = static_cast<uint32_t>(curAivNAlign * curAivM);
            ndDmaParams.loopInfo.loopSize[FIRST_DIM] = static_cast<uint32_t>(strideN);
            ndDmaParams.loopInfo.loopSize[SECOND_DIM] = static_cast<uint32_t>(curAivM);
            ndDmaParams.loopInfo.loopSize[THIRD_DIM] = static_cast<uint32_t>(curBatch);
            ndDmaParams.loopInfo.loopLpSize[FIRST_DIM] = 0;
            ndDmaParams.loopInfo.loopLpSize[SECOND_DIM] = 0;
            ndDmaParams.loopInfo.loopLpSize[THIRD_DIM] = 0;
            ndDmaParams.loopInfo.loopRpSize[FIRST_DIM] = static_cast<uint8_t>(curAivNAlign - strideN);
            ndDmaParams.loopInfo.loopRpSize[SECOND_DIM] = 0;
            ndDmaParams.loopInfo.loopRpSize[THIRD_DIM] = 0;
            AscendC::DataCopy(inputLocal_, inputGlobal_, ndDmaParams);
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
        AscendC::Mul(outputLocal, inputLocal_, srcLocal, stageSize);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __host_aicore__ static Params InitParams(Arguments const& args, GM_ADDR /* workspaceGm */)
    {
        return {args.inputGmAddr, false, 0};
    }
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct

