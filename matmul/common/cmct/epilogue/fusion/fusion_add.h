/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fusion_add.h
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
template <typename DataTypeOut_, typename DataTypeIn_, typename DataTypeX3_ = DataTypeIn_>
class FusionAdd {
public:
    using DataTypeOut = DataTypeOut_;
    using DataTypeIn = DataTypeIn_;
    using DataTypeX3 = DataTypeX3_;
    __aicore__ inline FusionAdd(){};

    struct Arguments {
        GM_ADDR inputGmAddr{nullptr};
    };

    struct Params {
        GM_ADDR inputGmAddr{nullptr};
    };

    static constexpr uint16_t ZERO_FLAG = 0;
    static const int32_t FIRST_DIM = 0;
    static const int32_t SECOND_DIM = 1;
    static const int32_t THIRD_DIM = 2;
    AscendC::LocalTensor<DataTypeIn> inputLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::LocalTensor<DataTypeX3> x3ReadLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::GlobalTensor<DataTypeX3> inputGlobal_;
    int64_t stageSize_ = 0;

    int64_t ubCalcM_{0};
    int64_t ubCalcN_{0};
    int64_t strideN_{0};
    bool needNdDma_{false};
    bool fixp1v2_{false};

    template <class LocalTensor>
    __aicore__ inline void Init(
        Params const& params, LocalTensor ubTensor, int64_t ubCalcM, int64_t ubCalcN, int64_t& ubOffset,
        int64_t& stageSize, uint64_t m = 0, bool needNdDma = false)
    {
        blockAlign = (DataTypeX3 == DataTypeIn) ? (32L / sizeof(DataTypeOut)) : 16L;
        static constexpr int64_t stageNum = 2;
        inputGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ DataTypeX3*>(params.inputGmAddr));
        int64_t lastUBSize = AscendC::TOTAL_UB_SIZE - ubOffset * sizeof(DataTypeIn);
        int64_t bytesPerStageElem = sizeof(DataTypeIn);
        if constexpr (!AscendC::IsSameType<DataTypeX3, DataTypeIn>::value) {
            bytesPerStageElem += sizeof(DataTypeX3);
        }
        stageSize_ = AscendC::Std::min(
            static_cast<int64_t>(lastUBSize / stageNum / bytesPerStageElem / ubCalcN * ubCalcN), ubCalcM * ubCalcN);
        needNdDma_ = needNdDma;
        if (needNdDma_) {
            int64_t batchSize = m * ubCalcN;
            stageSize_ = stageSize_ / batchSize * batchSize;
        }
        if (m > 0) {
            fixp1v2_ = true;
        }
        if constexpr (!AscendC::IsSameType<DataTypeX3, DataTypeIn>::value) {
            x3ReadLocal_ = ubTensor[ubOffset].template ReinterpretCast<DataTypeX3>();
            int64_t x3ReadBytes = stageSize_ * sizeof(DataTypeX3);
            int64_t x3ReadSizeAsIn = x3ReadBytes / sizeof(DataTypeIn);
            ubOffset += x3ReadSizeAsIn;
        }
        inputLocal_ = ubTensor[ubOffset];
        ubOffset += stageSize_;
        stageSize = stageSize_;
    }

    __aicore__ inline void CastX3Rows(
        AscendC::LocalTensor<DataTypeIn>& castLocal, const AscendC::LocalTensor<DataTypeX3>& readLocal,
        int64_t rowCount, int64_t rowStride)
    {
        for (int64_t row = 0; row < rowCount; ++row) {
            int64_t rowOffset = row * rowStride;
            Cast(castLocal[rowOffset], readLocal[rowOffset], AscendC::RoundMode::CAST_RINT, rowStride);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void operator()(
        const AscendC::LocalTensor<DataTypeIn>& srcLocal, AscendC::LocalTensor<DataTypeIn>& outputLocal,
        int64_t offset, int64_t curAivM, int64_t curAivN, int64_t strideN, int64_t stageSize)
    {
        int64_t curAivNAlign = fixp1v2_ ? CeilAlign(curAivN, AscendC::BLOCK_CUBE) : AscendC::Align(curAivN, blockAlign);
        int64_t rowCount = stageSize / curAivNAlign;
        if (!needNdDma_) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            uint16_t blockCount = static_cast<uint16_t>(stageSize / curAivNAlign);
            uint32_t blockLen = static_cast<uint32_t>(curAivN * sizeof(DataTypeX3));
            uint32_t srcStride = static_cast<uint32_t>((strideN - curAivN) * sizeof(DataTypeX3));
            uint32_t dstSrtide =
                fixp1v2_ ? static_cast<uint32_t>((curAivNAlign - curAivN) * sizeof(DataTypeX3) / UB_ALIGN_SIZE) : 0;
            AscendC::DataCopyExtParams copyParams{blockCount, blockLen, srcStride, dstSrtide, 0};
            AscendC::DataCopyPadExtParams<DataTypeX3> padParams{false, 0, 0, 0};
            if constexpr (AscendC::IsSameType<DataTypeX3, DataTypeIn>::value) {
                AscendC::DataCopyPad(inputLocal_, inputGlobal_[offset], copyParams, padParams);
            } else {
                AscendC::DataCopyPad(x3ReadLocal_, inputGlobal_[offset], copyParams, padParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                CastX3Rows(inputLocal_, x3ReadLocal_, rowCount, curAivNAlign);
            }
        } else {
            int64_t curBatch = stageSize / curAivNAlign / curAivM;
            AscendC::MultiCopyParams<DataTypeX3, DIM_SIZE_THREE> ndDmaParams;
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
            if constexpr (AscendC::IsSameType<DataTypeX3, DataTypeIn>::value) {
                AscendC::DataCopy(inputLocal_, inputGlobal_, ndDmaParams);
            } else {
                AscendC::DataCopy(x3ReadLocal_, inputGlobal_, ndDmaParams);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                CastX3Rows(inputLocal_, x3ReadLocal_, rowCount, curAivNAlign);
            }
        }
        if constexpr (AscendC::IsSameType<DataTypeX3, DataTypeIn>::value) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
        }

        AscendC::Add(outputLocal, inputLocal_, srcLocal, stageSize);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __host_aicore__ static Params InitParams(Arguments const& args, GM_ADDR /* workspaceGm */)
    {
        return {args.inputGmAddr};
    }
private:
    int32_t blockAlign = 16L;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
