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
// DataTypeOut_ = MmDataTypeIn_ + X3Type_
template <typename DataTypeOut_, typename MmDataTypeIn_, typename X3Type_ = MmDataTypeIn_>
class FusionAdd {
public:
    using DataTypeOut = DataTypeOut_;
    using MmDataTypeIn = MmDataTypeIn_;
    using X3Type = X3Type_;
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
    // 是否支持 epilogue 的 baseM*baseN 连续 workspace 路径
    static constexpr bool kSupportsWorkspaceCopy = true;
    // 升精度判定：MmDataTypeIn 与 X3Type 不同时，需要把 X3 cast 到 MmDataTypeIn 再相加
    static constexpr bool highPrecision = !AscendC::IsSameType<MmDataTypeIn, X3Type>::value;
    AscendC::LocalTensor<X3Type> inputLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    // highPrecision=true 时使用：cast 后的 x3
    AscendC::LocalTensor<MmDataTypeIn> castedInputLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::GlobalTensor<X3Type> inputGlobal_;
    int64_t stageSize_ = 0;

    int64_t ubCalcM_{0};
    int64_t ubCalcN_{0};
    int64_t strideN_{0};
    bool needNdDma_{false};
    bool fixp1v2_{false};

    template <class LocalTensor>
    __aicore__ inline void Init(
        Params const& params, LocalTensor ubTensor, int64_t ubCalcM, int64_t ubCalcN, int64_t& ubOffset,
        int64_t& stageSize, uint64_t m = 0, bool needNdDma = false, uint64_t n = 0)
    {
        static constexpr int64_t stageNum = highPrecision ? 3 : 2;
        inputGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ X3Type*>(params.inputGmAddr)); // get x3 from gm
        int64_t lastUBSize = AscendC::TOTAL_UB_SIZE - ubOffset * sizeof(MmDataTypeIn);
        // 单 stage 字节预算：低精度路径只算一份 inputLocal_(X3Type)；
        // 升精度路径还要再扣掉 castedInputLocal_(MmDataTypeIn)
        // constexpr int64_t bytesPerElem =
        //     static_cast<int64_t>(sizeof(X3Type)) + (highPrecision ? static_cast<int64_t>(sizeof(MmDataTypeIn)) : 0);
        stageSize_ = AscendC::Std::min(
            static_cast<int64_t>(lastUBSize / stageNum / sizeof(MmDataTypeIn) / ubCalcN * ubCalcN),
            ubCalcM * ubCalcN);
        // 情况3 workspace N>blockShapeN：cLocal_[0] 每行占 32B，有效数据仅 blockShapeN(=n) 个元素
        if (n > 0 && n < ubCalcN) {
            stageSize_ = stageSize_ / ubCalcN * static_cast<int64_t>(n);
        }
        needNdDma_ = needNdDma;
        if (needNdDma_) {
            int64_t batchSize = m * ubCalcN;
            stageSize_ = stageSize_ / batchSize * batchSize;
        }
        if (m > 0) {
            fixp1v2_ = true;
        }
        inputLocal_ = ubTensor[ubOffset].template ReinterpretCast<X3Type>(); // get y from ub
        // ubOffset 单位是 MmDataTypeIn 元素数，把 X3Type 占用换算回去
        ubOffset += stageSize_;
        
        if constexpr (highPrecision) {
            castedInputLocal_ = ubTensor[ubOffset].template ReinterpretCast<MmDataTypeIn>();;
            ubOffset += stageSize_;  // MmDataTypeIn 元素数 = stageSize_
        }

        stageSize = stageSize_;
    }

    __aicore__ inline void operator()(
        const AscendC::LocalTensor<MmDataTypeIn>& srcLocal, AscendC::LocalTensor<DataTypeOut>& outputLocal,
        int64_t offset, int64_t curAivM, int64_t curAivN, int64_t strideN, int64_t stageSize, bool contiguous = false)
    {
        int64_t curAivNAlign = fixp1v2_? CeilAlign(curAivN, AscendC::BLOCK_CUBE) : AlignBlock<X3Type>(curAivN);
        if (contiguous) {
            printf("===============  tail x3 copy in ============\n");
            // 连续路径：把 baseM*baseN 看成一整块，从 x3Gm 单次拷入（无步长、无对齐 padding）
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(stageSize * sizeof(X3Type)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<X3Type> padParams{false, 0, 0, 0};
            AscendC::DataCopyPad(inputLocal_, inputGlobal_[offset], copyParams, padParams);
        } else if (!needNdDma_) {
            printf("===============  !needNdDma_ x3 copy in ============\n");
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            uint16_t blockCount = static_cast<uint16_t>(stageSize / curAivNAlign);
            uint16_t blockLen = static_cast<uint32_t>(curAivN * sizeof(X3Type));
            uint32_t srcStride = static_cast<uint32_t>((strideN - curAivN) * sizeof(X3Type));
            uint32_t dstSrtide =
                fixp1v2_ ? static_cast<uint32_t>((curAivNAlign - curAivN) * sizeof(X3Type) / UB_ALIGN_SIZE) : 0;
            AscendC::DataCopyExtParams copyParams{blockCount, blockLen, srcStride, dstSrtide, 0};
            AscendC::DataCopyPadExtParams<X3Type> padParams{false, 0, 0, 0};
            // x3Gm -> x3local
            AscendC::DataCopyPad(inputLocal_, inputGlobal_[offset], copyParams, padParams);
        } else {
            // NDdma
            int64_t curBatch = stageSize / curAivNAlign / curAivM;
            AscendC::MultiCopyParams<X3Type, DIM_SIZE_THREE> ndDmaParams;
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
        
        printf("================= matmul result =============\n");
        DumpTensor(srcLocal, 0, stageSize);

        printf("================= x3 in =============\n");
        DumpTensor(inputLocal_, 0, stageSize);

        if constexpr (highPrecision) {
            // 升精度：先把 X3Type 的 x3 cast 成 MmDataTypeIn，再做高精度加法
            AscendC::Cast(castedInputLocal_, inputLocal_, AscendC::RoundMode::CAST_NONE, stageSize);

            printf("================= x3 cast =============\n");
            DumpTensor(castedInputLocal_, 0, stageSize);

            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(outputLocal, castedInputLocal_, srcLocal, stageSize);
        } else {
            // yLocal + x3Local -> outputLocal
            AscendC::Add(outputLocal, inputLocal_, srcLocal, stageSize);
        }

        printf("================= matmul add result in fusion =============\n");
        DumpTensor(outputLocal, 0, stageSize);

        AscendC::PipeBarrier<PIPE_V>();
    }

    __host_aicore__ static Params InitParams(Arguments const& args, GM_ADDR /* workspaceGm */)
    {
        return {args.inputGmAddr};
    }
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct

