/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EMBEDDING_DENSE_GRAD_V2_INDICES_CAST_H
#define EMBEDDING_DENSE_GRAD_V2_INDICES_CAST_H

#include "kernel_operator.h"

namespace AscendC {
// A2/A3 main kernels consume int32 indices. Keep their exact low word only when
// the signed int64 high word is zero. A negative low word remains invalid;
// a nonzero high word maps to INT32_MAX, also invalid on the arch22 V2 path.
class EmbeddingDenseGradV2IndicesCast {
public:
    __aicore__ inline EmbeddingDenseGradV2IndicesCast(GM_ADDR indices, GM_ADDR out,
                                                      const EmbeddingDenseGradV2IndicesCastTilingData& tiling,
                                                      TPipe& pipe)
    {
        count_ = tiling.count;
        cores_ = tiling.coreNum;
        inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(indices));
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out));
        pipe.InitBuffer(inputQue_, 1, TILE_SIZE * sizeof(int64_t));
        pipe.InitBuffer(outputQue_, 1, TILE_SIZE * sizeof(int32_t));
        pipe.InitBuffer(highBuf_, TILE_SIZE * sizeof(int32_t));
        pipe.InitBuffer(castBuf_, TILE_SIZE * sizeof(float));
        pipe.InitBuffer(maskBuf_, TILE_SIZE / 8);
    }

    __aicore__ inline void Process()
    {
        for (uint64_t offset = GetBlockIdx() * TILE_SIZE; offset < count_; offset += cores_ * TILE_SIZE) {
            uint32_t count = static_cast<uint32_t>(count_ - offset < TILE_SIZE ? count_ - offset : TILE_SIZE);
            uint32_t aligned = (count + INDICES_ALIGN - 1) / INDICES_ALIGN * INDICES_ALIGN;
            auto input = inputQue_.AllocTensor<int64_t>();
            if (aligned != count) {
                Duplicate(input.ReinterpretCast<int32_t>(), int32_t{0}, aligned * 2);
                const event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
                SetFlag<HardEvent::V_MTE2>(event);
                WaitFlag<HardEvent::V_MTE2>(event);
            }
            DataCopyExtParams copyIn{1, static_cast<uint32_t>(count * sizeof(int64_t)), 0, 0, 0};
            DataCopyPadExtParams<int64_t> padding{true, 0, 0, 0};
            DataCopyPad(input, inputGm_[offset], copyIn, padding);
            inputQue_.EnQue(input);
            input = inputQue_.DeQue<int64_t>();

            auto low = outputQue_.AllocTensor<int32_t>();
            auto high = highBuf_.Get<int32_t>();
            auto converted = castBuf_.Get<float>();
            auto mask = maskBuf_.Get<uint8_t>();
            uint64_t reserved = 0;
            uint8_t repeats = static_cast<uint8_t>(aligned / 32);
            GatherMask(low.ReinterpretCast<uint32_t>(), input.ReinterpretCast<uint32_t>(), 1, false, 64,
                       {1, repeats, 8, 0}, reserved);
            GatherMask(high.ReinterpretCast<uint32_t>(), input.ReinterpretCast<uint32_t>(), 2, false, 64,
                       {1, repeats, 8, 0}, reserved);
            PipeBarrier<PIPE_V>();
            // Only the zero/nonzero high-word test uses fp32; index bits are never rounded.
            Cast(converted, high, RoundMode::CAST_ROUND, aligned);
            PipeBarrier<PIPE_V>();
            CompareScalar(mask, converted, 0.0f, CMPMODE::EQ, aligned);
            PipeBarrier<PIPE_V>();
            Duplicate(high, int32_t{INT32_MAX}, aligned);
            PipeBarrier<PIPE_V>();
            Select(low.ReinterpretCast<float>(), mask, low.ReinterpretCast<float>(), high.ReinterpretCast<float>(),
                   SELMODE::VSEL_TENSOR_TENSOR_MODE, aligned);
            outputQue_.EnQue(low);
            inputQue_.FreeTensor(input);

            low = outputQue_.DeQue<int32_t>();
            DataCopyExtParams copyOut{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
            DataCopyPad(outputGm_[offset], low, copyOut);
            outputQue_.FreeTensor(low);
        }
    }

private:
    static constexpr uint32_t TILE_SIZE = 1024;
    // CompareScalar emits complete 64-element comparison masks on A2/A3.
    static constexpr uint32_t INDICES_ALIGN = 64;
    uint64_t count_ = 0;
    uint64_t cores_ = 0;
    GlobalTensor<int64_t> inputGm_;
    GlobalTensor<int32_t> outputGm_;
    TQue<QuePosition::VECIN, 1> inputQue_;
    TQue<QuePosition::VECOUT, 1> outputQue_;
    TBuf<QuePosition::VECCALC> highBuf_;
    TBuf<QuePosition::VECCALC> castBuf_;
    TBuf<QuePosition::VECCALC> maskBuf_;
};
} // namespace AscendC
#endif
