/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef HUBER_LOSS_H_
#define HUBER_LOSS_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "huber_loss_tiling_data.h"
#include "huber_loss_tiling_key.h"
#include <cmath>
#include <type_traits>

namespace NsHuberLoss {
using namespace AscendC;
constexpr int32_t kBufferNum = 2;

template <typename T, uint32_t reductionMode>
class KernelHuberLoss {
    using IoT = T;
    static constexpr bool kUpcast = !std::is_same<IoT, float>::value;
    static constexpr bool kNeedsReduction = reductionMode != HUBER_LOSS_REDUCTION_NONE;
    static constexpr bool kMeanReduction = reductionMode == HUBER_LOSS_REDUCTION_MEAN;

public:
    __aicore__ inline void Init(GM_ADDR predictions, GM_ADDR targets, GM_ADDR loss, GM_ADDR workspace,
                                const HuberLossTilingData* tiling)
    {
        const uint32_t core = GetBlockIdx();
        tileDataNum_ = tiling->tileDataNum;
        blockNum_ = tiling->blockNum;
        workspaceFloatsPerCore_ = tiling->workspaceFloatsPerCore;
        meanScale_ = tiling->meanScale;
        delta_ = tiling->delta;
        if (core < tiling->tailBlockNum) {
            coreDataNum_ = tiling->bigCoreDataNum;
            tileNum_ = tiling->finalBigTileNum;
            tailDataNum_ = tiling->bigTailDataNum;
            offset_ = static_cast<uint64_t>(core) * tiling->bigCoreDataNum;
        } else {
            coreDataNum_ = tiling->smallCoreDataNum;
            tileNum_ = tiling->finalSmallTileNum;
            tailDataNum_ = tiling->smallTailDataNum;
            offset_ = static_cast<uint64_t>(tiling->tailBlockNum) * tiling->bigCoreDataNum +
                      static_cast<uint64_t>(core - tiling->tailBlockNum) * tiling->smallCoreDataNum;
        }

        predictionsGM_.SetGlobalBuffer((__gm__ IoT*)predictions + offset_, coreDataNum_);
        targetsGM_.SetGlobalBuffer((__gm__ IoT*)targets + offset_, coreDataNum_);
        if constexpr (kNeedsReduction) {
            lossGM_.SetGlobalBuffer((__gm__ IoT*)loss, 1);
            if (blockNum_ > 1) {
                workspaceGM_.SetGlobalBuffer((__gm__ float*)workspace, blockNum_ * workspaceFloatsPerCore_);
            }
        } else {
            lossGM_.SetGlobalBuffer((__gm__ IoT*)loss + offset_, coreDataNum_);
        }

        pipe_.InitBuffer(predictionsQueue_, kBufferNum, tileDataNum_ * sizeof(IoT));
        pipe_.InitBuffer(targetsQueue_, kBufferNum, tileDataNum_ * sizeof(IoT));
        pipe_.InitBuffer(lossQueue_, kBufferNum, tileDataNum_ * sizeof(IoT));
        pipe_.InitBuffer(diffBuf_, tileDataNum_ * sizeof(float));
        pipe_.InitBuffer(absBuf_, tileDataNum_ * sizeof(float));
        pipe_.InitBuffer(quadraticBuf_, tileDataNum_ * sizeof(float));
        pipe_.InitBuffer(linearBuf_, tileDataNum_ * sizeof(float));
        pipe_.InitBuffer(maskBuf_, tileDataNum_ * sizeof(uint8_t));
        if constexpr (kNeedsReduction) {
            pipe_.InitBuffer(partialBuf_, workspaceFloatsPerCore_ * sizeof(float));
            // ReduceSum sharedTmpBuffer must not overlap its source/destination tensor.
            pipe_.InitBuffer(tileReduceTmpBuf_, tileDataNum_ * sizeof(float));
            pipe_.InitBuffer(downloadQueue_, 1, blockNum_ * workspaceFloatsPerCore_ * sizeof(float));
            pipe_.InitBuffer(mergeReduceTmpBuf_, blockNum_ * workspaceFloatsPerCore_ * sizeof(float));
        }
        if constexpr (kUpcast) {
            pipe_.InitBuffer(predictionsFloatBuf_, tileDataNum_ * sizeof(float));
            pipe_.InitBuffer(targetsFloatBuf_, tileDataNum_ * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if constexpr (kMeanReduction) {
            if (coreDataNum_ == 0) {
                if constexpr (std::is_same<IoT, half>::value) {
                    constexpr uint16_t kHalfQuietNaNBits = 0x7E00U;
                    const half quietNaN = *reinterpret_cast<const half*>(&kHalfQuietNaNBits);
                    lossGM_.SetValue(0, quietNaN);
                } else {
                    lossGM_.SetValue(0, static_cast<IoT>(NAN));
                }
                DataCacheCleanAndInvalid<IoT, CacheLine::ENTIRE_DATA_CACHE>(lossGM_);
                return;
            }
        }
        LocalTensor<float> partial;
        if constexpr (kNeedsReduction) {
            partial = partialBuf_.Get<float>();
            Duplicate(partial, 0.0f, workspaceFloatsPerCore_);
        }
        for (uint32_t i = 0; i < tileNum_; ++i) {
            const uint32_t count = i + 1 == tileNum_ ? tailDataNum_ : tileDataNum_;
            CopyIn(i, count);
            Compute(count, partial);
            if constexpr (!kNeedsReduction) {
                CopyOut(i, count);
            }
        }
        if constexpr (kNeedsReduction) {
            CopyOutReduction(partial);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t progress, uint32_t count)
    {
        LocalTensor<IoT> predictions = predictionsQueue_.template AllocTensor<IoT>();
        LocalTensor<IoT> targets = targetsQueue_.template AllocTensor<IoT>();
        DataCopyExtParams params{1, count * static_cast<uint32_t>(sizeof(IoT)), 0, 0, 0};
        DataCopyPadExtParams<IoT> pad{true, 0, 0, static_cast<IoT>(0)};
        DataCopyPad(predictions, predictionsGM_[static_cast<uint64_t>(progress) * tileDataNum_], params, pad);
        DataCopyPad(targets, targetsGM_[static_cast<uint64_t>(progress) * tileDataNum_], params, pad);
        predictionsQueue_.EnQue(predictions);
        targetsQueue_.EnQue(targets);
    }

    template <typename PredictionsTensor, typename TargetsTensor>
    __aicore__ inline void BuildResult(LocalTensor<float>& result, PredictionsTensor predictions,
                                       TargetsTensor targets, uint32_t count)
    {
        LocalTensor<float> abs = absBuf_.Get<float>();
        LocalTensor<float> quadratic = quadraticBuf_.Get<float>();
        LocalTensor<float> linear = linearBuf_.Get<float>();
        LocalTensor<uint8_t> mask = maskBuf_.Get<uint8_t>();
        Sub(result, predictions, targets, count);
        PipeBarrier<PIPE_V>();
        Abs(abs, result, count);
        PipeBarrier<PIPE_V>();
        Mul(quadratic, result, result, count);
        PipeBarrier<PIPE_V>();
        Muls(quadratic, quadratic, 0.5f, count);
        PipeBarrier<PIPE_V>();
        Adds(linear, abs, -0.5f * delta_, count);
        PipeBarrier<PIPE_V>();
        Muls(linear, linear, delta_, count);
        PipeBarrier<PIPE_V>();

        constexpr uint64_t kMaskWidth = 64;
        const uint64_t width = count < kMaskWidth ? count : kMaskWidth;
        const int32_t repeat = static_cast<int32_t>((count + width - 1) / width);
        UnaryRepeatParams compareParams{1, 1, 8, 8};
        CompareScalar(mask, abs, delta_, CMPMODE::LE, width, repeat, compareParams);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams selectParams{1, 1, 1, 8, 8, 8};
        Select(result, mask, quadratic, linear, SELMODE::VSEL_TENSOR_TENSOR_MODE, width, repeat, selectParams);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Compute(uint32_t count, LocalTensor<float>& partial)
    {
        LocalTensor<IoT> predictions = predictionsQueue_.template DeQue<IoT>();
        LocalTensor<IoT> targets = targetsQueue_.template DeQue<IoT>();
        LocalTensor<float> result = diffBuf_.Get<float>();
        if constexpr (kUpcast) {
            LocalTensor<float> predictionsFloat = predictionsFloatBuf_.Get<float>();
            LocalTensor<float> targetsFloat = targetsFloatBuf_.Get<float>();
            Cast(predictionsFloat, predictions, RoundMode::CAST_NONE, count);
            Cast(targetsFloat, targets, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            BuildResult(result, predictionsFloat, targetsFloat, count);
        } else {
            BuildResult(result, predictions, targets, count);
        }

        if constexpr (kNeedsReduction) {
            LocalTensor<float> reduceTmp = tileReduceTmpBuf_.Get<float>();
            ReduceSum<float>(result, result, reduceTmp, count);
            PipeBarrier<PIPE_V>();
            Add(partial, partial, result, 1);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<IoT> output = lossQueue_.template AllocTensor<IoT>();
            if constexpr (kUpcast) {
                Cast(output, result, RoundMode::CAST_RINT, count);
            } else {
                Adds(output, result, 0.0f, count);
            }
            lossQueue_.EnQue(output);
        }
        predictionsQueue_.FreeTensor(predictions);
        targetsQueue_.FreeTensor(targets);
    }

    __aicore__ inline void CopyOut(uint32_t progress, uint32_t count)
    {
        LocalTensor<IoT> output = lossQueue_.template DeQue<IoT>();
        DataCopyExtParams params{1, count * static_cast<uint32_t>(sizeof(IoT)), 0, 0, 0};
        DataCopyPad(lossGM_[static_cast<uint64_t>(progress) * tileDataNum_], output, params);
        lossQueue_.FreeTensor(output);
    }

    __aicore__ inline void WriteReduction(LocalTensor<float>& result)
    {
        if constexpr (kMeanReduction) {
            Muls(result, result, meanScale_, 1);
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<IoT> output = lossQueue_.template AllocTensor<IoT>();
        if constexpr (kUpcast) {
            Cast(output, result, RoundMode::CAST_RINT, 1);
        } else {
            Adds(output, result, 0.0f, 1);
        }
        lossQueue_.EnQue(output);
        output = lossQueue_.template DeQue<IoT>();
        DataCopyExtParams params{1, static_cast<uint32_t>(sizeof(IoT)), 0, 0, 0};
        DataCopyPad(lossGM_, output, params);
        lossQueue_.FreeTensor(output);
    }

    __aicore__ inline void CopyOutReduction(LocalTensor<float>& partial)
    {
        PipeBarrier<PIPE_V>();
        if (blockNum_ == 1) {
            WriteReduction(partial);
            return;
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(workspaceGM_[GetBlockIdx() * workspaceFloatsPerCore_], partial, workspaceFloatsPerCore_);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        if (GetBlockIdx() != 0) {
            return;
        }
        LocalTensor<float> merged = downloadQueue_.template AllocTensor<float>();
        DataCopy(merged, workspaceGM_, blockNum_ * workspaceFloatsPerCore_);
        downloadQueue_.EnQue(merged);
        merged = downloadQueue_.template DeQue<float>();
        LocalTensor<float> reduceTmp = mergeReduceTmpBuf_.Get<float>();
        ReduceSum<float>(merged, merged, reduceTmp, blockNum_ * workspaceFloatsPerCore_);
        PipeBarrier<PIPE_V>();
        WriteReduction(merged);
        downloadQueue_.FreeTensor(merged);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, kBufferNum> predictionsQueue_, targetsQueue_;
    TQue<QuePosition::VECOUT, kBufferNum> lossQueue_;
    TQue<QuePosition::VECIN, 1> downloadQueue_;
    TBuf<TPosition::VECCALC> predictionsFloatBuf_, targetsFloatBuf_, diffBuf_, absBuf_, quadraticBuf_, linearBuf_,
        maskBuf_, partialBuf_, tileReduceTmpBuf_, mergeReduceTmpBuf_;
    GlobalTensor<IoT> predictionsGM_, targetsGM_, lossGM_;
    GlobalTensor<float> workspaceGM_;
    uint64_t offset_ = 0;
    uint32_t coreDataNum_ = 0;
    uint32_t tileNum_ = 0;
    uint32_t tileDataNum_ = 0;
    uint32_t tailDataNum_ = 0;
    uint32_t blockNum_ = 1;
    uint32_t workspaceFloatsPerCore_ = 8;
    float meanScale_ = 1.0f;
    float delta_ = 1.0f;
};
} // namespace NsHuberLoss
#endif
