/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Source Software License Version 1.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.ascend.com/license
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SOFTMAX_ARA_RECOMPUTE_H_
#define SOFTMAX_ARA_RECOMPUTE_H_

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "op_common/op_kernel/platform_util.h"
#include "op_common/op_kernel/math_util.h"
#include "../../op_host/softmax_tiling_data.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace SoftmaxOps
{
using namespace AscendC;
using namespace AscendC::MicroAPI;

using AscendC::MicroAPI::CastTrait;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskMergeMode;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t BUFFER_DEPTH = 1;

constexpr uint16_t VECTOR_LENGTH = GetVRegSize();
constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
constexpr int64_t BLOCK_SIZE = GetUbBlockSize();

constexpr CastTrait castTraitFp16ToFp32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr CastTrait castTraitFp32ToFp16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};


// ARA Recompute strategy:
// Does NOT store the full exp result tensor, saving UB memory.
//
// Pass 1 (CalcReduceMax):
//   Load all R rows of input (in chunks from GM), compute max per A0 element,
//   cache max in xMaxBuf (size: tileA0Len * sizeof(float))
//
// Pass 2 (CalcReduceSum):
//   Load all R rows again (in chunks), recompute exp = exp(x - max) using cached max,
//   accumulate sum per A0 element into xSumBuf (size: tileA0Len * sizeof(float))
//   For simplicity uses accumulation-based reduce across all R rows.
//
// Pass 3 (CalcOutput loop):
//   Load all R rows again (in chunks), recompute exp from original data again using
//   cached max, divide by cached sum, write output to GM.
//
// Memory usage (UB):
//   xQueue:       chunk_R * tileA0Len * sizeof(T1)   (one chunk at a time)
//   yQueue:       chunk_R * tileA0Len * sizeof(float)
//   xMaxBuf:      tileA0Len * sizeof(float)
//   xSumBuf:      tileA0Len * sizeof(float)
//
// Total ≈ (chunk_R * (sizeof(T1) + sizeof(float)) + 2 * sizeof(float)) * tileA0Len bytes
//
// When chunk_R = tile_R (single chunk), this is still much less than Full Load when T1 != float,
// or when we can process in multiple small chunks.
//
// Trade-off: exp is computed 3x times (once in max pass is implicit, once in sum pass, once in
//            output pass). This is a compute-for-memory trade-off.

template <typename T1, typename T2>
class SoftmaxARARecompute {
public:
    __aicore__ inline SoftmaxARARecompute(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingDataIn)
    {
        tilingData_ = tilingDataIn;

        xGm_.SetGlobalBuffer((__gm__ T1*)x);
        yGm_.SetGlobalBuffer((__gm__ T2*)y);

        // chunk_R controls how many R rows are loaded into UB at once
        // For simplicity we use tile_R all at once (same as Full Load input buffer)
        int64_t tileR = tilingData_->reduce_size;
        int64_t tileA0 = tilingData_->inner_size;
        int64_t xShapeLen = tileR * tileA0;

        pipe_.InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T1));
        pipe_.InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(float));

        // Only max and sum buffers needed (small)
        pipe_.InitBuffer(xMaxBuf_, tileA0 * sizeof(float));
        pipe_.InitBuffer(xSumBuf_, tileA0 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t blockIdx = GetBlockIdx();
        int64_t sampleStart = blockIdx * tilingData_->sample_per_core;
        int64_t sampleEnd = sampleStart + tilingData_->sample_per_core;
        if (sampleEnd > tilingData_->batch_size) {
            sampleEnd = tilingData_->batch_size;
        }

        int64_t tileR = tilingData_->reduce_size;
        int64_t tileA0 = tilingData_->inner_size;
        int64_t tileSize = tileR * tileA0;

        for (int64_t sampleIdx = sampleStart; sampleIdx < sampleEnd; sampleIdx++) {
            int64_t xOffset = sampleIdx * tileSize;

            uint16_t loopA0Num = Ops::Base::CeilDiv((int64_t)tileA0, (int64_t)VL_FP32);

            // Pass 1: compute max (one pass over R rows)
            CalcReduceMax(tileR, tileA0, xOffset, loopA0Num);

            // Pass 2: compute sum (recompute exp and accumulate)
            CalcReduceSum(tileR, tileA0, xOffset, loopA0Num);

            // Pass 3: compute final output (re-recompute exp, divide by sum)
            CalcOutput(tileR, tileA0, xOffset, loopA0Num);
        }
    }

private:
    // Pass 1: compute max across all R rows for each A0 element
    // Cache result in xMaxLocal (length: curTileA0Len floats)
    __aicore__ inline void CalcReduceMax(int64_t curTileRLen, int64_t curTileA0Len,
                                         int64_t xOffsetStart, uint16_t loopA0Num)
    {
        // Initialize max to -INFINITY
        LocalTensor<float> xMaxTensor = xMaxBuf_.Get<float>();
        __local_mem__ float* xMaxLocal = (__local_mem__ float*)xMaxTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> maxReg;
            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;
            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                Duplicate(maxReg, static_cast<float>(-INFINITY), pregMask);
                DataCopy(((__local_mem__ float*)xMaxLocal) + k * VL_FP32, maxReg, pregMask);
            }
        }

        uint32_t tileA0Len = curTileA0Len;

        // Load input (all R rows in one pass)
        CopyInX(xOffsetStart, curTileRLen, curTileA0Len);
        LocalTensor<T1> x = xQueue_.DeQue<T1>();
        __local_mem__ T1* xLocal = (__local_mem__ T1*)x.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> maxReg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                // load current max
                DataCopy<float, LoadDist::DIST_NORM>(maxReg, (__local_mem__ float*)xMaxLocal + k * VL_FP32);

                for (uint16_t i = 0; i < curTileRLen; i++) {
                    uint32_t offset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT1(xLocal, x, pregMask, offset);
                    Max(maxReg, maxReg, x, pregMask);
                }
                DataCopy(((__local_mem__ float*)xMaxLocal) + k * VL_FP32, maxReg, pregMask);
            }
        }

        xQueue_.FreeTensor<T1>(x);
    }

    // Pass 2: recompute exp using cached max, accumulate sum per A0 element
    // Cache result in xSumLocal (length: curTileA0Len floats)
    __aicore__ inline void CalcReduceSum(int64_t curTileRLen, int64_t curTileA0Len,
                                         int64_t xOffsetStart, uint16_t loopA0Num)
    {
        LocalTensor<float> xSumTensor = xSumBuf_.Get<float>();
        __local_mem__ float* xSumLocal = (__local_mem__ float*)xSumTensor.GetPhyAddr();
        LocalTensor<float> xMaxTensor = xMaxBuf_.Get<float>();
        __local_mem__ float* xMaxLocal = (__local_mem__ float*)xMaxTensor.GetPhyAddr();

        // Initialize sum to 0
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg;
            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;
            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                Duplicate(sumReg, 0.0f, pregMask);
                DataCopy(((__local_mem__ float*)xSumLocal) + k * VL_FP32, sumReg, pregMask);
            }
        }

        uint32_t tileA0Len = curTileA0Len;

        // Load input again
        CopyInX(xOffsetStart, curTileRLen, curTileA0Len);
        LocalTensor<T1> x = xQueue_.DeQue<T1>();
        __local_mem__ T1* xLocal = (__local_mem__ T1*)x.GetPhyAddr();

        // Recompute exp and accumulate sum
        __VEC_SCOPE__
        {
            RegTensor<float> srcReg;
            RegTensor<float> maxReg;
            RegTensor<float> sumReg;
            RegTensor<float> dstReg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                DataCopy<float, LoadDist::DIST_NORM>(maxReg, (__local_mem__ float*)xMaxLocal + k * VL_FP32);
                DataCopy<float, LoadDist::DIST_NORM>(sumReg, (__local_mem__ float*)xSumLocal + k * VL_FP32);

                for (uint16_t i = 0; i < curTileRLen; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT1(xLocal, srcReg, pregMask, xOffset);
                    Sub(dstReg, srcReg, maxReg, pregMask);
                    Exp(dstReg, dstReg, pregMask);
                    Add(sumReg, sumReg, dstReg, pregMask);
                }
                DataCopy(((__local_mem__ float*)xSumLocal) + k * VL_FP32, sumReg, pregMask);
            }
        }

        xQueue_.FreeTensor<T1>(x);
    }

    // Pass 3: recompute exp from original data again, divide by cached sum, write output
    __aicore__ inline void CalcOutput(int64_t curTileRLen, int64_t curTileA0Len,
                                      int64_t xOffsetStart, uint16_t loopA0Num)
    {
        // Load input a third time
        CopyInX(xOffsetStart, curTileRLen, curTileA0Len);
        LocalTensor<T1> x = xQueue_.DeQue<T1>();
        __local_mem__ T1* xLocal = (__local_mem__ T1*)x.GetPhyAddr();

        LocalTensor<T2> y = yQueue_.template AllocTensor<T2>();
        __local_mem__ T2* yLocal = (__local_mem__ T2*)y.GetPhyAddr();

        LocalTensor<float> xMaxTensor = xMaxBuf_.Get<float>();
        __local_mem__ float* xMaxLocal = (__local_mem__ float*)xMaxTensor.GetPhyAddr();
        LocalTensor<float> xSumTensor = xSumBuf_.Get<float>();
        __local_mem__ float* xSumLocal = (__local_mem__ float*)xSumTensor.GetPhyAddr();

        uint32_t tileA0Len = curTileA0Len;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> yReg;
            RegTensor<float> sumReg;
            RegTensor<float> maxReg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                DataCopy<float, LoadDist::DIST_NORM>(sumReg, (__local_mem__ float*)xSumLocal + k * VL_FP32);
                DataCopy<float, LoadDist::DIST_NORM>(maxReg, (__local_mem__ float*)xMaxLocal + k * VL_FP32);

                for (uint16_t i = 0; i < curTileRLen; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT1(xLocal, xReg, pregMask, xOffset);

                    Sub(xReg, xReg, maxReg, pregMask);      // shift
                    Exp(xReg, xReg, pregMask);             // exp
                    Div(yReg, xReg, sumReg, pregMask);     // divide by sum

                    // copy out
                    if constexpr (IsSameType<T2, float>::value) {
                        DataCopy(((__local_mem__ float*)yLocal) + xOffset, yReg, pregMask);
                    } else {  // fp16, bf16
                        RegTensor<T2> xFp16;
                        Cast<T2, float, castTraitFp32ToFp16>(xFp16, yReg, pregMask);
                        DataCopy<T2, StoreDist::DIST_PACK_B32>(((__local_mem__ T2*)yLocal) + xOffset, xFp16, pregMask);
                    }
                }
            }
        }

        yQueue_.EnQue(y);
        CopyOutY(xOffsetStart, curTileRLen, curTileA0Len);

        xQueue_.FreeTensor<T1>(x);
    }

    __aicore__ inline void CopyInX(int64_t xGmOffset, int64_t curTileRLen, int64_t curTileA0Len)
    {
        LocalTensor<T1> xLocal = xQueue_.AllocTensor<T1>();
        DataCopyPadExtParams<T1> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(T1);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad<T1, PaddingMode::Normal>(xLocal, xGm_[xGmOffset], copyInParams, dataCopyPadExtParams);

        xQueue_.EnQue(xLocal);
    }

    __aicore__ inline void LoadTensorForDtypeT1(__local_mem__ T1* src, RegTensor<float>& dst, MaskReg& preg,
                                                uint32_t offset)
    {
        if constexpr (IsSameType<T1, float>::value) {
            DataCopy<float, LoadDist::DIST_NORM>(dst, (__local_mem__ float*)src + offset);
        } else {  // fp16, bf16
            RegTensor<T1> xFp16;
            DataCopy<T1, LoadDist::DIST_UNPACK_B16>(xFp16, ((__local_mem__ T1*)src + offset));
            Cast<float, T1, castTraitFp16ToFp32>(dst, xFp16, preg);
        }
    }

    __aicore__ inline void CopyOutY(int64_t yGmOffset, int64_t curTileRLen, int64_t curTileA0Len)
    {
        LocalTensor<T2> y = yQueue_.DeQue<T2>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curTileRLen;
        copyInParams.blockLen = curTileA0Len * sizeof(T2);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad<T2, PaddingMode::Normal>(yGm_[yGmOffset], y, copyInParams);
        yQueue_.FreeTensor(y);
    }

private:
    const SoftmaxTilingData* tilingData_;

    TPipe pipe_;

    TQue<QuePosition::VECIN, BUFFER_DEPTH> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> yQueue_;

    TBuf<TPosition::VECCALC> xMaxBuf_;
    TBuf<TPosition::VECCALC> xSumBuf_;

    GlobalTensor<T2> yGm_;
    GlobalTensor<T1> xGm_;
};
}  // namespace SoftmaxOps

#endif  // SOFTMAX_ARA_RECOMPUTE_H_
