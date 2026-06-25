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

#ifndef SOFTMAX_ARA_FULL_LOAD_H_
#define SOFTMAX_ARA_FULL_LOAD_H_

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


// ARA Full Load strategy:
// 1. Load all R rows of one tile (tileA0Len x totalRLen) into UB at once
// 2. Compute max per A0 element by iterating over all R rows in UB
// 3. Subtract max and compute exp for all R rows, store exp results in xTmpBuf
// 4. Reduce sum over all R rows using simple accumulation
// 5. Divide each exp by sum and output
//
// Memory usage (UB):
//   xQueue:       R * tileA0Len * sizeof(T1)
//   yQueue:       R * tileA0Len * sizeof(float)
//   xTmpBuf:      R * tileA0Len * sizeof(float)
//   xReduceBuf:   tileA0Len * sizeof(float)
//
// Total ≈ (2*R + 1) * tileA0Len * 4 bytes (fp32 intermediate)
//
// Strategy selection: R * tileA0Len * 4 * 3 ≤ UB available capacity

template <typename T1, typename T2>
class SoftmaxARA {
public:
    __aicore__ inline SoftmaxARA(){};

    __aicore__ inline SoftmaxARA(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftmaxTilingData* tilingDataIn)
    {
        tilingData_ = tilingDataIn;

        xGm_.SetGlobalBuffer((__gm__ T1*)x);
        yGm_.SetGlobalBuffer((__gm__ T2*)y);

        int64_t tileR = tilingData_->reduce_size;
        int64_t tileA0 = tilingData_->inner_size;
        int64_t xShapeLen = tileR * tileA0;

        pipe_.InitBuffer(xQueue_, BUFFER_NUM, xShapeLen * sizeof(T1));
        pipe_.InitBuffer(yQueue_, BUFFER_NUM, xShapeLen * sizeof(float));

        pipe_.InitBuffer(xTmpBuf_, tileR * tileA0 * sizeof(float));
        pipe_.InitBuffer(xReduceBuf_, tileA0 * sizeof(float));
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

        // Each "sample" in our model corresponds to one full tile in memory
        // sample layout: [A0, R] i.e. A0 is the leading dimension
        for (int64_t sampleIdx = sampleStart; sampleIdx < sampleEnd; sampleIdx++) {
            int64_t xOffset = sampleIdx * tileSize;

            CopyInX(xOffset, tileR, tileA0);
            Compute(tileR, tileA0);
            CopyOutY(xOffset, tileR, tileA0);
        }
    }

private:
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

    __aicore__ inline void Compute(int64_t curTileRLen, int64_t curTileA0Len)
    {
        LocalTensor<T1> x = xQueue_.DeQue<T1>();
        __local_mem__ T1* xLocal = (__local_mem__ T1*)x.GetPhyAddr();

        LocalTensor<float> xTmpTensor = xTmpBuf_.Get<float>();
        __local_mem__ float* xTmpLocal = (__local_mem__ float*)xTmpTensor.GetPhyAddr();

        LocalTensor<float> y = yQueue_.AllocTensor<float>();
        __local_mem__ float* yLocal = (__local_mem__ float*)y.GetPhyAddr();

        LocalTensor<float> xReduceTensor = xReduceBuf_.Get<float>();
        __local_mem__ float* xReduceLocal = (__local_mem__ float*)xReduceTensor.GetPhyAddr();

        uint16_t loopA0Num = Ops::Base::CeilDiv((int64_t)curTileA0Len, (int64_t)VL_FP32);

        // Step 1: VFShiftVector - find max and compute shift + exp
        VFShiftVector(xTmpLocal, xLocal, curTileRLen, curTileA0Len, loopA0Num);
        xQueue_.FreeTensor<T1>(x);

        // Step 2: Reduce sum over R for each A0 element
        VFReduceSum(xReduceLocal, xTmpLocal, curTileRLen, curTileA0Len);

        // Step 3: Divide by sum
        VFCalculateOutput(yLocal, xTmpLocal, xReduceLocal, curTileRLen, curTileA0Len, loopA0Num);

        yQueue_.EnQue(y);
    }

    // Find max across all R rows for each A0 element, then
    // subtract max and compute exp for all (A0, R) pairs, store in xTmpLocal.
    // xLocal layout: [R][tileA0Len]  i.e. row-major with R rows of tileA0Len elements
    __aicore__ inline void VFShiftVector(__local_mem__ float* xTmpLocal, __local_mem__ T1* xLocal,
                                         uint16_t curTileRLen, uint16_t curTileA0Len, uint16_t loopA0Num)
    {
        uint32_t tileA0Len = curTileA0Len;  // A0 stride between consecutive R rows in UB

        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> maxReg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                // Initialize max to -INFINITY
                Duplicate(maxReg, static_cast<float>(-INFINITY), pregMask);

                // Find max across all R rows
                for (uint16_t i = 0; i < curTileRLen; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT1(xLocal, x, pregMask, xOffset);
                    Max(maxReg, maxReg, x, pregMask);
                }

                // Sub max and Exp, store exp result to xTmpLocal
                for (uint16_t i = 0; i < curTileRLen; i++) {
                    uint32_t xOffset1 = i * tileA0Len + k * VL_FP32;
                    LoadTensorForDtypeT1(xLocal, x, pregMask, xOffset1);
                    Sub(x, x, maxReg, pregMask);
                    Exp(x, x, pregMask);
                    DataCopy(((__local_mem__ float*)xTmpLocal) + xOffset1, x, pregMask);
                }
            }
        }
    }

    // Reduce sum: sum all R rows of xTmpLocal (which holds exp values)
    // Result stored in xReduceLocal of length curTileA0Len
    __aicore__ inline void VFReduceSum(__local_mem__ float* xReduceLocal, __local_mem__ float* xTmpLocal,
                                       uint16_t curTileRLen, uint16_t curTileA0Len)
    {
        uint32_t rStride = curTileA0Len;
        uint16_t rLoopCount = curTileRLen;

        uint16_t aLoopCount = Ops::Base::CeilDiv((int64_t)curTileA0Len, (int64_t)VL_FP32);

        __VEC_SCOPE__
        {
            RegTensor<float> xld;
            RegTensor<float> sum;
            MaskReg pregLoop;
            uint32_t sreg0 = curTileA0Len;

            for (uint16_t k = 0; k < aLoopCount; k++) {
                pregLoop = UpdateMask<float>(sreg0);
                // Initialize sum to 0
                Duplicate(sum, 0.0f, pregLoop);
                for (uint16_t i = 0; i < rLoopCount; i++) {
                    DataCopy(xld, ((__local_mem__ float*)xTmpLocal + i * rStride + k * VL_FP32));
                    Add(sum, sum, xld, pregLoop);
                }
                DataCopy(((__local_mem__ float*)xReduceLocal + k * VL_FP32), sum, pregLoop);
            }
        }
    }

    // Divide each exp value in xTmpLocal by sum in xReduceLocal
    // Result written to yLocal
    __aicore__ inline void VFCalculateOutput(__local_mem__ float* yLocal, __local_mem__ float* xTmpLocal,
                                             __local_mem__ float* xReduceLocal, uint16_t curTileRLen,
                                             uint16_t curTileA0Len, uint16_t loopA0Num)
    {
        uint32_t tileA0Len = curTileA0Len;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> yReg;
            RegTensor<float> sumReg;

            MaskReg pregMask;
            uint32_t sreg = curTileA0Len;

            for (uint16_t k = 0; k < loopA0Num; k++) {
                pregMask = UpdateMask<float>(sreg);
                DataCopy<float, LoadDist::DIST_NORM>(sumReg, (__local_mem__ float*)xReduceLocal + k * VL_FP32);

                for (uint16_t i = 0; i < curTileRLen; i++) {
                    uint32_t xOffset = i * tileA0Len + k * VL_FP32;
                    DataCopy<float, LoadDist::DIST_NORM>(xReg, (__local_mem__ float*)xTmpLocal + xOffset);
                    Div(yReg, xReg, sumReg, pregMask);

                    // Copy out with appropriate type conversion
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
    }

    // Load T1 data, converting to float in the register tensor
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

    TBuf<TPosition::VECCALC> xTmpBuf_;
    TBuf<TPosition::VECCALC> xReduceBuf_;

    GlobalTensor<T2> yGm_;
    GlobalTensor<T1> xGm_;
};
}  // namespace SoftmaxOps

#endif  // SOFTMAX_ARA_FULL_LOAD_H_
