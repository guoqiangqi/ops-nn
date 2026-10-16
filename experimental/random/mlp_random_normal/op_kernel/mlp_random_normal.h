/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file random_unifrom.h
 * \brief
 */

#ifndef MLP_RANDOM_NORMAL_H
#define MLP_RANDOM_NORMAL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include <limits>

namespace {
constexpr int32_t MAX_UB_SIZE = 192 * 1024;
constexpr uint32_t PHILOX_W32_0 = 2654435769;
constexpr uint32_t PHILOX_W32_1 = 3144134277;
constexpr uint64_t PHILOX_M4x32_0 = 3528531795;
constexpr uint64_t PHILOX_M4x32_1 = 3449720151;
constexpr float CURAND_2POW32_INV = 2.3283064e-10;
constexpr float CURAND_2POW33_INV = 1.1641532e-10; // 2^-33, the +0.5 LSB term in curand's uniform mapping
constexpr float CURAND_PI = 3.1415927f;
constexpr float NEG_TWO = -2.0f;
// curand _curand_box_muller angle: v = y * (2^-32 * 2 * pi) + (2^-32 * pi).
// Precompute the same constants curand folds at compile time, in the same multiply order.
constexpr float V_SCALE = CURAND_2POW32_INV * 2.0f * CURAND_PI; // y multiplier
constexpr float V_BIAS = CURAND_2POW32_INV * CURAND_PI;         // additive bias
constexpr uint32_t PER_UINT8_8BITS = 8;
constexpr uint32_t REPEAT_NUM_64 = 64;
constexpr float DOUBLE = 2;
constexpr uint32_t UINT_DOUBLE = 2;
constexpr uint32_t UINT_THREE = 3;
constexpr uint32_t UINT_FOUR = 4;
constexpr uint32_t UINT_FIVE = 6;
constexpr uint32_t UINT_EIGHT = 8;
constexpr uint32_t UINT_NINE = 9;
constexpr uint32_t SHIFT_LEFT_8 = 8;
constexpr uint32_t SHIFT_LEFT_16 = 16;
constexpr uint32_t SHIFT_LEFT_24 = 24;
constexpr uint32_t SHIFT_LEFT_32 = 32;
constexpr uint32_t SHIFT_LEFT_31 = 31;
constexpr float EPSILON_ = std::numeric_limits<float>::epsilon();

template <typename T1, typename T2>
__aicore__ inline void myAdd(const AscendC::LocalTensor<T1>& zLocal, const AscendC::LocalTensor<T1>& xLocal,
                             const AscendC::LocalTensor<T1>& yLocal, uint32_t len)
{
    AscendC::Add<T2>(zLocal.template ReinterpretCast<T2>(), xLocal.template ReinterpretCast<T2>(),
                     yLocal.template ReinterpretCast<T2>(), len);
}

__aicore__ inline void myAdd2(const AscendC::LocalTensor<uint32_t>& zLocal,
                              const AscendC::LocalTensor<uint32_t>& xLocal, const AscendC::LocalTensor<int32_t>& yLocal,
                              uint32_t len)
{
    AscendC::Add<int32_t>(zLocal.template ReinterpretCast<int32_t>(), xLocal.template ReinterpretCast<int32_t>(),
                          yLocal, len);
}

__aicore__ inline void myAdds(const AscendC::LocalTensor<uint32_t>& zLocal,
                              const AscendC::LocalTensor<uint32_t>& xLocal, const uint32_t yScalar, uint32_t len)
{
    AscendC::Adds<int32_t>(zLocal.template ReinterpretCast<int32_t>(), xLocal.template ReinterpretCast<int32_t>(),
                           yScalar, len);
}

template <typename T1, typename T2>
__aicore__ inline void myMul(const AscendC::LocalTensor<T1>& zLocal, const AscendC::LocalTensor<T1>& xLocal,
                             const AscendC::LocalTensor<T1>& yLocal, uint32_t len)
{
    AscendC::Mul<T2>(zLocal.template ReinterpretCast<T2>(), xLocal.template ReinterpretCast<T2>(),
                     yLocal.template ReinterpretCast<T2>(), len);
}

__aicore__ inline void myMuls(const AscendC::LocalTensor<uint32_t>& zLocal,
                              const AscendC::LocalTensor<uint32_t>& xLocal, const uint32_t yScalar, uint32_t len)
{
    AscendC::Muls<int32_t>(
        zLocal.template ReinterpretCast<int32_t>(), xLocal.template ReinterpretCast<int32_t>(), yScalar,
        len); // ReinterpretCast requires the value < 2^31 - 1, otherwise it is interpreted as negative
}

__aicore__ inline void myEqual(const AscendC::LocalTensor<uint32_t>& zLocal,
                               const AscendC::LocalTensor<uint32_t>& xLocal,
                               const AscendC::LocalTensor<uint32_t>& yLocal, AscendC::TBuf<>& tensorBuf, uint32_t len)
{
    uint32_t offset = 0;
    AscendC::LocalTensor<uint32_t> onesLocal = tensorBuf.GetWithOffset<uint32_t>(len, offset);
    offset += len * sizeof(uint32_t);
    AscendC::LocalTensor<uint8_t> maskLocal = tensorBuf.GetWithOffset<uint8_t>(len / UINT_EIGHT / UINT_EIGHT, offset);

    AscendC::Duplicate<uint32_t>(onesLocal, 1, len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Compare<float, uint8_t>(maskLocal, xLocal.template ReinterpretCast<float>(),
                                     yLocal.template ReinterpretCast<float>(), AscendC::CMPMODE::EQ, len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select<float, uint8_t>(zLocal.template ReinterpretCast<float>(), maskLocal,
                                    onesLocal.template ReinterpretCast<float>(), 0,
                                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, len);
}

__aicore__ inline void myEqualZeroScalar(const AscendC::LocalTensor<uint32_t>& zLocal,
                                         const AscendC::LocalTensor<uint32_t>& xLocal, AscendC::TBuf<>& tensorBuf,
                                         uint32_t len)
{
    uint32_t offset = 0;
    AscendC::LocalTensor<uint32_t> onesLocal = tensorBuf.GetWithOffset<uint32_t>(len, offset);
    offset += len * sizeof(uint32_t);
    AscendC::LocalTensor<uint8_t> maskLocal = tensorBuf.GetWithOffset<uint8_t>(len / UINT_EIGHT / UINT_EIGHT, offset);

    AscendC::Duplicate<uint32_t>(onesLocal, 1, len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Cast<float, int32_t>(zLocal.template ReinterpretCast<float>(), xLocal.template ReinterpretCast<int32_t>(),
                                  AscendC::RoundMode::CAST_NONE, len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::CompareScalar<float, uint8_t>(maskLocal, zLocal.template ReinterpretCast<float>(), 0.0f,
                                           AscendC::CMPMODE::EQ, len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select<float, uint8_t>(zLocal.template ReinterpretCast<float>(), maskLocal,
                                    onesLocal.template ReinterpretCast<float>(), 0,
                                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, len);
}

__aicore__ inline void myLess(const AscendC::LocalTensor<uint32_t>& zLocal,
                              const AscendC::LocalTensor<uint32_t>& xLocal,
                              const AscendC::LocalTensor<uint32_t>& yLocal, AscendC::TBuf<>& tensorBuf, uint32_t len)
{
    uint32_t offset = 0;
    AscendC::LocalTensor<uint32_t> onesLocal = tensorBuf.GetWithOffset<uint32_t>(len, offset);
    offset += len * sizeof(uint32_t);
    AscendC::LocalTensor<uint32_t> xu16Local = tensorBuf.GetWithOffset<uint32_t>(len, offset);
    offset += len * sizeof(uint32_t);
    AscendC::LocalTensor<uint32_t> yu16Local = tensorBuf.GetWithOffset<uint32_t>(len, offset);
    offset += len * sizeof(uint32_t);
    AscendC::LocalTensor<uint8_t> maskHiLessLocal = tensorBuf.GetWithOffset<uint8_t>(len / UINT_EIGHT, offset);
    offset += len / UINT_EIGHT;
    AscendC::LocalTensor<uint8_t> maskHiEqLocal = tensorBuf.GetWithOffset<uint8_t>(len / UINT_EIGHT, offset);
    offset += len / UINT_EIGHT;
    AscendC::LocalTensor<uint8_t> maskLoLessLocal = tensorBuf.GetWithOffset<uint8_t>(len / UINT_EIGHT, offset);

    AscendC::Duplicate<float>(onesLocal.template ReinterpretCast<float>(), static_cast<float>(1), len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::ShiftRight(xu16Local, xLocal, static_cast<uint32_t>(SHIFT_LEFT_16), len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(yu16Local, yLocal, static_cast<uint32_t>(SHIFT_LEFT_16), len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<float, int32_t>(xu16Local.template ReinterpretCast<float>(),
                                  xu16Local.template ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<float, int32_t>(yu16Local.template ReinterpretCast<float>(),
                                  yu16Local.template ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(maskHiLessLocal, xu16Local.template ReinterpretCast<float>(),
                     yu16Local.template ReinterpretCast<float>(), AscendC::CMPMODE::LT, len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::ShiftRight(xu16Local, xLocal, static_cast<uint32_t>(SHIFT_LEFT_16), len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(yu16Local, yLocal, static_cast<uint32_t>(SHIFT_LEFT_16), len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(maskHiEqLocal, xu16Local.template ReinterpretCast<int32_t>(),
                     yu16Local.template ReinterpretCast<int32_t>(), AscendC::CMPMODE::EQ, len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::ShiftLeft(xu16Local, xLocal, static_cast<uint32_t>(SHIFT_LEFT_16), len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(xu16Local, xu16Local, static_cast<uint32_t>(SHIFT_LEFT_16), len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftLeft(yu16Local, yLocal, static_cast<uint32_t>(SHIFT_LEFT_16), len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::ShiftRight(yu16Local, yu16Local, static_cast<uint32_t>(SHIFT_LEFT_16), len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<float, int32_t>(xu16Local.template ReinterpretCast<float>(),
                                  xu16Local.template ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<float, int32_t>(yu16Local.template ReinterpretCast<float>(),
                                  yu16Local.template ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Compare(maskLoLessLocal, xu16Local.template ReinterpretCast<float>(),
                     yu16Local.template ReinterpretCast<float>(), AscendC::CMPMODE::LT, len);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::And(maskLoLessLocal.template ReinterpretCast<uint16_t>(),
                 maskHiEqLocal.template ReinterpretCast<uint16_t>(),
                 maskLoLessLocal.template ReinterpretCast<uint16_t>(), len / UINT_EIGHT / UINT_DOUBLE);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Or(maskHiLessLocal.template ReinterpretCast<uint16_t>(),
                maskHiLessLocal.template ReinterpretCast<uint16_t>(),
                maskLoLessLocal.template ReinterpretCast<uint16_t>(), len / UINT_EIGHT / UINT_DOUBLE);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Select<float, uint8_t>(zLocal.template ReinterpretCast<float>(), maskHiLessLocal,
                                    onesLocal.template ReinterpretCast<float>(), static_cast<float>(0),
                                    AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<int32_t, float>(zLocal.template ReinterpretCast<int32_t>(), zLocal.template ReinterpretCast<float>(),
                                  AscendC::RoundMode::CAST_RINT, len);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void myCast(const AscendC::LocalTensor<uint32_t>& yLocal,
                              const AscendC::LocalTensor<uint64_t>& xLocal, uint32_t len)
{
    AscendC::Cast<int32_t, int64_t>(yLocal.template ReinterpretCast<int32_t>(),
                                    xLocal.template ReinterpretCast<int64_t>(), AscendC::RoundMode::CAST_NONE, len);
}
} // namespace

template <typename T1>
class MlpRandomNormal {
public:
    __aicore__ inline MlpRandomNormal(AscendC::TPipe* p) : pipe(p){};

    __aicore__ inline void Init(GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR workspace,
                                const MlpRandomNormalTilingData* tiling_data)
    {
        ParseTilingData(tiling_data);

        uint32_t blockIdx = AscendC::GetBlockIdx();
        blockIdxoffset = batchNumPerCore * blockIdx;
        outputOffset = batchNumPerCore * blockIdx * blockSize;
        if (blockIdx < useCoreNum - 1) {
            curCoreBatchNum = batchNumPerCore;
            curCoreValidElems = static_cast<uint64_t>(batchNumPerCore) * static_cast<uint64_t>(blockSize);
        } else { // blockIdx == useCoreNum - 1
            curCoreBatchNum = batchNumTailCore;
            // The tail core owns exactly [outputOffset, numel). batchNumTailCore*blockSize may
            // round past numel when numel is not a multiple of blockSize, so the real valid
            // element count is numel - outputOffset (used to trim the final block below).
            curCoreValidElems = static_cast<uint64_t>(numel) - outputOffset;
        }

        dstGlobal.SetGlobalBuffer((__gm__ T1*)dstGm + outputOffset);

        pipe->InitBuffer(ctrTensorBuf, batchNumPerHandle * unroll_factor * blockSize * sizeof(uint32_t));
        pipe->InitBuffer(outputBuf, batchNumPerHandle * unroll_factor * blockSize * sizeof(uint32_t));
        pipe->InitBuffer(ctrTensorTmpAndTmpBuf,
                         UINT_DOUBLE * batchNumPerHandle * unroll_factor * blockSize * sizeof(uint32_t));
        pipe->InitBuffer(largeTmpTensorBuf,
                         UINT_DOUBLE * batchNumPerHandle * unroll_factor * blockSize * sizeof(uint32_t));
        pipe->InitBuffer(tmpTensorBuf, UINT_FIVE * batchNumPerHandle * blockSize * sizeof(uint32_t));

        this->ctrTensor = ctrTensorBuf.Get<uint32_t>();
        this->output = outputBuf.Get<uint32_t>();
        uint32_t offset = 0;
        this->ctrTensorTmp = ctrTensorTmpAndTmpBuf.GetWithOffset<uint32_t>(
            batchNumPerHandle * unroll_factor * blockSize, offset);
        offset += batchNumPerHandle * unroll_factor * blockSize * sizeof(uint32_t);
        this->tmp = ctrTensorTmpAndTmpBuf.GetWithOffset<uint32_t>(batchNumPerHandle * unroll_factor * blockSize,
                                                                  offset);

        offset = 0;
        this->tmp0Tensor = tmpTensorBuf.GetWithOffset<uint32_t>(batchNumPerHandle * blockSize, offset);
        offset += batchNumPerHandle * blockSize * sizeof(uint32_t);
        this->tmp1Tensor = tmpTensorBuf.GetWithOffset<uint32_t>(batchNumPerHandle * blockSize, offset);
        offset += batchNumPerHandle * blockSize * sizeof(uint32_t);
        this->tmp2Tensor = tmpTensorBuf.GetWithOffset<uint32_t>(batchNumPerHandle * blockSize, offset);
        offset += batchNumPerHandle * blockSize * sizeof(uint32_t);
        this->tmp3Tensor = tmpTensorBuf.GetWithOffset<uint32_t>(batchNumPerHandle * blockSize, offset);
        offset += batchNumPerHandle * blockSize * sizeof(uint32_t);
        this->tmp4Tensor = tmpTensorBuf.GetWithOffset<uint32_t>(batchNumPerHandle * blockSize, offset);
        offset += batchNumPerHandle * blockSize * sizeof(uint32_t);
        this->tmp5Tensor = tmpTensorBuf.GetWithOffset<uint32_t>(batchNumPerHandle * blockSize, offset);

        ParseTilingDataArr(tiling_data);
    }

    __aicore__ inline uint64_t compute_global_index(uint64_t local_idx)
    {
        uint64_t global_idx = base_offset;
        uint64_t rem = local_idx;
        for (int32_t d = tensorDims - 1; d >= 0; --d) { // iterate from the last dim backward
            uint64_t coord = rem % local_shape[d];
            rem /= local_shape[d];
            global_idx += coord * global_strides[d];
        }
        return global_idx;
    }

    __aicore__ inline void genRandomData(uint32_t idx, uint32_t batchNumPerHandle, uint32_t batchNumCurHandle)
    {
        uint32_t threadIdx = blockIdxoffset +
                             idx * batchNumPerHandle; // threadIdx is this batch's offset among all batches

        // zero the UB
        uint32_t zeroVal(0);
        AscendC::Duplicate<uint32_t>(ctrTensor, zeroVal, batchNumCurHandle * unroll_factor * blockSize);
        AscendC::PipeBarrier<PIPE_V>();

        uint32_t batch_elements = batchNumCurHandle * blockSize;
        {
            uint64_t L = local_shape[tensorDims - 1];
            uint64_t stride_last = global_strides[tensorDims - 1];
            uint64_t cur_local = (uint64_t)threadIdx * (uint64_t)blockSize;
            uint32_t remaining = batch_elements;
            uint32_t processed = 0;
            while (remaining > 0) {
                uint64_t col = cur_local % L;
                uint64_t piece_len_64 = L - col;
                uint32_t piece_len = (piece_len_64 > remaining) ? remaining : (uint32_t)piece_len_64;
                uint64_t base_global = compute_global_index(cur_local);
                for (uint32_t i = 0; i < piece_len; ++i) {
                    uint64_t global_idx = base_global + i; // contiguous, so just +i
                    uint64_t virtual_idx = global_idx % single_thread_n;
                    uint64_t tmp_offset = global_idx / single_thread_n;
                    uint64_t col_val = tmp_offset / 4 + offset_gen / 4;
                    uint32_t state_val = tmp_offset % 4;
                    uint32_t base_idx = processed + i;
                    // fill virtual_idx -> NLO0/NHI0
                    ctrTensor.SetValue(base_idx + batch_elements * 2, (uint32_t)virtual_idx);
                    ctrTensor.SetValue(base_idx + batch_elements * 3, (uint32_t)(virtual_idx >> 32));
                    // fill col -> NLO1/NHI1
                    ctrTensor.SetValue(base_idx, (uint32_t)col_val);
                    ctrTensor.SetValue(base_idx + batch_elements, (uint32_t)(col_val >> 32));
                    // record state
                    elem_states[base_idx] = state_val;
                }
                cur_local += piece_len;
                remaining -= piece_len;
                processed += piece_len;
            }
        }

        AscendC::PipeBarrier<PIPE_V>();

        for (uint64_t linearIndexBlock = threadIdx; linearIndexBlock < roundedSizeBlock;
             linearIndexBlock += stepBlock) {
            uint64_t linearIndexBlockCurCore = linearIndexBlock - blockIdxoffset;
            AscendC::DataCopy(output, ctrTensor, batchNumCurHandle * unroll_factor * blockSize);

            keyTmp0 = key0;
            keyTmp1 = key1;
            for (uint32_t idx2 = 0; idx2 < UINT_NINE; idx2++) {
                rand_Philox4x32_10(output, tmp0Tensor, tmp1Tensor, tmp2Tensor, tmp3Tensor, tmp4Tensor,
                                   largeTmpTensorBuf, keyTmp0, keyTmp1, batchNumCurHandle * blockSize);
                AscendC::PipeBarrier<PIPE_V>();
                keyTmp0 += PHILOX_W32_0;
                keyTmp1 += PHILOX_W32_1;
            }
            rand_Philox4x32_10(output, tmp0Tensor, tmp1Tensor, tmp2Tensor, tmp3Tensor, tmp4Tensor, largeTmpTensorBuf,
                               keyTmp0, keyTmp1, batchNumCurHandle * blockSize);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::DataCopy(ctrTensorTmp, output, batchNumCurHandle * unroll_factor * blockSize);
            AscendC::PipeBarrier<PIPE_V>();

            // ---- Box-Muller transform, aligned with curand_normal4 ----
            // curand_normal4 consumes 4 Philox lanes -> 2 Box-Muller pairs -> 4 normals:
            //   out sub_idx -> u-lane = sub_idx & ~1, v-lane = u-lane+1,
            //   within = sub_idx & 1 : 0 -> sin(angle)*s , 1 -> cos(angle)*s
            // ctrTensorTmp[0..4*len) holds the 4 Philox lanes (lane k at [k*len, (k+1)*len)).
            uint32_t len = batchNumCurHandle * blockSize;

            // Gather u-lane / v-lane / odd-selector. uWork/vWork get 2*len headroom each so the
            // unsigned->float conversion (which expands to int64 in place) does not overflow.
            AscendC::LocalTensor<uint32_t> uWork = output;                                     // output buf, [0, 2*len)
            AscendC::LocalTensor<uint32_t> vWork = tmp;                                        // tmp buf,    [0, 2*len)
            AscendC::LocalTensor<float> oddSel = tmp0Tensor.template ReinterpretCast<float>(); // tmpTensorBuf, len
            setUVTensors(uWork, vWork, oddSel, ctrTensorTmp, len);
            AscendC::PipeBarrier<PIPE_ALL>();

            // Scratch in largeTmpTensorBuf (cap 8*len float). Explicit float offsets [0..8*len):
            //   uFloat[0,2len) vFloat[2len,4len) sBuf[4len,5len) sinBuf[5len,6len) cosBuf[6len,7len) convTmp[7len,8len)
            AscendC::LocalTensor<float> uFloat = largeTmpTensorBuf.GetWithOffset<float>(UINT_DOUBLE * len, 0);
            AscendC::LocalTensor<float> vFloat = largeTmpTensorBuf.GetWithOffset<float>(
                UINT_DOUBLE * len, UINT_DOUBLE * len * sizeof(float));
            AscendC::LocalTensor<float> sBuf = largeTmpTensorBuf.GetWithOffset<float>(len,
                                                                                      UINT_FOUR * len * sizeof(float));
            AscendC::LocalTensor<float> sinBuf = largeTmpTensorBuf.GetWithOffset<float>(len, 5u * len * sizeof(float));
            AscendC::LocalTensor<float> cosBuf = largeTmpTensorBuf.GetWithOffset<float>(len, 6u * len * sizeof(float));
            AscendC::LocalTensor<float> convTmp = largeTmpTensorBuf.GetWithOffset<float>(len, 7u * len * sizeof(float));

            // uFloat = float(uWork), vFloat = float(vWork)  (raw counters as non-negative floats)
            rawLaneToFloat(uWork, uFloat, convTmp, len);
            rawLaneToFloat(vWork, vFloat, convTmp, len);

            // u = raw_u * 2^-32 + 2^-33  (curand uniform in (0,1])
            AscendC::Muls(uFloat, uFloat, static_cast<float>(CURAND_2POW32_INV), len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(uFloat, uFloat, static_cast<float>(CURAND_2POW33_INV), len);
            AscendC::PipeBarrier<PIPE_V>();

            // s = sqrt(-2 * ln(u))
            AscendC::Ln(sBuf, uFloat, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(sBuf, sBuf, static_cast<float>(NEG_TWO), len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sqrt(sBuf, sBuf, len);
            AscendC::PipeBarrier<PIPE_V>();

            // angle = raw_v * V_SCALE + V_BIAS  (== curand _curand_box_muller angle)
            AscendC::Muls(vFloat, vFloat, static_cast<float>(V_SCALE), len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(vFloat, vFloat, static_cast<float>(V_BIAS), len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sin(sinBuf, vFloat, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cos(cosBuf, vFloat, len);
            AscendC::PipeBarrier<PIPE_V>();

            // z = (within odd) ? cos : sin ; out = mean + std * (z * s)
            // (aligned with GPU kernel: val = mean + std_val * curand_normal4 component)
            AscendC::LocalTensor<uint8_t> selMask = tmp1Tensor.template ReinterpretCast<uint8_t>();
            AscendC::CompareScalar(selMask, oddSel, static_cast<float>(0.5f), AscendC::CMPMODE::GT, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(sinBuf, selMask, cosBuf, sinBuf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, len);
            AscendC::PipeBarrier<PIPE_V>();

            // out = mean + std * (z * s)
            AscendC::Mul(sinBuf, sinBuf, sBuf, len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(sinBuf, sinBuf, static_cast<float>(stdVal), len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(ctrTensorTmp.template ReinterpretCast<float>(), sinBuf, static_cast<float>(meanVal), len);
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::LocalTensor<uint32_t> xTensor = uWork; // output buf free now; cast dst for bf16/fp16
            // Elements this handle would write, and how many of them are actually valid (inside numel).
            // Only the tail core's last handle can have wantElems > validElems (partial final block);
            // use DataCopyPad there to avoid clobbering the adjacent tensor past numel.
            uint64_t wantElems = static_cast<uint64_t>(batchNumCurHandle) * static_cast<uint64_t>(blockSize);
            uint64_t writtenElems = static_cast<uint64_t>(linearIndexBlockCurCore) * static_cast<uint64_t>(blockSize);
            uint64_t validElems = (writtenElems < curCoreValidElems) ? (curCoreValidElems - writtenElems) : 0;
            if (std::is_same<T1, float>::value == false) {
                AscendC::Cast<T1, float>(xTensor.template ReinterpretCast<T1>(),
                                         ctrTensorTmp.template ReinterpretCast<float>(), AscendC::RoundMode::CAST_RINT,
                                         batchNumCurHandle * blockSize);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (wantElems <= validElems) {
                    AscendC::DataCopy(dstGlobal[linearIndexBlockCurCore * blockSize],
                                      xTensor.template ReinterpretCast<T1>(), wantElems);
                } else {
                    AscendC::DataCopyExtParams padParams{static_cast<uint16_t>(1),
                                                         static_cast<uint32_t>(validElems * sizeof(T1)), 0, 0, 0};
                    AscendC::DataCopyPad(dstGlobal[linearIndexBlockCurCore * blockSize],
                                         xTensor.template ReinterpretCast<T1>(), padParams);
                }
            } else {
                if (wantElems <= validElems) {
                    AscendC::DataCopy(dstGlobal[linearIndexBlockCurCore * blockSize],
                                      ctrTensorTmp.template ReinterpretCast<T1>(), wantElems);
                } else {
                    AscendC::DataCopyExtParams padParams{static_cast<uint16_t>(1),
                                                         static_cast<uint32_t>(validElems * sizeof(T1)), 0, 0, 0};
                    AscendC::DataCopyPad(dstGlobal[linearIndexBlockCurCore * blockSize],
                                         ctrTensorTmp.template ReinterpretCast<T1>(), padParams);
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        // handleNumLoop/handleNumTail from tiling are computed from batchNumPerCore (the full
        // per-core block count) and shared by all cores. The tail core only holds
        // batchNumTailCore blocks, so replaying batchNumPerCore handles on it would run past its
        // real range. Recompute the handle split from curCoreBatchNum (set to the tail core's
        // real count in Init) so each core only processes the blocks it owns.
        uint32_t curHandleNumLoop = curCoreBatchNum / batchNumPerHandle;
        uint32_t curHandleNumTail = curCoreBatchNum - curHandleNumLoop * batchNumPerHandle;
        for (uint32_t idx = 0; idx < curHandleNumLoop; idx++) {
            genRandomData(idx, batchNumPerHandle, batchNumPerHandle);
        }
        if (curHandleNumTail > 0) {
            genRandomData(curHandleNumLoop, batchNumPerHandle, curHandleNumTail);
        }
    }

    __aicore__ inline void setCtrTensor(const AscendC::LocalTensor<uint32_t>& ctrTensor,
                                        const AscendC::LocalTensor<uint32_t>& ctr0EQ0Tensor,
                                        const AscendC::LocalTensor<uint32_t>& ctr1EQ0Tensor,
                                        const AscendC::LocalTensor<uint32_t>& ctrMulEQ01Tensor,
                                        const AscendC::LocalTensor<uint32_t>& ctr2EQ0Tensor,
                                        const AscendC::LocalTensor<uint32_t>& ctrMulEQ012Tensor,
                                        AscendC::TBuf<>& compareTensorBuf, uint32_t len)
    {
        myAdds(ctrTensor, ctrTensor, static_cast<uint32_t>(1), len);
        AscendC::PipeBarrier<PIPE_V>();
        myEqualZeroScalar(ctr0EQ0Tensor, ctrTensor, compareTensorBuf, len);
        AscendC::PipeBarrier<PIPE_V>();
        myAdd<uint32_t, int32_t>(ctrTensor[len], ctrTensor[len], ctr0EQ0Tensor, len);
        AscendC::PipeBarrier<PIPE_V>();
        myEqualZeroScalar(ctr1EQ0Tensor, ctrTensor[len], compareTensorBuf, len);
        AscendC::PipeBarrier<PIPE_V>();
        myMul<uint32_t, int32_t>(ctrMulEQ01Tensor, ctr0EQ0Tensor, ctr1EQ0Tensor, len);
        AscendC::PipeBarrier<PIPE_V>();
        myAdd<uint32_t, int32_t>(ctrTensor[UINT_DOUBLE * len], ctrTensor[UINT_DOUBLE * len], ctrMulEQ01Tensor, len);
        AscendC::PipeBarrier<PIPE_V>();
        myEqualZeroScalar(ctr2EQ0Tensor, ctrTensor[UINT_DOUBLE * len], compareTensorBuf, len);
        AscendC::PipeBarrier<PIPE_V>();
        myMul<uint32_t, int32_t>(ctrMulEQ012Tensor, ctrMulEQ01Tensor, ctr2EQ0Tensor, len);
        AscendC::PipeBarrier<PIPE_V>();
        myAdd<uint32_t, int32_t>(ctrTensor[UINT_THREE * len], ctrTensor[UINT_THREE * len], ctrMulEQ012Tensor, len);
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Gather the Box-Muller lane pair per element from the 4 Philox lanes.
    // For output sub_idx = elem_states[i]: u-lane = sub_idx & ~1, v-lane = u-lane + 1,
    // oddSel[i] = 1.0 when sub_idx is odd (cos component) else 0.0 (sin component).
    __aicore__ inline void setUVTensors(const AscendC::LocalTensor<uint32_t>& uWork,
                                        const AscendC::LocalTensor<uint32_t>& vWork,
                                        const AscendC::LocalTensor<float>& oddSel,
                                        const AscendC::LocalTensor<uint32_t>& src, uint32_t len)
    {
        for (uint32_t i = 0; i < len; ++i) {
            uint32_t s = elem_states[i];
            uint32_t uLane = s & ~static_cast<uint32_t>(1);
            uint32_t vLane = uLane + 1;
            uWork.SetValue(i, src.GetValue(uLane * len + i));
            vWork.SetValue(i, src.GetValue(vLane * len + i));
            oddSel.SetValue(i, (s & 1u) ? static_cast<float>(1) : static_cast<float>(0));
        }
    }

    // raw uint32 lane -> float(raw) as a non-negative float (curand interprets the counter as
    // unsigned). rawLane is clobbered (uint32_to_float_func expands it to int64 in place);
    // outFloat needs 2*len headroom, tmpFloat needs len.
    __aicore__ inline void rawLaneToFloat(const AscendC::LocalTensor<uint32_t>& rawLane,
                                          const AscendC::LocalTensor<float>& outFloat,
                                          const AscendC::LocalTensor<float>& tmpFloat, uint32_t len)
    {
        uint32_to_float_func(tmpFloat, outFloat, rawLane, len);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void uint32_to_float_func(const AscendC::LocalTensor<float>& dstValTmp,
                                                const AscendC::LocalTensor<float>& dstVal,
                                                const AscendC::LocalTensor<uint32_t>& u32Value, uint32_t len)
    {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(dstValTmp.template ReinterpretCast<uint32_t>(), u32Value,
                            static_cast<uint32_t>(SHIFT_LEFT_31), len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dstVal.template ReinterpretCast<int64_t>(), u32Value.template ReinterpretCast<int32_t>(),
                      AscendC::RoundMode::CAST_NONE, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(u32Value.template ReinterpretCast<int64_t>(), dstValTmp.template ReinterpretCast<int32_t>(),
                      AscendC::RoundMode::CAST_NONE, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(u32Value.template ReinterpretCast<uint32_t>(), u32Value.template ReinterpretCast<uint32_t>(),
                           static_cast<uint32_t>(SHIFT_LEFT_31), UINT_DOUBLE * len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Or(u32Value.template ReinterpretCast<uint16_t>(), dstVal.template ReinterpretCast<uint16_t>(),
                    u32Value.template ReinterpretCast<uint16_t>(), UINT_FOUR * len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate<uint32_t>(dstVal.template ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0),
                                     UINT_DOUBLE * len);
        AscendC::PipeBarrier<PIPE_V>();
        uint64_t mask[UINT_DOUBLE] = {0xCCCCCCCCCCCCCCCC, 0xCCCCCCCCCCCCCCCC};
        AscendC::And(u32Value.template ReinterpretCast<uint16_t>(), u32Value.template ReinterpretCast<uint16_t>(),
                     dstVal.template ReinterpretCast<uint16_t>(), mask, len / SHIFT_LEFT_32, {1, 1, 1, 8, 8, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dstVal, u32Value.template ReinterpretCast<int64_t>(), AscendC::RoundMode::CAST_RINT, len);
    }

    __aicore__ inline void multiply_uint64(const AscendC::LocalTensor<uint32_t>& ctrTensor,
                                           const AscendC::LocalTensor<uint32_t>& tensor,
                                           const AscendC::LocalTensor<uint32_t>& hiTensor,
                                           const AscendC::LocalTensor<uint32_t>& loTensor,
                                           AscendC::TBuf<>& hlAndpTensorBuf, uint32_t len)
    {
        uint32_t offset = 0;
        AscendC::LocalTensor<uint32_t> aHLocal = hlAndpTensorBuf.GetWithOffset<uint32_t>(len, offset);
        offset += len * sizeof(uint32_t);
        AscendC::LocalTensor<uint32_t> aLLocal = hlAndpTensorBuf.GetWithOffset<uint32_t>(len, offset);
        offset += len * sizeof(uint32_t);
        AscendC::LocalTensor<uint32_t> bHLocal = hlAndpTensorBuf.GetWithOffset<uint32_t>(len, offset);
        offset += len * sizeof(uint32_t);
        AscendC::LocalTensor<uint32_t> bLLocal = hlAndpTensorBuf.GetWithOffset<uint32_t>(len, offset);

        offset += len * sizeof(uint32_t);
        AscendC::LocalTensor<uint32_t> p0Local = hlAndpTensorBuf.GetWithOffset<uint32_t>(len, offset);
        offset += len * sizeof(uint32_t);
        AscendC::LocalTensor<uint32_t> p1Local = hlAndpTensorBuf.GetWithOffset<uint32_t>(len, offset);
        offset += len * sizeof(uint32_t);
        AscendC::LocalTensor<uint32_t> p2Local = hlAndpTensorBuf.GetWithOffset<uint32_t>(len, offset);
        offset += len * sizeof(uint32_t);
        AscendC::LocalTensor<uint32_t> p3Local = hlAndpTensorBuf.GetWithOffset<uint32_t>(len, offset);

        AscendC::ShiftRight(aHLocal, tensor, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(aLLocal, tensor, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(aLLocal, aLLocal, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(bHLocal, ctrTensor, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(bLLocal, ctrTensor, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(bLLocal, bLLocal, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();

        myMul<uint32_t, int32_t>(p0Local, aLLocal, bLLocal, len);
        AscendC::PipeBarrier<PIPE_V>();
        myMul<uint32_t, int32_t>(p1Local, aLLocal, bHLocal, len);
        AscendC::PipeBarrier<PIPE_V>();
        myMul<uint32_t, int32_t>(p2Local, aHLocal, bLLocal, len);
        AscendC::PipeBarrier<PIPE_V>();
        myMul<uint32_t, int32_t>(p3Local, aHLocal, bHLocal, len);
        AscendC::PipeBarrier<PIPE_V>();

        myAdd<uint32_t, int32_t>(p2Local, p1Local, p2Local, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(aLLocal, p2Local, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();
        myAdd<uint32_t, int32_t>(loTensor, p0Local, aLLocal, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftRight(hiTensor, p2Local, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();
        myLess(p2Local, p2Local, p1Local, hlAndpTensorBuf, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ShiftLeft(p2Local, p2Local, static_cast<uint32_t>(SHIFT_LEFT_16), len);
        AscendC::PipeBarrier<PIPE_V>();
        myLess(p0Local, loTensor, p0Local, hlAndpTensorBuf, len);
        AscendC::PipeBarrier<PIPE_V>();
        myAdd<uint32_t, int32_t>(hiTensor, p3Local, hiTensor, len);
        AscendC::PipeBarrier<PIPE_V>();
        myAdd<uint32_t, int32_t>(hiTensor, hiTensor, p2Local, len);
        AscendC::PipeBarrier<PIPE_V>();
        myAdd<uint32_t, int32_t>(hiTensor, hiTensor, p0Local, len);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void rand_Philox4x32_10(
        const AscendC::LocalTensor<uint32_t>& ctrTensor, AscendC::LocalTensor<uint32_t>& tensor0,
        AscendC::LocalTensor<uint32_t>& hi0Tensor, AscendC::LocalTensor<uint32_t>& lo0Tensor,
        const AscendC::LocalTensor<uint32_t>& hi1Tensor, const AscendC::LocalTensor<uint32_t>& lo1Tensor,
        AscendC::TBuf<>& largeTmpTensorBuf, uint32_t key0, uint32_t key1, uint32_t len)
    {
        AscendC::Duplicate<uint32_t>(tensor0, static_cast<uint32_t>(PHILOX_M4x32_0), len);
        AscendC::PipeBarrier<PIPE_V>();
        multiply_uint64(ctrTensor, tensor0, hi0Tensor, lo0Tensor, largeTmpTensorBuf, len);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Duplicate<uint32_t>(tensor0, static_cast<uint32_t>(PHILOX_M4x32_1), len);
        AscendC::PipeBarrier<PIPE_V>();
        multiply_uint64(ctrTensor[UINT_DOUBLE * len], tensor0, hi1Tensor, lo1Tensor, largeTmpTensorBuf, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Xor(tensor0.template ReinterpretCast<uint16_t>(), hi1Tensor.template ReinterpretCast<uint16_t>(),
                     ctrTensor[len].template ReinterpretCast<uint16_t>(), UINT_DOUBLE * len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate<uint32_t>(ctrTensor[len], static_cast<uint32_t>(key0), len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Xor(ctrTensor.template ReinterpretCast<uint16_t>(), tensor0.template ReinterpretCast<uint16_t>(),
                     ctrTensor[len].template ReinterpretCast<uint16_t>(), UINT_DOUBLE * len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(ctrTensor[len], lo1Tensor, len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Xor(tensor0.template ReinterpretCast<uint16_t>(), hi0Tensor.template ReinterpretCast<uint16_t>(),
                     ctrTensor[UINT_THREE * len].template ReinterpretCast<uint16_t>(), UINT_DOUBLE * len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate<uint32_t>(ctrTensor[UINT_THREE * len], static_cast<uint32_t>(key1), len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Xor(ctrTensor[UINT_DOUBLE * len].template ReinterpretCast<uint16_t>(),
                     tensor0.template ReinterpretCast<uint16_t>(),
                     ctrTensor[UINT_THREE * len].template ReinterpretCast<uint16_t>(), UINT_DOUBLE * len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::DataCopy(ctrTensor[UINT_THREE * len], lo0Tensor, len);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ParseTilingData(const MlpRandomNormalTilingData* tilingData)
    {
        key0 = tilingData->key0;
        key1 = tilingData->key1;
        useCoreNum = tilingData->useCoreNum;
        batchNumPerCore = tilingData->batchNumPerCore;
        batchNumTailCore = tilingData->batchNumTailCore;
        batchNumTotal = tilingData->batchNumTotal;
        numel = tilingData->numel;
        stepBlock = tilingData->stepBlock;
        roundedSizeBlock = tilingData->roundedSizeBlock;
        handleNumLoop = tilingData->handleNumLoop;
        handleNumTail = tilingData->handleNumTail;
        global_offset = tilingData->global_offset;
        tensorDims = tilingData->tensorDims;
        single_thread_n = tilingData->single_thread_n;
        offset_gen = tilingData->offset_gen;
        meanVal = tilingData->mean;
        stdVal = tilingData->std_val;
    }

    __aicore__ inline void ParseTilingDataArr(const MlpRandomNormalTilingData* tilingData)
    {
        uint32_t dims = tilingData->tensorDims;
        for (uint32_t i = 0; i < dims; i++) {
            global_strides[i] = tilingData->global_strides[i];
            global_shape[i] = tilingData->global_shape[i];
            local_shape[i] = tilingData->local_shape[i];
            local_offset[i] = tilingData->local_offset[i];
        }
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < dims; i++) {
            base_offset += global_strides[i] * local_offset[i];
        }
    }

private:
    AscendC::TPipe* pipe{nullptr};

    AscendC::TBuf<AscendC::QuePosition::VECCALC> ctrTensorBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> outputBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> ctrTensorTmpAndTmpBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> largeTmpTensorBuf;

    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpTensorBuf;

    AscendC::GlobalTensor<T1> dstGlobal;

    AscendC::LocalTensor<uint32_t> ctrTensor;
    AscendC::LocalTensor<uint32_t> ctrTensorTmp;
    AscendC::LocalTensor<uint32_t> tmp;
    AscendC::LocalTensor<uint32_t> output;

    AscendC::LocalTensor<uint32_t> tmp0Tensor;
    AscendC::LocalTensor<uint32_t> tmp1Tensor;
    AscendC::LocalTensor<uint32_t> tmp2Tensor;
    AscendC::LocalTensor<uint32_t> tmp3Tensor;
    AscendC::LocalTensor<uint32_t> tmp4Tensor;
    AscendC::LocalTensor<uint32_t> tmp5Tensor;

    uint64_t global_strides[64];
    uint64_t global_shape[64];
    uint64_t local_offset[64];
    uint64_t local_shape[64];
    uint8_t elem_states[256 * 6];

    // can be made constant
    uint32_t blockSize{256}; // fixed at 256; changing it requires updating the myMuls_64 interface accordingly
    uint32_t batchNumPerHandle = 6;
    uint32_t unroll_factor{4};
    uint32_t lenPerHandle = batchNumPerHandle * blockSize;

    uint32_t key0 = 5;
    uint32_t key1 = 0;
    uint32_t offset_t_low = 0;
    uint32_t offset_t_high = 0;
    uint32_t useCoreNum = 48;
    uint32_t batchNumPerCore = 18;
    uint32_t batchNumTailCore = 18;
    uint64_t batchNumTotal = 864;
    int64_t numel = 250000;
    uint64_t global_offset = 10;
    uint64_t state = 0;

    float halfEpsilon = 0;
    uint64_t outputOffset = 0;
    uint32_t keyTmp0 = 5;
    uint32_t keyTmp1 = 0;
    uint32_t blockIdx = 0;
    uint32_t blockIdxoffset;
    uint32_t curCoreBatchNum = 0;
    uint64_t curCoreValidElems = 0;
    uint32_t handleNumLoop = 0;
    uint32_t handleNumTail = 0;
    uint64_t stepBlock = 0;
    uint64_t roundedSizeBlock = 0;
    uint64_t single_thread_n;
    uint64_t offset_gen = 0;
    float meanVal = 0;
    float stdVal = 1;

    uint32_t tensorDims = 2;
    uint64_t base_offset = 0;
};
#endif // MLP_RANDOM_NORMAL_H
