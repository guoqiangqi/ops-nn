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
 * \file single_layer_lstm_grad_regbase.h
 * \brief Ascend 950 register-based vector helpers for SingleLayerLstmGrad.
 */
#ifndef SINGLE_LAYER_LSTM_GRAD_REGBASE_H
#define SINGLE_LAYER_LSTM_GRAD_REGBASE_H

#include "kernel_operator.h"

namespace SingleLayerLstmGradRegBase {

using AscendC::LocalTensor;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;

constexpr uint32_t ELEMENTS_PER_REG = AscendC::VECTOR_REG_WIDTH / sizeof(float);
constexpr uint16_t REDUCE_UNROLL = 4;

namespace Micro = AscendC::MicroAPI;
constexpr Micro::MaskMergeMode ZEROING = Micro::MaskMergeMode::ZEROING;
constexpr Micro::LoadDist LOAD_F32 = Micro::LoadDist::DIST_NORM;
constexpr Micro::StoreDist STORE_F32 = Micro::StoreDist::DIST_NORM_B32;

// Loads a fp32 vector register from UB.
__aicore__ inline void LoadF32(RegTensor<float>& dstReg, __ubuf__ float* srcAddr)
{
    Micro::LoadAlign<float, LOAD_F32>(dstReg, srcAddr);
}

// Stores a fp32 vector register to UB under mask.
__aicore__ inline void StoreF32(__ubuf__ float* dstAddr, RegTensor<float>& srcReg, MaskReg& mask)
{
    Micro::StoreAlign<float, STORE_F32>(dstAddr, srcReg, mask);
}

/*
 * Computes one LSTM cell backward step entirely in vector registers:
 *   dh_t    = dy + dh_next
 *   gh      = o * dh_t
 *   dc_t    = dc_next + (1 - tanh_c^2) * gh
 *   do_t    = gh * tanh_c * (1 - o)
 *   dj_t    = dc_t * i * (1 - j^2)
 *   di_t    = dc_t * i * j * (1 - i)
 *   df_t    = dc_t * c_prev * f * (1 - f)
 *   dc_prev = dc_t * f            (+ (1 - mask) * dc_next when seq_length is used)
 *
 * A 950-specific rewrite of the 220x elementwise chain: every "1 - x" term becomes a single
 * Sub against a hoisted ones register instead of a Muls(-1)/Adds(1) pair, and dc_t is
 * accumulated onto the loaded dc_next with a fused multiply-add. That takes the no-seq body
 * from 26 to 20 vector ops and the seq body from 35 to 27.
 */
__aicore__ inline void ComputeDgates(LocalTensor<float>& itTensor, LocalTensor<float>& jtTensor,
                                     LocalTensor<float>& ftTensor, LocalTensor<float>& otTensor,
                                     LocalTensor<float>& ctPreTensor, LocalTensor<float>& dyTensor,
                                     LocalTensor<float>& dhNextTensor, LocalTensor<float>& dcNextTensor,
                                     LocalTensor<float>& tanhTensor, LocalTensor<float>& seqTensor,
                                     LocalTensor<float>& ditTensor, LocalTensor<float>& djtTensor,
                                     LocalTensor<float>& dftTensor, LocalTensor<float>& dotTensor,
                                     LocalTensor<float>& dcPrevTensor, uint32_t elementCount, bool useSeqLength)
{
    __ubuf__ float* itAddr = reinterpret_cast<__ubuf__ float*>(itTensor.GetPhyAddr());
    __ubuf__ float* jtAddr = reinterpret_cast<__ubuf__ float*>(jtTensor.GetPhyAddr());
    __ubuf__ float* ftAddr = reinterpret_cast<__ubuf__ float*>(ftTensor.GetPhyAddr());
    __ubuf__ float* otAddr = reinterpret_cast<__ubuf__ float*>(otTensor.GetPhyAddr());
    __ubuf__ float* ctPreAddr = reinterpret_cast<__ubuf__ float*>(ctPreTensor.GetPhyAddr());
    __ubuf__ float* dyAddr = reinterpret_cast<__ubuf__ float*>(dyTensor.GetPhyAddr());
    __ubuf__ float* dhNextAddr = reinterpret_cast<__ubuf__ float*>(dhNextTensor.GetPhyAddr());
    __ubuf__ float* dcNextAddr = reinterpret_cast<__ubuf__ float*>(dcNextTensor.GetPhyAddr());
    __ubuf__ float* tanhAddr = reinterpret_cast<__ubuf__ float*>(tanhTensor.GetPhyAddr());
    __ubuf__ float* seqAddr = itAddr;
    if (useSeqLength) {
        seqAddr = reinterpret_cast<__ubuf__ float*>(seqTensor.GetPhyAddr());
    }
    __ubuf__ float* ditAddr = reinterpret_cast<__ubuf__ float*>(ditTensor.GetPhyAddr());
    __ubuf__ float* djtAddr = reinterpret_cast<__ubuf__ float*>(djtTensor.GetPhyAddr());
    __ubuf__ float* dftAddr = reinterpret_cast<__ubuf__ float*>(dftTensor.GetPhyAddr());
    __ubuf__ float* dotAddr = reinterpret_cast<__ubuf__ float*>(dotTensor.GetPhyAddr());
    __ubuf__ float* dcPrevAddr = reinterpret_cast<__ubuf__ float*>(dcPrevTensor.GetPhyAddr());

    __VEC_SCOPE__
    {
        RegTensor<float> iReg;
        RegTensor<float> jReg;
        RegTensor<float> fReg;
        RegTensor<float> oReg;
        RegTensor<float> ctPreReg;
        RegTensor<float> dyReg;
        RegTensor<float> tanhReg;
        RegTensor<float> tmpReg;
        RegTensor<float> auxReg;
        RegTensor<float> dctReg;
        RegTensor<float> dcNextReg;
        RegTensor<float> ditReg;
        RegTensor<float> djtReg;
        RegTensor<float> dftReg;
        RegTensor<float> dotReg;
        RegTensor<float> dcPrevReg;
        RegTensor<float> seqReg;
        RegTensor<float> oneReg;
        MaskReg mask;
        MaskReg fullMask = Micro::CreateMask<float>();
        Micro::Duplicate<float, ZEROING, float>(oneReg, 1.0f, fullMask);

        uint32_t remaining = elementCount;
        uint16_t loopCount = static_cast<uint16_t>((elementCount + ELEMENTS_PER_REG - 1) / ELEMENTS_PER_REG);
        for (uint16_t loopIdx = 0; loopIdx < loopCount; ++loopIdx) {
            const uint32_t offset = loopIdx * ELEMENTS_PER_REG;
            mask = Micro::UpdateMask<float>(remaining);
            LoadF32(iReg, itAddr + offset);
            LoadF32(jReg, jtAddr + offset);
            LoadF32(fReg, ftAddr + offset);
            LoadF32(oReg, otAddr + offset);
            LoadF32(ctPreReg, ctPreAddr + offset);
            LoadF32(dyReg, dyAddr + offset);
            LoadF32(tanhReg, tanhAddr + offset);
            // dc_t accumulates onto dc_next in place, so seed dctReg with it.
            LoadF32(dctReg, dcNextAddr + offset);
            LoadF32(tmpReg, dhNextAddr + offset);

            // gh = o * (dy + dh_next)
            Micro::Add<float, ZEROING>(tmpReg, dyReg, tmpReg, mask);
            Micro::Mul<float, ZEROING>(tmpReg, oReg, tmpReg, mask);

            // do = gh * tanh_c * (1 - o)
            Micro::Mul<float, ZEROING>(dotReg, tmpReg, tanhReg, mask);
            Micro::Sub<float, ZEROING>(auxReg, oneReg, oReg, mask);
            Micro::Mul<float, ZEROING>(dotReg, dotReg, auxReg, mask);

            // dc_t = dc_next + (1 - tanh_c^2) * gh
            Micro::Mul<float, ZEROING>(auxReg, tanhReg, tanhReg, mask);
            Micro::Sub<float, ZEROING>(auxReg, oneReg, auxReg, mask);
            Micro::MulAddDst<float, ZEROING>(dctReg, auxReg, tmpReg, mask);

            // dj = dc_t * i * (1 - j^2)
            Micro::Mul<float, ZEROING>(ditReg, dctReg, iReg, mask);
            Micro::Mul<float, ZEROING>(djtReg, jReg, jReg, mask);
            Micro::Sub<float, ZEROING>(djtReg, oneReg, djtReg, mask);
            Micro::Mul<float, ZEROING>(djtReg, ditReg, djtReg, mask);

            // di = dc_t * i * j * (1 - i)
            Micro::Mul<float, ZEROING>(ditReg, ditReg, jReg, mask);
            Micro::Sub<float, ZEROING>(auxReg, oneReg, iReg, mask);
            Micro::Mul<float, ZEROING>(ditReg, ditReg, auxReg, mask);

            // df = dc_t * c_prev * f * (1 - f); dc_prev = dc_t * f
            Micro::Sub<float, ZEROING>(dftReg, oneReg, fReg, mask);
            Micro::Mul<float, ZEROING>(dftReg, dftReg, fReg, mask);
            Micro::Mul<float, ZEROING>(dftReg, dftReg, dctReg, mask);
            Micro::Mul<float, ZEROING>(dftReg, dftReg, ctPreReg, mask);
            Micro::Mul<float, ZEROING>(dcPrevReg, dctReg, fReg, mask);

            if (useSeqLength) {
                LoadF32(seqReg, seqAddr + offset);
                LoadF32(dcNextReg, dcNextAddr + offset);
                Micro::Mul<float, ZEROING>(ditReg, ditReg, seqReg, mask);
                Micro::Mul<float, ZEROING>(djtReg, djtReg, seqReg, mask);
                Micro::Mul<float, ZEROING>(dftReg, dftReg, seqReg, mask);
                Micro::Mul<float, ZEROING>(dotReg, dotReg, seqReg, mask);
                Micro::Mul<float, ZEROING>(dcPrevReg, dcPrevReg, seqReg, mask);
                // dc_prev += (1 - mask) * dc_next, dc_t degenerates to dc_next on padded steps.
                Micro::Sub<float, ZEROING>(seqReg, oneReg, seqReg, mask);
                Micro::MulAddDst<float, ZEROING>(dcPrevReg, dcNextReg, seqReg, mask);
            }

            StoreF32(ditAddr + offset, ditReg, mask);
            StoreF32(djtAddr + offset, djtReg, mask);
            StoreF32(dftAddr + offset, dftReg, mask);
            StoreF32(dotAddr + offset, dotReg, mask);
            StoreF32(dcPrevAddr + offset, dcPrevReg, mask);
        }
    }
}

/*
 * Sums rowCount rows of columnCount fp32 values (rowStride apart) into row 0.
 * The 4-way accumulator split is kept, but the unrolled body no longer carries a per-row
 * bounds test: the aligned rows run branch-free and only the <4 leftover rows are guarded.
 */
__aicore__ inline void ReduceRows(LocalTensor<float>& dataTensor, uint16_t rowCount, uint32_t rowStride,
                                  uint32_t columnCount)
{
    if (rowCount <= 1) {
        return;
    }
    __ubuf__ float* dataAddr = reinterpret_cast<__ubuf__ float*>(dataTensor.GetPhyAddr());
    const uint16_t mainRowCount = static_cast<uint16_t>(rowCount & ~(REDUCE_UNROLL - 1));
    __VEC_SCOPE__
    {
        RegTensor<float> sum0Reg;
        RegTensor<float> sum1Reg;
        RegTensor<float> sum2Reg;
        RegTensor<float> sum3Reg;
        RegTensor<float> valueReg;
        MaskReg mask;
        uint32_t remaining = columnCount;
        uint16_t loopCount = static_cast<uint16_t>((columnCount + ELEMENTS_PER_REG - 1) / ELEMENTS_PER_REG);
        for (uint16_t loopIdx = 0; loopIdx < loopCount; ++loopIdx) {
            const uint32_t offset = loopIdx * ELEMENTS_PER_REG;
            mask = Micro::UpdateMask<float>(remaining);
            Micro::Duplicate<float, ZEROING, float>(sum0Reg, 0.0f, mask);
            Micro::Duplicate<float, ZEROING, float>(sum1Reg, 0.0f, mask);
            Micro::Duplicate<float, ZEROING, float>(sum2Reg, 0.0f, mask);
            Micro::Duplicate<float, ZEROING, float>(sum3Reg, 0.0f, mask);
            for (uint16_t rowIdx = 0; rowIdx < mainRowCount; rowIdx += REDUCE_UNROLL) {
                __ubuf__ float* rowAddr = dataAddr + rowIdx * rowStride + offset;
                LoadF32(valueReg, rowAddr);
                Micro::Add<float, ZEROING>(sum0Reg, sum0Reg, valueReg, mask);
                LoadF32(valueReg, rowAddr + rowStride);
                Micro::Add<float, ZEROING>(sum1Reg, sum1Reg, valueReg, mask);
                LoadF32(valueReg, rowAddr + 2 * rowStride);
                Micro::Add<float, ZEROING>(sum2Reg, sum2Reg, valueReg, mask);
                LoadF32(valueReg, rowAddr + 3 * rowStride);
                Micro::Add<float, ZEROING>(sum3Reg, sum3Reg, valueReg, mask);
            }
            for (uint16_t rowIdx = mainRowCount; rowIdx < rowCount; ++rowIdx) {
                LoadF32(valueReg, dataAddr + rowIdx * rowStride + offset);
                Micro::Add<float, ZEROING>(sum0Reg, sum0Reg, valueReg, mask);
            }
            Micro::Add<float, ZEROING>(sum0Reg, sum0Reg, sum1Reg, mask);
            Micro::Add<float, ZEROING>(sum2Reg, sum2Reg, sum3Reg, mask);
            Micro::Add<float, ZEROING>(sum0Reg, sum0Reg, sum2Reg, mask);
            StoreF32(dataAddr + offset, sum0Reg, mask);
        }
    }
}

} // namespace SingleLayerLstmGradRegBase

#endif // SINGLE_LAYER_LSTM_GRAD_REGBASE_H
