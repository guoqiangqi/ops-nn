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
        RegTensor<float> dhNextReg;
        RegTensor<float> dcNextReg;
        RegTensor<float> tanhReg;
        RegTensor<float> tmpReg;
        RegTensor<float> dctReg;
        RegTensor<float> ditReg;
        RegTensor<float> djtReg;
        RegTensor<float> dftReg;
        RegTensor<float> dotReg;
        RegTensor<float> dcPrevReg;
        RegTensor<float> seqReg;
        MaskReg mask;
        uint32_t remaining = elementCount;
        constexpr uint32_t elementsPerReg = AscendC::VECTOR_REG_WIDTH / sizeof(float);
        uint16_t loopCount = static_cast<uint16_t>((elementCount + elementsPerReg - 1) / elementsPerReg);
        for (uint16_t loopIdx = 0; loopIdx < loopCount; ++loopIdx) {
            const uint32_t offset = loopIdx * elementsPerReg;
            mask = AscendC::MicroAPI::UpdateMask<float>(remaining);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(iReg, itAddr + offset);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(jReg, jtAddr + offset);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(fReg, ftAddr + offset);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(oReg, otAddr + offset);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(ctPreReg, ctPreAddr + offset);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(dyReg, dyAddr + offset);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(dhNextReg, dhNextAddr + offset);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(dcNextReg, dcNextAddr + offset);
            AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(tanhReg, tanhAddr + offset);

            // dht = dy + dh_next; tmp = o * dht
            AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, dyReg, dhNextReg, mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, oReg, tmpReg, mask);

            // dct = (1 - tanh(c)^2) * tmp + dc_next
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dctReg, tanhReg, tanhReg, mask);
            AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dctReg, dctReg, -1.0f,
                                                                                             mask);
            AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dctReg, dctReg, 1.0f,
                                                                                             mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dctReg, dctReg, tmpReg, mask);
            AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dctReg, dctReg, dcNextReg, mask);

            // do = tmp * tanh(c) * o * (1 - o)
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dotReg, tmpReg, tanhReg, mask);
            AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, oReg, -1.0f, mask);
            AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, tmpReg, 1.0f,
                                                                                             mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dotReg, dotReg, tmpReg, mask);

            // dj = dct * i * (1 - j^2)
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(djtReg, jReg, jReg, mask);
            AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(djtReg, djtReg, -1.0f,
                                                                                             mask);
            AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(djtReg, djtReg, 1.0f,
                                                                                             mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(ditReg, dctReg, iReg, mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(djtReg, ditReg, djtReg, mask);

            // di = dct * i * j * (1 - i)
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(ditReg, ditReg, jReg, mask);
            AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, iReg, -1.0f, mask);
            AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, tmpReg, 1.0f,
                                                                                             mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(ditReg, ditReg, tmpReg, mask);

            // df = dct * c_prev * f * (1 - f); dc_prev = dct * f
            AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, fReg, -1.0f, mask);
            AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, tmpReg, 1.0f,
                                                                                             mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dftReg, tmpReg, fReg, mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dftReg, dftReg, dctReg, mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dftReg, dftReg, ctPreReg, mask);
            AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dcPrevReg, dctReg, fReg, mask);

            if (useSeqLength) {
                AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(seqReg, seqAddr + offset);
                AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(ditReg, ditReg, seqReg, mask);
                AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(djtReg, djtReg, seqReg, mask);
                AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dftReg, dftReg, seqReg, mask);
                AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dotReg, dotReg, seqReg, mask);
                AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dcPrevReg, dcPrevReg, seqReg,
                                                                                         mask);
                AscendC::MicroAPI::Muls<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(seqReg, seqReg, -1.0f,
                                                                                                 mask);
                AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(seqReg, seqReg, 1.0f,
                                                                                                 mask);
                AscendC::MicroAPI::Mul<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dcNextReg, dcNextReg, seqReg,
                                                                                         mask);
                AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(dcPrevReg, dcPrevReg,
                                                                                         dcNextReg, mask);
            }

            AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(ditAddr + offset, ditReg,
                                                                                              mask);
            AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(djtAddr + offset, djtReg,
                                                                                              mask);
            AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(dftAddr + offset, dftReg,
                                                                                              mask);
            AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(dotAddr + offset, dotReg,
                                                                                              mask);
            AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(dcPrevAddr + offset,
                                                                                              dcPrevReg, mask);
        }
    }
}

__aicore__ inline void ReduceRows(LocalTensor<float>& dataTensor, uint16_t rowCount, uint32_t rowStride,
                                  uint32_t columnCount)
{
    if (rowCount <= 1) {
        return;
    }
    __ubuf__ float* dataAddr = reinterpret_cast<__ubuf__ float*>(dataTensor.GetPhyAddr());
    __VEC_SCOPE__
    {
        RegTensor<float> sum0Reg;
        RegTensor<float> sum1Reg;
        RegTensor<float> sum2Reg;
        RegTensor<float> sum3Reg;
        RegTensor<float> valueReg;
        RegTensor<float> tmpReg;
        MaskReg mask;
        uint32_t remaining = columnCount;
        constexpr uint32_t elementsPerReg = AscendC::VECTOR_REG_WIDTH / sizeof(float);
        uint16_t loopCount = static_cast<uint16_t>((columnCount + elementsPerReg - 1) / elementsPerReg);
        for (uint16_t loopIdx = 0; loopIdx < loopCount; ++loopIdx) {
            const uint32_t offset = loopIdx * elementsPerReg;
            mask = AscendC::MicroAPI::UpdateMask<float>(remaining);
            AscendC::MicroAPI::Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(sum0Reg, 0.0f, mask);
            AscendC::MicroAPI::Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(sum1Reg, 0.0f, mask);
            AscendC::MicroAPI::Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(sum2Reg, 0.0f, mask);
            AscendC::MicroAPI::Duplicate<float, AscendC::MicroAPI::MaskMergeMode::ZEROING, float>(sum3Reg, 0.0f, mask);
            for (uint16_t rowIdx = 0; rowIdx < rowCount; rowIdx += 4) {
                AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                    valueReg, dataAddr + rowIdx * rowStride + offset);
                AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(sum0Reg, sum0Reg, valueReg,
                                                                                         mask);
                if (rowIdx + 1 < rowCount) {
                    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        valueReg, dataAddr + (rowIdx + 1) * rowStride + offset);
                    AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(sum1Reg, sum1Reg, valueReg,
                                                                                             mask);
                }
                if (rowIdx + 2 < rowCount) {
                    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        valueReg, dataAddr + (rowIdx + 2) * rowStride + offset);
                    AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(sum2Reg, sum2Reg, valueReg,
                                                                                             mask);
                }
                if (rowIdx + 3 < rowCount) {
                    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_NORM>(
                        valueReg, dataAddr + (rowIdx + 3) * rowStride + offset);
                    AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(sum3Reg, sum3Reg, valueReg,
                                                                                             mask);
                }
            }
            AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(sum0Reg, sum0Reg, sum1Reg, mask);
            AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(sum2Reg, sum2Reg, sum3Reg, mask);
            AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(tmpReg, sum0Reg, sum2Reg, mask);
            AscendC::MicroAPI::StoreAlign<float, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(dataAddr + offset, tmpReg,
                                                                                              mask);
        }
    }
}

} // namespace SingleLayerLstmGradRegBase

#endif // SINGLE_LAYER_LSTM_GRAD_REGBASE_H
