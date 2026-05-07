/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#ifndef __IN_TRAINING_UPDATE_GRAD_H__
#define __IN_TRAINING_UPDATE_GRAD_H__

#include "kernel_operator.h"
#include <type_traits>

namespace NsINTrainingUpdateGrad {

template <typename T>
class KernelINTrainingUpdateGrad {
private:
    AscendC::TPipe pipe;

    AscendC::TQue<AscendC::TPosition::VECIN, 1> dyQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> xQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> rgOutQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> rbOutQueue;

    AscendC::TBuf<AscendC::TPosition::VECCALC> dyFloatBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xFloatBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> xNormBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> smBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sharedBuf;

    AscendC::GlobalTensor<T> dyGm;
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<float> varGm;
    AscendC::GlobalTensor<float> meanGm;
    AscendC::GlobalTensor<float> rgGm;
    AscendC::GlobalTensor<float> rbGm;

    uint32_t totalRows;
    uint32_t rowSize;
    uint32_t baseRows;
    uint32_t pivot;
    uint32_t tileSize;
    uint32_t innerLoops;
    uint32_t nUsed;

    uint32_t myRows;
    uint32_t myRowStart;
    uint32_t programId;
    uint32_t outBufCount;

public:
    __aicore__ inline KernelINTrainingUpdateGrad() {}

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR variance, GM_ADDR mean,
                                 GM_ADDR res_gamma, GM_ADDR res_beta,
                                 uint32_t totalRows, uint32_t rowSize,
                                 uint32_t baseRows, uint32_t pivot,
                                 uint32_t tileSize, uint32_t innerLoops,
                                 uint32_t nUsed)
    {
        this->totalRows  = totalRows;
        this->rowSize    = rowSize;
        this->baseRows   = baseRows;
        this->pivot      = pivot;
        this->tileSize   = tileSize;
        this->innerLoops = innerLoops;
        this->nUsed      = nUsed;
        this->programId  = AscendC::GetBlockIdx();

        this->myRows     = baseRows + (programId < pivot ? 1U : 0U);
        this->myRowStart = programId * baseRows + (programId < pivot ? programId : pivot);

        dyGm.SetGlobalBuffer((__gm__ T*)dy,    totalRows * rowSize);
        xGm.SetGlobalBuffer((__gm__ T*)x,      totalRows * rowSize);
        varGm.SetGlobalBuffer((__gm__ float*)variance, totalRows);
        meanGm.SetGlobalBuffer((__gm__ float*)mean,    totalRows);
        rgGm.SetGlobalBuffer((__gm__ float*)res_gamma, totalRows);
        rbGm.SetGlobalBuffer((__gm__ float*)res_beta,  totalRows);

        const uint32_t fBytes    = this->tileSize * sizeof(float);
        const uint32_t qInBytes  = this->tileSize * sizeof(T);

        uint32_t outCount = (this->myRows == 0) ? 8U
                            : ((this->myRows + 7U) / 8U) * 8U;
        this->outBufCount = outCount;
        uint32_t outBytes = outCount * sizeof(float);

        pipe.InitBuffer(dyQueue,      1, qInBytes);
        pipe.InitBuffer(xQueue,       1, qInBytes);
        pipe.InitBuffer(rgOutQueue,   1, outBytes);
        pipe.InitBuffer(rbOutQueue,   1, outBytes);
        pipe.InitBuffer(dyFloatBuf,   fBytes);
        pipe.InitBuffer(xFloatBuf,    fBytes);
        pipe.InitBuffer(xNormBuf,     fBytes);
        pipe.InitBuffer(smBuf,        fBytes);
        pipe.InitBuffer(sharedBuf,    fBytes);
    }

    __aicore__ inline void Process()
    {
        if (myRows == 0) { return; }

        AscendC::LocalTensor<float> rgOut = rgOutQueue.AllocTensor<float>();
        AscendC::LocalTensor<float> rbOut = rbOutQueue.AllocTensor<float>();
        AscendC::Duplicate(rgOut, 0.0f, outBufCount);
        AscendC::Duplicate(rbOut, 0.0f, outBufCount);

        for (uint32_t r = 0; r < myRows; ++r) {
            uint32_t globalRow = myRowStart + r;
            float variance = varGm.GetValue(globalRow);
            float mean     = meanGm.GetValue(globalRow);
            float inv_std  = 1.0f / AscendC::Sqrt(variance + 1e-6f);

            float rowGamma = 0.0f, cGamma = 0.0f;
            float rowBeta  = 0.0f, cBeta  = 0.0f;

            ProcessRow(globalRow, mean, inv_std, rowGamma, cGamma, rowBeta, cBeta);

            rgOut.SetValue(r, rowGamma);
            rbOut.SetValue(r, rowBeta);
        }

        rgOutQueue.EnQue(rgOut);
        rbOutQueue.EnQue(rbOut);
        AscendC::DataCopy(rgGm[myRowStart], rgOutQueue.DeQue<float>(), myRows);
        AscendC::DataCopy(rbGm[myRowStart], rbOutQueue.DeQue<float>(), myRows);
        rgOutQueue.FreeTensor(rgOut);
        rbOutQueue.FreeTensor(rbOut);
    }

private:
    __aicore__ inline void ProcessRow(uint32_t globalRow, float mean, float inv_std,
                                       float& rowGamma, float& cGamma,
                                       float& rowBeta, float& cBeta)
    {
        uint32_t rowOffset = globalRow * rowSize;

        for (uint32_t loop = 0; loop < innerLoops; ++loop) {
            uint32_t loopStart = loop * tileSize;
            uint32_t validCnt  = (loopStart + tileSize <= rowSize)
                                 ? tileSize
                                 : (rowSize - loopStart);

            AscendC::LocalTensor<T> dyLocal = dyQueue.AllocTensor<T>();
            AscendC::LocalTensor<T> xLocal  = xQueue.AllocTensor<T>();
            AscendC::DataCopyPad(dyLocal, dyGm[rowOffset + loopStart], validCnt, 0);
            AscendC::DataCopyPad(xLocal,  xGm[rowOffset + loopStart],  validCnt, 0);
            dyQueue.EnQue(dyLocal);
            xQueue.EnQue(xLocal);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>();

            dyLocal = dyQueue.DeQue<T>();
            xLocal  = xQueue.DeQue<T>();

            AscendC::LocalTensor<float> dyFloat = ToFloatView(dyLocal, dyFloatBuf, validCnt);
            AscendC::LocalTensor<float> xFloat  = ToFloatView(xLocal,  xFloatBuf,  validCnt);

            AscendC::LocalTensor<float> xNorm = xNormBuf.Get<float>();
            AscendC::Subs(xNorm, xFloat, mean, validCnt);
            AscendC::Muls(xNorm, xNorm, inv_std, validCnt);

            AscendC::LocalTensor<float> sm = smBuf.Get<float>();
            AscendC::Mul(sm, dyFloat, xNorm, validCnt);

            constexpr uint32_t CHUNK = 256;
            uint32_t nChunks = (validCnt + CHUNK - 1) / CHUNK;
            AscendC::LocalTensor<float> shared = sharedBuf.Get<float>();

            for (uint32_t c = 0; c < nChunks; ++c) {
                uint32_t cStart = c * CHUNK;
                uint32_t cCnt   = (cStart + CHUNK <= validCnt) ? CHUNK : (validCnt - cStart);

                float chunkGamma = AscendC::ReduceSum(sm[cStart], cCnt, shared);
                float chunkBeta  = AscendC::ReduceSum(dyFloat[cStart], cCnt, shared);

                {
                    float y = chunkGamma - cGamma;
                    float t = rowGamma + y;
                    cGamma   = (t - rowGamma) - y;
                    rowGamma = t;
                }
                {
                    float y = chunkBeta - cBeta;
                    float t = rowBeta + y;
                    cBeta   = (t - rowBeta) - y;
                    rowBeta = t;
                }
            }

            dyQueue.FreeTensor(dyLocal);
            xQueue.FreeTensor(xLocal);
        }
    }

    template <typename U>
    __aicore__ inline AscendC::LocalTensor<float> ToFloatView(
        AscendC::LocalTensor<U>& srcLocal,
        AscendC::TBuf<AscendC::TPosition::VECCALC>& scratchBuf,
        uint32_t cnt)
    {
        if constexpr (std::is_same<U, float>::value) {
            (void)scratchBuf; (void)cnt;
            return srcLocal;
        } else {
            AscendC::LocalTensor<float> dst = scratchBuf.Get<float>();
            AscendC::Cast(dst, srcLocal, AscendC::RoundMode::CAST_NONE, cnt);
            return dst;
        }
    }
};

}  // namespace NsINTrainingUpdateGrad

#endif  // __IN_TRAINING_UPDATE_GRAD_H__
