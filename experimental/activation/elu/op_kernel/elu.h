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
 * \file elu.h
 * \brief
 */
#ifndef __ELU_H__
#define __ELU_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "elu_tiling_data.h"
#include "elu_tiling_key.h"

namespace NsElu
{

    using namespace AscendC;

    constexpr int32_t BUFFER_NUM = 2;

    template <typename T>
    class Elu
    {
    public:
        __aicore__ inline Elu(){};

        __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const EluTilingData *tilingData);
        __aicore__ inline void Process();

    private:
        __aicore__ inline void CopyIn(int64_t progress);
        __aicore__ inline void CopyOut(int64_t progress);
        __aicore__ inline void Compute(int64_t progress);
        __aicore__ inline AscendC::LocalTensor<float> DeQueX();
        __aicore__ inline AscendC::LocalTensor<float> AllocateY();
        __aicore__ inline void EnQueY(AscendC::LocalTensor<float> &yLocal);
        __aicore__ inline void elu_compute(AscendC::LocalTensor<float> &y, AscendC::LocalTensor<float> &x, uint32_t length);

    private:
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
        AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueY;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> selMaskBuf;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> castXBuf, castYBuf;
        AscendC::GlobalTensor<T> xGm;
        AscendC::GlobalTensor<T> yGm;
        int64_t coreProcessDataNum;
        int64_t coreDataNum;
        int64_t tileNum;
        int64_t tailDataNum;
        int64_t processDataNum;
        float alpha, scale, inputScale;
        float scale_alpha;
    };

    template <typename T>
    __aicore__ inline void Elu<T>::Init(GM_ADDR x, GM_ADDR y, const EluTilingData *tilingData)
    {
        int64_t coreNum = AscendC::GetBlockIdx();
        int64_t globalBufferIndex = 0;
        this->coreProcessDataNum = tilingData->coreProcessDataNum;

        if (tilingData->tailBlockNum != 0)
        {
            if (coreNum < tilingData->tailBlockNum)
            {
                this->coreDataNum = tilingData->bigCoreDataNum;
                this->tileNum = tilingData->bigCoreTileNum;
                this->tailDataNum = tilingData->bigCoreTailDataNum;
                globalBufferIndex = tilingData->bigCoreDataNum * coreNum;
            }
            else
            {
                this->coreDataNum = tilingData->smallCoreDataNum;
                this->tileNum = tilingData->smallCoreTileNum;
                this->tailDataNum = tilingData->smallCoreTailDataNum;
                globalBufferIndex = tilingData->smallCoreDataNum * coreNum + (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * tilingData->tailBlockNum;
            }
        }
        else
        {
            this->coreDataNum = tilingData->smallCoreDataNum;
            this->tileNum = tilingData->smallCoreTileNum;
            this->tailDataNum = tilingData->smallCoreTailDataNum;
            globalBufferIndex = tilingData->smallCoreDataNum * coreNum;
        }

        xGm.SetGlobalBuffer((__gm__ T *)x + globalBufferIndex, this->coreDataNum);
        yGm.SetGlobalBuffer((__gm__ T *)y + globalBufferIndex, this->coreDataNum);

        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->coreProcessDataNum * sizeof(T));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->coreProcessDataNum * sizeof(T));

        pipe.InitBuffer(tmpBuf, this->coreProcessDataNum * sizeof(float));

        pipe.InitBuffer(selMaskBuf, this->coreProcessDataNum * sizeof(uint8_t));

        this->alpha = tilingData->alpha;
        this->scale = tilingData->scale;
        this->inputScale = tilingData->inputScale;
        this->scale_alpha = this->scale * this->alpha;

        if constexpr (!std::is_same_v<T, float>)
        {
            pipe.InitBuffer(castXBuf, this->coreProcessDataNum * sizeof(float));
            pipe.InitBuffer(castYBuf, this->coreProcessDataNum * sizeof(float));
        }
    }

    template <typename T>
    __aicore__ inline void Elu<T>::CopyIn(int64_t progress)
    {
        AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        AscendC::DataCopy(xLocal, xGm[progress * this->coreProcessDataNum], this->processDataNum);
        inQueueX.EnQue(xLocal);
    }

    template <typename T>
    __aicore__ inline void Elu<T>::CopyOut(int64_t progress)
    {
        AscendC::LocalTensor<T> yLocal = outQueueY.DeQue<T>();
        AscendC::DataCopy(yGm[progress * this->coreProcessDataNum], yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);
    }

    template <typename T>
    __aicore__ inline void Elu<T>::Compute(int64_t progress)
    {
        AscendC::LocalTensor<float> xLocal = DeQueX();
        AscendC::LocalTensor<float> yLocal = AllocateY();
        elu_compute(yLocal, xLocal,this->processDataNum);
        EnQueY(yLocal);
        if constexpr (std::is_same_v<T, float>) {
            inQueueX.FreeTensor(xLocal);
        }
    }
    template <typename T>
    __aicore__ inline AscendC::LocalTensor<float> Elu<T>::DeQueX() {
        if constexpr (std::is_same_v<T, float>) {
            AscendC::LocalTensor<float> xLocal = inQueueX.DeQue<float>();
            return xLocal;
        }else{
            AscendC::LocalTensor<float> xCast = castXBuf.Get<float>();
            AscendC::LocalTensor<T> x = inQueueX.DeQue<T>();
            AscendC::Cast(xCast, x, AscendC::RoundMode::CAST_NONE, this->processDataNum);
            inQueueX.FreeTensor(x);
            return xCast;
        }
    }
    template <typename T>
    __aicore__ inline AscendC::LocalTensor<float> Elu<T>::AllocateY()
    {
        if constexpr (std::is_same_v<T, float>)
        {
            AscendC::LocalTensor<float> yLocal = outQueueY.AllocTensor<float>();
            return yLocal;
        }
        else
        {
            AscendC::LocalTensor<float> yLocal = castYBuf.Get<float>();
            return yLocal;
        }
    }
    template <typename T>
    __aicore__ inline void Elu<T>::EnQueY(AscendC::LocalTensor<float> &yLocal)
    {
        if constexpr (std::is_same_v<T, float>)
        {
            outQueueY.EnQue(yLocal);
        }
        else
        {
            AscendC::LocalTensor<T> yCast = outQueueY.AllocTensor<T>();
            AscendC::Cast(yCast, yLocal, AscendC::RoundMode::CAST_RINT, this->processDataNum);
            outQueueY.EnQue(yCast);
        }
    }
    template <typename T>
    __aicore__ inline void Elu<T>::elu_compute(AscendC::LocalTensor<float> &y, AscendC::LocalTensor<float> &x, uint32_t length)
    {
        AscendC::LocalTensor<float> tmp = tmpBuf.Get<float>();
        AscendC::LocalTensor<uint8_t> selMask = selMaskBuf.Get<uint8_t>();
        
        AscendC::printf("opsnn elu.h\n\n");
        AscendC::printf("processDataNum: %d\n\n", this->processDataNum);
        AscendC::printf("alpha: %f  scale: %f   inputScale: %f\n\n", this->alpha, this->scale, this->inputScale);
        AscendC::printf("x: %f  %f %f %f\n\n", x.GetValue(0), x.GetValue(1), x.GetValue(2), x.GetValue(3));

        AscendC::CompareScalar(selMask, x, 0.0f, AscendC::CMPMODE::GE, length);
        AscendC::Muls(tmp, x, inputScale, length);
        AscendC::Exp(tmp, tmp, length);
        AscendC::Adds(tmp, tmp, -1.0f, length);
        AscendC::Muls(tmp, tmp, scale_alpha, length); // tmp: resNeg
        AscendC::Muls(x, x, scale, length);           // x: resPos
        AscendC::Select(y, selMask, x, tmp, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, length);
    }
    template <typename T>
    __aicore__ inline void Elu<T>::Process()
    {
        int32_t loopCount = this->tileNum;
        this->processDataNum = this->coreProcessDataNum;
        for (int32_t i = 0; i < loopCount - 1; i++)
        {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
        this->processDataNum = this->tailDataNum;
        CopyIn(loopCount - 1);
        Compute(loopCount - 1);
        CopyOut(loopCount - 1);
    }

} // namespace NsElu
#endif // ELU_H