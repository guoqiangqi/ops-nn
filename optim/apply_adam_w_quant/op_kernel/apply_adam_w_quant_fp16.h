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
 * \file apply_adam_w_quant_fp16.h
 * \brief
 */
#ifndef APPLY_ADAM_W_QUANT_FP16_H_
#define APPLY_ADAM_W_QUANT_FP16_H_

#include "apply_adam_w_quant_base.h"

namespace ApplyAdamWQuantNS {
using namespace AscendC;

using namespace ApplyAdamWQuantNS;

template <typename T, typename U, typename T_VAR_GRAD>
class ApplyAdamWQuant16 {
public:
    __aicore__ inline ApplyAdamWQuant16(){};
    __aicore__ inline void Init(
        GM_ADDR var, GM_ADDR grad, GM_ADDR m, GM_ADDR v, GM_ADDR qmap_m, GM_ADDR qmap_v, GM_ADDR absmax_m,
        GM_ADDR absmax_v, GM_ADDR step, GM_ADDR var_ref, GM_ADDR m_ref, GM_ADDR v_ref, GM_ADDR absmax_m_ref,
        GM_ADDR absmax_v_ref, const ApplyAdamWQuantTilingData* tilingData)
    {
        this->blockIdx = AscendC::GetBlockIdx();
        ParseTilingData(tilingData);
        if (this->blockIdx < notLastCoreNum) {
            gmOffset = this->blockIdx * notLastPreCoreRowWork * blockSize * oneCoreDoBlockNumPerRow;
            absmaxOffset = this->blockIdx * notLastPreCoreRowWork * oneCoreDoBlockNumPerRow;
        } else {
            gmOffset =
                (notLastCoreNum * notLastPreCoreRowWork + (this->blockIdx - notLastCoreNum) * lastPreCoreRowWork) *
                blockSize * oneCoreDoBlockNumPerRow;
            absmaxOffset =
                (notLastCoreNum * notLastPreCoreRowWork + (this->blockIdx - notLastCoreNum) * lastPreCoreRowWork) *
                oneCoreDoBlockNumPerRow;
        }
        this->singleBlockNum = oneCoreDoBlockNumPerRow;
        this->singleSize = blockSize * oneCoreDoBlockNumPerRow;
        varGm.SetGlobalBuffer((__gm__ T_VAR_GRAD*)var + gmOffset);
        gradGm.SetGlobalBuffer((__gm__ T_VAR_GRAD*)grad + gmOffset);
        stateMGm.SetGlobalBuffer((__gm__ uint8_t*)m + gmOffset);
        stateVGm.SetGlobalBuffer((__gm__ uint8_t*)v + gmOffset);
        qMapMGm.SetGlobalBuffer((__gm__ T*)qmap_m);
        qMapVGm.SetGlobalBuffer((__gm__ T*)qmap_v);
        absMaxMGm.SetGlobalBuffer((__gm__ T*)absmax_m + absmaxOffset);
        absMaxVGm.SetGlobalBuffer((__gm__ T*)absmax_v + absmaxOffset);
        stepGm.SetGlobalBuffer((__gm__ U*)step, 1);
        varRefGm.SetGlobalBuffer((__gm__ T_VAR_GRAD*)var_ref + gmOffset);
        stateMRefGm.SetGlobalBuffer((__gm__ uint8_t*)m_ref + gmOffset);
        stateVRefGm.SetGlobalBuffer((__gm__ uint8_t*)v_ref + gmOffset);
        absMaxMRefGm.SetGlobalBuffer((__gm__ T*)absmax_m_ref + absmaxOffset);
        absMaxVRefGm.SetGlobalBuffer((__gm__ T*)absmax_v_ref + absmaxOffset);
        step_ = static_cast<float>(stepGm.GetValue(0));

        pipe.InitBuffer(varBuf, singleSize * sizeof(T_VAR_GRAD));
        pipe.InitBuffer(gradBuf, singleSize * sizeof(T_VAR_GRAD));
        pipe.InitBuffer(varFp32Buf, singleSize * sizeof(T));
        pipe.InitBuffer(gradFp32Buf, singleSize * sizeof(T));
        pipe.InitBuffer(stateMBuf, singleSize * sizeof(T));
        pipe.InitBuffer(stateVBuf, singleSize * sizeof(T));
        pipe.InitBuffer(qMapMBuf, Q_MAP_SIZE * sizeof(T));
        pipe.InitBuffer(qMapVBuf, Q_MAP_SIZE * sizeof(T));
        pipe.InitBuffer(absMaxMBuf, oneCoreDoBlockNumPerRow * sizeof(T));
        pipe.InitBuffer(absMaxVBuf, oneCoreDoBlockNumPerRow * sizeof(T));
        pipe.InitBuffer(calcBuf, CALC_BUF_NUM * singleSize * sizeof(float));

        this->qMapM = qMapMBuf.Get<T>();
        this->qMapV = qMapVBuf.Get<T>();
        this->stateM = stateMBuf.Get<uint8_t>();
        this->stateV = stateVBuf.Get<uint8_t>();
        this->absMaxM = absMaxMBuf.Get<T>();
        this->absMaxV = absMaxVBuf.Get<T>();
        this->var = varBuf.Get<T_VAR_GRAD>();
        this->grad = gradBuf.Get<T_VAR_GRAD>();
        this->varFp32 = varFp32Buf.Get<T>();
        this->gradFp32 = gradFp32Buf.Get<T>();

        step_ += 1;
        uint32_t count = AscendC::ONE_BLK_SIZE / sizeof(float);
        AscendC::LocalTensor<float> stepTensor = calcBuf.GetWithOffset<float>(count, 0);
        AscendC::LocalTensor<float> resTensor = calcBuf.GetWithOffset<float>(count, AscendC::ONE_BLK_SIZE);
        AscendC::Duplicate<float>(stepTensor, step_, AscendC::ONE_BLK_SIZE / sizeof(float));
        AscendC::PipeBarrier<PIPE_V>();

        float correction1 = 1 - PowS(resTensor, beta1, stepTensor);
        this->correction2 = sqrt(1 - PowS(resTensor, beta2, stepTensor));
        this->stepSize = -lr * this->correction2 / correction1;
    }

    __aicore__ inline void Process()
    {
        DataCopyIn<T>(qMapM, qMapMGm, Q_MAP_SIZE);
        DataCopyIn<T>(qMapV, qMapVGm, Q_MAP_SIZE);

        int64_t perCoreRowWork = lastPreCoreRowWork;
        if (this->blockIdx < notLastCoreNum) {
            perCoreRowWork += 1;
        }
        uint64_t blockOffset = 0;
        uint64_t absMaxBlockOffset = 0;
        for (int64_t n = 0; n < perCoreRowWork; n++) {
            DataCopyIn<uint8_t>(stateM, stateMGm[blockOffset], singleSize);
            DataCopyIn<uint8_t>(stateV, stateVGm[blockOffset], singleSize);

            DataCopyIn<T>(absMaxM, absMaxMGm[absMaxBlockOffset], oneCoreDoBlockNumPerRow);
            DataCopyIn<T>(absMaxV, absMaxVGm[absMaxBlockOffset], oneCoreDoBlockNumPerRow);

            PipeSync<AscendC::HardEvent::MTE2_V>();

            DeQuant(stateM, qMapM, absMaxM, calcBuf, singleBlockNum);
            DeQuant(stateV, qMapV, absMaxV, calcBuf, singleBlockNum);
            DataCopyIn<T_VAR_GRAD>(var, varGm[blockOffset], singleSize);
            DataCopyIn<T_VAR_GRAD>(grad, gradGm[blockOffset], singleSize);
            PipeSync<AscendC::HardEvent::MTE2_V>();
            CastF16ToFp32<T, T_VAR_GRAD>(varFp32, var, singleSize);
            CastF16ToFp32<T, T_VAR_GRAD>(gradFp32, grad, singleSize);
            AscendC::PipeBarrier<PIPE_V>();
            UpdateStateAndParam(
                stateM.template ReinterpretCast<T>(), stateV.template ReinterpretCast<T>(), gradFp32, varFp32, calcBuf,
                singleBlockNum);
            AscendC::PipeBarrier<PIPE_V>();
            CastFp32ToF16<T_VAR_GRAD, T>(var, varFp32, singleSize);
            PipeSync<AscendC::HardEvent::V_MTE3>();
            DataCopyOut<T_VAR_GRAD>(varRefGm[blockOffset], var, singleSize);
            QuantM(stateM.template ReinterpretCast<T>(), qMapM, stateM, absMaxM, calcBuf, singleBlockNum);
            QuantV(stateV.template ReinterpretCast<T>(), qMapV, stateV, absMaxV, calcBuf, singleBlockNum);
            PipeSync<AscendC::HardEvent::V_MTE3>();

            DataCopyOut<T>(absMaxMRefGm[absMaxBlockOffset], absMaxM, singleBlockNum);
            DataCopyOut<T>(absMaxVRefGm[absMaxBlockOffset], absMaxV, singleBlockNum);

            DataCopyOut<uint8_t>(stateMRefGm[blockOffset], stateM, singleSize);
            DataCopyOut<uint8_t>(stateVRefGm[blockOffset], stateV, singleSize);

            PipeSync<AscendC::HardEvent::MTE3_MTE2>();
            blockOffset += singleSize;
            absMaxBlockOffset += singleBlockNum;
        }
    }

private:
    __aicore__ inline void ParseTilingData(const ApplyAdamWQuantTilingData* tilingData)
    {
        lastPreCoreRowWork = tilingData->last_pre_core_row_work;
        notLastCoreNum = tilingData->not_last_core_num;
        notLastPreCoreRowWork = tilingData->not_last_pre_core_row_work;
        oneCoreDoBlockNumPerRow = tilingData->one_core_do_block_num_per_row;

        lr = tilingData->lr;
        beta1 = tilingData->beta1;
        beta2 = tilingData->beta2;
        weightDecay = tilingData->weight_decay;
        eps = tilingData->eps;
        gnormScale = tilingData->gnorm_scale;
        blockSize = tilingData->block_size;
    }

    __aicore__ inline void Normlize(
        const AscendC::LocalTensor<T>& state, const AscendC::LocalTensor<T>& absMax, AscendC::TBuf<>& calcBuf,
        int32_t singleBlockNum)
    {
        AscendC::LocalTensor<T> absState = calcBuf.GetWithOffset<T>(singleSize, 0);
        AscendC::LocalTensor<T> absMaxTmp = calcBuf.GetWithOffset<T>(singleSize, singleSize * sizeof(T));
        AscendC::LocalTensor<T> absMaxBrcb = calcBuf.GetWithOffset<T>(singleSize, 2 * singleSize * sizeof(T));

        AscendC::Abs<T>(absState, state, singleSize);
        AscendC::PipeBarrier<PIPE_V>();

        uint32_t mask = AscendC::ONE_REPEAT_BYTE_SIZE / sizeof(T);
        uint32_t repeat = singleSize / mask;
        AscendC::BlockReduceMax<T>(absMaxTmp, absState, repeat, mask, 1, 1, STRIDE_8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceMax<T>(
            absMax, absMaxTmp, blockSize / (AscendC::ONE_BLK_SIZE / sizeof(T)), singleBlockNum, 1, 1, PER_4NUM_ONEMAX,
            AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();

        uint32_t srcShape[2] = {static_cast<uint32_t>(singleBlockNum), 1};
        uint32_t dstShape[2] = {static_cast<uint32_t>(singleBlockNum), blockSize};
        AscendC::Broadcast<T, BROADCAST_DIM2, BROADCAST_AXIS1>(absMaxBrcb, absMax, dstShape, srcShape);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Div<T>(state, state, absMaxBrcb, singleSize);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void QuantM(
        const AscendC::LocalTensor<T>& state, const AscendC::LocalTensor<T>& qMap,
        AscendC::LocalTensor<uint8_t>& qState, const AscendC::LocalTensor<T>& absMax, AscendC::TBuf<>& calcBuf,
        int32_t singleBlockNum)
    {
        Normlize(state, absMax, calcBuf, singleBlockNum);

        BinarySearch(state, qMap, qState, calcBuf, singleBlockNum);

        CheckSign(state, qMap, qState, calcBuf, singleBlockNum);
    }

    __aicore__ inline void QuantV(
        const AscendC::LocalTensor<T>& state, const AscendC::LocalTensor<T>& qMap,
        AscendC::LocalTensor<uint8_t>& qState, const AscendC::LocalTensor<T>& absMax, AscendC::TBuf<>& calcBuf,
        int32_t singleBlockNum)
    {
        Normlize(state, absMax, calcBuf, singleBlockNum);

        BinarySearch(state, qMap, qState, calcBuf, singleBlockNum);
    }

private:
    TPipe pipe;

    AscendC::TBuf<AscendC::QuePosition::VECCALC> varBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> gradBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> varFp32Buf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> gradFp32Buf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> stateMBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> stateVBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> qMapMBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> qMapVBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> absMaxMBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> absMaxVBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> calcBuf;

    AscendC::GlobalTensor<T_VAR_GRAD> varGm;
    AscendC::GlobalTensor<T_VAR_GRAD> varRefGm;
    AscendC::GlobalTensor<T_VAR_GRAD> gradGm;
    AscendC::GlobalTensor<uint8_t> stateMGm;
    AscendC::GlobalTensor<uint8_t> stateMRefGm;
    AscendC::GlobalTensor<uint8_t> stateVGm;
    AscendC::GlobalTensor<uint8_t> stateVRefGm;
    AscendC::GlobalTensor<T> qMapMGm;

    AscendC::GlobalTensor<T> qMapVGm;
    AscendC::GlobalTensor<T> absMaxMGm;
    AscendC::GlobalTensor<T> absMaxMRefGm;
    AscendC::GlobalTensor<T> absMaxVGm;
    AscendC::GlobalTensor<T> absMaxVRefGm;
    AscendC::GlobalTensor<U> stepGm;

    AscendC::LocalTensor<T> qMapM;
    AscendC::LocalTensor<T> qMapV;
    AscendC::LocalTensor<uint8_t> stateM;
    AscendC::LocalTensor<uint8_t> stateV;
    AscendC::LocalTensor<T> absMaxM;
    AscendC::LocalTensor<T> absMaxV;
    AscendC::LocalTensor<T_VAR_GRAD> var;
    AscendC::LocalTensor<T_VAR_GRAD> grad;
    AscendC::LocalTensor<T> varFp32;
    AscendC::LocalTensor<T> gradFp32;

    

    uint64_t lastPreCoreRowWork = 0;
    uint64_t notLastCoreNum = 0;
    
    int32_t blockIdx;
    float step_ = 0;
    float stepSize;
    float correction2;
    uint64_t notLastPreCoreRowWork = 0;
    int64_t oneCoreDoBlockNumPerRow = 0;
    int32_t singleBlockNum;
    int32_t singleSize;
    float lr;
    float weightDecay;
    float eps;
    float beta1;
    float beta2;
    float gnormScale;
    uint64_t gmOffset = 0;
    uint64_t absmaxOffset = 0;
    uint32_t blockSize;    
};
} // namespace ApplyAdamWQuantNS
#endif // APPLY_ADAM_W_QUANT_FP16_H_