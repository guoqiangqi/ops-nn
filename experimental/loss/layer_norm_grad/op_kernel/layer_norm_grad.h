/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_grad.h
 * \brief LayerNormGrad算子Kernel实现（支持float/float16/bfloat16）
 *
 * 层归一化反向传播数学公式:
 *   x_hat[i] = (x[i] - mean[i]) * rstd[i]
 *   dxhat[i] = dy[i] * gamma
 *   ds[i]    = sum(dxhat[i] * x_hat[i])
 *   db[i]    = sum(dxhat[i])
 *   dx[i]    = rstd[i] * (dxhat[i] - (db[i] + ds[i]*x_hat[i]) / D)
 *   dgamma   = sum(dy * x_hat, axis=0)
 *   dbeta    = sum(dy, axis=0)
 *
 * 支持两种模式:
 *   1. 整行模式：UB容纳完整一行时使用，成本模型优化多核行分片
 *   2. 列分块模式(ProcessLargeD)：D过大无法容纳整行时使用
 * 多核时通过workspace跨核归约dgamma/dbeta
 *
 * 半精度类型(half/bf16)使用Cast中间类型进行计算
 */
#ifndef LAYER_NORM_GRAD_H
#define LAYER_NORM_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "layer_norm_grad_tiling_data.h"
#include "layer_norm_grad_tiling_key.h"

namespace NsLayerNormGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

// Hardware event同步辅助函数
__aicore__ inline void WaitVectorScalarSync()
{
    int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(eventId);
}

__aicore__ inline void WaitVectorToMte3Sync()
{
    int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);
}

__aicore__ inline void WaitVectorToMte2Sync()
{
    int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventId);
}

__aicore__ inline void WaitMte2ToVectorSync()
{
    int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
}

__aicore__ inline void WaitMte3ToVectorSync()
{
    int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventId);
}

__aicore__ inline void WaitMte3ToMte2Sync()
{
    int32_t eventId = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventId);
}

template <typename T>
__aicore__ inline float ToFloatValue(const T &value)
{
    if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
        return AscendC::ToFloat(value);
    } else {
        return static_cast<float>(value);
    }
}

// 根据类型选择RoundMode：half用CAST_NONE，bf16用CAST_RINT
template <typename T>
constexpr RoundMode GetCastOutMode()
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        return RoundMode::CAST_RINT;
    } else {
        return RoundMode::CAST_NONE;
    }
}

template<typename T>
class LayerNormGrad {
public:
    __aicore__ inline LayerNormGrad() {}

    __aicore__ inline void Init(
        GM_ADDR dy, GM_ADDR x, GM_ADDR gamma,
        GM_ADDR mean, GM_ADDR rstd,
        GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
        GM_ADDR workspace,
        const LayerNormGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // 整行模式
    __aicore__ inline void CopyIn(uint64_t rowIdx);
    __aicore__ inline void Compute(uint64_t rowIdx);
    __aicore__ inline void CopyOut(uint64_t rowIdx);

    // 列分块模式
    __aicore__ inline void ProcessLargeD();
    __aicore__ inline uint64_t GetTileColStart(uint64_t tileIdx);
    __aicore__ inline uint32_t GetTileColCount(uint64_t tileIdx);
    __aicore__ inline uint32_t GetTileAlignedColCount(uint32_t colCount);
    __aicore__ inline void LoadGammaTile(uint64_t colStart, uint32_t colCount, uint32_t tileAlignedCount);
    __aicore__ inline void CopyInTile(uint64_t rowIdx, uint64_t colStart, uint32_t colCount, uint32_t tileAlignedCount);
    __aicore__ inline void AccumulateRowScalars(uint64_t localRow, uint64_t rowIdx, uint32_t tileAlignedCount);
    __aicore__ inline void ComputeDxAndTileGrad(uint64_t localRow, uint64_t rowIdx, uint32_t tileAlignedCount);
    __aicore__ inline void CopyOutTile(uint64_t rowIdx, uint64_t colStart, uint32_t colCount);
    __aicore__ inline void FlushTileAccumsToWorkspace(uint64_t tileIdx, uint32_t tileAlignedCount);
    __aicore__ inline void WriteTileAccumsToOutput(uint64_t colStart, uint32_t colCount);
    __aicore__ inline void ReduceWorkspaceTilesAndWrite();

private:
    TPipe pipe;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueDy;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueDx;
    TQue<QuePosition::VECOUT, 2> outQueueDxLarge;

    TBuf<TPosition::VECCALC> gammaBuf;
    TBuf<TPosition::VECCALC> dgammaBuf;
    TBuf<TPosition::VECCALC> dbetaBuf;
    TBuf<TPosition::VECCALC> xhatBuf;
    TBuf<TPosition::VECCALC> dxhatBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> reduceBuf;
    TBuf<TPosition::VECCALC> rowDsBuf;
    TBuf<TPosition::VECCALC> rowDbBuf;

    GlobalTensor<T> dyGm;
    GlobalTensor<T> xGm;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> meanGm;
    GlobalTensor<T> rstdGm;
    GlobalTensor<T> dxGm;
    GlobalTensor<T> dgammaGm;
    GlobalTensor<T> dbetaGm;
    GlobalTensor<float> workspaceGm;
    GlobalTensor<float> dgammaGmF;
    GlobalTensor<float> dbetaGmF;

    uint64_t N;
    uint64_t D;
    uint64_t DPadded;
    uint32_t bufferNum;
    uint64_t wsOffset;
    uint64_t startRow;
    uint64_t coreRows;
    uint64_t usedCoreNum;
    uint32_t colSplitMode;
    uint64_t tileCols;
    uint64_t tileColsAligned;
    uint64_t numColTiles;
    uint64_t workspaceTileStride;
    uint64_t maxCoreRows;
    bool     multiCore;
    float    invD;
};

template<typename T>
__aicore__ inline void LayerNormGrad<T>::Init(
    GM_ADDR dy, GM_ADDR x, GM_ADDR gamma,
    GM_ADDR mean, GM_ADDR rstd,
    GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
    GM_ADDR workspace,
    const LayerNormGradTilingData* tilingData)
{
    this->N = tilingData->N;
    this->D = tilingData->D;
    this->DPadded = tilingData->DPadded;
    this->bufferNum = tilingData->bufferNum;
    this->colSplitMode = tilingData->colSplitMode;
    this->tileCols = tilingData->tileCols;
    this->tileColsAligned = tilingData->tileColsAligned;
    this->numColTiles = tilingData->numColTiles;
    this->workspaceTileStride = tilingData->workspaceTileStride;
    this->maxCoreRows = tilingData->maxCoreRows;
    this->usedCoreNum = tilingData->usedCoreNum;
    this->invD = 1.0f / static_cast<float>(static_cast<int32_t>(this->D));

    uint64_t coreIdx = static_cast<uint64_t>(AscendC::GetBlockIdx());
    this->multiCore = (tilingData->usedCoreNum > 1);

    if (!this->multiCore) {
        this->startRow = 0;
        this->coreRows = this->N;
    } else if (coreIdx < tilingData->tailCoreRows) {
        this->coreRows = tilingData->rowsPerCore + 1;
        this->startRow = coreIdx * (tilingData->rowsPerCore + 1);
    } else {
        this->coreRows = tilingData->rowsPerCore;
        this->startRow = tilingData->tailCoreRows * (tilingData->rowsPerCore + 1) +
                         (coreIdx - tilingData->tailCoreRows) * tilingData->rowsPerCore;
    }

    dyGm    .SetGlobalBuffer((__gm__ T*)dy,     this->N * this->D);
    xGm     .SetGlobalBuffer((__gm__ T*)x,      this->N * this->D);
    dxGm    .SetGlobalBuffer((__gm__ T*)dx,     this->N * this->D);
    gammaGm .SetGlobalBuffer((__gm__ T*)gamma,  this->D);
    meanGm  .SetGlobalBuffer((__gm__ T*)mean,   this->N);
    rstdGm  .SetGlobalBuffer((__gm__ T*)rstd,   this->N);
    dgammaGm.SetGlobalBuffer((__gm__ T*)dgamma, this->D);
    dbetaGm .SetGlobalBuffer((__gm__ T*)dbeta,  this->D);

    const uint64_t alignElems64B = 64u / sizeof(T);
    this->wsOffset = ((this->DPadded + alignElems64B - 1u) / alignElems64B) * alignElems64B;

    if (this->multiCore) {
        GM_ADDR userWorkspace = AscendC::GetUserWorkspace(workspace);
        if (this->colSplitMode) {
            workspaceGm.SetGlobalBuffer((__gm__ float*)userWorkspace,
                                        this->usedCoreNum * this->numColTiles *
                                        2 * this->workspaceTileStride);
        } else {
            workspaceGm.SetGlobalBuffer((__gm__ float*)userWorkspace, 2 * this->usedCoreNum * this->wsOffset);
            dgammaGmF.SetGlobalBuffer((__gm__ float*)dgamma, this->D);
            dbetaGmF.SetGlobalBuffer((__gm__ float*)dbeta,   this->D);
        }
    }

    // 根据是否半精度决定缓冲区数据类型
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using CalcType = typename std::conditional<isHalfType, float, T>::type;
    constexpr uint32_t calcSize = sizeof(CalcType);

    if (this->colSplitMode) {
        const uint32_t tileElems = static_cast<uint32_t>(this->tileColsAligned);
        pipe.InitBuffer(inQueueDy,  BUFFER_NUM, tileElems * sizeof(T));
        pipe.InitBuffer(inQueueX,   BUFFER_NUM, tileElems * sizeof(T));
        pipe.InitBuffer(outQueueDxLarge, 2, tileElems * sizeof(T));

        pipe.InitBuffer(gammaBuf,  tileElems * calcSize);
        pipe.InitBuffer(dgammaBuf, tileElems * calcSize);
        pipe.InitBuffer(dbetaBuf,  tileElems * calcSize);
        pipe.InitBuffer(xhatBuf,   tileElems * calcSize);
        pipe.InitBuffer(dxhatBuf,  tileElems * calcSize);
        pipe.InitBuffer(tmpBuf,    tileElems * calcSize);
        pipe.InitBuffer(rowDsBuf,  static_cast<uint32_t>(this->maxCoreRows * sizeof(float)));
        pipe.InitBuffer(rowDbBuf,  static_cast<uint32_t>(this->maxCoreRows * sizeof(float)));

        const uint64_t elemPerRepeat = 256u / calcSize;
        const uint64_t elemPerBlock  = 32u  / calcSize;
        const uint64_t firstRepeats  = (this->tileColsAligned + elemPerRepeat - 1u) / elemPerRepeat;
        const uint64_t alignedRepeats = ((firstRepeats + elemPerBlock - 1u) / elemPerBlock) * elemPerBlock;
        const uint64_t reduceElems = alignedRepeats * elemPerBlock;
        pipe.InitBuffer(reduceBuf, static_cast<uint32_t>(reduceElems * calcSize));
        return;
    }

    pipe.InitBuffer(inQueueDy,  BUFFER_NUM, this->DPadded * sizeof(T));
    pipe.InitBuffer(inQueueX,   BUFFER_NUM, this->DPadded * sizeof(T));
    pipe.InitBuffer(outQueueDx, BUFFER_NUM, this->DPadded * sizeof(T));

    pipe.InitBuffer(gammaBuf,  this->DPadded * calcSize);
    pipe.InitBuffer(dgammaBuf, this->wsOffset * calcSize);
    pipe.InitBuffer(dbetaBuf,  this->wsOffset * calcSize);
    pipe.InitBuffer(xhatBuf,   this->DPadded * calcSize);
    pipe.InitBuffer(dxhatBuf,  this->DPadded * calcSize);
    pipe.InitBuffer(tmpBuf,    this->wsOffset * calcSize);

    const uint64_t elemPerRepeat = 256u / calcSize;
    const uint64_t elemPerBlock  = 32u  / calcSize;
    const uint64_t firstRepeats  = (this->DPadded + elemPerRepeat - 1u) / elemPerRepeat;
    const uint64_t alignedRepeats = ((firstRepeats + elemPerBlock - 1u) / elemPerBlock) * elemPerBlock;
    const uint64_t reduceElems = alignedRepeats * elemPerBlock;
    pipe.InitBuffer(reduceBuf, static_cast<uint32_t>(reduceElems * calcSize));

    // 加载gamma（整行模式，Init时一次性加载）
    LocalTensor<T> gammaLoad = inQueueDy.AllocTensor<T>();
    {
        uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(T));
        uint32_t padElems  = static_cast<uint32_t>(this->DPadded - this->D);
        DataCopyExtParams copyParams{1, dataBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};
        DataCopyPad(gammaLoad, gammaGm[0], copyParams, padParams);
    }
    inQueueDy.EnQue(gammaLoad);
    gammaLoad = inQueueDy.DeQue<T>();

    if constexpr (isHalfType) {
        Cast(gammaBuf.Get<float>(), gammaLoad, RoundMode::CAST_NONE, this->DPadded);
        PipeBarrier<PIPE_V>();
    } else {
        LocalTensor<T> gammaLocal = gammaBuf.Get<T>();
        for (uint32_t j = 0; j < static_cast<uint32_t>(this->DPadded); j++) {
            gammaLocal.SetValue(j, gammaLoad.GetValue(j));
        }
    }
    inQueueDy.FreeTensor(gammaLoad);

    if constexpr (isHalfType) {
        Duplicate(dgammaBuf.Get<float>(), 0.0f, this->wsOffset);
        Duplicate(dbetaBuf.Get<float>(),  0.0f, this->wsOffset);
    } else {
        Duplicate(dgammaBuf.Get<T>(), static_cast<T>(0), this->wsOffset);
        Duplicate(dbetaBuf.Get<T>(),  static_cast<T>(0), this->wsOffset);
    }
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::Process()
{
    if (this->colSplitMode) {
        ProcessLargeD();
        return;
    }

    for (uint64_t i = 0; i < this->coreRows; ++i) {
        CopyIn(this->startRow + i);
        Compute(this->startRow + i);
        CopyOut(this->startRow + i);
    }

    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using CalcType = typename std::conditional<isHalfType, float, T>::type;

    if (this->multiCore) {
        LocalTensor<CalcType> dgammaLocal = dgammaBuf.Get<CalcType>();
        LocalTensor<CalcType> dbetaLocal  = dbetaBuf.Get<CalcType>();
        LocalTensor<CalcType> reduceLocal = tmpBuf.Get<CalcType>();
        uint64_t coreIdx = static_cast<uint64_t>(AscendC::GetBlockIdx());
        PipeBarrier<PIPE_V>();
        WaitVectorToMte3Sync();
        uint64_t workspaceBase = coreIdx * 2 * this->wsOffset;
        DataCopy(workspaceGm[workspaceBase], dgammaLocal, this->wsOffset);
        DataCopy(workspaceGm[workspaceBase + this->wsOffset], dbetaLocal, this->wsOffset);
        PipeBarrier<PIPE_MTE3>();
        SyncAll();

        if (coreIdx == 0) {
            Duplicate(dgammaLocal, (CalcType)0, this->wsOffset);
            Duplicate(dbetaLocal,  (CalcType)0, this->wsOffset);
            for (uint64_t c = 0; c < this->usedCoreNum; ++c) {
                uint64_t sliceBase = c * 2 * this->wsOffset;
                DataCopy(reduceLocal, workspaceGm[sliceBase], this->wsOffset);
                PipeBarrier<PIPE_MTE2>();
                WaitMte2ToVectorSync();
                Add(dgammaLocal, dgammaLocal, reduceLocal, this->wsOffset);
                DataCopy(reduceLocal, workspaceGm[sliceBase + this->wsOffset], this->wsOffset);
                PipeBarrier<PIPE_MTE2>();
                WaitMte2ToVectorSync();
                Add(dbetaLocal, dbetaLocal, reduceLocal, this->wsOffset);
            }
            PipeBarrier<PIPE_V>();
            WaitVectorToMte3Sync();
            if constexpr (isHalfType) {
                LocalTensor<T> outLocal = outQueueDx.AllocTensor<T>();
                constexpr RoundMode castMode = GetCastOutMode<T>();
                Cast(outLocal, dgammaLocal, castMode, this->DPadded);
                PipeBarrier<PIPE_V>();
                outQueueDx.EnQue(outLocal);
                outLocal = outQueueDx.DeQue<T>();
                {
                    uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(float));
                    DataCopyExtParams writeParams{1, dataBytes, 0, 0, 0};
                    DataCopyPad(dgammaGmF[0], outLocal, writeParams);
                }
                outQueueDx.FreeTensor(outLocal);

                outLocal = outQueueDx.AllocTensor<T>();
                Cast(outLocal, dbetaLocal, castMode, this->DPadded);
                PipeBarrier<PIPE_V>();
                outQueueDx.EnQue(outLocal);
                outLocal = outQueueDx.DeQue<T>();
                {
                    uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(float));
                    DataCopyExtParams writeParams{1, dataBytes, 0, 0, 0};
                    DataCopyPad(dbetaGmF[0], outLocal, writeParams);
                }
                outQueueDx.FreeTensor(outLocal);
            } else {
                uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(float));
                DataCopyExtParams writeParams{1, dataBytes, 0, 0, 0};
                DataCopyPad(dgammaGmF[0], dgammaLocal, writeParams);
                DataCopyPad(dbetaGmF[0],  dbetaLocal,  writeParams);
            }
        }
    } else {
        PipeBarrier<PIPE_V>();
        WaitVectorToMte3Sync();
        if constexpr (isHalfType) {
            constexpr RoundMode castMode = GetCastOutMode<T>();
            LocalTensor<T> outLocal = outQueueDx.AllocTensor<T>();
            Cast(outLocal, dgammaBuf.Get<float>(), castMode, this->DPadded);
            PipeBarrier<PIPE_V>();
            outQueueDx.EnQue(outLocal);
            outLocal = outQueueDx.DeQue<T>();
            {
                uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(T));
                DataCopyExtParams writeParams{1, dataBytes, 0, 0, 0};
                DataCopyPad(dgammaGm[0], outLocal, writeParams);
            }
            outQueueDx.FreeTensor(outLocal);

            outLocal = outQueueDx.AllocTensor<T>();
            Cast(outLocal, dbetaBuf.Get<float>(), castMode, this->DPadded);
            PipeBarrier<PIPE_V>();
            outQueueDx.EnQue(outLocal);
            outLocal = outQueueDx.DeQue<T>();
            {
                uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(T));
                DataCopyExtParams writeParams{1, dataBytes, 0, 0, 0};
                DataCopyPad(dbetaGm[0], outLocal, writeParams);
            }
            outQueueDx.FreeTensor(outLocal);
        } else {
            uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(T));
            DataCopyExtParams writeParams{1, dataBytes, 0, 0, 0};
            DataCopyPad(dgammaGm[0], dgammaBuf.Get<T>(), writeParams);
            DataCopyPad(dbetaGm[0],  dbetaBuf.Get<T>(),  writeParams);
        }
    }
}

// ============================================================
// 整行模式：CopyIn / Compute / CopyOut
// ============================================================

template<typename T>
__aicore__ inline void LayerNormGrad<T>::CopyIn(uint64_t rowIdx)
{
    uint64_t offset = rowIdx * this->D;

    LocalTensor<T> dyLocal = inQueueDy.AllocTensor<T>();
    LocalTensor<T> xLocal  = inQueueX.AllocTensor<T>();
    {
        uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(T));
        uint32_t padElems  = static_cast<uint32_t>(this->DPadded - this->D);
        DataCopyExtParams copyParams{1, dataBytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};
        DataCopyPad(dyLocal, dyGm[offset], copyParams, padParams);
        DataCopyPad(xLocal,  xGm[offset],  copyParams, padParams);
    }
    inQueueDy.EnQue(dyLocal);
    inQueueX.EnQue(xLocal);
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::Compute(uint64_t rowIdx)
{
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using CalcType = typename std::conditional<isHalfType, float, T>::type;

    LocalTensor<T> dyLocal = inQueueDy.DeQue<T>();
    LocalTensor<T> xLocal  = inQueueX.DeQue<T>();

    float meanVal = ToFloatValue(meanGm.GetValue(rowIdx));
    float rstdVal = ToFloatValue(rstdGm.GetValue(rowIdx));

    if constexpr (isHalfType) {
        // 半精度路径：Cast到float计算
        constexpr RoundMode castMode = GetCastOutMode<T>();
        LocalTensor<float> gammaLocal  = gammaBuf.Get<float>();
        LocalTensor<float> dgammaLocal = dgammaBuf.Get<float>();
        LocalTensor<float> dbetaLocal  = dbetaBuf.Get<float>();
        LocalTensor<float> xhatLocal   = xhatBuf.Get<float>();
        LocalTensor<float> dxhatLocal  = dxhatBuf.Get<float>();
        LocalTensor<float> tmpLocal    = tmpBuf.Get<float>();

        Cast(xhatLocal, xLocal, RoundMode::CAST_NONE, this->DPadded);
        Cast(dxhatLocal, dyLocal, RoundMode::CAST_NONE, this->DPadded);
        PipeBarrier<PIPE_V>();

        Adds(xhatLocal, xhatLocal, -meanVal, this->DPadded);
        Muls(xhatLocal, xhatLocal, rstdVal, this->DPadded);

        Add(dbetaLocal, dbetaLocal, dxhatLocal, this->DPadded);
        Mul(tmpLocal, dxhatLocal, xhatLocal, this->DPadded);
        Add(dgammaLocal, dgammaLocal, tmpLocal, this->DPadded);
        Mul(dxhatLocal, dxhatLocal, gammaLocal, this->DPadded);

        LocalTensor<float> reduceLocal = reduceBuf.Get<float>();
        Mul(tmpLocal, dxhatLocal, xhatLocal, this->DPadded);
        ReduceSum<float>(reduceLocal, tmpLocal, reduceLocal, static_cast<int32_t>(this->DPadded));
        WaitVectorScalarSync();
        float ds_f = reduceLocal.GetValue(0);

        ReduceSum<float>(reduceLocal, dxhatLocal, reduceLocal, static_cast<int32_t>(this->DPadded));
        WaitVectorScalarSync();
        float db_f = reduceLocal.GetValue(0);

        Muls(xhatLocal, xhatLocal, ds_f * this->invD, this->DPadded);
        Adds(xhatLocal, xhatLocal, db_f * this->invD, this->DPadded);
        Sub(dxhatLocal, dxhatLocal, xhatLocal, this->DPadded);
        Muls(dxhatLocal, dxhatLocal, rstdVal, this->DPadded);

        LocalTensor<T> dxLocal = outQueueDx.AllocTensor<T>();
        Cast(dxLocal, dxhatLocal, castMode, this->DPadded);
        PipeBarrier<PIPE_V>();
        outQueueDx.EnQue(dxLocal);
    } else {
        // 全精度路径：直接float计算
        LocalTensor<T> gammaLocal  = gammaBuf.Get<T>();
        LocalTensor<T> dgammaLocal = dgammaBuf.Get<T>();
        LocalTensor<T> dbetaLocal  = dbetaBuf.Get<T>();
        LocalTensor<T> xhatLocal   = xhatBuf.Get<T>();
        LocalTensor<T> dxhatLocal  = dxhatBuf.Get<T>();
        LocalTensor<T> tmpLocal    = tmpBuf.Get<T>();

        Adds(xhatLocal, xLocal, static_cast<T>(-meanVal), this->DPadded);
        Muls(xhatLocal, xhatLocal, static_cast<T>(rstdVal), this->DPadded);

        Mul(dxhatLocal, dyLocal, gammaLocal, this->DPadded);
        Mul(tmpLocal, dyLocal, xhatLocal, this->DPadded);
        Add(dgammaLocal, dgammaLocal, tmpLocal, this->DPadded);
        Add(dbetaLocal, dbetaLocal, dyLocal, this->DPadded);

        LocalTensor<T> reduceLocal = reduceBuf.Get<T>();
        Mul(tmpLocal, dxhatLocal, xhatLocal, this->DPadded);
        ReduceSum<T>(reduceLocal, tmpLocal, reduceLocal, static_cast<int32_t>(this->DPadded));
        WaitVectorScalarSync();
        float ds_f = ToFloatValue(reduceLocal.GetValue(0));

        ReduceSum<T>(reduceLocal, dxhatLocal, reduceLocal, static_cast<int32_t>(this->DPadded));
        WaitVectorScalarSync();
        float db_f = ToFloatValue(reduceLocal.GetValue(0));

        float dsOverD = ds_f * this->invD;
        float dbOverD = db_f * this->invD;
        Muls(xhatLocal, xhatLocal, static_cast<T>(dsOverD), this->DPadded);
        Adds(xhatLocal, xhatLocal, static_cast<T>(dbOverD), this->DPadded);
        Sub(dxhatLocal, dxhatLocal, xhatLocal, this->DPadded);
        Muls(dxhatLocal, dxhatLocal, static_cast<T>(rstdVal), this->DPadded);

        LocalTensor<T> dxLocal = outQueueDx.AllocTensor<T>();
        DataCopy(dxLocal, dxhatLocal, this->DPadded);
        outQueueDx.EnQue(dxLocal);
    }

    inQueueDy.FreeTensor(dyLocal);
    inQueueX.FreeTensor(xLocal);
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::CopyOut(uint64_t rowIdx)
{
    uint64_t offset = rowIdx * this->D;
    LocalTensor<T> dxLocal = outQueueDx.DeQue<T>();
    {
        uint32_t dataBytes = static_cast<uint32_t>(this->D * sizeof(T));
        DataCopyExtParams writeParams{1, dataBytes, 0, 0, 0};
        DataCopyPad(dxGm[offset], dxLocal, writeParams);
    }
    outQueueDx.FreeTensor(dxLocal);
}

// ============================================================
// 列分块模式 (ProcessLargeD)
// ============================================================

template<typename T>
__aicore__ inline uint64_t LayerNormGrad<T>::GetTileColStart(uint64_t tileIdx)
{
    return tileIdx * this->tileCols;
}

template<typename T>
__aicore__ inline uint32_t LayerNormGrad<T>::GetTileColCount(uint64_t tileIdx)
{
    uint64_t colStart = GetTileColStart(tileIdx);
    uint64_t remain = this->D - colStart;
    return static_cast<uint32_t>(remain < this->tileCols ? remain : this->tileCols);
}

template<typename T>
__aicore__ inline uint32_t LayerNormGrad<T>::GetTileAlignedColCount(uint32_t colCount)
{
    const uint32_t alignElems = static_cast<uint32_t>(32u / sizeof(T));
    return ((colCount + alignElems - 1u) / alignElems) * alignElems;
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::LoadGammaTile(uint64_t colStart, uint32_t colCount, uint32_t tileAlignedCount)
{
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    LocalTensor<T> gammaLoad = inQueueDy.AllocTensor<T>();
    uint32_t padElems = tileAlignedCount - colCount;
    DataCopyExtParams copyParams{1, colCount * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{padElems != 0, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};
    DataCopyPad(gammaLoad, gammaGm[colStart], copyParams, padParams);
    inQueueDy.EnQue(gammaLoad);
    gammaLoad = inQueueDy.DeQue<T>();
    PipeBarrier<PIPE_MTE2>();
    WaitMte2ToVectorSync();
    if constexpr (isHalfType) {
        Cast(gammaBuf.Get<float>(), gammaLoad, RoundMode::CAST_NONE, tileAlignedCount);
        PipeBarrier<PIPE_V>();
    } else {
        LocalTensor<T> gammaLocal = gammaBuf.Get<T>();
        for (uint32_t j = 0; j < tileAlignedCount; j++) {
            gammaLocal.SetValue(j, gammaLoad.GetValue(j));
        }
    }
    inQueueDy.FreeTensor(gammaLoad);
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::CopyInTile(uint64_t rowIdx, uint64_t colStart, uint32_t colCount, uint32_t tileAlignedCount)
{
    uint64_t offset = rowIdx * this->D + colStart;
    uint32_t padElems = tileAlignedCount - colCount;
    DataCopyExtParams copyParams{1, colCount * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{padElems != 0, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};

    LocalTensor<T> dyLocal = inQueueDy.AllocTensor<T>();
    LocalTensor<T> xLocal  = inQueueX.AllocTensor<T>();
    DataCopyPad(dyLocal, dyGm[offset], copyParams, padParams);
    DataCopyPad(xLocal,  xGm[offset],  copyParams, padParams);
    inQueueDy.EnQue(dyLocal);
    inQueueX.EnQue(xLocal);
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::AccumulateRowScalars(uint64_t localRow, uint64_t rowIdx, uint32_t tileAlignedCount)
{
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using CalcType = typename std::conditional<isHalfType, float, T>::type;

    LocalTensor<T> dyLocal = inQueueDy.DeQue<T>();
    LocalTensor<T> xLocal  = inQueueX.DeQue<T>();
    LocalTensor<CalcType> gammaLocal  = gammaBuf.Get<CalcType>();
    LocalTensor<CalcType> xhatLocal   = xhatBuf.Get<CalcType>();
    LocalTensor<CalcType> dxhatLocal  = dxhatBuf.Get<CalcType>();
    LocalTensor<CalcType> tmpLocal    = tmpBuf.Get<CalcType>();
    LocalTensor<CalcType> reduceLocal = reduceBuf.Get<CalcType>();
    LocalTensor<float> rowDsLocal = rowDsBuf.Get<float>();
    LocalTensor<float> rowDbLocal = rowDbBuf.Get<float>();

    float meanVal = ToFloatValue(meanGm.GetValue(rowIdx));
    float rstdVal = ToFloatValue(rstdGm.GetValue(rowIdx));

    if constexpr (isHalfType) {
        Cast(xhatLocal, xLocal, RoundMode::CAST_NONE, tileAlignedCount);
        Cast(dxhatLocal, dyLocal, RoundMode::CAST_NONE, tileAlignedCount);
        PipeBarrier<PIPE_V>();
        Adds(xhatLocal, xhatLocal, -meanVal, tileAlignedCount);
        Muls(xhatLocal, xhatLocal, rstdVal, tileAlignedCount);
    } else {
        Adds(xhatLocal, xLocal, static_cast<T>(-meanVal), tileAlignedCount);
        Muls(xhatLocal, xhatLocal, static_cast<T>(rstdVal), tileAlignedCount);
        DataCopy(dxhatLocal, dyLocal, tileAlignedCount);
    }

    Mul(dxhatLocal, dxhatLocal, gammaLocal, tileAlignedCount);

    Mul(tmpLocal, dxhatLocal, xhatLocal, tileAlignedCount);
    ReduceSum<CalcType>(reduceLocal, tmpLocal, reduceLocal, static_cast<int32_t>(tileAlignedCount));
    WaitVectorScalarSync();
    float ds = ToFloatValue(reduceLocal.GetValue(0));
    rowDsLocal.SetValue(localRow, rowDsLocal.GetValue(localRow) + ds);

    ReduceSum<CalcType>(reduceLocal, dxhatLocal, reduceLocal, static_cast<int32_t>(tileAlignedCount));
    WaitVectorScalarSync();
    float db = ToFloatValue(reduceLocal.GetValue(0));
    rowDbLocal.SetValue(localRow, rowDbLocal.GetValue(localRow) + db);

    inQueueDy.FreeTensor(dyLocal);
    inQueueX.FreeTensor(xLocal);
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::ComputeDxAndTileGrad(uint64_t localRow, uint64_t rowIdx, uint32_t tileAlignedCount)
{
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using CalcType = typename std::conditional<isHalfType, float, T>::type;

    LocalTensor<T> dyLocal = inQueueDy.DeQue<T>();
    LocalTensor<T> xLocal  = inQueueX.DeQue<T>();
    LocalTensor<CalcType> gammaLocal  = gammaBuf.Get<CalcType>();
    LocalTensor<CalcType> dgammaLocal = dgammaBuf.Get<CalcType>();
    LocalTensor<CalcType> dbetaLocal  = dbetaBuf.Get<CalcType>();
    LocalTensor<CalcType> xhatLocal   = xhatBuf.Get<CalcType>();
    LocalTensor<CalcType> dxhatLocal  = dxhatBuf.Get<CalcType>();
    LocalTensor<CalcType> tmpLocal    = tmpBuf.Get<CalcType>();
    LocalTensor<float> rowDsLocal = rowDsBuf.Get<float>();
    LocalTensor<float> rowDbLocal = rowDbBuf.Get<float>();

    float meanVal = ToFloatValue(meanGm.GetValue(rowIdx));
    float rstdVal = ToFloatValue(rstdGm.GetValue(rowIdx));

    if constexpr (isHalfType) {
        Cast(xhatLocal, xLocal, RoundMode::CAST_NONE, tileAlignedCount);
        Cast(dxhatLocal, dyLocal, RoundMode::CAST_NONE, tileAlignedCount);
        PipeBarrier<PIPE_V>();
        Adds(xhatLocal, xhatLocal, -meanVal, tileAlignedCount);
        Muls(xhatLocal, xhatLocal, rstdVal, tileAlignedCount);
    } else {
        Adds(xhatLocal, xLocal, static_cast<T>(-meanVal), tileAlignedCount);
        Muls(xhatLocal, xhatLocal, static_cast<T>(rstdVal), tileAlignedCount);
        DataCopy(dxhatLocal, dyLocal, tileAlignedCount);
    }

    Add(dbetaLocal, dbetaLocal, dxhatLocal, tileAlignedCount);
    Mul(tmpLocal, dxhatLocal, xhatLocal, tileAlignedCount);
    Add(dgammaLocal, dgammaLocal, tmpLocal, tileAlignedCount);
    Mul(dxhatLocal, dxhatLocal, gammaLocal, tileAlignedCount);

    float dsOverD = rowDsLocal.GetValue(localRow) * this->invD;
    float dbOverD = rowDbLocal.GetValue(localRow) * this->invD;
    Muls(xhatLocal, xhatLocal, static_cast<CalcType>(dsOverD), tileAlignedCount);
    Adds(xhatLocal, xhatLocal, static_cast<CalcType>(dbOverD), tileAlignedCount);
    Sub(dxhatLocal, dxhatLocal, xhatLocal, tileAlignedCount);
    Muls(dxhatLocal, dxhatLocal, static_cast<CalcType>(rstdVal), tileAlignedCount);

    LocalTensor<T> dxLocal = outQueueDxLarge.AllocTensor<T>();
    if constexpr (isHalfType) {
        constexpr RoundMode castMode = GetCastOutMode<T>();
        Cast(dxLocal, dxhatLocal, castMode, tileAlignedCount);
    } else {
        DataCopy(dxLocal, dxhatLocal, tileAlignedCount);
    }
    PipeBarrier<PIPE_V>();
    outQueueDxLarge.EnQue(dxLocal);

    inQueueDy.FreeTensor(dyLocal);
    inQueueX.FreeTensor(xLocal);
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::CopyOutTile(uint64_t rowIdx, uint64_t colStart, uint32_t colCount)
{
    uint64_t offset = rowIdx * this->D + colStart;
    LocalTensor<T> dxLocal = outQueueDxLarge.DeQue<T>();
    DataCopyExtParams writeParams{1, colCount * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    PipeBarrier<PIPE_V>();
    WaitVectorToMte3Sync();
    DataCopyPad(dxGm[offset], dxLocal, writeParams);
    PipeBarrier<PIPE_MTE3>();
    WaitMte3ToVectorSync();
    outQueueDxLarge.FreeTensor(dxLocal);
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::FlushTileAccumsToWorkspace(uint64_t tileIdx, uint32_t tileAlignedCount)
{
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using CalcType = typename std::conditional<isHalfType, float, T>::type;

    uint64_t coreIdx = static_cast<uint64_t>(AscendC::GetBlockIdx());
    uint64_t sliceBase = (coreIdx * this->numColTiles + tileIdx) * 2ULL * this->workspaceTileStride;
    LocalTensor<CalcType> dgammaLocal = dgammaBuf.Get<CalcType>();
    LocalTensor<CalcType> dbetaLocal  = dbetaBuf.Get<CalcType>();
    PipeBarrier<PIPE_V>();
    WaitVectorToMte3Sync();
    DataCopy(workspaceGm[sliceBase], dgammaLocal, tileAlignedCount);
    DataCopy(workspaceGm[sliceBase + this->workspaceTileStride], dbetaLocal, tileAlignedCount);
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::WriteTileAccumsToOutput(uint64_t colStart, uint32_t colCount)
{
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using CalcType = typename std::conditional<isHalfType, float, T>::type;

    LocalTensor<CalcType> dgammaLocal = dgammaBuf.Get<CalcType>();
    LocalTensor<CalcType> dbetaLocal  = dbetaBuf.Get<CalcType>();

    if constexpr (isHalfType) {
        uint32_t tileAlignedCount = GetTileAlignedColCount(colCount);
        constexpr RoundMode castMode = GetCastOutMode<T>();

        LocalTensor<T> outLocal = outQueueDxLarge.AllocTensor<T>();
        Cast(outLocal, dgammaLocal, castMode, tileAlignedCount);
        PipeBarrier<PIPE_V>();
        WaitVectorToMte3Sync();
        DataCopyExtParams writeParams{1, colCount * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(dgammaGm[colStart], outLocal, writeParams);
        PipeBarrier<PIPE_MTE3>();
        WaitMte3ToVectorSync();
        outQueueDxLarge.FreeTensor(outLocal);

        outLocal = outQueueDxLarge.AllocTensor<T>();
        Cast(outLocal, dbetaLocal, castMode, tileAlignedCount);
        PipeBarrier<PIPE_V>();
        WaitVectorToMte3Sync();
        DataCopyPad(dbetaGm[colStart], outLocal, writeParams);
        PipeBarrier<PIPE_MTE3>();
        WaitMte3ToVectorSync();
        outQueueDxLarge.FreeTensor(outLocal);
    } else {
        DataCopyExtParams writeParams{1, colCount * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        PipeBarrier<PIPE_V>();
        WaitVectorToMte3Sync();
        DataCopyPad(dgammaGm[colStart], dgammaLocal, writeParams);
        DataCopyPad(dbetaGm[colStart],  dbetaLocal,  writeParams);
    }
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::ReduceWorkspaceTilesAndWrite()
{
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
    using CalcType = typename std::conditional<isHalfType, float, T>::type;

    uint64_t coreIdx = static_cast<uint64_t>(AscendC::GetBlockIdx());
    if (coreIdx != 0) {
        return;
    }

    LocalTensor<CalcType> dgammaLocal = dgammaBuf.Get<CalcType>();
    LocalTensor<CalcType> dbetaLocal  = dbetaBuf.Get<CalcType>();
    LocalTensor<CalcType> tmpLocal    = tmpBuf.Get<CalcType>();

    for (uint64_t tileIdx = 0; tileIdx < this->numColTiles; ++tileIdx) {
        uint64_t colStart = GetTileColStart(tileIdx);
        uint32_t colCount = GetTileColCount(tileIdx);
        uint32_t tileAlignedCount = GetTileAlignedColCount(colCount);
        Duplicate(dgammaLocal, (CalcType)0, tileAlignedCount);
        Duplicate(dbetaLocal,  (CalcType)0, tileAlignedCount);

        for (uint64_t c = 0; c < this->usedCoreNum; ++c) {
            uint64_t sliceBase = (c * this->numColTiles + tileIdx) * 2ULL * this->workspaceTileStride;
            DataCopy(tmpLocal, workspaceGm[sliceBase], tileAlignedCount);
            PipeBarrier<PIPE_MTE2>();
            WaitMte2ToVectorSync();
            Add(dgammaLocal, dgammaLocal, tmpLocal, tileAlignedCount);

            PipeBarrier<PIPE_V>();
            WaitVectorToMte2Sync();
            DataCopy(tmpLocal, workspaceGm[sliceBase + this->workspaceTileStride], tileAlignedCount);
            PipeBarrier<PIPE_MTE2>();
            WaitMte2ToVectorSync();
            Add(dbetaLocal, dbetaLocal, tmpLocal, tileAlignedCount);

            PipeBarrier<PIPE_V>();
            WaitVectorToMte2Sync();
        }

        // 写出当前tile的结果
        if constexpr (isHalfType) {
            constexpr RoundMode castMode = GetCastOutMode<T>();
            LocalTensor<T> outLocal = outQueueDxLarge.AllocTensor<T>();
            Cast(outLocal, dgammaLocal, castMode, tileAlignedCount);
            PipeBarrier<PIPE_V>();
            WaitVectorToMte3Sync();
            DataCopyExtParams writeParams{1, colCount * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPad(dgammaGm[colStart], outLocal, writeParams);
            PipeBarrier<PIPE_MTE3>();
            WaitMte3ToVectorSync();
            outQueueDxLarge.FreeTensor(outLocal);

            outLocal = outQueueDxLarge.AllocTensor<T>();
            Cast(outLocal, dbetaLocal, castMode, tileAlignedCount);
            PipeBarrier<PIPE_V>();
            WaitVectorToMte3Sync();
            DataCopyPad(dbetaGm[colStart], outLocal, writeParams);
            PipeBarrier<PIPE_MTE3>();
            WaitMte3ToVectorSync();
            outQueueDxLarge.FreeTensor(outLocal);
        } else {
            DataCopyExtParams writeParams{1, colCount * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            PipeBarrier<PIPE_V>();
            WaitVectorToMte3Sync();
            DataCopyPad(dgammaGm[colStart], dgammaLocal, writeParams);
            DataCopyPad(dbetaGm[colStart],  dbetaLocal,  writeParams);
            WaitMte3ToVectorSync();
        }
    }
}

template<typename T>
__aicore__ inline void LayerNormGrad<T>::ProcessLargeD()
{
    constexpr bool isHalfType = std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;

    LocalTensor<float> rowDsLocal = rowDsBuf.Get<float>();
    LocalTensor<float> rowDbLocal = rowDbBuf.Get<float>();
    Duplicate(rowDsLocal, 0.0f, this->maxCoreRows);
    Duplicate(rowDbLocal, 0.0f, this->maxCoreRows);
    PipeBarrier<PIPE_V>();

    // 第一遍：累加行标量 ds/db
    for (uint64_t tileIdx = 0; tileIdx < this->numColTiles; ++tileIdx) {
        uint64_t colStart = GetTileColStart(tileIdx);
        uint32_t colCount = GetTileColCount(tileIdx);
        uint32_t tileAlignedCount = GetTileAlignedColCount(colCount);
        LoadGammaTile(colStart, colCount, tileAlignedCount);
        for (uint64_t localRow = 0; localRow < this->coreRows; ++localRow) {
            uint64_t rowIdx = this->startRow + localRow;
            CopyInTile(rowIdx, colStart, colCount, tileAlignedCount);
            AccumulateRowScalars(localRow, rowIdx, tileAlignedCount);
        }
    }

    // 第二遍：计算dx和tile梯度
    for (uint64_t tileIdx = 0; tileIdx < this->numColTiles; ++tileIdx) {
        uint64_t colStart = GetTileColStart(tileIdx);
        uint32_t colCount = GetTileColCount(tileIdx);
        uint32_t tileAlignedCount = GetTileAlignedColCount(colCount);
        LocalTensor<T> dgammaLocalT = dgammaBuf.Get<T>();
        LocalTensor<T> dbetaLocalT  = dbetaBuf.Get<T>();
        if constexpr (isHalfType) {
            Duplicate(dgammaBuf.Get<float>(), 0.0f, tileAlignedCount);
            Duplicate(dbetaBuf.Get<float>(),  0.0f, tileAlignedCount);
        } else {
            Duplicate(dgammaLocalT, static_cast<T>(0), tileAlignedCount);
            Duplicate(dbetaLocalT,  static_cast<T>(0), tileAlignedCount);
        }
        PipeBarrier<PIPE_V>();
        if (tileIdx > 0) {
            PipeBarrier<PIPE_MTE3>();
            WaitMte3ToMte2Sync();
        }
        LoadGammaTile(colStart, colCount, tileAlignedCount);
        for (uint64_t localRow = 0; localRow < this->coreRows; ++localRow) {
            uint64_t rowIdx = this->startRow + localRow;
            CopyInTile(rowIdx, colStart, colCount, tileAlignedCount);
            ComputeDxAndTileGrad(localRow, rowIdx, tileAlignedCount);
            CopyOutTile(rowIdx, colStart, colCount);
        }
        WaitMte3ToVectorSync();

        if (this->multiCore) {
            FlushTileAccumsToWorkspace(tileIdx, tileAlignedCount);
            WaitMte3ToVectorSync();
        } else {
            WriteTileAccumsToOutput(colStart, colCount);
            WaitMte3ToVectorSync();
        }
    }

    if (this->multiCore) {
        PipeBarrier<PIPE_MTE3>();
        SyncAll();
        ReduceWorkspaceTilesAndWrite();
    }
}

} // namespace NsLayerNormGrad
#endif // LAYER_NORM_GRAD_H
