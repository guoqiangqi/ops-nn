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
 * \file swiglu_group_quant.h
 * \brief Unified kernel for SwiGLU Group Quant
 *
 * outputOrigin=true (non-group):            SwiGLU + weight -> y_origin (no scale, no quantize)
 * outputOrigin=false && isGroup=false:      two-pass: Pass1(SwiGLU+amax->coreMax) + Pass2(global scale + SwiGLU+quant->y, y_scale[1])
 * outputOrigin=false && isGroup=true:       per-group two-pass, each group: Pass1(SwiGLU+amax) + Pass2(SwiGLU+quant->y, y_scale[groupIdx])
 *                                           no workspace needed, scale written directly to yScaleGm[groupIdx]
 */

#ifndef SWIGLU_GROUP_QUANT_H
#define SWIGLU_GROUP_QUANT_H

#include "kernel_operator.h"
#include "swiglu_group_quant_base.h"

namespace SwigluGroupQuantOps {
using namespace AscendC;

constexpr float EPS_NON_GROUP = 1e-8f;
constexpr uint32_t TMP_BUFFER_INDEX = 2;
constexpr uint32_t QUANT_TILE_BUFFER_NUM = 3;

template <typename T>
class SwigluGroupQuantKernel : public SwigluGroupQuantBase {
public:
    __aicore__ inline SwigluGroupQuantKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR yScale,
                                GM_ADDR yOrigin, GM_ADDR workspace, const SwigluGroupQuantTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessOutputOrigin(uint32_t tokenStart, uint32_t tokenEnd);
    __aicore__ inline void ProcessCoreMax(uint32_t tokenStart, uint32_t tokenEnd);
    __aicore__ inline void ProcessSwigluQuant(uint32_t tokenStart, uint32_t tokenEnd);
    __aicore__ inline void ProcessGroup();
    __aicore__ inline float ComputeGroupAmax(uint32_t tokenStart, uint32_t tokenEnd);
    __aicore__ inline void CopyIn(uint32_t tokenIdx, uint32_t curTileTokens);
    __aicore__ inline void ComputeSwiGLU(LocalTensor<float>& xFloatLocalTensor, uint32_t curTileTokens);
    __aicore__ inline void ComputeTileMax(LocalTensor<float>& reduceMaxLocalTensor,
                                          LocalTensor<float>& xFloatLocalTensor,
                                          uint32_t tileIdx, uint32_t curTileTokens);
    __aicore__ inline void QuantizeOut(LocalTensor<float>& xFloatLocalTensor, uint32_t tokenStart, uint32_t curTileTokens);
    __aicore__ inline void CopyOutOrigin(LocalTensor<float>& xFloatLocalTensor, uint32_t tokenIdx, uint32_t curTileTokens);
    __aicore__ inline void CopyOutCoreMax(LocalTensor<float>& reduceMaxLocalTensor);
    __aicore__ inline void ComputeGlobalMax();

    GlobalTensor<T> xGm_;
    GlobalTensor<float> weightGm_;
    // GlobalTensor<uint8_t> yGm_;
    GlobalTensor<hifloat8_t> yGm_;
    GlobalTensor<float> yScaleGm_;
    GlobalTensor<T> yOriginGm_;
    GlobalTensor<int64_t> groupIndexGm_;

    // workspace
    GlobalTensor<float> coreMaxGm_;

    TPipe pipe_;
    TQue<TPosition::VECIN, DB_BUFFER> xQueue_;
    TQue<TPosition::VECIN, DB_BUFFER> weightQueue_;
    TQue<TPosition::VECIN, 1> reduceMaxQueue_;

    GM_ADDR workspace_ = nullptr;
    uint32_t outputOrigin_ = 0;
    uint32_t tileLength_ = 0;
    uint32_t numTiles_ = 0;
    float globalScale_ = 0.;
};

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR yScale, GM_ADDR yOrigin,
    GM_ADDR workspace, const SwigluGroupQuantTilingData* tilingData)
{
    ParseTilingData(*tilingData);

    workspace_ = workspace;
    outputOrigin_ = tilingData->outputOrigin;

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    if (hasWeight_) {
        weightGm_.SetGlobalBuffer((__gm__ float*)weight);
    }

    if (isGroup_) {
        // group mode: per-group quant, no workspace, scale written to yScaleGm[groupIdx]
        yGm_.SetGlobalBuffer((__gm__ hifloat8_t*)y);
        yScaleGm_.SetGlobalBuffer((__gm__ float*)yScale);
        groupIndexGm_.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
    } else if (outputOrigin_ && yOrigin != nullptr) {
        yOriginGm_.SetGlobalBuffer((__gm__ T*)yOrigin);
    } else {
        yGm_.SetGlobalBuffer((__gm__ hifloat8_t*)y);
        yScaleGm_.SetGlobalBuffer((__gm__ float*)yScale);
        coreMaxGm_.SetGlobalBuffer((__gm__ float*)(workspace_));
    }

    tileLength_ = tileTokens_ * dimH_;
    pipe_.InitBuffer(xQueue_, DB_BUFFER, tileLength_ * QUANT_TILE_BUFFER_NUM * sizeof(float));
    if (!outputOrigin_ && !isGroup_) {
        // reduceMaxQueue only needed for non-group two-pass amax accumulation
        pipe_.InitBuffer(reduceMaxQueue_, 1, tileLength_ * sizeof(float));
    }
    if (hasWeight_) {
        pipe_.InitBuffer(weightQueue_, DB_BUFFER, tileTokens_ * sizeof(float));
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::Process()
{
    if (isGroup_) {
        ProcessGroup();
        return;
    }

    uint32_t tokensPerCore = tilingData_->tokensPerCore;
    uint32_t tokenStart = blockIdx_ * tokensPerCore;
    uint32_t tokenEnd = AscendC::Std::min(tokenStart + tokensPerCore, totalTokens_);
    numTiles_ = CeilDiv(tokenEnd - tokenStart, tileTokens_);
    
    bool hasWork = (blockIdx_ < usedCoreNum_) && (tokenStart < totalTokens_);

    if (outputOrigin_) {
        if (hasWork) {
            ProcessOutputOrigin(tokenStart, tokenEnd);
        }
    } else {
        if (hasWork) {
            ProcessCoreMax(tokenStart, tokenEnd);
        }
        SyncAll();
        
        ComputeGlobalMax();
        SyncAll();
        
        if (hasWork) {
            ProcessSwigluQuant(tokenStart, tokenEnd);
        }
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::ProcessOutputOrigin(uint32_t tokenStart, uint32_t tokenEnd)
{
    uint32_t tokenIdx = tokenStart;
    uint32_t tileIdx = 0;
    while (tokenIdx < tokenEnd) {
        uint32_t tileEnd = AscendC::Std::min(tokenIdx + tileTokens_, tokenEnd);
        uint32_t curTileTokens = tileEnd - tokenIdx;

        CopyIn(tokenIdx, curTileTokens);
        LocalTensor<float> xFloatLocalTensor = xQueue_.DeQue<float>();
        ComputeSwiGLU(xFloatLocalTensor, curTileTokens);
        CopyOutOrigin(xFloatLocalTensor, tokenIdx, curTileTokens);
        xQueue_.FreeTensor<float>(xFloatLocalTensor);
        tokenIdx += curTileTokens;
        tileIdx += 1;
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::ProcessCoreMax(uint32_t tokenStart, uint32_t tokenEnd)
{
    LocalTensor<float> reduceMaxLocalTensor = reduceMaxQueue_.AllocTensor<float>();
    uint32_t tokenIdx = tokenStart;
    uint32_t tileIdx = 0;
    while (tokenIdx < tokenEnd) {
        uint32_t tileEnd = AscendC::Std::min(tokenIdx + tileTokens_, tokenEnd);
        uint32_t curTileTokens = tileEnd - tokenIdx;

        CopyIn(tokenIdx, curTileTokens);
        LocalTensor<float> xFloatLocalTensor = xQueue_.DeQue<float>();
        ComputeSwiGLU(xFloatLocalTensor, curTileTokens);
        ComputeTileMax(reduceMaxLocalTensor, xFloatLocalTensor, tileIdx, curTileTokens);
        xQueue_.FreeTensor<float>(xFloatLocalTensor);
        tokenIdx += curTileTokens;
        tileIdx += 1;
    }
    CopyOutCoreMax(reduceMaxLocalTensor);
    reduceMaxQueue_.FreeTensor<float>(reduceMaxLocalTensor);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::ProcessSwigluQuant(uint32_t tokenStart, uint32_t tokenEnd)
{
    uint32_t tokenIdx = tokenStart;
    uint32_t tileIdx = 0;
    while (tokenIdx < tokenEnd) {
        uint32_t tileEnd = AscendC::Std::min(tokenIdx + tileTokens_, tokenEnd);
        uint32_t curTileTokens = tileEnd - tokenIdx;

        CopyIn(tokenIdx, curTileTokens);
        LocalTensor<float> xFloatLocalTensor = xQueue_.DeQue<float>();
        ComputeSwiGLU(xFloatLocalTensor, curTileTokens);
        QuantizeOut(xFloatLocalTensor, tokenIdx, curTileTokens);
        xQueue_.FreeTensor<float>(xFloatLocalTensor);
        tokenIdx += curTileTokens;
        tileIdx += 1;
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::ProcessGroup()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    uint32_t groupStart = tilingData_->coreGroupStartArr[blockIdx_];
    uint32_t groupCount = tilingData_->coreGroupCountArr[blockIdx_];
    if (groupCount == 0) {
        return;
    }

    // tokenStart = sum of group_index[0..groupStart-1]
    uint32_t tokenStart = 0;
    for (uint32_t g = 0; g < groupStart; g++) {
        tokenStart += static_cast<uint32_t>(groupIndexGm_.GetValue(g));
    }

    for (uint32_t g = 0; g < groupCount; g++) {
        uint32_t groupIdx = groupStart + g;
        uint32_t tokensInGroup = static_cast<uint32_t>(groupIndexGm_.GetValue(groupIdx));
        if (tokensInGroup == 0) {
            continue;
        }
        uint32_t tokenEnd = tokenStart + tokensInGroup;

        // Pass1: compute per-group amax
        float groupAmax = ComputeGroupAmax(tokenStart, tokenEnd);
        globalScale_ = AscendC::Std::max(groupAmax, EPS_NON_GROUP);
        // y_scale[groupIdx] = amax / dstTypeMaxFinite
        yScaleGm_.SetValue(groupIdx, globalScale_ / dstTypeMaxFinite_);

        // Pass2: quantize using globalScale_ (scale = dstTypeMaxFinite / amax)
        numTiles_ = CeilDiv(tokensInGroup, tileTokens_);
        ProcessSwigluQuant(tokenStart, tokenEnd);

        tokenStart = tokenEnd;
    }
}

template <typename T>
__aicore__ inline float SwigluGroupQuantKernel<T>::ComputeGroupAmax(uint32_t tokenStart, uint32_t tokenEnd)
{
    float groupAmax = 0.0f;
    uint32_t tokenIdx = tokenStart;
    while (tokenIdx < tokenEnd) {
        uint32_t tileEnd = AscendC::Std::min(tokenIdx + tileTokens_, tokenEnd);
        uint32_t curTileTokens = tileEnd - tokenIdx;

        CopyIn(tokenIdx, curTileTokens);
        LocalTensor<float> xFloatLocalTensor = xQueue_.DeQue<float>();
        ComputeSwiGLU(xFloatLocalTensor, curTileTokens);

        uint32_t computeSize = curTileTokens * dimH_;
        LocalTensor<float> x0FloatLocalTensor = xFloatLocalTensor;
        Abs(x0FloatLocalTensor, x0FloatLocalTensor, computeSize);
        PipeBarrier<PIPE_V>();
        float tileAmax = 0.0f;
        ComputeReduceMax(x0FloatLocalTensor, static_cast<int32_t>(computeSize), tileAmax);
        groupAmax = AscendC::Std::max(groupAmax, tileAmax);

        xQueue_.FreeTensor<float>(xFloatLocalTensor);
        tokenIdx += curTileTokens;
    }
    return groupAmax;
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::CopyIn(uint32_t tokenIdx, uint32_t curTileTokens)
{
    LocalTensor<T> xTLocalTensor = xQueue_.AllocTensor<T>();
    uint32_t copySize = curTileTokens * dimH_;
    DataCopyParams copyParams;
    copyParams.blockCount = curTileTokens;
    copyParams.blockLen = dimH_ * sizeof(T);
    copyParams.srcStride = (dim2H_ - dimH_) * sizeof(T);
    copyParams.dstStride = 0;
    DataCopyPadParams padParams{false, 0, 0, 0};
    if constexpr (std::is_same_v<T, float>) {
        uint32_t x0GmOffset = tokenIdx * dim2H_;
        DataCopyPad(xTLocalTensor, xGm_[x0GmOffset], copyParams, padParams); 
        uint32_t x1GmOffset = tokenIdx * dim2H_ + dimH_;
        DataCopyPad(xTLocalTensor[tileLength_], xGm_[x1GmOffset], copyParams, padParams);
        xQueue_.EnQue<float>(xTLocalTensor);
    } else {
        // fp16 源加载到 TMP 块(block2), 与 fp32 输出(block0/block1)物理隔离, 避免原地拓宽 Cast 踩踏源
        uint32_t fp16Base = TMP_BUFFER_INDEX * tileLength_ * sizeof(float) / sizeof(T);
        uint32_t x0GmOffset = tokenIdx * dim2H_;
        DataCopyPad(xTLocalTensor[fp16Base], xGm_[x0GmOffset], copyParams, padParams);
        uint32_t x1GmOffset = tokenIdx * dim2H_ + dimH_;
        DataCopyPad(xTLocalTensor[fp16Base + copySize], xGm_[x1GmOffset], copyParams, padParams);
        xQueue_.EnQue<T>(xTLocalTensor);
        xTLocalTensor = xQueue_.DeQue<T>();
        LocalTensor<float> xFloatLocalTensor = xTLocalTensor.template ReinterpretCast<float>();
        Cast(xFloatLocalTensor, xTLocalTensor[fp16Base], RoundMode::CAST_NONE, copySize);
        Cast(xFloatLocalTensor[tileLength_], xTLocalTensor[fp16Base + copySize], RoundMode::CAST_NONE, copySize);
        PipeBarrier<PIPE_V>();
        xQueue_.EnQue<float>(xFloatLocalTensor);
    }

    if (hasWeight_) {
        LocalTensor<float> weightLocalTensor = weightQueue_.AllocTensor<float>(); 
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = curTileTokens * sizeof(float);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyPad(weightLocalTensor, weightGm_[tokenIdx], copyParams, padParams);
        weightQueue_.EnQue<float>(weightLocalTensor);
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::ComputeSwiGLU(LocalTensor<float>& xFloatLocalTensor, uint32_t curTileTokens)
{
    uint32_t computeSize = curTileTokens * dimH_;
    
    LocalTensor<float> x0FloatLocalTensor = xFloatLocalTensor;
    LocalTensor<float> x1FloatLocalTensor = xFloatLocalTensor[tileLength_];

    if (hasClamp_) {
        Mins(x0FloatLocalTensor, x0FloatLocalTensor, clampLimit_, computeSize);
        PipeBarrier<PIPE_V>();
        Maxs(x1FloatLocalTensor, x1FloatLocalTensor, -clampLimit_, computeSize);
        PipeBarrier<PIPE_V>();
        Mins(x1FloatLocalTensor, x1FloatLocalTensor, clampLimit_, computeSize);
        PipeBarrier<PIPE_V>();
    }
    
    LocalTensor<float> tmpLocalTensor = xFloatLocalTensor[tileLength_ * TMP_BUFFER_INDEX];
    // silu(x0) = x0 / (1 + exp(-x0))
    // Step 1: tmp = -x0
    Muls(tmpLocalTensor, x0FloatLocalTensor, -1.0f, computeSize);
    PipeBarrier<PIPE_V>();
    // Step 2: tmp = exp(-x0)
    Exp(tmpLocalTensor, tmpLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    // Step 3: tmp = 1 + exp(-x0)
    Adds(tmpLocalTensor, tmpLocalTensor, 1.0f, computeSize);
    PipeBarrier<PIPE_V>();
    // Step 4: siluOut = x0 / (1 + exp(-x0))
    Div(x0FloatLocalTensor, x0FloatLocalTensor, tmpLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    Mul(x0FloatLocalTensor, x0FloatLocalTensor, x1FloatLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();

    if (hasWeight_) {
        LocalTensor<float> weightLocalTensor = weightQueue_.DeQue<float>();
        for (uint32_t t = 0; t < curTileTokens; t++) {
            float weightVal = weightLocalTensor.GetValue(t);
            Muls(x0FloatLocalTensor[t * dimH_], x0FloatLocalTensor[t * dimH_], weightVal, dimH_);
            PipeBarrier<PIPE_V>();
        }
        weightQueue_.FreeTensor(weightLocalTensor);
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::ComputeTileMax(LocalTensor<float>& reduceMaxLocalTensor,
                                                                  LocalTensor<float>& xFloatLocalTensor,
                                                                  uint32_t tileIdx,
                                                                  uint32_t curTileTokens)
{
    uint32_t computeSize = curTileTokens * dimH_;
    LocalTensor<float> x0FloatLocalTensor = xFloatLocalTensor;
    LocalTensor<float> tmpLocalTensor = xFloatLocalTensor[tileLength_ * TMP_BUFFER_INDEX];
    Abs(x0FloatLocalTensor, x0FloatLocalTensor, computeSize);
    PipeBarrier<PIPE_V>();
    Maxs(x0FloatLocalTensor, x0FloatLocalTensor, EPS_NON_GROUP, computeSize);
    PipeBarrier<PIPE_V>();
    if (tileIdx == 0) {
        Copy(reduceMaxLocalTensor, x0FloatLocalTensor, computeSize);
        PipeBarrier<PIPE_V>();
    } else {
        Max(reduceMaxLocalTensor, reduceMaxLocalTensor, x0FloatLocalTensor, computeSize);
        PipeBarrier<PIPE_V>();
    }

    if (tileIdx == numTiles_ - 1) {
        ReduceMax<float>(reduceMaxLocalTensor, reduceMaxLocalTensor, tmpLocalTensor, computeSize, false);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::CopyOutCoreMax(LocalTensor<float>& reduceMaxLocalTensor)
{
    event_t vToMte3 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
 	SetFlag<HardEvent::V_MTE3>(vToMte3);
 	WaitFlag<HardEvent::V_MTE3>(vToMte3);
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = 1 * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(coreMaxGm_[blockIdx_], reduceMaxLocalTensor, copyParams);
    GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vToMte3);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::ComputeGlobalMax()
{
    if (blockIdx_ == 0) {
        LocalTensor<float> reduceMaxLocalTensor = reduceMaxQueue_.AllocTensor<float>();
        LocalTensor<float> tmpLocalTensor = xQueue_.AllocTensor<float>();
        DataCopyParams coreMaxCopyParams;
        coreMaxCopyParams.blockCount = 1;
        coreMaxCopyParams.blockLen = usedCoreNum_ * sizeof(float);
        coreMaxCopyParams.srcStride = 0;
        coreMaxCopyParams.dstStride = 0;
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyPad(reduceMaxLocalTensor, coreMaxGm_, coreMaxCopyParams, padParams);
        reduceMaxQueue_.EnQue<float>(reduceMaxLocalTensor);
        reduceMaxLocalTensor = reduceMaxQueue_.DeQue<float>();
        ReduceMax<float>(reduceMaxLocalTensor, reduceMaxLocalTensor, tmpLocalTensor, usedCoreNum_, false);
        PipeBarrier<PIPE_V>();
        Divs(reduceMaxLocalTensor, reduceMaxLocalTensor, dstTypeMaxFinite_, 1);
        event_t vToMte3 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
        SetFlag<HardEvent::V_MTE3>(vToMte3);
        WaitFlag<HardEvent::V_MTE3>(vToMte3);
        DataCopyParams yScaleCopyOutParams;
        yScaleCopyOutParams.blockCount = 1;
        yScaleCopyOutParams.blockLen = 1 * sizeof(float);
        yScaleCopyOutParams.srcStride = 0;
        yScaleCopyOutParams.dstStride = 0;
        DataCopyPad(yScaleGm_, reduceMaxLocalTensor, yScaleCopyOutParams);
        GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vToMte3);
        reduceMaxQueue_.FreeTensor<float>(reduceMaxLocalTensor);
        xQueue_.FreeTensor<float>(tmpLocalTensor);
    }
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::QuantizeOut(LocalTensor<float>& xFloatLocalTensor, uint32_t tokenIdx, uint32_t curTileTokens)
{
    uint32_t computeSize = curTileTokens * dimH_;
    float scale = dstTypeMaxFinite_ / globalScale_;
    Muls(xFloatLocalTensor, xFloatLocalTensor, 1.0f / yScaleGm_.GetValue(0), computeSize);
    PipeBarrier<PIPE_V>();
    LocalTensor<float> x0FloatLocalTensor = xFloatLocalTensor;
    // hif8 输出落到 TMP 块(block2), 与 fp32 源(block0)物理隔离, 避免原地窄化 Cast 踩踏; 对齐 group 版本独立 outQueue 写法
    LocalTensor<hifloat8_t> x0TLocalTensor =
        xFloatLocalTensor[tileLength_ * TMP_BUFFER_INDEX].template ReinterpretCast<hifloat8_t>();
    Cast(x0TLocalTensor, x0FloatLocalTensor, RoundMode::CAST_ROUND, computeSize);
    event_t vToMte3 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
 	SetFlag<HardEvent::V_MTE3>(vToMte3);
 	WaitFlag<HardEvent::V_MTE3>(vToMte3);
    uint32_t gmOffset = tokenIdx * dimH_;
    DataCopyParams outCopyParams;
    outCopyParams.blockCount = 1;
    outCopyParams.blockLen = computeSize * sizeof(hifloat8_t);
    outCopyParams.srcStride = 0;
    outCopyParams.dstStride = 0;
    DataCopyPad(yGm_[gmOffset], x0TLocalTensor, outCopyParams);
    GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vToMte3);
}

template <typename T>
__aicore__ inline void SwigluGroupQuantKernel<T>::CopyOutOrigin(LocalTensor<float>& xFloatLocalTensor,
    uint32_t tokenIdx, uint32_t curTileTokens)
{
    uint32_t gmOffset = tokenIdx * dimH_;
    uint32_t copySize = curTileTokens * dimH_;
    DataCopyParams outCopyParams;
    outCopyParams.blockCount = 1;
    outCopyParams.blockLen = copySize * sizeof(T);
    outCopyParams.srcStride = 0;
    outCopyParams.dstStride = 0;

    event_t vToMte3 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
 	SetFlag<HardEvent::V_MTE3>(vToMte3);
 	WaitFlag<HardEvent::V_MTE3>(vToMte3);

    if constexpr (std::is_same_v<T, float>) {
        LocalTensor<float> x0FloatLocalTensor = xFloatLocalTensor;
        DataCopyPad(yOriginGm_[gmOffset], x0FloatLocalTensor, outCopyParams);
    } else {
        LocalTensor<float> x0FloatLocalTensor = xFloatLocalTensor;
        LocalTensor<T> x0TLocalTensor = xFloatLocalTensor[tileLength_ * TMP_BUFFER_INDEX].template ReinterpretCast<T>();
        Cast(x0TLocalTensor, x0FloatLocalTensor, RoundMode::CAST_RINT, copySize);
        SetFlag<HardEvent::V_MTE3>(vToMte3);
        WaitFlag<HardEvent::V_MTE3>(vToMte3);
        DataCopyPad(yOriginGm_[gmOffset], x0TLocalTensor, outCopyParams);
    }
    GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::V_MTE3>(vToMte3);
}

} // namespace SwigluGroupQuantOps
#endif // SWIGLU_GROUP_QUANT_H
