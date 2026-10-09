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
 * \file index_nocon_broadcast.h
 * \brief Ascendc index kernel for strided view x indices broadcast (only for Index,
 *        IS_NOCON=1 && IS_BROADCAST=1, dim <= 4)
 */

#ifndef ASCENDC_NOCON_BROADCAST_INDEX_SIMT_H_
#define ASCENDC_NOCON_BROADCAST_INDEX_SIMT_H_

#include "index_no_continuous.h"

template <typename T>
struct noConBcCalcParams {
    uint64_t indexBcStride_[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    uint64_t indexList_[4] = {0, 0, 0, 0};
    uint64_t usedIndexInputShape[4] = {0, 0, 0, 0};
    T inputShift_[4];
    T inputM_[4];
    T indexShift_[4];
    T indexM_[4];
    T inputPara[4] = {0, 0, 0, 0};
    T indexPara[4] = {0, 0, 0, 0};
    uint64_t usedIndexStride_[4] = {0, 0, 0, 0};
    uint64_t nonIndexStride_[4] = {0, 0, 0, 0};
    // ===== 优化B：除法预计算快除参数（divisor 为 cumStride 本身及其常量商）=====
    // indexParaDiv_[j] = indexPara[j]/broadcastShape[j]（原 VF 内每元素重算的常量 mulFactor）
    T indexParaM_[4];
    T indexParaShift_[4];
    T indexParaDiv_[4] = {0, 0, 0, 0};
    T indexParaDivM_[4];
    T indexParaDivShift_[4];
    T inputParaM_[4];
    T inputParaShift_[4];
    T inputParaDiv_[4] = {0, 0, 0, 0};
    T inputParaDivM_[4];
    T inputParaDivShift_[4];
    // ===== 优化C2：尾轴行级路径参数（tailLen_==0 时禁用，回退逐元素路径）=====
    T indexParaRow_[4] = {0, 0, 0, 0};
    T indexParaRowM_[4];
    T indexParaRowShift_[4];
    T indexParaDivRow_[4] = {0, 0, 0, 0};
    T indexParaDivRowM_[4];
    T indexParaDivRowShift_[4];
    T inputParaRow_[4] = {0, 0, 0, 0};
    T inputParaRowM_[4];
    T inputParaRowShift_[4];
    T inputParaDivRow_[4] = {0, 0, 0, 0};
    T inputParaDivRowM_[4];
    T inputParaDivRowShift_[4];
    T chunksPerRowM_{0};
    T chunksPerRowShift_{0};
    T tailLen_{0};            // 尾轴长度（0=禁用行路径）
    uint32_t fastDivSafe_{0}; // 0=除数超出快除值域，回退原始普通除法路径
};

namespace Index {
using namespace AscendC;

#define NOCON_BC_VF_CALL(IdxCount, BcDim, InputDim)                                                      \
    asc_vf_call<SimtComputeNoConBroadcast<T, F, P, IdxCount, BcDim, InputDim, T2>>(                      \
        dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, (__gm__ T*)outputGm_.GetPhyAddr(), \
        (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_)

// 逐元素慢速路径：原始普通除法实现，仅在 fastDivSafe_==0（除数超出快除值域）时回退使用
template <typename T, typename F, typename P, int IdxCount, int BcDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoConBcElemLoopSlow(uint32_t blockId_, uint64_t outputLength_,
                                                           uint32_t blockNums_, __gm__ T* outputGm_,
                                                           __gm__ T* inputXGm_,
                                                           __ubuf__ noConBcCalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[BcDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        T2 inputIndex = 0;
        T2 length = i;

        for (uint32_t j = 0; j < BcDim; j++) {
            T2 lastIdx = length / calcParamsPtr_->indexPara[j];
            T2 remLength = length - lastIdx * calcParamsPtr_->indexPara[j];
            T2 mulFactor = AscendC::Simt::UintDiv(calcParamsPtr_->indexPara[j], calcParamsPtr_->indexM_[j],
                                                  calcParamsPtr_->indexShift_[j]);
            indexFactor[j] = remLength / mulFactor;
        }

        int64_t indexValue = 0;
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < BcDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexBcStride_[j][k];
            }
            indexValue = localIndexList[j][idx];
            if (indexValue < 0) {
                indexValue += calcParamsPtr_->usedIndexInputShape[j];
            }
            inputIndex += indexValue * calcParamsPtr_->usedIndexStride_[j];
        }

        for (int32_t j = 0; j < InputDim - IdxCount; j++) {
            T2 lastIdx = length / calcParamsPtr_->inputPara[j];
            T2 remLength = length - lastIdx * calcParamsPtr_->inputPara[j];
            T2 mulFactor = AscendC::Simt::UintDiv(calcParamsPtr_->inputPara[j], calcParamsPtr_->inputM_[j],
                                                  calcParamsPtr_->inputShift_[j]);
            indexValue = remLength / mulFactor;
            inputIndex += indexValue * calcParamsPtr_->nonIndexStride_[j];
        }

        F()(outputGm_, inputXGm_, i, inputIndex);
    }
}

// 优化B 逐元素快速路径：坐标分解全 UintDiv 快除，常量商 indexParaDiv_/inputParaDiv_ 由 scalar 侧预计算
template <typename T, typename F, typename P, int IdxCount, int BcDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoConBcElemLoopFast(uint32_t blockId_, uint64_t outputLength_,
                                                           uint32_t blockNums_, __gm__ T* outputGm_,
                                                           __gm__ T* inputXGm_,
                                                           __ubuf__ noConBcCalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[BcDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        T2 inputIndex = 0;
        T2 length = i;

        for (uint32_t j = 0; j < BcDim; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->indexParaM_[j],
                                                calcParamsPtr_->indexParaShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->indexPara[j];
            indexFactor[j] = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->indexParaDivM_[j],
                                                    calcParamsPtr_->indexParaDivShift_[j]);
        }

        int64_t indexValue = 0;
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < BcDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexBcStride_[j][k];
            }
            indexValue = localIndexList[j][idx];
            if (indexValue < 0) {
                indexValue += calcParamsPtr_->usedIndexInputShape[j];
            }
            inputIndex += indexValue * calcParamsPtr_->usedIndexStride_[j];
        }
        for (int32_t j = 0; j < InputDim - IdxCount; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->inputParaM_[j],
                                                calcParamsPtr_->inputParaShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->inputPara[j];
            indexValue = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->inputParaDivM_[j],
                                                calcParamsPtr_->inputParaDivShift_[j]);
            inputIndex += indexValue * calcParamsPtr_->nonIndexStride_[j];
        }

        F()(outputGm_, inputXGm_, i, inputIndex);
    }
}

// 优化C2 尾轴行级路径：末个非索引维 x view stride==1 且为输出最内维时启用（仅 Index 模板，无 put）。
// 线程-行内块映射：每线程处理一行内连续 NOCON_ROW_CHUNK 个元素，行坐标（B 坐标+高维坐标）每行只分解一次，
// 行内元素 x 地址纯递增（stride==1）、y 地址纯递增（输出连续）。元素粒度拷贝，不做 dtype 打包。
template <typename T, typename F, typename P, int IdxCount, int BcDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoConBcRowLoop(uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_,
                                                      __gm__ T* outputGm_, __gm__ T* inputXGm_,
                                                      __ubuf__ noConBcCalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[BcDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    const T2 chunksPerRow = calcParamsPtr_->tailLen_ / NOCON_ROW_CHUNK;
    const T2 chunksTotal = outputLength_ / NOCON_ROW_CHUNK;
    for (T2 c = blockId_ * blockDim.x + threadIdx.x; c < chunksTotal; c = c + blockNums_ * blockDim.x) {
        T2 rowIdx = AscendC::Simt::UintDiv(c, calcParamsPtr_->chunksPerRowM_, calcParamsPtr_->chunksPerRowShift_);
        T2 tailOff = (c - rowIdx * chunksPerRow) * NOCON_ROW_CHUNK;
        T2 inputIndex = 0;
        T2 length = rowIdx;

        // 公共形状 B 的行空间坐标分解（cumStride/tailLen 由 scalar 侧预计算）
        for (uint32_t j = 0; j < BcDim; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->indexParaRowM_[j],
                                                calcParamsPtr_->indexParaRowShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->indexParaRow_[j];
            indexFactor[j] = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->indexParaDivRowM_[j],
                                                    calcParamsPtr_->indexParaDivRowShift_[j]);
        }

        int64_t indexValue = 0;
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < BcDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexBcStride_[j][k];
            }
            indexValue = localIndexList[j][idx];
            if (indexValue < 0) {
                indexValue += calcParamsPtr_->usedIndexInputShape[j];
            }
            inputIndex += indexValue * calcParamsPtr_->usedIndexStride_[j];
        }
        // 非索引维展开（尾轴 slot 为输出最内维，其坐标即 tailOff，跳过）
        for (int32_t j = 0; j < InputDim - IdxCount - 1; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->inputParaRowM_[j],
                                                calcParamsPtr_->inputParaRowShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->inputParaRow_[j];
            indexValue = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->inputParaDivRowM_[j],
                                                calcParamsPtr_->inputParaDivRowShift_[j]);
            inputIndex += indexValue * calcParamsPtr_->nonIndexStride_[j];
        }

        // 行内 NOCON_ROW_CHUNK 个元素：outBase 连续（输出连续）、inBase 连续（尾轴 stride==1）
        T2 outBase = c * NOCON_ROW_CHUNK;
        T2 inBase = inputIndex + tailOff;
#pragma unroll
        for (uint32_t k = 0; k < NOCON_ROW_CHUNK; ++k) {
            F()(outputGm_, inputXGm_, outBase + k, inBase + k);
        }
    }
}

template <typename T, typename F, typename P, int IdxCount, int BcDim, int InputDim, typename T2>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM_LAUNCH_BOUND) inline void SimtComputeNoConBroadcast(
    uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_, __gm__ T* outputGm_, __gm__ T* inputXGm_,
    __ubuf__ noConBcCalcParams<T2>* calcParamsPtr_)
{
    if (calcParamsPtr_->tailLen_ != 0) {
        NoConBcRowLoop<T, F, P, IdxCount, BcDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_,
                                                               inputXGm_, calcParamsPtr_);
        return;
    }
    if (calcParamsPtr_->fastDivSafe_ != 0) {
        NoConBcElemLoopFast<T, F, P, IdxCount, BcDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_,
                                                                    inputXGm_, calcParamsPtr_);
        return;
    }
    NoConBcElemLoopSlow<T, F, P, IdxCount, BcDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_,
                                                                inputXGm_, calcParamsPtr_);
}

template <typename T, typename F, typename P, typename T2>
class KernelIndexNoConBroadcast {
public:
    __aicore__ inline KernelIndexNoConBroadcast(){};
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                GM_ADDR indices, IndexNoConBroadcastTilingData tilingData);
    __aicore__ inline void ComputeParameter(IndexNoConBroadcastTilingData tilingData);
    // 优化B：预计算全部坐标分解除法的 magic/shift 与常量商，置位 fastDivSafe_
    __aicore__ inline void ComputeFastDiv(IndexNoConBroadcastTilingData tilingData);
    // 优化C2：尾轴（末个非索引维 stride==1 且为输出最内维）行级路径参数预计算
    __aicore__ inline void ComputeRowPath(IndexNoConBroadcastTilingData tilingData);

    __aicore__ inline void Process();
    __aicore__ inline __gm__ P* GetInputTensorAddr(uint16_t index);

private:
    TPipe pipe;
    AscendC::GlobalTensor<T> outputGm_;
    AscendC::GlobalTensor<T> inputXGm_;
    AscendC::GlobalTensor<int64_t> indexedSizeGm_;
    TBuf<TPosition::VECCALC> Buf_;

    GM_ADDR inTensorPtr_ = nullptr;

    uint64_t outputLength_{1};
    uint32_t broadcastDimNum_{1};
    uint32_t inputDimNum_{1};
    uint32_t blockId_;
    uint32_t blockNums_;
    uint32_t firstIndexedDim_{0};
    uint32_t indexedNum_{0};
    uint32_t indexContinue_{1};
    uint32_t indexedSizesNum_{0};
    int64_t nonIdxShape_[4] = {0, 0, 0, 0}; // 各非索引维 slot 对应的 xShape（scalar 侧 C2 尾轴判定用）

    __ubuf__ noConBcCalcParams<T2>* calcParamsPtr_;
};

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::Init(GM_ADDR output, GM_ADDR inputX,
                                                                    GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                                                    GM_ADDR indices,
                                                                    IndexNoConBroadcastTilingData tilingData)
{
    inputXGm_.SetGlobalBuffer((__gm__ T*)(inputX));
    outputGm_.SetGlobalBuffer((__gm__ T*)(output));
    indexedSizeGm_.SetGlobalBuffer((__gm__ int64_t*)(indexedSizes));
    pipe.InitBuffer(Buf_, sizeof(noConBcCalcParams<T2>));
    LocalTensor<int64_t> calcParamsUb = Buf_.Get<int64_t>();
    calcParamsPtr_ = (__ubuf__ noConBcCalcParams<T2>*)calcParamsUb.GetPhyAddr();

    inTensorPtr_ = indices;
    outputLength_ = tilingData.outputLength;
    broadcastDimNum_ = tilingData.broadcastDimNum;
    inputDimNum_ = tilingData.inputDimNum;
    indexedNum_ = tilingData.indexedDimNum;
    indexedSizesNum_ = tilingData.indexedSizesNum;
    blockId_ = GetBlockIdx();
    blockNums_ = GetBlockNum();

    ComputeParameter(tilingData);
    for (size_t i = 0; i < indexedNum_; ++i) {
        calcParamsPtr_->indexList_[i] = (uint64_t)GetInputTensorAddr(i);
    }
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::ComputeParameter(
    IndexNoConBroadcastTilingData tilingData)
{
    T2 m;
    T2 shift;
    T2 factor;
    uint32_t nonContinueNum = 0;

    for (int32_t i = inputDimNum_ - 1; i >= 0; --i) {
        if (i < indexedSizesNum_ && indexedSizeGm_(i) != 0) {
            firstIndexedDim_ = i;
            if (i == tilingData.inputDimNum - 1 || (i + 1 >= indexedSizesNum_) || !indexedSizeGm_(i + 1)) {
                ++nonContinueNum;
            }
        }
    }

    if (nonContinueNum > 1) {
        indexContinue_ = 0;
    }

    for (uint16_t i = 0; i < broadcastDimNum_; i++) {
        calcParamsPtr_->indexBcStride_[0][i] = tilingData.indexBcStride[0][i];
        calcParamsPtr_->indexBcStride_[1][i] = tilingData.indexBcStride[1][i];
        calcParamsPtr_->indexBcStride_[2][i] = tilingData.indexBcStride[2][i];
        calcParamsPtr_->indexBcStride_[3][i] = tilingData.indexBcStride[3][i];
        factor = tilingData.broadcastShape[i];
        GetUintDivMagicAndShift(m, shift, factor);
        calcParamsPtr_->indexM_[i] = m;
        calcParamsPtr_->indexShift_[i] = shift;
    }

    T2 mulFactor = outputLength_;
    uint32_t idN{0};
    uint32_t nonIdN{0};
    if (indexContinue_ == 0) {
        for (uint16_t i = 0; i < broadcastDimNum_; i++) {
            calcParamsPtr_->indexPara[i] = mulFactor;
            mulFactor /= tilingData.broadcastShape[i];
        }
    }
    for (uint16_t i = 0; i < inputDimNum_; i++) {
        if (indexContinue_ != 0 && i == firstIndexedDim_) {
            for (uint16_t j = 0; j < broadcastDimNum_; j++) {
                calcParamsPtr_->indexPara[j] = mulFactor;
                mulFactor /= tilingData.broadcastShape[j];
            }
        }
        if (i >= indexedSizesNum_ || indexedSizeGm_(i) == 0) {
            calcParamsPtr_->inputPara[nonIdN] = mulFactor;
            mulFactor /= tilingData.xShape[i];
            factor = tilingData.xShape[i];
            GetUintDivMagicAndShift(m, shift, factor);
            calcParamsPtr_->inputM_[nonIdN] = m;
            calcParamsPtr_->inputShift_[nonIdN] = shift;
            calcParamsPtr_->nonIndexStride_[nonIdN] = tilingData.xStride[i];
            nonIdxShape_[nonIdN] = tilingData.xShape[i];
            nonIdN++;
        } else {
            calcParamsPtr_->usedIndexStride_[idN] = tilingData.xStride[i];
            calcParamsPtr_->usedIndexInputShape[idN] = tilingData.xShape[i];
            idN++;
        }
    }

    ComputeFastDiv(tilingData);
    ComputeRowPath(tilingData);
}

// 优化B：scalar 侧预计算快除参数（语义与 KernelIndexNoContiguous::ComputeFastDiv 一致，
// 索引维除数取公共形状 broadcastShape）。UintDiv 值域守卫（uintdiv_guide.md §3 + 实测验证）：
// uint32 要求除数与被除数均 <= INT32_MAX，uint64 要求均 <= INT64_MAX；
// 被除数上界为 outputLength_，越界则 fastDivSafe_=0 回退慢速路径。
template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::ComputeFastDiv(IndexNoConBroadcastTilingData tilingData)
{
    if (outputLength_ == 0) { // 空输出：VF 不会进入循环，直接置安全位避免除零
        calcParamsPtr_->fastDivSafe_ = 1;
        return;
    }
    const T2 divLimit = sizeof(T2) == sizeof(uint32_t) ? static_cast<T2>(0x7FFFFFFFu) :
                                                         static_cast<T2>(0x7FFFFFFFFFFFFFFFULL);
    uint32_t safe = outputLength_ <= divLimit ? 1 : 0;
    T2 m;
    T2 shift;
    for (uint16_t i = 0; i < broadcastDimNum_; i++) {
        T2 para = calcParamsPtr_->indexPara[i];
        T2 div = para / static_cast<T2>(tilingData.broadcastShape[i]);
        calcParamsPtr_->indexParaDiv_[i] = div;
        if (para > divLimit || div > divLimit) {
            safe = 0;
        }
        T2 safePara = para >= 1 ? para : 1; // 除数最小为 1，避免 magic 预计算除零（safe=0 时该值不被使用）
        T2 safeDiv = div >= 1 ? div : 1;
        GetUintDivMagicAndShift(m, shift, safePara);
        calcParamsPtr_->indexParaM_[i] = m;
        calcParamsPtr_->indexParaShift_[i] = shift;
        GetUintDivMagicAndShift(m, shift, safeDiv);
        calcParamsPtr_->indexParaDivM_[i] = m;
        calcParamsPtr_->indexParaDivShift_[i] = shift;
    }
    uint32_t nonIdxNum = inputDimNum_ - indexedNum_;
    for (uint32_t i = 0; i < nonIdxNum; i++) {
        T2 para = calcParamsPtr_->inputPara[i];
        T2 div = para / static_cast<T2>(nonIdxShape_[i]);
        calcParamsPtr_->inputParaDiv_[i] = div;
        if (para > divLimit || div > divLimit) {
            safe = 0;
        }
        T2 safePara = para >= 1 ? para : 1;
        T2 safeDiv = div >= 1 ? div : 1;
        GetUintDivMagicAndShift(m, shift, safePara);
        calcParamsPtr_->inputParaM_[i] = m;
        calcParamsPtr_->inputParaShift_[i] = shift;
        GetUintDivMagicAndShift(m, shift, safeDiv);
        calcParamsPtr_->inputParaDivM_[i] = m;
        calcParamsPtr_->inputParaDivShift_[i] = shift;
    }
    calcParamsPtr_->fastDivSafe_ = safe;
}

// 优化C2：尾轴行级路径参数预计算（语义与 KernelIndexNoContiguous::ComputeRowPath 一致；
// 本模板仅服务 Index，无 put 路径）。启用条件：末个非索引维 slot 的 xShape>1、为输出最内维
// （inputParaDiv_==1）、x view 内 stride==1、长度可被 NOCON_ROW_CHUNK 整除。
template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::ComputeRowPath(IndexNoConBroadcastTilingData tilingData)
{
    calcParamsPtr_->tailLen_ = 0;
    if (calcParamsPtr_->fastDivSafe_ == 0) {
        return;
    }
    uint32_t nonIdxNum = inputDimNum_ - indexedNum_;
    if (nonIdxNum < 1) {
        return;
    }
    uint32_t tailSlot = nonIdxNum - 1;
    int64_t tailShape = nonIdxShape_[tailSlot];
    if (tailShape <= 1 || calcParamsPtr_->inputParaDiv_[tailSlot] != 1 ||
        calcParamsPtr_->nonIndexStride_[tailSlot] != 1 || (tailShape % static_cast<int64_t>(NOCON_ROW_CHUNK)) != 0) {
        return;
    }
    const T2 divLimit = sizeof(T2) == sizeof(uint32_t) ? static_cast<T2>(0x7FFFFFFFu) :
                                                         static_cast<T2>(0x7FFFFFFFFFFFFFFFULL);
    T2 tailLen = static_cast<T2>(tailShape);
    // 行空间整除性校验：inputPara（非索引维）结构性必为 tailLen 整倍数（尾轴恒为其内层维），
    // 此处防御性校验，越界即禁用行路径。
    for (uint32_t i = 0; i < tailSlot; i++) {
        if (calcParamsPtr_->inputPara[i] % tailLen != 0) {
            return;
        }
    }
    uint32_t safe = 1;
    T2 m;
    T2 shift;
    for (uint16_t i = 0; i < broadcastDimNum_; i++) {
        T2 para = calcParamsPtr_->indexPara[i];
        // 末尾索引组且 B 乘积为 1 时（inputParaDiv_[tailSlot]==1 守卫已强制索引组内侧乘积为 1，
        // B 维坐标恒 0），indexPara=1 不可被 tailLen 整除：行空间 para 取 1 使
        // remLength = length - length*1 = 0、indexFactor 恒 0，保持行路径启用且数学正确，
        // 不依赖 tiling 侧广播 stride 归零规则。
        if (para % tailLen != 0) {
            para = 1;
        } else {
            para /= tailLen;
        }
        T2 div = para / static_cast<T2>(tilingData.broadcastShape[i]);
        calcParamsPtr_->indexParaRow_[i] = para;
        calcParamsPtr_->indexParaDivRow_[i] = div;
        if (para > divLimit || div > divLimit) {
            safe = 0;
        }
        T2 safePara = para >= 1 ? para : 1;
        T2 safeDiv = div >= 1 ? div : 1;
        GetUintDivMagicAndShift(m, shift, safePara);
        calcParamsPtr_->indexParaRowM_[i] = m;
        calcParamsPtr_->indexParaRowShift_[i] = shift;
        GetUintDivMagicAndShift(m, shift, safeDiv);
        calcParamsPtr_->indexParaDivRowM_[i] = m;
        calcParamsPtr_->indexParaDivRowShift_[i] = shift;
    }
    for (uint32_t i = 0; i < tailSlot; i++) {
        T2 para = calcParamsPtr_->inputPara[i] / tailLen;
        T2 div = para / static_cast<T2>(nonIdxShape_[i]);
        calcParamsPtr_->inputParaRow_[i] = para;
        calcParamsPtr_->inputParaDivRow_[i] = div;
        if (para > divLimit || div > divLimit) {
            safe = 0;
        }
        T2 safePara = para >= 1 ? para : 1;
        T2 safeDiv = div >= 1 ? div : 1;
        GetUintDivMagicAndShift(m, shift, safePara);
        calcParamsPtr_->inputParaRowM_[i] = m;
        calcParamsPtr_->inputParaRowShift_[i] = shift;
        GetUintDivMagicAndShift(m, shift, safeDiv);
        calcParamsPtr_->inputParaDivRowM_[i] = m;
        calcParamsPtr_->inputParaDivRowShift_[i] = shift;
    }
    if (safe == 0) {
        return;
    }
    // chunksPerRow = tailLen/NOCON_ROW_CHUNK >= 1（tailShape >= 8），作为 VF 内 c->rowIdx 快除的除数
    T2 chunksPerRow = tailLen / NOCON_ROW_CHUNK;
    GetUintDivMagicAndShift(m, shift, chunksPerRow);
    calcParamsPtr_->chunksPerRowM_ = m;
    calcParamsPtr_->chunksPerRowShift_ = shift;
    calcParamsPtr_->tailLen_ = tailLen;
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline __gm__ P* KernelIndexNoConBroadcast<T, F, P, T2>::GetInputTensorAddr(uint16_t index)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> OFFSET);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::Process()
{
    DataSyncBarrier<MemDsbT::UB>();
    if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
        inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_ONE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_ONE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_ONE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_ONE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR);
    }
}

} // namespace Index

#endif // ASCENDC_NOCON_BROADCAST_INDEX_SIMT_H_
