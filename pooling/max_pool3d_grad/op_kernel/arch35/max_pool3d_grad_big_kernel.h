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
 * \file max_pool3d_grad_big_kernel.h
 * \brief
 */
#ifndef MAX_POOL3D_GRAD_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../inc/load_store_utils.h"
#include "max_pool3d_grad_struct.h"

namespace MaxPool3DGradBigKernel
{
using namespace MaxPool3DGradTiling;
using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 1;  // 先不开doublebuffer
constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;  // -inf 0xFF800000
constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;
constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;
constexpr int32_t THREE = 3;
constexpr int32_t TWO = 2;
constexpr int32_t ONE = 1;
constexpr int32_t ZERO = 0;
constexpr int32_t OUT_BUFFER_LEN = 1024;

constexpr MicroAPI::CastTrait castB42B2 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                  MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

constexpr MicroAPI::CastTrait castB22B4 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                  MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

constexpr MicroAPI::CastTrait castB42B8 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                  MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// 将reg中的数据搬运到ub中，传入的offset是每个核处理的几块，主要用于将indices从vf搬入到ub中
template <typename T, typename U>
__aicore__ inline void StoreOneNum(const __local_mem__ void* output, MicroAPI::RegTensor<U>& src,
                                       MicroAPI::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> xFp16;
        MicroAPI::Cast<half, float, castB42B2>(xFp16, src, preg);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>((__local_mem__ half*)(output) + offset,
                                                                              xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> xBf16;
        MicroAPI::Cast<bfloat16_t, float, castB42B2>(xBf16, src, preg);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(
            (__local_mem__ bfloat16_t*)(output) + offset, xBf16, preg);
    } else if constexpr (sizeof(T) == FOUR) {
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(((__local_mem__ float*)output) + offset,
                                                                               (MicroAPI::RegTensor<float>&)src, preg);
    } else {
        MicroAPI::UnalignReg u0;
        auto dstAddr = (__local_mem__ T*)(output) + offset;
        MicroAPI::DataCopyUnAlign(dstAddr, src, u0, 1);
        MicroAPI::DataCopyUnAlignPost(dstAddr, u0, 0);
    }
}

// 用于处理窗口过大的情况，当需要对D、H、W等任一维度进行切分时，无法一次性求到完整窗口的最大值，需要多次计算，所以需要在每次计算之后都比较一次
template <typename T, typename U>
__aicore__ inline void LoadOneNum(const __local_mem__ void* input, MicroAPI::RegTensor<U>& dst,
                                      MicroAPI::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> xBf16;
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_BRC_B16>(xBf16,
                                                                         (__local_mem__ bfloat16_t*)(input) + offset);
        MicroAPI::Cast<float, bfloat16_t, castB22B4>(dst, xBf16, preg);
    } else if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> xFp16;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(xFp16, (__local_mem__ half*)(input) + offset);
        MicroAPI::Cast<float, half, castB22B4>(dst, xFp16, preg);
    } else if constexpr (sizeof(T) == FOUR) {
        MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(dst, ((__local_mem__ T*)(input)) + offset);
    } else {
        MicroAPI::UnalignReg u0;
        auto srcAddr = (__local_mem__ T*)(input) + offset;
        MicroAPI::DataCopyUnAlignPre(u0, srcAddr);
        MicroAPI::DataCopyUnAlign(dst, u0, srcAddr, 1);
    }
}

template <typename T>
__aicore__ inline void LoadOneRegTensor(const __local_mem__ void* input, MicroAPI::RegTensor<float>& dst,
                                     MicroAPI::MaskReg& preg, MicroAPI::AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> xFp16;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(xFp16, (__local_mem__ half*)(input), offset);
        Cast<float, half, castB22B4>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> xBf16;
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(xBf16, (__local_mem__ bfloat16_t*)(input),
                                                                            offset);
        MicroAPI::Cast<float, bfloat16_t, castB22B4>(dst, xBf16, preg);
    } else {
        MicroAPI::DataCopy(dst, (__local_mem__ float*)(input), offset);
    }
}

// 将reg中的所有元素设置为负无穷
template <typename T>
__aicore__ inline void SetAllNegInfReg(MicroAPI::RegTensor<T>& negInfReg)
{
    using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;  // T为float时，computeType为uint32，否则为uint16

    if constexpr(std::is_same<T, float>::value) {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT32_NEG_INF));   // 负无穷在内存中的位表示
    } else if constexpr(std::is_same<T, half>::value) {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT16_NEG_INF));
    } else {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, (BFLOAT16_NEG_INF));
    }
}

// 将ub中的所有元素设置为负无穷
template <typename T>
__aicore__ inline void SetNegInfLocalMem(const __local_mem__ void* dstAddr, uint32_t calNum, uint32_t offset)
{
    MicroAPI::RegTensor<T> v0;
    MicroAPI::UnalignReg u0;
    SetAllNegInfReg<T>(v0);
    __local_mem__ T* addr = (__local_mem__ T*)dstAddr + offset;
    MicroAPI::DataCopyUnAlign(addr, v0, u0, calNum);
    MicroAPI::DataCopyUnAlignPost(addr, u0, 0);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

// 正向计算的核心，这里需要改为通过max找到indices，而不是同时输出max和indices
template <typename T>
__aicore__ inline void GetMaxAndIndex(MicroAPI::RegTensor<T>& dst, MicroAPI::RegTensor<int32_t>& dstIndex,
                                          MicroAPI::RegTensor<T>& src, MicroAPI::RegTensor<int32_t>& srcIndex,
                                          int32_t indexPadValue)    // 1、找到非nan值，当窗口全为nan值时，此时将indexPadValue作为索引输出
{
    // select first max value or last nan from one reg
    // 方案实现的不同是，在将窗口从gm搬到ub时已经知道了窗口内的最大值，这个在有nan值的情况下用reducemax能做到吗，需要讨论
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<T, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg notNanMaskReg;
    MicroAPI::MaskReg nanMaskReg;
    MicroAPI::RegTensor<T> vd1;
    MicroAPI::RegTensor<T> vd2;
    MicroAPI::RegTensor<int32_t> nanIndex;
    MicroAPI::Duplicate(nanIndex, indexPadValue);                               // 用indexPadValue填充nanIndex，indexPadValue为-1
    MicroAPI::Compare<T, CMPMODE::NE>(nanMaskReg, src, src, maskAll);           // nan与任何值都不相等，当元素为nan时为true，存在nanMaskReg中
    MicroAPI::MaskNot(notNanMaskReg, nanMaskReg, maskAll);                      // 标记所有非nan值
    MicroAPI::Select(nanIndex, srcIndex, nanIndex, nanMaskReg);                 // 针对nan值，将窗口对应的原始索引位置写到nanIndex(select根据mask的比特位为1/0选取reg中的值)
    MicroAPI::ReduceMax(nanIndex, nanIndex, maskAll);                           // nanIndex存储的是最后一个nan的索引
    MicroAPI::ReduceMax(vd1, src, notNanMaskReg);                               // vd1存储非nan值中的最大值
    MicroAPI::Duplicate(vd2, vd1, maskAll);                                     // max value
    MicroAPI::Compare<T, CMPMODE::EQ>(notNanMaskReg, src, vd2, maskAll);        // 找到src中所有最大值对应的位置，存储到notNanMaskReg中
    MicroAPI::ReduceMin(dstIndex, srcIndex, notNanMaskReg);                     // 如果有多个最大值，取相同最大值中第一个索引位置

    // 全nan情况还需要再考虑细致一些
    MicroAPI::CompareScalar<int32_t, CMPMODE::NE>(nanMaskReg, nanIndex, indexPadValue, maskAll);
    MicroAPI::Select(dstIndex, nanIndex, dstIndex, nanMaskReg);
    MicroAPI::Duplicate(dstIndex, dstIndex, maskAll);
    MicroAPI::Compare<int32_t, CMPMODE::EQ>(notNanMaskReg, dstIndex, srcIndex, maskAll);
    MicroAPI::ReduceMax(dst, src, notNanMaskReg);

    // 确保最后输出最大值
    // all value in the kernel is -inf
    MicroAPI::CompareScalar<int32_t, CMPMODE::EQ>(notNanMaskReg, dstIndex, indexPadValue, maskAll);
    MicroAPI::Duplicate(nanIndex, static_cast<int32_t>(0));
    MicroAPI::Select(dstIndex, nanIndex, dstIndex, notNanMaskReg);
}

template <typename T1, typename TINDEX>
class MaxPool3DGradNCDHWBigKernel
{
public:
    __aicore__ inline MaxPool3DGradNCDHWBigKernel(TPipe* pipe,
                                                   const MaxPool3DGradNCDHWBigKernelTilingData* __restrict tiling)
        : pipe_(pipe), tilingData_(tiling){};
    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y);  // orig_y是输入的最大值
    __aicore__ inline void Process();

private:
    __aicore__ inline void CalcRealKernelSize(int64_t curIdx, int64_t& curkD, int64_t& curkH, int64_t& curkW, int64_t& curInOffset);
    template <bool SPLIT_KERNEL>
    __aicore__ inline void BaseCompute(int64_t beginIdx, int64_t endIdx, int64_t maxCount);
    template <typename T, bool SPLITKW, bool SPLITKHW, bool SPLITKDHW>
    __aicore__ inline void CalcRealIndex(MicroAPI::RegTensor<T>& resIndex, MicroAPI::RegTensor<int32_t>& index,
                                     int64_t curkW, int64_t curkH, int64_t inputH, int64_t inputW, int64_t offset);
    __aicore__ inline void CopyInCube(int64_t offset, int64_t blockLen, int64_t blockCount, int64_t loopCount);
    __aicore__ inline void CopyOut(int64_t curIdx);
    __aicore__ inline void NoSplitKernelProcess(int32_t localCurIdx, int64_t curkD, int64_t curkH, int64_t curkW, int64_t curInOffset,
                                                int64_t maxCount);
    __aicore__ inline void SplitKernelProcess(int32_t localCurIdx, int64_t curkD, int64_t curkH, int64_t curkW, int64_t curInOffset,
                                              int64_t maxCount);
    template <bool MERGE, bool SPLITKW, bool SPLITKHW, bool SPLITKDHW>
    __aicore__ inline void ComputeSingleBlock(int32_t localCurIdx, int64_t dataCount, int64_t offset, int64_t curkW, int64_t curkH);
    template <bool CLEAR>
    __aicore__ inline void InitOutBuffer(int32_t localCurIdx);
    template <bool SPLIT_KERNEL>
    __aicore__ inline void Backward(int64_t curIdx);
    __aicore__ inline int64_t min(int64_t a, int64_t b)
    {
        return (a > b) ? b : a;
    }

    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;     // 输出从GM -> ub -> VF,先不开doublebuffer
    TBuf<QuePosition::VECIN> gradBuf_;                  // 存储梯度值
    TBuf<QuePosition::VECIN> maxBuf_;                   // max从GM -> ub
    TBuf<QuePosition::VECOUT> indicesBuf_;              // 存储最大值索引
    TBuf<QuePosition::VECOUT> OutputBuf_;               // 预留和输入一样大小的空间，用于刷回GM，这个实际上就是输出y


    GlobalTensor<T1> xGm_;  // 输入的原始tensor
    GlobalTensor<T1> maxGm_;    // 输入的原始tensor的最大值
    GlobalTensor<T1> gradGm_;   // 反向填充的梯度值
    GlobalTensor<T1> yGm_;  // 最终输出

    const MaxPool3DGradNCDHWBigKernelTilingData* tilingData_;

    int64_t inDHW_ = 1;
    int64_t inHW_ = 1;
    int64_t outDHW_ = tilingData_->dOutput * tilingData_->hOutput * tilingData_->wOutput;
    int64_t outHW_ = tilingData_->hOutput * tilingData_->wOutput;
    int64_t curOriginD_ = 0;
    int64_t curOriginH_ = 0;
    int64_t curOriginW_ = 0;
    int64_t curOriginIndex_ = 0;
    int64_t beginIdx_ = 0;
    int64_t endIdx_ = 0;
};

template <typename T1, typename TINDEX>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y)
{
    inDHW_ = tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim;
    inHW_ = tilingData_->hInDim * tilingData_->wInDim;
    // 均匀分核，前blockTail个核多处理一个元素，其余核只处理blockFactor个元素，这里不切分的话怎么同时放入多个NC呢
    if (GetBlockIdx() < tilingData_->blockTail) {
        beginIdx_ = GetBlockIdx() * (tilingData_->blockFactor + 1);
        endIdx_ = beginIdx_ + tilingData_->blockFactor + 1;
    } else {
        beginIdx_ = GetBlockIdx() * tilingData_->blockFactor + tilingData_->blockTail;
        endIdx_ = beginIdx_ + tilingData_->blockFactor;
    }
    xGm_.SetGlobalBuffer((__gm__ T1*)orig_x);
    maxGm_.SetGlobalBuffer((__gm__ T1*)orig_y);
    gradGm_.SetGlobalBuffer((__gm__ T1*)grads);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);

    pipe_->InitBuffer(inputQue_, BUFFER_NUM, tilingData_->maxCount * sizeof(T1));
    pipe_->InitBuffer(maxBuf_, OUT_BUFFER_LEN * sizeof(T1));
    pipe_->InitBuffer(indicesBuf_, OUT_BUFFER_LEN * sizeof(TINDEX));
    pipe_->InitBuffer(gradBuf_, OUT_BUFFER_LEN * sizeof(T1));
    pipe_->InitBuffer(OutputBuf_, tilingData_->maxCount * sizeof(T1));
}

template <typename T1, typename TINDEX>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::Process()
{
    if (tilingData_->dKernel * tilingData_->hKernel * tilingData_->wKernel <= tilingData_->maxCount) {
        BaseCompute<false>(beginIdx_, endIdx_, tilingData_->maxCount);
        
    } else {
        BaseCompute<true>(beginIdx_, endIdx_, tilingData_->maxCount);
    }
}

// 计算输出窗口对应的实际输入的位置,这里看看能不能通过max去切分，如果不需要切分的话，这部分代码是不是可以不要
template <typename T1, typename TINDEX>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::CalcRealKernelSize(int64_t curIdx, int64_t& curkD, int64_t& curkH,
                                                                                    int64_t& curkW,
                                                                                    int64_t& curInOffset)
{
    if (tilingData_->isSigOut) {
        curInOffset = curIdx * inDHW_;
        curOriginIndex_ = 0;
        curkD = min(tilingData_->dKernel - tilingData_->dPad, tilingData_->dInDim);
        curkH = min(tilingData_->hKernel - tilingData_->hPad, tilingData_->hInDim);
        curkW = min(tilingData_->wKernel - tilingData_->wPad, tilingData_->wInDim);
        return;
    }
    int64_t curNc = curIdx / outDHW_;
    int64_t cur3D = curIdx - curNc * outDHW_;
    int64_t curDo = cur3D / outHW_;
    int64_t curHo = (cur3D - curDo * outHW_) / tilingData_->wOutput;
    int64_t curWo = (cur3D - curDo * outHW_) - curHo * tilingData_->wOutput;


    curOriginD_ = tilingData_->dStride * curDo - tilingData_->dPad;
    if (curOriginD_ < 0) {
        curkD = min(tilingData_->dKernel + curOriginD_, tilingData_->dInDim);
        curOriginD_ = 0;
    } else {
        curkD = min(tilingData_->dInDim - curOriginD_, tilingData_->dKernel);
    }
    curOriginH_ = tilingData_->hStride * curHo - tilingData_->hPad;
    if (curOriginH_ < 0) {
        curkH = min(tilingData_->hKernel + curOriginH_, tilingData_->hInDim);
        curOriginH_ = 0;
    } else {
        curkH = min(tilingData_->hInDim - curOriginH_, tilingData_->hKernel);
    }

    curOriginW_ = tilingData_->wStride * curWo - tilingData_->wPad;
    if (curOriginW_ < 0) {
        curkW = min(tilingData_->wKernel + curOriginW_, tilingData_->wInDim);
        curOriginW_ = 0;
    } else {
        curkW = min(tilingData_->wInDim - curOriginW_, tilingData_->wKernel);
    }
    curOriginIndex_ = curOriginD_ * inHW_ + curOriginH_ * tilingData_->wInDim + curOriginW_;
    curInOffset = curNc * inDHW_ + curOriginIndex_;
}

// 将窗口对应的局部索引最大值转换为内存中实际对应的最大值，由于需要在ub中将梯度填到最大值位置，所以需要这一步
template <typename T1, typename TINDEX>
template <typename T, bool SPLITKW, bool SPLITKHW, bool SPLITKDHW>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::CalcRealIndex(MicroAPI::RegTensor<T>& resIndex, MicroAPI::RegTensor<int32_t>& index,
                                     int64_t curkW, int64_t curkH, int64_t inputH, int64_t inputW, int64_t offset)  // resIndex：全局真实索引，index：窗口局部索引
{
    MicroAPI::MaskReg pregOneIndex = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::VL1>();   // VL1就代表一个值
    MicroAPI::RegTensor<T> indexCast;
    if constexpr (IsSameType<T, int64_t>::value) {
        MicroAPI::Cast<int64_t, int32_t, castB42B8>(indexCast, index, pregOneIndex);
    } else {
        MicroAPI::Copy(indexCast, index, pregOneIndex);
    }
    if constexpr (SPLITKDHW) {
        MicroAPI::RegTensor<T> hLen;
        MicroAPI::RegTensor<T> tempHW;
        MicroAPI::Duplicate(hLen, (T)curkH, pregOneIndex);
        MicroAPI::Muls(tempHW, hLen, curkW, pregOneIndex);
        MicroAPI::RegTensor<T> d;
        MicroAPI::Div(d, indexCast, tempHW, pregOneIndex);
        MicroAPI::RegTensor<T> prod;
        MicroAPI::Mul(prod, d, tempHW, pregOneIndex);
        MicroAPI::RegTensor<T> remainder;
        MicroAPI::Sub(remainder, indexCast, prod, pregOneIndex);
        MicroAPI::RegTensor<T> h;
        MicroAPI::RegTensor<T> wLen;
        MicroAPI::Duplicate(wLen, (T)curkW, pregOneIndex);
        MicroAPI::Div(h, remainder, wLen, pregOneIndex);
        MicroAPI::Muls(prod, h, (T)curkW, pregOneIndex);
        MicroAPI::RegTensor<T> w;
        MicroAPI::Sub(w, remainder, prod, pregOneIndex);
        MicroAPI::RegTensor<T> inputHW;
        MicroAPI::RegTensor<T> hReg;
        MicroAPI::Duplicate(hReg, (T)inputH, pregOneIndex);
        MicroAPI::Muls(inputHW, hReg, inputW, pregOneIndex);
        MicroAPI::RegTensor<T> dOffset;
        MicroAPI::Mul(dOffset, d, inputHW, pregOneIndex);
        MicroAPI::RegTensor<T> hOffset;
        MicroAPI::Muls(hOffset, h, inputW, pregOneIndex);
        MicroAPI::Adds(resIndex, dOffset, (T)offset, pregOneIndex);
        MicroAPI::Add(resIndex, resIndex, hOffset, pregOneIndex);
        MicroAPI::Add(resIndex, resIndex, w, pregOneIndex);
    }
    if constexpr (SPLITKHW) {
        MicroAPI::RegTensor<T> wLen;
        MicroAPI::RegTensor<T> v0;
        MicroAPI::RegTensor<T> v1;
        MicroAPI::Duplicate(wLen, (T)curkW, pregOneIndex);
        MicroAPI::Div(v0, indexCast, wLen, pregOneIndex);  
        MicroAPI::Muls(resIndex, v0, inputW, pregOneIndex);
        MicroAPI::Adds(resIndex, resIndex, (T)offset, pregOneIndex);
        MicroAPI::Mul(wLen, wLen, v0, pregOneIndex);
        MicroAPI::Sub(v0, indexCast, wLen, pregOneIndex);
        MicroAPI::Add(resIndex, resIndex, v0, pregOneIndex);
    }
    if constexpr (SPLITKW) {
        MicroAPI::Adds(resIndex, indexCast, (T)offset, pregOneIndex);
    }
}

template <typename T1, typename TINDEX>
template <bool SPLIT_KERNEL>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::BaseCompute(int64_t beginIdx, int64_t endIdx,
                                                                                 int64_t maxCount)
{
    int64_t curkD = 1;
    int64_t curkH = 1;
    int64_t curkW = 1;
    int64_t curInOffset = 0;

    for (int64_t idx = beginIdx; idx < endIdx; idx++) {
        CalcRealKernelSize(idx, curkD, curkH, curkW, curInOffset);  // 参数传入引用，实时更新curkD、curkH、curkW以及curInOffset
        constexpr int32_t maxLocalLen = OUT_BUFFER_LEN;
        int32_t localCurIdx = (idx - beginIdx) % maxLocalLen;
        if constexpr (SPLIT_KERNEL) {
            InitOutBuffer<true>(localCurIdx);
            SplitKernelProcess(localCurIdx, curkD, curkH, curkW, curInOffset, maxCount);
            // Backward<true>(idx);
        } else {
            InitOutBuffer<false>(localCurIdx);
            NoSplitKernelProcess(localCurIdx, curkD, curkH, curkW, curInOffset, maxCount);
            // Backward<false>(idx);
        }
        // 在这加一步，根据索引将grad写到y之后，通过copyout将其写回GM中
        CopyOut(idx);
    }
}

// 将输入从GM搬运到UB，这里应该还需要加上max和grad
template <typename T1, typename TINDEX>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::CopyInCube(int64_t offset, int64_t blockLen,
                                                                          int64_t blockCount, int64_t loopCount)
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    MultiCopyLoopInfo<THREE> loopInfo;
    loopInfo.loopSize[ZERO] = blockLen;
    loopInfo.loopSize[ONE] = blockCount;
    loopInfo.loopSize[TWO] = loopCount;

    loopInfo.loopSrcStride[ZERO] = ONE;
    loopInfo.loopSrcStride[ONE] = tilingData_->wInDim;
    loopInfo.loopSrcStride[TWO] = tilingData_->hInDim * tilingData_->wInDim;

    loopInfo.loopDstStride[ZERO] = ONE;
    loopInfo.loopDstStride[ONE] = blockLen;
    loopInfo.loopDstStride[TWO] = blockLen * blockCount;

    static constexpr MultiCopyConfig config = {false};
    MultiCopyParams<T1, THREE> paramsMain = {loopInfo};
    DataCopy<T1, THREE, config>(xLocal, xGm_[offset], paramsMain);
    inputQue_.EnQue(xLocal);
}

// 反向过程实现，主要是把grad刷新到y中，分切分和全载，以及还要是否存在overleap的情况，无overleap单点处理，有overleap将所有窗口都处理完再处理
template <typename T1, typename TINDEX>
template <bool SPLIT_KERNEL>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::Backward(int64_t curIdx)
{
    LocalTensor<TINDEX> indexLocal = indicesBuf_.Get<TINDEX>();
    LocalTensor<T1> gradLocal = gradBuf_.Get<T1>();
    LocalTensor<T1> outLocal = OutputBuf_.Get<T1>();
    int32_t idx = indexLocal.GetValue(curIdx);  // 取到正向算出的idx
    T1 grad = gradLocal.GetValue(curIdx);
    outLocal->SetValue(idx, grad);      // 这是无overleap的情况，单块算完直接把梯度刷回
}

// copyout需要将最终的输出y刷回GM中，而不是输出max和indices了
template <typename T1, typename TINDEX>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::CopyOut(int64_t curIdx)
{
    constexpr int32_t maxLocalLen = OUT_BUFFER_LEN;
    int32_t localCurIdx = (curIdx - beginIdx_) % maxLocalLen;

    if (localCurIdx == maxLocalLen - ONE || curIdx == endIdx_ - ONE) {  // 当存储到1024个元素或计算完最后一个窗口
        LocalTensor<T1> maxOutLocal = maxBuf_.Get<T1>();
        LocalTensor<TINDEX> indexLocal = indicesBuf_.Get<TINDEX>();
        LocalTensor<T1> OutLocal = outputBuf_.Get<T1>();

        DataCopyExtParams extParams;
        extParams.blockCount = ONE;
        extParams.blockLen = (localCurIdx + ONE) * sizeof(T1);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));  // MET3等V，等待计算完毕之后再搬出
        SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        // DataCopyPad(maxGm_[curIdx - localCurIdx], maxOutLocal, extParams);
        extParams.blockLen = (localCurIdx + ONE) * sizeof(TINDEX);
        DataCopyPad(yGm_[curIdx - localCurIdx], OutLocal, extParams);
    }
}

// 不需要切分的话应该不涉及是全载还是切分场景，这个还需要考虑
template <typename T1, typename TINDEX>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::NoSplitKernelProcess(int32_t localCurIdx,
                                                                                          int64_t curkD, int64_t curkH, int64_t curkW,
                                                                                          int64_t curInOffset,
                                                                                          int64_t maxCount)
{
    if (curkD * curkH * curkW == 0) {
        return;
    }
    CopyInCube(curInOffset, curkW, curkH, curkD);
    
    ComputeSingleBlock<false, false, false, true>(localCurIdx, curkD * curkH * curkW, curOriginIndex_, curkW, curkH);
}

template <typename T1, typename TINDEX>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::SplitKernelProcess(int32_t localCurIdx, int64_t curkD,
                                                                                        int64_t curkH, int64_t curkW,
                                                                                        int64_t curInOffset,
                                                                                        int64_t maxCount)
{
    if (curkD * curkH * curkW == 0) {
        return;
    }
    int64_t realIndex = 0;
    int64_t inputOffset = curInOffset;
    int64_t kernelOffset = curOriginIndex_;
    int64_t maxIndex = 0;

    if (curkH * curkW <= maxCount) {    // 切D
        int64_t dFactor = maxCount / (curkH * curkW);
        int64_t dLoops = (curkD + dFactor - 1) / dFactor;
        int64_t dTail = curkD - (dLoops - 1) * dFactor;
        for(int64_t dLoop = 0; dLoop < dLoops; dLoop++) {
            int64_t curdFactor = dLoop == dLoops - 1 ? dTail : dFactor;
            inputOffset = curInOffset + dLoop * dFactor * tilingData_->hInDim * tilingData_->wInDim;
            kernelOffset = curOriginIndex_ + dLoop * dFactor * tilingData_->hInDim * tilingData_->wInDim;
            CopyInCube(inputOffset, curkW, curkH, curdFactor);
            ComputeSingleBlock<true, false, false, true>(localCurIdx, curdFactor * curkH * curkW, kernelOffset, curkW, curkH);           
        }
    } else if(curkW <= maxCount) {  // 切H
        int64_t dLoops = curkD;
        int64_t hFactor = maxCount / curkW;
        int64_t hLoops = (curkH + hFactor - 1) / hFactor;
        int64_t hTail = curkH  - (hLoops - 1) * hFactor;
        for (int64_t dLoop = 0; dLoop < dLoops; dLoop++) {
            inputOffset = curInOffset + dLoop * tilingData_->hInDim * tilingData_->wInDim;
            kernelOffset = curOriginIndex_ + dLoop * tilingData_->hInDim * tilingData_->wInDim;
            for (int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
                int32_t curhFactor = hLoop == hLoops - 1 ? hTail : hFactor;
                CopyInCube(inputOffset, curkW, curhFactor, 1);
                ComputeSingleBlock<true, false, true, false>(localCurIdx, curkW * curhFactor, kernelOffset, curkW, curkH);
                inputOffset += hFactor * tilingData_->wInDim;
                kernelOffset += hFactor * tilingData_->wInDim;
            }
        } 
    } else {    // 切W
        int64_t dLoops = curkD;
        int64_t hLoops = curkH;
        int64_t wFactor = maxCount;
        int64_t wLoops = (curkW + wFactor - 1) / wFactor;
        int64_t wTail = curkW - (wLoops - 1) * wFactor;
        for (int64_t dLoop = 0; dLoop < dLoops; dLoop++) {
            for(int64_t hLoop = 0; hLoop < hLoops; hLoop++) {
                inputOffset = curInOffset + dLoop * tilingData_->hInDim * tilingData_->wInDim + hLoop * tilingData_->wInDim;
                kernelOffset = curOriginIndex_ + dLoop * tilingData_->hInDim * tilingData_->wInDim + hLoop * tilingData_->wInDim;
                for (int64_t wLoop = 0; wLoop < wLoops; wLoop++) {
                    int32_t curFactor = wLoop == wLoops - 1 ? wTail : wFactor;
                    CopyInCube(inputOffset, curFactor, 1, 1);
                    ComputeSingleBlock<true, true, false, false>(localCurIdx, curFactor, kernelOffset, curkW, curkH);
                    inputOffset += wFactor;
                    kernelOffset += wFactor;
                }
            }
        }
    }
}

// 初始化输出空间，这边应该还需要加上对于y上ub刷0的操作
template <typename T1, typename TINDEX>
template <bool CLEAR>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::InitOutBuffer(int32_t localCurIdx)
{
    // 仅在第一次初始化
    if (localCurIdx != 0) {
        return;
    }
    constexpr int32_t maxLocalLen = OUT_BUFFER_LEN;
    event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
    if constexpr (!CLEAR) {
        return;
    }
    // LocalTensor<T1> maxOutLocal = maxBuf_.Get<T1>();
    // __local_mem__ T1* dstAddr = (__local_mem__ T1*)maxOutLocal.GetPhyAddr();
    // constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(T1);
    // uint16_t repeatTimes = (maxLocalLen + static_cast<int64_t>(repeatElm) - 1) / static_cast<int64_t>(repeatElm);
    // LocalTensor<TINDEX> indexLocal = indicesBuf_.Get<TINDEX>();
    // __local_mem__ TINDEX* indexAddr = (__local_mem__ TINDEX*)indexLocal.GetPhyAddr();
    // constexpr uint32_t repeatIndexElm = platform::GetVRegSize() / sizeof(TINDEX);
    // uint16_t repeatIndexTimes = (maxLocalLen + static_cast<int64_t>(repeatIndexElm) - 1) / static_cast<int64_t>(repeatIndexElm);
    LocalTensor<T1> OutLocal = OutputBuf_.Get<T1>();
    __local_mem__ T1* OutAddr = (__local_mem__ T1*)OutLocal.GetPhyAddr();
    constexpr uint32_t repeatOutputElm = platform::GetVRegSize() / sizeof(T1);
    uint16_t repeatOutTimes = (maxLocalLen + static_cast<int64_t>(repeatOutputElm) - 1) / static_cast<int64_t>(repeatOutputElm);
    // uint32_t maxNum = maxLocalLen;
    // uint32_t indexNum = maxLocalLen;
    uint32_t outputNum = maxLocalLen;   // 这里不是maxLocalLen，而是输入的总数据量
    // TINDEX defaultIndex = -1;
    T1 defaultOutput = 0;
    __VEC_SCOPE__
    {
        // MicroAPI::RegTensor<T1> v0;
        // SetAllNegInfReg<T1>(v0);
        // for (uint16_t i = 0; i < repeatTimes; i++) {
        //     MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<T1>(maxNum);
        //     MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T1>(i, repeatElm);
        //     MicroAPI::DataCopy(dstAddr, v0, offsetReg, p0);
        // }
        // MicroAPI::RegTensor<TINDEX> v1;
        // MicroAPI::Duplicate(v1, defaultIndex);
        // for (uint16_t i = 0; i < repeatIndexTimes; i++) {
        //     MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<TINDEX>(indexNum);
        //     MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<TINDEX>(i, repeatIndexElm);
        //     MicroAPI::DataCopy(indexAddr, v1, offsetReg, p0);
        // }
        MicroAPI::RegTensor<T1> v0;
        MicroAPI::Duplicate(v0, defaultOutput);
        for (uint16_t i = 0; i < repeatOutTimes; i++) {
            MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<T1>(outputNum);
            MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T1>(i, repeatOutputElm);
            MicroAPI::DataCopy(OutAddr, v0, offsetReg, p0);
        }
    }
}

// 计算单块，如果没有切分场景的话应该也是不需要merge的，同时逻辑也得改
template <typename T1, typename TINDEX>
template <bool MERGE, bool SPLITKW, bool SPLITKHW, bool SPLITKDHW>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, TINDEX>::ComputeSingleBlock(int32_t localCurIdx,
                                                                                   int64_t dataCount, int64_t offset,
                                                                                   int64_t curkW, int64_t curkH)
{
    LocalTensor<T1> maxOutLocal = maxBuf_.Get<T1>();    // 反向不需要输出最大值
    LocalTensor<TINDEX> indexLocal = indicesBuf_.Get<TINDEX>();
    LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
    union {
        T1 f;
        unsigned int i;
    } minValue;
    minValue.i = FLOAT32_NEG_INF;   // 针对补pad场景，pad中的填充值都应该是-inf
    __local_mem__ T1* xLocalAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
    __local_mem__ T1* MaxLocalAddr = (__local_mem__ T1*)maxOutLocal.GetPhyAddr();
    __local_mem__ TINDEX* indexLocalAddr = (__local_mem__ TINDEX*)indexLocal.GetPhyAddr();
    constexpr int32_t padIndex = -1;

    constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(T1);    // 寄存器一次能够处理256B，32字节
    uint16_t repeatTimes = (dataCount + repeatElm - 1) / repeatElm;         // 需要多少次向量加载才能处理完所有数据
    uint32_t num = repeatTimes * repeatElm;
    uint32_t padNum = num - dataCount;                                      // 需要补齐的pad数，为了32字节对齐
    TINDEX inputW = tilingData_->wInDim;
    TINDEX inputH = tilingData_->hInDim;
    __VEC_SCOPE__
    {
        SetNegInfLocalMem<T1>(xLocalAddr, padNum, dataCount);   // dataCount为offset，从xLocalAddr + dataCount补padNum个-inf
        MicroAPI::RegTensor<T1> vd0;
        MicroAPI::RegTensor<T1> res;
        MicroAPI::RegTensor<T1> maximum;
        MicroAPI::RegTensor<int32_t> resIndex;
        MicroAPI::RegTensor<int32_t> index;
        MicroAPI::MaskReg cmpMaskNanReg;
        MicroAPI::MaskReg cmpMaskReg;
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg pregzero = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::VL1>();
        // LoadOneNum<T1, T1>(MaxLocalAddr, maximum, pregzero, localCurIdx);   // 从max的ub中加载一个数到reg

        MicroAPI::Duplicate(resIndex, padIndex);    // resIndex = -1， res为-inf
        MicroAPI::Duplicate(res, minValue.f);
        MicroAPI::Arange(index, 0);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<T1>(num);                   // 计算完之后自动更新32字节
            MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T1>(i, repeatElm);   // 步长
            LoadOneRegTensor<T1>(xLocalAddr, vd0, p0, offset);                      // 从xLocalAddr一次搬入repeatElm个元素到vd0
            MicroAPI::Compare<T1, CMPMODE::NE>(cmpMaskNanReg, vd0, vd0, maskAll);   // 判断vd0是否为nan值，nan值和任何值都不相等，是nan值cmpMaskNanReg为1，相等为0
            MicroAPI::Compare<T1, CMPMODE::GT>(cmpMaskReg, vd0, res, maskAll);      // 判断vd0是否大于res，
            MicroAPI::MaskXor(cmpMaskReg, cmpMaskReg, cmpMaskNanReg, maskAll);      // 将cmpMaskReg和cmpMaskNanReg按位进行异或运算，得到新的reg
            MicroAPI::Select(res, vd0, res, cmpMaskReg);                            // 根据cmpMaskReg的比特位，选取vd0或res中对应位置的数（为1选取vd0， 为0选取res）
            MicroAPI::Select(resIndex, index, resIndex, cmpMaskReg);
            MicroAPI::Adds(index, index, repeatElm, maskAll);                       // 更新index
        }
        GetMaxAndIndex<T1>(res, index, res, resIndex, padIndex);
        MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::VL1>();
        MicroAPI::RegTensor<TINDEX> realResIndex;
        CalcRealIndex<TINDEX, SPLITKW, SPLITKHW, SPLITKDHW>(realResIndex, index, curkW, curkH, inputH, inputW, offset);
        if constexpr (MERGE) {
            MergeMaxAndIndex<T1, T1, TINDEX>(res, realResIndex, MaxLocalAddr, indexLocalAddr, localCurIdx, padIndex);   // 这个merge是干啥的
        }
        StoreOneNum<TINDEX, TINDEX>(indexLocalAddr, realResIndex, pregOne, localCurIdx);
        // StoreOneNum<T1, T1>(MaxLocalAddr, res, pregOne, localCurIdx);
    }
    inputQue_.FreeTensor<T1>(xLocal);
}
}
#endif // MAX_POOL3D_GRAD_BIG_KERNEL_H_

