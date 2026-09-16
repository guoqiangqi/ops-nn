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
 * \file max_pool3d_grad_ndhwc_big_kernel.h
 * \brief NDHWC Big Kernel 正向实现（逐输出位置 MaxPool + argmax，继承 backward base）
 *
 * 一次处理一个重算输出位置 (n, dOut, hOut, wOut) 的完整 kernel 窗口（含全部 C 通道）：
 *  - 重算区间 [o0, o1) 由基类 ScalarCompute 的 NCDHW PStart/PEnd 给出（重算数 N'）
 *  - CopyInWindow: UB 布局 [curKD][curKH][curKW][cAligned]，每行 = W×C 连续（C 对齐填充）
 *  - ComputeSingleArgmaxVF: lane = C 通道向量化，行循环 = kD*kH*kW 个窗口位置，
 *    per-lane 跟踪 D/H/W 坐标；argmax 为输入空间 DHW 线性索引（不含 C），
 *    按 dense [pos][C] 布局写入 argmaxBuff_
 *  - 窗口占用 > maxCount_ 时沿 D → H → W 分块（防御路径，当前 tiling 下 NoSplit 恒成立），
 *    跨块结果经 maxValBuf_（per-c 最大值，T 域）+ argmaxBuf_（per-c 索引）MERGE
 *
 * 向量体拆分为 __simd_vf__ 纯参数函数（不访问成员、不使用 __VEC_SCOPE__），
 * __aicore__ 函数只做编排（循环 / 队列 / 指针 / 标量）。
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H

#include "max_pool3d_grad_ndhwc_impl_scatter.h"

namespace MaxPool3DGradNDHWCNameSpace {

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCBigKernel : public MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE> {
    using Base = MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>;

public:
    __aicore__ inline MaxPool3DGradNDHWCBigKernel() {}

    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
                                const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

    // 引入基类 protected 成员（dependent base 需显式引入后方可无限定访问）
    using Base::tilingData_;
    using Base::blockIdx_;
    using Base::curCoreProcessNum_;
    using Base::nAxisIndex_;
    using Base::nOutputActual_;
    using Base::cOutputActual_;
    using Base::dArgmaxActual_;
    using Base::hArgmaxActual_;
    using Base::wArgmaxActual_;
    using Base::dArgmaxActualStart_;
    using Base::hArgmaxActualStart_;
    using Base::wArgmaxActualStart_;
    using Base::cAxisGradOffset_;
    using Base::cAligned_;
    using Base::cDim_;
    using Base::vlT2_;
    using Base::argmaxBufferSize_;
    using Base::argmaxBuff_;
    using Base::helpBuf_;
    using Base::gradGm_;
    using Base::yGm_;
    using Base::gradQue_;
    using Base::outputQue_;
    using Base::BLOCK_SIZE;
    using Base::V_REG_SIZE;

private:
    // 大 kernel 正向方法
    __aicore__ inline void ForwardBigKernel();
    __aicore__ inline void CalcKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx,
                                          int64_t& curKD, int64_t& curKH, int64_t& curKW,
                                          int64_t& curInOffset, int64_t& curOriginIndex);
    __aicore__ inline void NoSplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW,
                                                int64_t curInOffset, int64_t curOriginIndex,
                                                int64_t argmaxOffset);
    __aicore__ inline void CopyInWindow(int64_t curInOffset, int64_t curKD, int64_t curKH, int64_t curKW);
    __aicore__ inline void InitMergeBuffer(int64_t argmaxOffset, int64_t curOriginIndex);
    __aicore__ inline void SplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW,
                                              int64_t curInOffset, int64_t curOriginIndex,
                                              int64_t argmaxOffset);
    template <bool MERGE>
    __aicore__ inline void ComputeSingleArgmax(int64_t curKD, int64_t curKH, int64_t curKW,
                                               int64_t curInOffset, int64_t curOriginIndex,
                                               int64_t argmaxOffset);
    // 大 kernel 向量体（VF 纯参数，不访问成员）
    __simd_vf__ inline void InitMergeBufferVF(
        __ubuf__ T* maxValAddr, __ubuf__ INDEX_T* argmaxAddr, uint32_t C, int32_t curOriginIndex);
    __simd_vf__ inline void ComputeSingleArgmaxVF(
        __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, __ubuf__ T* maxValAddr,
        uint16_t kd, uint16_t kh, uint16_t kw, uint16_t cAligned, uint32_t C,
        int32_t od, int32_t oh, int32_t ow,
        int32_t dDil, int32_t hDil, int32_t wDil,
        int32_t hwIn, int32_t wIn, uint32_t doMerge);

    TPipe pipe_;
    GlobalTensor<T> xGm_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    // MERGE 缓冲：per-c 跨块最大值（T 域）
    TBuf<TPosition::VECCALC> maxValBuf_;
    int64_t maxCount_ = 0;
};

// ==================== Init / Process ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Init(
    GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
    const Pool3DGradNDHWCTilingData& tilingData)
{
    (void)origY;
    Base::ParseTilingData(tilingData);

    Base::blockIdx_ = GetBlockIdx();
    if (Base::blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }
    Base::curCoreProcessNum_ = (Base::blockIdx_ + 1 == tilingData_.base.usedCoreNum) ?
                               tilingData_.base.tailCoreProcessNum : tilingData_.base.normalCoreProcessNum;

    xGm_.SetGlobalBuffer((__gm__ T*)origX);
    Base::gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    Base::yGm_.SetGlobalBuffer((__gm__ T*)y);

    // 单窗口 input buffer（inputBufferSize = kernelVolume * cAligned）
    pipe_.InitBuffer(inputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.inputBufferSize));
    // MERGE 缓冲：per-c 跨块最大值（T 域），仅窗口超限时使用
    int64_t blockElems = BLOCK_SIZE / sizeof(T);
    int64_t cAlignedMax = (tilingData_.cOutputInner + blockElems - 1) / blockElems * blockElems;
    int64_t mergeBufSize = (cAlignedMax * static_cast<int64_t>(sizeof(T)) > MERGE_BUF_ALIGN)
                               ? cAlignedMax * static_cast<int64_t>(sizeof(T))
                               : static_cast<int64_t>(MERGE_BUF_ALIGN);
    pipe_.InitBuffer(maxValBuf_, static_cast<uint32_t>(mergeBufSize));

    pipe_.InitBuffer(Base::argmaxBuff_, tilingData_.base.argmaxBufferSize);
    pipe_.InitBuffer(Base::helpBuf_, HELP_BUFFER);
    pipe_.InitBuffer(Base::gradQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.gradBufferSize));
    pipe_.InitBuffer(Base::outputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.outputBufferSize));

    maxCount_ = tilingData_.base.inputBufferSize / sizeof(T);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Process()
{
    if (Base::blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < Base::curCoreProcessNum_; ++loopNum) {
        Base::ScalarCompute(loopNum);

        // 重算区间为空：该 tile 的 y 位置无覆盖输出窗口，直接清零
        if (dArgmaxActual_ == 0 || hArgmaxActual_ == 0 || wArgmaxActual_ == 0) {
            Base::ProcessNoArgmaxBlock();
            continue;
        }

        ForwardBigKernel();

        Base::CopyInGrad();
        Base::Backward();
        Base::CopyOut();
    }
}

// ==================== ForwardBigKernel ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardBigKernel()
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    Duplicate(argmaxLocal, INDEX_T(-1), argmaxBufferSize_ / sizeof(INDEX_T));
    PipeBarrier<PIPE_ALL>();

    const int64_t tileHW = hArgmaxActual_ * wArgmaxActual_;
    const int64_t tileDHW = dArgmaxActual_ * tileHW;

    for (int64_t n = 0; n < nOutputActual_; ++n) {
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; ++dIdx) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; ++hIdx) {
                for (int64_t wIdx = 0; wIdx < wArgmaxActual_; ++wIdx) {
                    int64_t curKD = 0;
                    int64_t curKH = 0;
                    int64_t curKW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSize(n, dIdx, hIdx, wIdx, curKD, curKH, curKW, curInOffset, curOriginIndex);
                    if (curKD <= 0 || curKH <= 0 || curKW <= 0) {
                        continue;
                    }

                    // argmax dense [n][d'][h'][w'][C] 的 pos 平面偏移（d'/h'/w' 为重算数）
                    const int64_t argmaxOffset = n * tileDHW + dIdx * tileHW +
                                                 hIdx * wArgmaxActual_ + wIdx;

                    // 窗口占用（含 C 对齐填充）不超过单窗口缓冲则整窗处理
                    if (curKD * curKH * curKW * cAligned_ <= maxCount_) {
                        NoSplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex, argmaxOffset);
                    } else {
                        SplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex, argmaxOffset);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}

// ==================== CalcKernelSize ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CalcKernelSize(
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx,
    int64_t& curKD, int64_t& curKH, int64_t& curKW,
    int64_t& curInOffset, int64_t& curOriginIndex)
{
    // base.dOutput/hOutput/wOutput 即 orig_x 的空间维
    const int64_t dIn = tilingData_.base.dOutput;
    const int64_t hIn = tilingData_.base.hOutput;
    const int64_t wIn = tilingData_.base.wOutput;

    const int64_t nAbs = nAxisIndex_ * tilingData_.base.highAxisInner + nIdx;
    // 重算输出的绝对坐标（前向输出空间）
    const int64_t doAbs = dArgmaxActualStart_ + dIdx;
    const int64_t hoAbs = hArgmaxActualStart_ + hIdx;
    const int64_t woAbs = wArgmaxActualStart_ + wIdx;

    // 窗口起点（回退前向 pad），裁剪到输入边界
    int64_t od = doAbs * tilingData_.base.dStride - tilingData_.base.padD;
    curKD = tilingData_.base.dKernel;
    if (od < 0) {
        curKD += od;
        od = 0;
    }
    if (od + curKD > dIn) {
        curKD = dIn - od;
    }

    int64_t oh = hoAbs * tilingData_.base.hStride - tilingData_.base.padH;
    curKH = tilingData_.base.hKernel;
    if (oh < 0) {
        curKH += oh;
        oh = 0;
    }
    if (oh + curKH > hIn) {
        curKH = hIn - oh;
    }

    int64_t ow = woAbs * tilingData_.base.wStride - tilingData_.base.padW;
    curKW = tilingData_.base.wKernel;
    if (ow < 0) {
        curKW += ow;
        ow = 0;
    }
    if (ow + curKW > wIn) {
        curKW = wIn - ow;
    }

    // argmax 值：输入空间 DHW 线性索引（不含 C）；窗口已裁剪，坐标恒有效
    curOriginIndex = (od * hIn + oh) * wIn + ow;

    // GM 偏移（NDHWC：C 最内层；定位到 tile 的 C 切片 + 窗口起点）
    curInOffset = nAbs * dIn * hIn * wIn * cDim_ +
                  (od * hIn + oh) * wIn * cDim_ +
                  ow * cDim_ +
                  cAxisGradOffset_;
}

// ==================== CopyInWindow ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInWindow(
    int64_t curInOffset, int64_t curKD, int64_t curKH, int64_t curKW)
{
    LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();
    const int64_t C = cOutputActual_;
    const int64_t strideH = tilingData_.base.wOutput * cDim_;
    const int64_t strideD = tilingData_.base.hOutput * strideH;

    // W 方向连续段 = C 元素；GM 中相邻 W 位置间隔 cDim_（仅 tile 的 C 切片有效）
    DataCopyExtParams copyParam;
    copyParam.blockCount = static_cast<uint16_t>(curKW);
    copyParam.blockLen = static_cast<uint32_t>(C * sizeof(T));
    copyParam.srcStride = static_cast<uint32_t>((cDim_ - C) * sizeof(T));
    copyParam.dstStride = 0;
    copyParam.rsv = 0;

    // UB 布局 [curKD][curKH][curKW][cAligned]
    LoopModeParams loopParam;
    loopParam.loop1Size = static_cast<uint16_t>(curKH);
    loopParam.loop1SrcStride = static_cast<uint32_t>(strideH * sizeof(T));
    loopParam.loop1DstStride = static_cast<uint32_t>(curKW * cAligned_ * sizeof(T));
    loopParam.loop2Size = static_cast<uint16_t>(curKD);
    loopParam.loop2SrcStride = static_cast<uint32_t>(strideD * sizeof(T));
    loopParam.loop2DstStride = static_cast<uint32_t>(curKH * curKW * cAligned_ * sizeof(T));

    if (nAxisIndex_ == 0 && this->cAxisIndex_ == 0 && this->dAxisIndex_ == 0 && this->hAxisIndex_ == 0 &&
        this->wAxisIndex_ == 0) {
        AscendC::PRINTF("[CWIN] kd=%d kh=%d kw=%d C=%d cDim=%d cAligned=%d inOff=%d\n",
                        (int32_t)curKD, (int32_t)curKH, (int32_t)curKW, (int32_t)C, (int32_t)cDim_,
                        (int32_t)cAligned_, (int32_t)curInOffset);
        AscendC::PRINTF("[CWIN] blockCount=%d blockLen=%d srcStride=%d dstStride=%d loop1Size=%d l1Src=%d l1Dst=%d loop2Size=%d l2Src=%d l2Dst=%d\n",
                        (int32_t)copyParam.blockCount, (int32_t)copyParam.blockLen,
                        (int32_t)copyParam.srcStride, (int32_t)copyParam.dstStride,
                        (int32_t)loopParam.loop1Size, (int32_t)loopParam.loop1SrcStride, (int32_t)loopParam.loop1DstStride,
                        (int32_t)loopParam.loop2Size, (int32_t)loopParam.loop2SrcStride, (int32_t)loopParam.loop2DstStride);
    }

    SetLoopModePara(loopParam, DataCopyMVType::OUT_TO_UB);
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyPad(xLocal, xGm_[curInOffset], copyParam, padExtParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
}

// ==================== NoSplitKernelProcess ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::NoSplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW,
    int64_t curInOffset, int64_t curOriginIndex,
    int64_t argmaxOffset)
{
    CopyInWindow(curInOffset, curKD, curKH, curKW);
    ComputeSingleArgmax<false>(curKD, curKH, curKW, curInOffset, curOriginIndex, argmaxOffset);
}

// ==================== SplitKernelProcess ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::SplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW,
    int64_t curInOffset, int64_t curOriginIndex,
    int64_t argmaxOffset)
{
    InitMergeBuffer(argmaxOffset, curOriginIndex);

    if (curKW <= 0 || curKH <= 0 || curKD <= 0 || maxCount_ <= 0) {
        return;
    }

    const int64_t dPlaneIn = tilingData_.base.hOutput * tilingData_.base.wOutput * cDim_;
    const int64_t dPlaneIdx = tilingData_.base.hOutput * tilingData_.base.wOutput;

    if (curKH * curKW * cAligned_ <= maxCount_) {
        // === CASE A: 沿 D 分块 ===
        const int64_t dFactor = maxCount_ / (curKH * curKW * cAligned_);
        const int64_t dLoops = (curKD + dFactor - 1) / dFactor;
        const int64_t dTail = curKD - (dLoops - 1) * dFactor;

        int64_t inputOffset = curInOffset;
        int64_t kernelOffset = curOriginIndex;
        for (int64_t dLoop = 0; dLoop < dLoops; ++dLoop) {
            const int64_t curDFactor = (dLoop == dLoops - 1) ? dTail : dFactor;
            CopyInWindow(inputOffset, curDFactor, curKH, curKW);
            ComputeSingleArgmax<true>(curDFactor, curKH, curKW, inputOffset, kernelOffset, argmaxOffset);
            inputOffset += curDFactor * dPlaneIn;
            kernelOffset += curDFactor * dPlaneIdx;
        }
    } else if (curKW * cAligned_ <= maxCount_) {
        // === CASE B: 沿 H 分块（外层 D 循环 + 内层 H 分块）===
        const int64_t hFactor = maxCount_ / (curKW * cAligned_);
        const int64_t hLoops = (curKH + hFactor - 1) / hFactor;
        const int64_t hTail = curKH - (hLoops - 1) * hFactor;

        for (int64_t dLoop = 0; dLoop < curKD; ++dLoop) {
            int64_t inputOffset = curInOffset + dLoop * dPlaneIn;
            int64_t kernelOffset = curOriginIndex + dLoop * dPlaneIdx;
            for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                const int64_t curHFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                CopyInWindow(inputOffset, 1, curHFactor, curKW);
                ComputeSingleArgmax<true>(1, curHFactor, curKW, inputOffset, kernelOffset, argmaxOffset);
                inputOffset += curHFactor * tilingData_.base.wOutput * cDim_;
                kernelOffset += curHFactor * tilingData_.base.wOutput;
            }
        }
    } else {
        // === CASE C: 沿 W 分块（逐行加载）===
        const int64_t wFactor = maxCount_ / cAligned_;
        const int64_t wLoops = (curKW + wFactor - 1) / wFactor;
        const int64_t wTail = curKW - (wLoops - 1) * wFactor;

        for (int64_t dLoop = 0; dLoop < curKD; ++dLoop) {
            for (int64_t hLoop = 0; hLoop < curKH; ++hLoop) {
                int64_t inputOffset = curInOffset + dLoop * dPlaneIn + hLoop * tilingData_.base.wOutput * cDim_;
                int64_t kernelOffset = curOriginIndex + dLoop * dPlaneIdx + hLoop * tilingData_.base.wOutput;
                for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                    const int64_t curWFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                    CopyInWindow(inputOffset, 1, 1, curWFactor);
                    ComputeSingleArgmax<true>(1, 1, curWFactor, inputOffset, kernelOffset, argmaxOffset);
                    inputOffset += curWFactor * cDim_;
                    kernelOffset += curWFactor;
                }
            }
        }
    }
}

// ==================== InitMergeBuffer ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitMergeBufferVF(
    __ubuf__ T* maxValAddr, __ubuf__ INDEX_T* argmaxAddr, uint32_t C, int32_t curOriginIndex)
{
    Reg::RegTensor<T> negReg;
    PoolUtils::Compute::DuplicateNegInfRegVF<T>(negReg);
    Reg::MaskReg pC = Reg::UpdateMask<T>(C);
    Reg::StoreAlign(maxValAddr, negReg, pC);

    Reg::RegTensor<INDEX_T> initIdx;
    Reg::Duplicate(initIdx, static_cast<INDEX_T>(curOriginIndex));
    Reg::MaskReg pIdx = Reg::UpdateMask<INDEX_T>(C);
    Reg::StoreAlign(argmaxAddr, initIdx, pIdx);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitMergeBuffer(
    int64_t argmaxOffset, int64_t curOriginIndex)
{
    __ubuf__ T* maxValAddr = (__ubuf__ T*)maxValBuf_.Get<T>().GetPhyAddr();
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.template Get<INDEX_T>().GetPhyAddr() +
                                   argmaxOffset * cOutputActual_;
    InitMergeBufferVF(maxValAddr, argmaxAddr, static_cast<uint32_t>(cOutputActual_),
                      static_cast<int32_t>(curOriginIndex));
    PipeBarrier<PIPE_ALL>();
}

// ==================== ComputeSingleArgmax ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeSingleArgmaxVF(
    __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, __ubuf__ T* maxValAddr,
    uint16_t kd, uint16_t kh, uint16_t kw, uint16_t cAligned, uint32_t C,
    int32_t od, int32_t oh, int32_t ow,
    int32_t dDil, int32_t hDil, int32_t wDil,
    int32_t hwIn, int32_t wIn, uint32_t doMerge)
{
    Reg::RegTensor<T> res;
    Reg::RegTensor<T> vd0;
    Reg::RegTensor<T> lastRes;
    Reg::RegTensor<INDEX_T> dRes, hRes, wRes, idxRes, tmpIdx, candReg, lastIdx;

    Reg::MaskReg allMaskIdx = Reg::CreateMask<INDEX_T, Reg::MaskPattern::ALL>();
    Reg::MaskReg pC = Reg::UpdateMask<T>(C);
    Reg::MaskReg pIdx = Reg::UpdateMask<INDEX_T>(C);
    Reg::MaskReg gtMask, neMask;

    PoolUtils::Compute::DuplicateNegInfRegVF<T>(res);
    Reg::Duplicate(dRes, static_cast<INDEX_T>(od));
    Reg::Duplicate(hRes, static_cast<INDEX_T>(oh));
    Reg::Duplicate(wRes, static_cast<INDEX_T>(ow));

    // 行循环：窗口位置 row = (d*kH + h)*kW + w，每行 LoadAlign 一组 C 通道
    for (uint16_t d = 0; d < kd; d++) {
        for (uint16_t h = 0; h < kh; h++) {
            for (uint16_t w = 0; w < kw; w++) {
                const uint16_t row = static_cast<uint16_t>(d * kh * kw + h * kw + w);
                Reg::LoadAlign(vd0, xAddr + static_cast<int64_t>(row) * cAligned);

                // NaN 感知比较：gt = (vd0 > res) | isnan(vd0)
                Reg::Compare<T, CMPMODE::GT>(gtMask, vd0, res, pC);
                Reg::Compare<T, CMPMODE::NE>(neMask, vd0, vd0, pC);
                Reg::MaskOr(gtMask, gtMask, neMask, pC);

                // per-lane 更新 D/H/W 坐标（候选 = 窗口起点 + tap 偏移）
                if constexpr (sizeof(INDEX_T) / sizeof(T) == 1) {
                    Reg::Duplicate(candReg, static_cast<INDEX_T>(od + d * dDil));
                    Reg::Select(dRes, candReg, dRes, gtMask);
                    Reg::Duplicate(candReg, static_cast<INDEX_T>(oh + h * hDil));
                    Reg::Select(hRes, candReg, hRes, gtMask);
                    Reg::Duplicate(candReg, static_cast<INDEX_T>(ow + w * wDil));
                    Reg::Select(wRes, candReg, wRes, gtMask);
                } else {
                    Reg::MaskReg gtMaskUnpack;
                    Reg::UnPack(gtMaskUnpack, gtMask);
                    Reg::Duplicate(candReg, static_cast<INDEX_T>(od + d * dDil));
                    Reg::Select(dRes, candReg, dRes, gtMaskUnpack);
                    Reg::Duplicate(candReg, static_cast<INDEX_T>(oh + h * hDil));
                    Reg::Select(hRes, candReg, hRes, gtMaskUnpack);
                    Reg::Duplicate(candReg, static_cast<INDEX_T>(ow + w * wDil));
                    Reg::Select(wRes, candReg, wRes, gtMaskUnpack);
                }

                Reg::Max(res, res, vd0, pC);
            }
        }
    }

    // 组合 DHW 线性索引（不含 C）
    Reg::Muls(idxRes, dRes, static_cast<INDEX_T>(hwIn), allMaskIdx);
    Reg::Muls(tmpIdx, hRes, static_cast<INDEX_T>(wIn), allMaskIdx);
    Reg::Add(idxRes, idxRes, tmpIdx, allMaskIdx);
    Reg::Add(idxRes, idxRes, wRes, allMaskIdx);

    if (doMerge) {
        // per-c 回读上一块结果（T 域最大值 + DHW 索引），NaN 感知合并
        Reg::LoadAlign(lastRes, maxValAddr);
        Reg::LoadAlign(lastIdx, argmaxAddr);
        Reg::Compare<T, CMPMODE::GT>(gtMask, res, lastRes, pC);
        Reg::Compare<T, CMPMODE::NE>(neMask, res, res, pC);
        Reg::MaskOr(gtMask, gtMask, neMask, pC);
        Reg::Select(res, res, lastRes, gtMask);
        if constexpr (sizeof(INDEX_T) / sizeof(T) == 1) {
            Reg::Select(idxRes, idxRes, lastIdx, gtMask);
        } else {
            Reg::MaskReg selMaskUnpack;
            Reg::UnPack(selMaskUnpack, gtMask);
            Reg::Select(idxRes, idxRes, lastIdx, selMaskUnpack);
        }
        // load(argmaxAddr) 与 store(argmaxAddr) 之间的内存序屏障
        Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
        Reg::StoreAlign(maxValAddr, res, pC);
    }

    Reg::StoreAlign(argmaxAddr, idxRes, pIdx);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
template <bool MERGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeSingleArgmax(
    int64_t curKD, int64_t curKH, int64_t curKW,
    int64_t curInOffset, int64_t curOriginIndex, int64_t argmaxOffset)
{
    LocalTensor<T> xLocal = inputQue_.DeQue<T>();
    __ubuf__ T* xAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.template Get<INDEX_T>().GetPhyAddr() +
                                   argmaxOffset * cOutputActual_;
    __ubuf__ T* maxValAddr = (__ubuf__ T*)maxValBuf_.Get<T>().GetPhyAddr();
    (void)curInOffset;

    const int64_t hIn = tilingData_.base.hOutput;
    const int64_t wIn = tilingData_.base.wOutput;

    // 窗口起点绝对坐标（标量分解）
    const int32_t od = static_cast<int32_t>(curOriginIndex / (hIn * wIn));
    const int32_t oh = static_cast<int32_t>((curOriginIndex % (hIn * wIn)) / wIn);
    const int32_t ow = static_cast<int32_t>(curOriginIndex % wIn);

    ComputeSingleArgmaxVF(xAddr, argmaxAddr, maxValAddr,
                          static_cast<uint16_t>(curKD), static_cast<uint16_t>(curKH),
                          static_cast<uint16_t>(curKW), static_cast<uint16_t>(cAligned_),
                          static_cast<uint32_t>(cOutputActual_),
                          od, oh, ow,
                          static_cast<int32_t>(tilingData_.base.dilationD),
                          static_cast<int32_t>(tilingData_.base.dilationH),
                          static_cast<int32_t>(tilingData_.base.dilationW),
                          static_cast<int32_t>(hIn * wIn), static_cast<int32_t>(wIn),
                          MERGE ? 1U : 0U);

    PipeBarrier<PIPE_ALL>();
    inputQue_.FreeTensor(xLocal);
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H
