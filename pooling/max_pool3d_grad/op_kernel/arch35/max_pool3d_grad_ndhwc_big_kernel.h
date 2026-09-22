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
 * @file max_pool3d_grad_ndhwc_big_kernel.h
 * @brief NDHWC MaxPool3DGrad 大 kernel 模板（kv>=128）
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_

#include "max_pool3d_grad_ndhwc_impl_scatter.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"

namespace MaxPool3DGradNDHWCNameSpace {

// 大 kernel: 每核认领若干 y-tile, 每 tile 两阶段:
//   ①前向: 重算与本 tile 相交的 pooled 窗口 argmax, 产出梯度路由表 argmaxBuff_;
//   ②反向: 按路由表把 grad 投递到 y 对应位置并累加(反向实现在共用基类 BackwardBase)。
// 模板参数: T=数据类型; INDEX_T=argmax 索引类型(恒 int32);
//           IS_CHECK_RANGE=出界坐标掩蔽(tile 切分下窗口 argmax 可能落在隔壁 tile)。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCBigKernel : public MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE> {
    using Base = MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>;

public:
    __aicore__ inline MaxPool3DGradNDHWCBigKernel() {}

    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
                                const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

    // dependent base 成员需显式引入
    using Base::argmaxBuff_;
    using Base::argmaxBufferSize_;
    using Base::blockIdx_;
    using Base::cAligned_;
    using Base::cAxisGradOffset_;
    using Base::cDim_;
    using Base::cOutputActual_;
    using Base::curCoreProcessNum_;
    using Base::dArgmaxActual_;
    using Base::dArgmaxActualStart_;
    using Base::hArgmaxActual_;
    using Base::hArgmaxActualStart_;
    using Base::helpBuf_;
    using Base::nAxisIndex_;
    using Base::nOutputActual_;
    using Base::tilingData_;
    using Base::wArgmaxActual_;
    using Base::wArgmaxActualStart_;

private:
    __aicore__ inline void ForwardBigKernel(); // 前向主循环: 扫相交窗口, 写路由表
    __aicore__ inline void AmDrain();          // 栅栏: 排空写表, 保证对反向 gather 可见
    __aicore__ inline void CalcRowKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t& curKD, int64_t& curKH,
                                             int64_t& rowOriginFlat, int64_t& rowInOffset); // 行级窗口几何(D/H)
    __aicore__ inline void CalcKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD,
                                          int64_t& curKH, int64_t& curKW, int64_t& curInOffset,
                                          int64_t& curOriginIndex); // 单窗几何 = 行几何 + W 轴裁剪
    __aicore__ inline void BatchKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t runInOffset,
                                              int64_t runOriginFlat, int64_t nWin,
                                              int64_t argmaxOffset); // 批量路径编排
    __simd_vf__ inline void BatchComputeArgmax(__ubuf__ T* xSrcBase, int32_t rowStride, int32_t planeStride,
                                               int32_t curKW, int32_t curKH, int32_t curKD, int32_t runOriginFlat,
                                               int32_t nWin, int32_t argmaxOffset, __ubuf__ INDEX_T* argmaxAddr,
                                               int32_t cAlignedC, int32_t vc,
                                               int32_t nWinVec); // 批量向量核心: lane=(窗口, C)
    __aicore__ inline void NoSplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset,
                                                int64_t curOriginIndex,
                                                int64_t argmaxOffset); // 兜底路径编排(单窗)
    __aicore__ inline void ComputeSingleArgmax(__local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride,
                                               int64_t curKW, int64_t curKH, int64_t curKD, int64_t curOriginIndex,
                                               int64_t argmaxOffset); // 兜底向量核心: lane=C
    __aicore__ inline void CopyInMultiRows_3D(int64_t offset, int64_t blockLen, int64_t blockCount,
                                              int64_t loopD); // 3D 循环模式 DMA
    __aicore__ inline void InitForwardStageBuffers();         // 阶段池切给前向(绑 inputQue 乒乓×2)
    __aicore__ inline void InitBackwardStageBuffers();        // 阶段池切给反向(绑 grad/output 队列)

    TPipe pipe_;
    GlobalTensor<T> xGm_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;

    // 前后向分时复用同一块 UB 的阶段池(backwardBufPool_ 是 forwardBufPool_ 的别名)
    StageBufPool<TPosition::VECCALC> forwardBufPool_;
    StageBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;
};

// ==================== Init / Process ====================

// ---- Init: 解包 tiling / 绑 GM / 规划 UB ----
// UB 分两部分: 池外持久(路由表 + helpBuf) + 阶段池(前后向需求取大者, 两池 alias 同一块 UB)
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Init(
    GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, const Pool3DGradNDHWCTilingData& tilingData)
{
    Base::ParseTilingData(tilingData);

    Base::blockIdx_ = GetBlockIdx();
    Base::curCoreProcessNum_ = (Base::blockIdx_ == tilingData_.base.usedCoreNum - 1) ?
                                   tilingData_.base.tailCoreProcessNum :
                                   tilingData_.base.normalCoreProcessNum;

    xGm_.SetGlobalBuffer((__gm__ T*)origX);
    Base::gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    Base::yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_.InitBuffer(Base::argmaxBuff_, tilingData_.base.argmaxBufferSize);
    pipe_.InitBuffer(Base::helpBuf_, HELP_BUFFER);

    int64_t forwardSize = tilingData_.base.inputBufferSize * BUFFER_NUM;
    int64_t backwardSize = tilingData_.base.gradBufferSize + tilingData_.base.outputBufferSize;
    totalStageBufferSize_ = (forwardSize > backwardSize) ? forwardSize : backwardSize;

    pipe_.InitBufPool(forwardBufPool_, static_cast<uint32_t>(totalStageBufferSize_));
    pipe_.InitBufPool(backwardBufPool_, static_cast<uint32_t>(totalStageBufferSize_), forwardBufPool_);
}

// ---- Process: 每 tile 一轮: 算几何 → 前向造路由表 → 反向投递 → 收尾 ----
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        Base::ScalarCompute(loopNum);

        // tile 与任何窗口都不相交: 梯度恒 0, y 清零直写
        if (dArgmaxActual_ == 0 || hArgmaxActual_ == 0 || wArgmaxActual_ == 0) {
            InitBackwardStageBuffers();
            Base::ProcessNoArgmaxBlock();
            Base::Mte3Drain();
            backwardBufPool_.Reset();
            continue;
        }

        // 阶段一 前向: 扫窗口, 生成路由表
        InitForwardStageBuffers();
        ForwardBigKernel();
        AmDrain(); // 表的写(StoreUnAlign) → 反向读(gather) 可见性
        forwardBufPool_.Reset();
        Base::VDrainToMte2(); // 前向 V 读未排空前, 反向 grad 的 MTE2 写不得覆写同块 UB

        // 阶段二 反向: 按表 scatter, 写回 y
        InitBackwardStageBuffers();
        Base::CopyInGrad();
        Base::Backward();
        Base::CopyOut();
        Base::Mte3Drain(); // y 写回落地后, 下 tile 才能复用这块 UB
        backwardBufPool_.Reset();
    }
}

// 每 tile 把同一块 UB 重新切给当前阶段(池 Reset 不回收 bufId, 须先恢复掩码)
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitForwardStageBuffers()
{
    forwardBufPool_.RestoreBufIds();
    forwardBufPool_.InitBuffer(inputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.inputBufferSize));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitBackwardStageBuffers()
{
    backwardBufPool_.RestoreBufIds();
    backwardBufPool_.InitBuffer(Base::outputQue_, 1, static_cast<uint32_t>(tilingData_.base.outputBufferSize));
    backwardBufPool_.InitBuffer(Base::gradQue_, 1, static_cast<uint32_t>(tilingData_.base.gradBufferSize));
}

// ==================== ForwardBigKernel: 前向主循环 ====================
// n/d/h 三层标量循环; 行内 W 方向混合两条路(语义一致, 搬运粒度不同):
//   批量路径(完整窗口, 一批 nWin 个) / 兜底逐窗路径(W 被 pad 裁剪)。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardBigKernel()
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    // 空槽填 -1(反向解码为负坐标, 被掩蔽); 不能填 0, 否则梯度会被吸到原点坐标
    Duplicate<INDEX_T>(argmaxLocal, static_cast<INDEX_T>(-1),
                       static_cast<uint32_t>(argmaxBufferSize_ / sizeof(INDEX_T)));
    PipeBarrier<PIPE_V>(); // Duplicate(tensor 写)与后续 StoreUnAlign(裸指针写)同内存, 强制先后序

    // 由 UB 容量反解批量大小 nWin(须与 tiling 侧 FitBatchedInputBuffer 同口径):
    //   kRows×((nWin-1)×sW+kW)×cAligned ≤ 容量
    const int64_t sW = tilingData_.base.wStride;
    const int64_t kW = tilingData_.base.wKernel;
    const int64_t kRows = tilingData_.base.dKernel * tilingData_.base.hKernel;
    const int64_t runElemsCap = tilingData_.base.inputBufferSize / sizeof(T);
    constexpr int64_t vlStep = platform::GetVRegSize() / sizeof(int32_t);
    const int64_t cLane = cOutputActual_ < vlStep ? cOutputActual_ : vlStep;
    int64_t nWin = 1;
    if (kRows > 0 && sW > 0 && cLane > 0 && runElemsCap >= kRows * kW * cAligned_) {
        nWin = 1 + (runElemsCap / (cAligned_ * kRows) - kW) / sW;
    }
    const int64_t nWinLane = vlStep / cLane;
    if (nWin > nWinLane) {
        nWin = nWinLane; // 寄存器硬顶 nWin×C ≤ 64: C≥64 时恒 1(不批量)
    }

    // 圈出允许批量的完整窗口区间 [wBatchLo, wBatchHi]:
    // 批量 DMA 假设 nWin 窗首尾相接成连续矩形(窗间等距 sW, 每窗满宽 kW), 被 pad 裁剪的窗不满足, 只能逐窗
    int64_t wBatchLo = wArgmaxActual_;
    int64_t wBatchHi = -1;
    if (nWin > 1) {
        const int64_t owLo = (tilingData_.base.padW + sW - 1) / sW; // 首个完整窗: origin = ow×sW−padW ≥ 0
        const int64_t owHi = (tilingData_.base.wOutput + tilingData_.base.padW - kW) / sW; // 末个完整窗
        int64_t lo = owLo - wArgmaxActualStart_; // 全局窗口号 → 本 tile 重算区间下标
        int64_t hi = owHi - wArgmaxActualStart_;
        if (lo < 0) {
            lo = 0;
        }
        if (hi > wArgmaxActual_ - 1) {
            hi = wArgmaxActual_ - 1;
        }
        if (lo <= hi) {
            wBatchLo = lo;
            wBatchHi = hi;
        }
    }

    for (int64_t nIdx = 0; nIdx < nOutputActual_; nIdx++) {
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; dIdx++) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; hIdx++) {
                int64_t curKD = 0;
                int64_t curKH = 0;
                int64_t rowOriginFlat = 0;
                int64_t rowInOffset = 0;
                CalcRowKernelSize(nIdx, dIdx, hIdx, curKD, curKH, rowOriginFlat, rowInOffset);
                if (curKD <= 0 || curKH <= 0) {
                    continue;
                }
                // 路由表本行(此 n,d,h)的起始偏移, 表布局 [n'][d'][h'][w'][C] dense
                const int64_t argmaxRowBase = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) *
                                              wArgmaxActual_ * cOutputActual_;
                int64_t wIdx = 0;
                while (wIdx < wArgmaxActual_) {
                    if (wIdx >= wBatchLo && wIdx <= wBatchHi) {
                        // 批量路径: 首窗 originW = ow×sW−padW, 后续窗各 +sW
                        const int64_t ow = wArgmaxActualStart_ + wIdx;
                        const int64_t originW = ow * sW - tilingData_.base.padW;
                        const int64_t nw = nWin < (wBatchHi - wIdx + 1) ? nWin : (wBatchHi - wIdx + 1);
                        BatchKernelProcess(curKD, curKH, kW, rowInOffset + originW * cDim_, rowOriginFlat + originW, nw,
                                           argmaxRowBase + wIdx * cOutputActual_);
                        wIdx += nw;
                        continue;
                    }
                    int64_t curKW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSize(nIdx, dIdx, hIdx, wIdx, curKD, curKH, curKW, curInOffset, curOriginIndex);
                    if (curKW <= 0) {
                        wIdx += 1;
                        continue;
                    }
                    NoSplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex,
                                         argmaxRowBase + wIdx * cOutputActual_);
                    wIdx += 1;
                }
            }
        }
    }
}

// ==================== 窗口几何: 输出坐标 o → 输入感受野 [origin, origin+k), 越界部分裁掉 ====================
// ⚠ tiling 的 dOutput/hOutput/wOutput 是 input 维(= y 的形状), 不是 pooled 维
// CalcRowKernelSize: 行级几何(d,h 固定); W 增量线性(相邻 w: flat+1, GM 偏移+cDim_), 留给内层
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CalcRowKernelSize(
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t& curKD, int64_t& curKH, int64_t& rowOriginFlat,
    int64_t& rowInOffset)
{
    const int64_t dOut = dArgmaxActualStart_ + dIdx;
    const int64_t hOut = hArgmaxActualStart_ + hIdx;

    int64_t curOriginD = dOut * tilingData_.base.dStride - tilingData_.base.padD;
    int64_t curOriginH = hOut * tilingData_.base.hStride - tilingData_.base.padH;
    curKD = tilingData_.base.dKernel;
    curKH = tilingData_.base.hKernel;

    if (curOriginD < 0) {
        curKD += curOriginD;
        curOriginD = 0;
    }
    if (curOriginD + curKD > tilingData_.base.dOutput) {
        curKD = tilingData_.base.dOutput - curOriginD;
    }
    if (curOriginH < 0) {
        curKH += curOriginH;
        curOriginH = 0;
    }
    if (curOriginH + curKH > tilingData_.base.hOutput) {
        curKH = tilingData_.base.hOutput - curOriginH;
    }

    rowOriginFlat = curOriginD * tilingData_.base.hOutput * tilingData_.base.wOutput +
                    curOriginH * tilingData_.base.wOutput;
    const int64_t nOffset = (nAxisIndex_ * tilingData_.base.highAxisInner + nIdx) * tilingData_.base.dOutput *
                            tilingData_.base.hOutput * tilingData_.base.wOutput;
    rowInOffset = (nOffset + rowOriginFlat) * cDim_ + cAxisGradOffset_;
}

// CalcKernelSize: 单窗几何 = 行几何 + W 轴裁剪(兜底路径用)
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CalcKernelSize(
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD, int64_t& curKH, int64_t& curKW,
    int64_t& curInOffset, int64_t& curOriginIndex)
{
    CalcRowKernelSize(nIdx, dIdx, hIdx, curKD, curKH, curOriginIndex, curInOffset);

    const int64_t wOut = wArgmaxActualStart_ + wIdx;
    int64_t curOriginW = wOut * tilingData_.base.wStride - tilingData_.base.padW;
    curKW = tilingData_.base.wKernel;
    if (curOriginW < 0) {
        curKW += curOriginW;
        curOriginW = 0;
    }
    if (curOriginW + curKW > tilingData_.base.wOutput) {
        curKW = tilingData_.base.wOutput - curOriginW;
    }

    curOriginIndex += curOriginW;
    curInOffset += curOriginW * cDim_;
}

// ==================== CopyInMultiRows_3D: 3D 循环模式 DMA ====================
// 一条指令搬完 [kD][kH][W跨度][C] 整块; 批量传 W跨度=runCols(多窗并集), 逐窗传 curKW
// ⚠ 形参 blockLen 实为"每行 W 位置数", blockCount 实为"h 行数"
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInMultiRows_3D(int64_t offset,
                                                                                                   int64_t blockLen,
                                                                                                   int64_t blockCount,
                                                                                                   int64_t loopD)
{
    LocalTensor<T> xLocal = inputQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0}; // 窗口已在几何函数裁好, 无需 DMA 补零
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint32_t>(blockLen);
    extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(T));
    extParams.srcStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(T));
    extParams.dstStride = static_cast<uint32_t>((cAligned_ - cOutputActual_) * sizeof(T)) /
                          platform::GetUbBlockSize(); // 恒 0(UB 每块自动对齐)
    extParams.rsv = 0;
    LoopModeParams loopParams;
    loopParams.loop2Size = static_cast<uint32_t>(loopD);
    loopParams.loop1Size = static_cast<uint32_t>(blockCount);
    loopParams.loop1SrcStride = static_cast<uint32_t>(tilingData_.base.wOutput * cDim_ * sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(blockLen * cAligned_ * sizeof(T));
    loopParams.loop2SrcStride = static_cast<uint32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput * cDim_ *
                                                      sizeof(T));
    loopParams.loop2DstStride = static_cast<uint32_t>(blockCount * blockLen * cAligned_ * sizeof(T));
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad<T>(xLocal, xGm_[offset], extParams, padExtParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.template EnQue<T>(xLocal);
}

// ==================== NoSplitKernelProcess: 兜底路径编排 ====================
// 单窗四步: 搬 → 等 → 算 → 还槽(窗口被 pad 裁剪过也能走, kW 是裁剪后的)
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::NoSplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset, int64_t curOriginIndex, int64_t argmaxOffset)
{
    CopyInMultiRows_3D(curInOffset, curKW, curKH, curKD);
    LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    const int64_t rowStride = curKW * cAligned_;
    ComputeSingleArgmax(xLocalAddr, rowStride, curKH * rowStride, curKW, curKH, curKD, curOriginIndex, argmaxOffset);
    inputQue_.template FreeTensor<T>(xLocal);
}

// ==================== BatchKernelProcess / BatchComputeArgmax: 批量路径 ====================
// 批量编排: 一次搬 nWin 窗的 W 向连续并集(跨度 (nWin-1)×sW+kW);
// 向量参数须在标量域预算(vf 域禁 64 位除法)。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BatchKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t runInOffset, int64_t runOriginFlat, int64_t nWin,
    int64_t argmaxOffset)
{
    const int64_t sW = tilingData_.base.wStride;
    const int64_t runCols = (nWin - 1) * sW + curKW;
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    const int64_t cAlignedC = (cOutputActual_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    constexpr int64_t vlT = platform::GetVRegSize() / sizeof(T);
    constexpr int64_t vlIdx = platform::GetVRegSize() / sizeof(int32_t);
    constexpr int64_t vlStep = vlT < vlIdx ? vlT : vlIdx;
    const int32_t vc = static_cast<int32_t>(cOutputActual_);
    const int32_t nWinVec = static_cast<int32_t>(vlStep / vc);
    CopyInMultiRows_3D(runInOffset, runCols, curKH, curKD);
    LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
    __ubuf__ T* xUbAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    const int64_t rowStride = runCols * cAlignedC;
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxLocal.GetPhyAddr();
    BatchComputeArgmax(xUbAddr, static_cast<int32_t>(rowStride), static_cast<int32_t>(curKH * rowStride),
                       static_cast<int32_t>(curKW), static_cast<int32_t>(curKH), static_cast<int32_t>(curKD),
                       static_cast<int32_t>(runOriginFlat), static_cast<int32_t>(nWin),
                       static_cast<int32_t>(argmaxOffset), argmaxAddr, static_cast<int32_t>(cAlignedC), vc, nWinVec);
    inputQue_.template FreeTensor<T>(xLocal);
}

// 批量向量核心: lane i = (窗 g=i/vc, 通道 c=i%vc) —— 一个寄存器同时装几窗×C 通道,
// gather 按模式取各窗同位元素; 语义(NaN/首现/flat 索引)与 ComputeSingleArgmax 一致。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BatchComputeArgmax(
    __ubuf__ T* xSrcBase, int32_t rowStride, int32_t planeStride, int32_t curKW, int32_t curKH, int32_t curKD,
    int32_t runOriginFlat, int32_t nWin, int32_t argmaxOffset, __ubuf__ INDEX_T* argmaxAddr, int32_t cAlignedC,
    int32_t vc, int32_t nWinVec)
{
    const int32_t inW = static_cast<int32_t>(tilingData_.base.wOutput);
    const int32_t inHw = static_cast<int32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput);
    const int32_t sWC = static_cast<int32_t>(tilingData_.base.wStride);
    const int32_t cAct = static_cast<int32_t>(cOutputActual_);

    for (int32_t wBase = 0; wBase < nWin; wBase += nWinVec) { // 窗太多时分几批装寄存器
        const int32_t nw = nWin - wBase < nWinVec ? nWin - wBase : nWinVec;
        const int32_t laneCnt = nw * vc;
        Reg::RegTensor<int32_t> idxPat;   // gather 地址模式: lane i → g×sW×cAlignedC + c
        Reg::RegTensor<int32_t> wFlatPat; // flat 坐标模式: lane i → g×sW
        PoolUtils::Index::GenGatterIndex2DVF<int32_t>(idxPat, sWC * cAlignedC, vc, 1);
        PoolUtils::Index::GenGatterIndex2DVF<int32_t>(wFlatPat, sWC, vc, 0);
        Reg::RegTensor<T> xReg, maxReg;                    // 数据轨 / 值轨(各窗冠军)
        Reg::RegTensor<int32_t> idxReg, candIdx, hFlatReg; // 冠军位置轨 / 候选 / 行基点
        Reg::MaskReg gtMask, nanMask, updMask;
        Reg::MaskReg maskAll = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
        uint32_t maskCount = static_cast<uint32_t>(laneCnt);
        Reg::MaskReg opMask = Reg::UpdateMask<T>(maskCount); // 只激活前 laneCnt 个 lane
        PoolUtils::Compute::DuplicateNegInfRegVF<T>(maxReg);
        Reg::Adds(idxReg, wFlatPat, runOriginFlat, maskAll); // 位置轨初值 = 各窗自己的 origin flat
        for (int32_t d = 0; d < curKD; d++) {
            const int32_t dFlat = runOriginFlat + d * inHw;
            for (int32_t h = 0; h < curKH; h++) {
                const int32_t hFlat = dFlat + h * inW;
                Reg::Duplicate(hFlatReg, hFlat, maskAll);
                for (int32_t w = 0; w < curKW; w++) {
                    __ubuf__ T* srcAddr = xSrcBase + d * planeStride + h * rowStride + w * cAlignedC;
                    if constexpr (std::is_same<T, float>::value) {
                        Reg::DataCopyGather(xReg, srcAddr, (Reg::RegTensor<uint32_t>&)idxPat, opMask);
                    } else {
                        Reg::RegTensor<uint16_t> idxPatU16;
                        Reg::Pack(idxPatU16, idxPat); // b16: 索引须打包 u16(65535 上限, tiling 护栏来源)
                        Reg::DataCopyGather(xReg, srcAddr, idxPatU16, opMask);
                    }
                    Reg::Compare<T, CMPMODE::NE>(nanMask, xReg, xReg, opMask);
                    Reg::Compare<T, CMPMODE::GT>(gtMask, xReg, maxReg, opMask);
                    Reg::MaskXor(updMask, gtMask, nanMask, opMask); // 换人 = 更大 OR NaN
                    Reg::Max(maxReg, xReg, maxReg, opMask);
                    Reg::Adds(candIdx, wFlatPat, hFlat + w, maskAll);
                    if constexpr (sizeof(int32_t) / sizeof(T) == 2) {
                        Reg::MaskReg updMaskB32;
                        Reg::UnPack(updMaskB32, updMask); // b16 谓词半密度, 升密度喂 b32 Select
                        Reg::Select(idxReg, candIdx, idxReg, updMaskB32);
                    } else {
                        Reg::Select(idxReg, candIdx, idxReg, updMask);
                    }
                }
            }
        }
        Reg::UnalignRegForStore u0;
        Reg::RegTensor<uint32_t>& idxStoreU32 = (Reg::RegTensor<uint32_t>&)idxReg;
        __ubuf__ uint32_t* idxDst = (__ubuf__ uint32_t*)(argmaxAddr + argmaxOffset + wBase * cAct);
        Reg::StoreUnAlign<uint32_t>(idxDst, idxStoreU32, u0, static_cast<uint32_t>(laneCnt));
        Reg::StoreUnAlignPost<uint32_t>(idxDst, u0, 0);
    }
}

// ==================== ComputeSingleArgmax: 兜底向量核心 ====================
// lane = C 通道, (d,h,w) 标量循环; 与批量版同构, 区别: 数据连续 load(NDHWC 下 C 连续), 每轮只推进一窗。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeSingleArgmax(
    __local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride, int64_t curKW, int64_t curKH, int64_t curKD,
    int64_t curOriginIndex, int64_t argmaxOffset)
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    const int64_t cAlignedC = (cOutputActual_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    // C 分块: 位置轨是 int32(lane 上限 64), b16 单轮 128 会丢高半通道
    constexpr int64_t vlT = platform::GetVRegSize() / sizeof(T);
    constexpr int64_t vlIdx = platform::GetVRegSize() / sizeof(int32_t);
    constexpr int64_t vlStep = vlT < vlIdx ? vlT : vlIdx;
    for (int64_t c0 = 0; c0 < cOutputActual_; c0 += vlStep) {
        int64_t vc = cOutputActual_ - c0 < vlStep ? cOutputActual_ - c0 : vlStep;
        __VEC_SCOPE__
        {
            Reg::MaskReg maskAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
            Reg::RegTensor<T> xReg, maxReg;          // 数据轨 / 值轨(当前冠军)
            Reg::RegTensor<int32_t> idxReg, candIdx; // 冠军位置轨 / 候选
            Reg::MaskReg gtMask, nanMask, updMask;
            PoolUtils::Compute::DuplicateNegInfReg<T>(maxReg);
            Reg::Duplicate(idxReg, static_cast<int32_t>(curOriginIndex), maskAll);
            const int32_t inW = static_cast<int32_t>(tilingData_.base.wOutput);
            const int32_t inHw = static_cast<int32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput);
            Reg::RegTensor<int32_t> hFlatReg;
            for (uint16_t d = 0; d < static_cast<uint16_t>(curKD); d++) {
                const int32_t dFlat = static_cast<int32_t>(curOriginIndex) + d * inHw;
                for (uint16_t h = 0; h < static_cast<uint16_t>(curKH); h++) {
                    const int32_t hFlat = dFlat + h * inW;
                    Reg::Duplicate(hFlatReg, hFlat, maskAll); // 行基点广播一次, 内层 w 只做标量加
                    for (uint16_t w = 0; w < static_cast<uint16_t>(curKW); w++) {
                        auto srcAddr = xSrcBase + d * planeStride + h * rowStride + w * cAlignedC + c0;
                        Reg::DataCopy(xReg, srcAddr); // C 连续, 一次 load 拿整列
                        Reg::Compare<T, CMPMODE::NE>(nanMask, xReg, xReg, maskAll);
                        Reg::Compare<T, CMPMODE::GT>(gtMask, xReg, maxReg, maskAll);
                        Reg::MaskXor(updMask, gtMask, nanMask, maskAll); // 换人 = 更大 OR NaN(严格GT, 首现)
                        Reg::Max(maxReg, xReg, maxReg, maskAll);
                        Reg::Adds(candIdx, hFlatReg, static_cast<int32_t>(w), maskAll);
                        if constexpr (sizeof(int32_t) / sizeof(T) == 2) {
                            Reg::MaskReg updMaskB32;
                            Reg::UnPack(updMaskB32, updMask); // b16 谓词半密度, 升密度喂 b32 Select
                            Reg::Select(idxReg, candIdx, idxReg, updMaskB32);
                        } else {
                            Reg::Select(idxReg, candIdx, idxReg, updMask);
                        }
                    }
                }
            }
            Reg::UnalignRegForStore u0;
            Reg::RegTensor<uint32_t>& idxStoreU32 = (Reg::RegTensor<uint32_t>&)idxReg;
            __ubuf__ uint32_t* idxDst = (__ubuf__ uint32_t*)(argmaxAddr + argmaxOffset + c0);
            Reg::StoreUnAlign<uint32_t>(idxDst, idxStoreU32, u0, static_cast<uint32_t>(vc));
            Reg::StoreUnAlignPost<uint32_t>(idxDst, u0, 0);
        }
    }
    PipeBarrier<PIPE_V>(); // WAR: 本窗读完成后才能 FreeTensor 复用乒乓槽, 同时排空写表
}

// ==================== AmDrain: 表写 → 表读的可见性排空 ====================
// 前向 StoreUnAlign(裸指针写) → 反向 DataCopyGather 这条写→读路径无隐式可见性保证,
// PipeBarrier 也罩不住(硅上踩过尾部梯度丢失); 标量逐个读整表建立真实数据依赖,
// 强制 pending 写全部落地。sink 落到 helpBuf 防 DCE(不能写 argmax 区, 满预算 tile 无空闲槽)。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::AmDrain()
{
    LocalTensor<INDEX_T> amLocal = argmaxBuff_.template Get<INDEX_T>();
    const int64_t amCnt = dArgmaxActual_ * hArgmaxActual_ * wArgmaxActual_ * cOutputActual_;
    int64_t sink = 0;
    for (int64_t i = 0; i < amCnt; i++) {
        sink += static_cast<int64_t>(amLocal.GetValue(i));
    }
    LocalTensor<INDEX_T> helpLocal = helpBuf_.template Get<INDEX_T>();
    helpLocal.SetValue(0, static_cast<INDEX_T>(sink));
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
