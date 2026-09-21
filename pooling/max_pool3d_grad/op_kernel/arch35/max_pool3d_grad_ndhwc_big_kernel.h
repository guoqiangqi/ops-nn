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
 *
 * 组合: MaxPool3DGradNDHWCBigKernel : public MaxPool3DGradNDHWCBackwardBase
 * （反向基类见 max_pool3d_grad_ndhwc_impl_scatter.h, 大小 kernel 共用）
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_

#include "max_pool3d_grad_ndhwc_impl_scatter.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"

namespace MaxPool3DGradNDHWCNameSpace {

// ==================== 大 kernel 模板类 ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCBigKernel : public MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE> {
    using Base = MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>;

public:
    __aicore__ inline MaxPool3DGradNDHWCBigKernel() {}

    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
                                const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

    // 引入基类成员（dependent base 需显式引入）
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
    // 正向阶段方法
    __aicore__ inline void ForwardBigKernel();
    // am store→gather 可见性排空
    __aicore__ inline void AmDrain();
    // MTE3/V→MTE2 排空由共享 BackwardBase 提供（impl_scatter.h）
    __aicore__ inline void CalcRowKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t& curKD, int64_t& curKH,
                                             int64_t& rowOriginFlat, int64_t& rowInOffset);
    __aicore__ inline void CalcKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD,
                                          int64_t& curKH, int64_t& curKW, int64_t& curInOffset,
                                          int64_t& curOriginIndex);
    // W-run 批量前向: 一批 DMA + 向量 lane=窗口 的 argmax（C<64 时生效, 见 ForwardBigKernel）
    __aicore__ inline void BatchKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t runInOffset,
                                              int64_t runOriginFlat, int64_t nWin, int64_t argmaxOffset);
    // vf 域禁标量除法/64 位运算: 参数与内部运算全 int32, 除法由调用方预算
    // (runElems ≤ 65535 / flat 索引 < 2^31, 各值均落 int32)
    __simd_vf__ inline void BatchComputeArgmax(__ubuf__ T* xSrcBase, int32_t rowStride, int32_t planeStride,
                                               int32_t curKW, int32_t curKH, int32_t curKD, int32_t runOriginFlat,
                                               int32_t nWin, int32_t argmaxOffset, __ubuf__ INDEX_T* argmaxAddr,
                                               int32_t cAlignedC, int32_t vc, int32_t nWinVec);
    __aicore__ inline void NoSplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset,
                                                int64_t curOriginIndex, int64_t argmaxOffset);
    __aicore__ inline void ComputeSingleArgmax(__local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride,
                                               int64_t curKW, int64_t curKH, int64_t curKD, int64_t curOriginIndex,
                                               int64_t argmaxOffset);
    __aicore__ inline void CopyInMultiRows_3D(int64_t offset, int64_t blockLen, int64_t blockCount, int64_t loopD);

    // 阶段池绑定（forward/backward 分时复用）
    __aicore__ inline void InitForwardStageBuffers();
    __aicore__ inline void InitBackwardStageBuffers();

    // Pipe / 前向专属
    TPipe pipe_;
    GlobalTensor<T> xGm_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;

    // TBufPool alias: forward/backward 分时复用同一块 UB
    StageBufPool<TPosition::VECCALC> forwardBufPool_;
    StageBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;
};

// ==================== Init / Process ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Init(
    GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, const Pool3DGradNDHWCTilingData& tilingData)
{
    (void)origY; // argmax 由前向重算
    Base::ParseTilingData(tilingData);

    Base::blockIdx_ = GetBlockIdx();
    Base::curCoreProcessNum_ = (Base::blockIdx_ == tilingData_.base.usedCoreNum - 1) ?
                                   tilingData_.base.tailCoreProcessNum :
                                   tilingData_.base.normalCoreProcessNum;

    xGm_.SetGlobalBuffer((__gm__ T*)origX);
    Base::gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    Base::yGm_.SetGlobalBuffer((__gm__ T*)y);

    // 池外持久: argmax（前向→反向交接）+ helpBuf（索引/掩码初始化, 预算已含）
    pipe_.InitBuffer(Base::argmaxBuff_, tilingData_.base.argmaxBufferSize);
    pipe_.InitBuffer(Base::helpBuf_, HELP_BUFFER);

    // 阶段池: forward/backward 分时复用同一块 UB, 容量与 tiling 预算一致
    // 前向 = inputQue 双缓冲（跨窗 MTE∥VEC）
    int64_t forwardSize = tilingData_.base.inputBufferSize * BUFFER_NUM;
    // 反向 = grad/output 单缓冲（串行循环, 深度 1 足够）
    int64_t backwardSize = tilingData_.base.gradBufferSize + tilingData_.base.outputBufferSize;
    totalStageBufferSize_ = (forwardSize > backwardSize) ? forwardSize : backwardSize;

    pipe_.InitBufPool(forwardBufPool_, static_cast<uint32_t>(totalStageBufferSize_));
    pipe_.InitBufPool(backwardBufPool_, static_cast<uint32_t>(totalStageBufferSize_), forwardBufPool_); // alias
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= tilingData_.base.usedCoreNum) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        Base::ScalarCompute(loopNum);

        // 重算区间为空: y 清零直写
        if (dArgmaxActual_ == 0 || hArgmaxActual_ == 0 || wArgmaxActual_ == 0) {
            InitBackwardStageBuffers();
            Base::ProcessNoArgmaxBlock();
            Base::Mte3Drain();
            backwardBufPool_.Reset();
            continue;
        }

        // === Forward: 逐窗扫描 → argmax ===
        InitForwardStageBuffers();
        ForwardBigKernel();
        AmDrain();
        forwardBufPool_.Reset();

        // 前向 V loads 未排空前禁止 grad DMA 写别名区 —— 详见 VDrainToMte2
        Base::VDrainToMte2();

        // === Backward: 四级 Scatter → y tile 直写 ===
        InitBackwardStageBuffers();
        Base::CopyInGrad();
        Base::Backward();
        Base::CopyOut();
        Base::Mte3Drain();
        backwardBufPool_.Reset();
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitForwardStageBuffers()
{
    // 重绑前回收 bufId（见 StageBufPool 注释）
    forwardBufPool_.RestoreBufIds();
    forwardBufPool_.InitBuffer(inputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.inputBufferSize));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitBackwardStageBuffers()
{
    // 反向串行循环, 队列深度 1; 重绑前回收 bufId（见 StageBufPool 注释）
    backwardBufPool_.RestoreBufIds();
    backwardBufPool_.InitBuffer(Base::outputQue_, 1, static_cast<uint32_t>(tilingData_.base.outputBufferSize));
    backwardBufPool_.InitBuffer(Base::gradQue_, 1, static_cast<uint32_t>(tilingData_.base.gradBufferSize));
}

// ==================== ForwardBigKernel ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardBigKernel()
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    // 初始值 -1: 未写槽位解码为负坐标被掩蔽; 0 会解码为 (0,0,0) 在含原点 tile 内误累加
    Duplicate<INDEX_T>(argmaxLocal, static_cast<INDEX_T>(-1),
                       static_cast<uint32_t>(argmaxBufferSize_ / sizeof(INDEX_T)));
    // Duplicate(tensor API) 与 StoreUnAlign(裸指针) 无别名信息, V 管内定序
    PipeBarrier<PIPE_V>();

    // ---- W-run 批量参数（与 tiling FitBatchedInputBuffer 同口径反推）----
    // inputBufferSize = kD×kH×((nWin-1)×sW+kW)×cAligned×bytes → nWin 反推自洽
    const int64_t sW = tilingData_.base.wStride;
    const int64_t kW = tilingData_.base.wKernel;
    const int64_t kRows = tilingData_.base.dKernel * tilingData_.base.hKernel;
    const int64_t runElemsCap = tilingData_.base.inputBufferSize / sizeof(T);
    constexpr int64_t vlStep = platform::GetVRegSize() / sizeof(int32_t); // 批 lane = (窗口, C) 共用 int32 索引域
    const int64_t cLane = cOutputActual_ < vlStep ? cOutputActual_ : vlStep;
    int64_t nWin = 1;
    if (kRows > 0 && sW > 0 && cLane > 0 && runElemsCap >= kRows * kW * cAligned_) {
        nWin = 1 + (runElemsCap / (cAligned_ * kRows) - kW) / sW;
    }
    const int64_t nWinLane = vlStep / cLane; // C≥64 时 =1 → 恒走旧逐窗路径（对齐 DataCopy, 无 u16 约束）
    if (nWin > nWinLane) {
        nWin = nWinLane;
    }

    // W 可批窗口区间: 完整窗（未裁剪）⟺ originW = ow×sW - padW ≥ 0 且 originW + kW ≤ wOutput,
    // 与 CalcKernelSize 的 W 裁剪判据一致; 区间连续, 闭式求解
    int64_t wBatchLo = wArgmaxActual_;
    int64_t wBatchHi = -1;
    if (nWin > 1) {
        const int64_t owLo = (tilingData_.base.padW + sW - 1) / sW;                        // ceil
        const int64_t owHi = (tilingData_.base.wOutput + tilingData_.base.padW - kW) / sW; // floor
        int64_t lo = owLo - wArgmaxActualStart_;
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
                // 行级 D/H 裁剪（整行一次; W 由批量/兜底两路各自处理）
                int64_t curKD = 0;
                int64_t curKH = 0;
                int64_t rowOriginFlat = 0;
                int64_t rowInOffset = 0;
                CalcRowKernelSize(nIdx, dIdx, hIdx, curKD, curKH, rowOriginFlat, rowInOffset);
                if (curKD <= 0 || curKH <= 0) {
                    continue;
                }
                const int64_t argmaxRowBase = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) *
                                              wArgmaxActual_ * cOutputActual_;
                int64_t wIdx = 0;
                while (wIdx < wArgmaxActual_) {
                    if (wIdx >= wBatchLo && wIdx <= wBatchHi) {
                        // 批量路径: 首窗未裁剪 originW = ow×sW - padW（≥0）, 后续窗线性 +sW
                        const int64_t ow = wArgmaxActualStart_ + wIdx;
                        const int64_t originW = ow * sW - tilingData_.base.padW;
                        const int64_t nw = nWin < (wBatchHi - wIdx + 1) ? nWin : (wBatchHi - wIdx + 1);
                        BatchKernelProcess(curKD, curKH, kW, rowInOffset + originW * cDim_, rowOriginFlat + originW, nw,
                                           argmaxRowBase + wIdx * cOutputActual_);
                        wIdx += nw;
                        continue;
                    }
                    // 兜底逐窗路径: W 维 pad 裁剪窗口（语义与旧版完全一致）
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

// ==================== CalcKernelSize ====================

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

    // 行基: originFlat 不含 W 部分（W 增量线性: flat += originW, inOffset += originW×cDim_）
    rowOriginFlat = curOriginD * tilingData_.base.hOutput * tilingData_.base.wOutput +
                    curOriginH * tilingData_.base.wOutput;
    // n 基址用每块标准大小 highAxisInner（nOutputActual_ 在 nInner>1 尾块时偏少）
    const int64_t nOffset = (nAxisIndex_ * tilingData_.base.highAxisInner + nIdx) * tilingData_.base.dOutput *
                            tilingData_.base.hOutput * tilingData_.base.wOutput;
    rowInOffset = (nOffset + rowOriginFlat) * cDim_ + cAxisGradOffset_;
}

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

// ==================== CopyInMultiRows_3D ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInMultiRows_3D(int64_t offset,
                                                                                                   int64_t blockLen,
                                                                                                   int64_t blockCount,
                                                                                                   int64_t loopD)
{
    LocalTensor<T> xLocal = inputQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    // 行宽 = 本 tile 的 C chunk; GM 侧 srcStride（字节）跳过行内其余通道
    extParams.blockCount = static_cast<uint32_t>(blockLen);
    extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(T));
    extParams.srcStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(T));
    extParams.dstStride = static_cast<uint32_t>((cAligned_ - cOutputActual_) * sizeof(T)) / platform::GetUbBlockSize();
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

// ==================== NoSplitKernelProcess ====================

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

// ==================== BatchKernelProcess / BatchComputeArgmax ====================
// W-run 批量前向: 一次 DMA 装 rows(curKD×curKH) × ((nWin-1)×sW+curKW) 列,
// 向量 lane = (窗口, C)（移植自小 kernel ProcessWNDHWC 口径）, kernel 元素循环内
// 一条向量指令算 nWin 个窗口的 max/argmax —— C=1 时 lane 利用率 1/64 → 64/64。
// argmax 语义与逐窗路径完全一致（输入空间 DHW flat index + NaN/首现语义）。

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BatchKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t runInOffset, int64_t runOriginFlat, int64_t nWin,
    int64_t argmaxOffset)
{
    const int64_t sW = tilingData_.base.wStride;
    const int64_t runCols = (nWin - 1) * sW + curKW;
    // 批参数全部在标量域预算（vf 域禁标量除法/64 位运算, 见 BatchComputeArgmax 注释）;
    // 批路径仅 C ≤ vlStep 时进入 → 单 c0 迭代, vc = C, nWinVec = vlStep/vc ≥ 2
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

// lane i → (窗口 g = i/vc, 通道 c = i%vc):
//   gather 元素索引 = g×sW×cAlignedC + c（kernel 元素基址由 srcAddr 标量偏移承载）
//   argmax flat 索引 = runOriginFlat + (d×inHw + h×inW + w) + g×sW
// NaN 语义: NE + GT + MaskXor（与 ComputeSingleArgmax 一致）; b16 谓词喂 b32 Select 前 UnPack
// 注意: vf 域禁标量除法与 64 位运算 —— 参数全 int32（runElems ≤ 65535、flat < 2^31 均落界）,
// vc/nWinVec 由调用方预算传入; C > vlStep 时调用方不批（nWinLane=1）→ 本函数无需 c0 分块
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

    for (int32_t wBase = 0; wBase < nWin; wBase += nWinVec) {
        const int32_t nw = nWin - wBase < nWinVec ? nWin - wBase : nWinVec;
        const int32_t laneCnt = nw * vc;
        Reg::RegTensor<int32_t> idxPat;   // lane i → g×sW×cAlignedC + c
        Reg::RegTensor<int32_t> wFlatPat; // lane i → g×sW
        PoolUtils::Index::GenGatterIndex2DVF<int32_t>(idxPat, sWC * cAlignedC, vc, 1);
        PoolUtils::Index::GenGatterIndex2DVF<int32_t>(wFlatPat, sWC, vc, 0);
        Reg::RegTensor<T> xReg, maxReg;
        Reg::RegTensor<int32_t> idxReg, candIdx, hFlatReg;
        Reg::MaskReg gtMask, nanMask, updMask;
        Reg::MaskReg maskAll = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
        uint32_t maskCount = static_cast<uint32_t>(laneCnt);
        Reg::MaskReg opMask = Reg::UpdateMask<T>(maskCount);
        PoolUtils::Compute::DuplicateNegInfRegVF<T>(maxReg);
        // 初值 = 各窗 (d=0,h=0,w=0) 元素位置（全 -inf 输入时 argmax 落首位置, 与逐窗路径一致）
        Reg::Adds(idxReg, wFlatPat, runOriginFlat, maskAll);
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
                        Reg::Pack(idxPatU16, idxPat);
                        Reg::DataCopyGather(xReg, srcAddr, idxPatU16, opMask);
                    }
                    Reg::Compare<T, CMPMODE::NE>(nanMask, xReg, xReg, opMask);
                    Reg::Compare<T, CMPMODE::GT>(gtMask, xReg, maxReg, opMask);
                    Reg::MaskXor(updMask, gtMask, nanMask, opMask);
                    Reg::Max(maxReg, xReg, maxReg, opMask);
                    Reg::Adds(candIdx, wFlatPat, hFlat + w, maskAll);
                    if constexpr (sizeof(int32_t) / sizeof(T) == 2) {
                        Reg::MaskReg updMaskB32;
                        Reg::UnPack(updMaskB32, updMask);
                        Reg::Select(idxReg, candIdx, idxReg, updMaskB32);
                    } else {
                        Reg::Select(idxReg, candIdx, idxReg, updMask);
                    }
                }
            }
        }
        // argmax dense [窗口][C]: lane i 的槽位 = (wBase+g)×C + c（vc==C, 批内连续）
        Reg::UnalignRegForStore u0;
        Reg::RegTensor<uint32_t>& idxStoreU32 = (Reg::RegTensor<uint32_t>&)idxReg;
        __ubuf__ uint32_t* idxDst = (__ubuf__ uint32_t*)(argmaxAddr + argmaxOffset + wBase * cAct);
        Reg::StoreUnAlign<uint32_t>(idxDst, idxStoreU32, u0, static_cast<uint32_t>(laneCnt));
        Reg::StoreUnAlignPost<uint32_t>(idxDst, u0, 0);
    }
}

// ==================== ComputeSingleArgmax ====================
// 单窗口 argmax: lane = 窗口元素的 C 通道, (d,h,w) 标量循环; b16 谓词半密度,
// 喂 b32 Select 前须 MaskUnPack 升密度

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeSingleArgmax(
    __local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride, int64_t curKW, int64_t curKH, int64_t curKD,
    int64_t curOriginIndex, int64_t argmaxOffset)
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();
    // cDim_ 仅用于 GM 跨距; UB 步进按 tile 本地 cAlignedC
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    const int64_t cAlignedC = (cOutputActual_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    // c0 分块步长 = min(vlT, vlIdx): int32 索引 lane 上限 64, b16 单轮 128 会丢高半通道
    constexpr int64_t vlT = platform::GetVRegSize() / sizeof(T);
    constexpr int64_t vlIdx = platform::GetVRegSize() / sizeof(int32_t);
    constexpr int64_t vlStep = vlT < vlIdx ? vlT : vlIdx;
    for (int64_t c0 = 0; c0 < cOutputActual_; c0 += vlStep) {
        int64_t vc = cOutputActual_ - c0 < vlStep ? cOutputActual_ - c0 : vlStep;
        __VEC_SCOPE__
        {
            Reg::MaskReg maskAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
            Reg::RegTensor<T> xReg, maxReg;
            Reg::RegTensor<int32_t> idxReg, candIdx;
            Reg::MaskReg gtMask, nanMask, updMask;
            PoolUtils::Compute::DuplicateNegInfReg<T>(maxReg);
            Reg::Duplicate(idxReg, static_cast<int32_t>(curOriginIndex), maskAll);
            // (H,W) 分离: h 行基点 Duplicate 一次, 元素级仅 Adds(w) 标量
            const int32_t inW = static_cast<int32_t>(tilingData_.base.wOutput);
            const int32_t inHw = static_cast<int32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput);
            Reg::RegTensor<int32_t> hFlatReg;
            for (uint16_t d = 0; d < static_cast<uint16_t>(curKD); d++) {
                const int32_t dFlat = static_cast<int32_t>(curOriginIndex) + d * inHw;
                for (uint16_t h = 0; h < static_cast<uint16_t>(curKH); h++) {
                    const int32_t hFlat = dFlat + h * inW;
                    Reg::Duplicate(hFlatReg, hFlat, maskAll);
                    for (uint16_t w = 0; w < static_cast<uint16_t>(curKW); w++) {
                        auto srcAddr = xSrcBase + d * planeStride + h * rowStride + w * cAlignedC + c0;
                        Reg::DataCopy(xReg, srcAddr);
                        Reg::Compare<T, CMPMODE::NE>(nanMask, xReg, xReg, maskAll);
                        Reg::Compare<T, CMPMODE::GT>(gtMask, xReg, maxReg, maskAll);
                        // NaN: 保持最后 NaN 更新语义（b16 谓词组合密度行为未硅上验证, 首现语义待 computeType 域方案）
                        Reg::MaskXor(updMask, gtMask, nanMask, maskAll);
                        // NaN 语义: 值走 Max, 索引侧由 nanMask 单独保障
                        Reg::Max(maxReg, xReg, maxReg, maskAll);
                        Reg::Adds(candIdx, hFlatReg, static_cast<int32_t>(w), maskAll);
                        if constexpr (sizeof(int32_t) / sizeof(T) == 2) {
                            // b16: 谓词升密度后喂 int32 Select
                            Reg::MaskReg updMaskB32;
                            Reg::UnPack(updMaskB32, updMask);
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
    // 排空本窗 StoreUnAlign（对后续 AmDrain 标量读/V gather 可见）
    PipeBarrier<PIPE_V>();
}

// ==================== AmDrain: store→gather 可见性排空 ====================
// 标量读强制 StoreUnAlign 排空（VST→V-gather 无隐式可见性）; sink 写 helpBuf
// 防止 DCE, 不得写回 argmax 区（满预算 tile 无空闲槽）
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

// Mte3Drain / VDrainToMte2 由共享 BackwardBase（impl_scatter.h）提供:
// 原 big kernel 本地实现的 Mte3Drain 用 MTE3_V 方向（只闸 V 管线）, 无法约束
// 下 tile ForwardCopyIn 的 MTE2 写, inputB ⊂ outputA 别名区存在 MTE3 读被复写
// 竞争 —— 与小 kernel D=137 精度案同根因, 统一走 Base 的 MTE3_MTE2 修复版。

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
