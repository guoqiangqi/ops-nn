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
 * \file max_pool3d_grad_ndhwc_big_kernel.h
 * \brief MaxPool3DGrad NDHWC 大 kernel: 前向逐窗 argmax 重算 + 逐窗 Scatter 反向
 *
 * 组合: MaxPool3DGradNDHWCBigKernel : public MaxPool3DGradNDHWCBackwardBase
 * 文件布局: 类定义 → 正向（BigKernel 调度 + 前向）→ 反向（BackwardBase 实现）
 *
 * input 切分: 每核一个 input tile; 前向重算覆盖 tile 的全部 pooled 窗口并产出
 * dense argmax（全局 input 平面 flat 索引）; 反向按 argmax 单点散射, tile 间
 * 零交互（无原子无 workspace）。
 *
 * C 轴 tile（cX > vReg/dtypeSize）: cDim_ 为全量 C 仅用于 GM 寻址, UB 布局
 * 一律按 tile 本地 cOutputActual_/cAligned_。
 *
 * Buffers: argmaxBuff_/helpBuf_ 池外持久; 阶段池 = max(前向 inputQue×2,
 * 反向 grad+output×1), forward/backward 分时复用; tiling 预算 = 实绑。
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/pool3d_grad_struct_common.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"
#include "max_pool3d_grad_small_kernel_scatter.h"

// ==================== 类定义 ====================

namespace MaxPool3DGradNDHWCNameSpace {

using namespace AscendC;
using namespace Pool3DGradNameSpace;
using MaxPool3DSmallKernelNameSpace::DivMagic;
using MaxPool3DSmallKernelNameSpace::DoMulNCNdhwcFastDiv;
using MaxPool3DSmallKernelNameSpace::DoSingleNCNdhwcFastDiv;
using MaxPool3DSmallKernelNameSpace::PrecomputeDiv;
using computeType = float;

constexpr int32_t BUFFER_NUM = 2;
// ndhwc_impl_gather（小 kernel 正向四级 Gather 分发）引用; 本文件不读
constexpr int64_t DOUBLE_HEAD = 2;
constexpr int32_t HELP_BUFFER = 5120;

// arch35 TBufPoolExtImpl::Reset 只归零游标不回收 bufId（availableIdMask_ 单调
// 消耗, 池仅 4 个 id）: 每 tile InitBuffer 消耗 2+2 个, 第 3 个 tile 起 sff1(0)
// 产生垃圾 id → 队列 get/release_buff 协议退化为 no-op, 双缓冲 MTE2 写/VEC 读
// 与跨 tile 生命周期同步全部失守（此前靠 PipeBarrier<PIPE_ALL> 的 MTE 排空
// 兜底, 窄化为 PIPE_V 后以 x 数据漏入 y 的形式暴露——bk_bign2000 nc=32 复现）。
// 子类暴露掩码恢复, 每 tile 重绑前回收 = 回到固定 id 复用语义（非池模式队列
// 的既有工作方式, avg_pool3_d_grad 多 tile/核同款保证）。
template <TPosition pos>
class StageBufPool : public TBufPool<pos> {
public:
    __aicore__ inline void RestoreBufIds() { this->tBufPoolImpl.availableIdMask_ = this->tBufPoolImpl.bufIdPool_; }
};

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCBackwardBase {
public:
    __aicore__ inline MaxPool3DGradNDHWCBackwardBase() {}

protected:
    __aicore__ inline void ParseTilingData(const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    // 反向 I/O 与编排
    __aicore__ inline void CopyInGrad();
    __aicore__ inline void CopyOut();
    __aicore__ inline void ProcessNoArgmaxBlock();
    __aicore__ inline void Backward();
    __aicore__ inline void BackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);

    // 模式生成（张量级, P0-35 镜像修复; 见实现处注释）
    __aicore__ inline void GenPattern2D(AscendC::Reg::RegTensor<int32_t>& indexReg, int32_t groupStride, int32_t cCnt,
                                        int32_t slot);
    __aicore__ inline void GenPattern3D(AscendC::Reg::RegTensor<int32_t>& indexReg, int32_t hiGroupStride,
                                        int32_t loGroupStride, int32_t loGroupCount, int32_t cCnt, int32_t slot);
    __aicore__ inline void GenPattern4D(AscendC::Reg::RegTensor<int32_t>& indexReg, int32_t dGroupStride,
                                        int32_t hGroupStride, int32_t wGroupStride, int32_t wGroupCount,
                                        int32_t hGroupCount, int32_t cCnt, int32_t slot);

    // 四级 Scatter 级联（按 lane 容量逐级升阶; 原版已删, 参照 git 历史）
    __aicore__ inline void SingleLineProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                               __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineHwProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                   __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineDhwProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                    __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineProcessVF2(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                  __ubuf__ INDEX_T* argmaxAddr);

    // NCDHW 语义：y 坐标 → 前向输出窗口序号（[o0, o1) 为窗口与 y 区间相交的所有输出）
    __aicore__ inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride);
    __aicore__ inline int64_t PEnd(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize);

    // Tiling 数据
    Pool3DGradNDHWCTilingData tilingData_;

    // Global tensors（反向）
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> yGm_;

    // 反向 buffers（由派生类 InitBuffer）
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    // argmax：forward → backward 交接物，dense [n][d'][h'][w'][C]（d'/h'/w' 为重算数）
    TBuf<QuePosition::VECCALC> argmaxBuff_;
    TBuf<QuePosition::VECCALC> helpBuf_;

    int64_t blockIdx_ = 0;
    int64_t curCoreProcessNum_ = 0;

    // 输出 tile 位置 (5 级分解: N → C → D → H → W)
    int64_t nAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    // 输出 tile 实际大小
    int64_t nOutputActual_ = 0;
    int64_t cOutputActual_ = 0;
    int64_t dOutputActual_ = 0;
    int64_t hOutputActual_ = 0;
    int64_t wOutputActual_ = 0;

    // C 轴偏移
    int64_t cAxisGradOffset_ = 0;

    // 重算输出区间 [o0, o1) 与重算数 N'
    int64_t dArgmaxActualStart_ = 0;
    int64_t dArgmaxActualEnd_ = 0;
    int64_t hArgmaxActualStart_ = 0;
    int64_t hArgmaxActualEnd_ = 0;
    int64_t wArgmaxActualStart_ = 0;
    int64_t wArgmaxActualEnd_ = 0;
    int64_t dArgmaxActual_ = 0;
    int64_t hArgmaxActual_ = 0;
    int64_t wArgmaxActual_ = 0;

    // per-W C 对齐步长（CeilAlign(cOutputActual_, 32B/sizeof(T))）
    int64_t cAligned_ = 0;
    int64_t cDim_ = 0;
    int64_t argmaxBufferSize_ = 0;

    // pad 标记 / VReg 容量（NDHWCSmallKernel 继承使用; 大 kernel 本体不读）
    bool isPad_ = false;
    int64_t vlT2_ = 0;

    // scatter 并发批量（tiling d/h/wProBatchSize 与重算数取小）
    int64_t curDProBatchSize_ = 0;
    int64_t curHProBatchSize_ = 0;
    int64_t curWProBatchSize_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
};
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
    // y-tile MTE3 读排空（跨 tile 别名区保护）
    __aicore__ inline void Mte3Drain();
    // 前向 V loads → 反向 grad MTE2 写排空（阶段池别名区保护, P0-46）
    __aicore__ inline void VDrainToMte2();
    __aicore__ inline void CalcKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD,
                                          int64_t& curKH, int64_t& curKW, int64_t& curInOffset,
                                          int64_t& curOriginIndex);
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

} // namespace MaxPool3DGradNDHWCNameSpace

// ==================== 正向（BigKernel 调度 + 前向） ====================

namespace MaxPool3DGradNDHWCNameSpace {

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
            Mte3Drain();
            backwardBufPool_.Reset();
            continue;
        }

        // === Forward: 逐窗扫描 → argmax ===
        InitForwardStageBuffers();
        ForwardBigKernel();
        AmDrain();
        forwardBufPool_.Reset();

        // P0-46: 前向 V loads 未排空前禁止 grad DMA 写别名区 —— 详见 VDrainToMte2
        VDrainToMte2();

        // === Backward: 四级 Scatter → y tile 直写 ===
        InitBackwardStageBuffers();
        Base::CopyInGrad();
        Base::Backward();
        Base::CopyOut();
        Mte3Drain();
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
    // 初始值 -1（非 0）: 未写槽位解码后坐标为负 → FilterMask3D 必然掩蔽。
    // 若初始化为 0, 解码为 (0,0,0), 在含原点的 tile 内被放行 → 其他窗口的
    // grad 塌缩到该位置（101_53 硅上 dump 定位的 row0 塌缩根因）
    Duplicate<INDEX_T>(argmaxLocal, static_cast<INDEX_T>(-1),
                       static_cast<uint32_t>(argmaxBufferSize_ / sizeof(INDEX_T)));
    // V-store → V-store: Duplicate(tensor API) 与 StoreUnAlign(裸指针) 编译器无别名
    // 信息, V 管内栅栏定序（同步面仅 V 管, 不涉 MTE）
    PipeBarrier<PIPE_V>();

    // 逐窗流式: 每个 pooled 位置一次窗口 DMA + 一次 argmax 计算;
    // tiling 保证 inputBufferSize ≥ 裁剪后最大窗口, 无需拆窗
    for (int64_t nIdx = 0; nIdx < nOutputActual_; nIdx++) {
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; dIdx++) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; hIdx++) {
                for (int64_t wIdx = 0; wIdx < wArgmaxActual_; wIdx++) {
                    int64_t curKD = 0;
                    int64_t curKH = 0;
                    int64_t curKW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSize(nIdx, dIdx, hIdx, wIdx, curKD, curKH, curKW, curInOffset, curOriginIndex);
                    if (curKD <= 0 || curKH <= 0 || curKW <= 0) {
                        continue;
                    }
                    int64_t bufferOffset = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) * wArgmaxActual_ +
                                           wIdx;
                    bufferOffset = bufferOffset * cOutputActual_;
                    NoSplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex, bufferOffset);
                }
            }
        }
    }
}

// ==================== CalcKernelSize ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CalcKernelSize(
    int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD, int64_t& curKH, int64_t& curKW,
    int64_t& curInOffset, int64_t& curOriginIndex)
{
    const int64_t dOut = dArgmaxActualStart_ + dIdx;
    const int64_t hOut = hArgmaxActualStart_ + hIdx;
    const int64_t wOut = wArgmaxActualStart_ + wIdx;

    int64_t curOriginD = dOut * tilingData_.base.dStride - tilingData_.base.padD;
    int64_t curOriginH = hOut * tilingData_.base.hStride - tilingData_.base.padH;
    int64_t curOriginW = wOut * tilingData_.base.wStride - tilingData_.base.padW;
    curKD = tilingData_.base.dKernel;
    curKH = tilingData_.base.hKernel;
    curKW = tilingData_.base.wKernel;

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
    if (curOriginW < 0) {
        curKW += curOriginW;
        curOriginW = 0;
    }
    if (curOriginW + curKW > tilingData_.base.wOutput) {
        curKW = tilingData_.base.wOutput - curOriginW;
    }

    curOriginIndex = curOriginD * tilingData_.base.hOutput * tilingData_.base.wOutput +
                     curOriginH * tilingData_.base.wOutput + curOriginW;
    // n 基址须用每块标准大小 highAxisInner（当前大 kernel tiling 恒为 1）：
    // 用 nOutputActual_ 会在 nInner>1 且尾块时偏少（dong-yanrong 881eb9092 修复,
    // 自 feat/max-pool3d-grad-9788-union 移植时保留）
    const int64_t nOffset = (nAxisIndex_ * tilingData_.base.highAxisInner + nIdx) * tilingData_.base.dOutput *
                            tilingData_.base.hOutput * tilingData_.base.wOutput;
    curInOffset = nOffset + curOriginIndex;
    curInOffset = curInOffset * cDim_ + cAxisGradOffset_;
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

// ==================== ComputeSingleArgmax ====================
// 单窗口 argmax: lane = 一个窗口元素的 C 通道, (d,h,w) 标量循环跨步加载。
// 数据全程留 T 域; b16 谓词半密度, 喂 b32 Select 前须 MaskUnPack 升密度。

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
                        // NaN: MaskXor 保持（坑账 #2: b16 谓词半密度下 EQ/And/Or
                        // 组合的密度行为未经硅上验证, 实测引入 g1_09 回归 98.97%→
                        // 53.74%, 已回退。首现 NaN 语义待 computeType 域方案。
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
    // V-store → 标量读(AmDrain)/V-gather(反向): 排空本窗 StoreUnAlign;
    // gather 路径的 VST→VLD 有序另由 AmDrain 标量读兜底
    PipeBarrier<PIPE_V>();
}

// ==================== am store→gather 可见性排空 ====================
// StoreUnAlign 的 VEC 写对 SingleLineProcessVF 内 DataCopyGather 的 VEC 读
// 无隐式可见性保证（PipeBarrier 不覆盖此路径）——标量读建立数据依赖,
// 强制 store 排空; 结果写入 helpBuf_（池外持久, 大 kernel 本体不读）防 DCE。
// a3deep 硅上复现的尾部缺梯度修复; P0-41: 原"argmax 预算区末尾空闲槽"写法在
// unsplit 整平面档（预算 = pooledCnt×cInner 精确口径）下 scratch 恰为最后一个
// 窗口的 argmax 槽位 —— sink 覆写后解码越界被掩蔽, 该窗口梯度丢失
// （bk_bign50_c300/bign2000 指纹: 每个满预算 tile 恰丢 1 梯度,
// max_abs_error = 末窗口 grad 值精确吻合）。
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

// ==================== y-tile MTE3 读排空（跨 tile 别名区保护） ====================
// 阶段池 forward/backward 别名同一块 UB 且两池各自发放 bufId: 本 tile CopyOut 的
// MTE3 读（y-tile [S, S+outBuf)，含前向 inputQue_ 子区 [S, S+2·inBuf)）尚在飞行时，
// 下个 tile 的前向 MTE2 写与反向 Duplicate(y,0) 即可复写同区域 —— 硬件 buff 协议
// 无法跨池保护（不同 bufId），arch35 TBufPoolExtImpl::Reset 的 PipeBarrier 为管内
// 栅栏，不建立"MTE3 读完成 → 后续 MTE2/V 写"的跨管线顺序。受害 tile 的 GM 输出
// 被清零/污染（mp3g_min_b_d292/a_d392 硅上指纹：恰为"同核有后继 tile"的接收 tile
// 丢梯度，d292 12/19 tile × 448 = 5375 diff 精确吻合；通过用例的接收 tile 恒为
// 核末 tile 结构性免疫）。参照库内 pool_3d_big_kernel_ndhwc.h InitOutLocal 的
// MTE3_V SetFlag/WaitFlag 排空，CopyOut 后显式等待 MTE3 完成再 Reset 释放阶段池。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Mte3Drain()
{
    event_t eventIdMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
}

// ==================== VDrainToMte2（P0-46） ====================
// 阶段池 forward/backward 分时复用同一 UB: forward inputQue×2 与 backward
// output+grad 重叠（output 在前 [0, outSize), grad 紧随其后）。标量流异步发射
// 前向 V 指令后径直推进到反向: CopyInGrad 的 MTE2 写 gradQue_（自字节
// outputBufferSize 起 = inputQue buf0 的尾部行 + buf1 头部）时, V 管可能仍在
// 执行末窗口的输入 loads —— 末窗口若落在 buf0 且 kW > wOutputInner, 其尾部行
// （行号 ≥ outputBufferSize/(32B×cAligned)）被 grad 数据覆写 → argmax 停在
// 覆写边界前一行。mp3g_gr_mag_002 硅上指纹（确定性, 连跑同错）: kW=526 >
// wOutputInner=446, 末 wIdx=206 偶 → buf0, 末窗 argmax 13714+445=14159
// （恰为行 445 = 14272B/32B 边界）, 每n错 2 元素 × 2n = 4, max_abs_error
// = 13715（= grad 末值, grad 全部小于行 445 真值故 max 不再前进）。判别实验
// 全部吻合: V4（W=14243, 末 wIdx=207 奇 → buf1, 头部覆写为小 grad 值, 行 0
// 真值更大 → argmax 不受扰）/ V1（末窗 buf1）/ V3（outSize=7136B, 覆写区止于
// buf0 行 319, 末窗真值行 525 幸存）/ V2（kW=128 < 446, 尾部不入覆写区）皆过。
// AmDrain 的标量读延迟不足以覆盖大前向的 V 管积压（a3deep 小规模下恰好够用）。
// 修复: V→MTE2 事件对, 强制 grad DMA 等待 V 管排空全部前向 loads —— P0-40
// 已覆盖 MTE3 读 → 跨 tile MTE2 方向, 此处补 V loads → 本 tile MTE2 方向。
// 反向 y-Duplicate 本身在 V 管内按序排队, 天然在前向 loads 之后, 无需另护。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::VDrainToMte2()
{
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
}

} // namespace MaxPool3DGradNDHWCNameSpace

// ==================== 反向（BackwardBase 实现） ====================

namespace MaxPool3DGradNDHWCNameSpace {

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::ParseTilingData(
    const Pool3DGradNDHWCTilingData& tilingData)
{
    tilingData_ = tilingData;
    cDim_ = tilingData.cDim;
    argmaxBufferSize_ = tilingData.base.argmaxBufferSize;
    isPad_ = (tilingData.base.padD != 0 || tilingData.base.padH != 0 || tilingData.base.padW != 0 ||
              tilingData.base.padDBack != 0 || tilingData.base.padHBack != 0 || tilingData.base.padWBack != 0);
    vlT2_ = static_cast<int64_t>(V_REG_SIZE) / sizeof(INDEX_T);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::PStart(int64_t index, int64_t pad,
                                                                                             int64_t kernel,
                                                                                             int64_t dilation,
                                                                                             int64_t stride)
{
    if (stride == 0) {
        return 0;
    }
    return (index + pad < (kernel - 1) * dilation + 1) ? 0 : (index + pad - ((kernel - 1) * dilation + 1)) / stride + 1;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::PEnd(int64_t index, int64_t pad,
                                                                                           int64_t stride,
                                                                                           int64_t pooledSize)
{
    if (stride == 0) {
        return 0;
    }
    int64_t end = (index + pad) / stride + 1;
    return end < pooledSize ? end : pooledSize;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_.base.normalCoreProcessNum + loopNum;

    // 5D 分解: N → C → D → H → W
    int64_t cOuter = tilingData_.cOutputOuter;
    int64_t dOuter = tilingData_.base.dOutputOuter;
    int64_t hOuter = tilingData_.base.hOutputOuter;
    int64_t wOuter = tilingData_.base.wOutputOuter;

    nAxisIndex_ = baseBlockIdx / (cOuter * dOuter * hOuter * wOuter);
    int64_t rem1 = baseBlockIdx % (cOuter * dOuter * hOuter * wOuter);
    cAxisIndex_ = rem1 / (dOuter * hOuter * wOuter);
    int64_t rem2 = rem1 % (dOuter * hOuter * wOuter);
    dAxisIndex_ = rem2 / (hOuter * wOuter);
    int64_t rem3 = rem2 % (hOuter * wOuter);
    hAxisIndex_ = rem3 / wOuter;
    wAxisIndex_ = rem3 % wOuter;

    // 计算实际大小（处理尾部）
    nOutputActual_ = (nAxisIndex_ == tilingData_.base.highAxisOuter - 1) ? tilingData_.base.highAxisTail :
                                                                           tilingData_.base.highAxisInner;
    cOutputActual_ = (cAxisIndex_ == cOuter - 1) ? tilingData_.cOutputTail : tilingData_.cOutputInner;
    dOutputActual_ = (dAxisIndex_ == dOuter - 1) ? tilingData_.base.dOutputTail : tilingData_.base.dOutputInner;
    hOutputActual_ = (hAxisIndex_ == hOuter - 1) ? tilingData_.base.hOutputTail : tilingData_.base.hOutputInner;
    wOutputActual_ = (wAxisIndex_ == wOuter - 1) ? tilingData_.base.wOutputTail : tilingData_.base.wOutputInner;

    // y 区间 [x0, x_last] → 重算输出区间 [o0, o1)
    dArgmaxActualStart_ = PStart(dAxisIndex_ * tilingData_.base.dOutputInner, tilingData_.base.padD,
                                 tilingData_.base.dKernel, tilingData_.base.dilationD, tilingData_.base.dStride);
    dArgmaxActualEnd_ = PEnd(dAxisIndex_ * tilingData_.base.dOutputInner + dOutputActual_ - 1, tilingData_.base.padD,
                             tilingData_.base.dStride, tilingData_.base.dArgmax);
    hArgmaxActualStart_ = PStart(hAxisIndex_ * tilingData_.base.hOutputInner, tilingData_.base.padH,
                                 tilingData_.base.hKernel, tilingData_.base.dilationH, tilingData_.base.hStride);
    hArgmaxActualEnd_ = PEnd(hAxisIndex_ * tilingData_.base.hOutputInner + hOutputActual_ - 1, tilingData_.base.padH,
                             tilingData_.base.hStride, tilingData_.base.hArgmax);
    wArgmaxActualStart_ = PStart(wAxisIndex_ * tilingData_.base.wOutputInner, tilingData_.base.padW,
                                 tilingData_.base.wKernel, tilingData_.base.dilationW, tilingData_.base.wStride);
    wArgmaxActualEnd_ = PEnd(wAxisIndex_ * tilingData_.base.wOutputInner + wOutputActual_ - 1, tilingData_.base.padW,
                             tilingData_.base.wStride, tilingData_.base.wArgmax);

    // 重算数 N'
    dArgmaxActual_ = dArgmaxActualEnd_ - dArgmaxActualStart_;
    hArgmaxActual_ = hArgmaxActualEnd_ - hArgmaxActualStart_;
    wArgmaxActual_ = wArgmaxActualEnd_ - wArgmaxActualStart_;

    cAxisGradOffset_ = cAxisIndex_ * tilingData_.cOutputInner;
    int64_t blockElems = BLOCK_SIZE / sizeof(T);
    cAligned_ = (cOutputActual_ + blockElems - 1) / blockElems * blockElems;

    curDProBatchSize_ = tilingData_.base.dProBatchSize > dArgmaxActual_ ? dArgmaxActual_ :
                                                                          tilingData_.base.dProBatchSize;
    curHProBatchSize_ = tilingData_.base.hProBatchSize > hArgmaxActual_ ? hArgmaxActual_ :
                                                                          tilingData_.base.hProBatchSize;
    curWProBatchSize_ = tilingData_.base.wProBatchSize > wArgmaxActual_ ? wArgmaxActual_ :
                                                                          tilingData_.base.wProBatchSize;
}

// ==================== CopyInGrad ====================

// grad 按重算区间 [o0, o1) 从 GM 加载：UB 布局 [n][d'][h'][w'][cAligned]（per-W C 对齐）
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::CopyInGrad()
{
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();
    const int64_t C = cOutputActual_;
    const int64_t rowElt = wArgmaxActual_ * cAligned_;
    const int64_t planeElt = hArgmaxActual_ * rowElt;
    const int64_t batchElt = dArgmaxActual_ * planeElt;

    const int64_t gradStrideW = cDim_;
    const int64_t gradStrideH = tilingData_.base.wArgmax * gradStrideW;
    const int64_t gradStrideD = tilingData_.base.hArgmax * gradStrideH;
    const int64_t gradBase = nAxisIndex_ * tilingData_.base.highAxisInner * tilingData_.base.dArgmax * gradStrideD +
                             dArgmaxActualStart_ * gradStrideD + hArgmaxActualStart_ * gradStrideH +
                             wArgmaxActualStart_ * gradStrideW + cAxisGradOffset_;

    for (int64_t n = 0; n < nOutputActual_; n++) {
        int64_t gmOffset = gradBase + n * tilingData_.base.dArgmax * gradStrideD;
        int64_t ubOffset = n * batchElt;

        DataCopyExtParams copyParam;
        copyParam.blockCount = static_cast<uint16_t>(wArgmaxActual_);
        copyParam.blockLen = static_cast<uint32_t>(C * sizeof(T));
        copyParam.srcStride = static_cast<uint32_t>((cDim_ - C) * sizeof(T));
        copyParam.dstStride = 0;
        copyParam.rsv = 0;

        LoopModeParams loopParam;
        loopParam.loop1Size = static_cast<uint16_t>(hArgmaxActual_);
        loopParam.loop2Size = static_cast<uint16_t>(dArgmaxActual_);
        loopParam.loop1SrcStride = static_cast<uint32_t>(gradStrideH * sizeof(T));
        loopParam.loop2SrcStride = static_cast<uint32_t>(gradStrideD * sizeof(T));
        loopParam.loop1DstStride = static_cast<uint32_t>(rowElt * sizeof(T));
        loopParam.loop2DstStride = static_cast<uint32_t>(planeElt * sizeof(T));

        SetLoopModePara(loopParam, DataCopyMVType::OUT_TO_UB);
        DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
        DataCopyPad(gradLocal[static_cast<uint32_t>(ubOffset)], gradGm_[gmOffset], copyParam, padExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
    gradQue_.EnQue(gradLocal);
}

// ==================== CopyOut ====================

// y tile 写回 GM（[n][d][h][w][cAligned] → [N][D][H][W][C] 的 tile 切片）
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::CopyOut()
{
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();
    const int64_t C = cOutputActual_;
    const int64_t rowElt = wOutputActual_ * cAligned_;
    const int64_t planeElt = hOutputActual_ * rowElt;

    const int64_t yStrideW = cDim_;
    const int64_t yStrideH = tilingData_.base.wOutput * yStrideW;
    const int64_t yStrideD = tilingData_.base.hOutput * yStrideH;
    const int64_t yBase = nAxisIndex_ * tilingData_.base.highAxisInner * tilingData_.base.dOutput * yStrideD +
                          dAxisIndex_ * tilingData_.base.dOutputInner * yStrideD +
                          hAxisIndex_ * tilingData_.base.hOutputInner * yStrideH +
                          wAxisIndex_ * tilingData_.base.wOutputInner * yStrideW + cAxisGradOffset_;

    for (int64_t n = 0; n < nOutputActual_; n++) {
        int64_t gmOffset = yBase + n * tilingData_.base.dOutput * yStrideD;
        int64_t ubOffset = n * dOutputActual_ * planeElt;

        DataCopyExtParams copyParam;
        copyParam.blockCount = static_cast<uint16_t>(wOutputActual_);
        copyParam.blockLen = static_cast<uint32_t>(C * sizeof(T));
        copyParam.srcStride = 0;
        copyParam.dstStride = static_cast<uint32_t>((cDim_ - C) * sizeof(T));
        copyParam.rsv = 0;

        LoopModeParams loopParam;
        loopParam.loop1Size = static_cast<uint16_t>(hOutputActual_);
        loopParam.loop2Size = static_cast<uint16_t>(dOutputActual_);
        loopParam.loop1SrcStride = static_cast<uint32_t>(rowElt * sizeof(T));
        loopParam.loop2SrcStride = static_cast<uint32_t>(planeElt * sizeof(T));
        loopParam.loop1DstStride = static_cast<uint32_t>(yStrideH * sizeof(T));
        loopParam.loop2DstStride = static_cast<uint32_t>(yStrideD * sizeof(T));

        SetLoopModePara(loopParam, DataCopyMVType::UB_TO_OUT);
        DataCopyPad(yGm_[gmOffset], yLocal[static_cast<uint32_t>(ubOffset)], copyParam);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }
    outputQue_.FreeTensor(yLocal);
}

// ==================== ProcessNoArgmaxBlock ====================

// 重算区间为空的 tile：输出清零
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(nOutputActual_ * dOutputActual_ * hOutputActual_ * wOutputActual_ *
                                               cAligned_);
    LocalTensor<T> yLocal = outputQue_.AllocTensor<T>();
    Duplicate(yLocal, T(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
}

// ==================== Backward ====================

// 反向编排：清零累加缓冲 → 取 grad → scatter（读 forward 产出的 argmaxBuff_）→ 写回
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::Backward()
{
    uint32_t calcCount = static_cast<uint32_t>(nOutputActual_ * dOutputActual_ * hOutputActual_ * wOutputActual_ *
                                               cAligned_);
    LocalTensor<float> yLocal = outputQue_.AllocTensor<float>();
    Duplicate(yLocal, 0.f, calcCount);
    // y-tile 清零须对 SingleLineProcessVF 内的 Reg 域 gather 可见: Duplicate 走
    // tensor API, gather 走裸 __ubuf__ 指针, 编译器无别名信息, 栅栏隔开。
    // 须用 PIPE_ALL 而非 PIPE_V: Backward() 为共享 Base, 小 kernel 的 Process
    // （impl_gather.h）无大 kernel 的显式 drain 阵列（VDrainToMte2/Mte3Drain）,
    // 全管线栅栏在此语境下承担隐藏 MTE 排空职责——窄化为 PIPE_V 后
    // mp3g_rd_mag_011 硅上确定性复现 FLT_MAX/inf 垃圾（同事 PIPE_ALL 版 PASS,
    // 逐函数 diff 确认此为小 kernel 路径唯一功能差异）
    PipeBarrier<PIPE_ALL>();
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.Get<INDEX_T>();

    // scatter（读 forward 产出的 argmaxBuff_）。四级级联按 lane 容量逐级升阶;
    // 多窗打包路径曾硅上散射偏移塌缩（101_53）后降级 SingleLine——本轮在修复
    // TBufPool bufId 回收 + Mte3Drain + 阶段栅栏地基后恢复级联（未降级分发
    // 原版取自 git 历史）
    BackwardCompute((__ubuf__ float*)yLocal.GetPhyAddr(), (__ubuf__ T*)gradLocal.GetPhyAddr(),
                    (__ubuf__ INDEX_T*)argmaxLocal.GetPhyAddr());
    // DataCopyScatter 的 UB 写对后续 in-place Cast 的可见性无隐式保证:
    // 散射 store 未排空时 Cast 读到清零态 → 梯度丢失（a3deep 硅上复现）。
    // 同上: 共享 Base 兼小 kernel 语境须 PIPE_ALL（同事版原样）
    PipeBarrier<PIPE_ALL>();

    if constexpr (std::negation<std::is_same<T, float>>::value) {
        Cast(yLocal.ReinterpretCast<T>(), yLocal, RoundMode::CAST_RINT, calcCount);
    }
    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

// ==================== 模式生成（张量级, P0-35 镜像修复） ====================
// 寄存器域 Arange/Div 手搓链（原 GenInitial*IndicesNdhwc, 模式寄存器经引用跨函数
// 且长寿命存活）在打包路径硅上产出全零/垃圾——正向 A3 曾以探针 111/112 实证并修复
// （d28a8635e: 改 shipped 张量级生成写 helpBuf + LoadAlign 装载）; 反向 101_53 塌缩
// 同症, 恢复级联后 bk_bign50/2000 复现（仅 lane-0 活跃的退化结构"0/x=0"免疫,
// mod-C 全 lane 分解形态整寄存器批次错位）。本实现: VEC 域 StoreAlign 写 helpBuf
// 槽位 + LocalMemBar<VST,VLD> + LoadAlign, 模式寄存器不再跨函数存活。
// 槽位自 helpBuf word 64 起（word 0 为 AmDrain sink）, 每槽 64×int32 = 256B,
// 最大槽 13 → 占用 [256B, 4352B) ⊂ helpBuf 5120B。
constexpr int32_t PATTERN_BASE_WORD = 64;
constexpr int32_t PATTERN_STRIDE_WORD = 64;

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::GenPattern2D(
    AscendC::Reg::RegTensor<int32_t>& indexReg, int32_t groupStride, int32_t cCnt, int32_t slot)
{
    // lane = g*cCnt + c → offset = g*groupStride + c
    __ubuf__ int32_t* dstAddr = (__ubuf__ int32_t*)helpBuf_.template Get<int32_t>().GetPhyAddr() + PATTERN_BASE_WORD +
                                slot * PATTERN_STRIDE_WORD;
    AscendC::Reg::RegTensor<int32_t> laneReg;
    AscendC::Reg::RegTensor<int32_t> gReg;
    AscendC::Reg::RegTensor<int32_t> cReg;
    AscendC::Reg::RegTensor<int32_t> cCntReg;
    AscendC::Reg::MaskReg p0 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Arange(laneReg, 0);
    AscendC::Reg::Duplicate(cCntReg, cCnt, p0);
    AscendC::Reg::Div(gReg, laneReg, cCntReg, p0);
    AscendC::Reg::Mul(cReg, gReg, cCntReg, p0);
    AscendC::Reg::Sub(cReg, laneReg, cReg, p0);
    AscendC::Reg::Muls(gReg, gReg, groupStride, p0);
    AscendC::Reg::Add(gReg, gReg, cReg, p0);
    AscendC::Reg::StoreAlign(dstAddr, gReg, p0);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    AscendC::Reg::LoadAlign(indexReg, dstAddr);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::GenPattern3D(
    AscendC::Reg::RegTensor<int32_t>& indexReg, int32_t hiGroupStride, int32_t loGroupStride, int32_t loGroupCount,
    int32_t cCnt, int32_t slot)
{
    // lane = hi*(loCnt*cCnt) + lo*cCnt + c → offset = hi*hiStride + lo*loStride + c
    __ubuf__ int32_t* dstAddr = (__ubuf__ int32_t*)helpBuf_.template Get<int32_t>().GetPhyAddr() + PATTERN_BASE_WORD +
                                slot * PATTERN_STRIDE_WORD;
    AscendC::Reg::RegTensor<int32_t> laneReg;
    AscendC::Reg::RegTensor<int32_t> hiReg;
    AscendC::Reg::RegTensor<int32_t> loReg;
    AscendC::Reg::RegTensor<int32_t> remReg;
    AscendC::Reg::RegTensor<int32_t> cReg;
    AscendC::Reg::RegTensor<int32_t> cCntReg;
    AscendC::Reg::RegTensor<int32_t> loCntReg;
    AscendC::Reg::MaskReg p0 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Arange(laneReg, 0);
    AscendC::Reg::Duplicate(cCntReg, cCnt, p0);
    AscendC::Reg::Duplicate(loCntReg, loGroupCount, p0);
    AscendC::Reg::Mul(remReg, loCntReg, cCntReg, p0);
    AscendC::Reg::Div(hiReg, laneReg, remReg, p0);
    AscendC::Reg::Mul(remReg, hiReg, remReg, p0);
    AscendC::Reg::Sub(remReg, laneReg, remReg, p0);
    AscendC::Reg::Div(loReg, remReg, cCntReg, p0);
    AscendC::Reg::Mul(cReg, loReg, cCntReg, p0);
    AscendC::Reg::Sub(cReg, remReg, cReg, p0);
    AscendC::Reg::Muls(hiReg, hiReg, hiGroupStride, p0);
    AscendC::Reg::Muls(loReg, loReg, loGroupStride, p0);
    AscendC::Reg::Add(hiReg, hiReg, loReg, p0);
    AscendC::Reg::Add(hiReg, hiReg, cReg, p0);
    AscendC::Reg::StoreAlign(dstAddr, hiReg, p0);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    AscendC::Reg::LoadAlign(indexReg, dstAddr);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::GenPattern4D(
    AscendC::Reg::RegTensor<int32_t>& indexReg, int32_t dGroupStride, int32_t hGroupStride, int32_t wGroupStride,
    int32_t wGroupCount, int32_t hGroupCount, int32_t cCnt, int32_t slot)
{
    // lane = d*(hC*wC*C) + h*(wC*C) + w*C + c → offset = d*dS + h*hS + w*wS + c
    __ubuf__ int32_t* dstAddr = (__ubuf__ int32_t*)helpBuf_.template Get<int32_t>().GetPhyAddr() + PATTERN_BASE_WORD +
                                slot * PATTERN_STRIDE_WORD;
    AscendC::Reg::RegTensor<int32_t> laneReg;
    AscendC::Reg::RegTensor<int32_t> dReg;
    AscendC::Reg::RegTensor<int32_t> hReg;
    AscendC::Reg::RegTensor<int32_t> wReg;
    AscendC::Reg::RegTensor<int32_t> remReg;
    AscendC::Reg::RegTensor<int32_t> rem2Reg;
    AscendC::Reg::RegTensor<int32_t> cReg;
    AscendC::Reg::RegTensor<int32_t> tmpReg;
    AscendC::Reg::RegTensor<int32_t> cCntReg;
    AscendC::Reg::RegTensor<int32_t> wCntReg;
    AscendC::Reg::RegTensor<int32_t> hCntReg;
    AscendC::Reg::RegTensor<int32_t> wcReg;
    AscendC::Reg::RegTensor<int32_t> hwcReg;
    AscendC::Reg::MaskReg p0 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Arange(laneReg, 0);
    AscendC::Reg::Duplicate(cCntReg, cCnt, p0);
    AscendC::Reg::Duplicate(wCntReg, wGroupCount, p0);
    AscendC::Reg::Duplicate(hCntReg, hGroupCount, p0);
    AscendC::Reg::Mul(wcReg, wCntReg, cCntReg, p0);
    AscendC::Reg::Mul(hwcReg, wcReg, hCntReg, p0);
    AscendC::Reg::Div(dReg, laneReg, hwcReg, p0);
    AscendC::Reg::Mul(tmpReg, dReg, hwcReg, p0);
    AscendC::Reg::Sub(remReg, laneReg, tmpReg, p0);
    AscendC::Reg::Div(hReg, remReg, wcReg, p0);
    AscendC::Reg::Mul(tmpReg, hReg, wcReg, p0);
    AscendC::Reg::Sub(rem2Reg, remReg, tmpReg, p0);
    AscendC::Reg::Div(wReg, rem2Reg, cCntReg, p0);
    AscendC::Reg::Mul(tmpReg, wReg, cCntReg, p0);
    AscendC::Reg::Sub(cReg, rem2Reg, tmpReg, p0);
    AscendC::Reg::Muls(dReg, dReg, dGroupStride, p0);
    AscendC::Reg::Muls(hReg, hReg, hGroupStride, p0);
    AscendC::Reg::Muls(wReg, wReg, wGroupStride, p0);
    AscendC::Reg::Add(dReg, dReg, hReg, p0);
    AscendC::Reg::Add(dReg, dReg, wReg, p0);
    AscendC::Reg::Add(dReg, dReg, cReg, p0);
    AscendC::Reg::StoreAlign(dstAddr, dReg, p0);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    AscendC::Reg::LoadAlign(indexReg, dstAddr);
}

// ==================== Scatter 策略 ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::SingleLineProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    int32_t wInput = static_cast<int32_t>(tilingData_.base.wOutput);
    int32_t hInput = static_cast<int32_t>(tilingData_.base.hOutput);
    int32_t hwInput = hInput * wInput;
    int32_t wOutput = static_cast<int32_t>(tilingData_.base.wArgmax);
    int32_t hOutput = static_cast<int32_t>(tilingData_.base.hArgmax);
    int32_t hwOutput = hOutput * wOutput;
    int32_t wOutputActual = static_cast<int32_t>(wOutputActual_);
    int32_t hOutputActual = static_cast<int32_t>(hOutputActual_);
    int32_t dOutputActual = static_cast<int32_t>(dOutputActual_);
    int32_t dhOutputActual = hOutputActual * wOutputActual;
    int32_t curDIndex = static_cast<int32_t>(dAxisIndex_ * tilingData_.base.dOutputInner);
    int32_t curHIndex = static_cast<int32_t>(hAxisIndex_ * tilingData_.base.hOutputInner);
    int32_t curWIndex = static_cast<int32_t>(wAxisIndex_ * tilingData_.base.wOutputInner);
    int32_t cOutputAligned = static_cast<int32_t>(cAligned_);
    int32_t cStride = cOutputAligned;
    // y UB tile 布局 [n][dAct][hAct][wAct][cAligned]: 按 tile 步长扣除 tile 原点
    int32_t baseOffsetConst = -(curDIndex * dhOutputActual + curHIndex * wOutputActual + curWIndex) * cStride;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    uint16_t dArgmaxActual = static_cast<uint16_t>(dArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    int64_t wArgmaxActual = wArgmaxActual_;
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cActual = cOutputActual;

    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t cRepeatimes = static_cast<uint16_t>(cOutputActual / computeSizeFP32);
    uint16_t cRemain = static_cast<uint16_t>(cOutputActual - cRepeatimes * computeSizeFP32);

    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hwInput));
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wInput));

    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> dLowerReg;
        AscendC::Reg::RegTensor<int32_t> wLowerReg;
        AscendC::Reg::RegTensor<int32_t> hLowerReg;
        AscendC::Reg::RegTensor<int32_t> dUpperReg;
        AscendC::Reg::RegTensor<int32_t> hUpperReg;
        AscendC::Reg::RegTensor<int32_t> wUpperReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::Reg::Duplicate(dLowerReg, int32_t(curDIndex));
            AscendC::Reg::Duplicate(hLowerReg, int32_t(curHIndex));
            AscendC::Reg::Duplicate(wLowerReg, int32_t(curWIndex));
            AscendC::Reg::Duplicate(dUpperReg, int32_t(dOutputActual + curDIndex));
            AscendC::Reg::Duplicate(hUpperReg, int32_t(hOutputActual + curHIndex));
            AscendC::Reg::Duplicate(wUpperReg, int32_t(wOutputActual + curWIndex));
        }
        AscendC::Reg::RegTensor<uint32_t> magicHWReg;
        AscendC::Reg::RegTensor<uint32_t> magicWReg;
        AscendC::Reg::Duplicate(magicHWReg, magicHW);
        AscendC::Reg::Duplicate(magicWReg, magicW);

        AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
        AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
        AscendC::Reg::RegTensor<int32_t> initialRegIndex;
        AscendC::Reg::Arange(initialRegIndex, 0);
        AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::RegTensor<int32_t> cIncReg;

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nGradOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cStride;
            uint32_t nArgmaxOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cActual;
            // argmax 值解码用全量维度 (hwInput/wInput); y 写偏移在 tile 口径下计算 (baseOffset 按 tile 步长扣除原点)
            int32_t baseOffset = int32_t(nIdx * dOutputActual * dhOutputActual * cStride) + baseOffsetConst;
            for (uint16_t dIdx = 0; dIdx < dArgmaxActual; ++dIdx) {
                uint32_t dGradBase = dIdx * hArgmaxActual * wArgmaxActual * cStride + nGradOffset;
                uint32_t dArgmaxBase = dIdx * hArgmaxActual * wArgmaxActual * cActual + nArgmaxOffset;
                for (uint16_t hIdx = 0; hIdx < hArgmaxActual; ++hIdx) {
                    uint32_t dhGradBase = hIdx * wArgmaxActual * cStride + dGradBase;
                    uint32_t dhArgmaxBase = hIdx * wArgmaxActual * cActual + dArgmaxBase;
                    for (uint16_t wIdx = 0; wIdx < wArgmaxActual; ++wIdx) {
                        uint32_t dhwGradBase = wIdx * cStride + dhGradBase;
                        uint32_t dhwArgmaxBase = wIdx * cActual + dhArgmaxBase;
                        for (uint16_t cRepeatIdx = 0; cRepeatIdx < cRepeatimes; ++cRepeatIdx) {
                            uint32_t cOffset = cRepeatIdx * computeSizeFP32;
                            uint32_t gradOffset = dhwGradBase + cOffset;
                            uint32_t argmaxOffset = dhwArgmaxBase + cOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(gradOffset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegIndex, static_cast<int32_t>(argmaxOffset),
                                               allMaskU32);
                            AscendC::Reg::Arange(cIncReg, static_cast<int32_t>(cOffset));
                            DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                                computeSizeFP32, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput,
                                hwInput, baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                        if (cRemain > 0) {
                            uint32_t cOffset = cRepeatimes * computeSizeFP32;
                            uint32_t gradOffset = dhwGradBase + cOffset;
                            uint32_t argmaxOffset = dhwArgmaxBase + cOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(gradOffset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegIndex, static_cast<int32_t>(argmaxOffset),
                                               allMaskU32);
                            AscendC::Reg::Arange(cIncReg, static_cast<int32_t>(cOffset));
                            DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, cRemain,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                                wUpperReg);
                        }
                    }
                }
            }
        }
        // 末窗散射 store → 后续 in-place Cast 读的 VST→VLD 有序（avg_pool3_d_grad
        // DoMulCNdhwc 末尾同款）; 坑账 #6: LocalMemBar 须在 __VEC_SCOPE__ 内
        AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    }
}

// ==================== BackwardCompute ====================

// 四级 Scatter 级联分发（未降级原版）:
// lane 容量护栏（精度/除零保护, 置于启发式条件之前）—— 多 lane 分支的 lane 结构
// 为 (空间批, C), 一个向量寄存器仅 64 个 fp32 lane:
//   - WC   要求 concurrencyCount = 64/C >= 1（即 C <= 64）, 否则 concurrencyCount=0 除零;
//   - HWC  另要求 wFullBatchCount*C <= 64（保证 hConcurrentCount >= 1）;
//   - DHWC 另要求 hFullBatchCount*wFullBatchCount*C <= 64（保证 dConcurrentCount >= 1）。
// 不满足时回退更简单分支（C 并行对任意 C 安全, WC 对任意 wFullBatchCount 安全）。
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::BackwardCompute(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // P0-42: b16（fp16/bf16）打包路径零硅上证据, 且 fp16×C=64 满组已 VEC_ERROR
    // （mp3g_gr_anc_g1_10 崩溃; g1_12/g2_04 经共享 Backward 波及小 kernel）—— b16
    // 一律走硅上已验证的 SingleLine, 打包路径待专项硅上验证后恢复。
    if constexpr (std::negation<std::is_same<T, float>>::value) {
        SingleLineProcessVF(yAddr, gradAddr, argmaxAddr);
        return;
    }
    uint32_t wConcurrentCount = curWProBatchSize_ > 0 ? static_cast<uint32_t>(wArgmaxActual_ / curWProBatchSize_) : 0;
    uint32_t hConcurrentCount = curHProBatchSize_ > 0 ? static_cast<uint32_t>(hArgmaxActual_ / curHProBatchSize_) : 0;
    uint32_t dConcurrentCount = curDProBatchSize_ > 0 ? static_cast<uint32_t>(dArgmaxActual_ / curDProBatchSize_) : 0;

    const uint32_t computeSizeFP32 = static_cast<uint32_t>(V_REG_SIZE) / sizeof(float);
    const uint32_t cActualU32 = static_cast<uint32_t>(cOutputActual_);
    const bool fitWC = cActualU32 > 0 && cActualU32 <= computeSizeFP32;
    const bool fitHWC = fitWC && wConcurrentCount * cActualU32 <= computeSizeFP32;
    const bool fitDHWC = fitHWC && hConcurrentCount * wConcurrentCount * cActualU32 <= computeSizeFP32;

    // 结构填满护栏: 打包级并发 lane 数须被实际 batch 数填满——退化结构（batch <
    // concurrent, 如 bk_bign2000 dFull=1 < dConc=32）余量段部分激活 lane 的 gather
    // 偏移越出 argmax/grad 缓冲, 读到模式区/池尾的"可解码入 tile"小值,
    // FilterMask3D 放行 → 恒定垃圾散射到 y 原点（101_53 塌缩同指纹）。未填满逐级
    // 回退; 满结构（bk_bign50 mask0=64）模式修复后硅上已绿。
    const uint32_t concW = computeSizeFP32 / cActualU32;
    const bool fillW = fitWC && wConcurrentCount >= concW && wConcurrentCount > 0;
    const uint32_t concH = fillW ? concW / wConcurrentCount : 0;
    const bool fillH = fillW && hConcurrentCount >= concH && hConcurrentCount > 0;
    const uint32_t concD = fillH ? concH / hConcurrentCount : 0;
    const bool fillD = fillH && dConcurrentCount >= concD;

    if (concW <= 1 || wConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) > V_REG_SIZE || !fitWC || !fillW) {
        SingleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) > V_REG_SIZE || !fitHWC || !fillH) {
        MultipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) > V_REG_SIZE ||
               !fitDHWC || !fillD) {
        MultipleLineDhwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        MultipleLineProcessVF2(yAddr, gradAddr, argmaxAddr);
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineHwProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    int32_t wInput = static_cast<int32_t>(tilingData_.base.wOutput);
    int32_t hInput = static_cast<int32_t>(tilingData_.base.hOutput);
    int32_t hwInput = hInput * wInput;
    int32_t wOutput = static_cast<int32_t>(tilingData_.base.wArgmax);
    int32_t hOutput = static_cast<int32_t>(tilingData_.base.hArgmax);
    int32_t hwOutput = hOutput * wOutput;
    int32_t wOutputActual = static_cast<int32_t>(wOutputActual_);
    int32_t hOutputActual = static_cast<int32_t>(hOutputActual_);
    int32_t dOutputActual = static_cast<int32_t>(dOutputActual_);
    int32_t dhOutputActual = hOutputActual * wOutputActual;
    int32_t curDIndex = static_cast<int32_t>(dAxisIndex_ * tilingData_.base.dOutputInner);
    int32_t curHIndex = static_cast<int32_t>(hAxisIndex_ * tilingData_.base.hOutputInner);
    int32_t curWIndex = static_cast<int32_t>(wAxisIndex_ * tilingData_.base.wOutputInner);
    int32_t cOutputAligned = static_cast<int32_t>(cAligned_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cStride = cOutputAligned;
    int32_t cActual = cOutputActual;
    // y UB tile 布局 [n][dAct][hAct][wAct][cAligned]: 按 tile 步长扣除 tile 原点
    int32_t baseOffsetConst = -(curDIndex * dhOutputActual + curHIndex * wOutputActual + curWIndex) * cStride;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    uint16_t dArgmaxActual = static_cast<uint16_t>(dArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    int32_t wArgmaxActual = static_cast<int32_t>(wArgmaxActual_);
    // clamp 到实际范围, 与 BackwardCompute 分发条件一致
    uint16_t wProBatchSize = static_cast<uint16_t>(tilingData_.base.wProBatchSize);
    wProBatchSize = (wProBatchSize > wArgmaxActual) ? static_cast<uint16_t>(wArgmaxActual) : wProBatchSize;

    uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual) / wProBatchSize;
    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSizeFP32 / static_cast<uint16_t>(cOutputActual);
    uint16_t repeatimes = static_cast<uint16_t>(wFullBatchCount / concurrencyCount);
    uint32_t wRemain = static_cast<uint32_t>(wArgmaxActual) - repeatimes * wProBatchSize * concurrencyCount;
    uint32_t wRemainBatch = wRemain / wProBatchSize;
    uint16_t wRemainTail = static_cast<uint16_t>(wRemain - wRemainBatch * wProBatchSize);
    uint32_t mask0 = concurrencyCount * cOutputActual;
    uint32_t mask1 = wRemainBatch * cOutputActual;
    uint32_t mask2 = cOutputActual;

    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hwInput));
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wInput));
    // FastDiv 魔数须在 VEC 域外预算（域内禁止除法）
    DivMagic divC = PrecomputeDiv(static_cast<uint32_t>(cOutputActual));
    int32_t wBatchStride = wProBatchSize * cStride;
    int32_t wBatchStrideA = wProBatchSize * cActual;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cStride;
        uint32_t nArgmaxOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cActual;
        int32_t baseOffset = int32_t(nIdx * dOutputActual * dhOutputActual * cStride) + baseOffsetConst;
        for (uint16_t dIdx = 0; dIdx < dArgmaxActual; ++dIdx) {
            uint32_t dGradBase = dIdx * hArgmaxActual * wArgmaxActual * cStride + nGradOffset;
            uint32_t dArgmaxBase = dIdx * hArgmaxActual * wArgmaxActual * cActual + nArgmaxOffset;
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; ++hIdx) {
                uint32_t dhGradBase = hIdx * wArgmaxActual * cStride + dGradBase;
                uint32_t dhArgmaxBase = hIdx * wArgmaxActual * cActual + dArgmaxBase;
                __VEC_SCOPE__
                {
                    AscendC::Reg::RegTensor<int32_t> dLowerReg;
                    AscendC::Reg::RegTensor<int32_t> wLowerReg;
                    AscendC::Reg::RegTensor<int32_t> hLowerReg;
                    AscendC::Reg::RegTensor<int32_t> dUpperReg;
                    AscendC::Reg::RegTensor<int32_t> hUpperReg;
                    AscendC::Reg::RegTensor<int32_t> wUpperReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::Reg::Duplicate(dLowerReg, int32_t(curDIndex));
                        AscendC::Reg::Duplicate(hLowerReg, int32_t(curHIndex));
                        AscendC::Reg::Duplicate(wLowerReg, int32_t(curWIndex));
                        AscendC::Reg::Duplicate(dUpperReg, int32_t(dOutputActual + curDIndex));
                        AscendC::Reg::Duplicate(hUpperReg, int32_t(hOutputActual + curHIndex));
                        AscendC::Reg::Duplicate(wUpperReg, int32_t(wOutputActual + curWIndex));
                    }
                    AscendC::Reg::RegTensor<uint32_t> magicHWReg;
                    AscendC::Reg::RegTensor<uint32_t> magicWReg;
                    AscendC::Reg::Duplicate(magicHWReg, magicHW);
                    AscendC::Reg::Duplicate(magicWReg, magicW);
                    AscendC::Reg::RegTensor<int32_t> initialRegIndex;
                    GenPattern2D(initialRegIndex, wBatchStride, cOutputActual, 0);
                    AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
                    GenPattern2D(initialRegArgmax, wBatchStrideA, cOutputActual, 1);
                    AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
                    PoolGradCommon::Gen2DIndexOne((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne, 1, 1);
                    AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
                    AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
                    AscendC::Reg::RegTensor<int32_t> cIncReg;
                    AscendC::Reg::Arange(cIncReg, 0);
                    AscendC::Reg::MaskReg
                        allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; ++wRepeatIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize) * cStride +
                                              dhGradBase;
                            uint32_t argmaxOff = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize) * cActual +
                                                 dhArgmaxBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff),
                                               allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask0,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize) * cStride +
                                          dhGradBase;
                        uint32_t argmaxOff = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize) * cActual +
                                             dhArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask1, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                           repeatimes * concurrencyCount * wProBatchSize) *
                                              cStride +
                                          dhGradBase;
                        uint32_t argmaxOff = (wBatchIdx + wRemainBatch * wProBatchSize +
                                              repeatimes * concurrencyCount * wProBatchSize) *
                                                 cActual +
                                             dhArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegIndexOne, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask2, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned, cIncReg,
                            dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    // 末窗散射 store → 后续 in-place Cast 读的 VST→VLD 有序（avg_pool3_d_grad DoMulCNdhwc 末尾同款）
                    // 坑账 #6: LocalMemBar 须在 __VEC_SCOPE__ 内
                    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
                }
            }
        }
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineDhwProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    int32_t wInput = static_cast<int32_t>(tilingData_.base.wOutput);
    int32_t hInput = static_cast<int32_t>(tilingData_.base.hOutput);
    int32_t hwInput = hInput * wInput;
    int32_t wOutput = static_cast<int32_t>(tilingData_.base.wArgmax);
    int32_t hOutput = static_cast<int32_t>(tilingData_.base.hArgmax);
    int32_t hwOutput = hOutput * wOutput;
    int32_t wOutputActual = static_cast<int32_t>(wOutputActual_);
    int32_t hOutputActual = static_cast<int32_t>(hOutputActual_);
    int32_t dOutputActual = static_cast<int32_t>(dOutputActual_);
    int32_t dhOutputActual = hOutputActual * wOutputActual;
    int32_t curDIndex = static_cast<int32_t>(dAxisIndex_ * tilingData_.base.dOutputInner);
    int32_t curHIndex = static_cast<int32_t>(hAxisIndex_ * tilingData_.base.hOutputInner);
    int32_t curWIndex = static_cast<int32_t>(wAxisIndex_ * tilingData_.base.wOutputInner);
    int32_t cOutputAligned = static_cast<int32_t>(cAligned_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cStride = cOutputAligned;
    int32_t cActual = cOutputActual;
    // y UB tile 布局 [n][dAct][hAct][wAct][cAligned]: 按 tile 步长扣除 tile 原点
    int32_t baseOffsetConst = -(curDIndex * dhOutputActual + curHIndex * wOutputActual + curWIndex) * cStride;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    uint16_t dArgmaxActual = static_cast<uint16_t>(dArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    int32_t wArgmaxActual = static_cast<int32_t>(wArgmaxActual_);
    // clamp 到实际范围, 与 BackwardCompute 分发条件一致
    uint16_t hProBatchSize = static_cast<uint16_t>(tilingData_.base.hProBatchSize);
    hProBatchSize = (hProBatchSize > hArgmaxActual) ? hArgmaxActual : hProBatchSize;
    uint16_t wProBatchSize = static_cast<uint16_t>(tilingData_.base.wProBatchSize);
    wProBatchSize = (wProBatchSize > wArgmaxActual) ? static_cast<uint16_t>(wArgmaxActual) : wProBatchSize;

    uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual) / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t wRemainTail = static_cast<uint16_t>(wArgmaxActual) - wProBatchSize * wFullBatchCount;
    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSizeFP32 / static_cast<uint16_t>(cOutputActual);
    uint16_t hConcurrentCount = concurrencyCount / static_cast<uint16_t>(wFullBatchCount);
    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;
    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t maskBlock = wFullBatchCount * hConcurrentCount * cOutputActual;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount * cOutputActual;
    uint32_t maskRemainTail = wFullBatchCount * cOutputActual;
    uint32_t blockOne = hConcurrentCount * cOutputActual;
    uint32_t remainBatchOne = hRemainBatchCount * cOutputActual;
    uint32_t remainTailOne = cOutputActual;

    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hwInput));
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wInput));
    // FastDiv 魔数须在 VEC 域外预算（域内禁止除法）
    DivMagic divC = PrecomputeDiv(static_cast<uint32_t>(cOutputActual));
    int32_t hBatchStride = hProBatchSize * wArgmaxActual * cStride;
    int32_t wBatchStride = wProBatchSize * cStride;
    int32_t hBatchStrideA = hProBatchSize * wArgmaxActual * cActual;
    int32_t wBatchStrideA = wProBatchSize * cActual;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cStride;
        uint32_t nArgmaxOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cActual;
        int32_t baseOffset = int32_t(nIdx * dOutputActual * dhOutputActual * cStride) + baseOffsetConst;
        for (uint16_t dIdx = 0; dIdx < dArgmaxActual; ++dIdx) {
            uint32_t dGradBase = dIdx * hArgmaxActual * wArgmaxActual * cStride + nGradOffset;
            uint32_t dArgmaxBase = dIdx * hArgmaxActual * wArgmaxActual * cActual + nArgmaxOffset;
            __VEC_SCOPE__
            {
                AscendC::Reg::RegTensor<int32_t> dLowerReg;
                AscendC::Reg::RegTensor<int32_t> wLowerReg;
                AscendC::Reg::RegTensor<int32_t> hLowerReg;
                AscendC::Reg::RegTensor<int32_t> dUpperReg;
                AscendC::Reg::RegTensor<int32_t> hUpperReg;
                AscendC::Reg::RegTensor<int32_t> wUpperReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::Reg::Duplicate(dLowerReg, int32_t(curDIndex));
                    AscendC::Reg::Duplicate(hLowerReg, int32_t(curHIndex));
                    AscendC::Reg::Duplicate(wLowerReg, int32_t(curWIndex));
                    AscendC::Reg::Duplicate(dUpperReg, int32_t(dOutputActual + curDIndex));
                    AscendC::Reg::Duplicate(hUpperReg, int32_t(hOutputActual + curHIndex));
                    AscendC::Reg::Duplicate(wUpperReg, int32_t(wOutputActual + curWIndex));
                }
                AscendC::Reg::RegTensor<uint32_t> magicHWReg;
                AscendC::Reg::RegTensor<uint32_t> magicWReg;
                AscendC::Reg::Duplicate(magicHWReg, magicHW);
                AscendC::Reg::Duplicate(magicWReg, magicW);
                AscendC::Reg::RegTensor<int32_t> initialRegIndex;
                GenPattern3D(initialRegIndex, hBatchStride, wBatchStride, static_cast<int32_t>(wFullBatchCount),
                             cOutputActual, 0);
                AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
                GenPattern3D(initialRegArgmax, hBatchStrideA, wBatchStrideA, static_cast<int32_t>(wFullBatchCount),
                             cOutputActual, 1);
                AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
                GenPattern2D(initialRegIndexOne, hBatchStride, cOutputActual, 2);
                AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
                GenPattern2D(initialRegArgmaxOne, hBatchStrideA, cOutputActual, 3);
                AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
                GenPattern2D(initialRegIndexWBatch, wBatchStride, cOutputActual, 10);
                AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
                GenPattern2D(initialRegArgmaxWBatch, wBatchStrideA, cOutputActual, 11);
                AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
                AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
                AscendC::Reg::RegTensor<int32_t> cIncReg;
                AscendC::Reg::Arange(cIncReg, 0);
                AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

                for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; ++hIdx) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                               hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                  cStride +
                                              dGradBase;
                            uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                                  hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                     cActual +
                                                 dArgmaxBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff),
                                               allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, maskBlock,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wArgmaxActual +
                                               hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                  cStride +
                                              dGradBase;
                            uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                                  hProBatchIdx * wArgmaxActual +
                                                  hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                     cActual +
                                                 dArgmaxBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxOne, static_cast<int32_t>(argmaxOff),
                                               allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, blockOne,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                }
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                              cStride +
                                          dGradBase;
                        uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                              blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                                 cActual +
                                             dArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, maskRemainBatch,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                            dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                            cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                            hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                              cStride +
                                          dGradBase;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              hProBatchIdx * wArgmaxActual +
                                              blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                                 cActual +
                                             dArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxOne, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, remainBatchOne,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                            dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                            cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                            hUpperReg, wUpperReg);
                    }
                }
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                              cStride +
                                          dGradBase;
                        uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                              hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                              blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                                 cActual +
                                             dArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWBatch, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWBatch, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, maskRemainTail,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                            dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                            cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                            hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                           hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                              cStride +
                                          dGradBase;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              hProBatchIdx * wArgmaxActual +
                                              hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                              blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                                 cActual +
                                             dArgmaxBase;
                        AscendC::Reg::RegTensor<int32_t> initialRegIndexTailOne;
                        PoolGradCommon::Gen2DIndexOne((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTailOne, 1, 1);
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTailOne, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegIndexTailOne, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, remainTailOne,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                            dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                            cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
                // 末窗散射 store → 后续 in-place Cast 读的 VST→VLD 有序（avg_pool3_d_grad DoMulCNdhwc 末尾同款）
                // 坑账 #6: LocalMemBar 须在 __VEC_SCOPE__ 内
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
            }
        }
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineProcessVF2(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    constexpr int32_t V_REG_SIZE = platform::GetVRegSize();

    int32_t wInput = static_cast<int32_t>(tilingData_.base.wOutput);
    int32_t hInput = static_cast<int32_t>(tilingData_.base.hOutput);
    int32_t hwInput = hInput * wInput;
    int32_t wOutput = static_cast<int32_t>(tilingData_.base.wArgmax);
    int32_t hOutput = static_cast<int32_t>(tilingData_.base.hArgmax);
    int32_t hwOutput = hOutput * wOutput;
    int32_t wOutputActual = static_cast<int32_t>(wOutputActual_);
    int32_t hOutputActual = static_cast<int32_t>(hOutputActual_);
    int32_t dOutputActual = static_cast<int32_t>(dOutputActual_);
    int32_t dhOutputActual = hOutputActual * wOutputActual;
    int32_t curDIndex = static_cast<int32_t>(dAxisIndex_ * tilingData_.base.dOutputInner);
    int32_t curHIndex = static_cast<int32_t>(hAxisIndex_ * tilingData_.base.hOutputInner);
    int32_t curWIndex = static_cast<int32_t>(wAxisIndex_ * tilingData_.base.wOutputInner);
    int32_t cOutputAligned = static_cast<int32_t>(cAligned_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cStride = cOutputAligned;
    int32_t cActual = cOutputActual;
    // y UB tile 布局 [n][dAct][hAct][wAct][cAligned]: 按 tile 步长扣除 tile 原点
    int32_t baseOffsetConst = -(curDIndex * dhOutputActual + curHIndex * wOutputActual + curWIndex) * cStride;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    uint16_t dArgmaxActual = static_cast<uint16_t>(dArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    int32_t wArgmaxActual = static_cast<int32_t>(wArgmaxActual_);
    // clamp 到实际范围, 与 BackwardCompute 分发条件一致
    uint16_t dProBatchSize = static_cast<uint16_t>(tilingData_.base.dProBatchSize);
    dProBatchSize = (dProBatchSize > dArgmaxActual) ? dArgmaxActual : dProBatchSize;
    uint16_t hProBatchSize = static_cast<uint16_t>(tilingData_.base.hProBatchSize);
    hProBatchSize = (hProBatchSize > hArgmaxActual) ? hArgmaxActual : hProBatchSize;
    uint16_t wProBatchSize = static_cast<uint16_t>(tilingData_.base.wProBatchSize);
    wProBatchSize = (wProBatchSize > wArgmaxActual) ? static_cast<uint16_t>(wArgmaxActual) : wProBatchSize;

    uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual) / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t dFullBatchCount = dArgmaxActual / dProBatchSize;
    uint16_t wRemainTail = static_cast<uint16_t>(wArgmaxActual) - wProBatchSize * wFullBatchCount;
    uint16_t hRemain = hArgmaxActual - hFullBatchCount * hProBatchSize;
    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSizeFP32 / static_cast<uint16_t>(cOutputActual);
    uint16_t hConcurrentCount = concurrencyCount / static_cast<uint16_t>(wFullBatchCount);
    uint16_t dConcurrentCount = hConcurrentCount / hFullBatchCount;
    uint16_t dBlockConcurrentCount = dFullBatchCount / dConcurrentCount;
    uint16_t dRemain = dArgmaxActual - dBlockConcurrentCount * dConcurrentCount * dProBatchSize;
    uint16_t dRemainBatchCount = dRemain / dProBatchSize;
    uint16_t dRemainTail = dRemain - dRemainBatchCount * dProBatchSize;

    // D主块: H full + W full/tail, H余batch + W full/tail, H余tail + W full/tail = 6 masks
    uint32_t mask0 = dConcurrentCount * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask1 = dConcurrentCount * hFullBatchCount * cOutputActual;
    uint32_t mask2 = dConcurrentCount * hRemainBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask3 = dConcurrentCount * hRemainBatchCount * cOutputActual;
    uint32_t mask4 = dConcurrentCount * wFullBatchCount * cOutputActual;
    uint32_t mask5 = dConcurrentCount * cOutputActual;
    // D余batch: 同上结构, 替 dConcurrentCount 为 dRemainBatchCount = 6 masks
    uint32_t mask6 = dRemainBatchCount * hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask7 = dRemainBatchCount * hFullBatchCount * cOutputActual;
    uint32_t mask8 = dRemainBatchCount * hRemainBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask9 = dRemainBatchCount * hRemainBatchCount * cOutputActual;
    uint32_t mask10 = dRemainBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask11 = dRemainBatchCount * cOutputActual;
    // D余tail: 同上结构, 替 dConcurrentCount 为 1 = 6 masks
    uint32_t mask12 = hFullBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask13 = hFullBatchCount * cOutputActual;
    uint32_t mask14 = hRemainBatchCount * wFullBatchCount * cOutputActual;
    uint32_t mask15 = hRemainBatchCount * cOutputActual;
    uint32_t mask16 = wFullBatchCount * cOutputActual;
    uint32_t mask17 = cOutputActual;

    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hwInput));
    GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wInput));
    // FastDiv 魔数须在 VEC 域外预算（域内禁止除法）
    DivMagic divC = PrecomputeDiv(static_cast<uint32_t>(cOutputActual));
    int32_t dBatchStride = dProBatchSize * hArgmaxActual * wArgmaxActual * cStride;
    int32_t hBatchStride = hProBatchSize * wArgmaxActual * cStride;
    int32_t wBatchStride = wProBatchSize * cStride;
    int32_t dhTailStride = hArgmaxActual * wArgmaxActual * cStride;
    int32_t dBatchStrideA = dProBatchSize * hArgmaxActual * wArgmaxActual * cActual;
    int32_t hBatchStrideA = hProBatchSize * wArgmaxActual * cActual;
    int32_t wBatchStrideA = wProBatchSize * cActual;
    int32_t dhTailStrideA = hArgmaxActual * wArgmaxActual * cActual;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nGradOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cStride;
        uint32_t nArgmaxOffset = nIdx * dArgmaxActual * hArgmaxActual * wArgmaxActual * cActual;
        int32_t baseOffset = int32_t(nIdx * dOutputActual * dhOutputActual * cStride) + baseOffsetConst;
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int32_t> dLowerReg;
            AscendC::Reg::RegTensor<int32_t> wLowerReg;
            AscendC::Reg::RegTensor<int32_t> hLowerReg;
            AscendC::Reg::RegTensor<int32_t> dUpperReg;
            AscendC::Reg::RegTensor<int32_t> hUpperReg;
            AscendC::Reg::RegTensor<int32_t> wUpperReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::Reg::Duplicate(dLowerReg, int32_t(curDIndex));
                AscendC::Reg::Duplicate(hLowerReg, int32_t(curHIndex));
                AscendC::Reg::Duplicate(wLowerReg, int32_t(curWIndex));
                AscendC::Reg::Duplicate(dUpperReg, int32_t(dOutputActual + curDIndex));
                AscendC::Reg::Duplicate(hUpperReg, int32_t(hOutputActual + curHIndex));
                AscendC::Reg::Duplicate(wUpperReg, int32_t(wOutputActual + curWIndex));
            }
            AscendC::Reg::RegTensor<uint32_t> magicHWReg;
            AscendC::Reg::RegTensor<uint32_t> magicWReg;
            AscendC::Reg::Duplicate(magicHWReg, magicHW);
            AscendC::Reg::Duplicate(magicWReg, magicW);
            AscendC::Reg::RegTensor<int32_t> initialRegIndex;
            GenPattern4D(initialRegIndex, dBatchStride, hBatchStride, wBatchStride,
                         static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount), cOutputActual,
                         0);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenPattern4D(initialRegArgmax, dBatchStrideA, hBatchStrideA, wBatchStrideA,
                         static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount), cOutputActual,
                         1);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenPattern3D(initialRegIndexOne, hBatchStride, wBatchStride, static_cast<int32_t>(wFullBatchCount),
                         cOutputActual, 2);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenPattern3D(initialRegArgmaxOne, hBatchStrideA, wBatchStrideA, static_cast<int32_t>(wFullBatchCount),
                         cOutputActual, 3);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenPattern2D(initialRegIndexTail, hBatchStride, cOutputActual, 4);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenPattern2D(initialRegArgmaxTail, hBatchStrideA, cOutputActual, 5);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenPattern3D(initialRegIndexWTail, dBatchStride, hBatchStride, static_cast<int32_t>(hFullBatchCount),
                         cOutputActual, 6);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenPattern3D(initialRegArgmaxWTail, dBatchStrideA, hBatchStrideA, static_cast<int32_t>(hFullBatchCount),
                         cOutputActual, 7);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenPattern2D(initialRegIndexDHTail, dhTailStride, cOutputActual, 8);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenPattern2D(initialRegArgmaxDHTail, dhTailStrideA, cOutputActual, 9);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenPattern2D(initialRegIndexWBatch, wBatchStride, cOutputActual, 10);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenPattern2D(initialRegArgmaxWBatch, wBatchStrideA, cOutputActual, 11);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenPattern3D(initialRegIndexHTail, dBatchStride, wBatchStride, static_cast<int32_t>(wFullBatchCount),
                         cOutputActual, 12);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenPattern3D(initialRegArgmaxHTail, dBatchStrideA, wBatchStrideA, static_cast<int32_t>(wFullBatchCount),
                         cOutputActual, 13);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

            // ========== D 主块 ==========
            for (uint16_t dIdx = 0; dIdx < dBlockConcurrentCount; ++dIdx) {
                for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; ++dProBatchIdx) {
                    // --- H full ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) *
                                                  cStride +
                                              nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) *
                                                     cActual +
                                                 nArgmaxOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff),
                                               allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask0,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) *
                                                  cStride +
                                              nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                                  hProBatchIdx * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) *
                                                     cActual +
                                                 nArgmaxOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWTail,
                                               static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask1,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                    // --- H 余 batch ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx +
                                               (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) *
                                                  cStride +
                                              nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx +
                                                  (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) *
                                                     cActual +
                                                 nArgmaxOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff),
                                               allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask2,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) *
                                                  cStride +
                                              nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                                  (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) *
                                                     cActual +
                                                 nArgmaxOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWTail,
                                               static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask3,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                    // --- H 余 tail ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx +
                                               (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                hFullBatchCount * hProBatchSize) *
                                                   wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) *
                                                  cStride +
                                              nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx +
                                                  (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                   hFullBatchCount * hProBatchSize) *
                                                      wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) *
                                                     cActual +
                                                 nArgmaxOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexHTail, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxHTail,
                                               static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask4,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                hFullBatchCount * hProBatchSize) *
                                                   wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) *
                                                  cStride +
                                              nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                                  (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                   hFullBatchCount * hProBatchSize) *
                                                      wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) *
                                                     cActual +
                                                 nArgmaxOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexDHTail, static_cast<int32_t>(offset),
                                               allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxDHTail,
                                               static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask5,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW),
                                dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset,
                                cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg,
                                dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                }
            }

            // ========== D 余 batch ==========
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; ++dProBatchIdx) {
                // --- H full ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                               wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                                  wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask6, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                               wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              hProBatchIdx * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                                  wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWTail, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask7, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                }
                // --- H 余 batch ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                               wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx +
                                              (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                                  wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask8, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                               wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                                  wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWTail, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask9, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                }
                // --- H 余 tail ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) *
                                               wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                               wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx +
                                              (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                               hFullBatchCount * hProBatchSize) *
                                                  wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                                  wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexHTail, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxHTail, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask10, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) *
                                               wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                               wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                               hFullBatchCount * hProBatchSize) *
                                                  wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize * hArgmaxActual *
                                                  wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexDHTail, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxDHTail, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask11, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                }
            }

            // ========== D 余 tail ==========
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dRemainTail; ++dProBatchIdx) {
                // --- H full ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxOne, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask12, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              hProBatchIdx * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTail, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxTail, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask13, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                }
                // --- H 余 batch ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx +
                                              (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxOne, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask14, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTail, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxTail, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask15, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                }
                // --- H 余 tail ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) *
                                               wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx +
                                              (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                               hFullBatchCount * hProBatchSize) *
                                                  wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWBatch, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWBatch, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask16, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) *
                                               wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                              cStride +
                                          nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                               hFullBatchCount * hProBatchSize) *
                                                  wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) *
                                                 cActual +
                                             nArgmaxOffset;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOneTail, static_cast<int32_t>(offset),
                                           allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegIndexOneTail, static_cast<int32_t>(argmaxOff),
                                           allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask17, magicHWReg,
                            static_cast<int16_t>(shiftHW), magicWReg, static_cast<int16_t>(shiftW), dhOutputActual,
                            wOutputActual, wOutput, hwOutput, wInput, hwInput, baseOffset, cOutputAligned,
                            cOutputActual, divC, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                            wUpperReg);
                    }
                }
            }
            // 末窗散射 store → 后续 in-place Cast 读的 VST→VLD 有序（avg_pool3_d_grad DoMulCNdhwc 末尾同款）
            // 坑账 #6: LocalMemBar 须在 __VEC_SCOPE__ 内
            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        }
    }
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
