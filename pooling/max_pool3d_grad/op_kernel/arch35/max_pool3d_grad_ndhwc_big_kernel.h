/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_ndhwc_big_kernel.h
 * \brief MaxPool3DGrad NDHWC vector kernel: big-kernel forward + scatter backward.
 *
 * Forward (per-output-position window scan with argmax recompute):
 *   ForwardBigKernel -> CalcKernelSize (3-axis clip, offsets carry cDim_) ->
 *   NoSplitKernelProcess (single window DMA) -> ComputeSingleArgmax
 *   (per-channel-lane strided load; GT/NaN/Xor/Select tracking in T domain,
 *   b16 predicate widened via MaskUnPack before int32 Select).
 *   inputQue_ depth 2: window N+1 DMA overlaps window N compute (MTE∥VEC).
 *
 * Backward (scatter):
 *   CopyInGrad -> BackwardScatter -> BackwardCompute: lanes = [concW windows][C
 *   channels]; gather grads, rebase the per-channel argmax (DHW-flat) to the
 *   y-tile offset via b32 Reg::Div on global inHw/inW, accumulate
 *   Gather+Add+Scatter into the zero-inited fp32 y tile.
 *   grad/output queues depth 1 (serial same-address scatter loop).
 *
 * C-axis tiling (cX > vReg/dtypeSize): tiling splits C into tiles of
 *   cOutputInner = vReg/bytes (fp16/bf16 128, fp32 64) + tail; the block
 *   decomposition (N→C→D→H→W) routes each tile to a core/loop. cDim_ stays the
 *   full C for GM addressing/strides; ALL UB layouts (window staging, grad
 *   cache, argmax cache, y tile) use the tile-local cOutputActual_/
 *   cOutputAligned_. Channel-independent argmax/scatter semantics make tiles
 *   non-interacting.
 *
 * Buffers: argmaxBuff_ persistent (TBuf, outside the stage pool); stage pool =
 *   max(forward, backward) footprint, forward/backward time-multiplexed via
 *   TBufPool alias with Init/Reset per stage. Tiling budget = exact binding.
 *
 * Small-kernel shapes (kv < 128) are gated off at the tiling layer and
 * fall back to the SIMT path; this file implements the big-kernel template only.
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/pool3d_grad_struct_common.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"

namespace MaxPool3DGradNDHWCNameSpace {

using namespace AscendC;
using namespace Pool3DGradNameSpace;

// 前向 inputQue 深度：逐窗流式 MTE(窗N+1)∥VEC(窗N) 真重叠
//（pool_3d_big_kernel_ndhwc in/out 队列 BN=2 库形态）
constexpr int32_t BUFFER_NUM = 2;

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCBigKernel {
public:
    __aicore__ inline MaxPool3DGradNDHWCBigKernel() {}

    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace,
                                const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

private:
    // 正向阶段方法（大 kernel 逐位置窗口扫描）
    __aicore__ inline void Forward();
    __aicore__ inline void ForwardBigKernel();
    __aicore__ inline void CalcKernelSize(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t& curKD,
                                          int64_t& curKH, int64_t& curKW, int64_t& curInOffset,
                                          int64_t& curOriginIndex);
    __aicore__ inline void NoSplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset,
                                                int64_t curOriginIndex, int64_t argmaxOffset);
    __aicore__ inline void ComputeSingleArgmax(__local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride,
                                               int64_t curKW, int64_t curKH, int64_t curKD, int64_t curOriginIndex,
                                               int64_t argmaxOffset);
    __aicore__ inline void CopyInMultiRows_3D(int64_t offset, int64_t blockLen, int64_t blockCount, int64_t loopD);

    // 反向阶段方法
    __aicore__ inline void Backward();
    __aicore__ inline void InitForwardStageBuffers();
    __aicore__ inline void InitBackwardStageBuffers();
    __aicore__ inline void BackwardScatter();
    __aicore__ inline void CopyInGrad();
    __aicore__ inline void BackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);

    __aicore__ inline void CopyOut();

    // 辅助方法
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride);
    __aicore__ inline int64_t PEnd(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize);
    // b16 切分尾遍 —— fp32 workspace 整量 cast 写 y（block0 独占，免原子）
    __aicore__ inline void CastWorkspaceToOutput();

    // Tiling 数据
    Pool3DGradNDHWCTilingData tilingData_;

    // Pipe
    TPipe pipe_;

    // Global tensors
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> gradGm_;
    // b16 平面切分的 fp32 无损累加 workspace（fp32 切分直接原子加 yGm_）
    GlobalTensor<float> workspaceGm_;

    // 持久化 buffer（跨 forward/backward，池外独立）
    TBuf<QuePosition::VECCALC> argmaxBuff_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECIN, 1> gradQue_;
    TQue<QuePosition::VECOUT, 1> outputQue_;

    // TBufPool alias: forward/backward 分时复用同一块 UB
    TBufPool<TPosition::VECCALC> forwardBufPool_;
    TBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;

    // 当前 tile 信息
    int64_t blockIdx_ = 0;
    int64_t curCoreProcessNum_ = 0;

    // 输出 tile 位置 (5级分解: N → C → D → H → W)
    int64_t nAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    // 输出 tile 实际大小
    int64_t nOutputActual_ = 0;
    int64_t cOutputActual_ = 0;
    int64_t cOutputAligned_ = 0;
    int64_t dOutputActual_ = 0;
    int64_t hOutputActual_ = 0;
    int64_t wOutputActual_ = 0;

    // C 轴偏移
    int64_t cAxisGradOffset_ = 0;

    // 本 tile 拥有的 pooled 区间（从输出反推；切分时按 tile 边界直取）
    int64_t dArgmaxActualStart_ = 0;
    int64_t dArgmaxActualEnd_ = 0;
    int64_t hArgmaxActualStart_ = 0;
    int64_t hArgmaxActualEnd_ = 0;
    int64_t wArgmaxActualStart_ = 0;
    int64_t wArgmaxActualEnd_ = 0;

    int64_t dArgmaxActual_ = 0;
    int64_t hArgmaxActual_ = 0;
    int64_t wArgmaxActual_ = 0;

    // NDHWC 专属
    int64_t cDim_ = 0;

    // pooled 平面切分状态（isPlaneSplit=0 时 rfX* 退化为整平面）
    // y-tile/散射/CopyOut 全部按此三维感受野口径
    int64_t isPlaneSplit_ = 0;
    int64_t pDOuter_ = 1;
    int64_t rfDStart_ = 0; // 本 tile 感受野 D 区间 [rfDStart_, rfDEnd_)
    int64_t rfDEnd_ = 0;
    int64_t rfHStart_ = 0; // 同上，H 轴
    int64_t rfHEnd_ = 0;
    int64_t rfWStart_ = 0; // 同上，W 轴
    int64_t rfWEnd_ = 0;

    // 大 kernel 专属
    int64_t isBigKernel_ = 0;
    int64_t maxCount_ = 0; // inputQue 单窗缓冲容量（元素数，tiling 编码）

    // 辅助变量
    int64_t vlT1_ = 0; // VReg 容量（以 T 元素数计）
    int64_t argmaxBufferSize_ = 0;
};

} // namespace MaxPool3DGradNDHWCNameSpace

namespace MaxPool3DGradNDHWCNameSpace {

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Init(
    GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace,
    const Pool3DGradNDHWCTilingData& tilingData)
{
    tilingData_ = tilingData;

    blockIdx_ = GetBlockIdx();

    xGm_.SetGlobalBuffer((__gm__ T*)origX);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    (void)origY; // 前向 argmax 由本 kernel 重算，origY 不参与

    cDim_ = tilingData_.cDim;
    curCoreProcessNum_ = (static_cast<int64_t>(blockIdx_) == tilingData_.base.usedCoreNum - 1) ?
                             tilingData_.base.tailCoreProcessNum :
                             tilingData_.base.normalCoreProcessNum;
    isBigKernel_ = tilingData_.isBigKernel;
    isPlaneSplit_ = tilingData_.isPlaneSplit;
    pDOuter_ = isPlaneSplit_ ? tilingData_.pDOuter : 1;

    // 切分零初始化 —— 原子累加目标必须先清零（block0 单核清 + SyncAll 全核栅栏；
    // fp32 切分清 yGm_，b16 切分清 fp32 workspace，尾遍 CastWorkspaceToOutput 再写 y）
    //（参照 adaptive_max_pool3d_grad_normal）。Init 不做 usedCoreNum 早退：
    // SyncAll 须全核到达（Process 已有早退，blockDim==usedCoreNum 时等价）
    if (isPlaneSplit_) {
        const int64_t totalElems = tilingData_.base.highAxisOuter * tilingData_.base.dOutput *
                                   tilingData_.base.hOutput * tilingData_.base.wOutput * cDim_;
        if constexpr (std::is_same<T, float>::value) {
            if (blockIdx_ == 0) {
                InitGlobalMemory(yGm_, static_cast<uint64_t>(totalElems), 0.0f);
            }
        } else {
            workspaceGm_.SetGlobalBuffer((__gm__ float*)GetUserWorkspace(workspace),
                                         static_cast<uint64_t>(totalElems));
            if (blockIdx_ == 0) {
                InitGlobalMemory(workspaceGm_, static_cast<uint64_t>(totalElems), 0.0f);
            }
        }
        SyncAll();
    }

    // 1. 持久化 buffer（跨 forward/backward，池外独立）
    pipe_.InitBuffer(argmaxBuff_, tilingData_.base.argmaxBufferSize);

    // 2. 阶段池：forward/backward 分时复用同一块 UB（alias），容量 = 记账=实绑
    //    （与 tiling TryPlaneSplit 预算逐字节一致；C 轴 tile 的 UB 布局按本 tile 的
    //    cOutputActual_/cOutputAligned_ 计算，≤ tiling 侧 cAligned 恒不超池）
    if (isBigKernel_) {
        maxCount_ = tilingData_.base.inputBufferSize / sizeof(T);
    }
    // 前向占用 = inputQue 双缓冲（逐窗流式 MTE(窗N+1)∥VEC(窗N) 真重叠，
    // pool_3d_big_kernel_ndhwc in/out 队列 BN=2 库形态）
    int64_t forwardSize = tilingData_.base.inputBufferSize * BUFFER_NUM;
    // 反向占用 = grad/output 单缓冲（backward 循环严格串行：Alloc→散射→EnQue→
    // DeQue→CopyOut→Free 同迭代完成，CopyOut 尾 PIPE_ALL 排空跨块复用，深度 2 的
    // 第二缓冲为死保留；arch35 同款 adaptive_avg_pool3d_grad_ncdhw_small_kernel
    // TQue<...,1> 全深度 1）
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

    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.Get<INDEX_T>().GetPhyAddr();

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        ScalarCompute(loopNum);

        // === Forward: input → per-position window scan → argmax ===
        InitForwardStageBuffers();
        Forward();
        forwardBufPool_.Reset();

        // === Backward: grad → Scatter → output ===
        InitBackwardStageBuffers();
        CopyInGrad();
        Backward();
        CopyOut();
        backwardBufPool_.Reset();
    }

    // b16 切分尾遍 —— 全核原子累加完成后（SyncAll），按库内
    // adaptive ProcessCast 形态 round-robin 分块分发所有核并行 cast
    // （fp32 workspace → UB → Cast → y）；fp32 切分直接原子加 yGm_ 无尾遍
    if (isPlaneSplit_ && !std::is_same<T, float>::value) {
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        CastWorkspaceToOutput();
    }
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_.base.normalCoreProcessNum + loopNum;

    // block 分解: N → C → P_D → P_H → P_W（三轴 pooled tile）
    // 未切分时三 pOuter==1 且索引恒 0
    int64_t cOuter = tilingData_.cOutputOuter;
    int64_t dOuter = pDOuter_;
    int64_t hOuter = isPlaneSplit_ ? tilingData_.pHOuter : tilingData_.base.hOutputOuter;
    int64_t wOuter = isPlaneSplit_ ? tilingData_.pWOuter : tilingData_.base.wOutputOuter;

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
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    cOutputAligned_ = (cOutputActual_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    dOutputActual_ = (dAxisIndex_ == tilingData_.base.dOutputOuter - 1) ? tilingData_.base.dOutputTail :
                                                                          tilingData_.base.dOutputInner;
    hOutputActual_ = (hAxisIndex_ == tilingData_.base.hOutputOuter - 1) ? tilingData_.base.hOutputTail :
                                                                          tilingData_.base.hOutputInner;
    wOutputActual_ = (wAxisIndex_ == tilingData_.base.wOutputOuter - 1) ? tilingData_.base.wOutputTail :
                                                                          tilingData_.base.wOutputInner;

    // 从输出反推本核 pooled 区间（未切分 = 全区间）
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

    dArgmaxActual_ = dArgmaxActualEnd_ - dArgmaxActualStart_;
    hArgmaxActual_ = hArgmaxActualEnd_ - hArgmaxActualStart_;
    wArgmaxActual_ = wArgmaxActualEnd_ - wArgmaxActualStart_;

    // 切分时覆盖三轴 pooled 归属区间（按 tile 边界直取，窗口归属唯一）。
    // dArgmaxActualStart_/End_ 被前向窗口循环 / CopyInGrad / BackwardCompute
    // 全链复用 —— 语义统一为"本核拥有的 pooled 区间"。
    // 三轴 RF（感受野）同源计算：rfXStart_ 同时用于 flatBase（散射重定基）与
    // CopyOut gmOff（GM 写出基址）—— 偏移单位律：平面索引×inHw
    if (isPlaneSplit_) {
        dArgmaxActualStart_ = dAxisIndex_ * tilingData_.pDInner;
        int64_t pDActual = (dAxisIndex_ == pDOuter_ - 1) ? tilingData_.pDTail : tilingData_.pDInner;
        dArgmaxActualEnd_ = dArgmaxActualStart_ + pDActual;
        dArgmaxActual_ = pDActual;
        hArgmaxActualStart_ = hAxisIndex_ * tilingData_.pHInner;
        int64_t pHActual = (hAxisIndex_ == tilingData_.pHOuter - 1) ? tilingData_.pHTail : tilingData_.pHInner;
        hArgmaxActualEnd_ = hArgmaxActualStart_ + pHActual;
        hArgmaxActual_ = pHActual;
        wArgmaxActualStart_ = wAxisIndex_ * tilingData_.pWInner;
        int64_t pWActual = (wAxisIndex_ == tilingData_.pWOuter - 1) ? tilingData_.pWTail : tilingData_.pWInner;
        wArgmaxActualEnd_ = wArgmaxActualStart_ + pWActual;
        wArgmaxActual_ = pWActual;
        // 三轴感受野（窗口原点可越界到 pad，clip 到 [0, dim)）
        int64_t oDFirst = dArgmaxActualStart_ * tilingData_.base.dStride - tilingData_.base.padD;
        int64_t oDLastEnd =
            (dArgmaxActualEnd_ - 1) * tilingData_.base.dStride - tilingData_.base.padD + tilingData_.base.dKernel;
        rfDStart_ = oDFirst > 0 ? oDFirst : 0;
        rfDEnd_ = oDLastEnd < tilingData_.base.dOutput ? oDLastEnd : tilingData_.base.dOutput;
        int64_t oHFirst = hArgmaxActualStart_ * tilingData_.base.hStride - tilingData_.base.padH;
        int64_t oHLastEnd =
            (hArgmaxActualEnd_ - 1) * tilingData_.base.hStride - tilingData_.base.padH + tilingData_.base.hKernel;
        rfHStart_ = oHFirst > 0 ? oHFirst : 0;
        rfHEnd_ = oHLastEnd < tilingData_.base.hOutput ? oHLastEnd : tilingData_.base.hOutput;
        int64_t oWFirst = wArgmaxActualStart_ * tilingData_.base.wStride - tilingData_.base.padW;
        int64_t oWLastEnd =
            (wArgmaxActualEnd_ - 1) * tilingData_.base.wStride - tilingData_.base.padW + tilingData_.base.wKernel;
        rfWStart_ = oWFirst > 0 ? oWFirst : 0;
        rfWEnd_ = oWLastEnd < tilingData_.base.wOutput ? oWLastEnd : tilingData_.base.wOutput;
    } else {
        rfDStart_ = 0;
        rfDEnd_ = tilingData_.base.dOutput;
        rfHStart_ = 0;
        rfHEnd_ = tilingData_.base.hOutput;
        rfWStart_ = 0;
        rfWEnd_ = tilingData_.base.wOutput;
    }

    // C 轴偏移
    cAxisGradOffset_ = cAxisIndex_ * tilingData_.cOutputInner;

    // 辅助变量
    vlT1_ = 256 / sizeof(T); // VReg 容量（以 T 元素数计）
    argmaxBufferSize_ = tilingData_.base.argmaxBufferSize;

}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::PStart(int64_t index, int64_t pad,
                                                                                          int64_t kernel,
                                                                                          int64_t dilation,
                                                                                          int64_t stride)
{
    int64_t effK = (kernel - 1) * dilation + 1;
    if (index + pad < effK) {
        return 0;
    }
    return (index + pad - effK) / stride + 1;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::PEnd(int64_t index, int64_t pad,
                                                                                        int64_t stride,
                                                                                        int64_t pooledSize)
{
    int64_t pEnd = (index + pad) / stride + 1;
    return (pEnd < pooledSize) ? pEnd : pooledSize;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Forward()
{
    __ubuf__ INDEX_T* argmaxAddr = (__ubuf__ INDEX_T*)argmaxBuff_.Get<INDEX_T>().GetPhyAddr();

    ForwardBigKernel();
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::Backward()
{
    BackwardScatter();
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitForwardStageBuffers()
{
    forwardBufPool_.InitBuffer(inputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.inputBufferSize));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitBackwardStageBuffers()
{
    // 反向队列深度 1（backward 串行循环，深度 2 为死保留——见 Init 处注释；
    // adaptive_avg_pool3d_grad_ncdhw_small_kernel TQue<...,1> 同款）
    backwardBufPool_.InitBuffer(outputQue_, 1, static_cast<uint32_t>(tilingData_.base.outputBufferSize));
    backwardBufPool_.InitBuffer(gradQue_, 1, static_cast<uint32_t>(tilingData_.base.gradBufferSize));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInGrad()
{
    LocalTensor<T> gLocal = gradQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint32_t>(wArgmaxActual_);
    // 行宽 = 本 tile 的 C chunk；GM 侧 srcStride（字节）跳过行内其余通道
    // （DataCopyPad GM 侧跨距单位 = 字节，UB 侧 = 32B 块，见 dav_3510 CopyGmToUbufAlignV2）
    extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(T));
    extParams.srcStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(T));
    extParams.dstStride = static_cast<uint32_t>((cOutputAligned_ - cOutputActual_) * sizeof(T)) /
                          platform::GetUbBlockSize();
    extParams.rsv = 0;
    LoopModeParams loopParams;
    // 两级 loop 搬运：H 切分 tile 的 pooled GM 行距在 d 平面间不均匀（跳
    // (hArgmax-hA) 行），单一线性周期覆盖不了 → loop2=d / loop1=h 两级；
    // 未切分/仅 D 切分时退化为原线性周期
    loopParams.loop2Size = static_cast<uint32_t>(dArgmaxActual_);
    loopParams.loop1Size = static_cast<uint32_t>(hArgmaxActual_);
    loopParams.loop1SrcStride = static_cast<uint32_t>(tilingData_.base.wArgmax * cDim_ * sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(wArgmaxActual_ * cOutputAligned_ * sizeof(T));
    loopParams.loop2SrcStride = static_cast<uint32_t>(tilingData_.base.hArgmax * tilingData_.base.wArgmax * cDim_ *
                                                      sizeof(T));
    loopParams.loop2DstStride = static_cast<uint32_t>(hArgmaxActual_ * wArgmaxActual_ * cOutputAligned_ * sizeof(T));
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    int64_t gmOff = ((nAxisIndex_ * tilingData_.base.dArgmax + dArgmaxActualStart_) * tilingData_.base.hArgmax +
                     hArgmaxActualStart_) *
                        tilingData_.base.wArgmax * cDim_ +
                    wArgmaxActualStart_ * cDim_ + cAxisGradOffset_;
    DataCopyPad<T>(gLocal, gradGm_[gmOff], extParams, padExtParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.template EnQue<T>(gLocal);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyOut()
{
    // CopyOut 三分支：
    //   非切分 —— 原路径逐字节保留（不动已验证公式）
    //   splitF32 —— y-tile(fp32) 原子加 yGm_（fp32 域无损合并）
    //   splitB16 —— y-tile(fp32) 原子加 fp32 workspace（尾遍统一 cast）
    // 切分行数 = rfD × rfH × rfW 行；GM 基址 = 三维 RF 起点（与 flatBase 同源，
    // 偏移单位律：平面索引×inHw）；y-tile 布局 [rfD][rfH][rfW][cAligned]。
    const bool splitF32 = isPlaneSplit_ && std::is_same<T, float>::value;
    const bool splitB16 = isPlaneSplit_ && !std::is_same<T, float>::value;
    LocalTensor<T> yLocal = outputQue_.template DeQue<T>();
    if (splitF32 || splitB16) {
        DataCopyExtParams extParams;
        const int64_t rfD = rfDEnd_ - rfDStart_;
        const int64_t rfH = rfHEnd_ - rfHStart_;
        const int64_t rfW = rfWEnd_ - rfWStart_;
        extParams.blockCount = static_cast<uint32_t>(rfW);
        extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(float));
        extParams.srcStride = static_cast<uint32_t>((cOutputAligned_ - cOutputActual_) * sizeof(float)) /
                              platform::GetUbBlockSize();
        extParams.dstStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(float));
        extParams.rsv = 0;
        int64_t gmOff = ((nAxisIndex_ * tilingData_.base.dOutput + rfDStart_) * tilingData_.base.hOutput + rfHStart_) *
                            tilingData_.base.wOutput * cDim_ +
                        rfWStart_ * cDim_ + cAxisGradOffset_;
        // 逐行普通 DataCopyPad + 原子（adaptive/avg_pool 库内形态）
        // UB 行 r = d·rfH + h，GM 位置必须按 (d,h) 分解映射
        //（原线性 gmOff+r·pitch 仅在 rfH==hOutput 时成立——D-only 切分隐形，
        // H/W 切分下 r=7(d=1,h=0) 写到 GM(0,h=7)。指纹 (d,h+rfH)↔(d+1,h)）。
        // 修正量：每进入新 d 平面（r/rfH），GM 需额外跳 (hOutput-rfH) 行。
        const int64_t rowCnt = rfD * rfH;
        const int64_t ubRowPitch = rfW * cOutputAligned_;            // fp32 元素
        const int64_t gmRowPitch = tilingData_.base.wOutput * cDim_; // fp32 元素
        const int64_t dPlaneJump = (tilingData_.base.hOutput - rfH) * gmRowPitch;
        // 全部行原子加（库形态，adaptive_max_pool3d_grad_normal 同款）。
        if (splitB16) {
            LocalTensor<float> yLocalF = yLocal.template ReinterpretCast<float>();
            SetAtomicAdd<float>();
            for (int64_t r = 0; r < rowCnt; ++r) {
                DataCopyPad(workspaceGm_[gmOff + r * gmRowPitch + (r / rfH) * dPlaneJump], yLocalF[r * ubRowPitch], extParams);
            }
            SetAtomicNone();
        } else {
            SetAtomicAdd<T>();
            for (int64_t r = 0; r < rowCnt; ++r) {
                DataCopyPad(yGm_[gmOff + r * gmRowPitch + (r / rfH) * dPlaneJump], yLocal[r * ubRowPitch], extParams);
            }
            SetAtomicNone();
        }
        PipeBarrier<PIPE_ALL>();
        outputQue_.template FreeTensor<T>(yLocal);
        return;
    }
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint32_t>(wOutputActual_);
    extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(T));
    extParams.srcStride = static_cast<uint32_t>((cOutputAligned_ - cOutputActual_) * sizeof(T)) /
                          platform::GetUbBlockSize();
    extParams.dstStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(T));
    extParams.rsv = 0;
    LoopModeParams loopParams;
    loopParams.loop2Size = 1;
    loopParams.loop1Size = static_cast<uint32_t>((rfDEnd_ - rfDStart_) * hOutputActual_);
    loopParams.loop1SrcStride = static_cast<uint32_t>(wOutputActual_ * cOutputAligned_ * sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(tilingData_.base.wOutput * cDim_ * sizeof(T));
    loopParams.loop2SrcStride = 0;
    loopParams.loop2DstStride = 0;
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    int64_t gmOff = ((nAxisIndex_ * tilingData_.base.dOutput + rfDStart_) * tilingData_.base.hOutput + rfHStart_) *
                        tilingData_.base.wOutput * cDim_ +
                    rfWStart_ * cDim_ + cAxisGradOffset_;
    DataCopyPad(yGm_[gmOff], yLocal, extParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    PipeBarrier<PIPE_ALL>();
    outputQue_.template FreeTensor<T>(yLocal);
}

// ==================== CastWorkspaceToOutput ====================
// b16 切分尾遍 —— 库内参照 adaptive_max_pool3d_grad_normal 的
// ProcessCast 三件套：分块 round-robin 分发所有核（GetBlockIdx() == loop %
// GetBlockNum()），VECIN que 搬入 fp32 → Cast → VECOUT que 写出 T。
// 缓冲从已 Reset 的 backwardBufPool_ 复用（gradQue_/outputQue_ 重绑）。
// RoundMode 沿用 BackwardScatter 同款 CAST_RINT（内部已硅验先例优先）。

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CastWorkspaceToOutput()
{
    const int64_t total = tilingData_.base.highAxisOuter * tilingData_.base.dOutput *
                          tilingData_.base.hOutput * tilingData_.base.wOutput * cDim_;
    // 分块 ≤ 2048 fp32，并按池容量动态收紧（6B/元素：fp32 入 + b16 出）
    int64_t chunk = (totalStageBufferSize_ - 512) / (sizeof(float) + sizeof(T));
    if (chunk > 2048) {
        chunk = 2048;
    }
    if (chunk < 1) {
        chunk = 1;
    }
    const int64_t totalLoops = (total + chunk - 1) / chunk;
    const int64_t calcTail = total - (totalLoops - 1) * chunk;
    backwardBufPool_.InitBuffer(gradQue_, 1, static_cast<uint32_t>(chunk * sizeof(float)));
    backwardBufPool_.InitBuffer(outputQue_, 1, static_cast<uint32_t>(chunk * sizeof(T)));
    for (int64_t loopIndex = 0; loopIndex < totalLoops; ++loopIndex) {
        if (blockIdx_ == loopIndex % tilingData_.base.usedCoreNum) {
            const int64_t calcNum = (loopIndex == totalLoops - 1) ? calcTail : chunk;
            const int64_t gmOff = loopIndex * chunk;
            // CopyIn: GM fp32 workspace → UB（4 参 pad 形态，库内同款）
            LocalTensor<float> fp32Ub = gradQue_.template AllocTensor<float>();
            DataCopyExtParams copyParamsWs;
            copyParamsWs.blockCount = 1;
            copyParamsWs.blockLen = static_cast<uint32_t>(calcNum * sizeof(float));
            copyParamsWs.srcStride = 0;
            copyParamsWs.dstStride = 0;
            copyParamsWs.rsv = 0;
            DataCopyPadExtParams<float> padWs = {false, 0, 0, 0};
            DataCopyPad(fp32Ub, workspaceGm_[gmOff], copyParamsWs, padWs);
            gradQue_.template EnQue<float>(fp32Ub);
            // ComputeCast: fp32 → T
            LocalTensor<float> fp32In = gradQue_.template DeQue<float>();
            LocalTensor<T> b16Ub = outputQue_.template AllocTensor<T>();
            Cast(b16Ub, fp32In, RoundMode::CAST_RINT, static_cast<uint32_t>(calcNum));
            gradQue_.template FreeTensor<float>(fp32In);
            outputQue_.template EnQue<T>(b16Ub);
            // CopyOut: UB T → GM y（3 参形态）
            LocalTensor<T> yUb = outputQue_.template DeQue<T>();
            DataCopyExtParams copyParamsY;
            copyParamsY.blockCount = 1;
            copyParamsY.blockLen = static_cast<uint32_t>(calcNum * sizeof(T));
            copyParamsY.srcStride = 0;
            copyParamsY.dstStride = 0;
            copyParamsY.rsv = 0;
            DataCopyPad(yGm_[gmOff], yUb, copyParamsY);
            outputQue_.template FreeTensor<T>(yUb);
        }
    }
}

} // namespace MaxPool3DGradNDHWCNameSpace


namespace MaxPool3DGradNDHWCNameSpace {

constexpr AscendC::Reg::CastTrait ndhwcCastTraitValueToFloat = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};

// ==================== ForwardBigKernel ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardBigKernel()
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    Duplicate<INDEX_T>(argmaxLocal, static_cast<INDEX_T>(0),
                       static_cast<uint32_t>(argmaxBufferSize_ / sizeof(INDEX_T)));
    PipeBarrier<PIPE_ALL>();

    // 前向恒为逐窗流式（库形态，avg_pool/max_pool_v3 同构）：每个 pooled 位置
    // 一次窗口 DMA + 一次 argmax 计算，inputQue 深度 2 提供跨窗 MTE∥VEC 重叠。
    // 窗口必装进单份缓冲（tiling 保证 inputBufferSize ≥ 最大窗口，含裁剪后），
    // 无需窗口再切分。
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
    const int64_t nOffset = (nAxisIndex_ * nOutputActual_ + nIdx) * tilingData_.base.dOutput *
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
    // 行宽 = 本 tile 的 C chunk；GM 侧 srcStride（字节）跳过行内其余通道
    extParams.blockCount = static_cast<uint32_t>(blockLen);
    extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(T));
    extParams.srcStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(T));
    extParams.dstStride = static_cast<uint32_t>((cOutputAligned_ - cOutputActual_) * sizeof(T)) /
                          platform::GetUbBlockSize();
    extParams.rsv = 0;
    LoopModeParams loopParams;
    loopParams.loop2Size = static_cast<uint32_t>(loopD);
    loopParams.loop1Size = static_cast<uint32_t>(blockCount);
    loopParams.loop1SrcStride = static_cast<uint32_t>(tilingData_.base.wOutput * cDim_ * sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(blockLen * cOutputAligned_ * sizeof(T));
    loopParams.loop2SrcStride = static_cast<uint32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput * cDim_ *
                                                      sizeof(T));
    loopParams.loop2DstStride = static_cast<uint32_t>(blockCount * blockLen * cOutputAligned_ * sizeof(T));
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
    const int64_t rowStride = curKW * cOutputAligned_;
    ComputeSingleArgmax(xLocalAddr, rowStride, curKH * rowStride, curKW, curKH, curKD, curOriginIndex,
                               argmaxOffset);
    inputQue_.template FreeTensor<T>(xLocal);
}

// ==================== ComputeSingleArgmax ====================
// NDHWC: lanes = C channels of one window element; kernel loop walks (d, h, w)
// with a strided load over the staged window (row stride = curKW * C).
// 数据全程留 T 域（免每元素展宽，库内 GatherImpl 同款）；b16 谓词为半密度，
// 喂 b32 Select 前须 MaskUnPack 升密度，否则 2x lane 偏斜。

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeSingleArgmax(
    __local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride, int64_t curKW, int64_t curKH, int64_t curKD,
    int64_t curOriginIndex, int64_t argmaxOffset)
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();
    // cDim_ 全量 C 仅用于 GM 跨距；本函数 UB 布局按 tile C
    //（src 步进 = cAlignedC(=cOutputAligned_)）
    const int64_t ubBlockElems = platform::GetUbBlockSize() / sizeof(T);
    const int64_t cAlignedC = (cOutputActual_ + ubBlockElems - 1) / ubBlockElems * ubBlockElems;
    // c0 分块步长取 min(vlT, vlIdx)：int32 索引路径 lane 上限 = vRegSize/4 = 64，
    // b16 数据域 vlT=128 单轮会超限（C=128 fp16 丢通道 64..127 索引）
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
            // (H,W) 分离跟踪（v3 GatherImpl 同款）：h 行基点 Duplicate 一次（h 循环级），
            // 扫描内每元素仅 Adds(w 标量)，免逐元素 Duplicate 全平索引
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
                        Reg::MaskXor(updMask, gtMask, nanMask, maskAll);
                        // 值更新走 Reg::Max（v3 同款，免谓词参与，NaN 语义由 nanMask
                        // 在 idx 更新侧单独保障）
                        Reg::Max(maxReg, xReg, maxReg, maskAll);
                        Reg::Adds(candIdx, hFlatReg, static_cast<int32_t>(w), maskAll);
                        if constexpr (sizeof(int32_t) / sizeof(T) == 2) {
                            // b16：谓词半密度 → MaskUnPack 升到 b32 密度再喂 int32 Select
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
    PipeBarrier<PIPE_ALL>();
}

} // namespace MaxPool3DGradNDHWCNameSpace

namespace MaxPool3DGradNDHWCNameSpace {

// ==================== 反向 Scatter 入口 ====================

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BackwardScatter()
{
    uint32_t calCount = static_cast<uint32_t>(static_cast<uint32_t>(tilingData_.base.outputBufferSize) /
                                              static_cast<uint32_t>(sizeof(float)));
    LocalTensor<float> yLocal = outputQue_.template AllocTensor<float>();
    Duplicate<float>(yLocal, 0.0f, calCount);
    PipeBarrier<PIPE_ALL>();
    LocalTensor<T> gradLocal = gradQue_.template DeQue<T>();
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ float* yAddr = (__local_mem__ float*)yLocal.GetPhyAddr();
    __local_mem__ T* gradAddr = (__local_mem__ T*)gradLocal.GetPhyAddr();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();

    BackwardCompute(yAddr, gradAddr, argmaxAddr);

    PipeBarrier<PIPE_ALL>();
    // b16 切分保持 fp32 域原子累加（CopyOut 直写 fp32 workspace，尾遍统一
    // cast）——halo 区多核贡献在 fp32 合并，免 b16 域多次舍入损失精度
    if constexpr (std::negation<std::is_same<T, float>>::value) {
        if (!isPlaneSplit_) {
            Cast(yLocal.ReinterpretCast<T>(), yLocal, RoundMode::CAST_RINT, calCount);
            PipeBarrier<PIPE_ALL>();
        }
    }
    if (isPlaneSplit_ && !std::is_same<T, float>::value) {
        outputQue_.template EnQue<float>(yLocal);
    } else {
        outputQue_.template EnQue<T>(yLocal.ReinterpretCast<T>());
    }
    gradQue_.template FreeTensor<T>(gradLocal);
}

// ==================== BackwardCompute ====================
// NDHWC unified dispatch: single variant that packs [concW windows][C] per register,
// escalating the W concurrency until one register is filled.

template <typename T, typename INDEX_T, uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::BackwardCompute(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // C 轴 tile —— 反向所有 UB 布局按本 tile 的 cOutputActual_（grad 缓存行距
    // cOutputAligned_、argmax 行距 cCnt、y tile 行距 cOutputAligned_ 均是 tile 本地量）
    int64_t cCnt = cOutputActual_;
    const bool isOverlapK = (tilingData_.base.dKernel > tilingData_.base.dStride) ||
                            (tilingData_.base.hKernel > tilingData_.base.hStride) ||
                            (tilingData_.base.wKernel > tilingData_.base.wStride);
    int32_t concW32 = isOverlapK ? 1 : static_cast<int32_t>(vlT1_) / static_cast<int32_t>(cCnt);
    if (concW32 < 1) {
        concW32 = 1;
    }
    int64_t concW = concW32;
    // y-tile 布局 = 三维感受野 [rfD][rfH][rfW][cAligned]。
    // 未切分时 rfD/H/W == 全平面 dims。
    int32_t yPlaneHw = static_cast<int32_t>((rfWEnd_ - rfWStart_) * cOutputAligned_);
    int32_t yPlaneD = static_cast<int32_t>((rfHEnd_ - rfHStart_) * yPlaneHw);
    int32_t inHw = static_cast<int32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput);
    int32_t inW = static_cast<int32_t>(tilingData_.base.wOutput);
    // flatBase = y-tile 原点的输入 flat 位置（三维 RF 起点）——argmax 全局
    // flat 减去它得 y-tile 本地偏移，Div 分解链以下全部不变（d/h/w 分量各减
    // 对应 rfXStart_ ∈ [0, rfX)）。偏移单位律三处同源。
    int32_t flatBase = static_cast<int32_t>(rfDStart_ * inHw + rfHStart_ * inW + rfWStart_);
    int32_t yTilePerN = static_cast<int32_t>(static_cast<uint32_t>(tilingData_.base.outputBufferSize) /
                                             static_cast<uint32_t>(sizeof(float)) /
                                             static_cast<uint32_t>(nOutputActual_));

    for (int32_t nIdx = 0; nIdx < static_cast<int32_t>(nOutputActual_); nIdx++) {
        for (int32_t dIdx = 0; dIdx < static_cast<int32_t>(dArgmaxActual_); dIdx++) {
            for (int32_t hIdx = 0; hIdx < static_cast<int32_t>(hArgmaxActual_); hIdx++) {
                for (int32_t wBase = 0; wBase < static_cast<int32_t>(wArgmaxActual_); wBase += concW) {
                    int32_t conc = static_cast<int32_t>(wArgmaxActual_ - wBase < concW ? wArgmaxActual_ - wBase :
                                                                                         concW);
                    // b32 域单批 per-lane 操作有效 lane 上限 64（256B 寄存器=64 个
                    // b32 lane；UnPack(u32<-u16) 只展宽低 64 个 half；UpdateMask
                    // /gather/scatter 同受此限）。C>64 时反向必须按通道分块，
                    // 否则 channel>=64 的 grads 静默丢失。
                    constexpr int32_t BATCH_LANE_CAP = 64;
                    int32_t cCap = static_cast<int32_t>(BATCH_LANE_CAP / concW);
                    if (cCap < 1) {
                        cCap = 1;
                    }
                    for (int32_t cBase = 0; cBase < static_cast<int32_t>(cCnt); cBase += cCap) {
                        int32_t cChunk = cBase + cCap <= static_cast<int32_t>(cCnt) ?
                                             cCap :
                                             static_cast<int32_t>(cCnt) - cBase;
                        uint32_t mk = static_cast<uint32_t>(conc * cChunk);
                        int32_t gradBase = static_cast<int32_t>(
                            ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) * wArgmaxActual_ *
                                cOutputAligned_ +
                            wBase * cOutputAligned_);
                        int32_t amBase = static_cast<int32_t>(((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) *
                                                                  wArgmaxActual_ * cCnt +
                                                              wBase * cCnt);
                        __ubuf__ float* yTileAddr = yAddr + nIdx * yTilePerN;
                        __VEC_SCOPE__
                        {
                            Reg::RegTensor<computeType> gradReg;
                            Reg::RegTensor<int32_t> argmaxReg;
                            Reg::RegTensor<int32_t> relReg, dTmpReg, hTmpReg, remReg, tmpReg;
                            Reg::RegTensor<int32_t> offReg;
                            Reg::RegTensor<int32_t> segReg, segIncReg, laneIdxReg, cChunkReg, cLaneReg;
                            uint32_t maskI32 = mk;
                            Reg::MaskReg pregI32 = Reg::UpdateMask<int32_t>(maskI32);
                            Reg::MaskReg allMaskU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
                            Reg::Arange(laneIdxReg, 0);
                            Reg::Duplicate(cChunkReg, cChunk, pregI32);
                            Reg::Div(segReg, laneIdxReg, cChunkReg, pregI32);
                            Reg::Muls(segIncReg, segReg, cChunk, pregI32);
                            Reg::Sub(cLaneReg, laneIdxReg, segIncReg, pregI32);
                            Reg::Adds(cLaneReg, cLaneReg, cBase, pregI32);
                            if constexpr (std::negation<std::is_same<T, float>>::value) {
                                Reg::RegTensor<T> gradRegT1;
                                Reg::DataCopy(gradRegT1, gradAddr + gradBase + cBase);
                                Reg::UnPack((Reg::RegTensor<uint32_t>&)gradRegT1, (Reg::RegTensor<uint16_t>&)gradRegT1);
                                Reg::Cast<computeType, T, ndhwcCastTraitValueToFloat>(gradReg, gradRegT1, allMaskU32);
                            } else {
                                Reg::DataCopy(gradReg, gradAddr + gradBase + cBase);
                            }
                            Reg::Muls(offReg, segReg, static_cast<int32_t>(cCnt), pregI32);
                            Reg::Add(offReg, offReg, cLaneReg, pregI32);
                            Reg::Adds(offReg, offReg, amBase, pregI32);
                            Reg::DataCopyGather(argmaxReg, argmaxAddr, (Reg::RegTensor<uint32_t>&)offReg, pregI32);
                            Reg::Adds(relReg, argmaxReg, -flatBase, pregI32);
                            Reg::Duplicate(tmpReg, inHw, pregI32);
                            Reg::Div(dTmpReg, relReg, tmpReg, pregI32);
                            Reg::Muls(tmpReg, dTmpReg, inHw, pregI32);
                            Reg::Sub(remReg, relReg, tmpReg, pregI32);
                            Reg::Duplicate(tmpReg, inW, pregI32);
                            Reg::Div(hTmpReg, remReg, tmpReg, pregI32);
                            Reg::Muls(tmpReg, hTmpReg, inW, pregI32);
                            Reg::Sub(remReg, remReg, tmpReg, pregI32);
                            Reg::Muls(tmpReg, dTmpReg, yPlaneD, pregI32);
                            Reg::Muls(hTmpReg, hTmpReg, yPlaneHw, pregI32);
                            Reg::Muls(remReg, remReg, static_cast<int32_t>(cOutputAligned_), pregI32);
                            Reg::Add(offReg, remReg, hTmpReg, pregI32);
                            Reg::Add(offReg, offReg, tmpReg, pregI32);
                            Reg::Add(offReg, offReg, cLaneReg, pregI32);
                            Reg::RegTensor<float> scatterAccResReg;
                            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                            Reg::DataCopyGather(scatterAccResReg, yTileAddr, (Reg::RegTensor<uint32_t>&)offReg,
                                                pregI32);
                            Reg::Add(scatterAccResReg, scatterAccResReg, gradReg, pregI32);
                            Reg::DataCopyScatter(yTileAddr, scatterAccResReg, (Reg::RegTensor<uint32_t>&)offReg,
                                                 pregI32);
                        }
                    }
                }
            }
        }
    }
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
