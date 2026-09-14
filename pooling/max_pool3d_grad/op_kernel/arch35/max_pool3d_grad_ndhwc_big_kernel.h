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
 * Forward (big kernel, per-output-position window scan with argmax):
 *   ForwardBigKernel -> CalcKernelSize (3-axis clip, offsets carry cDim_) ->
 *   NoSplit / SplitKernelProcess (D->H->W split ladder, maxCount includes C) ->
 *   ComputeSingleArgmax<MERGE> (per-channel-lane strided load; GT/NaN/Xor/Select
 *   tracking in computeType domain, b16 widened via DataCopy+UnPack+Cast).
 *
 * Backward (correctness-first, single unified variant):
 *   BackwardScatter -> BackwardCompute: lanes = [concW windows][C channels];
 *   per window batch, gather grads lanes, rebase the per-channel argmax (DHW-flat)
 *   to the y-tile offset via b32 Reg::Div on global inHw/inW recombined with tile
 *   strides, accumulate Gather+Add+Scatter into the zero-inited fp32 y tile.
 *
 * Buffers: argmaxBuff persistent; sharedBuf = max(input, grad+output), forward/backward
 * time-multiplexed via TBufPool alias with Init/Reset per stage.
 *
 * P0-38 C-axis tiling (cX > vReg/dtypeSize): tiling splits C into tiles of
 * cOutputInner = vReg/bytes (fp16/bf16 128, fp32 64) + tail; the 5-level block
 * decomposition (N→C→D→H→W) routes each tile to a core/loop. cDim_ stays the full C
 * for GM addressing/strides; ALL UB layouts (window staging, resident tile, grad cache,
 * argmax cache, y tile) use the tile-local cOutputActual_/cOutputAligned_. Channel-
 * independent argmax/scatter semantics make tiles non-interacting.
 *
 * Small-kernel shapes (kv < 128) are gated off at the tiling layer and
 * fall back to the SIMT path; this file implements the big-kernel template only.
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/pool3d_grad_struct_common.h"
#include "../../pool_3d_common/arch35/pool_big_kernel_utils.h"
#include "../../pool_3d_common/arch35/gather_index_impl.h"
#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"
#include "max_pool3d_grad_small_kernel_scatter.h"

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/pool3d_grad_struct_common.h"

namespace MaxPool3DGradNDHWCNameSpace {

using namespace AscendC;
using namespace Pool3DGradNameSpace;

// Gather 模式常量
constexpr int64_t GATHER_SINGLE_ROW = 0;
constexpr int64_t GATHER_MULTI_ROW = 1;
constexpr int64_t GATHER_MULTI_PLANE = 2;
constexpr int64_t GATHER_MULTI_BATCH = 3;

// Buffer 常量
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t MERGE_BUF_ALIGN = 32;
constexpr int32_t HELP_BUFFER = 5120;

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
    __aicore__ inline void SplitKernelProcess(int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset,
                                              int64_t curOriginIndex, int64_t argmaxOffset);
    template <bool MERGE>
    __aicore__ inline void ComputeSingleArgmax(__local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride,
                                               int64_t curKW, int64_t curKH, int64_t curKD, int64_t curOriginIndex,
                                               int64_t argmaxOffset);
    __aicore__ inline void ForwardWholeTile();
    __aicore__ inline void ComputeMultiWindowArgmax(__ubuf__ T* xTileAddr, int64_t tileElemBase, int64_t flatBase,
                                                    int64_t curKW, int64_t curKH, int64_t curKD, int64_t groupW,
                                                    int64_t argmaxStoreBase);
    __aicore__ inline void InitMergeBuffer(int64_t argmaxOffset, int64_t initIndex);
    __aicore__ inline void CopyInMultiRows_3D(int64_t offset, int64_t blockLen, int64_t blockCount, int64_t loopD);
    __aicore__ inline void CopyInSingleRow_3D(int64_t offset, int64_t blockLen);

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
    // P0-39 M1: b16 切分尾遍 —— fp32 workspace 整量 cast 写 y（block0 独占，免原子）
    __aicore__ inline void CastWorkspaceToOutput();

    // Tiling 数据
    Pool3DGradNDHWCTilingData tilingData_;

    // Pipe
    TPipe pipe_;
    TBuf<QuePosition::VECCALC> dbgBuf_;  // P039-DBG v6 临时
    int64_t dbgGradAddr_ = 0;   // P039-DBG v6 临时
    int64_t dbgYAddr_ = 0;      // P039-DBG v6 临时
    int64_t dbgXAddr_ = 0;      // P039-DBG v6 临时

    // Global tensors
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<INDEX_T> argmaxGm_;
    // P0-39 M1: b16 平面切分的 fp32 无损累加 workspace（fp32 切分直接原子加 yGm_）
    GlobalTensor<float> workspaceGm_;

    // 持久化 buffer（跨 forward/backward）
    TBuf<QuePosition::VECCALC> argmaxBuff_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> maxValBufBigKernel_;
    constexpr static int64_t MERGE_BUF_MIN_FLOATS = 64;

    // TBufPool alias: forward/backward 分时复用同一块 UB
    TBufPool<TPosition::VECCALC> forwardBufPool_;
    TBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;

    // 当前 tile 信息
    int64_t blockIdx_ = 0;
    int64_t loopNum_ = 0;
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

    // 输入范围（从输出反推）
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

    // P0-39 M1: pooled-D 平面切分状态（isPlaneSplit=0 时 rfX* 无效/退化为整平面）
    // M3: 三轴 RF——y-tile/驻留 tile/散射/CopyOut 全部按此三维感受野口径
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
    int64_t maxCount_ = 0;
    // 整图驻留：前向每 n 一次整图 DMA，窗口直接在驻留 tile 上寻址
    int64_t isWholeTileResident_ = 0;

    // 正向阶段偏移
    int64_t highInputOffset_ = 0;
    int64_t forwardDInputOffset_ = 0;
    int64_t forwardHInputOffset_ = 0;
    int64_t forwardWInputOffset_ = 0;

    // 输入 pad 大小
    int64_t dInputActualPad_ = 0;
    int64_t hInputActualPad_ = 0;
    int64_t wInputActualAlignedPad_ = 0;

    // Padding 偏移
    int64_t leftOffsetToInputLeft_ = 0;
    int64_t rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0;
    int64_t downOffsetToInputDown_ = 0;
    int64_t frontOffsetToInputFront_ = 0;
    int64_t backOffsetToInputBack_ = 0;
    int64_t dInputActualNoPad_ = 0;
    int64_t hInputActualNoPad_ = 0;
    int64_t wInputActualNoPad_ = 0;

    // 辅助变量
    bool isPad_ = false;
    int64_t vlT2_ = 0;
    int64_t vlT1_ = 0;
    int64_t argmaxBufferSize_ = 0;
};

} // namespace MaxPool3DGradNDHWCNameSpace

#include "pool_utils/arch35/index/max_pool_with_argmax_index.h"
#include "pool_utils/arch35/compute/max_pool_negative_value.h"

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
    argmaxGm_.SetGlobalBuffer((__gm__ INDEX_T*)origY);

    cDim_ = tilingData_.cDim;

    // ==================== P039-DBG v6（临时，勿合入）====================
    // Init 期抢拍：GM 地址差 + grad 末行快照 —— 必须在 InitGlobalMemory 等
    // 任何 kernel GM 写之前执行。行2 若 garbage → 进 kernel 前就脏（框架侧）。
    dbgGradAddr_ = static_cast<int64_t>(reinterpret_cast<uintptr_t>(grad));
    dbgYAddr_ = static_cast<int64_t>(reinterpret_cast<uintptr_t>(y));
    dbgXAddr_ = static_cast<int64_t>(reinterpret_cast<uintptr_t>(origX));
    pipe_.InitBuffer(dbgBuf_, 128);
    if constexpr (std::is_same<T, float>::value) {
        const int64_t totalGradRowsDbg = tilingData_.base.highAxisOuter * tilingData_.base.dArgmax *
                                         tilingData_.base.hArgmax * tilingData_.base.wArgmax;
        const int64_t lastGradElemDbg = (totalGradRowsDbg - 1) * cDim_;
        DataCopyPadExtParams<T> padExtDbgInit = {false, 0, 0, 0};
        DataCopyExtParams extDbgInit;
        extDbgInit.blockCount = 1;
        extDbgInit.blockLen = static_cast<uint32_t>(cDim_ * sizeof(T));
        extDbgInit.srcStride = 0;
        extDbgInit.dstStride = 0;
        extDbgInit.rsv = 0;
        DataCopyPad<T>(dbgBuf_.Get<float>(), gradGm_[lastGradElemDbg], extDbgInit, padExtDbgInit);
        PipeBarrier<PIPE_ALL>();
    }
    // ==================== P039-DBG v6 init snapshot end ====================

    curCoreProcessNum_ = (static_cast<int64_t>(blockIdx_) == tilingData_.base.usedCoreNum - 1) ?
                             tilingData_.base.tailCoreProcessNum :
                             tilingData_.base.normalCoreProcessNum;
    isBigKernel_ = tilingData_.isBigKernel;
    isPlaneSplit_ = tilingData_.isPlaneSplit;
    pDOuter_ = isPlaneSplit_ ? tilingData_.pDOuter : 1;

    // P0-39 M1: 切分零初始化 —— 原子累加目标必须先清零（block0 单核清 +
    // SyncAll 全核栅栏；fp32 切分清 yGm_，b16 切分清 fp32 workspace，
    // 尾遍 CastWorkspaceToOutput 再写 y）。参照 adaptive_max_pool3d_grad_normal。
    // 注意：Init 不做 usedCoreNum 早退（SyncAll 须全核到达；Process 已有早退，
    // blockDim==usedCoreNum 时等价，防御性保留双处语义）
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

    // 1. 持久化 buffer（跨 forward/backward）
    pipe_.InitBuffer(argmaxBuff_, tilingData_.base.argmaxBufferSize);
    pipe_.InitBuffer(helpBuf_, HELP_BUFFER);

    // 2. TBufPool alias: forward/backward 分时复用同一块 UB
    // P0-38: C 轴 tile —— cDim_ 保持全量 C（GM 编址/跨距），UB 布局一律用本 tile 的
    // cOutputActual_/cOutputAligned_（ScalarCompute 逐 loop 计算）；merge/池容量按
    // chunk(cOutputInner) 计，与 tiling 侧 wholeTotalSize 的检查口径一致（kernel 侧
    // 用原值 <= tiling 侧 cAligned，恒不超）。整图驻留判定移至 ScalarCompute（需本
    // tile 的实际 C，尾 tile cAligned 更小 → 等值失败 → 逐窗回退，正确不驻留）。
    if (isBigKernel_) {
        maxCount_ = tilingData_.base.inputBufferSize / sizeof(T);
    }
    isWholeTileResident_ = 0;
    int64_t forwardBufNum = BUFFER_NUM;
    int64_t mergeFloats = tilingData_.cOutputInner > MERGE_BUF_MIN_FLOATS ? tilingData_.cOutputInner
                                                                          : MERGE_BUF_MIN_FLOATS;
    // forward 阶段实际占用 = 输入缓冲 + merge 缓冲（两者都从池里分，须计入池容量）
    int64_t forwardSize = tilingData_.base.inputBufferSize * forwardBufNum + mergeFloats * sizeof(float);
    int64_t backwardSize = tilingData_.base.gradBufferSize * BUFFER_NUM +
                           tilingData_.base.outputBufferSize * BUFFER_NUM;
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

    // P0-39 M1: b16 切分尾遍 —— 全核原子累加完成后（SyncAll），按库内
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

    // 5D 分解: N → C → P_D → P_H → P_W（三轴 pooled tile，M3）
    // P0-39: 未切分时三 pOuter==1 且索引恒 0 —— 与历史五级分解逐值一致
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

    // 从输出反推输入范围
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

    // P0-39 M3: 切分时覆盖三轴 pooled 归属区间（按 tile 边界直取，窗口归属唯一）。
    // dArgmaxActualStart_/End_ 等被前向窗口循环 / CopyInGrad / BackwardCompute
    // 全链复用 —— 语义统一为"本核拥有的 pooled 区间"。
    // 三轴 RF（感受野）同源计算：rfXStart_ 同时用于 flatBase（散射重定基）与
    // CopyOut gmOff（GM 写出基址）—— P0-26 纪律（偏移单位律：平面索引×inHw）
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
    isPad_ = (tilingData_.base.padD != 0 || tilingData_.base.padH != 0 || tilingData_.base.padW != 0 ||
              tilingData_.base.padDBack != 0 || tilingData_.base.padHBack != 0 || tilingData_.base.padWBack != 0);
    vlT2_ = 256 / sizeof(INDEX_T); // VReg 容量（以 INDEX_T 元素数计）
    vlT1_ = 256 / sizeof(T);       // VReg 容量（以 T 元素数计）
    argmaxBufferSize_ = tilingData_.base.argmaxBufferSize;

    // 驻留判定（两档等值编码，tiling TryPlaneSplit 写入 inputBufferSize）：
    //   未切分: inputBufferSize == 整平面 DHW×cAligned×bytes（A1 历史语义）
    //   切分(M2): inputBufferSize == rfWorst×H×W×cAligned×bytes（halo 驻留档）；
    //             不等值 → 逐窗档（kvWindowBytes，M1 语义）
    // 判定用本 tile 实际 rfD（尾 tile 更小 → 等值失败 → 逐窗回退，正确降级）。
    // P0-26 已破案关闭：N==1/单 loop 安全门随一行修复删除（详见 §16）。
    if (isBigKernel_) {
        const int64_t planeBytes = tilingData_.base.dOutput * tilingData_.base.hOutput *
                                   tilingData_.base.wOutput * cOutputAligned_ * sizeof(T);
        // M3: RF 等值判定用本 tile 三维感受野（尾 tile 任一轴更小 → 等值失败
        // → 逐窗回退，正确降级；tiling 写入的是满 tile rfWorst 三轴乘积）
        const int64_t rfBytes = (rfDEnd_ - rfDStart_) * (rfHEnd_ - rfHStart_) * (rfWEnd_ - rfWStart_) *
                                cOutputAligned_ * sizeof(T);
        isWholeTileResident_ = (tilingData_.base.inputBufferSize == planeBytes ||
                                tilingData_.base.inputBufferSize == rfBytes) ?
                                   1 :
                                   0;
    }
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
    // P0-38: merge 容量按 chunk（与 Init 的池容量计算同源）—— 本 tile 实际 C ≤ chunk
    int64_t mergeFloats = tilingData_.cOutputInner > MERGE_BUF_MIN_FLOATS ? tilingData_.cOutputInner
                                                                          : MERGE_BUF_MIN_FLOATS;
    forwardBufPool_.InitBuffer(maxValBufBigKernel_, static_cast<uint32_t>(mergeFloats * sizeof(float)));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitBackwardStageBuffers()
{
    backwardBufPool_.InitBuffer(outputQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.outputBufferSize));
    backwardBufPool_.InitBuffer(gradQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.base.gradBufferSize));
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInGrad()
{
    // P039 修复（00075/R1/R3 根因，dump v3 实锤）：切分路径多 block DataCopyPad 的
    // block1 在 GM 读收于 grad tensor 末尾时整行未写入 UB（block0 全 99999、block1
    // 全 garbage，散射前后一致 → MTE 问题与散射无关）。触发组合 = 多 block +
    // GM 侧小 blockLen(=C·4B 非 32B 倍数) + 末 block 贴 tensor 末尾；非切分路径
    // 101 案集实证安全（case27 C=100 同构末尾组合通过），按零回归原则保留原样。
    // 切分路径改逐窗 blockCount=1 循环，库内同语义形态：
    //   avg_pool3_d_grad_base.h:168 CopyIn（逐 pooled 窗 blockCount=1）
    //   max_pool3d_grad_ncdhw_impl_big_kernel.h:244 CopyInSingleRow_3D（同 op）
    //   max_pool_grad_nchw_big_kernel.h:235 CopyInSingleRow
    // UB 布局不变：行 (d,h,w) 槽位 = ((d·hA+h)·wA+w)·cA，行距 cOutputAligned_，
    // 与 BackwardCompute 的 gradBase 分解链逐值一致。
    LocalTensor<T> gLocal = gradQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    // P0-38: 行宽 = 本 tile 的 C chunk；GM 侧 srcStride（字节）跳过行内其余通道
    // （DataCopyPad GM 侧跨距单位 = 字节，UB 侧 = 32B 块，见 dav_3510 CopyGmToUbufAlignV2）
    extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(T));
    extParams.srcStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(T));
    extParams.dstStride = static_cast<uint32_t>((cOutputAligned_ - cOutputActual_) * sizeof(T)) /
                          platform::GetUbBlockSize();
    extParams.rsv = 0;
    if (isPlaneSplit_) {
        const int64_t tileRowBase =
            ((nAxisIndex_ * tilingData_.base.dArgmax + dArgmaxActualStart_) * tilingData_.base.hArgmax +
             hArgmaxActualStart_) *
                tilingData_.base.wArgmax * cDim_ +
            wArgmaxActualStart_ * cDim_ + cAxisGradOffset_;
        const int64_t wRowPitch = tilingData_.base.wArgmax * cDim_;
        const int64_t hRowPitch = tilingData_.base.hArgmax * wRowPitch;
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; ++dIdx) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; ++hIdx) {
                const int64_t rowGmBase = tileRowBase + dIdx * hRowPitch + hIdx * wRowPitch;
                const int64_t rowUbBase = (dIdx * hArgmaxActual_ + hIdx) * wArgmaxActual_ * cOutputAligned_;
                for (int64_t wIdx = 0; wIdx < wArgmaxActual_; ++wIdx) {
                    DataCopyPad<T>(gLocal[rowUbBase + wIdx * cOutputAligned_], gradGm_[rowGmBase + wIdx * cDim_],
                                   extParams, padExtParams);
                }
            }
        }
    } else {
        extParams.blockCount = static_cast<uint32_t>(wArgmaxActual_);
        LoopModeParams loopParams;
        // M3c 修复（第六案同族）：pooled GM 行 (d,h) 线性 = d·hArgmax+h —— tile 行
        // 间距均匀当且仅当 hA==hArgmax（D-only 隐形）；H 切分 tile 的 d 平面跳跃
        // = (hArgmax-hA) 行，单一 loop1 周期覆盖不了 → 重构 loop2=d/loop1=h 两级
        //（未切分/仅 D 切分时与原式等价：loop2SrcStride=hArgmax*wArgmax 即原线性周期）
        loopParams.loop2Size = static_cast<uint32_t>(dArgmaxActual_);
        loopParams.loop1Size = static_cast<uint32_t>(hArgmaxActual_);
        loopParams.loop1SrcStride = static_cast<uint32_t>(tilingData_.base.wArgmax * cDim_ * sizeof(T));
        loopParams.loop1DstStride = static_cast<uint32_t>(wArgmaxActual_ * cOutputAligned_ * sizeof(T));
        loopParams.loop2SrcStride = static_cast<uint32_t>(tilingData_.base.hArgmax * tilingData_.base.wArgmax * cDim_ *
                                                          sizeof(T));
        loopParams.loop2DstStride = static_cast<uint32_t>(hArgmaxActual_ * wArgmaxActual_ * cOutputAligned_ *
                                                          sizeof(T));
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        int64_t gmOff = ((nAxisIndex_ * tilingData_.base.dArgmax + dArgmaxActualStart_) * tilingData_.base.hArgmax +
                         hArgmaxActualStart_) *
                            tilingData_.base.wArgmax * cDim_ +
                        wArgmaxActualStart_ * cDim_ + cAxisGradOffset_;
        DataCopyPad<T>(gLocal, gradGm_[gmOff], extParams, padExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
    PipeBarrier<PIPE_ALL>();
    gradQue_.template EnQue<T>(gLocal);
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyOut()
{
    // P0-39 M3 四分支：
    //   非切分 —— 原路径逐字节保留（86 case 零回归；P0-26 教训：不动已验证公式）
    //   splitF32 —— y-tile(fp32) 原子加 yGm_（fp32 域无损合并）
    //   splitB16 —— y-tile(fp32) 原子加 fp32 workspace（尾遍统一 cast）
    // 切分行数 = rfD × rfH × rfW 行；GM 基址 = 三维 RF 起点（与 flatBase 同源，
    // P0-26 偏移单位律）；y-tile 布局 [rfD][rfH][rfW][cAligned]。
    // M3-3 首块直写免原子（avg_pool3d atomicAddNum 同款思想）：行组
    // [rfDStart_, 下一 tile 的 RF 起点) 为本核 D 向独占（无人交叠）→ 直写；
    // 其余行（D 向 halo 交叠 + H/W 切分交叠）→ 原子。末 tile 的 D 独占区为
    // [prevRFEnd, rfDEnd_)。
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
        // M3c 修复（第六案）：UB 行 r = d·rfH + h，GM 位置必须按 (d,h) 分解映射
        //（原线性 gmOff+r·pitch 仅在 rfH==hOutput 时成立——D-only 切分隐形，
        // H/W 切分下 r=7(d=1,h=0) 写到 GM(0,h=7)。指纹 (d,h+rfH)↔(d+1,h)）。
        // 修正量：每进入新 d 平面（r/rfH），GM 需额外跳 (hOutput-rfH) 行。
        const int64_t rowCnt = rfD * rfH;
        const int64_t ubRowPitch = rfW * cOutputAligned_;            // fp32 元素
        const int64_t gmRowPitch = tilingData_.base.wOutput * cDim_; // fp32 元素
        const int64_t dPlaneJump = (tilingData_.base.hOutput - rfH) * gmRowPitch;
        // M3-3: D 向独占行 = 本 tile RF 与相邻 tile RF 均不交叠的行区间
        // [prevRfEnd, nextRfStart)（局部坐标）；首 tile 前界=0，末 tile 后界=rfD。
        // 独占行直写（免原子），前后 halo 行原子加（与相邻核合并）。
        // H/W 切分时交叠判断需二维，保守仅 D 轴免原子（H/W halo 占比小）。
        int64_t exclStart = 0;
        int64_t exclEnd = 0;
        const bool dSplit = pDOuter_ > 1;
        const bool hwSplit = tilingData_.pHOuter > 1 || tilingData_.pWOuter > 1;
        if (dSplit && !hwSplit) {
            const int64_t sD = tilingData_.base.dStride;
            const int64_t padD = tilingData_.base.padD;
            if (dAxisIndex_ > 0) {
                // 前界 = 前一 tile RF 终点（= 本 tile 首窗前一窗的输入终点，clip）
                int64_t prevRfEnd = (dArgmaxActualStart_ - 1) * sD - padD + tilingData_.base.dKernel;
                prevRfEnd = prevRfEnd < tilingData_.base.dOutput ? prevRfEnd : tilingData_.base.dOutput;
                exclStart = prevRfEnd - rfDStart_;
                if (exclStart > rfD) {
                    exclStart = rfD;
                }
                if (exclStart < 0) {
                    exclStart = 0;
                }
            }
            if (dAxisIndex_ < pDOuter_ - 1) {
                // 后界 = 下一 tile RF 起点
                int64_t nextRfStart = (dArgmaxActualStart_ + dArgmaxActual_) * sD - padD;
                nextRfStart = nextRfStart > 0 ? nextRfStart : 0;
                exclEnd = nextRfStart - rfDStart_;
                if (exclEnd > rfD) {
                    exclEnd = rfD;
                }
            } else {
                exclEnd = rfD;
            }
            if (exclEnd < exclStart) {
                exclEnd = exclStart;
            }
        }
        const int64_t exclRowStart = exclStart * rfH;
        const int64_t exclRowEnd = exclEnd * rfH;
        if (splitB16) {
            LocalTensor<float> yLocalF = yLocal.template ReinterpretCast<float>();
            // 独占行直写（免原子）
            for (int64_t r = exclRowStart; r < exclRowEnd; ++r) {
                DataCopyPad(workspaceGm_[gmOff + r * gmRowPitch + (r / rfH) * dPlaneJump], yLocalF[r * ubRowPitch], extParams);
            }
            // 前后 halo 行原子加（与相邻核合并）
            SetAtomicAdd<float>();
            for (int64_t r = 0; r < exclRowStart; ++r) {
                DataCopyPad(workspaceGm_[gmOff + r * gmRowPitch + (r / rfH) * dPlaneJump], yLocalF[r * ubRowPitch], extParams);
            }
            for (int64_t r = exclRowEnd; r < rowCnt; ++r) {
                DataCopyPad(workspaceGm_[gmOff + r * gmRowPitch + (r / rfH) * dPlaneJump], yLocalF[r * ubRowPitch], extParams);
            }
            SetAtomicNone();
        } else {
            for (int64_t r = exclRowStart; r < exclRowEnd; ++r) {
                DataCopyPad(yGm_[gmOff + r * gmRowPitch + (r / rfH) * dPlaneJump], yLocal[r * ubRowPitch], extParams);
            }
            SetAtomicAdd<T>();
            for (int64_t r = 0; r < exclRowStart; ++r) {
                DataCopyPad(yGm_[gmOff + r * gmRowPitch + (r / rfH) * dPlaneJump], yLocal[r * ubRowPitch], extParams);
            }
            for (int64_t r = exclRowEnd; r < rowCnt; ++r) {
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
// P0-39 M1: b16 切分尾遍 —— 库内参照 adaptive_max_pool3d_grad_normal.h
// ProcessCast/CopyInWorkspace/ComputeCast/CopyOutCast 三件套（:536-575）：
// 分块 round-robin 分发所有核（GetBlockIdx() == loop % GetBlockNum()），
// VECIN que 搬入 fp32 → Cast → VECOUT que 写出 T。缓冲从已 Reset 的
// backwardBufPool_ 复用（gradQue_/outputQue_ 重绑，池化机制既有用法）。
// RoundMode 沿用本 kernel 已硅验的 CAST_RINT（BackwardScatter 同款；
// adaptive 用 half=NONE/bf16=RINT —— 内部先例优先，不跟库改）。

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CastWorkspaceToOutput()
{
    const int64_t total = tilingData_.base.highAxisOuter * tilingData_.base.dOutput *
                          tilingData_.base.hOutput * tilingData_.base.wOutput * cDim_;
    // 分块 ≤ 2048 fp32（入 8KB + 出 4KB = 12KB ≤ 最小切分 shape 的池容量 ~17KB），
    // 并按池容量动态收紧（6B/元素：fp32 入 + b16 出）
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

#include "../../pool_3d_common/arch35/pool_big_kernel_utils.h"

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

    if (isWholeTileResident_) {
        ForwardWholeTile();
        return;
    }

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
                    if (curKD * curKH * curKW * cOutputActual_ <= maxCount_) {
                        NoSplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex, bufferOffset);
                    } else {
                        SplitKernelProcess(curKD, curKH, curKW, curInOffset, curOriginIndex, bufferOffset);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
    }
}

// ==================== ForwardWholeTile ====================
// A1/A2 整图驻留：每个 n 只做一次整图 DMA（[D][H][W][cAligned] 布局，逐行 C 对齐
// padding），窗口扫描直接在驻留 tile 上寻址 —— 砍掉逐窗搬运（overlap 因子冗余）
// 与逐窗 PipeBarrier。窗口必为 tile 子集（CalcKernelSize 已按输入裁剪），恒走
// NoSplit 语义（MERGE=false）。

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ForwardWholeTile()
{
    // P0-39 M3: 驻留 tile 布局 = 三维 RF [rfD][rfH][rfW][cAligned]；
    // 未切分 rfX == 全平面 dims —— 与历史值恒等（零回归）。GM 跨距仍按全量 cDim_。
    const int64_t rowStride = (rfWEnd_ - rfWStart_) * cOutputAligned_;
    const int64_t planeStride = (rfHEnd_ - rfHStart_) * rowStride;
    const int64_t inHw = tilingData_.base.hOutput * tilingData_.base.wOutput;
    const int64_t inW = tilingData_.base.wOutput;
    const int64_t rfD = rfDEnd_ - rfDStart_;
    const int64_t rfH = rfHEnd_ - rfHStart_;
    const int64_t rfW = rfWEnd_ - rfWStart_;

    // 多窗打包（A3，P0-35 复活后全 dtype 验证通过）：模式生成走 shipped
    // GenGatherIndexTwoDim + LoadAlign，掩码一律 CreateMask<ALL>（坑账 #12：
    // b16 域 UpdateMask 打包路径失效）。
    constexpr int64_t vlIdxA3 = platform::GetVRegSize() / sizeof(int32_t);
    const int64_t wFactorRaw = vlIdxA3 / cOutputActual_;
    // P0-36 扩展档 3：+C=16（wFactor=4）——P0-32 的 4 窗失败属坏掩码时代，
    // CreateMask 后复测。门控收敛为：VALID + 满组（wFactorRaw*C == 64）+ 多窗。
    const bool a3On = (!isPad_) && (wFactorRaw * cOutputActual_ == vlIdxA3) && (wArgmaxActual_ >= 2);
    const int64_t wFactor = a3On ? wFactorRaw : 1;

    for (int64_t nIdx = 0; nIdx < nOutputActual_; nIdx++) {
        // P0-26 根因修复：n 步长 = D×H×W（原误用 inHw=H×W，N==1 时 nOffset 恒 0
        // 而隐形；N>1 驻留时 core 1 从 flat=H*W 处读 x → argmax 全错位——
        // 指纹：diff 全在 n≥1 区、值对位置错、58=2×29 通道、99.5804% 精确吻合）
        const int64_t nOffset = (nAxisIndex_ * nOutputActual_ + nIdx) * tilingData_.base.dOutput * inHw;
        // P0-39 M3: 驻留范围 = 三维感受野盒 [rfDStart_,rfDEnd_)×[rfHStart_,rfHEnd_)
        // ×[rfWStart_,rfWEnd_)。tile 布局 [rfD][rfH][rfW][cAligned]，DMA 三轴
        // 参数 = rfD/rfH/rfW，GM 基址 = 三维 RF 起点（P0-26 偏移单位律：
        // D 项 ×inHw、H 项 ×inW、W 项直取）。
        const int64_t tileInOffset =
            (nOffset + rfDStart_ * inHw + rfHStart_ * inW + rfWStart_) * cDim_ + cAxisGradOffset_;
        // 整 tile 当作一个"全尺寸窗口"走已验证的 LoopMode DMA（字节精确行距，
        // 兼容 C 非 32B 块对齐；CopyInMultiRows_3D 的 dst 行距 = blockLen*cOutputAligned_）
        CopyInMultiRows_3D(tileInOffset, rfW, rfH, rfD);
        LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
        __local_mem__ T* xTileAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
        // 命题6（P0-26 纪律，第五案修正）：扫描寻址 = tile 本地 flat —— 必须逐轴
        // 重组（全局 origin 各轴减 rfXStart 后按 tile 步长 rfH·rfW/rfW 重排），
        // 不能做 flat 减法（隐含全局步长 inHw/inW，D-only 时 rfH==hOutput 隐形，
        // H/W 切分下 winBase 指向错误行 → 扫描错数据 → argmax 全错）。
        // argmax 存储值 = 全局 flat（反向 gather 依赖）。未切分时 rf 步长 ==
        // 全局步长 → 本地 == 全局，历史路径逐值不变。
        const int64_t tilePlane = rfH * rfW; // tile 内 D 平面步长（区别于全局 inHw）
        for (int64_t dIdx = 0; dIdx < dArgmaxActual_; dIdx++) {
            for (int64_t hIdx = 0; hIdx < hArgmaxActual_; hIdx++) {
                if (a3On) {
                    // 满组走多窗打包；不满组（count<64）部分激活谓词语义未验证，
                    // 尾组逐窗回退单窗路径（见 review 文档）
                    for (int64_t wBase = 0; wBase < wArgmaxActual_; wBase += wFactor) {
                        if (wArgmaxActual_ - wBase >= wFactor) {
                            int64_t curKD = 0;
                            int64_t curKH = 0;
                            int64_t curKW = 0;
                            int64_t curInOffset = 0;
                            int64_t curOriginIndex = 0;
                            CalcKernelSize(nIdx, dIdx, hIdx, wBase, curKD, curKH, curKW, curInOffset, curOriginIndex);
                            if (curKD <= 0 || curKH <= 0 || curKW <= 0) {
                                continue;
                            }
                            const int64_t storeBase = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) *
                                                          wArgmaxActual_ +
                                                      wBase;
                            const int64_t oD0 = curOriginIndex / inHw;
                            const int64_t rem0 = curOriginIndex % inHw;
                            const int64_t tileElemBase =
                                ((oD0 - rfDStart_) * rfH + (rem0 / inW - rfHStart_)) * rfW +
                                (rem0 % inW - rfWStart_);
                            ComputeMultiWindowArgmax((__ubuf__ T*)xTileAddr, tileElemBase * cOutputAligned_,
                                                      curOriginIndex, curKW, curKH, curKD, wFactor,
                                                      storeBase * cOutputActual_);
                            continue;
                        }
                        for (int64_t wIdx = wBase; wIdx < wArgmaxActual_; wIdx++) {
                            int64_t curKD = 0;
                            int64_t curKH = 0;
                            int64_t curKW = 0;
                            int64_t curInOffset = 0;
                            int64_t curOriginIndex = 0;
                            CalcKernelSize(nIdx, dIdx, hIdx, wIdx, curKD, curKH, curKW, curInOffset, curOriginIndex);
                            if (curKD <= 0 || curKH <= 0 || curKW <= 0) {
                                continue;
                            }
                            int64_t bufferOffset = ((nIdx * dArgmaxActual_ + dIdx) * hArgmaxActual_ + hIdx) *
                                                       wArgmaxActual_ +
                                                   wIdx;
                            bufferOffset = bufferOffset * cOutputActual_;
                            const int64_t oD1 = curOriginIndex / inHw;
                            const int64_t rem1 = curOriginIndex % inHw;
                            const int64_t winLocal1 =
                                ((oD1 - rfDStart_) * rfH + (rem1 / inW - rfHStart_)) * rfW + (rem1 % inW - rfWStart_);
                            __local_mem__ T* winBase = xTileAddr + winLocal1 * cOutputAligned_;
                            ComputeSingleArgmax<false>(winBase, rowStride, planeStride, curKW, curKH, curKD,
                                                       curOriginIndex, bufferOffset);
                        }
                    }
                    continue;
                }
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
                    const int64_t oD2 = curOriginIndex / inHw;
                    const int64_t rem2 = curOriginIndex % inHw;
                    const int64_t winLocal2 =
                        ((oD2 - rfDStart_) * rfH + (rem2 / inW - rfHStart_)) * rfW + (rem2 % inW - rfWStart_);
                    __local_mem__ T* winBase = xTileAddr + winLocal2 * cOutputAligned_;
                    ComputeSingleArgmax<false>(winBase, rowStride, planeStride, curKW, curKH, curKD, curOriginIndex,
                                               bufferOffset);
                }
            }
        }
        inputQue_.template FreeTensor<T>(xLocal);
        PipeBarrier<PIPE_ALL>();
    }
}

// ==================== ComputeMultiWindowArgmax ====================
// A3 多窗口打包（库内参照 max_pool_with_argmax_v3_nhwc_small_c.h GatherImpl）：
// lanes = [groupW 个相邻输出 w 窗][C]，一次 kD×kH×kW 扫描同时算 groupW 个窗口的
// argmax。基址模式寄存器（gatherPat/flatPat）在本函数内生成并消费（RegTensor&
// 不得跨函数传参，bisheng 前端会 SEGV）；扫描内每元素仅
// Adds(标量)；argmax 按 (H,W) 分离跟踪（零 Div），组末一次 StoreUnAlign
// （组内 [seg][c] 与 argmax 缓存 [w][c] 布局天然一致）。
// 仅 VALID（无右缘裁剪 → 组内窗口同尺寸）+ 驻留路径调用。

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeMultiWindowArgmax(
    __ubuf__ T* xTileAddr, int64_t tileElemBase, int64_t flatBase, int64_t curKW, int64_t curKH, int64_t curKD,
    int64_t groupW, int64_t argmaxStoreBase)
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();
    const int64_t inHw = tilingData_.base.hOutput * tilingData_.base.wOutput;
    const int64_t inW = tilingData_.base.wOutput;
    // P0-39 M3 修复：驻留 tile 是三维 RF 盒 [rfD][rfH][rfW][cAligned] ——
    // gather 寻址的行距/平面距必须按 tile 的 rfW/rfH（原用全平面 inW/hOutput，
    // D-only 切分时 rfW==wOutput 隐形；H/W 切分下寻址错位。"未切分隐形"P0-26 第四案）
    const int64_t rowStride = (rfWEnd_ - rfWStart_) * cOutputAligned_;
    const int64_t planeStride = (rfHEnd_ - rfHStart_) * rowStride;
    const uint32_t count = static_cast<uint32_t>(groupW * cOutputActual_);
    // 模式生成走 shipped 路径（v3 small_c 同款）：tensor 级 GenGatherIndexTwoDim 写
    // helpBuf，扫描 scope 内 LoadAlign 装载。寄存器域 Arange/Div 链在本上下文实测
    // 产出全零（探针 111/112），弃用。
    //   pat  = seg*wStride*cAlignedC + c  ← TwoDim(cOutputActual_, wStride*cAlignedC, 1, 1)
    //   flat = seg*wStride               ← TwoDim(cOutputActual_, wStride, 1, 0)
    LocalTensor<uint32_t> patTensor = helpBuf_.Get<uint32_t>()[0];
    LocalTensor<uint32_t> flatTensor = helpBuf_.Get<uint32_t>()[64];
    GatherIndexImpl::GenGatherIndexTwoDim<uint32_t>(
        static_cast<uint32_t>(cOutputActual_), static_cast<uint32_t>(tilingData_.base.wStride * cOutputAligned_), 1,
        1, patTensor, 1);
    GatherIndexImpl::GenGatherIndexTwoDim<uint32_t>(
        static_cast<uint32_t>(cOutputActual_), static_cast<uint32_t>(tilingData_.base.wStride), 1, 0, flatTensor, 1);
    PipeBarrier<PIPE_ALL>();
    __VEC_SCOPE__
    {
        // P0-35 根因：UpdateMask<T-b16>(count) 掩码语义在此路径失效（坑账 #3 第三次），
        // 满组 count==64 时必须用 CreateMask<ALL>（与单窗已验证路径一致，实测 _58 由
        // FAIL 转 PASS）
        Reg::MaskReg computeT = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskU32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskI32 = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<T> xReg, maxReg;
        Reg::RegTensor<uint32_t> gatherIdx;
        Reg::RegTensor<uint16_t> gatherIdxU16;
        Reg::RegTensor<int32_t> idxReg, candIdx;
        Reg::RegTensor<uint32_t> patLocal, flatLocal;
        Reg::MaskReg gtMask, nanMask, updMask;
        PoolUtils::Compute::DuplicateNegInfReg<T>(maxReg);
        Reg::LoadAlign(patLocal, (__ubuf__ uint32_t*)patTensor.GetPhyAddr());
        Reg::LoadAlign(flatLocal, (__ubuf__ uint32_t*)flatTensor.GetPhyAddr());
        Reg::Adds(idxReg, (Reg::RegTensor<int32_t>&)flatLocal, static_cast<int32_t>(flatBase), maskI32);
        for (uint16_t d = 0; d < static_cast<uint16_t>(curKD); d++) {
            for (uint16_t h = 0; h < static_cast<uint16_t>(curKH); h++) {
                for (uint16_t w = 0; w < static_cast<uint16_t>(curKW); w++) {
                    const int64_t elemOff = d * planeStride + h * rowStride + w * cOutputAligned_;
                    Reg::Adds(gatherIdx, patLocal, static_cast<uint32_t>(tileElemBase + elemOff), maskU32);
                    if constexpr (std::negation<std::is_same<T, float>>::value) {
                        // u16 gather 三件套：index 寄存器算完立即消费，不得跨语句存活
                        AscendC::Reg::Cast<uint16_t, uint32_t, castTraitU32U16>(gatherIdxU16, gatherIdx, maskU32);
                        AscendC::Reg::Pack(gatherIdxU16, (AscendC::Reg::RegTensor<uint32_t>&)gatherIdxU16);
                        AscendC::Reg::Gather(xReg, xTileAddr, gatherIdxU16, computeT);
                    } else {
                        AscendC::Reg::Gather(xReg, xTileAddr, gatherIdx, computeT);
                    }
                    Reg::Compare<T, CMPMODE::NE>(nanMask, xReg, xReg, computeT);
                    Reg::Compare<T, CMPMODE::GT>(gtMask, xReg, maxReg, computeT);
                    Reg::MaskXor(updMask, gtMask, nanMask, computeT);
                    // 值更新走 Reg::Max（v3 GatherImpl:119 同款，免谓词参与）
                    Reg::Max(maxReg, xReg, maxReg, computeT);
                    Reg::Adds(candIdx, (Reg::RegTensor<int32_t>&)flatLocal,
                              static_cast<int32_t>(flatBase + d * inHw + h * inW + w), maskI32);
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
        Reg::UnalignRegForStore u0;
        Reg::RegTensor<uint32_t>& idxStoreU32 = (Reg::RegTensor<uint32_t>&)idxReg;
        __ubuf__ uint32_t* idxDst = (__ubuf__ uint32_t*)(argmaxAddr + argmaxStoreBase);
        Reg::StoreUnAlign<uint32_t>(idxDst, idxStoreU32, u0, count);
        Reg::StoreUnAlignPost<uint32_t>(idxDst, u0, 0);
    }
    PipeBarrier<PIPE_ALL>();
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
    // P0-38: 行宽 = 本 tile 的 C chunk；GM 侧 srcStride（字节）跳过行内其余通道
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
    PipeBarrier<PIPE_ALL>();
    inputQue_.template EnQue<T>(xLocal);
}

// ==================== CopyInSingleRow_3D ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::CopyInSingleRow_3D(int64_t offset,
                                                                                                    int64_t blockLen)
{
    LocalTensor<T> xLocal = inputQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams = {false, 0, 0, 0};
    DataCopyExtParams extParams;
    // P0-38: 行宽 = 本 tile 的 C chunk；GM 行距按全量 cDim_ 跨过其余通道
    extParams.blockCount = static_cast<uint32_t>(blockLen);
    extParams.blockLen = static_cast<uint32_t>(cOutputActual_ * sizeof(T));
    extParams.srcStride = static_cast<uint32_t>((cDim_ - cOutputActual_) * sizeof(T));
    extParams.dstStride = static_cast<uint32_t>((cOutputAligned_ - cOutputActual_) * sizeof(T)) /
                          platform::GetUbBlockSize();
    extParams.rsv = 0;
    DataCopyPad<T>(xLocal, xGm_[offset], extParams, padExtParams);
    PipeBarrier<PIPE_ALL>();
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
    ComputeSingleArgmax<false>(xLocalAddr, rowStride, curKH * rowStride, curKW, curKH, curKD, curOriginIndex,
                               argmaxOffset);
    inputQue_.template FreeTensor<T>(xLocal);
}

// ==================== SplitKernelProcess ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::SplitKernelProcess(
    int64_t curKD, int64_t curKH, int64_t curKW, int64_t curInOffset, int64_t curOriginIndex, int64_t argmaxOffset)
{
    InitMergeBuffer(argmaxOffset, curOriginIndex);
    if (curKW <= 0 || curKH <= 0 || curKD <= 0 || maxCount_ <= 0) {
        return;
    }
    const int64_t planeDhw = tilingData_.base.hOutput * tilingData_.base.wOutput;
    if (curKH * curKW * cOutputActual_ <= maxCount_) {
        const int64_t dFactor = maxCount_ / (curKH * curKW * cOutputActual_);
        const int64_t dLoops = (curKD + dFactor - 1) / dFactor;
        const int64_t dTail = curKD - (dLoops - 1) * dFactor;
        int64_t inputOffset = curInOffset;
        int64_t kernelOffset = curOriginIndex;
        for (int64_t dLoop = 0; dLoop < dLoops; ++dLoop) {
            const int64_t curdFactor = (dLoop == dLoops - 1) ? dTail : dFactor;
            CopyInMultiRows_3D(inputOffset, curKW, curKH, curdFactor);
            LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
            __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
            const int64_t rowStride = curKW * cOutputAligned_;
            ComputeSingleArgmax<true>(xLocalAddr, rowStride, curKH * rowStride, curKW, curKH, curdFactor, kernelOffset,
                                      argmaxOffset);
            inputQue_.template FreeTensor<T>(xLocal);
            PipeBarrier<PIPE_ALL>();
            inputOffset += curdFactor * planeDhw * cDim_;
            kernelOffset += curdFactor * planeDhw;
        }
    } else if (curKW * cOutputActual_ <= maxCount_) {
        const int64_t hFactor = maxCount_ / (curKW * cOutputActual_);
        const int64_t hLoops = (curKH + hFactor - 1) / hFactor;
        const int64_t hTail = curKH - (hLoops - 1) * hFactor;
        int64_t inputOffset = curInOffset;
        int64_t kernelOffset = curOriginIndex;
        for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
            const int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
            CopyInMultiRows_3D(inputOffset, curKW, curhFactor, 1);
            LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
            __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
            const int64_t rowStride = curKW * cOutputAligned_;
            ComputeSingleArgmax<true>(xLocalAddr, rowStride, curhFactor * rowStride, curKW, curhFactor, 1, kernelOffset,
                                      argmaxOffset);
            inputQue_.template FreeTensor<T>(xLocal);
            PipeBarrier<PIPE_ALL>();
            inputOffset += curhFactor * tilingData_.base.wOutput * cDim_;
            kernelOffset += curhFactor * tilingData_.base.wOutput;
        }
    } else {
        const int64_t wFactor = maxCount_ / cOutputActual_;
        const int64_t wLoops = (curKW + wFactor - 1) / wFactor;
        const int64_t wTail = curKW - (wLoops - 1) * wFactor;
        for (int64_t hLoop = 0; hLoop < curKH; ++hLoop) {
            int64_t inputOffset = curInOffset + hLoop * tilingData_.base.wOutput * cDim_;
            int64_t kernelOffset = curOriginIndex + hLoop * tilingData_.base.wOutput;
            for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                const int64_t curFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                CopyInSingleRow_3D(inputOffset, curFactor);
                LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
                __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
                ComputeSingleArgmax<true>(xLocalAddr, curFactor * cOutputAligned_, 0, curFactor, 1, 1, kernelOffset,
                                          argmaxOffset);
                inputQue_.template FreeTensor<T>(xLocal);
                PipeBarrier<PIPE_ALL>();
                inputOffset += curFactor * cDim_;
                kernelOffset += curFactor;
            }
        }
    }
}

// ==================== InitMergeBuffer ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::InitMergeBuffer(int64_t argmaxOffset,
                                                                                                int64_t initIndex)
{
    (void)argmaxOffset;
    (void)initIndex;
    __local_mem__ T* maxValAddr = (__local_mem__ T*)maxValBufBigKernel_.template Get<T>().GetPhyAddr();
    constexpr int64_t vlT = platform::GetVRegSize() / sizeof(T);
    for (int64_t c0 = 0; c0 < cOutputActual_; c0 += vlT) {
        int64_t vc = cOutputActual_ - c0 < vlT ? cOutputActual_ - c0 : vlT;
        __VEC_SCOPE__
        {
            uint32_t maskCount = static_cast<uint32_t>(vc);
            Reg::MaskReg pregV = Reg::UpdateMask<T>(maskCount);
            Reg::RegTensor<T> negInfVal;
            PoolUtils::Compute::DuplicateNegInfReg<T>(negInfVal);
            Reg::StoreAlign<T>(maxValAddr + c0, negInfVal, pregV);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

// ==================== ComputeSingleArgmax ====================
// NDHWC: lanes = C channels of one window element; kernel loop walks (d, h, w)
// with a strided load over the staged window (row stride = curKW * C).
// 谓词粒度约束：b16 域 Compare 谓词为半密度，直接喂 b32 Select 会 2x lane 偏斜，
// 须 MaskUnPack 升密度（v3 GatherImpl 同款）
// A4: 数据全程留 T 域（免每元素 UnPack+Cast 展宽，库内参照 GatherImpl:99-119 同款），
// 仅在索引 Select 前对谓词做一次 MaskUnPack 升到 b32 密度（b16 dtype）。

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
template <bool MERGE>
__aicore__ inline void MaxPool3DGradNDHWCBigKernel<T, INDEX_T, IS_CHECK_RANGE>::ComputeSingleArgmax(
    __local_mem__ T* xSrcBase, int64_t rowStride, int64_t planeStride, int64_t curKW, int64_t curKH, int64_t curKD,
    int64_t curOriginIndex, int64_t argmaxOffset)
{
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.template Get<INDEX_T>();
    __local_mem__ INDEX_T* argmaxAddr = (__local_mem__ INDEX_T*)argmaxLocal.GetPhyAddr();
    __local_mem__ T* maxValAddr = (__local_mem__ T*)maxValBufBigKernel_.template Get<T>().GetPhyAddr();
    // P0-38: cDim_ 全量 C 仅用于 GM 跨距；本函数全部 UB 布局按 tile C（cOutputActual_）
    // （src 步进 = cAlignedC(=cOutputAligned_)，Merge 装载/存储按 c0≤cOutputActual_）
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
            if constexpr (MERGE) {
                Reg::RegTensor<int32_t> lastIdxReg;
                Reg::UnalignRegForLoad ul0;
                __ubuf__ int32_t* lastIdxSrc = (__ubuf__ int32_t*)(argmaxAddr + argmaxOffset + c0);
                Reg::LoadUnAlignPre(ul0, lastIdxSrc);
                Reg::LoadUnAlign(lastIdxReg, ul0, lastIdxSrc, static_cast<uint32_t>(vc));
                Reg::RegTensor<T> lastValReg;
                Reg::LoadAlign(lastValReg, (__ubuf__ T*)maxValAddr + c0);
                Reg::MaskReg selReg;
                Reg::Compare<T, CMPMODE::GT>(selReg, maxReg, lastValReg, maskAll);
                if constexpr (sizeof(int32_t) / sizeof(T) == 2) {
                    Reg::MaskReg selMaskB32;
                    Reg::UnPack(selMaskB32, selReg);
                    Reg::Select(idxReg, idxReg, lastIdxReg, selMaskB32);
                } else {
                    Reg::Select(idxReg, idxReg, lastIdxReg, selReg);
                }
                Reg::Select(maxReg, maxReg, lastValReg, selReg);
                Reg::StoreAlign((__ubuf__ T*)maxValAddr + c0, maxReg, maskAll);
            }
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

    // ==================== P039-DBG v6（临时，勿合入）====================
    // 行0 c0-c12: [888,6,pWOuter,pWInner,wA,wAstart,rfWStart,rfW,gradUBphy,gmLastRow,
    //             gradY地址差,gradX地址差,yX地址差]
    // 行1: grad buffer 末窗行现状（CopyInGrad DMA 后）
    // 行2: Init 期 grad 末行 GM 快照（任何 kernel 写之前）—— 脏=框架侧问题
    // 行3: 现场重拷 grad 末行（GM 当前状态）—— 与行2 对比定位污染时点
    if constexpr (std::is_same<T, float>::value) {
        if (isPlaneSplit_ && tilingData_.pWOuter > 1 && wAxisIndex_ == tilingData_.pWOuter - 1) {
            const int64_t cADbg = cOutputAligned_;
            const int64_t cCntDbg = cOutputActual_;
            const int64_t yTotalFloats = static_cast<int64_t>(tilingData_.base.outputBufferSize) / sizeof(float);
            if (4 * cADbg + cCntDbg <= yTotalFloats) {
                const int64_t srcRow = (wArgmaxActual_ - 1) * cADbg;
                for (int64_t i = 0; i < cCntDbg; ++i) {
                    yLocal.SetValue(1 * cADbg + i, static_cast<float>(gradLocal.GetValue(srcRow + i)));
                    yLocal.SetValue(2 * cADbg + i, dbgBuf_.Get<float>().GetValue(i));
                }
                const int64_t gmLastRow =
                    ((nAxisIndex_ * tilingData_.base.dArgmax + dArgmaxActualStart_) * tilingData_.base.hArgmax +
                     hArgmaxActualStart_) *
                        tilingData_.base.wArgmax * cDim_ +
                    (wArgmaxActualStart_ + wArgmaxActual_ - 1) * cDim_ + cAxisGradOffset_;
                DataCopyPadExtParams<T> padExtDbg = {false, 0, 0, 0};
                DataCopyExtParams extDbg76;
                extDbg76.blockCount = 1;
                extDbg76.blockLen = static_cast<uint32_t>(cCntDbg * sizeof(T));
                extDbg76.srcStride = 0;
                extDbg76.dstStride = 0;
                extDbg76.rsv = 0;
                DataCopyPad<T>(yLocal[3 * cADbg], gradGm_[gmLastRow], extDbg76, padExtDbg);
                PipeBarrier<PIPE_ALL>();
                yLocal.SetValue(0, 888.0f);
                yLocal.SetValue(1, 6.0f);
                yLocal.SetValue(2, static_cast<float>(tilingData_.pWOuter));
                yLocal.SetValue(3, static_cast<float>(tilingData_.pWInner));
                yLocal.SetValue(4, static_cast<float>(wArgmaxActual_));
                yLocal.SetValue(5, static_cast<float>(wArgmaxActualStart_));
                yLocal.SetValue(6, static_cast<float>(rfWStart_));
                yLocal.SetValue(7, static_cast<float>(rfWEnd_ - rfWStart_));
                yLocal.SetValue(8, static_cast<float>(gradLocal.GetPhyAddr()));
                yLocal.SetValue(9, static_cast<float>(gmLastRow));
                yLocal.SetValue(10, static_cast<float>(dbgGradAddr_ - dbgYAddr_));
                yLocal.SetValue(11, static_cast<float>(dbgGradAddr_ - dbgXAddr_));
                yLocal.SetValue(12, static_cast<float>(dbgYAddr_ - dbgXAddr_));
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
    // ==================== P039-DBG v6 end ====================

    BackwardCompute(yAddr, gradAddr, argmaxAddr);

    PipeBarrier<PIPE_ALL>();
    // P0-39 M1: b16 切分保持 fp32 域原子累加（CopyOut 直写 fp32 workspace，
    // 尾遍 CastWorkspaceToOutput 统一 cast）——halo 区多核贡献在 fp32 合并，
    // 免 fp16 域多次舍入（容差 0.001 打不过 fp16@|100| 的 ULP=0.125）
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
    // P0-38: C 轴 tile —— 反向所有 UB 布局按本 tile 的 cOutputActual_（grad 缓存行距
    // cOutputAligned_、argmax 行距 cCnt、y tile 行距 cOutputAligned_ 均已是 tile 本地量）
    int64_t cCnt = cOutputActual_;
    const bool isOverlapK = (tilingData_.base.dKernel > tilingData_.base.dStride) ||
                            (tilingData_.base.hKernel > tilingData_.base.hStride) ||
                            (tilingData_.base.wKernel > tilingData_.base.wStride);
    int32_t concW32 = isOverlapK ? 1 : static_cast<int32_t>(vlT1_) / static_cast<int32_t>(cCnt);
    if (concW32 < 1) {
        concW32 = 1;
    }
    int64_t concW = concW32;
    // P0-39 M3: y-tile 布局 = 三维感受野 [rfD][rfH][rfW][cAligned]。
    // 未切分时 rfD/H/W == 全平面 dims —— 与历史值恒等（零回归）。
    int32_t yPlaneHw = static_cast<int32_t>((rfWEnd_ - rfWStart_) * cOutputAligned_);
    int32_t yPlaneD = static_cast<int32_t>((rfHEnd_ - rfHStart_) * yPlaneHw);
    int32_t inHw = static_cast<int32_t>(tilingData_.base.hOutput * tilingData_.base.wOutput);
    int32_t inW = static_cast<int32_t>(tilingData_.base.wOutput);
    // P0-39 M3: flatBase = y-tile 原点的输入 flat 位置（三维 RF 起点）——
    // argmax 全局 flat 减去它得 y-tile 本地偏移，Div 分解链以下全部不变
    //（d/h/w 分量各减对应 rfXStart_ ∈ [0, rfX)）。P0-26 纪律：三处同源。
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
                    // b32 域单批 per-lane 操作有效 lane 上限 64（256B 寄存器=64 个 b32 lane；
                    // UnPack(u32<-u16) 只展宽低 64 个 half；UpdateMask<int32_t>(>64)/gather/scatter
                    // 同受此限）。C>64 时反向必须按通道分块，否则 channel>=64 的 grads 静默丢失
                    // （case 27/28 指纹：diff 数=C-64，缺失通道恰为 [64,C)，零 extra）。
                    // 前向 c0 循环已按 64 float lane 分块，故前向 argmax 不受影响。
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

// ==================== 四级 Scatter 策略 ====================
// The unified BackwardCompute above already escalates W concurrency per register;
// the four entry points remain for interface compatibility and forward to it.

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_BIG_KERNEL_H_
