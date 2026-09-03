/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * @file max_pool3d_grad_ndhwc_impl_scatter.h
 * @brief NDHWC 格式 MaxPool3DGrad 反向基类（Small/Big Kernel 共同继承）
 *
 * MaxPool3DGradNDHWCBackwardBase（镜像 pool_grad_common max_pool_grad_nchw_backward_base.h 模式）：
 *  - 持有反向专属资源（gradQue_/outputQue_/argmaxBuff_/helpBuf_/gradGm_/yGm_）与正反共享标量
 *  - ScalarCompute 唯一来源：5D tile 分解 + NCDHW 语义 PStart/PEnd 把 y 区间 [x0, x_last]
 *    转换为重算输出区间 [o0, o1)，重算数 N' = o1 - o0（forward gather 与 backward scatter 同口径）
 *  - CopyInGrad 按 [o0, o1) 区间从 GM 读 grad（[n][d'][h'][w'][cAligned] 布局）
 *  - CopyOut 按 y tile 写回 GM；ProcessNoArgmaxBlock：重算区间为空的 tile 清零输出
 *  - Backward / BackwardCompute：反向编排与四级 Scatter 级联分发（VF 实现待接入：
 *    IndexConvNdhwcFastDiv / DoSingleNCNdhwcFastDiv / DoMulNCNdhwcFastDiv，参照 2D base 与文档 §6）
 * 基类不持有 TPipe、不做 InitBuffer，由派生类对基类成员分别初始化。
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H
#define MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../pool_grad_common/arch35/pool3d_grad_struct_common.h"
#include "max_pool3d_grad_small_kernel_scatter.h"

namespace MaxPool3DGradNDHWCNameSpace {

using namespace AscendC;
using namespace Pool3DGradNameSpace;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t MERGE_BUF_ALIGN = 32;
constexpr int64_t DOUBLE_HEAD = 2;
constexpr int32_t HELP_BUFFER = 5120;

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
    __aicore__ inline void BackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                           __ubuf__ INDEX_T* argmaxAddr);

    // 四级 Scatter 策略（反向，VF 实现待接入）
    __aicore__ inline void SingleLineProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                               __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineHwProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                   __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineDhwProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                    __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineProcessVF2(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                  __ubuf__ INDEX_T* argmaxAddr);

    // NCDHW 语义：y 坐标 → 前向输出窗口序号（[o0, o1) 为窗口与 y 区间相交的所有输出）
    __aicore__ inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel,
                                     int64_t dilation, int64_t stride);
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
    bool isPad_ = false;
    int64_t vlT2_ = 0;
    int64_t argmaxBufferSize_ = 0;

    // scatter 并发批量（tiling dProBatchSize 与重算数取小）
    int64_t curDProBatchSize_ = 0;
    int64_t curHProBatchSize_ = 0;
    int64_t curWProBatchSize_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
};

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::ParseTilingData(
    const Pool3DGradNDHWCTilingData& tilingData)
{
    tilingData_ = tilingData;
    cDim_ = tilingData.cDim;
    isPad_ = (tilingData.base.padD != 0 || tilingData.base.padH != 0 || tilingData.base.padW != 0 ||
              tilingData.base.padDBack != 0 || tilingData.base.padHBack != 0 || tilingData.base.padWBack != 0);
    vlT2_ = static_cast<int64_t>(V_REG_SIZE) / sizeof(INDEX_T);
    argmaxBufferSize_ = tilingData.base.argmaxBufferSize;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::PStart(
    int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride)
{
    if (stride == 0) {
        return 0;
    }
    return (index + pad < (kernel - 1) * dilation + 1) ? 0 :
           (index + pad - ((kernel - 1) * dilation + 1)) / stride + 1;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline int64_t MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::PEnd(
    int64_t index, int64_t pad, int64_t stride, int64_t pooledSize)
{
    if (stride == 0) {
        return 0;
    }
    int64_t end = (index + pad) / stride + 1;
    return end < pooledSize ? end : pooledSize;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::ScalarCompute(
    int64_t loopNum)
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
    nOutputActual_ = (nAxisIndex_ == tilingData_.base.highAxisOuter - 1) ?
                     tilingData_.base.highAxisTail : tilingData_.base.highAxisInner;
    cOutputActual_ = (cAxisIndex_ == cOuter - 1) ? tilingData_.cOutputTail : tilingData_.cOutputInner;
    dOutputActual_ = (dAxisIndex_ == dOuter - 1) ? tilingData_.base.dOutputTail : tilingData_.base.dOutputInner;
    hOutputActual_ = (hAxisIndex_ == hOuter - 1) ? tilingData_.base.hOutputTail : tilingData_.base.hOutputInner;
    wOutputActual_ = (wAxisIndex_ == wOuter - 1) ? tilingData_.base.wOutputTail : tilingData_.base.wOutputInner;

    // y 区间 [x0, x_last] → 重算输出区间 [o0, o1)
    dArgmaxActualStart_ = PStart(dAxisIndex_ * tilingData_.base.dOutputInner,
                                 tilingData_.base.padD, tilingData_.base.dKernel,
                                 tilingData_.base.dilationD, tilingData_.base.dStride);
    dArgmaxActualEnd_ = PEnd(dAxisIndex_ * tilingData_.base.dOutputInner + dOutputActual_ - 1,
                             tilingData_.base.padD, tilingData_.base.dStride, tilingData_.base.dArgmax);
    hArgmaxActualStart_ = PStart(hAxisIndex_ * tilingData_.base.hOutputInner,
                                 tilingData_.base.padH, tilingData_.base.hKernel,
                                 tilingData_.base.dilationH, tilingData_.base.hStride);
    hArgmaxActualEnd_ = PEnd(hAxisIndex_ * tilingData_.base.hOutputInner + hOutputActual_ - 1,
                             tilingData_.base.padH, tilingData_.base.hStride, tilingData_.base.hArgmax);
    wArgmaxActualStart_ = PStart(wAxisIndex_ * tilingData_.base.wOutputInner,
                                 tilingData_.base.padW, tilingData_.base.wKernel,
                                 tilingData_.base.dilationW, tilingData_.base.wStride);
    wArgmaxActualEnd_ = PEnd(wAxisIndex_ * tilingData_.base.wOutputInner + wOutputActual_ - 1,
                             tilingData_.base.padW, tilingData_.base.wStride, tilingData_.base.wArgmax);

    // 重算数 N'
    dArgmaxActual_ = dArgmaxActualEnd_ - dArgmaxActualStart_;
    hArgmaxActual_ = hArgmaxActualEnd_ - hArgmaxActualStart_;
    wArgmaxActual_ = wArgmaxActualEnd_ - wArgmaxActualStart_;

    cAxisGradOffset_ = cAxisIndex_ * tilingData_.cOutputInner;
    int64_t blockElems = BLOCK_SIZE / sizeof(T);
    cAligned_ = (cOutputActual_ + blockElems - 1) / blockElems * blockElems;

    curDProBatchSize_ = tilingData_.base.dProBatchSize > dArgmaxActual_ ?
                        dArgmaxActual_ : tilingData_.base.dProBatchSize;
    curHProBatchSize_ = tilingData_.base.hProBatchSize > hArgmaxActual_ ?
                        hArgmaxActual_ : tilingData_.base.hProBatchSize;
    curWProBatchSize_ = tilingData_.base.wProBatchSize > wArgmaxActual_ ?
                        wArgmaxActual_ : tilingData_.base.wProBatchSize;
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
    const int64_t gradBase = nAxisIndex_ * tilingData_.base.highAxisInner *
                                 tilingData_.base.dArgmax * gradStrideD +
                             dArgmaxActualStart_ * gradStrideD +
                             hArgmaxActualStart_ * gradStrideH +
                             wArgmaxActualStart_ * gradStrideW +
                             cAxisGradOffset_;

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
    const int64_t yBase = nAxisIndex_ * tilingData_.base.highAxisInner *
                              tilingData_.base.dOutput * yStrideD +
                          dAxisIndex_ * tilingData_.base.dOutputInner * yStrideD +
                          hAxisIndex_ * tilingData_.base.hOutputInner * yStrideH +
                          wAxisIndex_ * tilingData_.base.wOutputInner * yStrideW +
                          cAxisGradOffset_;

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
    uint32_t calcCount = static_cast<uint32_t>(nOutputActual_ * dOutputActual_ * hOutputActual_ *
                                               wOutputActual_ * cAligned_);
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
    uint32_t calcCount = static_cast<uint32_t>(nOutputActual_ * dOutputActual_ * hOutputActual_ *
                                               wOutputActual_ * cAligned_);
    LocalTensor<float> yLocal = outputQue_.AllocTensor<float>();
    Duplicate(yLocal, 0.f, calcCount);
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();
    LocalTensor<INDEX_T> argmaxLocal = argmaxBuff_.Get<INDEX_T>();

    BackwardCompute((__ubuf__ float*)yLocal.GetPhyAddr(),
                    (__ubuf__ T*)gradLocal.GetPhyAddr(),
                    (__ubuf__ INDEX_T*)argmaxLocal.GetPhyAddr());

    if constexpr (std::negation<std::is_same<T, float>>::value) {
        Cast(yLocal.ReinterpretCast<T>(), yLocal, RoundMode::CAST_RINT, calcCount);
    }
    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

// ==================== BackwardCompute ====================

// 四级 Scatter 级联分发（VF 实现待接入：IndexConvNdhwcFastDiv / DoSingleNCNdhwcFastDiv / DoMulNCNdhwcFastDiv）
template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::BackwardCompute(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    uint32_t wConcurrentCount = curWProBatchSize_ > 0 ?
                                static_cast<uint32_t>(wArgmaxActual_ / curWProBatchSize_) : 0;
    uint32_t hConcurrentCount = curHProBatchSize_ > 0 ?
                                static_cast<uint32_t>(hArgmaxActual_ / curHProBatchSize_) : 0;
    uint32_t dConcurrentCount = curDProBatchSize_ > 0 ?
                                static_cast<uint32_t>(dArgmaxActual_ / curDProBatchSize_) : 0;

    if (wConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) > V_REG_SIZE) {
        SingleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) > V_REG_SIZE) {
        MultipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) >
               V_REG_SIZE) {
        MultipleLineDhwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        MultipleLineProcessVF2(yAddr, gradAddr, argmaxAddr);
    }
}

// ==================== 四级 Scatter 策略 ====================

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::SingleLineProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // TODO: W 维度大，逐行处理
    // 三层循环：highIdx, dIdx, hIdx；内层 wRepeatIdx, wBatchIdx
    // 调用 DoSingleNCNdhwcFastDiv 或 DoMulNCNdhwcFastDiv
    (void)yAddr; (void)gradAddr; (void)argmaxAddr;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineHwProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // TODO: H×W 适中，多行并行
    // 两层循环：highIdx, dIdx；内层 hProBatchIdx, wBatchIdx（并发处理多行）
    // 调用 DoSingleNCNdhwcFastDiv 或 DoMulNCNdhwcFastDiv
    (void)yAddr; (void)gradAddr; (void)argmaxAddr;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineDhwProcessVF(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // TODO: D×H×W 适中，多深度并行
    // 单层循环：highIdx；内层 dProBatchIdx, hProBatchIdx, wBatchIdx（并发处理多个深度）
    // 调用 DoSingleNCNdhwcFastDiv 或 DoMulNCNdhwcFastDiv
    (void)yAddr; (void)gradAddr; (void)argmaxAddr;
}

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>::MultipleLineProcessVF2(
    __ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr)
{
    // TODO: N×D×H×W 全部适中，无外层循环，直接并发处理所有维度
    // 调用 DoMulNCNdhwcFastDiv（多 NC 并发）
    (void)yAddr; (void)gradAddr; (void)argmaxAddr;
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H
