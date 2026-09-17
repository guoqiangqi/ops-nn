/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * @file max_pool3d_grad_ndhwc_impl_scatter.h
 * @brief NDHWC 格式 MaxPool3DGrad 反向 Scatter 实现
 *        四级并发策略: C → WC → HWC → DHWC (参考 avg_pool3_d_grad_ndhwc_kernel.h)
 *        核心差异: max_pool scatter 基于 argmax 单点散射, avg_pool scatter 基于kernel窗口多点散射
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
using MaxPool3DSmallKernelNameSpace::DoSingleNCNdhwcFastDiv;
using MaxPool3DSmallKernelNameSpace::DoMulNCNdhwcFastDiv;
using MaxPool3DSmallKernelNameSpace::GenInitial2DIndicesNdhwc;
using MaxPool3DSmallKernelNameSpace::GenInitial3DIndicesNdhwc;
using MaxPool3DSmallKernelNameSpace::GenInitial4DIndicesNdhwc;
using MaxPool3DSmallKernelNameSpace::DivMagic;
using MaxPool3DSmallKernelNameSpace::PrecomputeDiv;
using computeType = float;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t MERGE_BUF_ALIGN = 32;
constexpr int64_t DOUBLE_HEAD = 2;

// 调试用：任意 dtype 标量值 → int32（bf16 后端不支持标量 float cast，走位图拼接）
template <typename T>
__aicore__ inline int32_t DbgToInt(T v)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        union { T t; uint16_t b; } raw;
        raw.t = v;
        union { uint32_t u; float f; } cvt;
        cvt.u = static_cast<uint32_t>(raw.b) << 16;
        return static_cast<int32_t>(cvt.f);
    } else {
        return static_cast<int32_t>(static_cast<float>(v));
    }
}

// 调试用：任意 dtype 标量值 → float 真实值（bf16 走位图拼接，其余无损提升）
template <typename T>
__aicore__ inline float DbgToFloat(T v)
{
    if constexpr (std::is_same<T, bfloat16_t>::value) {
        union { T t; uint16_t b; } raw;
        raw.t = v;
        union { uint32_t u; float f; } cvt;
        cvt.u = static_cast<uint32_t>(raw.b) << 16;
        return cvt.f;
    } else {
        return static_cast<float>(v);
    }
}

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

    // 四级 Scatter 策略（反向）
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

// 四级 Scatter 级联分发（C → WC → HWC → DHWC，经 IndexConvNdhwcFastDiv / DoSingleNCNdhwcFastDiv / DoMulNCNdhwcFastDiv）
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

    // lane 容量护栏（精度/除零保护，置于启发式条件之前）：
    // 多 lane 分支的 lane 结构为 (空间批, C)，一个向量寄存器仅 64 个 fp32 lane：
    //  - WC   要求 concurrencyCount = 64/C >= 1（即 C <= 64），否则 concurrencyCount=0 除零；
    //  - HWC  另要求 wFullBatchCount*C <= 64（保证 hConcurrentCount >= 1，否则 blockConcurrentCount 除零）；
    //  - DHWC 另要求 hFullBatchCount*wFullBatchCount*C <= 64（保证 dConcurrentCount >= 1，否则 dBlockConcurrentCount 除零）。
    // 不满足时回退到更简单的分支（C 并行对任意 C 安全，WC 对任意 wFullBatchCount 安全）。
    const uint32_t computeSizeFP32 = static_cast<uint32_t>(V_REG_SIZE) / sizeof(float);
    const uint32_t cActualU32 = static_cast<uint32_t>(cOutputActual_);
    const bool fitWC = cActualU32 > 0 && cActualU32 <= computeSizeFP32;
    const bool fitHWC = fitWC && wConcurrentCount * cActualU32 <= computeSizeFP32;
    const bool fitDHWC = fitHWC && hConcurrentCount * wConcurrentCount * cActualU32 <= computeSizeFP32;

    if (wConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) > V_REG_SIZE || !fitWC) {
        SingleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) > V_REG_SIZE || !fitHWC) {
        MultipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * DOUBLE_HEAD * sizeof(INDEX_T) >
               V_REG_SIZE || !fitDHWC) {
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
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(gradOffset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegIndex, static_cast<int32_t>(argmaxOffset), allMaskU32);
                            AscendC::Reg::Arange(cIncReg, static_cast<int32_t>(cOffset));
                            DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                                computeSizeFP32, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                                hUpperReg, wUpperReg);
                        }
                        if (cRemain > 0) {
                            uint32_t cOffset = cRepeatimes * computeSizeFP32;
                            uint32_t gradOffset = dhwGradBase + cOffset;
                            uint32_t argmaxOffset = dhwArgmaxBase + cOffset;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(gradOffset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegIndex, static_cast<int32_t>(argmaxOffset), allMaskU32);
                            AscendC::Reg::Arange(cIncReg, static_cast<int32_t>(cOffset));
                            DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                                cRemain, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                                hUpperReg, wUpperReg);
                        }
                    }
                }
            }
        }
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
    // clamp 到实际范围, 与 BackwardCompute 路径选择保持一致 (参考 avg_pool3_d_grad)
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
    // VEC 域外预算 FastDiv 魔数与步长 (参考 NCDHW impl, VEC 域内禁止除法/64 位运算)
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
                     GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                              wBatchStride, cOutputActual, divC);
                     AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
                     GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                              wBatchStrideA, cOutputActual, divC);
                    AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
                    PoolGradCommon::Gen2DIndexOne(
                        (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne, 1, 1);
                    AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
                    AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
                    AscendC::Reg::RegTensor<int32_t> cIncReg;
                    AscendC::Reg::Arange(cIncReg, 0);
                    AscendC::Reg::MaskReg allMaskU32 =
                        AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; ++wRepeatIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize) *
                                                  cStride + dhGradBase;
                            uint32_t argmaxOff = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize) *
                                                  cActual + dhArgmaxBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask0,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize) *
                                              cStride + dhGradBase;
                        uint32_t argmaxOff = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize) *
                                              cActual + dhArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask1,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                           repeatimes * concurrencyCount * wProBatchSize) *
                                              cStride + dhGradBase;
                        uint32_t argmaxOff = (wBatchIdx + wRemainBatch * wProBatchSize +
                                           repeatimes * concurrencyCount * wProBatchSize) *
                                              cActual + dhArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegIndexOne, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask2,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                            hUpperReg, wUpperReg);
                    }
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
    // clamp 到实际范围, 与 BackwardCompute 路径选择保持一致 (参考 avg_pool3_d_grad)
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
    // VEC 域外预算 FastDiv 魔数与步长 (参考 NCDHW impl, VEC 域内禁止除法/64 位运算)
    DivMagic divC = PrecomputeDiv(static_cast<uint32_t>(cOutputActual));
    DivMagic divWC = PrecomputeDiv(static_cast<uint32_t>(wFullBatchCount * cOutputActual));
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
                GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                         hBatchStride, wBatchStride,
                                         static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
                AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
                GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                         hBatchStrideA, wBatchStrideA,
                                         static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
                AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
                GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                         hBatchStride, cOutputActual, divC);
                AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
                GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                         hBatchStrideA, cOutputActual, divC);
                AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
                GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                         wBatchStride, cOutputActual, divC);
                AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
                GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                         wBatchStrideA, cOutputActual, divC);
                AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
                AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
                AscendC::Reg::RegTensor<int32_t> cIncReg;
                AscendC::Reg::Arange(cIncReg, 0);
                AscendC::Reg::MaskReg allMaskU32 =
                    AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();

                for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; ++hIdx) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                               hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                  cStride + dGradBase;
                            uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                               hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                  cActual + dArgmaxBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                                maskBlock, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wArgmaxActual +
                                               hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                   cStride + dGradBase;
                            uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wArgmaxActual +
                                               hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                                   cActual + dArgmaxBase;
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxOne, static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                                blockOne, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                        }
                    }
                }
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cStride + dGradBase;
                        uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cActual + dArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                            maskRemainBatch, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cStride + dGradBase;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cActual + dArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxOne, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                            remainBatchOne, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cStride + dGradBase;
                        uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                           hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cActual + dArgmaxBase;
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWBatch, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWBatch, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                            maskRemainTail, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cStride + dGradBase;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                           blockConcurrentCount * hConcurrentCount * hProBatchSize *
                                               wArgmaxActual) * cActual + dArgmaxBase;
                        AscendC::Reg::RegTensor<int32_t> initialRegIndexTailOne;
                        PoolGradCommon::Gen2DIndexOne(
                            (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTailOne, 1, 1);
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTailOne, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegIndexTailOne, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoSingleNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex,
                            remainTailOne, magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cIncReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg,
                            hUpperReg, wUpperReg);
                    }
                }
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
    // clamp 到实际范围, 与 BackwardCompute 路径选择保持一致 (参考 avg_pool3_d_grad)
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
    // VEC 域外预算 FastDiv 魔数与步长 (参考 NCDHW impl, VEC 域内禁止除法/64 位运算)
    DivMagic divC = PrecomputeDiv(static_cast<uint32_t>(cOutputActual));
    DivMagic divWC = PrecomputeDiv(static_cast<uint32_t>(wFullBatchCount * cOutputActual));
    DivMagic divHWC = PrecomputeDiv(static_cast<uint32_t>(hFullBatchCount * wFullBatchCount * cOutputActual));
    DivMagic divHC = PrecomputeDiv(static_cast<uint32_t>(hFullBatchCount * cOutputActual));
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
            // ========== D 主块 ==========
            for (uint16_t dIdx = 0; dIdx < dBlockConcurrentCount; ++dIdx) {
                for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; ++dProBatchIdx) {
                    // --- H full ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff), allMaskU32);
                            
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask0,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               hProBatchIdx * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                                  hProBatchIdx * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask1,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                        }
                    }
                    // --- H 余 batch ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx +
                                               (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx +
                                                  (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask2,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                                  (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask3,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                        }
                    }
                    // --- H 余 tail ---
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx +
                                               (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx +
                                                  (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                   hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexHTail, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxHTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask4,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                               (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                               dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                               dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                   dConcurrentCount) * cStride + nGradOffset;
                            uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                                  (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                                   hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                                  dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                                  dIdx * dProBatchSize * hArgmaxActual * wArgmaxActual *
                                                      dConcurrentCount) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                            AscendC::Reg::Adds(parallelRegIndex, initialRegIndexDHTail, static_cast<int32_t>(offset), allMaskU32);
                            AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxDHTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                            DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                                (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                                (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask5,
                                magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                                static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                                baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                                wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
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
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                                  hArgmaxActual * wArgmaxActual) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask6,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              hProBatchIdx * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                                  hArgmaxActual * wArgmaxActual) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask7,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                }
                // --- H 余 batch ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx +
                                              (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                                  hArgmaxActual * wArgmaxActual) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndex, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmax, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask8,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                                  hArgmaxActual * wArgmaxActual) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWTail, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask9,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                }
                // --- H 余 tail ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx +
                                              (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                               hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                                  hArgmaxActual * wArgmaxActual) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexHTail, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxHTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask10,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                               hArgmaxActual * wArgmaxActual) * cStride + nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                               hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              dBlockConcurrentCount * dConcurrentCount * dProBatchSize *
                                                  hArgmaxActual * wArgmaxActual) * cActual + nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexDHTail, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxDHTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask11,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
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
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) * cActual +
                                              nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxOne, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask12,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           hProBatchIdx * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              hProBatchIdx * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) * cActual +
                                              nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTail, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask13,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                }
                // --- H 余 batch ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx +
                                              (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) * cActual +
                                              nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOne, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxOne, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask14,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) * cActual +
                                              nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexTail, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask15,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                }
                // --- H 余 tail ---
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; ++hProBatchIdx) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx +
                                              (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                               hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) * cActual +
                                              nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexWBatch, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegArgmaxWBatch, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask16,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
        }
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; ++wBatchIdx) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                           (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                            hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                           dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                           (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                               dProBatchSize * hArgmaxActual * wArgmaxActual) * cStride +
                                           nGradOffset;
                        uint32_t argmaxOff = (wBatchIdx + wProBatchSize * wFullBatchCount +
                                              (hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                               hFullBatchCount * hProBatchSize) * wArgmaxActual +
                                              dProBatchIdx * hArgmaxActual * wArgmaxActual +
                                              (dRemainBatchCount + dBlockConcurrentCount * dConcurrentCount) *
                                                  dProBatchSize * hArgmaxActual * wArgmaxActual) * cActual +
                                              nArgmaxOffset;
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
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndex,
                                     dBatchStride, hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmax;
            GenInitial4DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmax,
                                     dBatchStrideA, hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), static_cast<int32_t>(hFullBatchCount),
                                     cOutputActual, divHWC, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOne,
                                     hBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxOne;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxOne,
                                     hBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            // DHWC "tail" (single D batch, single W position): 2D index = (H_batch, C)
            AscendC::Reg::RegTensor<int32_t> initialRegIndexTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexTail,
                                     hBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxTail,
                                     hBatchStrideA, cOutputActual, divC);
            // DHWC "one tail" (single D batch, single H batch, single W position): 1D index = arange
            AscendC::Reg::RegTensor<int32_t> initialRegIndexOneTail;
            PoolGradCommon::Gen2DIndexOne(
                (AscendC::Reg::RegTensor<int32_t>&)initialRegIndexOneTail, 1, 1);
            // DHWC "W tail" (multiple D×H batch, single W position): 3D index = (D_batch, H_batch, C)
            // 用于 D 主块的 W tail 段. 注意 NDHWC 的 C 在 lane 内, 不能用 Gen3DIndexOneFast(无 C 维, NCDHW 专用),
            // 参考 avg_pool3_d_grad Gen4DIndexOneForNDHWC 的 lane 布局: lane = D*(hF*C) + H*C + c
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWTail,
                                     dBatchStride, hBatchStride,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWTail,
                                     dBatchStrideA, hBatchStrideA,
                                     static_cast<int32_t>(hFullBatchCount), cOutputActual, divHC, divC);
            // DHWC "H tail W tail" (multiple D batch, single H+W position): 2D index = (D_batch, C)
            // 用于 D 主块的 H tail W tail 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexDHTail,
                                     dhTailStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxDHTail;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxDHTail,
                                     dhTailStrideA, cOutputActual, divC);
            // DHWC "W batch" (single D+H position, multiple W batch): 2D index = (W_batch, C)
            // 用于 D 余 tail 的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexWBatch,
                                     wBatchStride, cOutputActual, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxWBatch;
            GenInitial2DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxWBatch,
                                     wBatchStrideA, cOutputActual, divC);
            // DHWC "H tail" (multiple D×W batch, single H position): 3D index = (D_batch, W_batch, C)
            // 用于 D 主块的 H tail W full 段
            AscendC::Reg::RegTensor<int32_t> initialRegIndexHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegIndexHTail,
                                     dBatchStride, wBatchStride,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> initialRegArgmaxHTail;
            GenInitial3DIndicesNdhwc((AscendC::Reg::RegTensor<int32_t>&)initialRegArgmaxHTail,
                                     dBatchStrideA, wBatchStrideA,
                                     static_cast<int32_t>(wFullBatchCount), cOutputActual, divWC, divC);
            AscendC::Reg::RegTensor<int32_t> parallelRegIndex;
            AscendC::Reg::RegTensor<int32_t> parallelRegArgmax;
            AscendC::Reg::RegTensor<int32_t> cIncReg;
            AscendC::Reg::Arange(cIncReg, 0);
            AscendC::Reg::MaskReg allMaskU32 =
                AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
                        AscendC::Reg::Adds(parallelRegIndex, initialRegIndexOneTail, static_cast<int32_t>(offset), allMaskU32);
                        AscendC::Reg::Adds(parallelRegArgmax, initialRegIndexOneTail, static_cast<int32_t>(argmaxOff), allMaskU32);
                        DoMulNCNdhwcFastDiv<T, INDEX_T, IS_CHECK_RANGE>(
                            (__local_mem__ computeType*)yAddr, (__local_mem__ T*)gradAddr,
                            (__local_mem__ INDEX_T*)argmaxAddr, parallelRegArgmax, parallelRegIndex, mask17,
                            magicHWReg, static_cast<int16_t>(shiftHW), magicWReg,
                            static_cast<int16_t>(shiftW), dhOutputActual, wOutputActual, wOutput, hwOutput, wInput, hwInput,
                            baseOffset, cOutputAligned, cOutputActual, divC, cIncReg, dLowerReg, hLowerReg,
                            wLowerReg, dUpperReg, hUpperReg, wUpperReg);
                    }
                }
            }
        }
    }
}

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_IMPL_SCATTER_H
