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
 * \file max_pool3d_grad_ndhwc_small_kernel.h
 * \brief NDHWC Small Kernel 类声明（正向 Gather/BigC 路径，反向 Scatter 复用 BackwardBase）
 *
 *  UB 布局（per-W cAligned）: [n][d][h][w][cAligned]
 *  argmax 布局（dense）:      [n][d'][h'][w'][C]（d'/h'/w' 为重算数，见 backward base）
 *  窗口偏移只用 UB 尺寸×dilation；pooling stride 烘在 gather 索引与 argmax 坐标生成里
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H
#define MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
// 联调合一版: BackwardBase 由 ndhwc_big_kernel.h(本 TU 先包含)提供,
// BackwardBase 定义于 ndhwc_big_kernel.h（联调合一版, 须先于本文件包含）

namespace MaxPool3DGradNDHWCNameSpace {

using namespace AscendC;
using namespace Pool3DGradNameSpace;

// Gather 模式常量
constexpr int64_t GATHER_SINGLE_ROW = 0;
constexpr int64_t GATHER_MULTI_ROW = 1;
constexpr int64_t GATHER_MULTI_PLANE = 2;
constexpr int64_t GATHER_MULTI_BATCH = 3;

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCSmallKernel : public MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE> {
    using Base = MaxPool3DGradNDHWCBackwardBase<T, INDEX_T, IS_CHECK_RANGE>;

public:
    __aicore__ inline MaxPool3DGradNDHWCSmallKernel() {}

    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y,
                                const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

    // 引入基类 protected 成员（dependent base 需显式引入后方可无限定访问）
    using Base::argmaxBuff_;
    using Base::argmaxBufferSize_;
    using Base::BLOCK_SIZE;
    using Base::blockIdx_;
    using Base::cAligned_;
    using Base::cAxisGradOffset_;
    using Base::cAxisIndex_;
    using Base::cDim_;
    using Base::cOutputActual_;
    using Base::curCoreProcessNum_;
    using Base::dArgmaxActual_;
    using Base::dArgmaxActualEnd_;
    using Base::dArgmaxActualStart_;
    using Base::dAxisIndex_;
    using Base::dOutputActual_;
    using Base::gradGm_;
    using Base::gradQue_;
    using Base::hArgmaxActual_;
    using Base::hArgmaxActualEnd_;
    using Base::hArgmaxActualStart_;
    using Base::hAxisIndex_;
    using Base::helpBuf_;
    using Base::hOutputActual_;
    using Base::isPad_;
    using Base::nAxisIndex_;
    using Base::nOutputActual_;
    using Base::outputQue_;
    using Base::tilingData_;
    using Base::V_REG_SIZE;
    using Base::vlT2_;
    using Base::wArgmaxActual_;
    using Base::wArgmaxActualEnd_;
    using Base::wArgmaxActualStart_;
    using Base::wAxisIndex_;
    using Base::wOutputActual_;
    using Base::yGm_;

private:
    // 正向阶段方法
    __aicore__ inline void ForwardScalarCompute();
    __aicore__ inline void ForwardCopyIn();
    __aicore__ inline void Forward();
    __aicore__ inline void ForwardComputeTile();

    // 大C LoadAlign 路径（参照 MaxPoolSingleChannel + 2D BigC argmax）
    __simd_callee__ inline void MaxPoolSingleChannelWithArgmax(
        __ubuf__ INDEX_T* argmaxAddr, __ubuf__ T* srcAddr, uint16_t kD, uint16_t kH, uint16_t kW, uint32_t depStride,
        uint32_t rowStride, uint32_t colStride, uint16_t repeatElms, int32_t curOutD, int32_t curOutH, int32_t curOutW,
        int32_t hInput, int32_t wInput, uint32_t dDilation, uint32_t hDilation, uint32_t wDilation);
    // 大C 单输出位置：C 按 vl 分块（cLoop + tail 无条件执行）
    __simd_vf__ inline void ProcessBigCPosition(__ubuf__ INDEX_T* argmaxAddr, __ubuf__ T* srcAddr, uint16_t cLoop,
                                                uint16_t tailNum, uint16_t vl, uint16_t dKernel, uint16_t hKernel,
                                                uint16_t wKernel, uint32_t depStride, uint32_t rowStride,
                                                uint32_t colStride, int32_t curOutD, int32_t curOutH, int32_t curOutW,
                                                int32_t hInput, int32_t wInput, uint32_t dDilation, uint32_t hDilation,
                                                uint32_t wDilation);
    __aicore__ inline void BigCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeWCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeDHWCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);

    // 反向直接复用 BackwardBase（CopyInGrad/Backward/CopyOut），无小 kernel 特有反向
    // 四级 Gather 策略（正向）
    __aicore__ inline void SingleRowGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, int64_t nIdx, int64_t dIdx,
                                           int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiRowGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, int64_t nIdx, int64_t dIdx,
                                          int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiDepGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, int64_t nIdx, int64_t dIdx,
                                          int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiNcGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, int64_t nIdx, int64_t dIdx,
                                         int64_t hIdx, int64_t wIdx);

    // SIMD VF 核心向量计算（窗口偏移只用 UB 尺寸×dilation，pooling stride 烘在基础索引里）
    // colStride = cAligned, rowStride = wPad*cAligned, depStride = hPad*wPad*cAligned
    // wBaseStep = sW*cAligned, hBaseStep = sH*wPad*cAligned, dBaseStep = sD*hPad*wPad*cAligned,
    // ncBaseStep = dPad*hPad*wPad*cAligned
    __simd_vf__ inline void ProcessWNDHWC(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, uint16_t repeatElem,
                                          uint16_t cChunk, uint16_t dKernel, uint16_t hKernel, uint16_t wKernel,
                                          uint32_t colStride, uint32_t rowStride, uint32_t depStride,
                                          uint32_t wBaseStep, int32_t dOrigin, int32_t hOrigin, int32_t wOrigin,
                                          int32_t sW, int32_t hInput, int32_t wInput, uint32_t dDilation,
                                          uint32_t hDilation, uint32_t wDilation, uint32_t isPad);

    __simd_vf__ inline void ProcessWNDHWC2D(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, uint16_t repeatElem,
                                            uint16_t cChunk, uint16_t wOut, uint16_t dKernel, uint16_t hKernel,
                                            uint16_t wKernel, uint32_t colStride, uint32_t rowStride,
                                            uint32_t depStride, uint32_t wBaseStep, uint32_t hBaseStep, int32_t dOrigin,
                                            int32_t hOrigin, int32_t wOrigin, int32_t sW, int32_t sH, int32_t hInput,
                                            int32_t wInput, uint32_t dDilation, uint32_t hDilation, uint32_t wDilation,
                                            uint32_t isPad);

    __simd_vf__ inline void ProcessWNDHWC3D(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, uint16_t repeatElem,
                                            uint16_t cChunk, uint16_t wOut, uint16_t hOut, uint16_t dKernel,
                                            uint16_t hKernel, uint16_t wKernel, uint32_t colStride, uint32_t rowStride,
                                            uint32_t depStride, uint32_t wBaseStep, uint32_t hBaseStep,
                                            uint32_t dBaseStep, int32_t dOrigin, int32_t hOrigin, int32_t wOrigin,
                                            int32_t sD, int32_t sW, int32_t sH, int32_t hInput, int32_t wInput,
                                            uint32_t dDilation, uint32_t hDilation, uint32_t wDilation, uint32_t isPad);

    __simd_vf__ inline void ProcessWNDHWC4D(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr, uint16_t repeatElem,
                                            uint16_t cChunk, uint16_t wOut, uint16_t hOut, uint16_t dOut,
                                            uint16_t dKernel, uint16_t hKernel, uint16_t wKernel, uint32_t colStride,
                                            uint32_t rowStride, uint32_t depStride, uint32_t wBaseStep,
                                            uint32_t hBaseStep, uint32_t dBaseStep, uint32_t ncBaseStep,
                                            int32_t dOrigin, int32_t hOrigin, int32_t wOrigin, int32_t sD, int32_t sW,
                                            int32_t sH, int32_t hInput, int32_t wInput, uint32_t dDilation,
                                            uint32_t hDilation, uint32_t wDilation, uint32_t isPad);

    __simd_callee__ inline void ProcessWNDHWCKernel(
        __ubuf__ T* xAddr, int32_t hOffset, uint32_t colStride, uint32_t rowStride, uint32_t depStride,
        Reg::RegTensor<int32_t>& indexReg, uint16_t dKernel, uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem,
        Reg::RegTensor<INDEX_T>& argmaxDStart, Reg::RegTensor<INDEX_T>& argmaxHStart,
        Reg::RegTensor<INDEX_T>& argmaxWStart, Reg::RegTensor<INDEX_T>& argmaxDRes, Reg::RegTensor<INDEX_T>& argmaxHRes,
        Reg::RegTensor<INDEX_T>& argmaxWRes, uint32_t dDilation, uint32_t hDilation, uint32_t wDilation);

    __simd_callee__ inline void ComposeAndStoreArgmax(Reg::RegTensor<INDEX_T>& argmaxDRes,
                                                      Reg::RegTensor<INDEX_T>& argmaxHRes,
                                                      Reg::RegTensor<INDEX_T>& argmaxWRes, __ubuf__ INDEX_T* argmaxAddr,
                                                      uint16_t repeatElem, int32_t hInput, int32_t wInput,
                                                      uint32_t isPad);

    // pad 物化：-inf 填充 + 有效区行拷贝进 padded calc buffer
    __simd_vf__ inline void DupCalcNegInfVf(__ubuf__ T* calcAddr, uint64_t totalElems, uint32_t vl);
    __simd_vf__ inline void CopyValidToCalcVf(__ubuf__ T* calcAddr, __ubuf__ T* srcAddr, uint32_t nActual,
                                              uint32_t dNoPad, uint32_t hNoPad, uint32_t wNoPadRowElems, uint32_t dPad,
                                              uint32_t hPad, uint32_t wPadRowElems, uint32_t leftElems, uint32_t front,
                                              uint32_t top, uint32_t vl);

    // Pipe
    TPipe pipe_;

    // Global tensors（正向）
    GlobalTensor<T> xGm_;

    // Forward/Backward stage queues (从 TBufPool 分配)
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    // pad 物化缓冲：padded tile（-inf 填充 + 有效区行拷贝），仅 isPad_ 时分配
    TBuf<TPosition::VECCALC> inputCalcBuff_;

    // TBufPool alias: forward/backward 分时复用同一块 UB
    TBufPool<TPosition::VECCALC> forwardBufPool_;
    TBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;

    // 大 kernel 专属
    bool isBigC_ = false;

    // Forward stage buffer pointer (allocated from forwardBufPool_)
    __ubuf__ T* xForwardAddr_ = nullptr;

    // Input strides in elements (NDHWC: includes C)
    int64_t inputStrideW_ = 0; // = C
    int64_t inputStrideH_ = 0; // = wInput * C
    int64_t inputStrideD_ = 0; // = hInput * wInput * C

    // 正向阶段偏移
    int64_t forwardInputOffset_ = 0;

    // Gather/BigC 公共步长（UB 内，ForwardScalarCompute 缓存）
    uint32_t ncBaseStep_ = 0; // = dPad * hPad * wPad * cAligned
    uint32_t dBaseStep_ = 0;  // = sD * hPad * wPad * cAligned
    uint32_t hBaseStep_ = 0;  // = sH * wPad * cAligned

    // Input padded sizes（期望/unclamped extent，锚点 = o0*s - pad）
    int64_t dInputActualPad_ = 0;
    int64_t hInputActualPad_ = 0;
    int64_t wInputActualPad_ = 0;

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
};

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H
