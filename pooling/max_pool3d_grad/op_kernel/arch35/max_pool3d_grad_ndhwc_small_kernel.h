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
 * \brief NDHWC Small Kernel 类声明
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H
#define MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H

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
constexpr int64_t DOUBLE_HEAD = 2;
constexpr int32_t HELP_BUFFER = 5120;

template <typename T, typename INDEX_T, const uint32_t IS_CHECK_RANGE>
class MaxPool3DGradNDHWCSmallKernel {
public:
    __aicore__ inline MaxPool3DGradNDHWCSmallKernel() {}
    
    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grad, GM_ADDR y, 
                                 const Pool3DGradNDHWCTilingData& tilingData);
    __aicore__ inline void Process();

private:
    // 正向阶段方法
    __aicore__ inline void ForwardScalarCompute();
    __aicore__ inline void ForwardCopyIn();
    __aicore__ inline void Forward();
    __aicore__ inline void ForwardComputeTile();
    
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
    
    // 3 套正向 compute 路径
    __aicore__ inline void BigCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeWCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeDHWCCompute(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr);
    
    // 反向阶段方法
    __aicore__ inline void Backward();
    __aicore__ inline void BackwardScatter();
    __aicore__ inline void CopyInGrad();
    __aicore__ inline void BackwardCompute();
    __aicore__ inline void CopyOut();
    
    // 3 套反向 scatter 路径
    __aicore__ inline void BigCBackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeWCBackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MergeDHWCBackwardCompute(__ubuf__ float* yAddr, __ubuf__ T* gradAddr, __ubuf__ INDEX_T* argmaxAddr);
    
    // 四级 Gather 策略（正向）
    __aicore__ inline void SingleRowGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                            int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiRowGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                           int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiDepGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                           int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    __aicore__ inline void MultiNcGather(__ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
                                          int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx);
    
    // SIMD VF 核心向量计算（窗口偏移只用 UB 尺寸×dilation，pooling stride 烘在基础索引里）
    // colStride = cAligned, rowStride = wPad*cAligned, depStride = hPad*wPad*cAligned
    // wBaseStep = sW*cAligned, hBaseStep = sH*rowStride, dBaseStep = sD*depStride, ncBaseStep = dPad*depStride
    __simd_vf__ inline void ProcessWNDHWC(
        __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
        uint16_t repeatElem, uint16_t cChunk, uint16_t dKernel, uint16_t hKernel, uint16_t wKernel,
        uint32_t colStride, uint32_t rowStride, uint32_t depStride, uint32_t wBaseStep,
        int32_t dOrigin, int32_t hOrigin, int32_t wOrigin, int32_t sW,
        int32_t hInput, int32_t wInput,
        uint32_t dDilation, uint32_t hDilation, uint32_t wDilation, uint32_t isPad);

    __simd_vf__ inline void ProcessWNDHWC2D(
        __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
        uint16_t repeatElem, uint16_t cChunk, uint16_t wOut,
        uint16_t dKernel, uint16_t hKernel, uint16_t wKernel,
        uint32_t colStride, uint32_t rowStride, uint32_t depStride,
        uint32_t wBaseStep, uint32_t hBaseStep,
        int32_t dOrigin, int32_t hOrigin, int32_t wOrigin, int32_t sW, int32_t sH,
        int32_t hInput, int32_t wInput,
        uint32_t dDilation, uint32_t hDilation, uint32_t wDilation, uint32_t isPad);

    __simd_vf__ inline void ProcessWNDHWC3D(
        __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
        uint16_t repeatElem, uint16_t cChunk, uint16_t wOut, uint16_t hOut,
        uint16_t dKernel, uint16_t hKernel, uint16_t wKernel,
        uint32_t colStride, uint32_t rowStride, uint32_t depStride,
        uint32_t wBaseStep, uint32_t hBaseStep, uint32_t dBaseStep,
        int32_t dOrigin, int32_t hOrigin, int32_t wOrigin, int32_t sD, int32_t sW, int32_t sH,
        int32_t hInput, int32_t wInput,
        uint32_t dDilation, uint32_t hDilation, uint32_t wDilation, uint32_t isPad);

    __simd_vf__ inline void ProcessWNDHWC4D(
        __ubuf__ T* xAddr, __ubuf__ INDEX_T* argmaxAddr,
        uint16_t repeatElem, uint16_t cChunk, uint16_t wOut, uint16_t hOut, uint16_t dOut,
        uint16_t dKernel, uint16_t hKernel, uint16_t wKernel,
        uint32_t colStride, uint32_t rowStride, uint32_t depStride,
        uint32_t wBaseStep, uint32_t hBaseStep, uint32_t dBaseStep, uint32_t ncBaseStep,
        int32_t dOrigin, int32_t hOrigin, int32_t wOrigin, int32_t sD, int32_t sW, int32_t sH,
        int32_t hInput, int32_t wInput,
        uint32_t dDilation, uint32_t hDilation, uint32_t wDilation, uint32_t isPad);

    __simd_callee__ inline void ProcessWNDHWCKernel(
        __ubuf__ T* xAddr, int32_t hOffset,
        uint32_t colStride, uint32_t rowStride, uint32_t depStride,
        Reg::RegTensor<int32_t>& indexReg,
        uint16_t dKernel, uint16_t hKernel, uint16_t wKernel,
        uint16_t repeatElem,
        Reg::RegTensor<INDEX_T>& argmaxDStart, Reg::RegTensor<INDEX_T>& argmaxHStart,
        Reg::RegTensor<INDEX_T>& argmaxWStart,
        Reg::RegTensor<INDEX_T>& argmaxDRes, Reg::RegTensor<INDEX_T>& argmaxHRes,
        Reg::RegTensor<INDEX_T>& argmaxWRes,
        uint32_t dDilation, uint32_t hDilation, uint32_t wDilation);

    __simd_callee__ inline void ComposeAndStoreArgmax(
        Reg::RegTensor<INDEX_T>& argmaxDRes, Reg::RegTensor<INDEX_T>& argmaxHRes,
        Reg::RegTensor<INDEX_T>& argmaxWRes,
        __ubuf__ INDEX_T* argmaxAddr, uint16_t repeatElem,
        int32_t hInput, int32_t wInput, uint32_t isPad);

    // 大C LoadAlign 核心（参照 MaxPoolSingleChannel + 2D BigC argmax）
    __simd_callee__ inline void MaxPoolSingleChannelWithArgmax(
        __ubuf__ INDEX_T* argmaxAddr, __ubuf__ T* srcAddr,
        uint16_t kD, uint16_t kH, uint16_t kW,
        uint32_t depStride, uint32_t rowStride, uint32_t colStride,
        uint16_t repeatElms,
        int32_t curOutD, int32_t curOutH, int32_t curOutW,
        int32_t hInput, int32_t wInput,
        uint32_t dDilation, uint32_t hDilation, uint32_t wDilation);

    // 大C 单输出位置：C 按 vl 分块（cLoop + tail 无条件执行）
    __simd_vf__ inline void ProcessBigCPosition(
        __ubuf__ INDEX_T* argmaxAddr, __ubuf__ T* srcAddr,
        uint16_t cLoop, uint16_t tailNum, uint16_t vl,
        uint16_t dKernel, uint16_t hKernel, uint16_t wKernel,
        uint32_t depStride, uint32_t rowStride, uint32_t colStride,
        int32_t curOutD, int32_t curOutH, int32_t curOutW,
        int32_t hInput, int32_t wInput,
        uint32_t dDilation, uint32_t hDilation, uint32_t wDilation);
    
    // 四级 Scatter 策略（反向）
    __aicore__ inline void SingleLineProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineHwProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                    __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineDhwProcessVF(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                     __ubuf__ INDEX_T* argmaxAddr);
    __aicore__ inline void MultipleLineProcessVF2(__ubuf__ float* yAddr, __ubuf__ T* gradAddr,
                                                   __ubuf__ INDEX_T* argmaxAddr);
    
    // 辅助方法
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel, 
                                      int64_t dilation, int64_t stride);
    __aicore__ inline int64_t PEnd(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize);

    // 调试打印（开关见 max_pool3d_grad_ndhwc_impl_debug.h）
    __aicore__ inline void DebugPrintScalar(int64_t loopNum);
    __aicore__ inline void DebugPrintArgmax(int64_t loopNum);

    // pad 物化：-inf 填充 + 有效区行拷贝进 padded calc buffer
    __simd_vf__ inline void DupCalcNegInfVf(__ubuf__ T* calcAddr, uint64_t totalElems, uint32_t vl);
    __simd_vf__ inline void CopyValidToCalcVf(
        __ubuf__ T* calcAddr, __ubuf__ T* srcAddr,
        uint32_t nActual, uint32_t dNoPad, uint32_t hNoPad, uint32_t wNoPadRowElems,
        uint32_t dPad, uint32_t hPad, uint32_t wPadRowElems,
        uint32_t leftElems, uint32_t front, uint32_t top, uint32_t vl);

    // Tiling 数据
    Pool3DGradNDHWCTilingData tilingData_;
    
    // Pipe
    TPipe pipe_;
    
    // Global tensors
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<INDEX_T> argmaxGm_;
    
    // 持久化 buffer（跨 forward/backward）
    TBuf<QuePosition::VECCALC> argmaxBuff_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    // 大 kernel MERGE 缓冲：per-c 跨块最大值（T 域），仅 isBigKernel_ 时分配
    TBuf<TPosition::VECCALC> maxValBuf_;
    // pad 物化缓冲：padded tile（-inf 填充 + 有效区行拷贝），仅 isPad_ 时分配
    TBuf<TPosition::VECCALC> inputCalcBuff_;
    
    // TBufPool alias: forward/backward 分时复用同一块 UB
    TBufPool<TPosition::VECCALC> forwardBufPool_;
    TBufPool<TPosition::VECCALC> backwardBufPool_;
    int64_t totalStageBufferSize_ = 0;
    
    // Forward/Backward stage queues (从 TBufPool 分配)
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    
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
    
    // 大 kernel 专属
    int64_t isBigKernel_ = 0;
    bool isBigC_ = false;

    // Gather/BigC 公共步长（UB 内，ForwardScalarCompute 缓存）
    uint32_t ncBaseStep_ = 0;   // = dPad * hPad * wPad * cAligned
    uint32_t dBaseStep_ = 0;    // = sD * hPad * wPad * cAligned
    uint32_t hBaseStep_ = 0;    // = sH * wPad * cAligned
    int64_t maxCount_ = 0;
    
    // 正向阶段偏移
    int64_t forwardInputOffset_ = 0;
    
    // 输入 pad 大小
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
    int64_t argmaxBufferSize_ = 0;
    
    // Forward stage buffer pointer (allocated from forwardBufPool_)
    __ubuf__ T* xForwardAddr_ = nullptr;
    
    // Input strides in elements (NDHWC: includes C)
    int64_t inputStrideW_ = 0;   // = C
    int64_t inputStrideH_ = 0;   // = wInput * C
    int64_t inputStrideD_ = 0;   // = hInput * wInput * C
    
    // Input padded sizes (for gather index and argmax)
    int64_t dInputActualPad_ = 0;
    int64_t hInputActualPad_ = 0;
    int64_t wInputActualPad_ = 0;
    int64_t cAligned_ = 0;       // CeilAlign(C, ubBlockSize/sizeof(T))
    
    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
};

} // namespace MaxPool3DGradNDHWCNameSpace

#endif // MAX_POOL3D_GRAD_NDHWC_SMALL_KERNEL_H
