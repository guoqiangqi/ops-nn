/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel.h
 * \brief AdaptiveAvgPool3dGrad NCDHW small-kernel template
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_

#include <type_traits>

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp {
using namespace AscendC;
using namespace ops;

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t TRANS_LEN_B32 = 8;
using computeType = float;

__aicore__ inline int64_t GetStartIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{
    return (oIndex * iLen) / oLen;
}

__aicore__ inline int64_t GetEndIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{
    return ((oIndex + 1) * iLen + oLen - 1) / oLen;
}

struct SmallKernelBlockParam {
    int64_t highAxisIdx = 0;
    int64_t dOutputIdx = 0;
    int64_t hOutputIdx = 0;
    int64_t wOutputIdx = 0;

    int64_t highAxisNum = 1;
    int64_t dOutputNum = 1;
    int64_t hOutputNum = 1;
    int64_t wOutputNum = 1;

    int64_t dOutputStart = 0;
    int64_t hOutputStart = 0;
    int64_t wOutputStart = 0;

    int64_t dGradStart = 0;
    int64_t hGradStart = 0;
    int64_t wGradStart = 0;

    int64_t dGradLen = 1;
    int64_t hGradLen = 1;
    int64_t wGradLen = 1;

    int64_t gradOffset = 0;
    int64_t outOffset = 0;
};

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel {
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() {}

    __aicore__ inline void Init(
        GM_ADDR y_grad,
        GM_ADDR x_grad,
        TPipe& pipeIn,
        const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void CalcBlockParam(int64_t curLoopIdx, SmallKernelBlockParam& blockPara);

    __aicore__ inline void CopyInput(
        uint32_t highAxisNum,
        uint32_t dGradLen,
        uint32_t hGradLen,
        uint32_t wGradLen,
        int64_t gradOffset);

    template <typename I>
    __aicore__ inline void TransposeB32(
        LocalTensor<I> dstLocal,
        LocalTensor<I> srcLocal,
        uint32_t rowNum,
        uint32_t colNum);

    __aicore__ inline void TransInput(
        uint32_t highAxisNum,
        uint32_t dGradLen,
        uint32_t hGradLen,
        uint32_t wGradLen);

    __aicore__ inline void ScaleInput(
        int64_t dGradStart,
        int64_t hGradStart,
        int64_t wGradStart,
        uint32_t dGradLen,
        uint32_t hGradLen,
        uint32_t wGradLen);

    __aicore__ inline void VfReduceSum(
        LocalTensor<float> inputLocal,
        LocalTensor<float> outLocal,
        uint16_t repeatTimes,
        uint16_t kernelSize,
        uint16_t srcStride);

    __aicore__ inline void VfReduceSumOnW(
        LocalTensor<float> inputLocal,
        LocalTensor<float> outLocal,
        uint16_t dGradLen,
        uint16_t hGradLen,
        uint16_t kernelSize,
        uint16_t srcStride);

    __aicore__ inline void SumOnW(
        uint32_t dGradLen,
        uint32_t hGradLen,
        uint32_t wGradLen,
        int64_t wOutputStart,
        uint32_t wOutputNum,
        int64_t wGradStart);

    __aicore__ inline void SumOnH(
        uint32_t dGradLen,
        uint32_t hGradLen,
        uint32_t wOutputNum,
        int64_t hOutputStart,
        uint32_t hOutputNum,
        int64_t hGradStart);

    __aicore__ inline void SumOnD(
        uint32_t dGradLen,
        uint32_t hOutputNum,
        uint32_t wOutputNum,
        int64_t dOutputStart,
        uint32_t dOutputNum,
        int64_t dGradStart);

    __aicore__ inline void TransOut(
        int64_t dOutputNum,
        int64_t hOutputNum,
        int64_t wOutputNum);

    __aicore__ inline void CopyOut(
        int64_t highAxisNum,
        int64_t dOutputNum,
        int64_t hOutputNum,
        int64_t wOutputNum,
        int64_t outOffset);

    __aicore__ inline void Process();

private:
    TPipe pipe_;

    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;

    // float temp buffers
    TBuf<> tempBuf0_;
    TBuf<> tempBuf1_;
    TBuf<> tempBuf2_;

    GlobalTensor<T> gradYGm_;
    GlobalTensor<T> gradXGm_;

    uint32_t blockIdx_ = 0;

    // y_grad spatial
    int64_t dInput_ = 1;
    int64_t hInput_ = 1;
    int64_t wInput_ = 1;

    // x_grad spatial
    int64_t dOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;

    int64_t dOutputInner_ = 1;
    int64_t dOutputTail_ = 1;
    int64_t dOutputOuter_ = 1;

    int64_t hOutputInner_ = 1;
    int64_t hOutputTail_ = 1;
    int64_t hOutputOuter_ = 1;

    int64_t wOutputInner_ = 1;
    int64_t wOutputTail_ = 1;
    int64_t wOutputOuter_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;
    int64_t curCoreProcessNum_ = 1;

    int64_t outputBufferSize_ = 1;   // bytes
    int64_t gradBufferSize_ = 1;     // bytes
    int64_t avgValueBufferSize_ = 1; // bytes, one float temp buffer size

    int64_t gradPlaneSize_ = 1;
    int64_t outPlaneSize_ = 1;
    int64_t inHW_ = 1;
    int64_t outHW_ = 1;

    uint32_t vRegSize_ = 256;
    uint32_t ubBlockSize_ = 32;
    uint32_t vlNum_ = 64;

    uint32_t ubAlignNumT_ = 1;
    uint32_t ubAlignNumF_ = 8;

    SmallKernelBlockParam blockPara_;
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
    const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    dInput_ = tilingData.dInput;
    hInput_ = tilingData.hInput;
    wInput_ = tilingData.wInput;

    dOutput_ = tilingData.dOutput;
    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;

    highAxisInner_ = tilingData.highAxisInner;
    highAxisTail_ = tilingData.highAxisTail;
    highAxisOuter_ = tilingData.highAxisOuter;

    dOutputInner_ = tilingData.dOutputInner;
    dOutputTail_ = tilingData.dOutputTail;
    dOutputOuter_ = tilingData.dOutputOuter;

    hOutputInner_ = tilingData.hOutputInner;
    hOutputTail_ = tilingData.hOutputTail;
    hOutputOuter_ = tilingData.hOutputOuter;

    wOutputInner_ = tilingData.wOutputInner;
    wOutputTail_ = tilingData.wOutputTail;
    wOutputOuter_ = tilingData.wOutputOuter;

    normalCoreProcessNum_ = tilingData.normalCoreProcessNum;
    tailCoreProcessNum_ = tilingData.tailCoreProcessNum;
    usedCoreNum_ = tilingData.usedCoreNum;

    outputBufferSize_ = tilingData.outputBufferSize;
    gradBufferSize_ = tilingData.gradBufferSize;
    avgValueBufferSize_ = tilingData.avgValueBufferSize;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(
    GM_ADDR y_grad,
    GM_ADDR x_grad,
    TPipe& pipeIn,
    const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= static_cast<uint32_t>(usedCoreNum_)) {
        return;
    }

    gradPlaneSize_ = dInput_ * hInput_ * wInput_;
    outPlaneSize_ = dOutput_ * hOutput_ * wOutput_;
    inHW_ = hInput_ * wInput_;
    outHW_ = hOutput_ * wOutput_;

    vRegSize_ = platform::GetVRegSize();
    ubBlockSize_ = platform::GetUbBlockSize();
    vlNum_ = vRegSize_ / sizeof(computeType);

    ubAlignNumT_ = ubBlockSize_ / sizeof(T);
    ubAlignNumF_ = ubBlockSize_ / sizeof(computeType);

    curCoreProcessNum_ =
        (blockIdx_ + 1 == static_cast<uint32_t>(usedCoreNum_)) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradYGm_.SetGlobalBuffer((__gm__ T*)y_grad);
    gradXGm_.SetGlobalBuffer((__gm__ T*)x_grad);

    pipe_ = pipeIn;
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(tempBuf0_, avgValueBufferSize_);
    pipe_.InitBuffer(tempBuf1_, avgValueBufferSize_);
    pipe_.InitBuffer(tempBuf2_, avgValueBufferSize_);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CalcBlockParam(
    int64_t curLoopIdx, SmallKernelBlockParam& blockPara)
{
    int64_t dhwOuter = dOutputOuter_ * hOutputOuter_ * wOutputOuter_;
    int64_t hwOuter = hOutputOuter_ * wOutputOuter_;

    int64_t curBlockIdx = static_cast<int64_t>(blockIdx_) * normalCoreProcessNum_ + curLoopIdx;

    blockPara.highAxisIdx = curBlockIdx / dhwOuter;
    blockPara.highAxisNum =
        (blockPara.highAxisIdx == (highAxisOuter_ - 1)) ? highAxisTail_ : highAxisInner_;

    int64_t blockIdxOnNc = curBlockIdx % dhwOuter;

    blockPara.dOutputIdx = blockIdxOnNc / hwOuter;
    blockPara.dOutputNum =
        (blockPara.dOutputIdx == (dOutputOuter_ - 1)) ? dOutputTail_ : dOutputInner_;

    int64_t blockIdxOnD = blockIdxOnNc % hwOuter;

    blockPara.hOutputIdx = blockIdxOnD / wOutputOuter_;
    blockPara.hOutputNum =
        (blockPara.hOutputIdx == (hOutputOuter_ - 1)) ? hOutputTail_ : hOutputInner_;

    blockPara.wOutputIdx = blockIdxOnD % wOutputOuter_;
    blockPara.wOutputNum =
        (blockPara.wOutputIdx == (wOutputOuter_ - 1)) ? wOutputTail_ : wOutputInner_;

    blockPara.dOutputStart = blockPara.dOutputIdx * dOutputInner_;
    blockPara.hOutputStart = blockPara.hOutputIdx * hOutputInner_;
    blockPara.wOutputStart = blockPara.wOutputIdx * wOutputInner_;

    int64_t dGradEnd = GetEndIndex(blockPara.dOutputStart + blockPara.dOutputNum - 1, dInput_, dOutput_);
    int64_t hGradEnd = GetEndIndex(blockPara.hOutputStart + blockPara.hOutputNum - 1, hInput_, hOutput_);
    int64_t wGradEnd = GetEndIndex(blockPara.wOutputStart + blockPara.wOutputNum - 1, wInput_, wOutput_);

    blockPara.dGradStart = GetStartIndex(blockPara.dOutputStart, dInput_, dOutput_);
    blockPara.hGradStart = GetStartIndex(blockPara.hOutputStart, hInput_, hOutput_);
    blockPara.wGradStart = GetStartIndex(blockPara.wOutputStart, wInput_, wOutput_);

    blockPara.dGradLen = dGradEnd - blockPara.dGradStart;
    blockPara.hGradLen = hGradEnd - blockPara.hGradStart;
    blockPara.wGradLen = wGradEnd - blockPara.wGradStart;

    blockPara.gradOffset =
        blockPara.highAxisIdx * highAxisInner_ * gradPlaneSize_ +
        blockPara.dGradStart * inHW_ +
        blockPara.hGradStart * wInput_ +
        blockPara.wGradStart;

    blockPara.outOffset =
        blockPara.highAxisIdx * highAxisInner_ * outPlaneSize_ +
        blockPara.dOutputStart * outHW_ +
        blockPara.hOutputStart * wOutput_ +
        blockPara.wOutputStart;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyInput(
    uint32_t highAxisNum,
    uint32_t dGradLen,
    uint32_t hGradLen,
    uint32_t wGradLen,
    int64_t gradOffset)
{
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();
    Duplicate<T>(gradLocal, static_cast<T>(0), gradBufferSize_ / sizeof(T));

    uint32_t wGradAlignT = ops::CeilAlign(static_cast<uint64_t>(wGradLen), static_cast<uint64_t>(ubAlignNumT_));

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hGradLen),
        static_cast<uint32_t>(wGradLen * sizeof(T)),
        static_cast<uint32_t>((wInput_ - wGradLen) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dGradLen;
    loopModeParams.loop2Size = highAxisNum;
    loopModeParams.loop1SrcStride = inHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = gradPlaneSize_ * sizeof(T);
    loopModeParams.loop1DstStride = hGradLen * wGradAlignT * sizeof(T);
    loopModeParams.loop2DstStride = dGradLen * hGradLen * wGradAlignT * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(gradLocal, gradYGm_[gradOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    gradQue_.EnQue(gradLocal);
}

template <typename T, typename INDEX>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB32(
    LocalTensor<I> dstLocal,
    LocalTensor<I> srcLocal,
    uint32_t rowNum,
    uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubBlockSize_ / sizeof(I);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(srcLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dstLocal[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dstLocal[i * rowNum + transPoseAlign].GetPhyAddr());
        }

        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<I>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;

        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    srcLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dstLocal[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dstLocal[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransInput(
    uint32_t highAxisNum,
    uint32_t dGradLen,
    uint32_t hGradLen,
    uint32_t wGradLen)
{
    (void)highAxisNum;
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();

    uint32_t wGradAlignT = ops::CeilAlign(static_cast<uint64_t>(wGradLen), static_cast<uint64_t>(ubAlignNumT_));
    uint32_t wGradAlignF = ops::CeilAlign(static_cast<uint64_t>(wGradLen), static_cast<uint64_t>(ubAlignNumF_));

    LocalTensor<float> gradCast = tempBuf2_.Get<float>();
    LocalTensor<float> gradTrans = tempBuf0_.Get<float>();

    Duplicate<float>(gradCast, 0.0f, avgValueBufferSize_ / sizeof(float));
    Duplicate<float>(gradTrans, 0.0f, avgValueBufferSize_ / sizeof(float));

    if constexpr (std::is_same<T, float>::value) {
        // raw layout: [VL][dGrad*hGrad*wGradAlignF]
        // float场景要求 tiling 侧保证 raw / transpose 的对齐兼容
        (void)wGradAlignT;
        TransposeB32<float>(
            gradTrans,
            gradLocal.ReinterpretCast<float>(),
            vlNum_,
            dGradLen * hGradLen * wGradAlignF);
    } else {
        Cast(gradCast, gradLocal, RoundMode::CAST_NONE, gradBufferSize_ / sizeof(T));
        PipeBarrier<PIPE_V>();

        // 这里按 small-kernel 场景假设当前对齐大小可直接转置
        TransposeB32<float>(
            gradTrans,
            gradCast,
            vlNum_,
            dGradLen * hGradLen * wGradAlignF);
    }

    PipeBarrier<PIPE_V>();
    gradQue_.FreeTensor(gradLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScaleInput(
    int64_t dGradStart,
    int64_t hGradStart,
    int64_t wGradStart,
    uint32_t dGradLen,
    uint32_t hGradLen,
    uint32_t wGradLen)
{
    uint32_t wGradAlignF = ops::CeilAlign(static_cast<uint64_t>(wGradLen), static_cast<uint64_t>(ubAlignNumF_));
    LocalTensor<float> gradTrans = tempBuf0_.Get<float>();

    for (uint32_t gd = 0; gd < dGradLen; ++gd) {
        int64_t gdGlobal = dGradStart + gd;
        int64_t dStart = GetStartIndex(gdGlobal, dOutput_, dInput_);
        int64_t dEnd = GetEndIndex(gdGlobal, dOutput_, dInput_);
        int64_t kd = dEnd - dStart;

        for (uint32_t gh = 0; gh < hGradLen; ++gh) {
            int64_t ghGlobal = hGradStart + gh;
            int64_t hStart = GetStartIndex(ghGlobal, hOutput_, hInput_);
            int64_t hEnd = GetEndIndex(ghGlobal, hOutput_, hInput_);
            int64_t kh = hEnd - hStart;

            for (uint32_t gw = 0; gw < wGradLen; ++gw) {
                int64_t gwGlobal = wGradStart + gw;
                int64_t wStart = GetStartIndex(gwGlobal, wOutput_, wInput_);
                int64_t wEnd = GetEndIndex(gwGlobal, wOutput_, wInput_);
                int64_t kw = wEnd - wStart;

                int64_t kernelSize = kd * kh * kw;
                float scale = 1.0f / static_cast<float>(kernelSize);

                int64_t ubOffset = ((gd * hGradLen + gh) * wGradAlignF + gw) * vlNum_;
                Muls(gradTrans[ubOffset], gradTrans[ubOffset], scale, vlNum_);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::VfReduceSum(
    LocalTensor<float> inputLocal,
    LocalTensor<float> outLocal,
    uint16_t repeatTimes,
    uint16_t kernelSize,
    uint16_t srcStride)
{
    __ubuf__ float* inputAddr = (__ubuf__ float*)inputLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    int64_t vfLen = vlNum_;

    __VEC_SCOPE__ {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<float>();

        for (uint16_t i = 0; i < repeatTimes; i++) {
            auto srcOffset = inputAddr + i * srcStride * vfLen;
            auto dstOffset = outAddr + i * vfLen;

            MicroAPI::DataCopy(sumReg, srcOffset);
            for (uint16_t k = 1; k < kernelSize; k++) {
                MicroAPI::DataCopy(inputReg, srcOffset + k * vfLen);
                MicroAPI::Add(sumReg, sumReg, inputReg);
            }
            MicroAPI::DataCopy(dstOffset, sumReg, fullMask);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::VfReduceSumOnW(
    LocalTensor<float> inputLocal,
    LocalTensor<float> outLocal,
    uint16_t dGradLen,
    uint16_t hGradLen,
    uint16_t kernelSize,
    uint16_t srcStride)
{
    __ubuf__ float* inputAddr = (__ubuf__ float*)inputLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    int64_t vfLen = vlNum_;

    __VEC_SCOPE__ {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<float>();

        for (uint16_t dIdx = 0; dIdx < dGradLen; dIdx++) {
            auto srcBaseOnD = inputAddr + dIdx * hGradLen * srcStride * vfLen;
            auto dstBaseOnD = outAddr + dIdx * hGradLen * vfLen;

            for (uint16_t hIdx = 0; hIdx < hGradLen; hIdx++) {
                auto srcOffset = srcBaseOnD + hIdx * srcStride * vfLen;
                auto dstOffset = dstBaseOnD + hIdx * vfLen;

                MicroAPI::DataCopy(sumReg, srcOffset);
                for (uint16_t k = 1; k < kernelSize; k++) {
                    MicroAPI::DataCopy(inputReg, srcOffset + k * vfLen);
                    MicroAPI::Add(sumReg, sumReg, inputReg);
                }
                MicroAPI::DataCopy(dstOffset, sumReg, fullMask);
            }
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::SumOnW(
    uint32_t dGradLen,
    uint32_t hGradLen,
    uint32_t wGradLen,
    int64_t wOutputStart,
    uint32_t wOutputNum,
    int64_t wGradStart)
{
    LocalTensor<float> gradTrans = tempBuf0_.Get<float>();
    LocalTensor<float> wOutLocal = tempBuf1_.Get<float>();

    uint32_t wGradAlignF = ops::CeilAlign(static_cast<uint64_t>(wGradLen), static_cast<uint64_t>(ubAlignNumF_));
    Duplicate<float>(wOutLocal, 0.0f, avgValueBufferSize_ / sizeof(float));

    for (uint32_t kernelIdx = 0; kernelIdx < wOutputNum; kernelIdx++) {
        int32_t kerWStartIdx = ((wOutputStart + kernelIdx) * wInput_) / wOutput_;
        int32_t kerWEndIdx = Ceil((wOutputStart + kernelIdx + 1) * wInput_, wOutput_);
        uint16_t kernelSize = static_cast<uint16_t>(kerWEndIdx - kerWStartIdx);

        int64_t kerWOffset = kerWStartIdx - wGradStart;
        int64_t inputOffset = kerWOffset * vlNum_;
        int64_t outOffset = kernelIdx * dGradLen * hGradLen * vlNum_;

        VfReduceSumOnW(
            gradTrans[inputOffset],
            wOutLocal[outOffset],
            static_cast<uint16_t>(dGradLen),
            static_cast<uint16_t>(hGradLen),
            kernelSize,
            static_cast<uint16_t>(wGradAlignF));
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::SumOnH(
    uint32_t dGradLen,
    uint32_t hGradLen,
    uint32_t wOutputNum,
    int64_t hOutputStart,
    uint32_t hOutputNum,
    int64_t hGradStart)
{
    LocalTensor<float> wOutLocal = tempBuf1_.Get<float>();
    LocalTensor<float> hOutLocal = tempBuf2_.Get<float>();

    uint32_t wOutputAlignF = ops::CeilAlign(static_cast<uint64_t>(wOutputNum), static_cast<uint64_t>(ubAlignNumF_));
    Duplicate<float>(hOutLocal, 0.0f, avgValueBufferSize_ / sizeof(float));

    uint32_t repeat = wOutputAlignF * dGradLen;

    for (uint32_t kernelIdx = 0; kernelIdx < hOutputNum; kernelIdx++) {
        int32_t kerHStartIdx = ((hOutputStart + kernelIdx) * hInput_) / hOutput_;
        int32_t kerHEndIdx = Ceil((hOutputStart + kernelIdx + 1) * hInput_, hOutput_);
        uint16_t kernelSize = static_cast<uint16_t>(kerHEndIdx - kerHStartIdx);

        int64_t kerHOffset = kerHStartIdx - hGradStart;
        int64_t inputOffset = kerHOffset * vlNum_;
        int64_t outOffset = kernelIdx * wOutputAlignF * dGradLen * vlNum_;

        VfReduceSum(
            wOutLocal[inputOffset],
            hOutLocal[outOffset],
            static_cast<uint16_t>(repeat),
            kernelSize,
            static_cast<uint16_t>(hGradLen));
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::SumOnD(
    uint32_t dGradLen,
    uint32_t hOutputNum,
    uint32_t wOutputNum,
    int64_t dOutputStart,
    uint32_t dOutputNum,
    int64_t dGradStart)
{
    LocalTensor<float> hOutLocal = tempBuf2_.Get<float>();
    LocalTensor<float> dOutLocal = tempBuf0_.Get<float>();

    uint32_t wOutputAlignF = ops::CeilAlign(static_cast<uint64_t>(wOutputNum), static_cast<uint64_t>(ubAlignNumF_));
    Duplicate<float>(dOutLocal, 0.0f, avgValueBufferSize_ / sizeof(float));

    uint32_t repeat = hOutputNum * wOutputAlignF;

    for (uint32_t kernelIdx = 0; kernelIdx < dOutputNum; kernelIdx++) {
        int32_t kerDStartIdx = ((dOutputStart + kernelIdx) * dInput_) / dOutput_;
        int32_t kerDEndIdx = Ceil((dOutputStart + kernelIdx + 1) * dInput_, dOutput_);
        uint16_t kernelSize = static_cast<uint16_t>(kerDEndIdx - kerDStartIdx);

        int64_t kerDOffset = kerDStartIdx - dGradStart;
        int64_t inputOffset = kerDOffset * vlNum_;
        int64_t outOffset = kernelIdx * repeat * vlNum_;

        VfReduceSum(
            hOutLocal[inputOffset],
            dOutLocal[outOffset],
            static_cast<uint16_t>(repeat),
            kernelSize,
            static_cast<uint16_t>(dGradLen));
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransOut(
    int64_t dOutputNum,
    int64_t hOutputNum,
    int64_t wOutputNum)
{
    LocalTensor<float> dOutLocal = tempBuf0_.Get<float>();
    LocalTensor<float> transTmp = tempBuf1_.Get<float>();
    LocalTensor<T> outLocal = outputQue_.AllocTensor<T>();

    uint32_t wOutputAlignF = ops::CeilAlign(static_cast<uint64_t>(wOutputNum), static_cast<uint64_t>(ubAlignNumF_));
    int64_t rowNum = dOutputNum * hOutputNum * wOutputAlignF;
    int64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(rowNum), static_cast<uint64_t>(TRANS_ADDR_LEN));

    Duplicate<float>(transTmp, 0.0f, avgValueBufferSize_ / sizeof(float));
    Duplicate<T>(outLocal, static_cast<T>(0), outputBufferSize_ / sizeof(T));

    // [rowNum][VL] -> [VL][rowNumAlign]
    TransposeB32<float>(transTmp, dOutLocal, static_cast<uint32_t>(rowNumAlign), vlNum_);
    PipeBarrier<PIPE_V>();

    if constexpr (std::is_same<T, float>::value) {
        Adds(outLocal.ReinterpretCast<float>(), transTmp, 0.0f, static_cast<int32_t>(vlNum_ * rowNumAlign));
    } else {
        Cast(outLocal, transTmp, RoundMode::CAST_ROUND, vlNum_ * rowNumAlign);
    }
    PipeBarrier<PIPE_V>();

    outputQue_.EnQue(outLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut(
    int64_t highAxisNum,
    int64_t dOutputNum,
    int64_t hOutputNum,
    int64_t wOutputNum,
    int64_t outOffset)
{
    LocalTensor<T> outLocal = outputQue_.DeQue<T>();

    uint32_t wOutputAlignF = ops::CeilAlign(static_cast<uint64_t>(wOutputNum), static_cast<uint64_t>(ubAlignNumF_));
    int64_t dhwInStride =
        ops::CeilAlign(static_cast<uint64_t>(dOutputNum * hOutputNum * wOutputAlignF),
                       static_cast<uint64_t>(TRANS_ADDR_LEN));

    DataCopyExtParams valueParams;
    valueParams.blockCount = hOutputNum;
    valueParams.blockLen = wOutputNum * sizeof(T);
    valueParams.srcStride = 0;
    valueParams.dstStride = (wOutput_ - wOutputNum) * sizeof(T);

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dOutputNum;
    loopModeParams.loop2Size = highAxisNum;
    loopModeParams.loop1SrcStride = hOutputNum * wOutputAlignF * sizeof(T);
    loopModeParams.loop2SrcStride = dhwInStride * sizeof(T);
    loopModeParams.loop1DstStride = outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = outPlaneSize_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(gradXGm_[outOffset], outLocal, valueParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    outputQue_.FreeTensor(outLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Process()
{
    if (blockIdx_ >= static_cast<uint32_t>(usedCoreNum_)) {
        return;
    }

    for (int64_t loopIdx = 0; loopIdx < curCoreProcessNum_; loopIdx++) {
        CalcBlockParam(loopIdx, blockPara_);

        CopyInput(
            static_cast<uint32_t>(blockPara_.highAxisNum),
            static_cast<uint32_t>(blockPara_.dGradLen),
            static_cast<uint32_t>(blockPara_.hGradLen),
            static_cast<uint32_t>(blockPara_.wGradLen),
            blockPara_.gradOffset);

        // [NC][dGrad][hGrad][wGradAlignT] -> [dGrad][hGrad][wGradAlignF][VL]
        TransInput(
            static_cast<uint32_t>(blockPara_.highAxisNum),
            static_cast<uint32_t>(blockPara_.dGradLen),
            static_cast<uint32_t>(blockPara_.hGradLen),
            static_cast<uint32_t>(blockPara_.wGradLen));

        // 每个 y_grad 点先乘 1 / kernelVolume(y)
        ScaleInput(
            blockPara_.dGradStart,
            blockPara_.hGradStart,
            blockPara_.wGradStart,
            static_cast<uint32_t>(blockPara_.dGradLen),
            static_cast<uint32_t>(blockPara_.hGradLen),
            static_cast<uint32_t>(blockPara_.wGradLen));

        // [dGrad][hGrad][wGradAlignF][VL] -> [wOut][dGrad][hGrad][VL]
        SumOnW(
            static_cast<uint32_t>(blockPara_.dGradLen),
            static_cast<uint32_t>(blockPara_.hGradLen),
            static_cast<uint32_t>(blockPara_.wGradLen),
            blockPara_.wOutputStart,
            static_cast<uint32_t>(blockPara_.wOutputNum),
            blockPara_.wGradStart);

        // [wOut][dGrad][hGrad][VL] -> [hOut][wOutAlign][dGrad][VL]
        SumOnH(
            static_cast<uint32_t>(blockPara_.dGradLen),
            static_cast<uint32_t>(blockPara_.hGradLen),
            static_cast<uint32_t>(blockPara_.wOutputNum),
            blockPara_.hOutputStart,
            static_cast<uint32_t>(blockPara_.hOutputNum),
            blockPara_.hGradStart);

        // [hOut][wOutAlign][dGrad][VL] -> [dOut][hOut][wOutAlign][VL]
        SumOnD(
            static_cast<uint32_t>(blockPara_.dGradLen),
            static_cast<uint32_t>(blockPara_.hOutputNum),
            static_cast<uint32_t>(blockPara_.wOutputNum),
            blockPara_.dOutputStart,
            static_cast<uint32_t>(blockPara_.dOutputNum),
            blockPara_.dGradStart);

        // [dOut][hOut][wOutAlign][VL] -> [VL][row]
        TransOut(
            blockPara_.dOutputNum,
            blockPara_.hOutputNum,
            blockPara_.wOutputNum);

        CopyOut(
            blockPara_.highAxisNum,
            blockPara_.dOutputNum,
            blockPara_.hOutputNum,
            blockPara_.wOutputNum,
            blockPara_.outOffset);
    }
}

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_