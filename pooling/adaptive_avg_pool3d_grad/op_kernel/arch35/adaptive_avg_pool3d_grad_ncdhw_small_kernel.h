#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp
{
using namespace AscendC;
using namespace ops;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t TRANS_LEN_B32 = 8;

template<typename T>
__aicore__ inline T GetStartFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return (idx * sizeA) / sizeB;
}

template<typename T>
__aicore__ inline T GetEndFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return ((idx + 1) * sizeA + sizeB - 1) / sizeB;
}

template <typename T>
__aicore__ inline float DebugCastToFloat(T v)
{
    return static_cast<float>(v);
}

template <>
__aicore__ inline float DebugCastToFloat<half>(half v)
{
    return static_cast<float>(v);
}

template <typename T>
__aicore__ inline T CastFromFloat(float v)
{
    return static_cast<T>(v);
}

template <>
__aicore__ inline half CastFromFloat<half>(float v)
{
    return static_cast<half>(v);
}

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel
{
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() {}

    __aicore__ inline void Init(
        GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
        const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void ScalarCompute(int64_t loopNum);

    __aicore__ inline void CopyIn();
    __aicore__ inline void TransInput(uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void AvgGradOnW();
    __aicore__ inline void AvgGradOnH();
    __aicore__ inline void AvgGradOnD();
    __aicore__ inline void Compute();
    __aicore__ inline void TransOut(uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void CopyOut();

    __aicore__ inline void PrintRawData(LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void PrintTransData(LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void PrintOutputRowNc(LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void PrintOutputNcRow(LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline void TransposeB16(LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);

    template <typename I>
    __aicore__ inline void TransposeB32(LocalTensor<I> dst, LocalTensor<I> src, uint32_t rowNum, uint32_t colNum);

private:
    TPipe pipe_;

    // gradInputQue_ :
    //   1) CopyIn 原始输入
    //   2) TransOut 后最终输出
    TQue<QuePosition::VECIN, BUFFER_NUM> gradInputQue_;

    // transQue_ :
    //   1) TransInput 输出
    //   2) H 阶段输出
    TQue<QuePosition::VECOUT, BUFFER_NUM> transQue_;

    // outputQue_ :
    //   1) W 阶段输出
    //   2) D 阶段输出
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;

    GlobalTensor<T> gradInputGm_;
    GlobalTensor<T> yGm_;

    uint32_t blockIdx_ = 0;

    int64_t dOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t dGradInput_ = 1;
    int64_t hGradInput_ = 1;
    int64_t wGradInput_ = 1;

    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;

    int64_t dOutputInner_ = 1;
    int64_t dOutputTail_ = 1;
    int64_t dOutputOuter_ = 1;
    int64_t dOutputActual_ = 1;

    int64_t hOutputInner_ = 1;
    int64_t hOutputTail_ = 1;
    int64_t hOutputOuter_ = 1;
    int64_t hOutputActual_ = 1;

    int64_t wOutputInner_ = 1;
    int64_t wOutputTail_ = 1;
    int64_t wOutputOuter_ = 1;
    int64_t wOutputActual_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    // gradInputBufferSize_ : 仅用于 gradInputQue_
    // outputBufferSize_    : 同时用于 transQue_ / outputQue_
    int64_t outputBufferSize_ = 1;
    int64_t gradInputBufferSize_ = 1;

    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;

    int64_t hGradInputActual_ = 0;
    int64_t dGradInputActual_ = 0;
    int64_t wGradInputActual_ = 0;

    int64_t gradInputPlaneSize_ = 0;

    int64_t highAxisGradInputOffset_ = 0;
    int64_t hAxisGradInputOffset_ = 0;
    int64_t dAxisGradInputOffset_ = 0;
    int64_t wAxisGradInputOffset_ = 0;

    int64_t dStLeftCornerIdx_ = 0;
    int64_t hStLeftCornerIdx_ = 0;
    int64_t wStLeftCornerIdx_ = 0;
    int64_t dEndRightCornerIdx_ = 0;
    int64_t hEndRightCornerIdx_ = 0;
    int64_t wEndRightCornerIdx_ = 0;

    // 当前 loop 下的 transpose / copyout 相关尺寸
    int64_t highAxisAligned_ = 1;
    int64_t wGradInputAligned_ = 1;
    int64_t inputColNum_ = 1;
    int64_t outputRowNum_ = 1;
    int64_t outputRowNumAligned_ = 1;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T);
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
    const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData)
{
    dGradInput_ = tilingData.dInput;
    hGradInput_ = tilingData.hInput;
    wGradInput_ = tilingData.wInput;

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
    gradInputBufferSize_ = tilingData.gradInputBufferSize;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(
    GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
    const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    gradInputPlaneSize_ = dGradInput_ * hGradInput_ * wGradInput_;
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInput);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_ = pipeIn;

    // gradInputQue_ 只需要 gradInputBufferSize_
    pipe_.InitBuffer(gradInputQue_, BUFFER_NUM, gradInputBufferSize_);

    // transQue_ / outputQue_ 都用 outputBufferSize_
    pipe_.InitBuffer(transQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;

    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = (highAxisIndex_ == (highAxisOuter_ - 1)) ? highAxisTail_ : highAxisInner_;

    int64_t tempTail = baseBlockIdx % (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    dAxisIndex_ = tempTail / (hOutputOuter_ * wOutputOuter_);
    dOutputActual_ = (dAxisIndex_ == (dOutputOuter_ - 1)) ? dOutputTail_ : dOutputInner_;

    int64_t tempTail2 = tempTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail2 / wOutputOuter_;
    hOutputActual_ = (hAxisIndex_ == (hOutputOuter_ - 1)) ? hOutputTail_ : hOutputInner_;

    wAxisIndex_ = tempTail2 % wOutputOuter_;
    wOutputActual_ = (wAxisIndex_ == (wOutputOuter_ - 1)) ? wOutputTail_ : wOutputInner_;

    dStLeftCornerIdx_ = GetStartFromOutputInputSize(dAxisIndex_ * dOutputInner_, dGradInput_, dOutput_);
    hStLeftCornerIdx_ = GetStartFromOutputInputSize(hAxisIndex_ * hOutputInner_, hGradInput_, hOutput_);
    wStLeftCornerIdx_ = GetStartFromOutputInputSize(wAxisIndex_ * wOutputInner_, wGradInput_, wOutput_);

    dEndRightCornerIdx_ =
        GetEndFromOutputInputSize(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx_ =
        GetEndFromOutputInputSize(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx_ =
        GetEndFromOutputInputSize(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    dGradInputActual_ = dEndRightCornerIdx_ - dStLeftCornerIdx_;
    hGradInputActual_ = hEndRightCornerIdx_ - hStLeftCornerIdx_;
    wGradInputActual_ = wEndRightCornerIdx_ - wStLeftCornerIdx_;

    highAxisAligned_ = CeilAlign(highAxisActual_, static_cast<int64_t>(TRANS_ADDR_LEN));
    wGradInputAligned_ = CeilAlign(wGradInputActual_, static_cast<int64_t>(MAX_DATA_NUM_IN_ONE_BLOCK));
    inputColNum_ = dGradInputActual_ * hGradInputActual_ * wGradInputAligned_;

    outputRowNum_ = dOutputActual_ * hOutputActual_ *
                    CeilAlign(wOutputActual_, static_cast<int64_t>(MAX_DATA_NUM_IN_ONE_BLOCK));
    outputRowNumAligned_ = CeilAlign(outputRowNum_, static_cast<int64_t>(TRANS_ADDR_LEN));

    highAxisGradInputOffset_ = highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_;
    dAxisGradInputOffset_ = dStLeftCornerIdx_ * hGradInput_ * wGradInput_;
    hAxisGradInputOffset_ = hStLeftCornerIdx_ * wGradInput_;
    wAxisGradInputOffset_ = wStLeftCornerIdx_;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T> gradInputLocal = gradInputQue_.AllocTensor<T>();
    Duplicate(gradInputLocal, (T)0, gradInputBufferSize_ / sizeof(T));

    int64_t gradInputGmOffset =
        highAxisGradInputOffset_ + dAxisGradInputOffset_ + hAxisGradInputOffset_ + wAxisGradInputOffset_;

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hGradInputActual_),
        static_cast<uint32_t>(wGradInputActual_ * sizeof(T)),
        static_cast<uint32_t>((wGradInput_ - wGradInputActual_) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dGradInputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = hGradInput_ * wGradInput_ * sizeof(T);
    loopModeParams.loop2SrcStride = dGradInput_ * hGradInput_ * wGradInput_ * sizeof(T);
    loopModeParams.loop1DstStride = hGradInputActual_ * wGradInputAligned_ * sizeof(T);
    loopModeParams.loop2DstStride = dGradInputActual_ * hGradInputActual_ * wGradInputAligned_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(gradInputLocal, gradInputGm_[gradInputGmOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    gradInputQue_.EnQue(gradInputLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::PrintRawData(
    LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    if (!(blockIdx_ == 0 && highAxisIndex_ == 0 && dAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0)) {
        return;
    }
    __ubuf__ T* xAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    printf("\n[CopyIn raw matrix BEFORE TransInput] rows=%u cols=%u\n", rowNum, colNum);
    for (uint32_t r = 0; r < rowNum; ++r) {
        printf("\nrow=%u :\n", r);
        for (uint32_t c = 0; c < colNum; ++c) {
            printf(" %f\n", DebugCastToFloat<T>(xAddr[r * colNum + c]));
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::PrintTransData(
    LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    if (!(blockIdx_ == 0 && highAxisIndex_ == 0 && dAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0)) {
        return;
    }
    __ubuf__ T* xAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    printf("\n[Trans matrix] rows=%u cols=%u\n", rowNum, colNum);
    for (uint32_t r = 0; r < rowNum; ++r) {
        printf("\nrow=%u :\n", r);
        for (uint32_t c = 0; c < colNum; ++c) {
            printf(" %f\n", DebugCastToFloat<T>(xAddr[r * colNum + c]));
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::PrintOutputRowNc(
    LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    if (!(blockIdx_ == 0 && highAxisIndex_ == 0 && dAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0)) {
        return;
    }
    __ubuf__ T* xAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    printf("\n[Before TransOut: output layout [ROW][NC]] rows=%u cols=%u\n", rowNum, colNum);
    for (uint32_t r = 0; r < rowNum; ++r) {
        printf("\nrow=%u :\n", r);
        for (uint32_t c = 0; c < colNum; ++c) {
            printf(" %f\n", DebugCastToFloat<T>(xAddr[r * colNum + c]));
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::PrintOutputNcRow(
    LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    if (!(blockIdx_ == 0 && highAxisIndex_ == 0 && dAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0)) {
        return;
    }
    __ubuf__ T* xAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    printf("\n[After TransOut: output layout [NC][ROW]] rows=%u cols=%u\n", rowNum, colNum);
    for (uint32_t r = 0; r < rowNum; ++r) {
        printf("\nrow=%u :\n", r);
        for (uint32_t c = 0; c < colNum; ++c) {
            printf(" %f\n", DebugCastToFloat<T>(xAddr[r * colNum + c]));
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB16(
    LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    const uint32_t transPoseAlign = BLOCK_SIZE / sizeof(T);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / BLOCK_SIZE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;

        for (int32_t rowLoopIdx = 0; rowLoopIdx < static_cast<int32_t>(rowNum / TRANS_ADDR_LEN); rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(src[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB32(
    LocalTensor<I> dst, LocalTensor<I> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    const uint32_t transPoseAlign = BLOCK_SIZE / sizeof(I);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / BLOCK_SIZE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transPoseAlign].GetPhyAddr());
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

        for (int32_t rowLoopIdx = 0; rowLoopIdx < static_cast<int32_t>(rowNum / TRANS_ADDR_LEN); rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(src[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransInput(uint32_t rowNum, uint32_t colNum)
{
    LocalTensor<T> srcLocal = gradInputQue_.DeQue<T>();
    LocalTensor<T> dstLocal = transQue_.AllocTensor<T>();

    // PrintRawData(srcLocal, rowNum, colNum);

    Duplicate(dstLocal, (T)0, outputBufferSize_ / sizeof(T));

    if constexpr (IsSameType<T, float>::value) {
        TransposeB32<T>(dstLocal, srcLocal, rowNum, colNum);
    } else {
        TransposeB16(dstLocal, srcLocal, rowNum, colNum);
    }

    // PrintTransData(dstLocal, colNum, rowNum);

    gradInputQue_.FreeTensor(srcLocal);
    transQue_.EnQue(dstLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::AvgGradOnW()
{
    LocalTensor<T> srcLocal = transQue_.DeQue<T>();
    LocalTensor<T> dstLocal = outputQue_.AllocTensor<T>();

    Duplicate(dstLocal, (T)0, outputBufferSize_ / sizeof(T));

    __ubuf__ T* srcAddr = (__ubuf__ T*)srcLocal.GetPhyAddr();
    __ubuf__ T* dstAddr = (__ubuf__ T*)dstLocal.GetPhyAddr();

    const int64_t wOutputAligned = CeilAlign(wOutputActual_, static_cast<int64_t>(MAX_DATA_NUM_IN_ONE_BLOCK));

    const int64_t globalTileWStart = wAxisIndex_ * wOutputInner_;
    const int64_t globalTileWEnd = globalTileWStart + wOutputActual_;

    for (int64_t id = 0; id < dGradInputActual_; ++id) {
        for (int64_t ih = 0; ih < hGradInputActual_; ++ih) {
            for (int64_t iw = 0; iw < wGradInputActual_; ++iw) {
                const int64_t globalSrcW = wStLeftCornerIdx_ + iw;
                const int64_t wDstStart = GetStartFromOutputInputSize(globalSrcW, wOutput_, wGradInput_);
                const int64_t wDstEnd = GetEndFromOutputInputSize(globalSrcW, wOutput_, wGradInput_);

                const int64_t localWStart = wDstStart > globalTileWStart ? (wDstStart - globalTileWStart) : 0;
                const int64_t localWEnd = wDstEnd < globalTileWEnd ? (wDstEnd - globalTileWStart) : wOutputActual_;
                const int64_t kernelW = wDstEnd - wDstStart;

                const int64_t srcRow = (id * hGradInputActual_ + ih) * wGradInputAligned_ + iw;
                const float scaleW = 1.0f / static_cast<float>(kernelW);

                for (int64_t ow = localWStart; ow < localWEnd; ++ow) {
                    const int64_t dstRow = (id * hGradInputActual_ + ih) * wOutputAligned + ow;
                    for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
                        const int64_t srcIdx = srcRow * highAxisAligned_ + nc;
                        const int64_t dstIdx = dstRow * highAxisAligned_ + nc;
                        float cur = DebugCastToFloat<T>(dstAddr[dstIdx]);
                        float add = DebugCastToFloat<T>(srcAddr[srcIdx]) * scaleW;
                        dstAddr[dstIdx] = CastFromFloat<T>(cur + add);
                    }
                }
            }
        }
    }

    transQue_.FreeTensor(srcLocal);
    outputQue_.EnQue(dstLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::AvgGradOnH()
{
    LocalTensor<T> srcLocal = outputQue_.DeQue<T>();
    LocalTensor<T> dstLocal = transQue_.AllocTensor<T>();

    Duplicate(dstLocal, (T)0, outputBufferSize_ / sizeof(T));

    __ubuf__ T* srcAddr = (__ubuf__ T*)srcLocal.GetPhyAddr();
    __ubuf__ T* dstAddr = (__ubuf__ T*)dstLocal.GetPhyAddr();

    const int64_t wOutputAligned = CeilAlign(wOutputActual_, static_cast<int64_t>(MAX_DATA_NUM_IN_ONE_BLOCK));

    const int64_t globalTileHStart = hAxisIndex_ * hOutputInner_;
    const int64_t globalTileHEnd = globalTileHStart + hOutputActual_;

    for (int64_t id = 0; id < dGradInputActual_; ++id) {
        for (int64_t ih = 0; ih < hGradInputActual_; ++ih) {
            const int64_t globalSrcH = hStLeftCornerIdx_ + ih;
            const int64_t hDstStart = GetStartFromOutputInputSize(globalSrcH, hOutput_, hGradInput_);
            const int64_t hDstEnd = GetEndFromOutputInputSize(globalSrcH, hOutput_, hGradInput_);

            const int64_t localHStart = hDstStart > globalTileHStart ? (hDstStart - globalTileHStart) : 0;
            const int64_t localHEnd = hDstEnd < globalTileHEnd ? (hDstEnd - globalTileHStart) : hOutputActual_;
            const int64_t kernelH = hDstEnd - hDstStart;
            const float scaleH = 1.0f / static_cast<float>(kernelH);

            for (int64_t iw = 0; iw < wOutputActual_; ++iw) {
                const int64_t srcRow = (id * hGradInputActual_ + ih) * wOutputAligned + iw;
                for (int64_t oh = localHStart; oh < localHEnd; ++oh) {
                    const int64_t dstRow = (id * hOutputActual_ + oh) * wOutputAligned + iw;
                    for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
                        const int64_t srcIdx = srcRow * highAxisAligned_ + nc;
                        const int64_t dstIdx = dstRow * highAxisAligned_ + nc;
                        float cur = DebugCastToFloat<T>(dstAddr[dstIdx]);
                        float add = DebugCastToFloat<T>(srcAddr[srcIdx]) * scaleH;
                        dstAddr[dstIdx] = CastFromFloat<T>(cur + add);
                    }
                }
            }
        }
    }

    outputQue_.FreeTensor(srcLocal);
    transQue_.EnQue(dstLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::AvgGradOnD()
{
    LocalTensor<T> srcLocal = transQue_.DeQue<T>();
    LocalTensor<T> dstLocal = outputQue_.AllocTensor<T>();

    Duplicate(dstLocal, (T)0, outputBufferSize_ / sizeof(T));

    __ubuf__ T* srcAddr = (__ubuf__ T*)srcLocal.GetPhyAddr();
    __ubuf__ T* dstAddr = (__ubuf__ T*)dstLocal.GetPhyAddr();

    const int64_t wOutputAligned = CeilAlign(wOutputActual_, static_cast<int64_t>(MAX_DATA_NUM_IN_ONE_BLOCK));

    const int64_t globalTileDStart = dAxisIndex_ * dOutputInner_;
    const int64_t globalTileDEnd = globalTileDStart + dOutputActual_;

    for (int64_t id = 0; id < dGradInputActual_; ++id) {
        const int64_t globalSrcD = dStLeftCornerIdx_ + id;
        const int64_t dDstStart = GetStartFromOutputInputSize(globalSrcD, dOutput_, dGradInput_);
        const int64_t dDstEnd = GetEndFromOutputInputSize(globalSrcD, dOutput_, dGradInput_);

        const int64_t localDStart = dDstStart > globalTileDStart ? (dDstStart - globalTileDStart) : 0;
        const int64_t localDEnd = dDstEnd < globalTileDEnd ? (dDstEnd - globalTileDStart) : dOutputActual_;
        const int64_t kernelD = dDstEnd - dDstStart;
        const float scaleD = 1.0f / static_cast<float>(kernelD);

        for (int64_t oh = 0; oh < hOutputActual_; ++oh) {
            for (int64_t ow = 0; ow < wOutputActual_; ++ow) {
                const int64_t srcRow = (id * hOutputActual_ + oh) * wOutputAligned + ow;
                for (int64_t od = localDStart; od < localDEnd; ++od) {
                    const int64_t dstRow = (od * hOutputActual_ + oh) * wOutputAligned + ow;
                    for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
                        const int64_t srcIdx = srcRow * highAxisAligned_ + nc;
                        const int64_t dstIdx = dstRow * highAxisAligned_ + nc;
                        float cur = DebugCastToFloat<T>(dstAddr[dstIdx]);
                        float add = DebugCastToFloat<T>(srcAddr[srcIdx]) * scaleD;
                        dstAddr[dstIdx] = CastFromFloat<T>(cur + add);
                    }
                }
            }
        }
    }

    transQue_.FreeTensor(srcLocal);
    outputQue_.EnQue(dstLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute()
{
    TransInput(static_cast<uint32_t>(highAxisAligned_), static_cast<uint32_t>(inputColNum_));
    AvgGradOnW();
    AvgGradOnH();
    AvgGradOnD();
    TransOut(static_cast<uint32_t>(outputRowNumAligned_), static_cast<uint32_t>(highAxisAligned_));
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransOut(uint32_t rowNum, uint32_t colNum)
{
    LocalTensor<T> srcLocal = outputQue_.DeQue<T>();
    LocalTensor<T> dstLocal = gradInputQue_.AllocTensor<T>();

    // PrintOutputRowNc(srcLocal, rowNum, colNum);

    Duplicate(dstLocal, (T)0, gradInputBufferSize_ / sizeof(T));

    if constexpr (IsSameType<T, float>::value) {
        TransposeB32<T>(dstLocal, srcLocal, rowNum, colNum);
    } else {
        TransposeB16(dstLocal, srcLocal, rowNum, colNum);
    }

    // PrintOutputNcRow(dstLocal, colNum, rowNum);

    outputQue_.FreeTensor(srcLocal);
    gradInputQue_.EnQue(dstLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut()
{
    LocalTensor<T> yLocal = gradInputQue_.DeQue<T>();

    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t outputPlaneDHW = dOutput_ * outputPlaneSize;
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outputPlaneDHW;
    int64_t dBase = dAxisIndex_ * dOutputInner_ * outputPlaneSize;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = ncBase + dBase + hBase + wBase;

    int64_t wOutputAligned = CeilAlign(wOutputActual_, static_cast<int64_t>(MAX_DATA_NUM_IN_ONE_BLOCK));

    LoopModeParams loopModeParamsT;
    loopModeParamsT.loop1Size = dOutputActual_;
    loopModeParamsT.loop2Size = highAxisActual_;
    loopModeParamsT.loop1SrcStride = hOutputActual_ * wOutputAligned * sizeof(T);
    loopModeParamsT.loop2SrcStride = outputRowNumAligned_ * sizeof(T);
    loopModeParamsT.loop1DstStride = outputPlaneSize * sizeof(T);
    loopModeParamsT.loop2DstStride = outputPlaneDHW * sizeof(T);

    SetLoopModePara(loopModeParamsT, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT = {
        static_cast<uint16_t>(hOutputActual_),
        static_cast<uint32_t>(wOutputActual_ * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
        static_cast<uint32_t>(0)
    };

    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    gradInputQue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ProcessPerLoop()
{
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

} // namespace AdaptiveAvgPool3dGradOp

#endif