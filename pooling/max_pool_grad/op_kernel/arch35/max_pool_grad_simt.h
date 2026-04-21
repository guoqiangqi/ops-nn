#ifndef MAX_POOL_GRAD_KERNEL_H
#define MAX_POOL_GRAD_KERNEL_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_struct_common.h"
#include "max_pool_grad_struct.h"

#ifdef __CCE_KT_TEST__
#define LAUNCH_BOUND(threads)
#endif

namespace MaxPoolGrad {

using namespace AscendC;
constexpr uint32_t THREAD_DIM = 256;

enum SimtParamIndex
{
    MAGIC_C_IDX = 0,
    MAGIC_H_IDX = 2,
    MAGIC_W_IDX = 4,
    MAGIC_STRIDE_H_IDX = 6,
    MAGIC_STRIDE_W_IDX = 8,
    SIMT_PARAMS_NUM = 10
};

template <typename VALUE_T, typename PROCESS_T>
__aicore__ inline static void CycleUpdate(VALUE_T val, PROCESS_T idxOffset, VALUE_T* maxVal, PROCESS_T* maxIdx)
{
    if ((static_cast<VALUE_T>(val) > *maxVal) || isnan(static_cast<float>(val))) {
        *maxIdx = idxOffset;
        *maxVal = val;
    }
}

template <typename VALUE_T, typename INDICES_T, int64_t Format_T>
class MaxPoolGradSIMT {
public:
    using TilingData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData;

    __aicore__ inline MaxPoolGradSIMT(TPipe* pipe, const TilingData* __restrict__ tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}
    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();
    __aicore__ inline void ComputePos() const;
    __aicore__ inline void ComputeBack();

private:
    AscendC::TPipe* pipe_;
    AscendC::GlobalTensor<VALUE_T> origx_;
    AscendC::GlobalTensor<VALUE_T> grad_;
    AscendC::GlobalTensor<INDICES_T> argmax_;
    AscendC::GlobalTensor<VALUE_T> y_;
    const TilingData* __restrict__ tilingData_;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
    TBuf<TPosition::VECCALC> paramBuf_;
};

template <typename VALUE_T, typename INDICES_T, int64_t Format_T>
__aicore__ inline void MaxPoolGradSIMT<VALUE_T, INDICES_T, Format_T>::Init(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grad, GM_ADDR y, GM_ADDR workspace)
{
    origx_.SetGlobalBuffer((__gm__ VALUE_T*)(orig_x));
    grad_.SetGlobalBuffer((__gm__ VALUE_T*)(grad));
    y_.SetGlobalBuffer((__gm__ VALUE_T*)(y));
    argmax_.SetGlobalBuffer((__gm__ INDICES_T*)(workspace));
    pipe_->InitBuffer(paramBuf_, SIMT_PARAMS_NUM * sizeof(INDICES_T));
}

template <typename VALUE_T, typename INDICES_T, int64_t Format_T>
__aicore__ inline void MaxPoolGradSIMT<VALUE_T, INDICES_T, Format_T>::Process()
{
    ComputePos();
    AscendC::SyncAll();
    ComputeBack();
}

template <typename VAL_T, typename IDX_T, typename PROCESS_T, typename FASTDIV_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void MaxPoolNchw(
    const int64_t count, const __gm__ VAL_T* bottomData, const int64_t height, const int64_t width,
    const int32_t outputHeight, const int32_t outputWidth, const int32_t kernelH, const int32_t kernelW,
    const int32_t strideH, const int32_t strideW, const int32_t padH, const int32_t padW, const int32_t dilationH,
    const int32_t dilationW, __gm__ volatile IDX_T* topMask, int32_t blockIdx, int32_t blockNum, FASTDIV_T m0,
    FASTDIV_T shift0, FASTDIV_T m1, FASTDIV_T shift1)
{
    for (FASTDIV_T index = blockIdx * blockDim.x + threadIdx.x; index < count; index = index + blockNum * blockDim.x) {
        FASTDIV_T dim0Idx = Simt::UintDiv(index, m0, shift0);
        FASTDIV_T pw = index - dim0Idx * outputWidth;
        FASTDIV_T nxc = Simt::UintDiv(dim0Idx, m1, shift1);
        FASTDIV_T ph = dim0Idx - nxc * outputHeight;
        PROCESS_T hStart = ph * strideH - padH;
        PROCESS_T wStart = pw * strideW - padW;
        PROCESS_T hEnd =
            (hStart + (kernelH - 1) * dilationH + 1) < height ? (hStart + (kernelH - 1) * dilationH + 1) : height;
        PROCESS_T wEnd =
            (wStart + (kernelW - 1) * dilationW + 1) < width ? (wStart + (kernelW - 1) * dilationW + 1) : width;
        while (hStart < 0) {
            hStart += dilationH;
        }
        while (wStart < 0) {
            wStart += dilationW;
        }

        VAL_T maxVal = AscendC::NumericLimits<VAL_T>::NegativeInfinity();
        PROCESS_T maxIdx = hStart * width + wStart;
        auto firData = bottomData + nxc * height * width;
        for (PROCESS_T h = hStart; h < hEnd; h += dilationH) {
            for (PROCESS_T w = wStart; w < wEnd; w += dilationW) {
                PROCESS_T idxOffset = h * width + w;
                VAL_T val = static_cast<VAL_T>(firData[idxOffset]);
                CycleUpdate<VAL_T, PROCESS_T>(val, idxOffset, &maxVal, &maxIdx);
            }
        }
        topMask[index] = static_cast<IDX_T>(maxIdx);
    }
}

template <typename VAL_T, typename IDX_T, typename PROCESS_T, typename FASTDIV_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void MaxPoolNhwc(
    const int64_t count, const __gm__ VAL_T* bottomData, const int64_t channels, const int64_t height,
    const int64_t width, const int32_t outputHeight, const int32_t outputWidth, const int32_t kernelH,
    const int32_t kernelW, const int32_t strideH, const int32_t strideW, const int32_t padH, const int32_t padW,
    const int32_t dilationH, const int32_t dilationW, __gm__ volatile IDX_T* topMask, int32_t blockIdx,
    int32_t blockNum, FASTDIV_T m0, FASTDIV_T shift0, FASTDIV_T m1, FASTDIV_T shift1, FASTDIV_T m2, FASTDIV_T shift2)
{
    for (FASTDIV_T index = blockIdx * blockDim.x + threadIdx.x; index < count; index = index + blockNum * blockDim.x) {
        FASTDIV_T dim0Idx = Simt::UintDiv(index, m0, shift0);
        FASTDIV_T c = index - dim0Idx * channels;
        FASTDIV_T dim1Idx = Simt::UintDiv(dim0Idx, m1, shift1);
        FASTDIV_T pw = dim0Idx - dim1Idx * outputWidth;
        FASTDIV_T n = Simt::UintDiv(dim1Idx, m2, shift2);
        FASTDIV_T ph = dim1Idx - n * outputHeight;

        PROCESS_T hStart = ph * strideH - padH;
        PROCESS_T wStart = pw * strideW - padW;
        PROCESS_T hEnd =
            (hStart + (kernelH - 1) * dilationH + 1) < height ? (hStart + (kernelH - 1) * dilationH + 1) : height;
        PROCESS_T wEnd =
            (wStart + (kernelW - 1) * dilationW + 1) < width ? (wStart + (kernelW - 1) * dilationW + 1) : width;
        while (hStart < 0) {
            hStart += dilationH;
        }
        while (wStart < 0) {
            wStart += dilationW;
        }

        VAL_T maxVal = AscendC::NumericLimits<VAL_T>::NegativeInfinity();
        PROCESS_T maxIdx = hStart * width + wStart;
        auto firData = bottomData + (n * height * width * channels) + c;
        for (PROCESS_T h = hStart; h < hEnd; h += dilationH) {
            for (PROCESS_T w = wStart; w < wEnd; w += dilationW) {
                PROCESS_T idxOffset = h * width + w;
                VAL_T val = static_cast<VAL_T>(firData[idxOffset * channels]);
                CycleUpdate<VAL_T, PROCESS_T>(val, idxOffset, &maxVal, &maxIdx);
            }
        }
        topMask[index] = static_cast<IDX_T>(maxIdx);
    }
}

template <typename INDICES_T>
__aicore__ inline static INDICES_T PStart(
    int64_t size, int64_t pad, int64_t kernel, int64_t dilation, INDICES_T magicStride, INDICES_T shiftStride)
{
    if (size + pad < ((kernel - 1) * dilation + 1)) {
        return 0;
    } else {
        using DIV_T = typename std::conditional<std::is_same<INDICES_T, int32_t>::value, uint32_t, uint64_t>::type;
        INDICES_T phStart = size + pad - ((kernel - 1) * dilation + 1);
        phStart = Simt::UintDiv<DIV_T>(phStart, magicStride, shiftStride);
        phStart += 1;
        return phStart;
    }
}

template <typename INDICES_T>
__aicore__ inline static INDICES_T PEnd(
    int64_t size, int64_t pad, int64_t poolSize, INDICES_T magicStride, INDICES_T shiftStride)
{
    using DIV_T = typename std::conditional<std::is_same<INDICES_T, int32_t>::value, uint32_t, uint64_t>::type;
    INDICES_T pEnd = size + pad;
    pEnd = Simt::UintDiv<DIV_T>(pEnd, magicStride, shiftStride);
    pEnd += 1;
    return (pEnd > poolSize) ? static_cast<INDICES_T>(poolSize) : pEnd;
}

template <typename VALUE_T, typename INDICES_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void MaxPoolGradNchw(
    __ubuf__ INDICES_T* simtParams, const __gm__ VALUE_T* gradY, const int64_t nDims, const int64_t cDims,
    const int64_t hDims, const int64_t wDims, const int64_t hOutDim, const int64_t wOutDim, const int64_t kernelH,
    const int64_t kernelW, const int64_t padH, const int64_t padW, const int64_t dilationH, const int64_t dilationW,
    __gm__ VALUE_T* gradX, __gm__ INDICES_T* argmax)
{
    INDICES_T magicC = simtParams[MAGIC_C_IDX];
    INDICES_T shiftC = simtParams[MAGIC_C_IDX + 1];
    INDICES_T magicH = simtParams[MAGIC_H_IDX];
    INDICES_T shiftH = simtParams[MAGIC_H_IDX + 1];
    INDICES_T magicW = simtParams[MAGIC_W_IDX];
    INDICES_T shiftW = simtParams[MAGIC_W_IDX + 1];
    INDICES_T magicStrideH = simtParams[MAGIC_STRIDE_H_IDX];
    INDICES_T shiftStrideH = simtParams[MAGIC_STRIDE_H_IDX + 1];
    INDICES_T magicStrideW = simtParams[MAGIC_STRIDE_W_IDX];
    INDICES_T shiftStrideW = simtParams[MAGIC_STRIDE_W_IDX + 1];

    using DIV_T = typename std::conditional<std::is_same<INDICES_T, int32_t>::value, uint32_t, uint64_t>::type;
    DIV_T count = nDims * cDims * hDims * wDims;
    for (DIV_T index = blockIdx.x * blockDim.x + threadIdx.x; index < count; index += gridDim.x * blockDim.x) {
        DIV_T temp1 = Simt::UintDiv(index, static_cast<DIV_T>(magicW), static_cast<DIV_T>(shiftW));
        DIV_T w = index - temp1 * static_cast<DIV_T>(wDims);
        DIV_T temp2 = Simt::UintDiv(temp1, static_cast<DIV_T>(magicH), static_cast<DIV_T>(shiftH));
        DIV_T h = temp1 - temp2 * static_cast<DIV_T>(hDims);
        DIV_T n = Simt::UintDiv(temp2, static_cast<DIV_T>(magicC), static_cast<DIV_T>(shiftC));
        DIV_T c = temp2 - n * static_cast<DIV_T>(cDims);

        DIV_T inputIdx = h * wDims + w;
        INDICES_T phStarts = PStart<INDICES_T>(h, padH, kernelH, dilationH, magicStrideH, shiftStrideH);
        INDICES_T phEnds = PEnd<INDICES_T>(h, padH, hOutDim, magicStrideH, shiftStrideH);
        INDICES_T pwStarts = PStart<INDICES_T>(w, padW, kernelW, dilationW, magicStrideW, shiftStrideW);
        INDICES_T pwEnds = PEnd<INDICES_T>(w, padW, wOutDim, magicStrideW, shiftStrideW);

        float gradient = 0.0f;
        for (INDICES_T ph = phStarts; ph < phEnds; ++ph) {
            for (INDICES_T pw = pwStarts; pw < pwEnds; ++pw) {
                DIV_T outputIdx = n * cDims * hOutDim * wOutDim + c * hOutDim * wOutDim + ph * wOutDim + pw;
                if (static_cast<DIV_T>(argmax[outputIdx]) == inputIdx) {
                    gradient += static_cast<float>(gradY[outputIdx]);
                }
            }
        }
        gradX[index] = static_cast<VALUE_T>(gradient);
    }
}

template <typename VALUE_T, typename INDICES_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void MaxPoolGradNhwc(
    __ubuf__ INDICES_T* simtParam, const __gm__ VALUE_T* gradY, const int64_t nDims, const int64_t cDims,
    const int64_t hDims, const int64_t wDims, const int64_t hOutDim, const int64_t wOutDim, const int64_t kernelH,
    const int64_t kernelW, const int64_t padH, const int64_t padW, const int64_t dilationH, const int64_t dilationW,
    __gm__ VALUE_T* gradX, __gm__ INDICES_T* argmax)
{
    INDICES_T magicC = simtParam[MAGIC_C_IDX];
    INDICES_T shiftC = simtParam[MAGIC_C_IDX + 1];
    INDICES_T magicH = simtParam[MAGIC_H_IDX];
    INDICES_T shiftH = simtParam[MAGIC_H_IDX + 1];
    INDICES_T magicW = simtParam[MAGIC_W_IDX];
    INDICES_T shiftW = simtParam[MAGIC_W_IDX + 1];
    INDICES_T magicStrideH = simtParam[MAGIC_STRIDE_H_IDX];
    INDICES_T shiftStrideH = simtParam[MAGIC_STRIDE_H_IDX + 1];
    INDICES_T magicStrideW = simtParam[MAGIC_STRIDE_W_IDX];
    INDICES_T shiftStrideW = simtParam[MAGIC_STRIDE_W_IDX + 1];

    using DIV_T = typename std::conditional<std::is_same<INDICES_T, int32_t>::value, uint32_t, uint64_t>::type;
    DIV_T count = nDims * cDims * hDims * wDims;
    for (DIV_T index = blockIdx.x * blockDim.x + threadIdx.x; index < count; index += gridDim.x * blockDim.x) {
        DIV_T temp1 = Simt::UintDiv(index, static_cast<DIV_T>(magicC), static_cast<DIV_T>(shiftC));
        DIV_T c = index - temp1 * static_cast<DIV_T>(cDims);
        DIV_T temp2 = Simt::UintDiv(temp1, static_cast<DIV_T>(magicW), static_cast<DIV_T>(shiftW));
        DIV_T w = temp1 - temp2 * static_cast<DIV_T>(wDims);
        DIV_T n = Simt::UintDiv(temp2, static_cast<DIV_T>(magicH), static_cast<DIV_T>(shiftH));
        DIV_T h = temp2 - n * static_cast<DIV_T>(hDims);

        DIV_T inputIdx = h * wDims + w;
        INDICES_T phStart = PStart<INDICES_T>(h, padH, kernelH, dilationH, magicStrideH, shiftStrideH);
        INDICES_T phEnd = PEnd<INDICES_T>(h, padH, hOutDim, magicStrideH, shiftStrideH);
        INDICES_T pwStart = PStart<INDICES_T>(w, padW, kernelW, dilationW, magicStrideW, shiftStrideW);
        INDICES_T pwEnd = PEnd<INDICES_T>(w, padW, wOutDim, magicStrideW, shiftStrideW);

        float gradient = 0.0f;
        for (INDICES_T ph = phStart; ph < phEnd; ++ph) {
            for (INDICES_T pw = pwStart; pw < pwEnd; ++pw) {
                DIV_T outputIdx = n * hOutDim * wOutDim * cDims + ph * wOutDim * cDims + pw * cDims + c;
                if (static_cast<DIV_T>(argmax[outputIdx]) == inputIdx) {
                    gradient += static_cast<float>(gradY[outputIdx]);
                }
            }
        }
        gradX[index] = static_cast<VALUE_T>(gradient);
    }
}

template <typename VALUE_T, typename INDICES_T, int64_t Format_T>
__aicore__ inline void MaxPoolGradSIMT<VALUE_T, INDICES_T, Format_T>::ComputePos() const
{
    auto inputData = (__gm__ VALUE_T*)origx_.GetPhyAddr();
    auto indicesData = (__gm__ volatile INDICES_T*)argmax_.GetPhyAddr();
    int64_t totalSize = tilingData_->nDim * tilingData_->cDim * tilingData_->hOutDim * tilingData_->wOutDim;

    if constexpr (Format_T == 0 && std::is_same<INDICES_T, int32_t>::value) {
        uint32_t m0 = 1, shift0 = 1, m1 = 1, shift1 = 1;
        GetUintDivMagicAndShift(m0, shift0, static_cast<uint32_t>(tilingData_->wOutDim));
        GetUintDivMagicAndShift(m1, shift1, static_cast<uint32_t>(tilingData_->hOutDim));
        asc_vf_call<MaxPoolNchw<VALUE_T, INDICES_T, int32_t, uint32_t>>(
            dim3(THREAD_DIM), totalSize, inputData, tilingData_->hInDim, tilingData_->wInDim, tilingData_->hOutDim,
            tilingData_->wOutDim, tilingData_->kSizeH, tilingData_->kSizeW, tilingData_->stridesH,
            tilingData_->stridesW, tilingData_->padH, tilingData_->padW, tilingData_->dilationH, tilingData_->dilationW,
            indicesData, blockIdx_, blockNum_, m0, shift0, m1, shift1);
    } else if constexpr (Format_T == 1 && std::is_same<INDICES_T, int32_t>::value) {
        uint32_t m0 = 1, shift0 = 1, m1 = 1, shift1 = 1, m2 = 1, shift2 = 1;
        GetUintDivMagicAndShift(m0, shift0, static_cast<uint32_t>(tilingData_->cDim));
        GetUintDivMagicAndShift(m1, shift1, static_cast<uint32_t>(tilingData_->wOutDim));
        GetUintDivMagicAndShift(m2, shift2, static_cast<uint32_t>(tilingData_->hOutDim));
        asc_vf_call<MaxPoolNhwc<VALUE_T, INDICES_T, int32_t, uint32_t>>(
            dim3(THREAD_DIM), totalSize, inputData, tilingData_->cDim, tilingData_->hInDim, tilingData_->wInDim,
            tilingData_->hOutDim, tilingData_->wOutDim, tilingData_->kSizeH, tilingData_->kSizeW, tilingData_->stridesH,
            tilingData_->stridesW, tilingData_->padH, tilingData_->padW, tilingData_->dilationH, tilingData_->dilationW,
            indicesData, blockIdx_, blockNum_, m0, shift0, m1, shift1, m2, shift2);
    } else if constexpr (Format_T == 0 && std::is_same<INDICES_T, int64_t>::value) {
        uint64_t m0 = 1, shift0 = 1, m1 = 1, shift1 = 1;
        GetUintDivMagicAndShift(m0, shift0, static_cast<uint64_t>(tilingData_->wOutDim));
        GetUintDivMagicAndShift(m1, shift1, static_cast<uint64_t>(tilingData_->hOutDim));
        asc_vf_call<MaxPoolNchw<VALUE_T, INDICES_T, int64_t, uint64_t>>(
            dim3(THREAD_DIM), totalSize, inputData, tilingData_->hInDim, tilingData_->wInDim, tilingData_->hOutDim,
            tilingData_->wOutDim, tilingData_->kSizeH, tilingData_->kSizeW, tilingData_->stridesH,
            tilingData_->stridesW, tilingData_->padH, tilingData_->padW, tilingData_->dilationH, tilingData_->dilationW,
            indicesData, blockIdx_, blockNum_, m0, shift0, m1, shift1);
    } else if constexpr (Format_T == 1 && std::is_same<INDICES_T, int64_t>::value) {
        uint64_t m0 = 1, shift0 = 1, m1 = 1, shift1 = 1, m2 = 1, shift2 = 1;
        GetUintDivMagicAndShift(m0, shift0, static_cast<uint64_t>(tilingData_->cDim));
        GetUintDivMagicAndShift(m1, shift1, static_cast<uint64_t>(tilingData_->wOutDim));
        GetUintDivMagicAndShift(m2, shift2, static_cast<uint64_t>(tilingData_->hOutDim));
        asc_vf_call<MaxPoolNhwc<VALUE_T, INDICES_T, int64_t, uint64_t>>(
            dim3(THREAD_DIM), totalSize, inputData, tilingData_->cDim, tilingData_->hInDim, tilingData_->wInDim,
            tilingData_->hOutDim, tilingData_->wOutDim, tilingData_->kSizeH, tilingData_->kSizeW, tilingData_->stridesH,
            tilingData_->stridesW, tilingData_->padH, tilingData_->padW, tilingData_->dilationH, tilingData_->dilationW,
            indicesData, blockIdx_, blockNum_, m0, shift0, m1, shift1, m2, shift2);
    }
}

template <typename VALUE_T, typename INDICES_T, int64_t Format_T>
__aicore__ inline void MaxPoolGradSIMT<VALUE_T, INDICES_T, Format_T>::ComputeBack()
{
    LocalTensor<INDICES_T> simtParam = paramBuf_.Get<INDICES_T>();
    using DIV_T = typename std::conditional<std::is_same<INDICES_T, int32_t>::value, uint32_t, uint64_t>::type;

    DIV_T magicC = 0, shiftC = 0;
    DIV_T magicH = 0, shiftH = 0;
    DIV_T magicW = 0, shiftW = 0;
    DIV_T magicStrideH = 0, shiftStrideH = 0;
    DIV_T magicStrideW = 0, shiftStrideW = 0;

    GetUintDivMagicAndShift<DIV_T>(magicC, shiftC, tilingData_->cDim);
    GetUintDivMagicAndShift<DIV_T>(magicH, shiftH, tilingData_->hInDim);
    GetUintDivMagicAndShift<DIV_T>(magicW, shiftW, tilingData_->wInDim);
    GetUintDivMagicAndShift<DIV_T>(magicStrideH, shiftStrideH, tilingData_->stridesH);
    GetUintDivMagicAndShift<DIV_T>(magicStrideW, shiftStrideW, tilingData_->stridesW);

    simtParam.SetValue(MAGIC_C_IDX, static_cast<INDICES_T>(magicC));
    simtParam.SetValue(MAGIC_C_IDX + 1, static_cast<INDICES_T>(shiftC));
    simtParam.SetValue(MAGIC_H_IDX, static_cast<INDICES_T>(magicH));
    simtParam.SetValue(MAGIC_H_IDX + 1, static_cast<INDICES_T>(shiftH));
    simtParam.SetValue(MAGIC_W_IDX, static_cast<INDICES_T>(magicW));
    simtParam.SetValue(MAGIC_W_IDX + 1, static_cast<INDICES_T>(shiftW));
    simtParam.SetValue(MAGIC_STRIDE_H_IDX, static_cast<INDICES_T>(magicStrideH));
    simtParam.SetValue(MAGIC_STRIDE_H_IDX + 1, static_cast<INDICES_T>(shiftStrideH));
    simtParam.SetValue(MAGIC_STRIDE_W_IDX, static_cast<INDICES_T>(magicStrideW));
    simtParam.SetValue(MAGIC_STRIDE_W_IDX + 1, static_cast<INDICES_T>(shiftStrideW));

    DataSyncBarrier<MemDsbT::UB>();

    auto gradData = (__gm__ VALUE_T*)grad_.GetPhyAddr();
    auto outputData = (__gm__ VALUE_T*)y_.GetPhyAddr();
    auto indicesData = (__gm__ INDICES_T*)argmax_.GetPhyAddr();

    if constexpr (Format_T == 1) {
        asc_vf_call<MaxPoolGradNhwc<VALUE_T, INDICES_T>>(
            dim3(THREAD_DIM), (__ubuf__ INDICES_T*)simtParam.GetPhyAddr(), gradData, tilingData_->nDim,
            tilingData_->cDim, tilingData_->hInDim, tilingData_->wInDim, tilingData_->hOutDim, tilingData_->wOutDim,
            tilingData_->kSizeH, tilingData_->kSizeW, tilingData_->padH, tilingData_->padW, tilingData_->dilationH,
            tilingData_->dilationW, outputData, indicesData);
    } else {
        asc_vf_call<MaxPoolGradNchw<VALUE_T, INDICES_T>>(
            dim3(THREAD_DIM), (__ubuf__ INDICES_T*)simtParam.GetPhyAddr(), gradData, tilingData_->nDim,
            tilingData_->cDim, tilingData_->hInDim, tilingData_->wInDim, tilingData_->hOutDim, tilingData_->wOutDim,
            tilingData_->kSizeH, tilingData_->kSizeW, tilingData_->padH, tilingData_->padW, tilingData_->dilationH,
            tilingData_->dilationW, outputData, indicesData);
    }
}

} // namespace MaxPoolGrad

#endif