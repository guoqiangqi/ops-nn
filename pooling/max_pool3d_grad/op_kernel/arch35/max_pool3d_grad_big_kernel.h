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
* \file max_pool3d_grad_big_kernel.h
* \brief
*/
#ifndef MAX_POOL3D_GRAD_BIG_KERNEL_H_
#define MAX_POOL3D_GRAD_BIG_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../inc/load_store_utils.h"
#include "max_pool3d_grad_struct.h"

namespace MAX_POOL3D_GRAD_BIG_KERNEL_H_
{
using namespace Pool3DGradNameSpace;
using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t RES_BUF_NUM = 4096;
constexpr uint16_t BF16DTYPESIZE = 2;
static constexpr SortConfig sortConfig{SortType::RADIX_SORT, false};

template <typename T1, typename INDEX_TYPE>
class MaxPool3DGradNCDHWBigKernel
{
public:
    __aicore__ inline MaxPool3DGradNCDHWBigKernel(TPipe* pipe,
                                                  const MaxPool3DGradBigKernelTilingData* __restrict tiling)
                                                  : pipe_(pipe), tilingData_(tiling){};
    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();
    __aicore__ inline void CopyInX(int64_t offset, int64_t dataLen, int64_t loop1Size, int64_t loop2Size);
    __aicore__ inline void CopyInMax(int64_t offset, int64_t dataLen, LocalTensor<T1> &maxLocal);
    __aicore__ inline void CopyInGrad(int64_t offset, int64_t dataLen, LocalTensor<T1> &gradLocal);
    __aicore__ inline void CopyOut(int64_t offset, int64_t dataLen, int64_t loop1Size, int64_t loop2Size);
    __aicore__ inline void Compute(LocalTensor<T1> &maxLocal, LocalTensor<INDEX_TYPE> &indicesLocal);
    __aicore__ inline void ComputeRealIndex(uint32_t kernelIdx);
    __aicore__ inline void ScatterGrad(LocalTensor<T1> &gradLocal, LocalTensor<INDEX_TYPE> &indicesLocal);
    __aicore__ inline void PosAndBackProcess(int64_t loopNum, int64_t xOffset, int64_t maxOffset, int64_t maxOffsetDelta, int64_t xOffsetDelta, int64_t xDataLen,
                                             int64_t maxDataLen, int64_t loop1Size, int64_t loop2Size);
private:
    TPipe* pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> inAndOutQue_;
    TBuf<QuePosition::VECOUT> indicesBuf_;
    TBuf<QuePosition::VECIN> gradAndMaxBuf_;
    TBuf<QuePosition::VECIN> sortIndexBuf_;
    TBuf<QuePosition::VECIN> gradSortedBuf_;
    TBuf<QuePosition::VECIN> indexSortedBuf_;

    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> maxGm_;
    GlobalTensor<T1> gradGm_;
    GlobalTensor<T1> yGm_;

    int64_t kernelNum_ = 0;
    int64_t ubInputDim2_ = 0;
    int64_t ubInputDim3_ = 0;
    int64_t blockSize_ = 0;
    constexpr static AscendC::MicroAPI::CastTrait castTraitFp16ToHalf = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT
    };
    constexpr static AscendC::MicroAPI::CastTrait castTraitHalfToFp16 = {
        AscendC::MicroAPI::RegLayout::ZERO,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT
    };

    const MaxPool3DGradBigKernelTilingData* tilingData_;
};

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ T1*)orig_x);
    maxGm_.SetGlobalBuffer((__gm__ T1*)orig_y);
    gradGm_.SetGlobalBuffer((__gm__ T1*)grads);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);

    blockSize_ = platform::GetUbBlockSize();
    pipe_->InitBuffer(inAndOutQue_, BUFFER_NUM, tilingData_->normalKernelNum * tilingData_->dKernel * tilingData_->hKernel *
                      ops::CeilAlign(static_cast<int64_t>(tilingData_->wInDim * sizeof(T1)), blockSize_));
    pipe_->InitBuffer(gradAndMaxBuf_, RES_BUF_NUM * sizeof(T1));
    pipe_->InitBuffer(indicesBuf_, RES_BUF_NUM * sizeof(INDEX_TYPE));
    pipe_->InitBuffer(sortIndexBuf_, RES_BUF_NUM * sizeof(uint32_t));
    pipe_->InitBuffer(gradSortedBuf_, RES_BUF_NUM * sizeof(T1));
    pipe_->InitBuffer(indexSortedBuf_, RES_BUF_NUM * sizeof(INDEX_TYPE));
}

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::CopyInX(int64_t offset, int64_t dataLen, int64_t loop1Size, int64_t loop2Size)
{
    DataCopyPadExtParams<T1> padParams = { false, 0, 0, 0 };
    LocalTensor<T1> xLocal = inAndOutQue_.AllocTensor<T1>();

    // 配置LoopModeParams
    LoopModeParams loopParams;
    loopParams.loop1Size = loop1Size;           // H维度循环次数
    loopParams.loop2Size = loop2Size;           // D维度循环次数

    // 源stride（GM中）
    loopParams.loop1SrcStride = tilingData_->wInDim * sizeof(T1);         // H维度的stride = W
    loopParams.loop2SrcStride = tilingData_->hInDim * tilingData_->wInDim * sizeof(T1);    // D维度的stride = H*W

    // 目的stride（UB中）
    loopParams.loop1DstStride = ops::CeilAlign(static_cast<int64_t>(dataLen * sizeof(T1)), blockSize_); // UB中H维度的stride
    loopParams.loop2DstStride = loop1Size * ops::CeilAlign(static_cast<int64_t>(dataLen * sizeof(T1)), blockSize_); // UB中D维度的stride（连续）

    // 设置循环模式
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);

    // 配置DataCopyExtParams
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;            // 每次搬入的h轴的数量
    copyParams.blockLen = dataLen * sizeof(T1); // 每行w_end - w_start个元素
    copyParams.srcStride = 0; // 源stride = W - 搬入W
    copyParams.dstStride = 0;                              // 目的stride = 0（连续存放）

    // 执行搬入
    DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
    inAndOutQue_.EnQue<QuePosition::GM, QuePosition::VECIN, T1>(xLocal);
}

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::CopyInMax(int64_t offset, int64_t dataLen, LocalTensor<T1> &maxLocal)
{
    DataCopyExtParams copyParams = { 1, static_cast<uint32_t>(dataLen * sizeof(T1)), 0, 0, 0};
    DataCopyPadExtParams<T1> padParams = { false, 0, 0, 0 };
    LocalTensor<T1> maxLocal = gradAndMaxBuf_.Get<T1>();

    DataCopyPad(maxLocal, maxGm_[offset], copyParams, padParams);
}
 
template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::CopyInGrad(int64_t offset, int64_t dataLen, LocalTensor<T1> &gradLocal)
{
    DataCopyExtParams copyParams = { 1, static_cast<uint32_t>(dataLen * sizeof(T1)), 0, 0, 0};
    DataCopyPadExtParams<T1> padParams = { false, 0, 0, 0 };
    LocalTensor<T1> gradLocal = gradAndMaxBuf_.Get<T1>();

    DataCopyPad(gradLocal, gradGm_[offset], copyParams, padParams);
}

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::CopyOut(int64_t offset, int64_t dataLen, int64_t loop1Size, int64_t loop2Size)
{
    // 配置LoopModeParams
    LoopModeParams loopParams;
    loopParams.loop1Size = loop1Size;           // H维度循环次数
    loopParams.loop2Size = loop2Size;           // D维度循环次数

    // 源stride（GM中）
    loopParams.loop1SrcStride = ops::CeilAlign(static_cast<int64_t>(dataLen * sizeof(T1)), blockSize_);         // H维度的stride = W
    loopParams.loop2SrcStride = loop1Size * ops::CeilAlign(static_cast<int64_t>(dataLen * sizeof(T1)), blockSize_);    // D维度的stride = H*W

    // 目的stride（UB中）
    loopParams.loop1DstStride = tilingData_->wInDim * sizeof(T1); // UB中H维度的stride
    loopParams.loop2DstStride = tilingData_->hInDim * tilingData_->wInDim * sizeof(T1); // UB中D维度的stride（连续）

    // 设置循环模式
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);

    // 配置DataCopyExtParams
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;            // 每次搬入的h轴的数量
    copyParams.blockLen = dataLen * sizeof(T1); // 每行w_end - w_start个元素
    copyParams.srcStride = 0; // 源stride = W - 搬入W
    copyParams.dstStride = 0;                              // 目的stride = 0（连续存放）

    LocalTensor<T1> yLocal = inAndOutQue_.DeQue<T1>();
    DataCopyPad(yGm_[offset], yLocal, copyParams);
    inAndOutQue_.FreeTensor(yLocal);
}

template <typename INDEX_TYPE>
__aicore__ inline void ComputeGatherIndex(int64_t kernelSize, int64_t kernelStartOffset, int64_t kernelStride, int64_t inputDim1, int64_t inputDim2,
                                          int64_t inputDim3, int64_t inputStride, int64_t wKernel, int64_t wInDim, MicroAPI::RegTensor<INDEX_TYPE>& gatherIndexReg) // kernelStride = kernelSizeH * kernelSizeW, inputDim是根据搬入到UB里的kernel数量计算的
{
    MicroAPI::RegTensor<INDEX_TYPE> offsetReg;
    MicroAPI::RegTensor<INDEX_TYPE> tmp1Reg;
    MicroAPI::RegTensor<INDEX_TYPE> tmp2Reg;
    MicroAPI::RegTensor<INDEX_TYPE> wKernelReg;
    MicroAPI::RegTensor<INDEX_TYPE> kernelStrideReg;
    MicroAPI::RegTensor<INDEX_TYPE> kernelDim1Reg;
    MicroAPI::RegTensor<INDEX_TYPE> kernelDim2Reg;
    MicroAPI::RegTensor<INDEX_TYPE> kernelDim3Reg;
    MicroAPI::RegTensor<INDEX_TYPE> dim1Reg;
    MicroAPI::RegTensor<INDEX_TYPE> dim2Reg;
    MicroAPI::RegTensor<INDEX_TYPE> dim3Reg;
    MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<INDEX_TYPE, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Arange(offsetReg, kernelStartOffset);
    MicroAPI::Duplicate(kernelStrideReg, (INDEX_TYPE)kernelStride);
    MicroAPI::Duplicate(wKernelReg, (INDEX_TYPE)wKernel);
    MicroAPI::Div(kernelDim1Reg, offsetReg, kernelStrideReg, maskReg);
    MicroAPI::Mul(tmp1Reg, kernelDim1Reg, kernelStrideReg, maskReg);
    MicroAPI::Sub(tmp1Reg, offsetReg, tmp1Reg, maskReg);
    MicroAPI::Div(kernelDim2Reg, tmp1Reg, wKernelReg, maskReg);
    MicroAPI::Mul(tmp2Reg, kernelDim2Reg, wKernelReg, maskReg);
    MicroAPI::Sub(kernelDim3Reg, tmp1Reg, tmp2Reg, maskReg);
    MicroAPI::Adds(dim1Reg, kernelDim1Reg, (INDEX_TYPE)inputDim1, maskReg);
    MicroAPI::Adds(dim2Reg, kernelDim2Reg, (INDEX_TYPE)inputDim2, maskReg);
    MicroAPI::Adds(dim3Reg, kernelDim3Reg, (INDEX_TYPE)inputDim3, maskReg);
    MicroAPI::Muls(tmp1Reg, dim1Reg, (INDEX_TYPE)inputStride, maskReg);
    MicroAPI::Muls(tmp2Reg, dim2Reg, (INDEX_TYPE)wInDim, maskReg);
    MicroAPI::Add(gatherIndexReg, tmp1Reg, tmp2Reg, maskReg);
    MicroAPI::Add(gatherIndexReg, gatherIndexReg, dim3Reg, maskReg);
}

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::Compute(LocalTensor<T1> &maxLocal, LocalTensor<INDEX_TYPE> &indicesLocal)
{
    using GATHER_INDEX_T = typename std::conditional<sizeof(T1) <= BF16DTYPESIZE, uint16_t, uint32_t>::type;
    LocalTensor<T1> xLocal = inAndOutQue_.DeQue<T1>();
    LocalTensor<T1> maxLocal = gradAndMaxBuf_.Get<T1>();
    LocalTensor<INDEX_TYPE> indicesLocal = indicesBuf_.Get<INDEX_TYPE>();
    __local_mem__ T1* xPtr = (__local_mem__ T1*)(xLocal.GetPhyAddr());
    __local_mem__ T1* maxPtr = (__local_mem__ T1*)(maxLocal.GetPhyAddr());
    __local_mem__ INDEX_TYPE* indicesPtr = (__local_mem__ INDEX_TYPE*)(indicesLocal.GetPhyAddr());
    int64_t inputDim1 = 0;
    int64_t inputDim2 = 0;
    int64_t inputDim3 = 0;
    uint32_t kernelSize = tilingData_->dKernel * tilingData_->hKernel * tilingData_->wKernel;
    int64_t kernelStride = tilingData_->hKernel * tilingData_->wKernel;
    int64_t inputStride = ubInputDim2_ * ubInputDim3_;
    int64_t kernelStartOffset = 0;
    uint16_t oneRepeatSize = GetVecLen() / sizeof(INDEX_TYPE);
    uint16_t repeatNum = CeilDivision(kernelSize, oneRepeatSize);
    INDEX_TYPE maxVal = AscendC::NumericLimits<int32_t>::Max();
    for(uint16_t i = 0; i < kernelNum_; i++) {
        auto indicesPtrOfst = indicesPtr + i;
        T1 maxValue = maxPtr[i];
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T1> xReg;
            MicroAPI::RegTensor<T1> maxReg;
            MicroAPI::RegTensor<T1> tmp1Reg;
            MicroAPI::RegTensor<INDEX_TYPE> tmp2Reg;
            MicroAPI::RegTensor<INDEX_TYPE> maxIndexReg;
            MicroAPI::RegTensor<INDEX_TYPE> minMaxIndexReg;
            MicroAPI::RegTensor<INDEX_TYPE> saveIndexReg;
            MicroAPI::RegTensor<INDEX_TYPE> gatherIndexReg;
            MicroAPI::RegTensor<uint16_t> gatherIndexU16Reg;
            MicroAPI::RegTensor<uint32_t> gatherIndexU32Reg;
            MicroAPI::UnalignReg ureg0;
            MicroAPI::AddrReg indicesAddrOfst;
            MicroAPI::MaskReg inputMaskReg;
            MicroAPI::MaskReg maxMaskReg;
            MicroAPI::MaskReg isMaxMaskReg;
            MicroAPI::MaskReg oneMaskReg = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::VL1>();
            MicroAPI::Duplicate(saveIndexReg, maxVal); // 设置一个超大值后面对比用
            for (uint16_t j = 0; j < repeatNum; j++) {
                ComputeGatherIndex<INDEX_TYPE>(kernelSize, kernelStartOffset + j * oneRepeatSize, kernelStride, inputDim1, inputDim2, inputDim3, inputStride,
                                               tilingData_->wKernel, ubInputDim3_, gatherIndexReg);
                inputMaskReg = MicroAPI::UpdateMask<T1>(kernelSize);
                MicroAPI::Duplicate(tmp2Reg, (INDEX_TYPE)0);
                if constexpr (std::is_same<GATHER_INDEX_T, uint16_t>::value && std::is_same<INDEX_TYPE, int32_t>::value) {
                    MicroAPI::Pack<uint16_t, int32_t, MicroAPI::HighLowPart::LOWEST>(gatherIndexU16Reg, gatherIndexReg);
                    MicroAPI::DataCopyGather(xReg, xPtr, gatherIndexU16Reg, inputMaskReg);
                } else if constexpr (std::is_same<GATHER_INDEX_T, uint16_t>::value && std::is_same<INDEX_TYPE, int64_t>::value) {
                    MicroAPI::Pack<uint32_t, int64_t, MicroAPI::HighLowPart::LOWEST>(gatherIndexU32Reg, gatherIndexReg);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(gatherIndexU16Reg, gatherIndexU32Reg);
                    MicroAPI::DataCopyGather(xReg, xPtr, gatherIndexU16Reg, inputMaskReg);
                } else if constexpr (std::is_same<GATHER_INDEX_T, uint32_t>::value && std::is_same<INDEX_TYPE, int64_t>::value) {
                    MicroAPI::Pack<uint32_t, int64_t, MicroAPI::HighLowPart::LOWEST>(gatherIndexU32Reg, gatherIndexReg);
                    MicroAPI::DataCopyGather(xReg, xPtr, gatherIndexU32Reg, inputMaskReg);
                }
                // if constexpr (std::is_same<T1, bfloat16_t>::value) {
                //     MicroAPI::RegTensor<half> xHalfReg;
                //     MicroAPI::RegTensor<half> maxHalfReg;
                //     MicroAPI::Cast<half, T1, castTraitFp16ToHalf>(xHalfReg, xReg, inputMaskReg);
                //     MicroAPI::Cast<half, T1, castTraitFp16ToHalf>(maxHalfReg, maxReg, inputMaskReg);
                //     MicroAPI::ReduceMax(maxHalfReg, xHalfReg, inputMaskReg); // 找出当前vf内的最大值
                //     MicroAPI::Cast<T1, half, castTraitHalfToFp16>(xReg, xHalfReg, inputMaskReg);
                //     MicroAPI::Cast<T1, half, castTraitHalfToFp16>(maxReg, maxHalfReg, inputMaskReg);
                // } else {
                //     MicroAPI::ReduceMax(maxReg, xReg, inputMaskReg); // 找出当前vf内的最大值
                // }
                // MicroAPI::Duplicate(tmp1Reg, maxReg, inputMaskReg); // 广播该最大值到整个vf
                // MicroAPI::Compare<T1, AscendC::CMPMODE::EQ>(maxMaskReg, xReg, tmp1Reg, inputMaskReg); // 当前vf内的最大值
                MicroAPI::Compares<T1, AscendC::CMPMODE::EQ>(isMaxMaskReg, xReg, maxValue, inputMaskReg); // 当前vf内的最大值和max比较
                if constexpr (sizeof(T1) / siezof(INDEX_TYPE) == 1) {
                    MicroAPI::Select(maxIndexReg, gatherIndexReg, tmp2Reg, isMaxMaskReg); // 找出该vf内最大值在UB的索引值(如果该vf内的最大值不是该窗口的最大值则该mask是全0)
                    MicroAPI::ReduceMin(minMaxIndexReg, maxIndexReg, isMaxMaskReg); // 找出最大值在该vf内的最小索引
                    MicroAPI::Duplicate(tmp2Reg, minMaxIndexReg, inputMaskReg); // 广播最小索引
                    MicroAPI::Compare<INDEX_TYPE, AscendC::CMPMODE::LT>(isMaxMaskReg, tmp2Reg, saveIndexReg, inputMaskReg); // 对比保存的索引找出较小的索引
                    MicroAPI::Select(saveIndexReg, tmp2Reg, saveIndexReg, isMaxMaskReg); // 将索引的值保存到saveIndexReg
                else {
                    MicroAPI::MaskUnPack<MicroAPI::HighLowPart::LOWEST>(maxMaskReg, isMaxMaskReg);
                    MicroAPI::Select(maxIndexReg, gatherIndexReg, tmp2Reg, maxMaskReg); // 找出该vf内最大值在UB的索引值(如果该vf内的最大值不是该窗口的最大值则该mask是全0)
                    MicroAPI::ReduceMin(minMaxIndexReg, maxIndexReg, maxMaskReg); // 找出最大值在该vf内的最小索引
                    MicroAPI::Duplicate(tmp2Reg, minMaxIndexReg, inputMaskReg); // 广播最小索引
                    MicroAPI::Compare<INDEX_TYPE, AscendC::CMPMODE::LT>(maxMaskReg, tmp2Reg, saveIndexReg, inputMaskReg); // 对比保存的索引找出较小的索引
                    MicroAPI::Select(saveIndexReg, tmp2Reg, saveIndexReg, maxMaskReg); // 将索引的值保存到saveIndexReg
                }
            }
            MicroAPI::DataCopyUnAlign<INDEX_TYPE, MicroAPI::PostLiteral::POST_MODE_UPDATE>(indicesPtrOfst, saveIndexReg, ureg0);
            MicroAPI::DataCopyUnAlignPost(indicesPtrOfst, ureg0);
        }
        inputDim3 += tilingData_->wStride;
        if (inputDim3 >= tilingData_->wInDim) {
            inputDim3 = 0;
            inputDim2 += tilingData_->hStride;
        }
        if (inputDim2 >= tilingData_->hInDim) {
            inputDim2 = 0;
            inputDim1 += tilingData_->dStride;
        }
    }
    inAndOutQue_.FreeTensor<T1>(xlocal);
}

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::ComputeRealIndex(uint32_t kernelIdx) // 需要传入该核的循环次数loopNum
{
    LocalTensor<INDEX_TYPE> indicesLocal = indicesBuf_.Get<INDEX_TYPE>();
    __local_mem__ INDEX_TYPE* indicesPtr = (__local_mem__ INDEX_TYPE*)(indicesLocal.GetPhyAddr());
    uint32_t numD = (tilingData_->dInDim - tilingData_->dKernel) / tilingData_->dStride + 1;
    uint32_t numH = (tilingData_->hInDim - tilingData_->hKernel) / tilingData_->hStride + 1;
    uint32_t numW = (tilingData_->wInDim - tilingData_->wKernel) / tilingData_->wStride + 1;
    for (uint32_t i = 0; i < kernelNum_; i++) {
        uint32_t kernelIdxD = kernelIdx / (numH * numW);
        uint32_t kernelIdxH = kernelIdx % (numH * numW) / numW;
        uint32_t kernelIdxW = kernelIdx % numW;
        uint32_t maxIdxD = indicesPtr[i] / (tilingData_->hKernel * tilingData_->wKernel);
        uint32_t maxIdxH = (indicesPtr[i] % (tilingData_->hKernel * tilingData_->wKernel)) / tilingData_->wKernel;
        uint32_t maxIdxW = indicesPtr[i] % tilingData_->wKernel;
        uint32_t maxOnlyIdxD = kernelIdxD * tilingData_->dStride + maxIdxD;
        uint32_t maxOnlyIdxH = kernelIdxH * tilingData_->hStride + maxIdxH;
        uint32_t maxOnlyIdxW = kernelIdxW * tilingData_->wStride + maxIdxW;
        indicesPtr[i] = maxOnlyIdxD * tilingData_->hInDim * tilingData_->wInDim + maxOnlyIdxH * tilingData_->hInDim + maxOnlyIdxW;
        kernelIdx++;
    }
}

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::ScatterGrad(LocalTensor<T1> &gradLocal, LocalTensor<INDEX_TYPE> &indicesLocal)
{
    int64_t repeatNum = 0;
    LocalTensor<uint32_t> sortIndexLocal = sortIndexBuf_.Get<uint32_t>();
    LocalTensor<T1> yLocal = inAndOutQue_.AllocTensor<T1>();
    LocalTensor<INDEX_TYPE> indexSortedLocal = indexSortedBuf_.Get<INDEX_TYPE>();
    LocalTensor<T1> gradSortedLocal = gradSortedBuf_.Get<T1>();
    inAndOutQue_.EnQue<QuePosition::GM, QuePosition::VECOUT, T1>(yLocal);
    int64_t count = kernelNum_ * tilingData_->dKernel * tilingData_->hKernel * ubInputDim3_;
    AscendC::Duplicate<T1>(yLocal, T1(0.0), count); // kernelNum需要外面传进来，因为需要考虑尾数据，外部计算后传入
    bool isOverLap = 0;
    if (tilingData_->dStride < tilingData_->dKernel || tilingData_->hStride < tilingData_->hKernel || tilingData_->wStride < tilingData_->wKernel) {
        isOverLap = 1;
    }

    if (isOverLap) {
        AscendC::Sort<INDEX_TYPE, true, sortConfig>(indexLocal, sortIndexLocal, indexLocal, static_cast<uint32_t>(kernelNum_));
        for (uint32_t i = 0; i < kernelNum; i++) {
            gradSortedLocal(i) = gradLocal(sortIndexLocal(i));
        }
        for (uint32_t i = 1; i < kernelNum_; i++) {
            uint32_t j = 0;
            if (indexLocal(i - 1) == indexLocal(i)) {
                gradSortedLocal(i) += gradSortedLocal(i - 1);
                repeatNum++;
            } else {
                indexSortedLocal(j) = indexLocal(j);
                gradLocal(j) = gradSortedLocal(j);
                j++;
            }
        }
        auto indexLocalU32 = indexLocal.template ReinterpretCast<uint32_t>();
        AscendC::Scatter(yLocal, gradLocal, indexLocalU32, (uint32_t)0, kernelNum_ - repeatNum);
    } else {
        AscendC::Scatter(yLocal, gradLocal, indexLocalU32, (uint32_t)0, kernelNum_);
    }
}

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::PosAndBackProcess(int64_t loopNum, int64_t xOffset, int64_t maxOffset, int64_t maxOffsetDelta, int64_t xOffsetDelta, int64_t xDataLen,
                                                                                      int64_t maxDataLen, int64_t loop1Size, int64_t loop2Size)
{
    LocalTensor<T1> maxLocal = gradAndMaxBuf_.Get<T1>();
    LocalTensor<INDEX_TYPE> indicesLocal = indicesBuf_.Get<INDEX_TYPE>();
    LocalTensor<T1> gradLocal = gradAndMaxBuf_.Get<T1>();
    for (uint32_t j = 0; j < loopNum; j++) {
        CopyInX(xOffset, xDataLen, loop1Size, loop2Size);
        CopyInMax(maxOffset, maxDataLen, maxLocal);
        Compute(maxLocal, indicesLocal);
        CopyInGrad(maxOffset, maxDataLen, gradLocal);
        ScatterGrad(gradLocal, indicesLocal);
        CopyOut(xOffset, xDataLen, loop1Size, loop2Size);
        xOffset += xOffsetDelta;
        maxOffset += maxOffsetDelta;
    }
}

template <typename T1, typename INDEX_TYPE>
__aicore__ inline void MaxPool3DGradNCDHWBigKernel<T1, INDEX_TYPE>::Process()
{
    if (GetBlockIdx() >= tilingData_->usedCoreNum) {
        return;
    }

    int64_t xOffset = GetBlockIdx() * tilingData_->normalCoreProcessNum * tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim;
    int64_t xOffsetDelta = 0;
    int64_t maxOffsetDelta = 0;
    int64_t maxOffset = GetBlockIdx() * tilingData_->normalCoreProcessNum * tilingData_->dGrad * tilingData_->hGrad * tilingData_->wGrad;
    int64_t gradOffset = GetBlockIdx() * tilingData_->normalCoreProcessNum * tilingData_->dGrad * tilingData_->hGrad * tilingData_->wGrad;
    int64_t yOffset = GetBlockIdx() * tilingData_->normalCoreProcessNum * tilingData_->dInDim * tilingData_->hInDim * tilingData_->wInDim;
    int64_t dOffset = 0;
    int64_t hOffset = 0;
    int64_t wOffset = 0;
    int64_t ncNum = GetBlockIdx() == tilingData_->usedCoreNum ? tilingData_->tailCoreProcessNum : tilingData_->normalCoreProcessNum;
    int64_t loopNum = 0;
    int64_t copyKernelNum = 0;
    int64_t loop1Size = 0;
    int64_t loop2Size = 0;
    int64_t maxDataLen = 0;
    for (uint32_t i = 0; i < ncNum; i++) {
        if (tilingData_->normalKernelNum >= tilingData_->dKernelCount * tilingData_->hKernelCount * tilingData_->wKernelCount) {
            loopNum = 1;
            loop1Size = tilingData_->hInDim;
            loop2Size = tilingData_->dInDim;
            maxDataLen = tilingData_->dKernelCount * tilingData_->hKernelCount * tilingData_->wKernelCount;
            kernelNum_ = tilingData_->dKernelCount * tilingData_->hKernelCount * tilingData_->wKernelCount;
            ubInputDim2_ = tilingData_->hInDim;
            ubInputDim3_ = ops::CeilAlign(static_cast<int64_t>(tilingData_->wInDim * sizeof(T1)), blockSize_) / sizeof(T1);
            PosAndBackProcess(loopNum, xOffset, maxOffset, xOffsetDelta, maxOffsetDelta, tilingData_->wInDim, maxDataLen, loop1Size, loop2Size);
        } else if (tilingData_->normalKernelNum >= tilingData_->hKernelCount * tilingData_->wKernelCount) {
            int64_t copyDNum = tilingData_->normalKernelNum / (tilingData_->hKernelCount * tilingData_->wKernelCount);
            loopNum = CeilDivision(tilingData_->dKernelCount, copyDNum);
            xOffsetDelta = tilingData_->hInDim * tilingData_->wInDim * copyDNum * tilingData_->dStride;
            maxOffsetDelta = copyDNum * tilingData_->hKernelCount * tilingData_->wKernelCount;
            maxDataLen = copyDNum * tilingData_->hKernelCount * tilingData_->wKernelCount;
            loop1Size = tilingData_->hKernel;
            loop2Size = tilingData_->dKernel + (copyDNum - 1) * tilingData_->dStride;
            kernelNum_ = tilingData_->hKernelCount * tilingData_->wKernelCount * copyDNum;
            ubInputDim2_ = tilingData_->hInDim;
            ubInputDim3_ = ops::CeilAlign(static_cast<int64_t>(tilingData_->wInDim * sizeof(T1)), blockSize_) / sizeof(T1);
            PosAndBackProcess(loopNum, xOffset, maxOffset, xOffsetDelta, maxOffsetDelta, tilingData_->wInDim, maxDataLen, loop1Size, loop2Size);
        } else if (tilingData_->normalKernelNum >= tilingData_->wKernelCount) {
            int64_t copyHNum = tilingData_->normalKernelNum / tilingData_->wKernelCount;
            loopNum = CeilDivision(tilingData_->hKernelCount, copyHNum);
            xOffsetDelta = tilingData_->wInDim * copyHNum * tilingData_->hStride;
            maxOffsetDelta = copyHNum * tilingData_->wKernelCount;
            maxDataLen = copyHNum * tilingData_->wKernelCount;
            loop2Size = tilingData_->dKernel;
            kernelNum_ = tilingData_->wKernelCount * copyHNum;
            ubInputDim2_ = tilingData_->hKernel + (kernelNum_ - 1) * tilingData_->hStride;
            ubInputDim3_ = ops::CeilAlign(static_cast<int64_t>(tilingData_->wInDim * sizeof(T1)), blockSize_) / sizeof(T1);
            for (uint32_t j = 0; j < tilingData_->dKernelCount; j++) {
                loop1Size = tilingData_->hKernel + (copyHNum - 1) * tilingData_->hStride;
                PosAndBackProcess(loopNum, xOffset, maxOffset, xOffsetDelta, maxOffsetDelta, tilingData_->wInDim, maxDataLen, loop1Size, loop2Size);
                xOffset += tilingData_->hInDim * tilingData_->wInDim * tilingData_->dStride;
                maxOffset += tilingData_->hKernelCount * tilingData_->wKernelCount;
            }
        } else if (tilingData_->normalKernelNum < tilingData_->wKernelCount) {
            loopNum = CeilDivision(tilingData_->wKernelCount, tilingData_->normalKernelNum);
            xOffsetDelta = tilingData_->wKernel + (tilingData_->normalKernelNum - 1) * tilingData_->wStride;
            maxOffsetDelta = tilingData_->normalKernelNum;
            loop1Size = tilingData_->hKernel;
            loop2Size = tilingData_->dKernel;
            kernelNum_ = tilingData_->normalKernelNum;
            ubInputDim2_ = tilingData_->hKernel;
            ubInputDim3_ = tilingData_->wKernel + (kernelNum_ - 1) * tilingData_->wStride;
            for (uint32_t j = 0; j < tilingData_->dKernelCount; j++) {
                for (uint32_t k = 0; k < tilingData_->hKernelCount; k++) {
                    PosAndBackProcess(loopNum, xOffset, maxOffset, xOffsetDelta, maxOffsetDelta, xOffsetDelta, maxOffsetDelta, loop1Size, loop2Size);
                    xOffset += tilingData_->wInDim * tilingData_->hStride;
                    maxOffset += tilingData_->wKernelCount;
                }
                xOffset += tilingData_->hInDim * tilingData_->wInDim * tilingData_->dStride;
            }
        }
    }
}

} // namespace
#endif // MAX_POOL3D_GRAD_BIG_KERNEL_H_ 