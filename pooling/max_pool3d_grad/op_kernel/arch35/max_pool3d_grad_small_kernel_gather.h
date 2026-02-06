/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_small_kernel_gather.h
 * \brief
 */
#ifndef MAX_POOL3D_GRAD_SMALL_KERNEL_GATHER_H_
#define MAX_POOL3D_GRAD_SMALL_KERNEL_GATHER_H_

namespace MaxPool3DSmallKernelGatherNameSpace {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
class Pool3DGradGatherKernel
{
public:
    __aicore__ inline Pool3DGradGatherKernel(TPipe& pipeIn, const Pool3DGradNCDHWTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData) {}
    __aicore__ inline void op.Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void op.Process();

private:
    TPipe& pipe_;
    const Pool3DGradNCDHWTilingData& tilingData_;

    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECCALC, BUFFER_NUM> argmaxQue_;
    TBuf<TPosition::VECCALC> inputCalcBuff_;

    GlobalTensor<TYPE_ORIG_X> origXGm_;

    uint32_t blockIdx_ = 0;
    int64_t highAxisActual_ = 0;
    int64_t dOutputReal_ = 0;
    int64_t hOutputReal_ = 0;
    int64_t wOutputReal_ = 0;
    int64_t curCoreProcessNum_ = 0;
    int64_t dInputActualPad_ = 0;
    int64_t hInputActualPad_ = 0;
    int64_t wInputActualPad_ = 0;
    int64_t wInputActualAlignedPad_ = 0;
    int64_t frontOffsetToInputFront_ = 0;
    int64_t backOffsetToInputBack_ = 0;
    int64_t leftOffsetToInputLeft_ = 0;
    int64_t rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0;
    int64_t downOffsetToInputDown_ = 0;

    int64_t highAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    int64_t highInputOffset_ = 0;
    int64_t dInputOffset_ = 0;
    int64_t hInputOffset_ = 0;
    int64_t wInputOffset_ = 0;

    int64_t dInputActualNoPad_ = 0;
    int64_t hInputActualNoPad_ = 0;
    int64_t wInputActualNoPad_ = 0;
    int64_t wOutputActualAligned_ = 0;

    bool IS_PAD = false;

    constexpr static int32_t blockSize_ = platform::GetUbBlockSize();
    
    constexpr static int64_t maxDataNumOneBlock_ =
        blockSize_ / sizeof(T1) >= blockSize_ / sizeof(T2) ? blockSize_ / sizeof(T1) : blockSize_ / sizeof(T2);
    constexpr static uint16_t vlT2_ = platform::GetVRegSize() / sizeof(T2);
    constexpr static uint16_t vlT1_ = platform::GetVRegSize() / sizeof(T1);
};

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::Init(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y)
{
    IS_PAD = tilingData_.padD != 0 || tilingData_.padH != 0 || tilingData_.padW != 0;

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }
    curCoreProcessNum_ =
        (blockIdx_ + 1 == tilingData_.usedCoreNum) ? tilingData_.tailCoreProcessNum : tilingData_.normalCoreProcessNum;

    origXGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)orig_x);

    pipe_.InitBuffer(inputQue_, BUFFER_NUM, tilingData_.inputBufferSize);
    if constexpr (IS_PAD == 1) {
        pipe_.InitBuffer(inputCalcBuff_, tilingData_.inputBufferSize);
    }
    pipe_.InitBuffer(argmaxQue_, BUFFER_NUM, tilingData_.argmaxBufferSize);
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::Process()
{
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum); 
        ProcessEachLoop();
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::ScalarCompute(int64_t loopNum)
{
    // dhw = d总块数 * h总块数 * w总块数 一个完整的 D切片 里，包含了多少个小块
    int64_t d_h_w_outer = tilingData_.dOutputOuter * tilingData_.hOutputOuter * tilingData_.wOutputOuter;
    // hw = h总块数 * w总块数 一个完整的 D切片 里，包含了多少个小块
    int64_t h_w_outer = tilingData_.hOutputOuter * tilingData_.wOutputOuter;
    // w = w总块数 一个完整的 H行 里，包含了多少个小块
    int64_t w_outer = tilingData_.wOutputOuter;
    // 全局第几块的索引
    int64_t baseBlockIdx = blockIdx_ * tilingData_.normalCoreProcessNum + loopNum;
    // 是第几个nc
    highAxisIndex_ = baseBlockIdx / d_h_w_outer;
    // 当前是否是nc最后一个块 启用Taiil大小
    highAxisActual_ =
        highAxisIndex_ == (tilingData_.highAxisOuter - 1) ? tilingData_.highAxisTail : tilingData_.highAxisInner;
    // 去掉了 NC 的影响，只看剩下的 D,H,W 还有多少块
    int64_t base_mod_dhw = baseBlockIdx - (baseBlockIdx / d_h_w_outer) * d_h_w_outer;
    // 用剩下的块数除以一个 D 切片的大小 (H*W) 在D轴的第几段
    dAxisIndex_ = base_mod_dhw / h_w_outer;
    // 同样判断是否是最后一个 D 块，决定是用 Inner 还是 Tail。
    dOutputReal_ = dAxisIndex_ == (tilingData_.dOutputOuter - 1) ? tilingData_.dOutputTail : tilingData_.dOutputInner;
    // 去掉 D 的影响，只看剩下的 H, W还有多少块
    int64_t tempTail = baseBlockIdx - (baseBlockIdx / h_w_outer) * h_w_outer;
    // 在H轴的第几段 除以 W 维度的宽度
    hAxisIndex_ = tempTail / w_outer;
    // H 的具体长度
    hOutputReal_ = hAxisIndex_ == (tilingData_.hOutputOuter - 1) ? tilingData_.hOutputTail : tilingData_.hOutputInner;
    // 最后剩下的余数，就是 W 维度的索引
    wAxisIndex_ = tempTail - (tempTail / w_outer) * w_outer;
    // w的长度
    wOutputReal_ = wAxisIndex_ == (tilingData_.wOutputOuter - 1) ? tilingData_.wOutputTail : tilingData_.wOutputInner;

    // ------
    // 将计算出的实际 W 长度 (wOutputReal_) 向上取整到 maxDataNumOneBlock_ 的倍数
    wOutputActualAligned_ = CeilDivision(wOutputReal_, maxDataNumOneBlock_) * maxDataNumOneBlock_;
    // 感受野反算 为了算出 output 这么大的区域，需要 input 提供多大的视野
    // 计算 D 维度需要的输入大小
    dInputActualPad_ =
        (dOutputReal_ - 1) * tilingData_.dStride + (tilingData_.dKernel - 1) * tilingData_.dDilation + 1;
    // 计算 H 维度需要的输入大小
    hInputActualPad_ =
        (hOutputReal_ - 1) * tilingData_.hStride + (tilingData_.hKernel - 1) * tilingData_.hDilation + 1;
    // 计算 W 维度需要的输入大小
    wInputActualPad_ =
        (wOutputReal_ - 1) * tilingData_.wStride + (tilingData_.wKernel - 1) * tilingData_.wDilation + 1;
    // 输入的 W 维度也需要对齐
    wInputActualAlignedPad_ = CeilDivision(wInputActualPad_, blockSize_ / sizeof(T1)) * (blockSize_ / sizeof(T1));

    // ------ 为什么要乘以stride 因为根据输出推算输入的起点
    // 计算一个完整的 D*H*W 空间平面有多少个元素
    int64_t inputPlaneSize =  tilingData_.dInput * tilingData_.hInput * tilingData_.wInput;
    // nc 这块nc在全局小块的索引 = 当前是第几个NC块 * nc块的长度 * nc中有多少小块
    highInputOffset_ = highAxisIndex_ * tilingData_.highAxisInner * inputPlaneSize;
    // d 这块d在全局d轴的索引 当前是第几个D块 * d块的长度 * Stride * H*W平面块数
    dInputOffset_ = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride * tilingData_.hInput * tilingData_.wInput;
    // h 这块h在全局h轴的索引 当前是第几个H块 * h块的长度 * Stride * W宽
    hInputOffset_ = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride * tilingData_.wInput;
    // w 这块w在全局w轴的索引 当前是第几个W块 * 每个W块输出宽度 * Stride
    wInputOffset_ = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride;

    // ------
    if constexpr (IS_PAD == 1) {
        int64_t tRelBoundDistance =
            hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride - tilingData_.padTop;
        int64_t dRelBoundDistance = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride +
                                       (hOutputReal_ - 1) * tilingData_.hStride + tilingData_.hKernel -
                                       tilingData_.hInput - tilingData_.padTop;
        int64_t lRelBoundDistance =
            wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride - tilingData_.padLeft;
        int64_t rRelBoundDistance = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride +
                                       (wOutputReal_ - 1) * tilingData_.wStride + tilingData_.wKernel -
                                       tilingData_.wInput - tilingData_.padLeft;
        int64_t frontRelBoundDistance =
            dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride - tilingData_.padFront;
        int64_t backRelBoundDistance = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride +
                                       (dOutputReal_ - 1) * tilingData_.dStride + tilingData_.dKernel -
                                       tilingData_.dInput - tilingData_.padFront;
        leftOffsetToInputLeft_ = lRelBoundDistance >= 0 ? 0 : -lRelBoundDistance;
        rightOffsetToInputRight_ = rRelBoundDistance >= 0 ? rRelBoundDistance : 0;
        topOffsetToInputTop_ = tRelBoundDistance >= 0 ? 0 : -tRelBoundDistance;
        downOffsetToInputDown_ = dRelBoundDistance >= 0 ? dRelBoundDistance : 0;
        frontOffsetToInputFront_ = frontRelBoundDistance >= 0 ? 0 : -frontRelBoundDistance;
        backOffsetToInputBack_ = backRelBoundDistance >= 0 ? backRelBoundDistance : 0;
        dInputActualNoPad_ = dInputActualPad_ - frontOffsetToInputFront_ - backOffsetToInputBack_;
        hInputActualNoPad_ = hInputActualPad_ - topOffsetToInputTop_ - downOffsetToInputDown_;
        wInputActualNoPad_ = wInputActualPad_ - leftOffsetToInputLeft_ - rightOffsetToInputRight_;

        dInputOffset_ = frontOffsetToInputFront_ == 0 ? dInputOffset_ - tilingData_.padFront * tilingData_.hInput * tilingData_.wInput : 0;
        hInputOffset_ = topOffsetToInputTop_ == 0 ? hInputOffset_ - tilingData_.padTop * tilingData_.wInput : 0;
        wInputOffset_ = leftOffsetToInputLeft_ == 0 ? wInputOffset_ - tilingData_.padLeft : 0;
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::CopyIn()
{
    LocalTensor<TYPE_ORIG_X> xLocal = inputQue_.AllocTensor<TYPE_ORIG_X>();
    int64_t xGmOffset = highInputOffset_ + dInputOffset_ + hInputOffset_ + wInputOffset_;

    LoopModeParams loopModeParamsT1;
    
    if constexpr(IS_PAD == 1){
        int64_t wInputActualAlignedNoPad = CeilDivision(wInputActualNoPad_, blockSize_ / sizeof(TYPE_ORIG_X)) * (blockSize_ / sizeof(TYPE_ORIG_X));
        loopModeParamsT1.loop1Size = highAxisActual_;
        loopModeParamsT1.loop2Size = dInputActualNoPad_;
        loopModeParamsT1.loop1SrcStride = tilingData_.dInput * tilingData_.hInput * tilingData_.wInput * sizeof(TYPE_ORIG_X); 
        loopModeParamsT1.loop2SrcStride = tilingData_.hInput * tilingData_.wInput * sizeof(TYPE_ORIG_X);
        loopModeParamsT1.loop1DstStride = dInputActualNoPad_ * hInputActualNoPad_ * wInputActualAlignedNoPad * sizeof(TYPE_ORIG_X);
        loopModeParamsT1.loop2DstStride = hInputActualNoPad_ * wInputActualAlignedNoPad * sizeof(TYPE_ORIG_X);
    }else {
        loopModeParamsT1.loop1Size = highAxisActual_;
        loopModeParamsT1.loop2Size = dInputActualPad_;
        loopModeParamsT1.loop1SrcStride = tilingData_.dInput * tilingData_.hInput * tilingData_.wInput * sizeof(TYPE_ORIG_X);
        loopModeParamsT1.loop2SrcStride = tilingData_.hInput * tilingData_.wInput * sizeof(TYPE_ORIG_X);
        loopModeParamsT1.loop1DstStride = dInputActualPad_ * hInputActualPad_ * wInputActualAlignedPad_ * sizeof(TYPE_ORIG_X);
        loopModeParamsT1.loop2DstStride = hInputActualPad_ * wInputActualAlignedPad_ * sizeof(TYPE_ORIG_X);
    }

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyPadExtParams<TYPE_ORIG_X> paramsT1 = {false, 0, 0, 0};
    DataCopyExtParams copyOutParamT1;
    if constexpr (IS_PAD == 1) { 
        copyOutParamT1.blockCount = static_cast<uint16_t>(hInputActualNoPad_); 
        copyOutParamT1.blockLen = static_cast<uint32_t>(wInputActualNoPad_ * sizeof(TYPE_ORIG_X));
        copyOutParamT1.srcStride = static_cast<uint32_t>((tilingData_.wInput - wInputActualNoPad_) * sizeof(TYPE_ORIG_X));
        copyOutParamT1.dstStride = 0;
        copyOutParamT1.rsv = 0;
    } else {
        copyOutParamT1.blockCount = static_cast<uint16_t>(hInputActualPad_); 
        copyOutParamT1.blockLen = static_cast<uint32_t>(wInputActualPad_ * sizeof(TYPE_ORIG_X)); 
        copyOutParamT1.srcStride = static_cast<uint32_t>((tilingData_.wInput - wInputActualPad_) * sizeof(TYPE_ORIG_X));
        copyOutParamT1.dstStride = 0;
        copyOutParamT1.rsv = 0;
    }
    DataCopyPad(xLocal, xGm_[xGmOffset], copyOutParamT1, paramsT1);
    inputQue_.EnQue(xLocal);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::ProcessW(
    __local_mem__ T1* computeAddr, __local_mem__ T1* maxValueAddr, int32_t hOffset, uint16_t wStrideOffset, uint16_t hInputActualPad,
    MicroAPI::RegTensor<int32_t>& indexReg, uint16_t dKernel, uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem,
    int32_t outputOffset, MicroAPI::RegTensor<int32_t>& maxIndexReg, uint32_t dDilation ,uint32_t hDilation, uint32_t wDilation)
{
    MicroAPI::RegTensor<int32_t> indexWithOffset;
    MicroAPI::RegTensor<T1> calcReg;
    MicroAPI::RegTensor<int32_t> calcMaxIndexReg;
    uint32_t maskCount = repeatElem;

    MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg gatherMask = MicroAPI::UpdateMask<T1>(maskCount);
    MicroAPI::RegTensor<T1> maxReg; 
    MicroAPI::MaskReg neMask;
    MicroAPI::MaskReg gtMask;
    MicroAPI::MaskReg tmpMask;
    MicroAPI::UnalignReg u0;

    __local_mem__ T1* maxValueAddrLocal = maxValueAddr + outputOffset;
    SetNegInfReg<T1>(maxReg);
    MicroAPI::Adds(maxIndexReg, indexReg, hOffset, allMaskU32);

    for (uint16_t d = 0; d < dKernel; d++) {
        for (uint16_t i = 0; i < hKernel; i++) {
            for (uint16_t j = 0; j < wKernel; j++) {
                int32_t relIndex = d * hInputActualPad * wStrideOffset * dDilation  + i * wStrideOffset * hDilation + j * wDilation;
                int32_t offset = static_cast<int32_t>(hOffset + relIndex);
                MicroAPI::Adds(indexWithOffset, indexReg, offset, allMaskU32);
                if constexpr (std::is_same<T1, float>::value) {
                    // 32位索引抓取
                    MicroAPI::DataCopyGather(calcReg, computeAddr, (MicroAPI::RegTensor<uint32_t>&)indexWithOffset,
                                            gatherMask);
                } else {
                    // Float16/BF16 
                    MicroAPI::RegTensor<uint16_t> indexConvert;
                    MicroAPI::Pack(indexConvert, indexWithOffset);
                    MicroAPI::DataCopyGather(calcReg, computeAddr, indexConvert, gatherMask);
                }
                // 当前值是否大于已知最大值
                MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, calcReg, maxReg, gatherMask);
                // 是否等于自身
                MicroAPI::Compare<T1, CMPMODE::NE>(neMask, calcReg, calcReg, gatherMask);
                // 如果更大值OR是NaN 
                MicroAPI::MaskOr(gtMask, gtMask, neMask, gatherMask);
                // 更新索引
                if constexpr (sizeof(int32_t) / sizeof(T1) == 1) {
                    MicroAPI::Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
                } else {
                    MicroAPI::MaskUnPack(tmpMask, gtMask);
                    MicroAPI::Select(maxIndexReg, indexWithOffset, maxIndexReg, tmpMask);
                }
                // 最大值给 maxReg = max(maxReg, calcReg)
                MicroAPI::Max(maxReg, maxReg, calcReg, gatherMask);
            }
        }
    }
    // 结果写回
    // MicroAPI::DataCopyUnAlign(maxValueAddrLocal, maxReg, u0, repeatElem);
    // MicroAPI::DataCopyUnAlignPost(maxValueAddrLocal, u0, 0);    // 提交拷贝
    return;
}


template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::ConvertIndexWithoutPadAlign(
    MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, uint32_t hInputActualPad, T2 left, T2 wInput, T2 hIndexBase, T2 hInput,T2 dIndexBase,
    MicroAPI::RegTensor<T2>& dstReg, int32_t ncInputOffset)
{
    MicroAPI::RegTensor<T2> hIndexReg;
    MicroAPI::RegTensor<T2> dIndexReg;
    MicroAPI::RegTensor<int32_t> constReg;
    MicroAPI::RegTensor<int32_t> t3Reg;
    MicroAPI::RegTensor<int32_t> divResultReg;
    MicroAPI::RegTensor<int32_t> t1Reg;
    MicroAPI::RegTensor<int32_t> t2Reg;
    MicroAPI::RegTensor<T2> divResultRegUnpack;
    MicroAPI::RegTensor<T2> dIndexRegUnpack;
    MicroAPI::RegTensor<T2> wIndexReg;
    MicroAPI::RegTensor<int32_t> wIndexRegUnpack;
    MicroAPI::RegTensor<T2> zeroReg;
    MicroAPI::MaskReg negInfMask;
    MicroAPI::MaskReg allMaskB32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg allMaskT2 = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(constReg, static_cast<int32_t>(wStrideOffset));
    MicroAPI::Duplicate(t3Reg, static_cast<int32_t>(wStrideOffset * hInputActualPad));
    MicroAPI::Duplicate(zeroReg, static_cast<T2>(0));
    MicroAPI::Adds(srcReg, srcReg, -ncInputOffset, allMaskB32);
    MicroAPI::Div(t1Reg, srcReg, t3Reg, allMaskB32);
    MicroAPI::Muls(t2Reg, t1Reg, static_cast<int32_t>(-1 * wStrideOffset * hInputActualPad), allMaskB32);
    MicroAPI::Add(t2Reg, srcReg, t2Reg, allMaskB32);
    MicroAPI::Div(divResultReg, t2Reg, constReg, allMaskB32);
    MicroAPI::Mul(t3Reg, divResultReg, constReg, allMaskB32);
    MicroAPI::Sub(wIndexRegUnpack, t2Reg, t3Reg, allMaskB32);
    if constexpr (std::is_same<T2, int64_t>::value) {
        MicroAPI::UnPack(dIndexRegUnpack, t1Reg);
        MicroAPI::UnPack(divResultRegUnpack, divResultReg);
        MicroAPI::UnPack(wIndexReg, wIndexRegUnpack);
        MicroAPI::Adds(dIndexReg, dIndexRegUnpack, dIndexBase, allMaskT2);
        MicroAPI::Adds(hIndexReg, divResultRegUnpack, hIndexBase, allMaskT2);
        MicroAPI::Adds(wIndexReg, wIndexReg, left, allMaskT2);
    } else {
        MicroAPI::Adds(dIndexReg, t1Reg, dIndexBase, allMaskB32);
        MicroAPI::Adds(hIndexReg, divResultReg, hIndexBase, allMaskB32);
        MicroAPI::Adds(wIndexReg, wIndexRegUnpack, left, allMaskB32);
    }
    if constexpr (IS_PAD == 1) {
        MicroAPI::Compare<T2, CMPMODE::LT>(negInfMask, dIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(dIndexReg, zeroReg, dIndexReg, negInfMask);
        MicroAPI::Compare<T2, CMPMODE::LT>(negInfMask, hIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(hIndexReg, zeroReg, hIndexReg, negInfMask);
        MicroAPI::Compare<T2, CMPMODE::LT>(negInfMask, wIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(wIndexReg, zeroReg, wIndexReg, negInfMask);
    }
    MicroAPI::Muls(dIndexReg, dIndexReg, (wInput * hInput), allMaskT2);
    MicroAPI::Muls(hIndexReg, hIndexReg, wInput, allMaskT2);
    MicroAPI::Add(dstReg, hIndexReg, dIndexReg, allMaskT2);
    MicroAPI::Add(dstReg, dstReg, wIndexReg, allMaskT2);
    return;
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::SingleRowGather(__local_mem__ T1* computeAddr,
                                                                                        __local_mem__ T1* maxValueAddr,
                                                                                        __local_mem__ T2* argmaxAddr)
{

    uint16_t loopW = wOutputReal_ / vlT2_;
    uint16_t repeatsElem = vlT2_;  
    uint16_t tailRepeatsElem = wOutputReal_ - loopW * vlT2_;
    uint16_t dKernel = tilingData_.dKernel;
    uint16_t hKernel = tilingData_.hKernel;
    uint16_t wKernel = tilingData_.wKernel;
    if (tailRepeatsElem == 0) {
        loopW = loopW - 1;
        tailRepeatsElem = repeatsElem;
    }

    uint32_t dStride = tilingData_.dStride;
    uint32_t hStride = tilingData_.hStride;
    uint32_t wStride = tilingData_.wStride;

    T2 dIndexBase = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride - tilingData_.padFront;
    T2 left = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride - tilingData_.padLeft;
    T2 wInput = tilingData_.wInput;
    T2 hInput = tilingData_.hInput;
    T2 hIndexBase = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride - tilingData_.padTop;

    uint32_t highAxisActual = highAxisActual_;
    uint32_t dOutputActual = dOutputReal_;
    uint32_t hOutputActual = hOutputReal_;
    uint32_t wOutputActual = wOutputReal_;

    uint32_t dInputActualPad = dInputActualPad_;
    uint32_t hInputActualPad = hInputActualPad_;
    uint32_t wInputActualAlignedPad = wInputActualAlignedPad_;
    uint32_t wOutputActualAligned = wOutputActualAligned_;

    uint32_t dDilation = tilingData_.dDilation;
    uint32_t hDilation = tilingData_.hDilation;
    uint32_t wDilation = tilingData_.wDilation;

    for (uint16_t nc = 0; nc < static_cast<uint16_t>(highAxisActual); nc++) {
        for(uint16_t dLoop = 0; dLoop < static_cast<uint16_t>(dOutputActual); dLoop++){
            for (uint16_t hLoop = 0; hLoop < static_cast<uint16_t>(hOutputActual); hLoop++) {
                __VEC_SCOPE__
                {
                    MicroAPI::RegTensor<int32_t> indexReg;  // 存放滑窗内相对索引
                    MicroAPI::RegTensor<int32_t> maxIndexReg;   // 存在找到的最大值的相对索引
                    MicroAPI::RegTensor<T2> maxIndexConvertReg; // 存放转换后的全局索引
                    MicroAPI::UnalignReg u1;  // 非对齐拷贝的辅助寄存器
                    // Arrange生成 保存在indexReg中
                    MicroAPI::Arange(indexReg, static_cast<int32_t>(0));
                    MicroAPI::MaskReg preg = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::ALL>();
                    // 抓取间隔数据
                    MicroAPI::Muls(indexReg, indexReg, static_cast<int32_t>(wStride), preg);
                    // 输入Buffer偏移
                    int32_t ncInOffset = nc * dInputActualPad * hInputActualPad * wInputActualAlignedPad;
                    // 输出Buffer偏移
                    int32_t ncOutOffset = nc * dOutputActual * hOutputActual * wOutputActual;
                    // Argmax输出指针偏移
                    int32_t vfMaxAddrOffset = ncOutOffset +  dLoop * hOutputActual * wOutputActual  + hLoop * wOutputActual;
                    __local_mem__ T2* argmaxAddrLocal = argmaxAddr + vfMaxAddrOffset;
                    // w轴循环
                    for (uint16_t wLoop = 0; wLoop < loopW; wLoop++) {
                        // 在InputBuffer中的起始偏移
                        int32_t wOffset =
                            ncInOffset + dLoop * dStride * hInputActualPad * wInputActualAlignedPad + hLoop * wInputActualAlignedPad * hStride 
                            + wLoop * repeatsElem * wStride;
                        // w向量块在OutputBuffer中的起始偏移
                        int32_t wOutOffset =
                            ncOutOffset + dLoop * hOutputActual * wOutputActual  + hLoop * wOutputActual + wLoop * repeatsElem;
                        // gather数据 maxpool计算 得到局部索引 maxIndexReg
                        ProcessW(computeAddr, maxValueAddr, wOffset, wInputActualAlignedPad, hInputActualPad, 
                                indexReg, dKernel ,hKernel, wKernel,repeatsElem, 
                                wOutOffset, maxIndexReg, dDilation, hDilation, wDilation);
                        // 局部索引转换为全局线性索引 maxIndexConvertReg
                        ConvertIndexWithoutPadAlign(maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput, dIndexBase,
                                                    maxIndexConvertReg, ncInOffset);
                        // 计算好的索引写出到结果
                        MicroAPI::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, repeatsElem);
                        MicroAPI::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
                    }
                    // 尾块处理
                    int32_t wOffsetTail =
                            ncInOffset + dLoop * dStride * hInputActualPad * wInputActualAlignedPad + hLoop * wInputActualAlignedPad * hStride 
                            + loopW * repeatsElem * wStride;
                    int32_t wOutOffsetTail =
                        ncOutOffset + dLoop * hOutputActual * wOutputActual + hLoop * wOutputActual + loopW * repeatsElem;
                    // 调用计算剩余元素
                    ProcessW(computeAddr, maxValueAddr, wOffsetTail, wInputActualAlignedPad, hInputActualPad, indexReg, dKernel, hKernel, wKernel,
                            tailRepeatsElem, wOutOffsetTail, maxIndexReg, dDilation, hDilation, wDilation);
                    // 索引转换
                    ConvertIndexWithoutPadAlign(maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput, dIndexBase,
                                                maxIndexConvertReg, ncInOffset);
                    // 结果写回
                    MicroAPI::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, tailRepeatsElem);
                    MicroAPI::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0); 
                }
            }
        }
    }
    return;
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::DupBufferNegInf(__local_mem__ T1* dstAddr,
                                                                                        uint32_t repeatElm,
                                                                                        uint16_t loop, uint32_t tail)
{
    MicroAPI::RegTensor<T1> v0;
    SetNegInfReg<T1>(v0);
    MicroAPI::MaskReg preg = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::ALL>();
    uint32_t maskCount = tail;
    for (uint16_t i = 0; i < loop; i++) {
        MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
    }
    preg = MicroAPI::UpdateMask<T1>(maskCount);
    MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::CopyToCalcBuffer(
    __local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr, uint16_t batch,uint16_t deps ,uint16_t rows, uint16_t loopCols,
    uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcDepStride,uint32_t srcRowStride, 
    uint32_t dstBatchStride, uint32_t dstDepStride, uint32_t dstRowStride, uint32_t dstDepOffset, uint32_t dstRowOffset, uint32_t dstColOffset)
{
    MicroAPI::RegTensor<T1> v0;
    MicroAPI::UnalignReg u0;
    for (uint16_t i = 0; i < batch; i++) {
        for (uint16_t t = 0; t < deps; t++) {
            for (uint16_t j = 0; j < rows; j++) {
                __local_mem__ T1* curSrcAddr = srcAddr + i * srcBatchStride + t * srcDepStride + j * srcRowStride;
                __local_mem__ T1* curDstAddr =
                    dstAddr + i * dstBatchStride + (t + dstDepOffset) * dstDepStride +(j + dstRowOffset) * dstRowStride + dstColOffset;
                for (uint16_t k = 0; k < loopCols; k++) {
                    MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(v0, curSrcAddr, repeatElm);
                    MicroAPI::DataCopyUnAlign(curDstAddr, v0, u0, repeatElm);
                }
                MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(v0, curSrcAddr, repeatElm);
                MicroAPI::DataCopyUnAlign(curDstAddr, v0, u0, tailCols);
                MicroAPI::DataCopyUnAlignPost(curDstAddr, u0, 0);
            }
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::DupAndCopyToCalcBuffer(
    __local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr)
{
    uint16_t loopCols = wInputActualNoPad_ / vlT1_;
    uint16_t tailCols = wInputActualNoPad_ - loopCols * vlT1_;
    uint32_t wInputActualNoPadAlign =
        CeilDivision(wInputActualNoPad_, blockSize_ / sizeof(T1)) * blockSize_ / sizeof(T1);
    uint32_t totalInputPad = tilingData_.highAxisInner * dInputActualPad_ * hInputActualPad_ * wInputActualAlignedPad_;
    uint16_t loopDup = totalInputPad / vlT1_;
    uint32_t tailDup = totalInputPad - loopDup * vlT1_;
    uint32_t dstDepOffset = frontOffsetToInputFront_;
    uint32_t dstRowOffset = topOffsetToInputTop_;
    uint32_t dstColOffset = leftOffsetToInputLeft_;
    uint32_t srcDepStride =  hInputActualNoPad_ * wInputActualNoPadAlign;
    uint32_t srcBatchStride = dInputActualNoPad_ * hInputActualNoPad_ * wInputActualNoPadAlign;
    uint32_t dstDepStride =  hInputActualPad_ * wInputActualAlignedPad_;
    uint32_t dstBatchStride = dInputActualPad_ * hInputActualPad_ * wInputActualAlignedPad_;
    __VEC_SCOPE__
    {
        DupBufferNegInf(dstAddr, vlT1_, loopDup, tailDup);
        CopyToCalcBuffer(dstAddr, srcAddr, highAxisActual_, dInputActualNoPad_,hInputActualNoPad_, loopCols, 
                        tailCols, vlT1_, srcBatchStride, srcDepStride, wInputActualNoPadAlign, 
                        dstBatchStride, dstDepStride, wInputActualAlignedPad_,dstDepOffset,dstRowOffset, dstColOffset);
    }
    return;
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::Compute()
{
    LocalTensor<T1> inputLocal = inputQue_.DeQue<T1>();
    LocalTensor<T1> caclBuffLocal;
    __local_mem__ T1* inputBuffAddr;
    __local_mem__ T1* inputQueAddr = (__local_mem__ T1*)inputLocal.GetPhyAddr();
    __local_mem__ T1* computeAddr = inputQueAddr;
    if constexpr (IS_PAD == 1) {
        caclBuffLocal = inputCalcBuff_.Get<T1>();
        inputBuffAddr = (__local_mem__ T1*)caclBuffLocal.GetPhyAddr();
        DupAndCopyToCalcBuffer(inputBuffAddr, inputQueAddr);
        computeAddr = inputBuffAddr;
    }
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    if (wOutputReal_ * RATIO > vlT2_) {
        SingleRowGather(computeAddr, maxValueAddr, argmaxAddr);
    } else if (hOutputReal_ * wOutputReal_ * RATIO > vlT2_) {
        MultiRowGather(computeAddr, maxValueAddr, argmaxAddr);
    } else if( dOutputReal_ * hOutputReal_ * wOutputReal_ * RATIO > vlT2_){
        MultiDepGather(computeAddr, maxValueAddr, argmaxAddr);
    }else {
        MultiNcGather(computeAddr, maxValueAddr, argmaxAddr);
    }

    inputQue_.FreeTensor(inputLocal);
    argmaxQue_.EnQue(argmaxLocal);
    return;
}

template <typename TYPE_ORIG_X, typename TYPE_ORIG_Y, typename TYPE_GRADS, typename TYPE_Y>
__aicore__ inline void Pool3DGradGatherKernel<TYPE_ORIG_X, TYPE_ORIG_Y, TYPE_GRADS, TYPE_Y>::ProcessEachLoop()
{
    CopyIn();
    Compute();
}

} // namespace MaxPool3DSmallKernelGatherNameSpace
#endif // MAX_POOL3D_GRAD_SMALL_KERNEL_GATHER_H_
