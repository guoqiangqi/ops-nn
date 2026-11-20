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
 * \file pool3d_grad_ksize_one_kernel.h
 * \brief MaxPool3DGrad ksize=1 (kD=kH=kW=1) 专用 kernel (NCDHW), 复用 small kernel 轴切块.
 *        stride==1: 扁平拷贝; stride>1: strided scatter (W/H·W/D·H·W/NC·D·H·W 四分发).
 *        无需 orig_x / orig_y / argmax buffer.
 */

#ifndef POOL3D_GRAD_KSIZE_ONE_KERNEL_H_
#define POOL3D_GRAD_KSIZE_ONE_KERNEL_H_

#include "kernel_operator.h"
#include "pool3d_grad_struct_common.h"
#include "../pool_3d_common/arch35/pool_3d_grad_kernel_base.h"
#include "pool_utils/arch35/index/pool_grad_nchw_scatter_index.h"

namespace Pool3DGradKsizeOneNameSpace {
using namespace AscendC;
using namespace Pool3DGradNameSpace;
using namespace Pool3DGradCommon;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_BYTES = 32; // UB/DataBlock 32 字节, 架构不变量

// 整数除法封装: fp32 用 magic number 快速除法, fp16 用原生 Div (索引 16-bit 不适用 magic 除)
template <typename T, typename RegIdxT>
__simd_callee__ inline void DivIndex(Reg::RegTensor<RegIdxT>& res, Reg::RegTensor<RegIdxT>& src, RegIdxT divisor,
                                     uint32_t magic, int16_t shift, Reg::MaskReg& mask)
{
    if constexpr (sizeof(T) == 4) {
        Reg::RegTensor<uint32_t> magicReg;
        Reg::RegTensor<uint32_t> resU32;
        Reg::Duplicate(magicReg, magic);
        PoolUtils::Index::FastDivImplVF(resU32, (Reg::RegTensor<uint32_t>&)src, magicReg, shift, mask);
        res = (Reg::RegTensor<RegIdxT>&)resU32;
    } else {
        Reg::RegTensor<RegIdxT> divisorReg;
        Reg::Duplicate(divisorReg, divisor);
        Reg::Div(res, src, divisorReg, mask);
    }
}

template <typename T>
class Pool3DGradKsizeOne : public Pool3DGradNcdhwKernelBase {
public:
    __aicore__ inline Pool3DGradKsizeOne(TPipe& pipe, const Pool3DGradNCDHWTilingData& tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyInGrad();
    __aicore__ inline void LoadGrad1D(LocalTensor<T>& gradLocal, int64_t gmOff, uint16_t elems, uint32_t ubElemOff);
    __aicore__ inline void Backward();
    __aicore__ inline void CopyOut();
    __aicore__ inline void ProcessIdentity();
    __aicore__ inline void ScatterRowWiseW(__ubuf__ T* yAddr, __ubuf__ T* gradAddr, uint16_t vecLenElems);
    __aicore__ inline void ScatterRowWiseHw(__ubuf__ T* yAddr, __ubuf__ T* gradAddr, uint16_t vecLenElems,
                                            uint32_t magicW, int16_t shiftW);

    __simd_vf__ inline void ScatterGradRow(__ubuf__ T* yRowAddr, __ubuf__ T* gradRowAddr, uint16_t wStride,
                                           uint16_t count);
    __simd_vf__ inline void ScatterGradRowsPacked(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t hPack,
                                                  uint16_t wOut, uint16_t hStride, uint16_t wStride,
                                                  uint16_t outRowBufElems, uint32_t magicW, int16_t shiftW);
    __simd_vf__ inline void ScatterGradTile(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t startFlat,
                                            uint16_t totalElems, uint16_t hOut, uint16_t wOut, uint16_t dStride,
                                            uint16_t hStride, uint16_t wStride, uint16_t hIn, uint16_t outRowBufElems,
                                            uint32_t magicHW, int16_t shiftHW, uint32_t magicW, int16_t shiftW);
    __simd_vf__ inline void ScatterGradTileNc(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t startFlat,
                                              uint16_t totalElems, uint16_t dOut, uint16_t hOut, uint16_t wOut,
                                              uint16_t dStride, uint16_t hStride, uint16_t wStride, uint16_t dIn,
                                              uint16_t hIn, uint16_t outRowBufElems, uint32_t magicDHW,
                                              int16_t shiftDHW, uint32_t magicHW, int16_t shiftHW, uint32_t magicW,
                                              int16_t shiftW);

    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    TPipe& pipe_;
    const Pool3DGradNCDHWTilingData& tilingData_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQue_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> yGm_;

    // ScalarCompute 计算的 strided grad 映射 (grad = y 的 strided 子集)
    int64_t dGradStart_ = 0;
    int64_t hGradStart_ = 0;
    int64_t wGradStart_ = 0;
    int64_t dGradActual_ = 0;
    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;
    int64_t wOutputAlignedBlock_ = 0;
    int64_t wGradAlignedBlock_ = 0;
    int64_t gradGmOffset_ = 0;
    int64_t yGmOffset_ = 0;
};

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::Init(GM_ADDR grads, GM_ADDR y)
{
    ParseTilingData(tilingData_);
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradGm_.SetGlobalBuffer((__gm__ T*)grads);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, static_cast<uint32_t>(gradBufferSize_ * sizeof(T)));
    pipe_.InitBuffer(yQue_, BUFFER_NUM, static_cast<uint32_t>(outputBufferSize_ * sizeof(T)));
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    if (strideD_ == 1 && strideH_ == 1 && strideW_ == 1) {
        ProcessIdentity();
        return;
    }
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        CopyInGrad();
        Backward();
        CopyOut();
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ProcessIdentity()
{
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        CopyInGrad();
        // identity: y == grad, 直接 DeQue grad 写回 y GM
        LocalTensor<T> gradLocal = gradQue_.DeQue<T>();
        LoopModeParams loopParams;
        loopParams.loop1Size = static_cast<uint16_t>(dOutputActual_);
        loopParams.loop2Size = static_cast<uint16_t>(highAxisActual_);
        loopParams.loop1SrcStride = static_cast<uint32_t>(hOutputActual_ * wOutputAlignedBlock_ * sizeof(T));
        loopParams.loop2SrcStride = static_cast<uint32_t>(dOutputActual_ * hOutputActual_ * wOutputAlignedBlock_ *
                                                          sizeof(T));
        loopParams.loop1DstStride = static_cast<uint32_t>(hOutput_ * wOutput_ * sizeof(T));
        loopParams.loop2DstStride = static_cast<uint32_t>(dOutput_ * hOutput_ * wOutput_ * sizeof(T));
        SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);

        DataCopyExtParams copyParam;
        copyParam.blockCount = static_cast<uint16_t>(hOutputActual_);
        copyParam.blockLen = static_cast<uint32_t>(wOutputActual_ * sizeof(T));
        copyParam.srcStride = 0;
        copyParam.dstStride = static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T));
        copyParam.rsv = 0;
        DataCopyPad(yGm_[yGmOffset_], gradLocal, copyParam);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        gradQue_.FreeTensor(gradLocal);
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = static_cast<int64_t>(blockIdx_) * normalCoreProcessNum_ + loopNum;

    int64_t dOuter = dOutputOuter_;
    int64_t hOuter = hOutputOuter_;
    int64_t wOuter = wOutputOuter_;

    highAxisIndex_ = baseBlockIdx / (dOuter * hOuter * wOuter);
    highAxisActual_ = (highAxisIndex_ == highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;
    int64_t remDHW = baseBlockIdx - (dOuter * hOuter * wOuter) * (baseBlockIdx / (dOuter * hOuter * wOuter));
    dAxisIndex_ = remDHW / (hOuter * wOuter);
    dOutputActual_ = (dAxisIndex_ == dOuter - 1) ? dOutputTail_ : dOutputInner_;
    int64_t remHW = remDHW - (hOuter * wOuter) * (remDHW / (hOuter * wOuter));
    hAxisIndex_ = remHW / wOuter;
    hOutputActual_ = (hAxisIndex_ == hOuter - 1) ? hOutputTail_ : hOutputInner_;
    wAxisIndex_ = remHW - wOuter * (remHW / wOuter);
    wOutputActual_ = (wAxisIndex_ == wOuter - 1) ? wOutputTail_ : wOutputInner_;

    // kernel=1: 输出轴上的 strided 位置映射为连续的 grad 子块
    int64_t dStart = dAxisIndex_ * dOutputInner_;
    int64_t hStart = hAxisIndex_ * hOutputInner_;
    int64_t wStart = wAxisIndex_ * wOutputInner_;
    dGradStart_ = dStart / strideD_;
    hGradStart_ = hStart / strideH_;
    wGradStart_ = wStart / strideW_;
    dGradActual_ = (dOutputActual_ + strideD_ - 1) / strideD_;
    hGradActual_ = (hOutputActual_ + strideH_ - 1) / strideH_;
    wGradActual_ = (wOutputActual_ + strideW_ - 1) / strideW_;

    int64_t blockElems = BLOCK_BYTES / sizeof(T);
    wOutputAlignedBlock_ = ((wOutputActual_ + blockElems - 1) / blockElems) * blockElems;
    wGradAlignedBlock_ = ((wGradActual_ + blockElems - 1) / blockElems) * blockElems;

    // grad 为 NCDHW [nc, dGrad, hGrad, wGrad] 连续
    gradGmOffset_ = highAxisIndex_ * (dArgmax_ * hArgmax_ * wArgmax_) + dGradStart_ * (hArgmax_ * wArgmax_) +
                    hGradStart_ * wArgmax_ + wGradStart_;
    // y 为 NCDHW [nc, dX, hX, wX] 连续, 本块写回 [dStart.., hStart.., wStart..] 的稠密子块
    yGmOffset_ = highAxisIndex_ * (dOutput_ * hOutput_ * wOutput_) + dStart * (hOutput_ * wOutput_) +
                 hStart * wOutput_ + wStart;
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::LoadGrad1D(LocalTensor<T>& gradLocal, int64_t gmOff, uint16_t elems,
                                                         uint32_t ubElemOff)
{
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = elems * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(gradLocal[ubElemOff], gradGm_[gmOff], extParams, padParams);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyInGrad()
{
    int64_t blockElems = BLOCK_BYTES / sizeof(T);
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();

    if (wGradActual_ % blockElems == 0) {
        // 每行 32 字节对齐, 多行一次读入无 padding
        LoopModeParams loopParams;
        loopParams.loop1Size = static_cast<uint16_t>(dGradActual_);
        loopParams.loop2Size = static_cast<uint16_t>(highAxisActual_);
        loopParams.loop1SrcStride = static_cast<uint32_t>(hArgmax_ * wArgmax_ * sizeof(T));
        loopParams.loop2SrcStride = static_cast<uint32_t>(dArgmax_ * hArgmax_ * wArgmax_ * sizeof(T));
        loopParams.loop1DstStride = static_cast<uint32_t>(hGradActual_ * wGradActual_ * sizeof(T));
        loopParams.loop2DstStride = static_cast<uint32_t>(dGradActual_ * hGradActual_ * wGradActual_ * sizeof(T));
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);

        DataCopyExtParams copyParam;
        copyParam.blockCount = static_cast<uint16_t>(hGradActual_);
        copyParam.blockLen = static_cast<uint32_t>(wGradActual_ * sizeof(T));
        copyParam.srcStride = static_cast<uint32_t>((wArgmax_ - wGradActual_) * sizeof(T));
        copyParam.dstStride = 0;
        copyParam.rsv = 0;
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad(gradLocal, gradGm_[gradGmOffset_], copyParam, padParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    } else {
        // 非 32 字节对齐: 逐行读入, 行间按 wGradAlignedBlock_ 补齐保证 scatter 的 LoadAlign 基址对齐
        int64_t gradRows = highAxisActual_ * dGradActual_ * hGradActual_;
        int64_t dH = dGradActual_ * hGradActual_;
        int64_t gmPlaneNc = dArgmax_ * hArgmax_ * wArgmax_;
        int64_t gmPlaneD = hArgmax_ * wArgmax_;
        for (int64_t k = 0; k < gradRows; ++k) {
            int64_t nc = k / dH;
            int64_t rem = k - nc * dH;
            int64_t d = rem / hGradActual_;
            int64_t h = rem - d * hGradActual_;
            int64_t gmOff = gradGmOffset_ + nc * gmPlaneNc + d * gmPlaneD + h * wArgmax_;
            LoadGrad1D(gradLocal, gmOff, static_cast<uint16_t>(wGradActual_),
                       static_cast<uint32_t>(k * wGradAlignedBlock_));
        }
    }
    gradQue_.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::Backward()
{
    int64_t blockElems = BLOCK_BYTES / sizeof(T);
    uint16_t vecLenElems = static_cast<uint16_t>(V_REG_SIZE / sizeof(T));
    uint32_t yCount = static_cast<uint32_t>(highAxisActual_ * dOutputActual_ * hOutputActual_ * wOutputAlignedBlock_);

    LocalTensor<T> yLocal = yQue_.AllocTensor<T>();
    Duplicate(yLocal, T(0), yCount);
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();
    __ubuf__ T* yAddr = (__ubuf__ T*)yLocal.GetPhyAddr();
    __ubuf__ T* gradAddr = (__ubuf__ T*)gradLocal.GetPhyAddr();

    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicDHW = 0;
    uint32_t shiftDHW = 0;
    if constexpr (sizeof(T) == 4) {
        GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(wGradActual_));
        GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(hGradActual_ * wGradActual_));
        GetUintDivMagicAndShift<uint32_t>(magicDHW, shiftDHW,
                                          static_cast<uint32_t>(dGradActual_ * hGradActual_ * wGradActual_));
    }

    bool wAligned = (wGradActual_ % blockElems == 0);
    bool needPack = (wGradActual_ < vecLenElems) && (hGradActual_ * wGradActual_ < vecLenElems);
    bool dhwPackable = needPack && (dGradActual_ * hGradActual_ * wGradActual_ >= vecLenElems);

    if (wGradActual_ >= vecLenElems) {
        // W 拆
        ScatterRowWiseW(yAddr, gradAddr, vecLenElems);
    } else if (wAligned && dhwPackable) {
        // D·H·W
        int64_t gradTotal = dGradActual_ * hGradActual_ * wGradActual_;
        for (int64_t off = 0; off < gradTotal; off += vecLenElems) {
            int64_t subChunk = (gradTotal - off < vecLenElems) ? (gradTotal - off) : vecLenElems;
            ScatterGradTile(yAddr, gradAddr + off, static_cast<uint16_t>(off), static_cast<uint16_t>(subChunk),
                            static_cast<uint16_t>(hGradActual_), static_cast<uint16_t>(wGradActual_),
                            static_cast<uint16_t>(strideD_), static_cast<uint16_t>(strideH_),
                            static_cast<uint16_t>(strideW_), static_cast<uint16_t>(hOutputActual_),
                            static_cast<uint16_t>(wOutputAlignedBlock_), magicHW, static_cast<int16_t>(shiftHW), magicW,
                            static_cast<int16_t>(shiftW));
        }
    } else if (wAligned && needPack && highAxisActual_ > 1) {
        // NC·D·H·W
        int64_t gradTotal = highAxisActual_ * dGradActual_ * hGradActual_ * wGradActual_;
        for (int64_t off = 0; off < gradTotal; off += vecLenElems) {
            int64_t subChunk = (gradTotal - off < vecLenElems) ? (gradTotal - off) : vecLenElems;
            ScatterGradTileNc(yAddr, gradAddr + off, static_cast<uint16_t>(off), static_cast<uint16_t>(subChunk),
                              static_cast<uint16_t>(dGradActual_), static_cast<uint16_t>(hGradActual_),
                              static_cast<uint16_t>(wGradActual_), static_cast<uint16_t>(strideD_),
                              static_cast<uint16_t>(strideH_), static_cast<uint16_t>(strideW_),
                              static_cast<uint16_t>(dOutputActual_), static_cast<uint16_t>(hOutputActual_),
                              static_cast<uint16_t>(wOutputAlignedBlock_), magicDHW, static_cast<int16_t>(shiftDHW),
                              magicHW, static_cast<int16_t>(shiftHW), magicW, static_cast<int16_t>(shiftW));
        }
    } else {
        // H·W (wOutSlice 非 32 字节对齐时退化为逐行读)
        ScatterRowWiseHw(yAddr, gradAddr, vecLenElems, magicW, static_cast<int16_t>(shiftW));
    }

    gradQue_.FreeTensor(gradLocal);
    yQue_.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyOut()
{
    LocalTensor<T> yLocal = yQue_.DeQue<T>();
    LoopModeParams loopParams;
    loopParams.loop1Size = static_cast<uint16_t>(dOutputActual_);
    loopParams.loop2Size = static_cast<uint16_t>(highAxisActual_);
    loopParams.loop1SrcStride = static_cast<uint32_t>(hOutputActual_ * wOutputAlignedBlock_ * sizeof(T));
    loopParams.loop2SrcStride = static_cast<uint32_t>(dOutputActual_ * hOutputActual_ * wOutputAlignedBlock_ *
                                                      sizeof(T));
    loopParams.loop1DstStride = static_cast<uint32_t>(hOutput_ * wOutput_ * sizeof(T));
    loopParams.loop2DstStride = static_cast<uint32_t>(dOutput_ * hOutput_ * wOutput_ * sizeof(T));
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);

    DataCopyExtParams copyParam;
    copyParam.blockCount = static_cast<uint16_t>(hOutputActual_);
    copyParam.blockLen = static_cast<uint32_t>(wOutputActual_ * sizeof(T));
    copyParam.srcStride = 0;
    copyParam.dstStride = static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T));
    copyParam.rsv = 0;
    DataCopyPad(yGm_[yGmOffset_], yLocal, copyParam);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    yQue_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScatterRowWiseW(__ubuf__ T* yAddr, __ubuf__ T* gradAddr,
                                                              uint16_t vecLenElems)
{
    int64_t gradRows = highAxisActual_ * dGradActual_ * hGradActual_;
    int64_t dH = dGradActual_ * hGradActual_;
    uint16_t wStride = static_cast<uint16_t>(strideW_);
    for (int64_t row = 0; row < gradRows; ++row) {
        int64_t nc = row / dH;
        int64_t rem = row - nc * dH;
        int64_t d = rem / hGradActual_;
        int64_t h = rem - d * hGradActual_;
        __ubuf__ T* yRowAddr = yAddr + ((nc * dOutputActual_ + d * strideD_) * hOutputActual_ + h * strideH_) *
                                           wOutputAlignedBlock_;
        __ubuf__ T* gradRowAddr = gradAddr + row * wGradAlignedBlock_;

        int64_t loopW = wGradActual_ / vecLenElems;
        int64_t tailW = wGradActual_ - loopW * vecLenElems;
        for (int64_t i = 0; i < loopW; ++i) {
            ScatterGradRow(yRowAddr + i * vecLenElems * wStride, gradRowAddr + i * vecLenElems, wStride, vecLenElems);
        }
        if (tailW > 0) {
            ScatterGradRow(yRowAddr + loopW * vecLenElems * wStride, gradRowAddr + loopW * vecLenElems, wStride,
                           static_cast<uint16_t>(tailW));
        }
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScatterRowWiseHw(__ubuf__ T* yAddr, __ubuf__ T* gradAddr,
                                                               uint16_t vecLenElems, uint32_t magicW, int16_t shiftW)
{
    int64_t blockElems = BLOCK_BYTES / sizeof(T);
    int64_t hPack = (wGradActual_ % blockElems == 0) ? (vecLenElems / wGradActual_) : 1;
    int64_t gradRows = highAxisActual_ * dGradActual_ * hGradActual_;
    int64_t dH = dGradActual_ * hGradActual_;
    uint16_t hStride = static_cast<uint16_t>(strideH_);
    uint16_t wStride = static_cast<uint16_t>(strideW_);
    int64_t row = 0;
    while (row < gradRows) {
        int64_t nc = row / dH;
        int64_t rem = row - nc * dH;
        int64_t d = rem / hGradActual_;
        int64_t h = rem - d * hGradActual_;
        int64_t rowsAvailD = hGradActual_ - h;
        int64_t rowsInPack = hPack < rowsAvailD ? hPack : rowsAvailD;
        if (rowsInPack < 1) {
            rowsInPack = 1;
        }
        __ubuf__ T* yRowAddr = yAddr + ((nc * dOutputActual_ + d * strideD_) * hOutputActual_ + h * strideH_) *
                                           wOutputAlignedBlock_;
        __ubuf__ T* gradRowAddr = gradAddr + row * wGradAlignedBlock_;
        ScatterGradRowsPacked(yRowAddr, gradRowAddr, static_cast<uint16_t>(rowsInPack),
                              static_cast<uint16_t>(wGradActual_), hStride, wStride,
                              static_cast<uint16_t>(wOutputAlignedBlock_), magicW, shiftW);
        row += rowsInPack;
    }
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradRow(__ubuf__ T* yRowAddr, __ubuf__ T* gradRowAddr,
                                                              uint16_t wStride, uint16_t count)
{
    using IdxT = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using RegIdxT = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;

    Reg::RegTensor<IdxT> indexReg;
    Reg::RegTensor<T> gradReg;
    Reg::MaskReg maskAll = Reg::CreateMask<RegIdxT, Reg::MaskPattern::ALL>();
    // 生成确定性目标索引 [0, wStride, 2*wStride, ...]
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, 0);
    Reg::Muls((Reg::RegTensor<RegIdxT>&)indexReg, (Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(wStride),
              maskAll);

    Reg::LoadAlign<T>(gradReg, gradRowAddr);
    uint32_t maskCount = static_cast<uint32_t>(count);
    Reg::MaskReg mask = Reg::UpdateMask<RegIdxT>(maskCount);
    Reg::Scatter(yRowAddr, gradReg, indexReg, mask);
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradRowsPacked(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr,
                                                                     uint16_t hPack, uint16_t wOut, uint16_t hStride,
                                                                     uint16_t wStride, uint16_t outRowBufElems,
                                                                     uint32_t magicW, int16_t shiftW)
{
    using IdxT = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using RegIdxT = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;

    uint16_t total = hPack * wOut;
    Reg::RegTensor<IdxT> indexReg;
    Reg::RegTensor<T> gradReg;
    Reg::MaskReg maskAll = Reg::CreateMask<RegIdxT, Reg::MaskPattern::ALL>();

    // 2D 索引: index[(k,w)] = k*hStride*outRowBufElems + w*wStride
    Reg::RegTensor<RegIdxT> rowReg;
    Reg::RegTensor<RegIdxT> colReg;
    Reg::RegTensor<RegIdxT> tmpReg;
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, 0);
    DivIndex<T>(rowReg, (Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(wOut), magicW, shiftW, maskAll);
    Reg::Muls(tmpReg, rowReg, static_cast<RegIdxT>(wOut), maskAll);
    Reg::Sub(colReg, (Reg::RegTensor<RegIdxT>&)indexReg, tmpReg, maskAll);
    Reg::Muls(colReg, colReg, static_cast<RegIdxT>(wStride), maskAll);
    Reg::Muls(rowReg, rowReg, static_cast<RegIdxT>(hStride * outRowBufElems), maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, rowReg, colReg, maskAll);

    Reg::LoadAlign<T>(gradReg, gradAddr);
    uint32_t maskTotal = static_cast<uint32_t>(total);
    Reg::MaskReg mask = Reg::UpdateMask<RegIdxT>(maskTotal);
    Reg::Scatter(yBaseAddr, gradReg, indexReg, mask);
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradTile(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr,
                                                               uint16_t startFlat, uint16_t totalElems, uint16_t hOut,
                                                               uint16_t wOut, uint16_t dStride, uint16_t hStride,
                                                               uint16_t wStride, uint16_t hIn, uint16_t outRowBufElems,
                                                               uint32_t magicHW, int16_t shiftHW, uint32_t magicW,
                                                               int16_t shiftW)
{
    using IdxT = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using RegIdxT = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;

    Reg::RegTensor<IdxT> indexReg;
    Reg::RegTensor<T> gradReg;
    Reg::MaskReg maskAll = Reg::CreateMask<RegIdxT, Reg::MaskPattern::ALL>();

    // 3D 索引: index[(d,h,w)] = d*dStride*hIn*outRowBufElems + h*hStride*outRowBufElems + w*wStride
    Reg::RegTensor<RegIdxT> dReg;
    Reg::RegTensor<RegIdxT> hReg;
    Reg::RegTensor<RegIdxT> wReg;
    Reg::RegTensor<RegIdxT> tmpReg;
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(startFlat));
    DivIndex<T>(dReg, (Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(hOut * wOut), magicHW, shiftHW, maskAll);
    Reg::Muls(tmpReg, dReg, static_cast<RegIdxT>(hOut * wOut), maskAll);
    Reg::Sub(tmpReg, (Reg::RegTensor<RegIdxT>&)indexReg, tmpReg, maskAll);
    DivIndex<T>(hReg, tmpReg, static_cast<RegIdxT>(wOut), magicW, shiftW, maskAll);
    Reg::Muls(wReg, hReg, static_cast<RegIdxT>(wOut), maskAll);
    Reg::Sub(wReg, tmpReg, wReg, maskAll);
    Reg::Muls(dReg, dReg, static_cast<RegIdxT>(dStride * hIn * outRowBufElems), maskAll);
    Reg::Muls(hReg, hReg, static_cast<RegIdxT>(hStride * outRowBufElems), maskAll);
    Reg::Muls(wReg, wReg, static_cast<RegIdxT>(wStride), maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, dReg, hReg, maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, (Reg::RegTensor<RegIdxT>&)indexReg, wReg, maskAll);

    Reg::LoadAlign<T>(gradReg, gradAddr);
    uint32_t maskTotal = static_cast<uint32_t>(totalElems);
    Reg::MaskReg mask = Reg::UpdateMask<RegIdxT>(maskTotal);
    Reg::Scatter(yBaseAddr, gradReg, indexReg, mask);
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradTileNc(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr,
                                                                 uint16_t startFlat, uint16_t totalElems, uint16_t dOut,
                                                                 uint16_t hOut, uint16_t wOut, uint16_t dStride,
                                                                 uint16_t hStride, uint16_t wStride, uint16_t dIn,
                                                                 uint16_t hIn, uint16_t outRowBufElems,
                                                                 uint32_t magicDHW, int16_t shiftDHW, uint32_t magicHW,
                                                                 int16_t shiftHW, uint32_t magicW, int16_t shiftW)
{
    using IdxT = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using RegIdxT = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;

    Reg::RegTensor<IdxT> indexReg;
    Reg::RegTensor<T> gradReg;
    Reg::MaskReg maskAll = Reg::CreateMask<RegIdxT, Reg::MaskPattern::ALL>();

    // 4D 索引: index[(nc,d,h,w)] = nc*dIn*hIn*outRowBufElems + d*dStride*hIn*outRowBufElems + h*hStride*outRowBufElems
    // + w*wStride
    Reg::RegTensor<RegIdxT> ncReg;
    Reg::RegTensor<RegIdxT> dReg;
    Reg::RegTensor<RegIdxT> hReg;
    Reg::RegTensor<RegIdxT> wReg;
    Reg::RegTensor<RegIdxT> tmpReg;
    Reg::RegTensor<RegIdxT> dhwRemReg;
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(startFlat));
    DivIndex<T>(ncReg, (Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(dOut * hOut * wOut), magicDHW, shiftDHW,
                maskAll);
    Reg::Muls(tmpReg, ncReg, static_cast<RegIdxT>(dOut * hOut * wOut), maskAll);
    Reg::Sub(tmpReg, (Reg::RegTensor<RegIdxT>&)indexReg, tmpReg, maskAll);
    DivIndex<T>(dReg, tmpReg, static_cast<RegIdxT>(hOut * wOut), magicHW, shiftHW, maskAll);
    Reg::Muls(dhwRemReg, dReg, static_cast<RegIdxT>(hOut * wOut), maskAll);
    Reg::Sub(tmpReg, tmpReg, dhwRemReg, maskAll);
    DivIndex<T>(hReg, tmpReg, static_cast<RegIdxT>(wOut), magicW, shiftW, maskAll);
    Reg::Muls(wReg, hReg, static_cast<RegIdxT>(wOut), maskAll);
    Reg::Sub(wReg, tmpReg, wReg, maskAll);
    Reg::Muls(ncReg, ncReg, static_cast<RegIdxT>(dIn * hIn * outRowBufElems), maskAll);
    Reg::Muls(dReg, dReg, static_cast<RegIdxT>(dStride * hIn * outRowBufElems), maskAll);
    Reg::Muls(hReg, hReg, static_cast<RegIdxT>(hStride * outRowBufElems), maskAll);
    Reg::Muls(wReg, wReg, static_cast<RegIdxT>(wStride), maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, ncReg, dReg, maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, (Reg::RegTensor<RegIdxT>&)indexReg, hReg, maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, (Reg::RegTensor<RegIdxT>&)indexReg, wReg, maskAll);

    Reg::LoadAlign<T>(gradReg, gradAddr);
    uint32_t maskTotal = static_cast<uint32_t>(totalElems);
    Reg::MaskReg mask = Reg::UpdateMask<RegIdxT>(maskTotal);
    Reg::Scatter(yBaseAddr, gradReg, indexReg, mask);
}

} // namespace Pool3DGradKsizeOneNameSpace

#endif // POOL3D_GRAD_KSIZE_ONE_KERNEL_H_
