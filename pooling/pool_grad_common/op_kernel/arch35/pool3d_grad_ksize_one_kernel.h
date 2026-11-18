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
 * \brief MaxPool3DGrad ksize=1 (kD=kH=kW=1) 专用 kernel (NCDHW)。
 *        - stride==1: 纯恒等拷贝 (grad -> y)。
 *        - stride>1 : 零填充 + 确定性 strided scatter (y[d*sD,h*sH,w*sW]=grad[d,h,w])。
 *        无需 orig_x / orig_y / argmax buffer, 无累加 (kernel=1 无重叠)。
 */

#ifndef POOL3D_GRAD_KSIZE_ONE_KERNEL_H_
#define POOL3D_GRAD_KSIZE_ONE_KERNEL_H_

#include "kernel_operator.h"
#include "pool3d_grad_struct_common.h"
#include "pool_utils/arch35/index/pool_grad_nchw_scatter_index.h"

namespace Pool3DGradKsizeOneNameSpace {
using namespace AscendC;
using namespace Pool3DGradNameSpace;

constexpr uint32_t BUFFER_NUM = 2;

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
class Pool3DGradKsizeOne {
public:
    __aicore__ inline Pool3DGradKsizeOne(TPipe& pipe, const MaxPool3DGradKsizeOneTilingData& tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadGrad1D(LocalTensor<T>& gradLocal, int64_t gmOff, uint16_t elems);
    __aicore__ inline void LoadGrad2D(LocalTensor<T>& gradLocal, int64_t gmOff, uint16_t gradRows, uint16_t wOutSlice);

    __aicore__ inline void BuildBlock(int64_t startRow, int64_t rowsInBlock, int64_t wSliceStart, int64_t wSliceLen);
    __aicore__ inline void ScatterDHWPacked(LocalTensor<T>& yBlock, int64_t startRow, int64_t rowsInBlock,
                                            int64_t wOut0, int64_t wOutSlice, uint16_t vlT1, uint32_t magicW,
                                            int16_t shiftW, uint32_t magicHW, int16_t shiftHW);
    __aicore__ inline void ScatterNCPacked(LocalTensor<T>& yBlock, int64_t startRow, int64_t rowsInBlock, int64_t wOut0,
                                           int64_t wOutSlice, uint16_t vlT1, uint32_t magicW, int16_t shiftW,
                                           uint32_t magicHW, int16_t shiftHW, uint32_t magicDHW, int16_t shiftDHW);
    __aicore__ inline void BackwardDispatch(LocalTensor<T>& yBlock, int64_t startRow, int64_t rowsInBlock,
                                            int64_t wOut0, int64_t wOutSlice, uint16_t vlT1, uint32_t magicW,
                                            int16_t shiftW, uint32_t magicHW, int16_t shiftHW, uint32_t magicDHW,
                                            int16_t shiftDHW);
    __aicore__ inline void ScatterRowWiseW(LocalTensor<T>& yBlock, int64_t startRow, int64_t rowsInBlock, int64_t wOut0,
                                           int64_t wOutSlice, uint16_t vlT1);
    __aicore__ inline void ScatterRowWiseHw(LocalTensor<T>& yBlock, int64_t startRow, int64_t rowsInBlock,
                                            int64_t wOut0, int64_t wOutSlice, uint16_t vlT1, uint32_t magicW,
                                            int16_t shiftW);
    __aicore__ inline bool GetStridedRow(const LocalTensor<T>& yBlock, int64_t startRow, int64_t r, int64_t wOut0,
                                         int64_t& gradOff, int64_t& hOutIdx, __ubuf__ T*& yBaseAddr);
    __aicore__ inline void ScatterGradRowWise(__ubuf__ T* yBaseAddr, int64_t gradOff, int64_t wOutSlice, uint16_t sW,
                                              uint16_t vlT1);
    __aicore__ inline int64_t ScatterGradHwPacked(__ubuf__ T* yBaseAddr, int64_t gradOff, int64_t wOutSlice,
                                                  int64_t hOutIdx, int64_t rowsInBlock, int64_t r, uint16_t sH,
                                                  uint16_t sW, uint16_t vlT1, uint32_t magicW, int16_t shiftW);
    __simd_vf__ inline void ScatterGradRow(__ubuf__ T* yRowAddr, __ubuf__ T* gradRowAddr, uint16_t sW, uint16_t count);
    __simd_vf__ inline void ScatterGradRowsPacked(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t hPack,
                                                  uint16_t wOut, uint16_t sH, uint16_t sW, uint16_t outRowBufElems,
                                                  uint32_t magicW, int16_t shiftW);
    __simd_vf__ inline void ScatterGradTile(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t startFlat,
                                            uint16_t totalElems, uint16_t hOut, uint16_t wOut, uint16_t sD, uint16_t sH,
                                            uint16_t sW, uint16_t hIn, uint16_t outRowBufElems, uint32_t magicHW,
                                            int16_t shiftHW, uint32_t magicW, int16_t shiftW);
    __simd_vf__ inline void ScatterGradTileNc(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t startFlat,
                                              uint16_t totalElems, uint16_t dOut, uint16_t hOut, uint16_t wOut,
                                              uint16_t sD, uint16_t sH, uint16_t sW, uint16_t dIn, uint16_t hIn,
                                              uint16_t outRowBufElems, uint32_t magicDHW, int16_t shiftDHW,
                                              uint32_t magicHW, int16_t shiftHW, uint32_t magicW, int16_t shiftW);
    __aicore__ inline void ProcessIdentity();
    __aicore__ inline void ProcessStrided();

    TPipe& pipe_;
    const MaxPool3DGradKsizeOneTilingData& tilingData_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQue_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> yGm_;
};

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::Init(GM_ADDR grads, GM_ADDR y)
{
    gradGm_.SetGlobalBuffer((__gm__ T*)grads);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    if (tilingData_.isIdentity) {
        uint32_t bufSize = static_cast<uint32_t>(tilingData_.ubBufferSize * sizeof(T));
        pipe_.InitBuffer(inQue_, BUFFER_NUM, bufSize);
    } else {
        pipe_.InitBuffer(inQue_, BUFFER_NUM, static_cast<uint32_t>(tilingData_.gradRowBufElems * sizeof(T)));
        pipe_.InitBuffer(outQue_, BUFFER_NUM,
                         static_cast<uint32_t>(tilingData_.rowsPerBlock * tilingData_.outRowBufElems * sizeof(T)));
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::Process()
{
    if (GetBlockIdx() >= tilingData_.usedCoreNum) {
        return;
    }
    if (tilingData_.isIdentity) {
        ProcessIdentity();
    } else {
        ProcessStrided();
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::LoadGrad1D(LocalTensor<T>& gradLocal, int64_t gmOff, uint16_t elems)
{
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = elems * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(gradLocal, gradGm_[gmOff], extParams, padParams);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::LoadGrad2D(LocalTensor<T>& gradLocal, int64_t gmOff, uint16_t gradRows,
                                                         uint16_t wOutSlice)
{
    DataCopyExtParams extParams;
    if (wOutSlice == tilingData_.wOut) {
        // W 不拆, grad 整行连续, 单 block 连续读避免逐行 pad 到 32 字节
        extParams.blockCount = 1;
        extParams.blockLen = gradRows * wOutSlice * sizeof(T);
        extParams.srcStride = 0;
    } else {
        extParams.blockCount = gradRows;
        extParams.blockLen = wOutSlice * sizeof(T);
        extParams.srcStride = (tilingData_.wOut - wOutSlice) * sizeof(T);
    }
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(gradLocal, gradGm_[gmOff], extParams, padParams);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ProcessIdentity()
{
    int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    int64_t startElem = 0;
    int64_t endElem = 0;
    if (coreId < tilingData_.tailCoreElements) {
        startElem = coreId * (tilingData_.elementsPerCore + 1);
        endElem = startElem + tilingData_.elementsPerCore + 1;
    } else {
        startElem = coreId * tilingData_.elementsPerCore + tilingData_.tailCoreElements;
        endElem = startElem + tilingData_.elementsPerCore;
    }

    int64_t ubCapacity = tilingData_.ubBufferSize;
    event_t mte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    for (int64_t offset = startElem; offset < endElem; offset += ubCapacity) {
        uint32_t elems = static_cast<uint32_t>((offset + ubCapacity > endElem) ? (endElem - offset) : ubCapacity);
        LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = elems * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        extParams.rsv = 0;
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad(gradLocal, gradGm_[offset], extParams, padParams);
        // 纯 MTE2(grad->UB) -> MTE3(UB->y): EnQue/DeQue 只覆盖 V 单元与 MTE 的事件, 需显式补 MTE2->MTE3 同步
        SetFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
        inQue_.EnQue(gradLocal);
        gradLocal = inQue_.DeQue<T>();
        WaitFlag<HardEvent::MTE2_MTE3>(mte2ToMte3);
        DataCopyPad(yGm_[offset], gradLocal, extParams);
        inQue_.FreeTensor(gradLocal);
    }
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradRow(__ubuf__ T* yRowAddr, __ubuf__ T* gradRowAddr,
                                                              uint16_t sW, uint16_t count)
{
    using IdxT = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using RegIdxT = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;

    Reg::RegTensor<IdxT> indexReg;
    Reg::RegTensor<T> gradReg;
    Reg::MaskReg maskAll = Reg::CreateMask<RegIdxT, Reg::MaskPattern::ALL>();
    // 生成确定性目标索引 [0, sW, 2*sW, ...]
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, 0);
    Reg::Muls((Reg::RegTensor<RegIdxT>&)indexReg, (Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(sW),
              maskAll);

    Reg::LoadAlign<T>(gradReg, gradRowAddr);
    uint32_t maskCount = static_cast<uint32_t>(count);
    Reg::MaskReg mask = Reg::UpdateMask<RegIdxT>(maskCount);
    Reg::Scatter(yRowAddr, gradReg, indexReg, mask);
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradRowsPacked(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr,
                                                                     uint16_t hPack, uint16_t wOut, uint16_t sH,
                                                                     uint16_t sW, uint16_t outRowBufElems,
                                                                     uint32_t magicW, int16_t shiftW)
{
    using IdxT = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using RegIdxT = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;

    uint16_t total = hPack * wOut;

    Reg::RegTensor<IdxT> indexReg;
    Reg::RegTensor<T> gradReg;
    Reg::MaskReg maskAll = Reg::CreateMask<RegIdxT, Reg::MaskPattern::ALL>();

    // 2D 索引: index[(k,w)] = k*sH*outRowBufElems + w*sW, 一次填满向量 (hPack*wOut <= vlT1)
    Reg::RegTensor<RegIdxT> rowReg;
    Reg::RegTensor<RegIdxT> colReg;
    Reg::RegTensor<RegIdxT> tmpReg;
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, 0);
    DivIndex<T>(rowReg, (Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(wOut), magicW, shiftW, maskAll);
    Reg::Muls(tmpReg, rowReg, static_cast<RegIdxT>(wOut), maskAll);
    Reg::Sub(colReg, (Reg::RegTensor<RegIdxT>&)indexReg, tmpReg, maskAll);
    Reg::Muls(colReg, colReg, static_cast<RegIdxT>(sW), maskAll);
    Reg::Muls(rowReg, rowReg, static_cast<RegIdxT>(sH * outRowBufElems), maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, rowReg, colReg, maskAll);

    Reg::LoadAlign<T>(gradReg, gradAddr);

    uint32_t count = total;
    Reg::MaskReg mask = Reg::UpdateMask<RegIdxT>(count);
    Reg::Scatter(yBaseAddr, gradReg, indexReg, mask);
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradTile(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr,
                                                               uint16_t startFlat, uint16_t totalElems, uint16_t hOut,
                                                               uint16_t wOut, uint16_t sD, uint16_t sH, uint16_t sW,
                                                               uint16_t hIn, uint16_t outRowBufElems, uint32_t magicHW,
                                                               int16_t shiftHW, uint32_t magicW, int16_t shiftW)
{
    using IdxT = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using RegIdxT = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;

    Reg::RegTensor<IdxT> indexReg;
    Reg::RegTensor<T> gradReg;
    Reg::MaskReg maskAll = Reg::CreateMask<RegIdxT, Reg::MaskPattern::ALL>();

    // 3D 索引: index[(d,h,w)] = d*sD*hIn*outRowBufElems + h*sH*outRowBufElems + w*sW
    // flat = d*(hOut*wOut) + h*wOut + w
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
    Reg::Muls(dReg, dReg, static_cast<RegIdxT>(sD * hIn * outRowBufElems), maskAll);
    Reg::Muls(hReg, hReg, static_cast<RegIdxT>(sH * outRowBufElems), maskAll);
    Reg::Muls(wReg, wReg, static_cast<RegIdxT>(sW), maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, dReg, hReg, maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, (Reg::RegTensor<RegIdxT>&)indexReg, wReg, maskAll);

    Reg::LoadAlign<T>(gradReg, gradAddr);

    uint32_t count = totalElems;
    Reg::MaskReg mask = Reg::UpdateMask<RegIdxT>(count);
    Reg::Scatter(yBaseAddr, gradReg, indexReg, mask);
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradTileNc(
    __ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t startFlat, uint16_t totalElems, uint16_t dOut, uint16_t hOut,
    uint16_t wOut, uint16_t sD, uint16_t sH, uint16_t sW, uint16_t dIn, uint16_t hIn, uint16_t outRowBufElems,
    uint32_t magicDHW, int16_t shiftDHW, uint32_t magicHW, int16_t shiftHW, uint32_t magicW, int16_t shiftW)
{
    using IdxT = typename std::conditional<sizeof(T) == 2, uint16_t, uint32_t>::type;
    using RegIdxT = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;

    Reg::RegTensor<IdxT> indexReg;
    Reg::RegTensor<T> gradReg;
    Reg::MaskReg maskAll = Reg::CreateMask<RegIdxT, Reg::MaskPattern::ALL>();

    // 4D 索引: index[(nc,d,h,w)] = nc*dIn*hIn*outRowBufElems + d*sD*hIn*outRowBufElems + h*sH*outRowBufElems + w*sW
    // flat = nc*(dOut*hOut*wOut) + d*(hOut*wOut) + h*wOut + w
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
    Reg::Muls(dReg, dReg, static_cast<RegIdxT>(sD * hIn * outRowBufElems), maskAll);
    Reg::Muls(hReg, hReg, static_cast<RegIdxT>(sH * outRowBufElems), maskAll);
    Reg::Muls(wReg, wReg, static_cast<RegIdxT>(sW), maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, ncReg, dReg, maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, (Reg::RegTensor<RegIdxT>&)indexReg, hReg, maskAll);
    Reg::Add((Reg::RegTensor<RegIdxT>&)indexReg, (Reg::RegTensor<RegIdxT>&)indexReg, wReg, maskAll);

    Reg::LoadAlign<T>(gradReg, gradAddr);

    uint32_t count = totalElems;
    Reg::MaskReg mask = Reg::UpdateMask<RegIdxT>(count);
    Reg::Scatter(yBaseAddr, gradReg, indexReg, mask);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::BuildBlock(int64_t startRow, int64_t rowsInBlock, int64_t wSliceStart,
                                                         int64_t wSliceLen)
{
    int64_t sW = tilingData_.sW;
    int64_t wOut0 = wSliceStart / sW;
    int64_t wOutSlice = (wSliceLen + sW - 1) / sW;

    LocalTensor<T> yBlock = outQue_.AllocTensor<T>();
    // 整块先填 0, 保证 stride>1 时非网格位置(补零位)被正确初始化
    Duplicate(yBlock, T(0), static_cast<uint32_t>(rowsInBlock * tilingData_.outRowBufElems));

    uint16_t vlT1 = static_cast<uint16_t>(platform::GetVRegSize() / sizeof(T));

    // fp32 用 magic number 快速除法, 预计算各除数 (fp16 走原生 Div 不需要)
    uint32_t magicW = 0;
    uint32_t shiftW = 0;
    uint32_t magicHW = 0;
    uint32_t shiftHW = 0;
    uint32_t magicDHW = 0;
    uint32_t shiftDHW = 0;
    if constexpr (sizeof(T) == 4) {
        GetUintDivMagicAndShift<uint32_t>(magicW, shiftW, static_cast<uint32_t>(tilingData_.wOut));
        GetUintDivMagicAndShift<uint32_t>(magicHW, shiftHW, static_cast<uint32_t>(tilingData_.hOut * tilingData_.wOut));
        GetUintDivMagicAndShift<uint32_t>(
            magicDHW, shiftDHW, static_cast<uint32_t>(tilingData_.dOut * tilingData_.hOut * tilingData_.wOut));
    }

    BackwardDispatch(yBlock, startRow, rowsInBlock, wOut0, wOutSlice, vlT1, magicW, static_cast<int16_t>(shiftW),
                     magicHW, static_cast<int16_t>(shiftHW), magicDHW, static_cast<int16_t>(shiftDHW));

    outQue_.EnQue(yBlock);

    // 整块一次写回 GM (W 切片)
    LocalTensor<T> yOut = outQue_.DeQue<T>();
    DataCopyExtParams outParams;
    outParams.blockCount = static_cast<uint16_t>(rowsInBlock);
    outParams.blockLen = wSliceLen * sizeof(T);
    // UB 侧 srcStride 单位是 32 字节块, 减去 blockLen 自动补齐量后按块换算
    outParams.srcStride = static_cast<uint32_t>((tilingData_.outRowBufElems - wSliceLen) * sizeof(T) / 32);
    outParams.dstStride = (tilingData_.wIn - wSliceLen) * sizeof(T);
    outParams.rsv = 0;
    DataCopyPad(yGm_[startRow * tilingData_.wIn + wSliceStart], yOut, outParams);
    outQue_.FreeTensor(yOut);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScatterDHWPacked(LocalTensor<T>& yBlock, int64_t startRow,
                                                               int64_t rowsInBlock, int64_t wOut0, int64_t wOutSlice,
                                                               uint16_t vlT1, uint32_t magicW, int16_t shiftW,
                                                               uint32_t magicHW, int16_t shiftHW)
{
    int64_t dhIn = tilingData_.dIn * tilingData_.hIn;
    int64_t dhwOut = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    int64_t hwOut = tilingData_.hOut * tilingData_.wOut;
    int64_t hOut = tilingData_.hOut;

    int64_t nc = startRow / dhIn;
    int64_t d0 = (startRow - nc * dhIn) / tilingData_.hIn;
    int64_t dChunk = rowsInBlock / tilingData_.hIn;
    int64_t dOut0 = (d0 + tilingData_.sD - 1) / tilingData_.sD;
    int64_t dOut1 = (d0 + dChunk - 1) / tilingData_.sD;
    if (dOut0 > dOut1) {
        return;
    }

    int64_t gradPlanes = dOut1 - dOut0 + 1;
    int64_t gradRows = gradPlanes * hOut;
    int64_t gradTotal = gradRows * wOutSlice;
    int64_t gradOff = nc * dhwOut + dOut0 * hwOut + wOut0;
    int64_t baseRow = (dOut0 * tilingData_.sD - d0) * tilingData_.hIn;

    LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
    LoadGrad2D(gradLocal, gradOff, static_cast<uint16_t>(gradRows), static_cast<uint16_t>(wOutSlice));
    inQue_.EnQue(gradLocal);
    gradLocal = inQue_.DeQue<T>();

    __ubuf__ T* gradBufAddr = (__ubuf__ T*)gradLocal.GetPhyAddr();
    __ubuf__ T* yTileBase = (__ubuf__ T*)yBlock.GetPhyAddr() + baseRow * tilingData_.outRowBufElems;
    for (int64_t gg = 0; gg < gradTotal; gg += vlT1) {
        int64_t subChunk = (gradTotal - gg < vlT1) ? (gradTotal - gg) : vlT1;
        ScatterGradTile(yTileBase, gradBufAddr + gg, static_cast<uint16_t>(gg), static_cast<uint16_t>(subChunk),
                        static_cast<uint16_t>(hOut), static_cast<uint16_t>(wOutSlice),
                        static_cast<uint16_t>(tilingData_.sD), static_cast<uint16_t>(tilingData_.sH),
                        static_cast<uint16_t>(tilingData_.sW), static_cast<uint16_t>(tilingData_.hIn),
                        static_cast<uint16_t>(tilingData_.outRowBufElems), magicHW, shiftHW, magicW, shiftW);
    }
    inQue_.FreeTensor(gradLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScatterNCPacked(LocalTensor<T>& yBlock, int64_t startRow,
                                                              int64_t rowsInBlock, int64_t wOut0, int64_t wOutSlice,
                                                              uint16_t vlT1, uint32_t magicW, int16_t shiftW,
                                                              uint32_t magicHW, int16_t shiftHW, uint32_t magicDHW,
                                                              int16_t shiftDHW)
{
    int64_t dhIn = tilingData_.dIn * tilingData_.hIn;
    int64_t dhwOut = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    int64_t hOut = tilingData_.hOut;

    int64_t nc0 = startRow / dhIn;
    int64_t ncChunk = rowsInBlock / dhIn;
    int64_t gradRows = ncChunk * tilingData_.dOut * hOut;
    int64_t gradTotal = gradRows * wOutSlice;
    int64_t gradOff = nc0 * dhwOut + wOut0;

    LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
    LoadGrad2D(gradLocal, gradOff, static_cast<uint16_t>(gradRows), static_cast<uint16_t>(wOutSlice));
    inQue_.EnQue(gradLocal);
    gradLocal = inQue_.DeQue<T>();

    __ubuf__ T* gradBufAddr = (__ubuf__ T*)gradLocal.GetPhyAddr();
    for (int64_t gg = 0; gg < gradTotal; gg += vlT1) {
        int64_t subChunk = (gradTotal - gg < vlT1) ? (gradTotal - gg) : vlT1;
        ScatterGradTileNc((__ubuf__ T*)yBlock.GetPhyAddr(), gradBufAddr + gg, static_cast<uint16_t>(gg),
                          static_cast<uint16_t>(subChunk), static_cast<uint16_t>(tilingData_.dOut),
                          static_cast<uint16_t>(hOut), static_cast<uint16_t>(wOutSlice),
                          static_cast<uint16_t>(tilingData_.sD), static_cast<uint16_t>(tilingData_.sH),
                          static_cast<uint16_t>(tilingData_.sW), static_cast<uint16_t>(tilingData_.dIn),
                          static_cast<uint16_t>(tilingData_.hIn), static_cast<uint16_t>(tilingData_.outRowBufElems),
                          magicDHW, shiftDHW, magicHW, shiftHW, magicW, shiftW);
    }
    inQue_.FreeTensor(gradLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::BackwardDispatch(LocalTensor<T>& yBlock, int64_t startRow,
                                                               int64_t rowsInBlock, int64_t wOut0, int64_t wOutSlice,
                                                               uint16_t vlT1, uint32_t magicW, int16_t shiftW,
                                                               uint32_t magicHW, int16_t shiftHW, uint32_t magicDHW,
                                                               int16_t shiftDHW)
{
    // 参考 MaxPool3DGradNDHWCBackwardBase::BackwardCompute: 按向量宽度逐级打包 W -> H·W -> D·H·W -> NC·D·H·W
    int64_t dhIn = tilingData_.dIn * tilingData_.hIn;
    int64_t hOut = tilingData_.hOut;

    bool wAligned = (wOutSlice % (32 / sizeof(T)) == 0);
    bool needPack = (wOutSlice < vlT1) && (hOut * wOutSlice < vlT1);
    bool dhwPackable = needPack && (tilingData_.dOut * hOut * wOutSlice >= vlT1);

    if (wOutSlice >= vlT1) {
        // W 拆
        ScatterRowWiseW(yBlock, startRow, rowsInBlock, wOut0, wOutSlice, vlT1);
    } else if (wAligned && dhwPackable && rowsInBlock % tilingData_.hIn == 0) {
        // D·H·W 打包（grad 每行 32 字节对齐才无 pad 错位）
        ScatterDHWPacked(yBlock, startRow, rowsInBlock, wOut0, wOutSlice, vlT1, magicW, shiftW, magicHW, shiftHW);
    } else if (wAligned && needPack && tilingData_.ncTotal > 1 && rowsInBlock % dhIn == 0) {
        // NC·D·H·W 打包
        ScatterNCPacked(yBlock, startRow, rowsInBlock, wOut0, wOutSlice, vlT1, magicW, shiftW, magicHW, shiftHW,
                        magicDHW, shiftDHW);
    } else {
        // H·W 打包（wOutSlice 非 32 字节对齐时内部退化为逐行读, 避免 LoadGrad2D 补齐到 32 导致错位）
        ScatterRowWiseHw(yBlock, startRow, rowsInBlock, wOut0, wOutSlice, vlT1, magicW, shiftW);
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScatterRowWiseW(LocalTensor<T>& yBlock, int64_t startRow,
                                                              int64_t rowsInBlock, int64_t wOut0, int64_t wOutSlice,
                                                              uint16_t vlT1)
{
    int64_t r = 0;
    while (r < rowsInBlock) {
        int64_t gradOff = 0;
        int64_t hOutIdx = 0;
        __ubuf__ T* yBaseAddr = nullptr;
        if (!GetStridedRow(yBlock, startRow, r, wOut0, gradOff, hOutIdx, yBaseAddr)) {
            ++r;
            continue;
        }
        ScatterGradRowWise(yBaseAddr, gradOff, wOutSlice, static_cast<uint16_t>(tilingData_.sW), vlT1);
        // 逐行推进, 不能 r += sH: 跨 d 边界时 h 重置会漏掉下一个 d 平面的 strided 行
        ++r;
    }
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScatterRowWiseHw(LocalTensor<T>& yBlock, int64_t startRow,
                                                               int64_t rowsInBlock, int64_t wOut0, int64_t wOutSlice,
                                                               uint16_t vlT1, uint32_t magicW, int16_t shiftW)
{
    int64_t r = 0;
    while (r < rowsInBlock) {
        int64_t gradOff = 0;
        int64_t hOutIdx = 0;
        __ubuf__ T* yBaseAddr = nullptr;
        if (!GetStridedRow(yBlock, startRow, r, wOut0, gradOff, hOutIdx, yBaseAddr)) {
            ++r;
            continue;
        }
        r += ScatterGradHwPacked(yBaseAddr, gradOff, wOutSlice, hOutIdx, rowsInBlock, r,
                                 static_cast<uint16_t>(tilingData_.sH), static_cast<uint16_t>(tilingData_.sW), vlT1,
                                 magicW, shiftW);
    }
}

template <typename T>
__aicore__ inline bool Pool3DGradKsizeOne<T>::GetStridedRow(const LocalTensor<T>& yBlock, int64_t startRow, int64_t r,
                                                            int64_t wOut0, int64_t& gradOff, int64_t& hOutIdx,
                                                            __ubuf__ T*& yBaseAddr)
{
    int64_t dhIn = tilingData_.dIn * tilingData_.hIn;
    int64_t row = startRow + r;
    int64_t nc = row / dhIn;
    int64_t rem = row - nc * dhIn;
    int64_t d = rem / tilingData_.hIn;
    int64_t h = rem - d * tilingData_.hIn;

    bool isStrided = (d % tilingData_.sD == 0) && (h % tilingData_.sH == 0);
    if (!isStrided) {
        return false;
    }
    int64_t dhwOut = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    int64_t hwOut = tilingData_.hOut * tilingData_.wOut;
    int64_t dOutIdx = d / tilingData_.sD;
    hOutIdx = h / tilingData_.sH;
    gradOff = nc * dhwOut + dOutIdx * hwOut + hOutIdx * tilingData_.wOut + wOut0;
    yBaseAddr = (__ubuf__ T*)yBlock.GetPhyAddr() + r * tilingData_.outRowBufElems;
    return true;
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ScatterGradRowWise(__ubuf__ T* yBaseAddr, int64_t gradOff,
                                                                 int64_t wOutSlice, uint16_t sW, uint16_t vlT1)
{
    int64_t gradBufferElems = tilingData_.gradRowBufElems;
    for (int64_t wOff = 0; wOff < wOutSlice; wOff += gradBufferElems) {
        int64_t chunk = (wOutSlice - wOff < gradBufferElems) ? (wOutSlice - wOff) : gradBufferElems;
        LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
        LoadGrad1D(gradLocal, gradOff + wOff, static_cast<uint16_t>(chunk));
        inQue_.EnQue(gradLocal);
        gradLocal = inQue_.DeQue<T>();
        __ubuf__ T* gradBuf = (__ubuf__ T*)gradLocal.GetPhyAddr();
        // 在 __aicore__ 层拆 vlT1 块 + tail (ScatterGradRow 保持纯向量无分支)
        int64_t loopW = chunk / vlT1;
        int64_t tailW = chunk - loopW * vlT1;
        for (int64_t i = 0; i < loopW; ++i) {
            ScatterGradRow(yBaseAddr + (wOff + i * vlT1) * sW, gradBuf + i * vlT1, sW, vlT1);
        }
        if (tailW > 0) {
            ScatterGradRow(yBaseAddr + (wOff + loopW * vlT1) * sW, gradBuf + loopW * vlT1, sW,
                           static_cast<uint16_t>(tailW));
        }
        inQue_.FreeTensor(gradLocal);
    }
}

template <typename T>
__aicore__ inline int64_t Pool3DGradKsizeOne<T>::ScatterGradHwPacked(__ubuf__ T* yBaseAddr, int64_t gradOff,
                                                                     int64_t wOutSlice, int64_t hOutIdx,
                                                                     int64_t rowsInBlock, int64_t r, uint16_t sH,
                                                                     uint16_t sW, uint16_t vlT1, uint32_t magicW,
                                                                     int16_t shiftW)
{
    // wOutSlice 非 32 字节对齐时退化为逐行读, 避免 LoadGrad2D 多行时每行补齐到 32 导致 grad 带 padding
    int64_t hPack = (wOutSlice % (32 / sizeof(T)) == 0) ? (vlT1 / wOutSlice) : 1;
    int64_t rowsAvailD = tilingData_.hOut - hOutIdx;
    int64_t rowsAvailBlock = (rowsInBlock - r + tilingData_.sH - 1) / tilingData_.sH;
    int64_t rowsInPack = hPack < rowsAvailD ? hPack : rowsAvailD;
    rowsInPack = rowsInPack < rowsAvailBlock ? rowsInPack : rowsAvailBlock;
    if (rowsInPack < 1) {
        rowsInPack = 1;
    }
    LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
    LoadGrad2D(gradLocal, gradOff, static_cast<uint16_t>(rowsInPack), static_cast<uint16_t>(wOutSlice));
    inQue_.EnQue(gradLocal);
    gradLocal = inQue_.DeQue<T>();
    ScatterGradRowsPacked(yBaseAddr, (__ubuf__ T*)gradLocal.GetPhyAddr(), static_cast<uint16_t>(rowsInPack),
                          static_cast<uint16_t>(wOutSlice), sH, sW, static_cast<uint16_t>(tilingData_.outRowBufElems),
                          magicW, shiftW);
    inQue_.FreeTensor(gradLocal);
    return rowsInPack * tilingData_.sH;
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ProcessStrided()
{
    int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    int64_t alignRows = tilingData_.alignRows;
    int64_t startRow = 0;
    int64_t endRow = 0;
    if (coreId < tilingData_.rowTaskTail) {
        // 前 rowTaskTail 个核各多处理 alignRows 行(打包对齐组)
        startRow = coreId * (tilingData_.rowTaskPerCore + alignRows);
        endRow = startRow + tilingData_.rowTaskPerCore + alignRows;
    } else {
        startRow = coreId * tilingData_.rowTaskPerCore + tilingData_.rowTaskTail * alignRows;
        endRow = startRow + tilingData_.rowTaskPerCore;
    }

    // W 切片外层循环 + 输入行按 rowsPerBlock 分块, 每块(W 切片)整块填 0 + scatter 后一次写回 GM
    int64_t wInner = tilingData_.wInner;
    int64_t wOuter = (tilingData_.wIn + wInner - 1) / wInner;
    for (int64_t row = startRow; row < endRow; row += tilingData_.rowsPerBlock) {
        int64_t remaining = endRow - row;
        int64_t rowsInBlock = tilingData_.rowsPerBlock < remaining ? tilingData_.rowsPerBlock : remaining;
        for (int64_t wSlice = 0; wSlice < wOuter; ++wSlice) {
            int64_t wSliceStart = wSlice * wInner;
            int64_t wSliceLen = (tilingData_.wIn - wSliceStart < wInner) ? (tilingData_.wIn - wSliceStart) : wInner;
            BuildBlock(row, rowsInBlock, wSliceStart, wSliceLen);
        }
    }
}

} // namespace Pool3DGradKsizeOneNameSpace

#endif // POOL3D_GRAD_KSIZE_ONE_KERNEL_H_
