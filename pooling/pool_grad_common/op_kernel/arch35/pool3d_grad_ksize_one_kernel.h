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

namespace Pool3DGradKsizeOneNameSpace {
using namespace AscendC;
using namespace Pool3DGradNameSpace;

constexpr uint32_t BUFFER_NUM = 2;

template <typename T>
class Pool3DGradKsizeOne {
public:
    __aicore__ inline Pool3DGradKsizeOne(TPipe& pipe, const MaxPool3DGradKsizeOneTilingData& tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInIdentity(int64_t gmOffset, uint32_t elems);
    __aicore__ inline void CopyIdentity(uint32_t elems);
    __aicore__ inline void CopyOutIdentity(int64_t gmOffset, uint32_t elems);

    __aicore__ inline void BuildBlock(int64_t startRow, int64_t rowsInBlock);
    __simd_vf__ inline void ScatterGradRow(__ubuf__ T* yRowAddr, __ubuf__ T* gradRowAddr, uint16_t wOut, uint16_t sW,
                                           uint16_t vlT1);
    __simd_vf__ inline void ScatterGradRowsPacked(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t hPack,
                                                  uint16_t wOut, uint16_t sH, uint16_t sW, uint16_t outRowBufElems);
    __simd_vf__ inline void ScatterGradTile(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t startFlat,
                                            uint16_t totalElems, uint16_t hOut, uint16_t wOut, uint16_t sD, uint16_t sH,
                                            uint16_t sW, uint16_t hIn, uint16_t outRowBufElems);
    __simd_vf__ inline void ScatterGradTileNc(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr, uint16_t startFlat,
                                              uint16_t totalElems, uint16_t dOut, uint16_t hOut, uint16_t wOut,
                                              uint16_t sD, uint16_t sH, uint16_t sW, uint16_t dIn, uint16_t hIn,
                                              uint16_t outRowBufElems);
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
        pipe_.InitBuffer(outQue_, BUFFER_NUM, bufSize);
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
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyInIdentity(int64_t gmOffset, uint32_t elems)
{
    LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = elems * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(gradLocal, gradGm_[gmOffset], extParams, padParams);
    inQue_.EnQue(gradLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyIdentity(uint32_t elems)
{
    LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
    LocalTensor<T> gradLocal = inQue_.DeQue<T>();
    AscendC::Copy(yLocal, gradLocal, elems);
    inQue_.FreeTensor(gradLocal);
    outQue_.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::CopyOutIdentity(int64_t gmOffset, uint32_t elems)
{
    LocalTensor<T> yLocal = outQue_.DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = elems * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    extParams.rsv = 0;
    DataCopyPad(yGm_[gmOffset], yLocal, extParams);
    outQue_.FreeTensor(yLocal);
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
    for (int64_t offset = startElem; offset < endElem; offset += ubCapacity) {
        uint32_t elems = static_cast<uint32_t>((offset + ubCapacity > endElem) ? (endElem - offset) : ubCapacity);
        CopyInIdentity(offset, elems);
        CopyIdentity(elems);
        CopyOutIdentity(offset, elems);
    }
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradRow(__ubuf__ T* yRowAddr, __ubuf__ T* gradRowAddr,
                                                              uint16_t wOut, uint16_t sW, uint16_t vlT1)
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

    uint16_t loopW = wOut / vlT1;
    uint16_t tailW = wOut - loopW * vlT1;
    for (uint16_t i = 0; i < loopW; ++i) {
        Reg::LoadAlign<T>(gradReg, gradRowAddr + i * vlT1);
        Reg::Scatter(yRowAddr + i * vlT1 * sW, gradReg, indexReg, maskAll);
    }
    if (tailW > 0) {
        uint32_t tailCount = tailW;
        Reg::MaskReg tailMask = Reg::UpdateMask<RegIdxT>(tailCount);
        Reg::LoadAlign<T>(gradReg, gradRowAddr + loopW * vlT1);
        Reg::Scatter(yRowAddr + loopW * vlT1 * sW, gradReg, indexReg, tailMask);
    }
}

template <typename T>
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradRowsPacked(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr,
                                                                     uint16_t hPack, uint16_t wOut, uint16_t sH,
                                                                     uint16_t sW, uint16_t outRowBufElems)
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
    Reg::RegTensor<RegIdxT> constWOut;
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, 0);
    Reg::Duplicate(constWOut, static_cast<RegIdxT>(wOut));
    Reg::Div(rowReg, (Reg::RegTensor<RegIdxT>&)indexReg, constWOut, maskAll);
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
                                                               uint16_t hIn, uint16_t outRowBufElems)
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
    Reg::RegTensor<RegIdxT> hwSize;
    Reg::RegTensor<RegIdxT> wSize;
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(startFlat));
    Reg::Duplicate(hwSize, static_cast<RegIdxT>(hOut * wOut));
    Reg::Div(dReg, (Reg::RegTensor<RegIdxT>&)indexReg, hwSize, maskAll);
    Reg::Muls(tmpReg, dReg, static_cast<RegIdxT>(hOut * wOut), maskAll);
    Reg::Sub(tmpReg, (Reg::RegTensor<RegIdxT>&)indexReg, tmpReg, maskAll);
    Reg::Duplicate(wSize, static_cast<RegIdxT>(wOut));
    Reg::Div(hReg, tmpReg, wSize, maskAll);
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
__simd_vf__ inline void Pool3DGradKsizeOne<T>::ScatterGradTileNc(__ubuf__ T* yBaseAddr, __ubuf__ T* gradAddr,
                                                                 uint16_t startFlat, uint16_t totalElems, uint16_t dOut,
                                                                 uint16_t hOut, uint16_t wOut, uint16_t sD, uint16_t sH,
                                                                 uint16_t sW, uint16_t dIn, uint16_t hIn,
                                                                 uint16_t outRowBufElems)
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
    Reg::RegTensor<RegIdxT> dhwSize;
    Reg::RegTensor<RegIdxT> hwSize;
    Reg::RegTensor<RegIdxT> wSize;
    Reg::Arange((Reg::RegTensor<RegIdxT>&)indexReg, static_cast<RegIdxT>(startFlat));
    Reg::Duplicate(dhwSize, static_cast<RegIdxT>(dOut * hOut * wOut));
    Reg::Div(ncReg, (Reg::RegTensor<RegIdxT>&)indexReg, dhwSize, maskAll);
    Reg::Muls(tmpReg, ncReg, static_cast<RegIdxT>(dOut * hOut * wOut), maskAll);
    Reg::Sub(tmpReg, (Reg::RegTensor<RegIdxT>&)indexReg, tmpReg, maskAll);
    Reg::Duplicate(hwSize, static_cast<RegIdxT>(hOut * wOut));
    Reg::Div(dReg, tmpReg, hwSize, maskAll);
    Reg::Muls(dReg, dReg, static_cast<RegIdxT>(hOut * wOut), maskAll);
    Reg::Sub(tmpReg, tmpReg, dReg, maskAll);
    Reg::Duplicate(wSize, static_cast<RegIdxT>(wOut));
    Reg::Div(hReg, tmpReg, wSize, maskAll);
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
__aicore__ inline void Pool3DGradKsizeOne<T>::BuildBlock(int64_t startRow, int64_t rowsInBlock)
{
    int64_t dhIn = tilingData_.dIn * tilingData_.hIn;
    int64_t dhwOut = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    int64_t hwOut = tilingData_.hOut * tilingData_.wOut;

    LocalTensor<T> yBlock = outQue_.AllocTensor<T>();
    // 整块先填 0, 保证 stride>1 时非网格位置(补零位)被正确初始化
    Duplicate(yBlock, T(0), static_cast<uint32_t>(rowsInBlock * tilingData_.outRowBufElems));

    uint16_t vlT1 = static_cast<uint16_t>(platform::GetVRegSize() / sizeof(T));
    int64_t wOut = tilingData_.wOut;
    int64_t hOut = tilingData_.hOut;

    bool needPack = (wOut < vlT1) && (hOut * wOut < vlT1);
    if (needPack && tilingData_.dOut * hOut * wOut >= vlT1 && rowsInBlock % tilingData_.hIn == 0) {
        // D·H·W 打包: block 对齐到 d-slice(hIn), 一次 Reg::Scatter 打包 d*h*w
        int64_t nc = startRow / dhIn;
        int64_t d0 = (startRow - nc * dhIn) / tilingData_.hIn;
        int64_t dChunk = rowsInBlock / tilingData_.hIn;
        int64_t dOut0 = (d0 + tilingData_.sD - 1) / tilingData_.sD;
        int64_t dOut1 = (d0 + dChunk - 1) / tilingData_.sD;
        if (dOut0 <= dOut1) {
            int64_t gradPlanes = dOut1 - dOut0 + 1;
            int64_t gradTotal = gradPlanes * hOut * wOut;
            int64_t gradOff = nc * dhwOut + dOut0 * hwOut;
            int64_t baseRow = (dOut0 * tilingData_.sD - d0) * tilingData_.hIn;
            int64_t gradBufferElems = tilingData_.gradRowBufElems;
            for (int64_t g = 0; g < gradTotal; g += gradBufferElems) {
                int64_t chunk = (gradTotal - g < gradBufferElems) ? (gradTotal - g) : gradBufferElems;
                LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
                DataCopyExtParams extParams;
                extParams.blockCount = 1;
                extParams.blockLen = chunk * sizeof(T);
                extParams.srcStride = 0;
                extParams.dstStride = 0;
                extParams.rsv = 0;
                DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
                DataCopyPad(gradLocal, gradGm_[gradOff + g], extParams, padParams);
                inQue_.EnQue(gradLocal);
                gradLocal = inQue_.DeQue<T>();
                __ubuf__ T* gradBufAddr = (__ubuf__ T*)gradLocal.GetPhyAddr();
                __ubuf__ T* yTileBase = (__ubuf__ T*)yBlock.GetPhyAddr() + baseRow * tilingData_.outRowBufElems;
                for (int64_t gg = 0; gg < chunk; gg += vlT1) {
                    int64_t subChunk = (chunk - gg < vlT1) ? (chunk - gg) : vlT1;
                    ScatterGradTile(
                        yTileBase, gradBufAddr + gg, static_cast<uint16_t>(g + gg), static_cast<uint16_t>(subChunk),
                        static_cast<uint16_t>(hOut), static_cast<uint16_t>(wOut), static_cast<uint16_t>(tilingData_.sD),
                        static_cast<uint16_t>(tilingData_.sH), static_cast<uint16_t>(tilingData_.sW),
                        static_cast<uint16_t>(tilingData_.hIn), static_cast<uint16_t>(tilingData_.outRowBufElems));
                }
                inQue_.FreeTensor(gradLocal);
            }
        }
    } else if (needPack && tilingData_.ncTotal > 1 && rowsInBlock % dhIn == 0) {
        // NC·D·H·W 打包: block 对齐到 nc(dIn*hIn), 一次 Reg::Scatter 打包 nc*d*h*w
        int64_t nc0 = startRow / dhIn;
        int64_t ncChunk = rowsInBlock / dhIn;
        int64_t gradTotal = ncChunk * dhwOut;
        int64_t gradOff = nc0 * dhwOut;
        int64_t gradBufferElems = tilingData_.gradRowBufElems;
        for (int64_t g = 0; g < gradTotal; g += gradBufferElems) {
            int64_t chunk = (gradTotal - g < gradBufferElems) ? (gradTotal - g) : gradBufferElems;
            LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
            DataCopyExtParams extParams;
            extParams.blockCount = 1;
            extParams.blockLen = chunk * sizeof(T);
            extParams.srcStride = 0;
            extParams.dstStride = 0;
            extParams.rsv = 0;
            DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
            DataCopyPad(gradLocal, gradGm_[gradOff + g], extParams, padParams);
            inQue_.EnQue(gradLocal);
            gradLocal = inQue_.DeQue<T>();
            __ubuf__ T* gradBufAddr = (__ubuf__ T*)gradLocal.GetPhyAddr();
            for (int64_t gg = 0; gg < chunk; gg += vlT1) {
                int64_t subChunk = (chunk - gg < vlT1) ? (chunk - gg) : vlT1;
                ScatterGradTileNc((__ubuf__ T*)yBlock.GetPhyAddr(), gradBufAddr + gg, static_cast<uint16_t>(g + gg),
                                  static_cast<uint16_t>(subChunk), static_cast<uint16_t>(tilingData_.dOut),
                                  static_cast<uint16_t>(hOut), static_cast<uint16_t>(wOut),
                                  static_cast<uint16_t>(tilingData_.sD), static_cast<uint16_t>(tilingData_.sH),
                                  static_cast<uint16_t>(tilingData_.sW), static_cast<uint16_t>(tilingData_.dIn),
                                  static_cast<uint16_t>(tilingData_.hIn),
                                  static_cast<uint16_t>(tilingData_.outRowBufElems));
            }
            inQue_.FreeTensor(gradLocal);
        }
    } else {
        // W 拆 / H·W 打包
        int64_t r = 0;
        while (r < rowsInBlock) {
            int64_t row = startRow + r;
            int64_t nc = row / dhIn;
            int64_t rem = row - nc * dhIn;
            int64_t d = rem / tilingData_.hIn;
            int64_t h = rem - d * tilingData_.hIn;

            bool isStrided = (d % tilingData_.sD == 0) && (h % tilingData_.sH == 0);
            if (!isStrided) {
                ++r;
                continue;
            }
            int64_t dOutIdx = d / tilingData_.sD;
            int64_t hOutIdx = h / tilingData_.sH;
            int64_t gradOff = nc * dhwOut + dOutIdx * hwOut + hOutIdx * wOut;
            __ubuf__ T* yBaseAddr = (__ubuf__ T*)yBlock.GetPhyAddr() + r * tilingData_.outRowBufElems;

            if (wOut >= vlT1) {
                // W 拆: 按 gradBufferElems 分块读取 grad, 每块 ScatterGradRow 内部再拆 vlT1
                int64_t gradBufferElems = tilingData_.gradRowBufElems;
                for (int64_t wOff = 0; wOff < wOut; wOff += gradBufferElems) {
                    int64_t chunk = (wOut - wOff < gradBufferElems) ? (wOut - wOff) : gradBufferElems;
                    LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
                    DataCopyExtParams extParams;
                    extParams.blockCount = 1;
                    extParams.blockLen = chunk * sizeof(T);
                    extParams.srcStride = 0;
                    extParams.dstStride = 0;
                    extParams.rsv = 0;
                    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
                    DataCopyPad(gradLocal, gradGm_[gradOff + wOff], extParams, padParams);
                    inQue_.EnQue(gradLocal);
                    gradLocal = inQue_.DeQue<T>();
                    ScatterGradRow(yBaseAddr + wOff * tilingData_.sW, (__ubuf__ T*)gradLocal.GetPhyAddr(),
                                   static_cast<uint16_t>(chunk), static_cast<uint16_t>(tilingData_.sW), vlT1);
                    inQue_.FreeTensor(gradLocal);
                }
                r += tilingData_.sH;
            } else {
                // H·W 打包
                int64_t hPack = vlT1 / wOut;
                int64_t rowsAvailD = tilingData_.hOut - hOutIdx;
                int64_t rowsAvailBlock = (rowsInBlock - r + tilingData_.sH - 1) / tilingData_.sH;
                int64_t rowsInPack = hPack < rowsAvailD ? hPack : rowsAvailD;
                rowsInPack = rowsInPack < rowsAvailBlock ? rowsInPack : rowsAvailBlock;
                if (rowsInPack < 1) {
                    rowsInPack = 1;
                }
                LocalTensor<T> gradLocal = inQue_.AllocTensor<T>();
                DataCopyExtParams extParams;
                extParams.blockCount = 1;
                extParams.blockLen = rowsInPack * wOut * sizeof(T);
                extParams.srcStride = 0;
                extParams.dstStride = 0;
                extParams.rsv = 0;
                DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
                DataCopyPad(gradLocal, gradGm_[gradOff], extParams, padParams);
                inQue_.EnQue(gradLocal);
                gradLocal = inQue_.DeQue<T>();
                ScatterGradRowsPacked(yBaseAddr, (__ubuf__ T*)gradLocal.GetPhyAddr(), static_cast<uint16_t>(rowsInPack),
                                      static_cast<uint16_t>(wOut), static_cast<uint16_t>(tilingData_.sH),
                                      static_cast<uint16_t>(tilingData_.sW),
                                      static_cast<uint16_t>(tilingData_.outRowBufElems));
                inQue_.FreeTensor(gradLocal);
                r += rowsInPack * tilingData_.sH;
            }
        }
    }

    outQue_.EnQue(yBlock);

    // 整块一次写回 GM (连续行)
    LocalTensor<T> yOut = outQue_.DeQue<T>();
    DataCopyExtParams outParams;
    outParams.blockCount = static_cast<uint16_t>(rowsInBlock);
    outParams.blockLen = tilingData_.wIn * sizeof(T);
    outParams.srcStride = (tilingData_.outRowBufElems - tilingData_.wIn) * sizeof(T);
    outParams.dstStride = 0;
    outParams.rsv = 0;
    DataCopyPad(yGm_[startRow * tilingData_.wIn], yOut, outParams);
    outQue_.FreeTensor(yOut);
}

template <typename T>
__aicore__ inline void Pool3DGradKsizeOne<T>::ProcessStrided()
{
    int64_t coreId = static_cast<int64_t>(GetBlockIdx());
    int64_t startRow = 0;
    int64_t endRow = 0;
    if (coreId < tilingData_.rowTaskTail) {
        startRow = coreId * (tilingData_.rowTaskPerCore + 1);
        endRow = startRow + tilingData_.rowTaskPerCore + 1;
    } else {
        startRow = coreId * tilingData_.rowTaskPerCore + tilingData_.rowTaskTail;
        endRow = startRow + tilingData_.rowTaskPerCore;
    }

    // 遍历 y 的所有输入行(含 stride 间隙行), 按 rowsPerBlock 整块填 0 + scatter 后一次写回 GM
    for (int64_t row = startRow; row < endRow; row += tilingData_.rowsPerBlock) {
        int64_t remaining = endRow - row;
        int64_t rowsInBlock = tilingData_.rowsPerBlock < remaining ? tilingData_.rowsPerBlock : remaining;
        BuildBlock(row, rowsInBlock);
    }
}

} // namespace Pool3DGradKsizeOneNameSpace

#endif // POOL3D_GRAD_KSIZE_ONE_KERNEL_H_
