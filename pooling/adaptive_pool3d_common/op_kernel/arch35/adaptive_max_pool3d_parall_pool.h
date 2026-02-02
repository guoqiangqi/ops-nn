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
 * \file adaptive_max_pool3d_parall_pool.h
 * \brief
 */

#ifndef ADAPTIVE_MAX_POOL3D_PARALL_POOL_H_
#define ADAPTIVE_MAX_POOL3D_PARALL_POOL_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3d {
using namespace AscendC;
using namespace ops;

constexpr uint64_t UB_AGLIN_VALUE = 32;
constexpr uint64_t TRANSPOSE_BLOCK_SIZE = 512;
constexpr uint64_t VL_DATA_SIZE = 256;
constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t DATA_BLOCK_IN_VL = VL_DATA_SIZE / UB_AGLIN_VALUE;

struct BlockSplitParam {
    int64_t ncIdx;
    int64_t doIdx;
    int64_t hoIdx;
    int64_t woIdx;
    int64_t ncNum;
    int64_t doNum;
    int64_t hoNum;
    int64_t woNum;

    int64_t kerDStartIdx;
    int64_t kerHStartIdx;
    int64_t kerWStartIdx;

    int64_t diDataLen;
    int64_t hiDataLen;
    int64_t wiDataLen;
    int64_t xOffset;
};

template <typename T,typename U>
class AdaptiveMaxPool3dParaPool
{
public:
    __aicore__ inline AdaptiveMaxPool3dParaPool(
        const AdaptivePool3DTiling::AdaptivePool3dParaKernelTilingData &tilingData, TPipe &pipe) :
        tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices);
    __aicore__ inline void InitTiling();
    __aicore__ inline void Process();

private:
    __aicore__ inline void CalInputBlockPara(int64_t curBlockIdx, BlockSplitParam& blockPara);
    __aicore__ inline void CopyInput(
        int64_t ncNum, const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen, int64_t xOffset);
    __aicore__ inline void TransposeImpl(
        LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, int32_t rowNum, int32_t colNum);
    __aicore__ inline void TransposeIndicesImpl(
        LocalTensor<int32_t> xLocalTrans, LocalTensor<int32_t> xLocal, int32_t rowNum, int32_t colNum);
    __aicore__ inline void TransInput(
        int64_t ncNum, const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen);

    __aicore__ inline void CustomSelect(LocalTensor<T> inputLocal, LocalTensor<int32_t> inputIndex,
        LocalTensor<T> outLocal, LocalTensor<int32_t> outIndex, uint16_t repeatTimes, uint32_t srcStride);
    __aicore__ inline void CustomSelectOnW(
        LocalTensor<T> inputLocal,
        LocalTensor<T> outLocal, LocalTensor<int32_t> outIndex,
        uint16_t diDataLen, uint16_t hiDataLen, uint16_t kernelSize, uint16_t srcStride, uint32_t indexOfset);

    __aicore__ inline void MaxPoolOnW(
        const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen, int64_t woIdx, int64_t woNum);
    __aicore__ inline void MaxPoolOnH(
        const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t woNum, int64_t hoIdx, int64_t hoNum);
    __aicore__ inline void MaxPoolOnD(
        const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t woNum, int64_t doIdx, int64_t doNum);
    __aicore__ inline void TransOut(int64_t doNum, int64_t hoNum, int64_t woNum, int64_t indexOffset);

    __aicore__ inline void CopyOut(
        int64_t curNcFactor, int64_t curDoFactor, int64_t curHoFactor, int64_t curWoFactor, int64_t yGmOffset);

protected:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inputQue;
    TQue<QuePosition::VECOUT, 1> maxQue;
    TQue<QuePosition::VECOUT, 1> maxIndexQue;

    TBuf<> maxBuffer_;
    TBuf<> maxIndexBuffer_;

    GlobalTensor<T> xGm, maxGm;
    GlobalTensor<int32_t> indicesGm;

    int64_t N = 1;
    int64_t C = 1;
    int64_t Di = 1;
    int64_t Hi = 1;
    int64_t Wi = 1;
    int64_t Do = 1;
    int64_t Ho = 1;
    int64_t Wo = 1;
    int64_t inDHW_ = 1;
    int64_t inHW_ = 1;

    // 
    int64_t ncFactor = 0;
    int64_t doFactor = 0;
    int64_t hoFactor = 0;
    int64_t woFactor = 0;
    int64_t ncTail = 0;
    int64_t doTail = 0;
    int64_t hoTail = 0;
    int64_t woTail = 0;

    // 
    int64_t ncOuter = 0;
    int64_t doOuter = 0;
    int64_t hoOuter = 0;
    int64_t woOuter = 0;

    int64_t blockFactor = 0; // UB
    // int64_t useCoreNum = 0;  // 
    int64_t blockTail = 0;   // 

    int64_t dhwOutStride = 0;
    int64_t hwOutStride = 0;

    int64_t startBlockIdx = 0; // id
    int64_t endBlockIdx = 0;   // id

    SELMODE selMode = SELMODE::VSEL_TENSOR_TENSOR_MODE;
    // const int32_t VL_NUM = 64; // Vector calculate length / float size

    const int32_t VL_NUM = VL_DATA_SIZE / sizeof(T);
    BlockSplitParam blockPara_;
    const AdaptivePool3DTiling::AdaptivePool3dParaKernelTilingData tilingData_;

};

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::InitTiling()
{
    N = tilingData_.N;
    C = tilingData_.C;
    Di = tilingData_.Di;
    Hi = tilingData_.Hi;
    Wi = tilingData_.Wi;
    Do = tilingData_.Do;
    Ho = tilingData_.Ho;
    Wo = tilingData_.Wo;

    blockFactor = tilingData_.blockFactor;
    blockTail = tilingData_.blockTail;
    ncFactor = tilingData_.ncFactor;
    woFactor = tilingData_.woFactor;
    hoFactor = tilingData_.hoFactor;
    doFactor = tilingData_.doFactor;
    doOuter = tilingData_.doOuter;
    doTail = tilingData_.doTail;
    hoOuter = tilingData_.hoOuter;
    hoTail = tilingData_.hoTail;
    woOuter = tilingData_.woOuter;
    woTail = tilingData_.woTail;
    ncOuter = tilingData_.ncOuter;
    ncTail = tilingData_.ncTail;

    dhwOutStride = Do * Ho * Wo;
    hwOutStride = Ho * Wo;
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices)
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    InitTiling();

    inDHW_ = Di * Hi * Wi;
    inHW_ = Hi * Wi;
    int64_t curHandleBlockNum = blockFactor;
    if (GetBlockIdx() == tilingData_.useCoreNum - 1) {
        curHandleBlockNum = blockTail;
    }
    startBlockIdx = GetBlockIdx() * blockFactor;
    endBlockIdx = startBlockIdx + curHandleBlockNum;

    xGm.SetGlobalBuffer((__gm__ T*)x);
    maxGm.SetGlobalBuffer((__gm__ T*)y);
    indicesGm.SetGlobalBuffer((__gm__ int32_t*)indices);

    // que
    pipe_.InitBuffer(inputQue, 1, 48 * 1024); // VL_NUM*diFactor*hiFactor*wiFactorAlign*sizeof(T) 

    pipe_.InitBuffer(maxQue, 1, 48 * 1024); // VL_NUM*diFactor*hiFactor*wiFactorAlign*sizeof(float)
    pipe_.InitBuffer(maxBuffer_, 48 * 1024);       // VL_NUM*diFactor*hiFactor*wiFactor16Align*sizeof(float)
    pipe_.InitBuffer(maxIndexQue, 1, 48 * 1024);    // VL_NUM*diFactor*hiFactor*woFactorAlign*sizeof(int32)
    pipe_.InitBuffer(maxIndexBuffer_, 48 * 1024);    // VL_NUM*diFactor*hiFactor*woFactorAlign*sizeof(int32)
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::CalInputBlockPara(
    int64_t curBlockIdx, BlockSplitParam& blockPara)
{
    int64_t dhwOuter = doOuter * hoOuter * woOuter;
    int64_t hwOuter = hoOuter * woOuter;

    blockPara.ncIdx = curBlockIdx / dhwOuter;
    blockPara.ncNum = (blockPara.ncIdx == (ncOuter - 1)) ? ncTail : ncFactor;
    /* ncdhw */
    int64_t blockIdxOnNc = curBlockIdx % dhwOuter;
    blockPara.doIdx = blockIdxOnNc / hwOuter;
    blockPara.doNum = (blockPara.doIdx == (doOuter - 1)) ? doTail : doFactor;

    int64_t blockIdxOnD = blockIdxOnNc % hwOuter;
    blockPara.hoIdx = blockIdxOnD / woOuter;
    blockPara.hoNum = (blockPara.hoIdx == (hoOuter - 1)) ? hoTail : hoFactor;

    int64_t blockIdxOnDH = blockIdxOnD % woOuter;
    blockPara.woIdx = blockIdxOnDH % woOuter;
    blockPara.woNum = (blockPara.woIdx == (woOuter - 1)) ? woTail : woFactor;

    blockPara.kerDStartIdx = ((blockPara.doIdx * doFactor) * Di) / Do;
    blockPara.kerHStartIdx = ((blockPara.hoIdx * hoFactor) * Hi) / Ho;
    blockPara.kerWStartIdx = ((blockPara.woIdx * woFactor) * Wi) / Wo;
    int32_t kerDEndIdx = Ceil((blockPara.doIdx * doFactor + blockPara.doNum) * Di, Do);
    int32_t kerHEndIdx = Ceil((blockPara.hoIdx * hoFactor + blockPara.hoNum) * Hi, Ho);
    int32_t kerWEndIdx = Ceil((blockPara.woIdx * woFactor + blockPara.woNum) * Wi, Wo);

    blockPara.diDataLen = kerDEndIdx - blockPara.kerDStartIdx;
    blockPara.hiDataLen = kerHEndIdx - blockPara.kerHStartIdx;
    blockPara.wiDataLen = kerWEndIdx - blockPara.kerWStartIdx;
    blockPara.xOffset = blockPara.ncIdx * ncFactor * inDHW_ + blockPara.kerDStartIdx * inHW_ +
                        blockPara.kerHStartIdx * Wi + blockPara.kerWStartIdx;
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::CopyInput(
    int64_t ncNum, const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen, int64_t xOffset)
{
    LocalTensor<T> xLocal = inputQue.AllocTensor<T>();

    const uint8_t wiDataAlign = ops::CeilAlign(wiDataLen, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    // printf("BlockIdx=%d, wiFactor=%d, wiDataAlign=%d", GetBlockIdx(), wiDataLen, wiDataAlign);

    DataCopyExtParams paramsIn = {static_cast<uint16_t>(hiDataLen),
                                  static_cast<uint32_t>(wiDataLen * sizeof(T)),
                                  static_cast<uint32_t>((Wi - wiDataLen) * sizeof(T)),
                                  static_cast<uint32_t>(0),
                                  static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    for (int64_t ncIdx = 0; ncIdx < ncNum; ncIdx++) {
        auto ncOffset = xOffset + ncIdx * inDHW_;
        for (int64_t dIdx = 0; dIdx < diDataLen; dIdx++) {
            auto srcOffset = ncOffset + dIdx * inHW_;
            auto dstOffset = (ncIdx * diDataLen + dIdx) * hiDataLen * wiDataAlign;
            DataCopyPad(xLocal[dstOffset], xGm[srcOffset], paramsIn, padParams);
        }
    }
    inputQue.EnQue(xLocal);
}

template <typename T, typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::TransposeImpl(
    LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, int32_t rowNum, int32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    // printf("BlockIdx=%d, rowNum=%d, colNum=%d", GetBlockIdx(), rowNum, colNum);
    uint64_t transPoseAlign = UB_AGLIN_VALUE / sizeof(T);
    if (colNum == transPoseAlign) {
        /* repeat16*8b3216*16B16 */
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        /* dstSride16*sizeof(T), srcSride16dataBlock */
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / UB_AGLIN_VALUE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;
        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = (uint64_t)(xLocal[i * transPoseAlign].GetPhyAddr());
            dstList[i] = (uint64_t)(xLocalTrans[i * rowNum].GetPhyAddr());
        }
        if constexpr (IsSameType<T, float>::value) {
            for (int32_t i = 0; i < 8; i++) {
                dstList[i * 2] = (uint64_t)(xLocalTrans[i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = (uint64_t)(xLocalTrans[i * rowNum + transPoseAlign].GetPhyAddr());
            }
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        /* repeatTimes1 */
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        /* repeat,16*8b3216*16B1616 */
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] = (uint64_t)(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = (uint64_t)(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            if constexpr (IsSameType<T, float>::value) {
                for (int32_t i = 0; i < 8; i++) {
                    dstList[i * 2] = (uint64_t)(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                    dstList[i * 2 + 1] = (uint64_t)(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
                }
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::TransposeIndicesImpl(
    LocalTensor<int32_t> xLocalTrans, LocalTensor<int32_t> xLocal, int32_t rowNum, int32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = UB_AGLIN_VALUE / sizeof(int32_t);
    if (colNum == transPoseAlign) {
        /* repeat16*8b3216*16B16 */
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        /* dstSride16*sizeof(T), srcSride16dataBlock */
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(int32_t) / UB_AGLIN_VALUE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = (uint64_t)(xLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < 8; i++) {
            dstList[i * 2] = (uint64_t)(xLocalTrans[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = (uint64_t)(xLocalTrans[i * rowNum + transPoseAlign].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<float>(dstList, srcList, transDataParams);
    } else {
        /* repeatTimes1 */
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        /* repeat,16*8b3216*16B1616 */
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] = (uint64_t)(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < 8; i++) {
                dstList[i * 2] = (uint64_t)(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = (uint64_t)(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<float>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::TransInput(
    int64_t ncNum, const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen)
{
    const uint8_t wiDataAlign = ops::CeilAlign(wiDataLen, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    LocalTensor<T> xLocal = inputQue.DeQue<T>();
    // LocalTensor<T> xLocalTransVL = inputTransBuffer.Get<T>();
    LocalTensor<T> xLocalTransVL = maxQue.AllocTensor<T>();
    TransposeImpl(xLocalTransVL, xLocal, VL_NUM, diDataLen * hiDataLen * wiDataAlign);
    inputQue.FreeTensor(xLocal);
    maxQue.EnQue(xLocalTransVL);
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::CustomSelect(
    LocalTensor<T> inputLocal, LocalTensor<int32_t> inputIndex,
    LocalTensor<T> outLocal, LocalTensor<int32_t> outIndex,
    uint16_t repeatTimes, uint32_t srcStride)
{
    __ubuf__ T *inputAddr = (__ubuf__ T *)inputLocal.GetPhyAddr();
    __ubuf__ int32_t *inputIndexAddr = (__ubuf__ int32_t *)inputIndex.GetPhyAddr();

    __ubuf__ T *outAddr = (__ubuf__ T *)outLocal.GetPhyAddr();
    __ubuf__ int32_t *outIndexAddr = (__ubuf__ int32_t *)outIndex.GetPhyAddr();

    int64_t vfSize = platform::GetVRegSize();
    int64_t vfLen = platform::GetVRegSize() / sizeof(T);
    /* T位宽为B16、index位宽为B32时有差异 */
    int64_t vfLenInt = platform::GetVRegSize() / sizeof(int32_t);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> inputReg;
        MicroAPI::RegTensor<int32_t> inputIndexReg;
        MicroAPI::RegTensor<T> maxReg;
        MicroAPI::RegTensor<int32_t> maxIndexReg;
        MicroAPI::RegTensor<int32_t> maxIndexReg1;

        MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg indexMask = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg cmpMask = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg cmpMaskNan = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg cmpIndexMask = MicroAPI::CreateMask<int32_t>();

        for (uint16_t i = 0; i < repeatTimes; i++) {
            auto srcOfset = inputAddr + i * srcStride * vfLen;
            auto srcIdxOfset = inputIndexAddr + i * srcStride * vfLen;
            auto dstOfset = outAddr + i * vfLen;
            auto dstIdxOfset = outIndexAddr +  i * vfLen;

            MicroAPI::DataCopy(maxReg, srcOfset);
            MicroAPI::DataCopy(maxIndexReg, srcIdxOfset);
            if constexpr (!IsSameType<T, float>::value) {
                MicroAPI::DataCopy(maxIndexReg1, srcIdxOfset + vfLenInt);
            }
            for (uint16_t k = 1; k < kernelSize; k++) {
                MicroAPI::DataCopy(inputReg, srcOfset + k * vfLen);
                MicroAPI::Compare<T, CMPMODE::GT>(cmpMask, maxReg, inputReg, fullMask);
                MicroAPI::Compare<T, CMPMODE::EQ>(cmpMaskNan, inputReg, inputReg, fullMask);
                MicroAPI::Not(cmpMaskNan, cmpMaskNan, fullMask);
                MicroAPI::Or(cmpMask, cmpMask, cmpMaskNan, fullMask);
                AscendC::MicroAPI::Select(maxReg, inputReg, maxReg, cmpMask);

                if constexpr (IsSameType<T, float>::value) {
                    MicroAPI::DataCopy(inputIndexReg, srcIdxOfset + k * vfLen);
                    AscendC::MicroAPI::Select(maxIndexReg, inputIndexReg, maxIndexReg, cmpMask);
                } else {
                    MicroAPI::DataCopy(inputIndexReg, srcIdxOfset + k * vfLen);
                    AscendC::MicroAPI::UnPack<AscendC::MicroAPI::HighLowPart::LOWEST>(cmpIndexMask, cmpMask);
                    AscendC::MicroAPI::Select(maxIndexReg, inputIndexReg, maxIndexReg, cmpIndexMask);

                    MicroAPI::DataCopy(inputIndexReg, srcIdxOfset + k * vfLen + vfLenInt);
                    AscendC::MicroAPI::UnPack<AscendC::MicroAPI::HighLowPart::HIGHEST>(cmpIndexMask, cmpMask);
                    AscendC::MicroAPI::Select(maxIndexReg1, inputIndexReg, maxIndexReg1, cmpIndexMask);
                }
            }

            MicroAPI::DataCopy(dstOfset, maxReg, fullMask);
            MicroAPI::DataCopy(dstIdxOfset, maxIndexReg, indexMask);
            if constexpr (!IsSameType<T, float>::value) {
                MicroAPI::DataCopy(dstIdxOfset + vfLenInt, maxIndexReg1, indexMask);
            }
        }
    }
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::CustomSelectOnW(
    LocalTensor<T> inputLocal,
    LocalTensor<T> outLocal, LocalTensor<int32_t> outIndex,
    uint16_t diDataLen, uint16_t hiDataLen, uint16_t kernelSize, uint16_t srcStride, uint32_t indexOfset)
{
    __ubuf__ T *inputAddr = (__ubuf__ T *)inputLocal.GetPhyAddr();

    __ubuf__ T *outAddr = (__ubuf__ T *)outLocal.GetPhyAddr();
    __ubuf__ int32_t *outIndexAddr = (__ubuf__ int32_t *)outIndex.GetPhyAddr();

    int64_t vfSize = platform::GetVRegSize();
    int64_t vfLen = platform::GetVRegSize() / sizeof(T);
    /* T位宽为B16、index位宽为B32时有差异 */
    int64_t vfLenInt = platform::GetVRegSize() / sizeof(int32_t);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> inputReg;
        MicroAPI::RegTensor<int32_t> inputIndexReg;
        MicroAPI::RegTensor<T> maxReg;
        MicroAPI::RegTensor<int32_t> maxIndexReg;
        MicroAPI::RegTensor<int32_t> maxIndexReg1;

        MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg indexMask = MicroAPI::CreateMask<int32_t>();
        MicroAPI::MaskReg cmpMask = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg cmpMaskNan = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg cmpIndexMask = MicroAPI::CreateMask<int32_t>();

        for (uint16_t dIdx = 0; dIdx < diDataLen; dIdx++) {
            auto srcOfsetOnD = inputAddr + dIdx * hiDataLen * srcStride * vfLen;
            auto dstOfsetOnD = outAddr + i * dIdx * hiDataLen * vfLen;
            auto dstIdxOfsetOnD = outIndexAddr + dIdx * hiDataLen * vfLen;
            auto assistIdxOnD = dIdx * inHW_;

            for (uint16_t hIdx = 0; hIdx < hiDataLen; hIdx++) {
                auto srcOfset = srcOfsetOnD + hIdx * srcStride * vfLen;
                auto dstOfset = dstOfsetOnD + hIdx * vfLen;
                auto dstIdxOfset = dstIdxOfsetOnD + hIdx * vfLen;
                auto assistIdx = assistIdxOnD + hIdx * Wi + indexOfset;
                
                MicroAPI::DataCopy(maxReg, srcOfset);
                MicroAPI::Duplicate(inputIndexReg, assistIdx);
                MicroAPI::Duplicate(maxIndexReg, assistIdx);
                if constexpr (!IsSameType<T, float>::value) {
                    MicroAPI::Duplicate(maxIndexReg, assistIdx);
                }
                for (uint16_t k = 1; k < kernelSize; k++) {
                    MicroAPI::DataCopy(inputReg, srcOfset + k * vfLen);
                    MicroAPI::Compare<T, CMPMODE::GT>(cmpMask, maxReg, inputReg, fullMask);
                    MicroAPI::Compare<T, CMPMODE::EQ>(cmpMaskNan, inputReg, inputReg, fullMask);
                    MicroAPI::Not(cmpMaskNan, cmpMaskNan, fullMask);
                    MicroAPI::Or(cmpMask, cmpMask, cmpMaskNan, fullMask);
                    AscendC::MicroAPI::Select(maxReg, inputReg, maxReg, cmpMask);

                    if constexpr (IsSameType<T, float>::value) {
                        MicroAPI::Adds(inputIndexReg, inputIndexReg + k);
                        AscendC::MicroAPI::Select(maxIndexReg, inputIndexReg, maxIndexReg, cmpMask);
                    } else {
                        MicroAPI::Adds(inputIndexReg, inputIndexReg + k);
                        AscendC::MicroAPI::UnPack<AscendC::MicroAPI::HighLowPart::LOWEST>(cmpIndexMask, cmpMask);
                        AscendC::MicroAPI::Select(maxIndexReg, inputIndexReg, maxIndexReg, cmpIndexMask);

                        AscendC::MicroAPI::UnPack<AscendC::MicroAPI::HighLowPart::HIGHEST>(cmpIndexMask, cmpMask);
                        AscendC::MicroAPI::Select(maxIndexReg1, inputIndexReg, maxIndexReg1, cmpIndexMask);
                    }
                }
            }
            MicroAPI::DataCopy(dstOfset, maxReg, fullMask);
            MicroAPI::DataCopy(dstIdxOfset, maxIndexReg, indexMask);
            if constexpr (!IsSameType<T, float>::value) {
                MicroAPI::DataCopy(dstIdxOfset + vfLenInt, maxIndexReg1, indexMask);
            }
        }
    }
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::MaxPoolOnW(
    const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen, int64_t woIdx, int64_t woNum)
{
    LocalTensor<T> xTransLocal = maxQue.DeQue<T>();

    LocalTensor<T> maxBuffer = maxBuffer_.Get<T>();
    LocalTensor<int32_t> maxIndexBuffer = maxIndexBuffer_.Get<int32_t>();

    const uint8_t wiDataAlign = ops::CeilAlign(wiDataLen, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    auto repeat = diDataLen * hiDataLen;  // mask512B64uint8, 64
    uint64_t mask = VL_DATA_SIZE / sizeof(T);
    int32_t kerWStartIdxGlobal = ((woIdx * woFactor) * Wi) / Wo;
    for (int32_t kernelIdx = 0; kernelIdx < woNum; kernelIdx++) {
        int32_t kerWStartIdx = ((woIdx * woFactor + kernelIdx) * Wi) / Wo;
        int32_t kerWEndIdx = Ceil((woIdx * woFactor + kernelIdx + 1) * Wi, Wo);
        auto kernelSize = kerWEndIdx - kerWStartIdx;

        auto kerWOffset = kerWStartIdx - kerWStartIdxGlobal;
        auto inputOffset = kerWOffset * VL_NUM;
        auto maxBufferOffset = kernelIdx * diDataLen * hiDataLen * VL_NUM;

        CustomSelectOnW(xTransLocal[inputOffset],
                        maxBuffer[maxBufferOffset], maxIndexBuffer[maxBufferOffset],
                        diDataLen, hiDataLen, kernelSize, wiDataAlign, kerWOffset);
    }
    maxQue.EnQue(xTransLocal);
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::MaxPoolOnH(
    const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t woNum, int64_t hoIdx, int64_t hoNum)
{
    LocalTensor<T> wTransLocal = maxBuffer_.Get<T>();
    LocalTensor<int32_t> maxIndexInLocal = maxIndexBuffer_.Get<int32_t>();

    LocalTensor<T> maxOutLocal = maxQue.DeQue<T>();
    LocalTensor<int32_t> maxIndexOutLocal = maxIndexQue.AllocTensor<int32_t>();

    const uint8_t woNumAlign = ops::CeilAlign(woNum, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    auto repeat = woNum * diDataLen;
    uint64_t mask = VL_DATA_SIZE / sizeof(T);
    int32_t kerHStartIdxGlobal = ((hoIdx * hoFactor) * Hi) / Ho;
    for (int kernelIdx = 0; kernelIdx < hoNum; kernelIdx++) {
        int32_t kerHStartIdx = ((hoIdx * hoFactor + kernelIdx) * Hi) / Ho;
        int32_t kerHEndIdx = Ceil((hoIdx * hoFactor + kernelIdx + 1) * Hi, Ho);
        auto kernelSize = kerHEndIdx - kerHStartIdx;

        auto kerHOffset = kerHStartIdx - kerHStartIdxGlobal;
        auto inputOffset = kerHOffset * VL_NUM;
        auto maxBufferOffset = kernelIdx * woNumAlign * diDataLen * VL_NUM;
        CustomSelect(wTransLocal[inputOffset], maxIndexInLocal[inputOffset],
                     maxOutLocal[maxBufferOffset], maxIndexOutLocal[maxBufferOffset],
                     repeat, kernelSize, hiDataLen);
        }
    }
    maxIndexQue.EnQue(maxIndexOutLocal);
}


template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::MaxPoolOnD(
    const uint8_t diDataLen, const uint8_t hoNum, const uint8_t woNum, int64_t doIdx, int64_t DoNum)
{
    LocalTensor<T> hTransLocal = maxQue.DeQue<T>();
    LocalTensor<int32_t> maxIndexInLocal = maxIndexQue.DeQue<int32_t>();

    LocalTensor<T> maxOutLocal = maxBuffer_.Get<T>();
    LocalTensor<int32_t> maxIndexOutLocal = maxIndexBuffer_.Get<int32_t>();

    const uint8_t woNumAlign = ops::CeilAlign(woNum, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    auto repeat = hoNum * woNumAlign;
    uint64_t mask = VL_DATA_SIZE / sizeof(T);
    int32_t kerDStartIdxGlobal = ((doIdx * doFactor) * Di) / Do;
    for (int kernelIdx = 0; kernelIdx < DoNum; kernelIdx++) {
        int32_t kerDStartIdx = ((kernelIdx + doIdx * doFactor) * Di) / Do;
        int32_t kerDEndIdx = Ceil((kernelIdx + doIdx * doFactor + 1) * Di, Do);
        auto kernelSize = kerDEndIdx - kerDStartIdx;

        auto kerDOffset = kerDStartIdx - kerDStartIdxGlobal;
        auto inputOffset = kerDOffset * VL_NUM;
        auto maxBufferOffset = kernelIdx * repeat * VL_NUM;
        CustomSelect(hTransLocal[inputOffset], maxIndexInLocal[inputOffset],
                     maxOutLocal[maxBufferOffset], maxIndexOutLocal[maxBufferOffset],
                     repeat, kernelSize, diDataLen);
    }
    maxQue.EnQue(hTransLocal);
    maxIndexQue.EnQue(maxIndexInLocal);
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::TransOut(
    int64_t doNum, int64_t hoNum, int64_t woNum, int64_t indexOffset)
{
    // auto curWoFactorAlign = ops::CeilAlign(woNum, 16L);
    const uint8_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(UB_AGLIN_VALUE / sizeof(T)));
    const uint8_t woNumIntAlign = ops::CeilAlign(woNum, static_cast<int64_t>(UB_AGLIN_VALUE / sizeof(int32_t)));

    LocalTensor<T> maxBuffer = maxBuffer_.Get<T>();
    LocalTensor<int32_t> maxIndexBuffer = maxIndexBuffer_.Get<int32_t>();
    Adds(maxIndexBuffer, maxIndexBuffer, (int32_t)indexOffset, hoFactor * woNumIntAlign * doFactor * VL_NUM);

    LocalTensor<T> yLocal = maxQue.DeQue<T>();
    LocalTensor<int32_t> indexLocal = maxIndexQue.DeQue<int32_t>();

    /* 5HD transposerowNum16 */
    auto rowNum = ops::CeilAlign(static_cast<uint64_t>(doNum * hoNum * woNumAlign), TRANS_ADDR_LEN);
    /* rowNum16trans5HD */
    TransposeImpl(yLocal, maxBuffer, rowNum, VL_NUM);
    TransposeIndicesImpl(indexLocal, maxIndexBuffer, rowNum, VL_NUM);

    maxQue.EnQue(yLocal);
    maxIndexQue.EnQue(indexLocal);
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::CopyOut(
    int64_t ncNum, int64_t doNum, int64_t hoNum, int64_t woNum, int64_t yGmOffset)
{
    const uint8_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(UB_AGLIN_VALUE / sizeof(T)));
    const uint8_t woNumIntAlign = ops::CeilAlign(woNum, static_cast<int64_t>(UB_AGLIN_VALUE / sizeof(int32_t)));

    LocalTensor<T> yLocal = maxQue.DeQue<T>();

    DataCopyExtParams paramsOut2;
    paramsOut2.blockCount = hoNum;
    paramsOut2.blockLen = woNum * sizeof(T);
    paramsOut2.srcStride = 0;
    paramsOut2.dstStride = (Wo - woNum) * sizeof(T);

    // printf("BlockIdx=%d, doNum=%d, hoNum=%d, woNum=%d", GetBlockIdx(), doNum, hoNum, woNum);
    auto hwInStride = ops::CeilAlign(doNum * hoNum * woNumAlign, 16L);
    for (int64_t ncIdx = 0; ncIdx < ncNum; ncIdx++) {
        auto ncSrcOffset = ncIdx * hwInStride;
        auto ncDstOffset = yGmOffset + ncIdx * dhwOutStride;

        for (int64_t doIdx = 0; doIdx < doNum; doIdx++) {
            auto dstAddr = ncDstOffset + doIdx * hwOutStride;
            auto srcAddr = ncSrcOffset + doIdx * hoNum * woNumAlign;
            DataCopyPad(maxGm[dstAddr], yLocal[srcAddr], paramsOut2);
        }
    }
    maxQue.FreeTensor(yLocal);

    paramsOut2.blockLen = woNum * sizeof(int32_t);
    paramsOut2.dstStride = (Wo - woNum) * sizeof(int32_t);
    LocalTensor<int32_t> indexLocal = maxIndexQue.DeQue<int32_t>();
    for (int64_t ncIdx = 0; ncIdx < ncNum; ncIdx++) {
        for (int64_t doIdx = 0; doIdx < doNum; doIdx++) {
            auto dstAddr = yGmOffset + ncIdx * dhwOutStride + doIdx * hwOutStride;
            auto srcAddr = ncIdx * Ceil(doNum * hoNum * woNumIntAlign, 16) * 16 +
                           doIdx * hoNum * woNumIntAlign;
            DataCopyPad(indicesGm[dstAddr], indexLocal[srcAddr], paramsOut2);
        }
    }
    maxIndexQue.FreeTensor(indexLocal);
}

template <typename T,typename U>
__aicore__ inline void AdaptiveMaxPool3dParaPool<T, U>::Process()
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }

    for (auto curIdx = startBlockIdx; curIdx < endBlockIdx; curIdx++) {
        if (curIdx == startBlockIdx) {
            CalInputBlockPara(curIdx, blockPara_);
        }
        auto ncIdx = blockPara_.ncIdx;
        auto doIdx = blockPara_.doIdx;
        auto hoIdx = blockPara_.hoIdx;
        auto woIdx = blockPara_.woIdx;
        auto ncNum = blockPara_.ncNum;
        auto doNum = blockPara_.doNum;
        auto hoNum = blockPara_.hoNum;
        auto woNum = blockPara_.woNum;

        auto kerDStartIdx = blockPara_.kerDStartIdx;
        auto kerHStartIdx = blockPara_.kerHStartIdx;
        auto kerWStartIdx = blockPara_.kerWStartIdx;

        auto diDataLen = blockPara_.diDataLen;
        auto hiDataLen = blockPara_.hiDataLen;
        auto wiDataLen = blockPara_.wiDataLen;
        auto xOffset = blockPara_.xOffset;

        if (curIdx == startBlockIdx) {
            CopyInput(ncNum, diDataLen, hiDataLen, wiDataLen, xOffset);
        }
        TransInput(ncNum, diDataLen, hiDataLen, wiDataLen);

        if (curIdx != endBlockIdx - 1) {
            CalInputBlockPara(curIdx + 1, blockPara_);
            CopyInput(blockPara_.ncNum, blockPara_.diDataLen, blockPara_.hiDataLen,
                      blockPara_.wiDataLen, blockPara_.xOffset);
        }

        /* shape: [woNum, hiDataLen, diDataLen, vl] */
        MaxPoolOnW(diDataLen, hiDataLen, wiDataLen, woIdx, woNum);

        /* shape: [hoNum, woNumAlign, diDataLen, vl] */
        MaxPoolOnH(diDataLen, hiDataLen, woNum, hoIdx, hoNum);

        /* shape: [doNum, hoNum, woNumAlign, vl] */
        MaxPoolOnD(diDataLen, hoNum, woNum, doIdx, doNum);

        int64_t yOffset = ncIdx * ncFactor * dhwOutStride +
                          doIdx * doFactor * hwOutStride +
                          hoIdx * hoFactor * Wo +
                          woIdx * woFactor;
        int64_t indexOffset = kerDStartIdx * inHW_ + kerHStartIdx * Wi + kerWStartIdx;

        TransOut(doNum, hoNum, woNum, indexOffset);
        CopyOut(ncNum, doNum, hoNum, woNum, yOffset);
    }
}
} // namespace AdaptiveMaxPool3d
#endif // ADAPTIVE_MAX_POOL3D_PARALL_POOL_H_
