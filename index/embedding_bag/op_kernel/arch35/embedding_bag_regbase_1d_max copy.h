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


template <typename T,typename maskdType>
class AdaptiveMaxPool3dSmallPool
{
public:
    __aicore__ inline AdaptiveMaxPool3dSmallPool(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR workspace, TPipe* pipe,
        const AdaptiveMaxPool3dParallPoolTilingData* __restrict__ tiling);
    __aicore__ inline void InitTiling(const AdaptiveMaxPool3dParallPoolTilingData* __restrict__ tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitReset();
    __aicore__ inline void CalReset(const uint8_t diFactor, const uint8_t hiFactor);
    __aicore__ inline void CalInputBlockPara(int64_t curBlockIdx, BlockSplitParam& blockPara);
    __aicore__ inline void CopyInput(
        int64_t ncNum, const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen, int64_t xOffset);
    __aicore__ inline void TransposeImpl(
        LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, int32_t rowNum, int32_t colNum);
    __aicore__ inline void TransposeIndicesImpl(
        LocalTensor<int32_t> xLocalTrans, LocalTensor<int32_t> xLocal, int32_t rowNum, int32_t colNum);
    __aicore__ inline void TransInput(
        int64_t ncNum, const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen);

    __aicore__ inline void CustomDataCopyUbToUb(
        LocalTensor<T> dst, LocalTensor<T> src, uint16_t repeatTimes, uint32_t stride);
    __aicore__ inline void CustomSelect(LocalTensor<T> inputLocal, LocalTensor<int32_t> inputIndex,
        LocalTensor<T> outLocal, LocalTensor<int32_t> outIndex, uint16_t repeatTimes, uint32_t srcStride);

    __aicore__ inline void MaxPoolOnW(
        const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen, int64_t woIdx, int64_t woNum);
    __aicore__ inline void MaxPoolOnH(
        const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t woNum, int64_t hoIdx, int64_t hoNum);
    __aicore__ inline void MaxPoolOnD(
        const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t woNum, int64_t doIdx, int64_t doNum);
    __aicore__ inline void TransOut(int64_t doNum, int64_t hoNum, int64_t woNum, int64_t indexOffset);

    __aicore__ inline void MaxPoolW(
        const uint8_t diFactor, const uint8_t hiFactor, const uint8_t wiFactor, int64_t curWoIdx, int64_t curWoFactor);
    __aicore__ inline void MaxPoolH(
        const uint8_t diFactor, const uint8_t hiFactor, const uint8_t curWoFactor, int64_t curHoIdx,
        int64_t curHoFactor);
    __aicore__ inline void MaxPoolD(
        const uint8_t diFactor, const uint8_t hiFactor, const uint8_t curWoFactor, int64_t curDoIdx,
        int64_t curDoFactor);
    __aicore__ inline void TransOutAndIdx(
        int64_t curDoFactor, int64_t curHoFactor, int64_t curWoFactor, int64_t UbIdxOffset);
    __aicore__ inline void CopyOut(
        int64_t curNcFactor, int64_t curDoFactor, int64_t curHoFactor, int64_t curWoFactor, int64_t yGmOffset);
    __aicore__ inline void OutTranspose(
        LocalTensor<float> xLocalTrans, LocalTensor<float> xLocal, int32_t rowNum, int32_t colNum);

    TQue<QuePosition::VECIN, 1> inputQue;
    TQue<QuePosition::VECOUT, 1> maxQue;
    TQue<QuePosition::VECOUT, 1> maxIndexQue;
    // TBuf<> inputTransBuffer;

    TBuf<> maxBuffer_;
    TBuf<> maxIndexBuffer_;
    // TBuf<> maxIndexTransBuffer_;


    TBuf<> cmpMaskBuffer;
    TBuf<> cmpNanMaskBuffer;
    TBuf<> resetIndexBuf;
    TBuf<> nextCmpBuffer;
    // TBuf<> maxBuffer_;
    // TBuf<> mulWIdxBuffer;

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
    int64_t DiHiWi = 1;
    int64_t HiWi = 1;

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
    int64_t useCoreNum = 0;  // 
    int64_t blockTail = 0;   // 

    int64_t dhwOutStride = 0;
    int64_t hwOutStride = 0;

    int64_t startBlockIdx = 0; // id
    int64_t endBlockIdx = 0;   // id

    SELMODE selMode = SELMODE::VSEL_TENSOR_TENSOR_MODE;
    // const int32_t VL_NUM = 64; // Vector calculate length / float size

    const int32_t VL_NUM = VL_DATA_SIZE / sizeof(T);
    BlockSplitParam blockPara_;
};

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::InitTiling(
    const AdaptiveMaxPool3dParallPoolTilingData* __restrict__ tiling)
{
    useCoreNum = tiling->useCoreNum;
    N = tiling->N;
    C = tiling->C;
    Di = tiling->Di;
    Hi = tiling->Hi;
    Wi = tiling->Wi;
    Do = tiling->Do;
    Ho = tiling->Ho;
    Wo = tiling->Wo;
    // totalIdx = tiling->totalIdx;
    blockFactor = tiling->blockFactor;
    blockTail = tiling->blockTail;
    ncFactor = tiling->ncFactor;
    woFactor = tiling->woFactor;
    hoFactor = tiling->hoFactor;
    doFactor = tiling->doFactor;
    doOuter = tiling->doOuter;
    doTail = tiling->doTail;
    hoOuter = tiling->hoOuter;
    hoTail = tiling->hoTail;
    woOuter = tiling->woOuter;
    woTail = tiling->woTail;
    ncOuter = tiling->ncOuter;
    ncTail = tiling->ncTail;

    // printf("BlockIdx=%d, doOuter=%d, doFactor=%d, doTail=%d", GetBlockIdx(), doOuter, doFactor, doTail);
    // printf("BlockIdx=%d, hoOuter=%d, hoFactor=%d, hoTail=%d", GetBlockIdx(), hoOuter, hoFactor, hoTail);
    // printf("BlockIdx=%d, woOuter=%d, woFactor=%d, woTail=%d", GetBlockIdx(), woOuter, woFactor, woTail);

    dhwOutStride = Do * Ho * Wo;
    hwOutStride = Ho * Wo;
}


template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::InitTiling(
    const AdaptiveMaxPool3dParallPoolTilingData* __restrict__ tiling)
{
    useCoreNum = tiling->useCoreNum;
    N = tiling->N;
    C = tiling->C;
    Di = tiling->Di;
    Hi = tiling->Hi;
    Wi = tiling->Wi;
    Do = tiling->Do;
    Ho = tiling->Ho;
    Wo = tiling->Wo;
    // totalIdx = tiling->totalIdx;
    blockFactor = tiling->blockFactor;
    blockTail = tiling->blockTail;
    ncFactor = tiling->ncFactor;
    woFactor = tiling->woFactor;
    hoFactor = tiling->hoFactor;
    doFactor = tiling->doFactor;
    doOuter = tiling->doOuter;
    doTail = tiling->doTail;
    hoOuter = tiling->hoOuter;
    hoTail = tiling->hoTail;
    woOuter = tiling->woOuter;
    woTail = tiling->woTail;
    ncOuter = tiling->ncOuter;
    ncTail = tiling->ncTail;

    // printf("BlockIdx=%d, doOuter=%d, doFactor=%d, doTail=%d", GetBlockIdx(), doOuter, doFactor, doTail);
    // printf("BlockIdx=%d, hoOuter=%d, hoFactor=%d, hoTail=%d", GetBlockIdx(), hoOuter, hoFactor, hoTail);
    // printf("BlockIdx=%d, woOuter=%d, woFactor=%d, woTail=%d", GetBlockIdx(), woOuter, woFactor, woTail);

    dhwOutStride = Do * Ho * Wo;
    hwOutStride = Ho * Wo;
}

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR workspace, TPipe* pipe,
    const AdaptiveMaxPool3dParallPoolTilingData* __restrict__ tiling)
{
    InitTiling(tiling);

    if (GetBlockIdx() >= useCoreNum) {
        return;
    }

    DiHiWi = Di * Hi * Wi;
    HiWi = Hi * Wi;
    int64_t curHandleBlockNum = blockFactor;
    if (GetBlockIdx() == useCoreNum - 1) {
        curHandleBlockNum = blockTail;
    }
    startBlockIdx = GetBlockIdx() * blockFactor;
    endBlockIdx = startBlockIdx + curHandleBlockNum;

    xGm.SetGlobalBuffer((__gm__ T*)x);
    maxGm.SetGlobalBuffer((__gm__ T*)y);
    indicesGm.SetGlobalBuffer((__gm__ int32_t*)indices);

    // que
    pipe->InitBuffer(inputQue, 1, 64 * 1024); // VL_NUM*diFactor*hiFactor*wiFactorAlign*sizeof(T) 
    // pipe->InitBuffer(maxQue, 1, 64 * 1024);    // VL_NUM*doFactor*hoFactor*woFactorAlign*sizeof(T)
    // pipe->InitBuffer(indexQue, 1, 8 * 1024);  // VL_NUM*doFactor*hoFactor*woFactorAlign*sizeof(int32)

    pipe->InitBuffer(maxQue, 1, 64 * 1024); // VL_NUM*diFactor*hiFactor*wiFactorAlign*sizeof(float)
    pipe->InitBuffer(maxBuffer_, 32 * 1024);       // VL_NUM*diFactor*hiFactor*wiFactor16Align*sizeof(float)
    pipe->InitBuffer(maxIndexQue, 1, 32 * 1024);    // VL_NUM*diFactor*hiFactor*woFactorAlign*sizeof(int32)
    pipe->InitBuffer(maxIndexBuffer_, 40 * 1024);    // VL_NUM*diFactor*hiFactor*woFactorAlign*sizeof(int32)

    // Tbuf
    // VL_NUM/8 * ((kW>1)diFactor*hiFactor | (kH>1)woFactorAlign*diFactor | (kD>1)hoFactor * woFactorAlign)
    pipe->InitBuffer(cmpMaskBuffer, 4 * 1024);
    pipe->InitBuffer(cmpNanMaskBuffer, 4 * 1024);
    pipe->InitBuffer(resetIndexBuf, 4 * 1024);     // VL_NUM*diFactor*hiFactor*sizeof(int32)
}

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::CopyInput(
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
        auto ncOffset = xOffset + ncIdx * DiHiWi;
        for (int64_t dIdx = 0; dIdx < diDataLen; dIdx++) {
            auto srcOffset = ncOffset + dIdx * HiWi;
            auto dstOffset = (ncIdx * diDataLen + dIdx) * hiDataLen * wiDataAlign;
            DataCopyPad(xLocal[dstOffset], xGm[srcOffset], paramsIn, padParams);
        }
    }
    inputQue.EnQue(xLocal);
}

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::CalInputBlockPara(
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
    blockPara.xOffset = blockPara.ncIdx * ncFactor * DiHiWi + blockPara.kerDStartIdx * HiWi +
                        blockPara.kerHStartIdx * Wi + blockPara.kerWStartIdx;
}

template <typename T, typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::TransposeImpl(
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

template <typename T, typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::TransposeIndicesImpl(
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

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::CustomDataCopyUbToUb(LocalTensor<T> dst, LocalTensor<T> src,
    uint16_t repeatTimes, uint32_t stride)
{
    __ubuf__ T *srcAddr = (__ubuf__ T *)src.GetPhyAddr();
    __ubuf__ T *dstAddr = (__ubuf__ T *)dst.GetPhyAddr();

    int64_t vfSize = platform::GetVRegSize();
    int64_t vfLen = platform::GetVRegSize() / sizeof(T);

    // printf("BlockIdx=%d, src(0)=%f, (16)=%f", GetBlockIdx(), src(0), src(stride * vfLen));
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> vregTemp;
        MicroAPI::MaskReg preg = MicroAPI::CreateMask<T>();

        for (uint16_t i = 0; i < repeatTimes; i++) {
            // MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T>(i, stride * vfSize);
            auto srcOfset = srcAddr + i * stride * vfLen;
            auto dstOfset = dstAddr + i * vfLen;
            MicroAPI::DataCopy(vregTemp, srcOfset);
            MicroAPI::DataCopy(dstOfset, vregTemp, preg);
        }
    }
}


template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::CustomSelect(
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
    /* TB16indexB32 */
    int64_t vfLenInt = platform::GetVRegSize() / sizeof(int32_t);

    // printf("BlockIdx=%d, ============", GetBlockIdx());
    // printf("BlockIdx=%d, src0(0)=%d, src1(0)=%d, dst(0)=%d", GetBlockIdx(), src0(0), src1(0), dst(0));
    // printf("BlockIdx=%d, src0(vl*srcStride)=%d, src1(vl)=%d, dst(vl)=%d", GetBlockIdx(), src0(vfLen*srcStride), src1(vfLen), dst(vfLen));
    // printf("BlockIdx=%d, cmpMask(0)=%d, cmpMask(vl)=%d", GetBlockIdx(), cmpMask(0), cmpMask(vfLenMask));

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> inputReg;
        MicroAPI::RegTensor<int32_t> inputIndexReg;
        MicroAPI::RegTensor<int32_t> outReg;
        MicroAPI::RegTensor<int32_t> outIndexReg;

        MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg cmpMask = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg cmpMaskNan = MicroAPI::CreateMask<T>();
        MicroAPI::MaskReg cmpIndexMask = MicroAPI::CreateMask<int32_t>();

        for (uint16_t i = 0; i < repeatTimes; i++) {
            auto srcOfset = i * srcStride * vfLen;
            auto dstOfset = i * vfLen;

            auto inputOfset = inputAddr + srcOfset;
            auto outOfset = outAddr + dstOfset;
            MicroAPI::DataCopy(inputReg, inputOfset);
            MicroAPI::DataCopy(outReg, outOfset);
            MicroAPI::Compare<T, CMPMODE::GT>(cmpMask, inputReg, outReg, fullMask);
            // MicroAPI::Compare<T, CMPMODE::EQ>(cmpMaskNan, inputOfset, inputOfset, fullMask);
            // MicroAPI::Not(cmpMaskNan, cmpMaskNan, fullMask);
            // MicroAPI::Or(cmpMask, cmpMask, cmpMaskNan, fullMask);
            // AscendC::MicroAPI::Select(outOfset, inputOfset, outOfset, cmpMask);

            // auto inputIndexOfset = inputIndexAddr + srcOfset;
            // auto outIndexOfset = outIndexAddr + dstOfset;
            // if constexpr (IsSameType<T, float>::value) {
            //     AscendC::MicroAPI::Select(outIndexOfset, outIndexOfset, inputIndexOfset, cmpMask);
            // } else {
            //     AscendC::MicroAPI::UnPack<AscendC::MicroAPI::HighLowPart::LOWEST>(cmpIndexMask, cmpMask);
            //     AscendC::MicroAPI::Select(outIndexOfset, outIndexOfset, inputIndexOfset, cmpIndexMask);

            //     inputIndexOfset = inputIndexOfset + vfLenInt;
            //     outIndexOfset = outIndexOfset + vfLenInt;
            //     AscendC::MicroAPI::UnPack<AscendC::MicroAPI::HighLowPart::HIGHEST>(cmpIndexMask, cmpMask);
            //     AscendC::MicroAPI::Select(outIndexOfset, inputIndexOfset, outIndexOfset, cmpIndexMask);
            // }
        }
    }
}


template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::MaxPoolOnW(
    const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen, int64_t woIdx, int64_t woNum)
{
    LocalTensor<T> xTransLocal = maxQue.DeQue<T>();
    LocalTensor<int32_t> maxIndexLocalCmp = maxIndexQue.AllocTensor<int32_t>();
    LocalTensor<int32_t> resetIdx = resetIndexBuf.Get<int32_t>();

    LocalTensor<T> maxBuffer = maxBuffer_.Get<T>();
    LocalTensor<int32_t> maxIndexBuffer = maxIndexBuffer_.Get<int32_t>();

    LocalTensor<maskdType> cmpMask = cmpMaskBuffer.Get<maskdType>();
    LocalTensor<maskdType> cmpMaskNan = cmpNanMaskBuffer.Get<maskdType>();

    const uint8_t wiDataAlign = ops::CeilAlign(wiDataLen, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    UnaryRepeatParams repeatCopyParams = {1, 1,
                                          DATA_BLOCK_IN_VL, (uint8_t)(wiDataAlign * DATA_BLOCK_IN_VL)};
    BinaryRepeatParams repeatCompareParams = {1, 1, 1,
                                              DATA_BLOCK_IN_VL,
                                              (uint8_t)(DATA_BLOCK_IN_VL * wiDataAlign),
                                              DATA_BLOCK_IN_VL};
    BinaryRepeatParams repeatParamsForSelf = {1, 1, 1,
                                              DATA_BLOCK_IN_VL,
                                              (uint8_t)(DATA_BLOCK_IN_VL * wiDataAlign),
                                              (uint8_t)(DATA_BLOCK_IN_VL * wiDataAlign)};

    auto repeat = diDataLen * hiDataLen;  // mask512B64uint8, 64
    // uint32_t repeat = 15;
    // printf("BlockIdx=%d, trans vl start=========,", GetBlockIdx());

    // for (int32_t i = 0; i < 15; i++) {
    //     auto offset = i * wiDataAlign * VL_NUM;
    //     printf("BlockIdx=%d, xTransLocal(%d)=%f, (+)=%f", GetBlockIdx(), i, xTransLocal(offset), xTransLocal(offset+VL_NUM));
    //     // printf("BlockIdx=%d, new, xTransLocal(%d)=%f, (+VL)=%f", GetBlockIdx(), 6, xTransLocal(offset), xTransLocal(offset+VL_NUM));
    // }

    uint64_t mask = VL_DATA_SIZE / sizeof(T);
    int32_t kerWStartIdxGlobal = ((woIdx * woFactor) * Wi) / Wo;
    for (int32_t kernelIdx = 0; kernelIdx < woNum; kernelIdx++) {
    // for (int32_t kernelIdx = 0; kernelIdx < 2; kernelIdx++) {
        int32_t kerWStartIdx = ((woIdx * woFactor + kernelIdx) * Wi) / Wo;
        int32_t kerWEndIdx = Ceil((woIdx * woFactor + kernelIdx + 1) * Wi, Wo);
        int32_t kerWLen = kerWEndIdx - kerWStartIdx;

        auto kerWOffsetOnTrasnLocal = kerWStartIdx - kerWStartIdxGlobal;
        auto inputOffset = kerWOffsetOnTrasnLocal * VL_NUM;
        auto maxBufferOffset = kernelIdx * diDataLen * hiDataLen * VL_NUM;
        // printf("BlockIdx=%d, wstart=========,", GetBlockIdx());
        // for (int32_t i = 0; i < repeat; i++) {
        //     auto offset = i * VL_NUM;
        //     printf("BlockIdx=%d, resetIdx(%d)=%d", GetBlockIdx(), i, resetIdx(offset));
        // }

        // Adds(maxBuffer[maxBufferOffset], xTransLocal[inputOffset], (T)0.0, mask, repeat, repeatCopyParams);
        CustomDataCopyUbToUb(maxBuffer[maxBufferOffset], xTransLocal[inputOffset], repeat, wiDataAlign);
        Adds(maxIndexBuffer[maxBufferOffset], resetIdx, kerWOffsetOnTrasnLocal, VL_NUM * repeat);
        // PipeBarrier<PIPE_ALL>();

        for (int32_t i = 1; i < kerWLen; i++) {
            Adds(maxIndexLocalCmp, resetIdx, kerWOffsetOnTrasnLocal + i, VL_NUM * repeat);
            auto transLocalOffset = inputOffset + i * VL_NUM;
            Compare(cmpMask,
                    xTransLocal[transLocalOffset],
                    maxBuffer[maxBufferOffset],
                    CMPMODE::GT, mask, repeat, repeatCompareParams);
            Compare(cmpMaskNan,
                    xTransLocal[transLocalOffset],
                    xTransLocal[transLocalOffset],
                    CMPMODE::EQ, mask, repeat, repeatParamsForSelf);
            Not(cmpMaskNan, cmpMaskNan, 128);
            Or(cmpMask, cmpMask, cmpMaskNan, 128);
            /* kerWLen[diDataLen * hiDataLen * vl] */
            Select(maxBuffer[maxBufferOffset], cmpMask, xTransLocal[transLocalOffset], maxBuffer[maxBufferOffset],
                   selMode, mask, repeat, repeatCompareParams);
            /* indicemaxvl */
            Select(maxIndexBuffer[maxBufferOffset], cmpMask, maxIndexLocalCmp, maxIndexBuffer[maxBufferOffset],
                   selMode, VL_NUM * repeat);
        }
        // PipeBarrier<PIPE_V>();
    }
    printf("BlockIdx=%d, wstart=========,", GetBlockIdx());
    // for (int32_t i = 30; i < 60; i++) {
    //     auto offset = (i) * VL_NUM;
    //     printf("BlockIdx=%d, maxBuffer(%d)=%f, (index)=%d", GetBlockIdx(), i, maxBuffer(offset), maxIndexBuffer(offset));
    // }
    printf("BlockIdx=%d, wend=========,", GetBlockIdx());

    maxQue.EnQue(xTransLocal);
    maxIndexQue.EnQue(maxIndexLocalCmp);
}

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::MaxPoolOnH(
    const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t woNum, int64_t hoIdx, int64_t hoNum)
{
    LocalTensor<T> wTransLocal = maxBuffer_.Get<T>();
    LocalTensor<int32_t> maxIndexBufferTrans = maxIndexBuffer_.Get<int32_t>();

    /* inputTransBuffer */
    // LocalTensor<T> maxBuffer = inputTransBuffer.Get<T>();
    LocalTensor<T> maxBuffer = maxQue.DeQue<T>();
    // LocalTensor<int32_t> maxIndexBuffer = maxIndexTransBuffer_.Get<int32_t>(); // use maxBuffer_ last 32K as index buff
    LocalTensor<int32_t> maxIndexBuffer = maxIndexQue.DeQue<int32_t>();

    LocalTensor<maskdType> cmpMask = cmpMaskBuffer.Get<maskdType>();
    LocalTensor<maskdType> cmpMaskNan = cmpNanMaskBuffer.Get<maskdType>();

    const uint8_t woNumAlign = ops::CeilAlign(woNum, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    UnaryRepyV (lign * diDataLen;
    auto repeat = woNum * diDataLen;
    uint64_t mask = VL_DATA_SIZE / sizeof(T);
    int32_t kerHStartIdxGlobal = ((hoIdx * hoFactor) * Hi) / Ho;
    for (int kernelIdx = 0; kernelIdx < hoNum; kernelIdx++) {
        int32_t kerHStartIdx = ((hoIdx * hoFactor + kernelIdx) * Hi) / Ho;
        int32_t kerHEndIdx = Ceil((hoIdx * hoFactor + kernelIdx + 1) * Hi, Ho);

        auto kerHOffsetOnTrasnLocal = kerHStartIdx - kerHStartIdxGlobal;
        auto inputOffset = kerHOffsetOnTrasnLocal * VL_NUM;
        // auto maxBufferOffset = kernelIdx * repeat * VL_NUM;
        auto maxBufferOffset = kernelIdx * woNumAlign * diDataLen * VL_NUM;

        // for (int32_t i = 0; i < 30; i++) {
        //     printf("BlockIdx=%d, maxIndexBufferTrans(%d)=%d",
        //         GetBlockIdx(), i, maxIndexBufferTrans(i*3*VL_NUM));
        // }

        Adds(maxBuffer[maxBufferOffset], wTransLocal[inputOffset], (T)0.0, VL_NUM, repeat, repeatCopyParams);

        /* indcesB32, 64TB16VL_NUM */
        if constexpr (IsSameType<T, float>::value) {
            Adds(maxIndexBuffer[maxBufferOffset], maxIndexBufferTrans[inputOffset], (int32_t)0, VL_NUM, repeat, repeatCopyParams);
        } else {
            UnaryRepeatParams params = {1, 1, DATA_BLOCK_IN_VL * 2, (uint8_t)(DATA_BLOCK_IN_VL * hiDataLen * 2)};
            Adds(maxIndexBuffer[maxBufferOffset], maxIndexBufferTrans[inputOffset], (int32_t)0, 64, repeat, params);
            Adds(maxIndexBuffer[maxBufferOffset + DATA_BLOCK_IN_VL],
                 maxIndexBufferTrans[inputOffset + DATA_BLOCK_IN_VL], (int32_t)0, 64, repeat, params);
        }
        for (int32_t n = 0; n < 30; n++) {
            auto offset = n * VL_NUM;
            printf("BlockIdx=%d, hin, maxBuffer(%d)=%f, maxIndexBuffer(i)=%d", GetBlockIdx(), n, maxBuffer(offset), maxIndexBuffer(offset));
        }
        for (int i = 1; i < (kerHEndIdx - kerHStartIdx); i++) {
            auto transLocalOffset = inputOffset + i * VL_NUM;
            // Compare(cmpMask,
            //         wTransLocal[transLocalOffset],
            //         maxBuffer[maxBufferOffset],
            //         CMPMODE::GT, mask, repeat, repeatCompareParams);
            // Compare(cmpMaskNan,
            //         wTransLocal[transLocalOffset],
            //         wTransLocal[transLocalOffset],
            //         CMPMODE::EQ, mask, repeat, repeatParamsForSelf);
            // Not(cmpMaskNan, cmpMaskNan, 128);
            // Or(cmpMask, cmpMask, cmpMaskNan, 128);
            // /* kerWLen[woNum * diDataLen * vl] */
            // Select(maxBuffer[maxBufferOffset], cmpMask,
            //        wTransLocal[transLocalOffset],
            //        maxBuffer[maxBufferOffset],
            //        selMode, mask, repeat, repeatCompareParams);
            // Select(maxIndexBuffer[maxBufferOffset], cmpMask,
            //     maxIndexBufferTrans[transLocalOffset],
            //     maxIndexBuffer[maxBufferOffset],
            //     selMode, 64, repeat, repeatCompareParams);

            CustomSelect(wTransLocal[transLocalOffset], maxIndexBufferTrans[transLocalOffset],
                         maxBuffer[maxBufferOffset], maxIndexBuffer[maxBufferOffset], repeat, hiDataLen);

            // for (int32_t j = 0; j < 5; i++) {
            //     auto offset = j * VL_NUM;
            // printf("Blx%"D< I+D< MAXUFFER)+F<NDEXBuffer(vaffer0, dexUFF(0)):
            PRINTF("BlockIdx=%d, i=%d, maxBuffer(vl)=%f, maxIndexBuffer(vl)=%d", GetBlockIdx(), i, maxBuffer(VL_NUM), maxInd
            // printf("BlockIdx=%d, i=%d, maxBuffer(2vl)=%f, maxIndexBuffer(2vl)=%d", GetBlockIdx(), i, maxBuffer(2*VL_NUM), maxIndexBuffer(2*VL_NUM));
            // printf("BlockIdx=%d, i=%d, maxBuffer(3vl)=%f, maxIndexBuffer(2vl)=%d", GetBlockIdx(), i, maxBuffer(3*VL_NUM), maxIndexBuffer(3*VL_NUM));
            // printf("BlockIdx=%d, i=%d, maxBuffer(4vl)=%f, maxIndexBuffer(2vl)=%d", GetBlockIdx(), i, maxBuffer(4*VL_NUM), maxIndexBuffer(4*VL_NUM));

            // }

    }
    printf("BlockIdx=%d, hstart=========,", GetBlockIdx());
    // for (int32_t i = 0; i < 30; i++) {
    //     auto offset = i * VL_NUM;
    //     printf("BlockIdx=%d, maxBuffer(%d)=%f, maxIndexBuffer(i)=%d", GetBlockIdx(), i, maxBuffer(offset), maxIndexBuffer(offset));
    // }
    printf("BlockIdx=%d, hend=========,", GetBlockIdx());

    maxIndexQue.EnQue(maxIndexBuffer);
}


template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::MaxPoolOnD(
    const uint8_t diDataLen, const uint8_t hoNum, const uint8_t woNum, int64_t doIdx, int64_t DoNum)
{
    // LocalTensor<T> hTransLocal = inputTransBuffer.Get<T>();
    LocalTensor<T> hTransLocal = maxQue.DeQue<T>();
    // LocalTensor<int32_t> maxIndexTransLocal = maxIndexTransBuffer_.Get<int32_t>();
    LocalTensor<int32_t> maxIndexTransLocal = maxIndexQue.DeQue<int32_t>();

    LocalTensor<T> maxBuffer = maxBuffer_.Get<T>();
    LocalTensor<int32_t> maxIndexBuffer = maxIndexBuffer_.Get<int32_t>();


    LocalTensor<maskdType> cmpMask = cmpMaskBuffer.Get<maskdType>();
    LocalTensor<maskdType> cmpMaskNan = cmpNanMaskBuffer.Get<maskdType>();

    const uint8_t woNumAlign = ops::CeilAlign(woNum, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    UnaryRepeatParams repeatCopyParams = {1, 1,
                                          DATA_BLOCK_IN_VL,
                                         (uint8_t)(DATA_BLOCK_IN_VL * diDataLen)};
    BinaryRepeatParams repeatCompareParams = {1, 1, 1,
                                              DATA_BLOCK_IN_VL,
                                             (uint8_t)(DATA_BLOCK_IN_VL * diDataLen),
                                              DATA_BLOCK_IN_VL};
    BinaryRepeatParams repeatParamsForSelf = {1, 1, 1,
                                              DATA_BLOCK_IN_VL,
                                              (uint8_t)(DATA_BLOCK_IN_VL * diDataLen),
                                              (uint8_t)(DATA_BLOCK_IN_VL * diDataLen)};

    auto repeat = hoNum * woNumAlign;
    uint64_t mask = VL_DATA_SIZE / sizeof(T);
    int32_t kerDStartIdxGlobal = ((doIdx * doFactor) * Di) / Do;
    for (int kernelIdx = 0; kernelIdx < DoNum; kernelIdx++) {
        int32_t kerDStartIdx = ((kernelIdx + doIdx * doFactor) * Di) / Do;
        int32_t kerDEndIdx = Ceil((kernelIdx + doIdx * doFactor + 1) * Di, Do);

        auto kerDOffsetOnTrasnLocal = kerDStartIdx - kerDStartIdxGlobal;
        auto inputOffset = kerDOffsetOnTrasnLocal * VL_NUM;
        auto maxBufferOffset = kernelIdx * repeat * VL_NUM;
        Adds(maxBuffer[maxBufferOffset], hTransLocal[inputOffset], (T)0.0, VL_NUM, repeat, repeatCopyParams);
        Adds(maxIndexBuffer[maxBufferOffset], maxIndexTransLocal[inputOffset], (int32_t)0.0, VL_NUM, repeat, repeatCopyParams);

        for (int i = 1; i < (kerDEndIdx - kerDStartIdx); i++) {
            // printf("BlockIdx=%d, d=========", GetBlockIdx());
            auto transLocalOffset = inputOffset + i * VL_NUM;
            Compare(cmpMask,
                    hTransLocal[transLocalOffset],
                    maxBuffer[maxBufferOffset],
                    CMPMODE::GT, mask, repeat, repeatCompareParams);
            Compare(cmpMaskNan,
                    hTransLocal[transLocalOffset],
                    hTransLocal[transLocalOffset],
                    CMPMODE::EQ, mask, repeat, repeatParamsForSelf);
            Not(cmpMaskNan, cmpMaskNan, 128);
            Or(cmpMask, cmpMask, cmpMaskNan, 128);
            Select(maxBuffer[maxBufferOffset], cmpMask,
                   hTransLocal[transLocalOffset],
                   maxBuffer[maxBufferOffset],
                   selMode, mask, repeat, repeatCompareParams);
            Select(maxIndexBuffer[maxBufferOffset], cmpMask,
                   maxIndexTransLocal[transLocalOffset],
                   maxIndexBuffer[maxBufferOffset],
                   selMode, mask, repeat, repeatCompareParams);
        }
        // printf("BlockIdx=%d, dstart=========,", GetBlockIdx());
        // for (int32_t i = 0; i < 30; i++) {
        //     auto offset = i * VL_NUM;
        //     printf("BlockIdx=%d, maxBuffer(%d)=%f,", GetBlockIdx(), i, maxBuffer(offset));
        // }
        // printf("BlockIdx=%d, dend=========,", GetBlockIdx());
    }
    maxQue.EnQue(hTransLocal);
    maxIndexQue.EnQue(maxIndexTransLocal);
}

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::InitReset()
{
    int32_t inputVal(0);
    LocalTensor<int32_t> resetIdx = resetIndexBuf.Get<int32_t>();
    Duplicate<int32_t>(resetIdx, inputVal, 1024);
    PipeBarrier<PIPE_V>();
}

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::CalReset(const uint8_t diDataLen, const uint8_t hiDataLen)
{
    LocalTensor<int32_t> resetIdx = resetIndexBuf.Get<int32_t>();

    for (int i = 1; i < hiDataLen; i++) {
        Adds(resetIdx[VL_NUM * i], resetIdx, (int32_t)(Wi * i), VL_NUM);
    }
    PipeBarrier<PIPE_V>();
    for (int i = 1; i < diDataLen; i++) {
        Adds(resetIdx[VL_NUM * hiDataLen * i], resetIdx, (int32_t)(Wi * Hi * i), VL_NUM * hiDataLen);
    }
    PipeBarrier<PIPE_V>();
}

/*
 * input[VL, D, H, W] [D, H, W, VL]
 */
template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::TransInput(
    int64_t ncNum, const uint8_t diDataLen, const uint8_t hiDataLen, const uint8_t wiDataLen)
{
    const uint8_t wiDataAlign = ops::CeilAlign(wiDataLen, static_cast<uint8_t>(UB_AGLIN_VALUE / sizeof(T)));
    LocalTensor<T> xLocal = inputQue.DeQue<T>();
    // LocalTensor<T> xLocalTransVL = inputTransBuffer.Get<T>();
    LocalTensor<T> xLocalTransVL = maxQue.AllocTensor<T>();

    // for (int32_t i = 0; i < 15; i++) {
    //     auto offset = i * wiDataAlign;
    //     printf("BlockIdx=%d, xLocal(%d)=%f, (1)=%f,", GetBlockIdx(), offset, xLocal(offset), xLocal(offset+1));
    // }
    TransposeImpl(xLocalTransVL, xLocal, VL_NUM, diDataLen * hiDataLen * wiDataAlign);
    inputQue.FreeTensor(xLocal);
    maxQue.EnQue(xLocalTransVL);
}

/*
 * maxout<int32>index[D, H, W, VL][VL, D, H, W]
 * cast out<T>
 */
template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::TransOut(
    int64_t doNum, int64_t hoNum, int64_t woNum, int64_t indexOffset)
{
    // auto curWoFactorAlign = ops::CeilAlign(woNum, 16L);
    const uint8_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(UB_AGLIN_VALUE / sizeof(T)));
    const uint8_t woNumIntAlign = ops::CeilAlign(woNum, static_cast<int64_t>(UB_AGLIN_VALUE / sizeof(int32_t)));

    LocalTensor<T> maxBuffer = maxBuffer_.Get<T>();
    LocalTensor<int32_t> maxIndexBuffer = maxIndexBuffer_.Get<int32_t>();
    Adds(maxIndexBuffer, maxIndexBuffer, (int32_t)indexOffset, hoFactor * woNumIntAlign * doFactor * VL_NUM);

    // auto mulDIdxCastUb = mulDIdxUb.ReinterpretCast<float>();
    // LocalTensor<float> indexLocalTmp = indexLocal.ReinterpretCast<float>();

    LocalTensor<T> yLocal = maxQue.DeQue<T>();
    LocalTensor<int32_t> indexLocal = maxIndexQue.DeQue<int32_t>();
    // LocalTensor<int32_t> indexLocal = indexQue.AllocTensor<int32_t>();


    /* 5HD transposerowNum16 */
    auto rowNum = ops::CeilAlign(static_cast<uint64_t>(doNum * hoNum * woNumAlign), TRANS_ADDR_LEN);
    // auto rowNum = doNum * hoNum * woNumAlign;

    // for (int32_t i = 0; i < 6; i++) {
    //     auto offset = i * VL_NUM;
    //     printf("BlockIdx=%d, new, maxBuffer(%d)=%f,", GetBlockIdx(), offset, maxBuffer(offset));
    // }
    /* rowNum16trans5HD */
    // printf("BlockIdx=%d, TransOut,", GetBlockIdx());
    TransposeImpl(yLocal, maxBuffer, rowNum, VL_NUM);
    TransposeIndicesImpl(indexLocal, maxIndexBuffer, rowNum, VL_NUM);

    // maxQue.EnQue(yLocal);
    maxQue.EnQue(yLocal);
    maxIndexQue.EnQue(indexLocal);
}


/*
 * <T>out<int32>index
 */
template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::CopyOut(
    int64_t ncNum, int64_t doNum, int64_t hoNum, int64_t woNum, int64_t yGmOffset)
{
    // auto curWoFactorAlign = Ceil(woNum, 8) * 8;
    // auto curWoFactorAlign16 = Ceil(woNum, 32 / sizeof(T)) * 32 / sizeof(T);
    const uint8_t woNumAlign = ops::CeilAlign(woNum, static_cast<int64_t>(UB_AGLIN_VALUE / sizeof(T)));
    const uint8_t woNumIntAlign = ops::CeilAlign(woNum, static_cast<int64_t>(UB_AGLIN_VALUE / sizeof(int32_t)));

    // LocalTensor<T> yLocal = maxQue.DeQue<T>();
    LocalTensor<T> yLocal = maxQue.DeQue<T>();

    DataCopyExtParams paramsOut2;
    paramsOut2.blockCount = hoNum;
    paramsOut2.blockLen = woNum * sizeof(T);
    paramsOut2.srcStride = 0;
    paramsOut2.dstStride = (Wo - woNum) * sizeof(T);


    // printf("BlockIdx=%d, doNum=%d, hoNum=%d, woNum=%d", GetBlockIdx(), doNum, hoNum, woNum);
    auto hwInStride = ops::CeilAlign(doNum * hoNum * woNumAlign, 16L);
    for (int64_t ncIdx = 0; ncIdx < ncNum; ncIdx++) {
    // for (int64_t ncIdx = 0; ncIdx < 1; ncIdx++) {
        // auto ncSrcOffset = ncIdx * ops::CeilAlign(doNum * hoNum * woNumAlign, 16L);
        auto ncSrcOffset = ncIdx * hwInStride;
        auto ncDstOffset = yGmOffset + ncIdx * dhwOutStride;

        for (int64_t doIdx = 0; doIdx < doNum; doIdx++) {
            auto dstAddr = ncDstOffset + doIdx * hwOutStride;
            auto srcAddr = ncSrcOffset + doIdx * hoNum * woNumAlign;
            DataCopyPad(maxGm[dstAddr], yLocal[srcAddr], paramsOut2);
            // printf("BlockIdx=%d, dstAddr=%d, yGmOffset=%d, ncIdx=%d, doIdx=%d", GetBlockIdx(), dstAddr, yGmOffset, ncIdx, doIdx);
            // printf("BlockIdx=%d, srcAddr=%d, hoNum=%d, woNum=%d", GetBlockIdx(), srcAddr, hoNum, woNum);
            // printf("BlockIdx=%d, yLocal(0)=%f, (1)=%f, (2)=%f, (3)=%f, (4)=%f",
            //  GetBlockIdx(), yLocal(srcAddr), yLocal(srcAddr + 1), yLocal(srcAddr + 2), yLocal(srcAddr + 3), yLocal(srcAddr + 4));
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

template <typename T,typename maskdType>
__aicore__ inline void AdaptiveMaxPool3dSmallPool<T, maskdType>::Process()
{
    // if (GetBlockIdx() >= useCoreNum) {
    if (GetBlockIdx() != 1) {
        return;
    }

    InitReset();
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
        printf("BlockIdx=%d, ncNum=%d", GetBlockIdx(), ncNum);
        printf("BlockIdx=%d, doIdx=%d, hoIdx=%d, woIdx=%d", GetBlockIdx(), doIdx, hoIdx, woIdx);
        printf("BlockIdx=%d, doNum=%d, hoNum=%d, woNum=%d", GetBlockIdx(), doNum, hoNum, woNum);
        printf("BlockIdx=%d, kerDStartIdx=%d, kerHStartIdx=%d, kerWStartIdx=%d", GetBlockIdx(), kerDStartIdx, kerHStartIdx, kerWStartIdx);
        printf("BlockIdx=%d, diDataLen=%d, hiDataLen=%d, wiDataLen=%d", GetBlockIdx(), diDataLen, hiDataLen, wiDataLen);

        TransInput(ncNum, diDataLen, hiDataLen, wiDataLen);

        if (curIdx != endBlockIdx - 1) {
            CalInputBlockPara(curIdx + 1, blockPara_);
            CopyInput(blockPara_.ncNum, blockPara_.diDataLen, blockPara_.hiDataLen,
                      blockPara_.wiDataLen, blockPara_.xOffset);
        }
        // printf("BlockIdx=%d, =============out", GetBlockIdx());
        CalReset(diDataLen, hiDataLen);

        // MaxPoolW(diDataLen, hiDataLen, wiDataLen, woIdx, woNum);
        /* shape: [woNum, hiDataLen, diDataLen, vl] */
        MaxPoolOnW(diDataLen, hiDataLen, wiDataLen, woIdx, woNum);

        // MaxPoolH(diDataLen, hiDataLen, woNum, hoIdx, hoNum);
        /* shape: [hoNum, woNumAlign, diDataLen, vl] */
        MaxPoolOnH(diDataLen, hiDataLen, woNum, hoIdx, hoNum);

        // MaxPoolD(diDataLen, hiDataLen, woNum, doIdx, doNum);
        // [hoFactor, woFactorAlign, diFactor, VL_NUM] => [doFactor, hoFactor, woFactorAlign, VL_NUM]
        /* shape: [doNum, hoNum, woNumAlign, vl] */
        // MaxPoolOnD(diDataLen, hoNum, woNum, doIdx, doNum);

        int64_t yOffset = ncIdx * ncFactor * dhwOutStride +
                          doIdx * doFactor * hwOutStride +
                          hoIdx * hoFactor * Wo +
                          woIdx * woFactor;
        int64_t indexOffset = kerDStartIdx * HiWi + kerHStartIdx * Wi + kerWStartIdx;

        // // TransOutAndIdx(doNum, hoNum, woNum, indexOffset);
        // TransOut(doNum, hoNum, woNum, indexOffset);
        CopyOut(ncNum, doNum, hoNum, woNum, yOffset);
    }
}
#endif // ADAPTIVE_MAX_POOL3D_PARALL_POOL_H_
