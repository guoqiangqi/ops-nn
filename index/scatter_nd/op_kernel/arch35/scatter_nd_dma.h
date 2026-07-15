/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_nd_dma.h
 * \brief
 */

#ifndef SCATTER_ND_DMA_SMID_H
#define SCATTER_ND_DMA_SMID_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"

namespace ScatterNdDmaSimd {
using namespace AscendC;
constexpr MicroAPI::CastTrait castTraitB322B64 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                  MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;
#else
constexpr uint32_t THREAD_NUM = 1024;
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 1024;
#endif
constexpr uint16_t MAX_RANK_COUNT = 7;
constexpr uint16_t MAX_SHAPE_RANK = 8;

template <typename INDICES_T, typename PARAMS_T, typename TYPE_T>
class ScatterNdDma {
    using IndexRegType = typename std::conditional<
        IsSameType<INDICES_T, int64_t>::value,
        typename AscendC::MicroAPI::RegTensor<uint64_t, AscendC::MicroAPI::RegTraitNumTwo>,
        typename AscendC::MicroAPI::RegTensor<uint32_t>>::type;
    using InnerRegType = typename std::conditional<
        IsSameType<TYPE_T, int64_t>::value,
        typename AscendC::MicroAPI::RegTensor<int64_t, AscendC::MicroAPI::RegTraitNumTwo>,
        typename AscendC::MicroAPI::RegTensor<int32_t>>::type;

public:
    __aicore__ inline ScatterNdDma(){};
    __aicore__ inline void Init(GM_ADDR indices, GM_ADDR x, GM_ADDR shape, GM_ADDR y,
                                const ScatterNdTilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process(const ScatterNdTilingData* __restrict tilingData);

private:
    __aicore__ inline void ParseTilingData(const ScatterNdTilingData* __restrict tilingData);
    __aicore__ inline void CopyIn(LocalTensor<INDICES_T>& idxLocal, LocalTensor<PARAMS_T>& xLocal);
    __aicore__ inline void SimdFree(LocalTensor<INDICES_T>& idxLocal, LocalTensor<PARAMS_T>& xLocal);
    __simd_vf__ inline void ComputeOutOfsetVF(__ubuf__ INDICES_T* indicesLocalPtr, __ubuf__ TYPE_T* outOfstLocalPtr,
                                              __ubuf__ TYPE_T* strideLocalPtr, __ubuf__ INDICES_T* outputShapeLocalPtr,
                                              int32_t rankSize, uint32_t dataLen, uint32_t vfLen, uint16_t loopCnt,
                                              uint16_t rankSizeLoops);
    __aicore__ inline void ComputeOutOfset(const LocalTensor<INDICES_T> indicesLocal,
                                           const LocalTensor<TYPE_T> outOfstLocal, uint32_t dataLen, int32_t rankSize);

private:
    TPipe* pipe;
    GlobalTensor<INDICES_T> idxGm;
    GlobalTensor<PARAMS_T> xGm;
    GlobalTensor<PARAMS_T> clrGm, outputGm;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueIdx;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM> inQueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueXOffset;
    TBuf<TPosition::VECCALC> strideListBuf;
    TBuf<TPosition::VECCALC> outputShapeBuf;

    TYPE_T clrBlockTilingSize = 0;
    TYPE_T currClrBlockTilingSize = 0;
    TYPE_T clrTailBlockTilingSize = 0;
    TYPE_T clrBlockOffSet = 0;
    uint32_t blockIdx;
    TYPE_T blockTilingSize = 0;
    TYPE_T currBlockTilingSize = 0;
    TYPE_T tailBlockTilingSize = 0;
    uint32_t ubTilingSize = 0;
    uint32_t currUbTilingSize = 0;
    TYPE_T xBlockOffSet = 0;
    TYPE_T xOffSet = 0;
    TYPE_T indiceBlockOffSet = 0;
    TYPE_T indiceOffSet = 0;
    uint32_t currIdxTilingSize = 0;
    TYPE_T ubLoopCnt = 0;
    uint64_t indicesOffset = 0;
    uint64_t indicesLoop = 0;
    uint32_t indicesTailNum = 0;
    uint32_t updateTailLoopNum = 0;
    uint32_t updateTailTailNum = 0;
};

template <typename INDICES_T, typename PARAMS_T, typename TYPE_T>
__aicore__ inline void ScatterNdDma<INDICES_T, PARAMS_T, TYPE_T>::Init(GM_ADDR indices, GM_ADDR x, GM_ADDR shape,
                                                                       GM_ADDR y,
                                                                       const ScatterNdTilingData* __restrict tilingData,
                                                                       TPipe* pipeIn)
{
    blockIdx = GetBlockIdx();

    this->clrBlockOffSet = tilingData->clrBlockTilingSize * blockIdx;
    // calculate indice offset size by x offset size

    if (blockIdx == tilingData->clrBlockNum - 1) {
        this->currClrBlockTilingSize = tilingData->clrTailBlockTilingSize;
    } else {
        this->currClrBlockTilingSize = tilingData->clrBlockTilingSize;
    }
    if (blockIdx < tilingData->tailDmaBlockFactor) {
        indicesOffset = (tilingData->dmaBlockFactor + 1) * blockIdx;
        indicesLoop = tilingData->normBlockIndicesLoop;
        indicesTailNum = tilingData->normBlockIndicesTailNum;
        updateTailLoopNum = tilingData->normBlockTailLoop;
        updateTailTailNum = tilingData->normBlockTailTailNum;
    } else {
        indicesOffset = tilingData->dmaBlockFactor * blockIdx + tilingData->tailDmaBlockFactor;
        indicesLoop = tilingData->tailBlockIndicesLoop;
        indicesTailNum = tilingData->tailBlockIndicesTailNum;
        updateTailLoopNum = tilingData->tailBlockTailLoop;
        updateTailTailNum = tilingData->tailBlockTailTailNum;
    }

    idxGm.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    xGm.SetGlobalBuffer((__gm__ PARAMS_T*)x);
    clrGm.SetGlobalBuffer((__gm__ PARAMS_T*)y);
    outputGm.SetGlobalBuffer((__gm__ PARAMS_T*)y);
    pipe = pipeIn;
    pipe->InitBuffer(inQueIdx, BUFFER_NUM, tilingData->ubIndicesSize);
    pipe->InitBuffer(inQueXOffset, BUFFER_NUM, tilingData->ubOutOffsetFactor);
    pipe->InitBuffer(inQueX, BUFFER_NUM, tilingData->ubUpdateSize);
    pipe->InitBuffer(strideListBuf, MAX_RANK_COUNT * sizeof(TYPE_T));
    pipe->InitBuffer(outputShapeBuf, MAX_SHAPE_RANK * sizeof(TYPE_T));
}

// todo：初步想法是通过reg分块搬运，其中每rank个数据进行判断是否有效，然后再进行相乘，最后在进行累加并写回
// 或者：可以每个位置搬运进来，然后判断有效是一个值、相乘是一个值，然后直接累加写回到输出位置
// 或者：可以统一搬入，然后先试用单次循环rank次，校验有效性，无效的记录成-1，然后再试使用循环rank次，先试用compare或select校验有效性，无效处赋值为0，然后再进行相乘然后累加
template <typename INDICES_T, typename PARAMS_T, typename TYPE_T>
__simd_vf__ inline void ScatterNdDma<INDICES_T, PARAMS_T, TYPE_T>::ComputeOutOfsetVF(
    __ubuf__ INDICES_T* indicesLocalPtr, __ubuf__ TYPE_T* outOfstLocalPtr, __ubuf__ TYPE_T* strideLocalPtr,
    __ubuf__ INDICES_T* outputShapeLocalPtr, int32_t rankSize, uint32_t dataLen, uint32_t vfLen, uint16_t loopCnt,
    uint16_t rankSizeLoops)
{
    InnerRegType inReg;
    InnerRegType outReg;
    InnerRegType orderReg;
    InnerRegType selectReg;
    IndexRegType indexReg;
    AscendC::Reg::MaskReg pregLoop;
    AscendC::Reg::MaskReg cmpMask;
    AscendC::Reg::MaskReg invalidMask;

    for (uint16_t i = 0; i < loopCnt; i++) {
        if constexpr (IsSameType<TYPE_T, uint64_t>::value) {
            pregLoop = AscendC::Reg::UpdateMask<TYPE_T, AscendC::Reg::RegTraitNumTwo>(dataLen);
            invalidMask = AscendC::Reg::CreateMask<TYPE_T, MicroAPI::MaskPattern::ALLF, AscendC::Reg::RegTraitNumTwo>();
        } else {
            pregLoop = AscendC::Reg::UpdateMask<TYPE_T>(dataLen);
            invalidMask = AscendC::Reg::CreateMask<TYPE_T, MicroAPI::MaskPattern::ALLF>();
        }
        AscendC::Reg::Duplicate(outReg, 0, pregLoop);
        AscendC::Reg::Arange(orderReg, i * vfLen);
        AscendC::Reg::Muls(orderReg, orderReg, rankSize, pregLoop);
        for (uint16_t dim = 0; dim < rankSizeLoops; dim++) {
            TYPE_T strideValue = strideLocalPtr[dim];
            INDICES_T outputShapeValue = outputShapeLocalPtr[dim];
            indexReg = (IndexRegType&)orderReg;

            if constexpr (IsSameType<INDICES_T, int32_t>::value && IsSameType<TYPE_T, uint64_t>::value) {
                AscendC::Reg::RegTensor<int32_t> castReg;
                AscendC::Reg::DataCopyGather(castReg, indicesLocalPtr, indexReg, pregLoop);
                MicroAPI::Cast<int64_t, int32_t, castTraitB322B64>(inReg, castReg, pregLoop);
            } else {
                AscendC::Reg::DataCopyGather(inReg, indicesLocalPtr, indexReg, pregLoop);
            }
            AscendC::Reg::CompareScalar<TYPE_T, CMPMODE::LT>(cmpMask, inReg, static_cast<TYPE_T>(0), pregLoop);
            AscendC::Reg::Or(invalidMask, invalidMask, cmpMask, pregLoop);
            AscendC::Reg::CompareScalar<TYPE_T, CMPMODE::GE>(cmpMask, inReg, static_cast<TYPE_T>(outputShapeValue),
                                                             pregLoop);
            AscendC::Reg::Or(invalidMask, invalidMask, cmpMask, pregLoop);

            AscendC::Reg::Muls(inReg, inReg, strideValue, pregLoop);
            AscendC::Reg::Add(outReg, inReg, outReg, pregLoop);
            AscendC::Reg::Adds(orderReg, orderReg, (TYPE_T)(1), pregLoop);
        }
        AscendC::Reg::Duplicate(selectReg, static_cast<TYPE_T>(-2), pregLoop);
        AscendC::Reg::Select(outReg, selectReg, outReg, invalidMask);
        auto outOfstAddr = outOfstLocalPtr + i * vfLen;
        AscendC::Reg::DataCopy(outOfstAddr, outReg, pregLoop);
    }
}

template <typename INDICES_T, typename PARAMS_T, typename TYPE_T>
__aicore__ inline void ScatterNdDma<INDICES_T, PARAMS_T, TYPE_T>::ComputeOutOfset(
    const LocalTensor<INDICES_T> indicesLocal, const LocalTensor<TYPE_T> outOfstLocal, uint32_t dataLen,
    int32_t rankSize)
{
    LocalTensor<TYPE_T> strideLocal = strideListBuf.Get<TYPE_T>();
    LocalTensor<TYPE_T> outputShapeLocal = outputShapeBuf.Get<TYPE_T>();

    __local_mem__ INDICES_T* indicesLocalPtr = ((__local_mem__ INDICES_T*)indicesLocal.GetPhyAddr());
    __local_mem__ TYPE_T* outOfstLocalPtr = ((__local_mem__ TYPE_T*)outOfstLocal.GetPhyAddr());
    __local_mem__ TYPE_T* strideLocalPtr = ((__local_mem__ TYPE_T*)strideLocal.GetPhyAddr());
    __local_mem__ TYPE_T* outputShapeLocalPtr = ((__local_mem__ TYPE_T*)outputShapeLocal.GetPhyAddr());

    uint32_t vfLen = platform::GetVRegSize() / sizeof(int32_t);
    uint32_t indicesLenTimes = ops::CeilDiv(dataLen, vfLen);
    uint16_t loopCnt = static_cast<uint16_t>(indicesLenTimes);
    uint16_t rankSizeLoops = static_cast<uint16_t>(rankSize);

    ComputeOutOfsetVF(indicesLocalPtr, outOfstLocalPtr, strideLocalPtr, outputShapeLocalPtr, rankSize, dataLen, vfLen,
                      loopCnt, rankSizeLoops);
    return;
}

template <typename INDICES_T, typename PARAMS_T, typename TYPE_T>
__aicore__ inline void ScatterNdDma<INDICES_T, PARAMS_T, TYPE_T>::Process(
    const ScatterNdTilingData* __restrict tilingData)
{
    if (blockIdx < tilingData->clrBlockNum) {
        InitOutput<PARAMS_T>(clrGm[this->clrBlockOffSet], this->currClrBlockTilingSize, 0);
    }
    SyncAll();
    if (blockIdx < tilingData->blockNum) {
        LocalTensor<TYPE_T> strideList = strideListBuf.Get<TYPE_T>();
        LocalTensor<TYPE_T> outputShape = outputShapeBuf.Get<TYPE_T>();
        for (uint32_t i = 0; i < MAX_RANK_COUNT; i++) {
            strideList.SetValue(i, tilingData->strideList[i]);
        }
        for (uint32_t i = 0; i < MAX_SHAPE_RANK; i++) {
            outputShape.SetValue(i, tilingData->outPutShape[i]);
        }
        // DataSyncBarrier<MemDsbT::UB>();

        for (auto loop = 0; loop < indicesLoop; loop++) {
            uint32_t curIndicesNum = 0;
            uint32_t updateLoopNum = 0;
            uint32_t updateTailNum = 0;
            if (loop != indicesLoop - 1) {
                curIndicesNum = tilingData->ubIndicesFactor;
                updateLoopNum = tilingData->normBlockUbLoop;
                updateTailNum = tilingData->normBlockUbTailNum;
            } else {
                curIndicesNum = indicesTailNum;
                updateLoopNum = updateTailLoopNum;
                updateTailNum = updateTailTailNum;
            }
            LocalTensor<INDICES_T> idxLocal = inQueIdx.AllocTensor<INDICES_T>();
            DataCopyExtParams idxCopyParams{
                1, static_cast<uint32_t>(curIndicesNum * tilingData->rankSize * sizeof(INDICES_T)), 0, 0, 0};
            DataCopyPadExtParams<INDICES_T> idxPadParams{false, 0, 0, 0};
            DataCopyPad(idxLocal, idxGm[indicesOffset + loop * tilingData->ubIndicesFactor], idxCopyParams,
                        idxPadParams);
            inQueIdx.EnQue(idxLocal);
            idxLocal = inQueIdx.DeQue<INDICES_T>();
            // todo：在这里插入同步，要等所有索引搬完
            // todo：使用regbase编程计算真实的地址。使用循环进行测试
            LocalTensor<int64_t> xOffsetLocal = inQueXOffset.AllocTensor<int64_t>();
            for (uint32_t idxToOffset = 0; idxToOffset < curIndicesNum; idxToOffset++) {
                TYPE_T idx = 0;
                bool outOfBound = false;
                for (TYPE_T dim = 0; dim < tilingData->rankSize; ++dim) {
                    INDICES_T indiceVal = idxLocal.GetValue(idxToOffset * tilingData->rankSize + dim);
                    outOfBound |= (static_cast<TYPE_T>(indiceVal) < 0 ||
                                   static_cast<TYPE_T>(indiceVal) >= outputShape.GetValue(dim));
                    idx += static_cast<TYPE_T>(indiceVal) * static_cast<TYPE_T>(strideList.GetValue(dim));
                }
                if (!outOfBound) {
                    int64_t dst = static_cast<int64_t>(idx * tilingData->sliceSize);
                    xOffsetLocal(idxToOffset) = dst;
                } else {
                    xOffsetLocal(idxToOffset) = -1;
                }
            }

            // todo：插入 v_s 同步，等待计算完成
            inQueXOffset.EnQue(xOffsetLocal);
            xOffsetLocal = inQueXOffset.DeQue<int64_t>();

            for (auto updateloop = 0; updateloop < updateLoopNum; updateloop++) {
                uint64_t updateOffset = (indicesOffset + loop + updateloop) * tilingData->sliceSize;
                uint32_t curUpdateNum = updateloop == updateLoopNum - 1 ? updateTailNum : tilingData->ubSliceFactor;
                LocalTensor<PARAMS_T> xLocal = inQueX.AllocTensor<PARAMS_T>();
                DataCopyExtParams xCopyParams{static_cast<uint16_t>(curUpdateNum),
                                              static_cast<uint32_t>(tilingData->sliceSize * sizeof(PARAMS_T)), 0, 0, 0};
                DataCopyPadExtParams<PARAMS_T> xPadParams{false, 0, 0, 0};
                DataCopyPad(xLocal, xGm[updateOffset], xCopyParams, xPadParams);
                inQueX.EnQue(xLocal);
                xLocal = inQueX.DeQue<PARAMS_T>();
                for (uint32_t i = 0; i < curUpdateNum; i++) {
                    int64_t dstOffset = xOffsetLocal.GetValue(updateloop * tilingData->ubSliceFactor + i);
                    if (dstOffset != -1) {
                        SetAtomicAdd<PARAMS_T>();
                        CopyOut<PARAMS_T>(outputGm[dstOffset], xLocal[i * tilingData->oneSliceBytesAlign],
                                          tilingData->sliceSize);
                        SetAtomicNone();
                    }
                }
                inQueX.FreeTensor(xLocal);
            }
            inQueXOffset.FreeTensor(xOffsetLocal);
            inQueIdx.FreeTensor(idxLocal);
        }
    }
}

} // namespace ScatterNdDmaSimd

#endif // SCATTER_ND_SMIT_H
