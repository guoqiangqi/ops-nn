/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3dv2.h
 * \brief
 */

#ifndef CONV3DV2_H
#define CONV3DV2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "conv3d/conv3d_api.h"
#include "conv3d_v2_tiling_data.h"

using namespace AscendC;
using namespace conv3d;

struct DataToFill {
    __aicore__ inline DataToFill(uint64_t &singleCoreDim_, uint64_t &dimIdxStart_, bool &isDimTail_)
        : singleCoreDim(singleCoreDim_), dimIdxStart(dimIdxStart_), isDimTail(isDimTail_) {}
    uint64_t &singleCoreDim;
    uint64_t &dimIdxStart;
    bool &isDimTail;
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class CONV_CFG>
class KernelConv3DV2 {
public:
    __aicore__ inline KernelConv3DV2() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR scale, GM_ADDR offset,
        GM_ADDR y, GM_ADDR workspace, const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 *allTilingData)
    {
        if ASCEND_IS_AIV {
            blockIdx = blockIdx / subblocknum;
            subblockIdx = GetSubBlockIdx();
        }

        InitTilingData(allTilingData);
        InitC1N1();
        bool isRealDim = InitSingleCoreData();
        if (!isRealDim) [[unlikely]] {
            normalInit = false;
        }
        InitBuffer(x, filter, bias, y, scale, workspace);
    }

    __aicore__ inline void Process()
    {
        if (!normalInit || blockIdx >= numBlocks) [[unlikely]] {
            return;
        }
        Conv3DV2KernelImpl();
    }

protected:
    __aicore__ inline void InitApiTilingCopy(const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 *src)
    {
        apiTilingCopy_.orgDo = src->orgDo;
        apiTilingCopy_.orgHo = src->orgHo;
        apiTilingCopy_.orgWo = src->orgWo;
        apiTilingCopy_.orgDi = src->orgDi;
        apiTilingCopy_.orgHi = src->orgHi;
        apiTilingCopy_.orgWi = src->orgWi;
        apiTilingCopy_.singleCoreBatch = src->singleCoreBatch;
        apiTilingCopy_.singleCoreDo = src->singleCoreDo;
        apiTilingCopy_.singleCoreM = src->singleCoreM;
        apiTilingCopy_.singleCoreWo = src->singleCoreWo;
        apiTilingCopy_.singleCoreHo = src->singleCoreHo;
        apiTilingCopy_.kL0xorgCoAlignN0 = src->kL0xorgCoAlignN0;
        apiTilingCopy_.kernelHxkernelW = src->kernelHxkernelW;
        apiTilingCopy_.cin1xOriHixOriWixk0 = src->cin1xOriHixOriWixk0;
        apiTilingCopy_.oriHixOriWixk0 = src->oriHixOriWixk0;
        apiTilingCopy_.unionDataXt = src->unionDataXt;
        apiTilingCopy_.oriWixk0 = src->oriWixk0;
        apiTilingCopy_.orgHixWi = src->orgHixWi;
        apiTilingCopy_.orgHoxWo = src->orgHoxWo;
        apiTilingCopy_.orgCi = src->orgCi;
        apiTilingCopy_.kernelD = src->kernelD;
        apiTilingCopy_.kernelH = src->kernelH;
        apiTilingCopy_.kernelW = src->kernelW;
        apiTilingCopy_.singleCoreCo = src->singleCoreCo;
        apiTilingCopy_.orgCo = src->orgCo;
        apiTilingCopy_.singleCoreCi = src->singleCoreCi;
        apiTilingCopy_.singleCoreGroups = src->singleCoreGroups;
        apiTilingCopy_.singleCoreGroupOpt = src->singleCoreGroupOpt;
        apiTilingCopy_.groups = src->groups;
        apiTilingCopy_.enlarge = src->enlarge;
        apiTilingCopy_.strideH = src->strideH;
        apiTilingCopy_.strideW = src->strideW;
        apiTilingCopy_.strideD = src->strideD;
        apiTilingCopy_.dilationH = src->dilationH;
        apiTilingCopy_.dilationW = src->dilationW;
        apiTilingCopy_.dilationD = src->dilationD;
        apiTilingCopy_.padHead = src->padHead;
        apiTilingCopy_.padTail = src->padTail;
        apiTilingCopy_.padTop = src->padTop;
        apiTilingCopy_.padBottom = src->padBottom;
        apiTilingCopy_.padLeft = src->padLeft;
        apiTilingCopy_.padRight = src->padRight;
        apiTilingCopy_.mL0 = src->mL0;
        apiTilingCopy_.woL0 = src->woL0;
        apiTilingCopy_.kL0 = src->kL0;
        apiTilingCopy_.nL0 = src->nL0;
        apiTilingCopy_.kAL1 = src->kAL1;
        apiTilingCopy_.kAL1Tail = src->kAL1Tail;
        apiTilingCopy_.kBL1 = src->kBL1;
        apiTilingCopy_.kBL1Tail = src->kBL1Tail;
        apiTilingCopy_.nBL1 = src->nBL1;
        apiTilingCopy_.mAL1 = src->mAL1;
        apiTilingCopy_.woL1 = src->woL1;
        apiTilingCopy_.hoL0 = src->hoL0;
        apiTilingCopy_.hoL1 = src->hoL1;
        apiTilingCopy_.KBL1Divk0 = src->KBL1Divk0;
        apiTilingCopy_.KBL1TailDivk0 = src->KBL1TailDivk0;
        apiTilingCopy_.nBL1DivnL0 = src->nBL1DivnL0;
        apiTilingCopy_.mAL1DivmL0 = src->mAL1DivmL0;
        apiTilingCopy_.fmapKStride = src->fmapKStride;
        apiTilingCopy_.weightKStride = src->weightKStride;
        apiTilingCopy_.cinOffsetBlockInGM = src->cinOffsetBlockInGM;
        apiTilingCopy_.coutOffsetBlock = src->coutOffsetBlock;
        apiTilingCopy_.nL1DivBlockSize = src->nL1DivBlockSize;
        apiTilingCopy_.cin1InAL1 = src->cin1InAL1;
        apiTilingCopy_.cin1InAL1Tail = src->cin1InAL1Tail;
        apiTilingCopy_.cinBInCore = src->cinBInCore;
        apiTilingCopy_.cinBTailInCore = src->cinBTailInCore;
        apiTilingCopy_.cinAInCore = src->cinAInCore;
        apiTilingCopy_.cinATailInCore = src->cinATailInCore;
        apiTilingCopy_.nL0xk0 = src->nL0xk0;
        apiTilingCopy_.mStep = src->mStep;
        apiTilingCopy_.kStep = src->kStep;
        apiTilingCopy_.nStep = src->nStep;
        apiTilingCopy_.aL1SpaceSize = src->aL1SpaceSize;
        apiTilingCopy_.multiNBL1 = src->multiNBL1;
        apiTilingCopy_.pBufferFlag = src->pBufferFlag;
        apiTilingCopy_.groupOpt = src->groupOpt;
        apiTilingCopy_.cinOpt = src->cinOpt;
        apiTilingCopy_.coutOpt = src->coutOpt;
        apiTilingCopy_.mUB = src->mUB;
        apiTilingCopy_.nUB = src->nUB;
        apiTilingCopy_.scaleAndBiasLoadType = src->scaleAndBiasLoadType;
        apiTilingCopy_.workspaceSize = src->workspaceSize;
        apiTilingCopy_.kernelHxkernelWxkernelD = src->kernelHxkernelWxkernelD;
        apiTilingCopy_.offsetx = src->offsetx;
        apiTilingCopy_.roundMode = src->roundMode;
        apiTilingCopy_.hasBias = src->hasBias;
        apiTilingCopy_.hasScale = src->hasScale;
        apiTilingCopy_.bl1FullLoad = src->bl1FullLoad;
        apiTilingCopy_.al1FullLoad = src->al1FullLoad;
        apiTilingCopy_.bl1BypassFlag = src->bl1BypassFlag;
        apiTilingCopy_.iterateMNOrder = src->iterateMNOrder;
        apiTilingCopy_.biasFullLoadFlag = src->biasFullLoadFlag;
        apiTilingCopy_.fixpParamsFullLoadFlag = src->fixpParamsFullLoadFlag;
        apiTilingCopy_.hf32Enable = src->hf32Enable;
        apiTilingCopy_.hf32TransMode = src->hf32TransMode;
        apiTilingCopy_.quantType = src->quantType;
        apiTilingCopy_.outputOrder = src->outputOrder;
    }

    __aicore__ inline void InitTilingData(const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 *allTilingDataArg)
    {
        this->allTilingData = allTilingDataArg;
        InitApiTilingCopy(allTilingDataArg);

        numBlocks = this->allTilingData->mDim * this->allTilingData->nDim * this->allTilingData->groupDim *
                    this->allTilingData->doDim * this->allTilingData->batchDim;
    }

    __aicore__ inline uint64_t CeilDiv(const uint64_t &num, const uint64_t &by)
    {
        return (num + by - 1) / by;
    }

    __aicore__ inline void InitC1N1()
    {
        c1In = CeilDiv(allTilingData->cin, c0In);
        c1Out = CeilDiv(allTilingData->cout, c0Out);
        n1 = CeilDiv(allTilingData->cout, n0);
    }

    __aicore__ inline bool CountIdxTail(const uint64_t &dataPerDim, const uint64_t &dim, const uint64_t &wholeDim,
        const uint64_t &realWholeDim, DataToFill &curStruct)
    {
        const uint64_t dimIdx = (blockIdx / dataPerDim) % dim;
        const uint64_t maxDimPerCore = CeilDiv(wholeDim, dim);
        const uint64_t realDim = CeilDiv(wholeDim, maxDimPerCore);
        if (dimIdx >= realDim) [[unlikely]] {
            return false;
        }

        curStruct.isDimTail = (dimIdx == (realDim - 1));
        curStruct.singleCoreDim = !curStruct.isDimTail ? maxDimPerCore : realWholeDim - (realDim - 1) * maxDimPerCore;
        curStruct.dimIdxStart = dimIdx * maxDimPerCore;
        return true;
    }

    __aicore__ inline bool InitSingleCoreDataWithBatch()
    {
        const uint64_t dataPerBatchDim = allTilingData->mDim * allTilingData->nDim * allTilingData->doDim;
        DataToFill batchStruct(singleCoreBatch, batchIdxStart, isBatchDimTail);
        bool isRealDim = CountIdxTail(
            dataPerBatchDim, allTilingData->batchDim, allTilingData->batch, allTilingData->batch, batchStruct);
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreDataWithDout()
    {
        const uint64_t dataPerDoDim = allTilingData->nDim * allTilingData->mDim;
        DataToFill doStruct(singleCoreDout, doIdxStart, isDoDimTail);
        bool isRealDim =
            CountIdxTail(dataPerDoDim, allTilingData->doDim, allTilingData->dout, allTilingData->dout, doStruct);
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreDataWithCout()
    {
        DataToFill nStruct(singleCoreN, nIdxStart, isNDimTail);
        bool isRealDim = CountIdxTail(allTilingData->mDim, allTilingData->nDim, n1 * n0, allTilingData->cout, nStruct);
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreDataWithM()
    {
        DataToFill mStruct(singleCoreM, mIdxStart, isMDimTail);
        const uint64_t totalM = allTilingData->wout * allTilingData->hout;
        bool isRealDim = CountIdxTail(1, allTilingData->mDim, totalM, totalM, mStruct);  // dataPerMDim = 1
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreData()
    {
        if (!InitSingleCoreDataWithBatch() || !InitSingleCoreDataWithDout() ||
            !InitSingleCoreDataWithCout() || !InitSingleCoreDataWithM()) {
            return false;
        }

        return true;
    }

    __aicore__ inline int64_t Max(const int64_t &left, const int64_t &right)
    {
        return left > right ? left : right;
    }

    __aicore__ inline void InitBuffer(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR scale, GM_ADDR workspace)
    {
        fmapOneBatchSize = allTilingData->din * c1In * allTilingData->hin * allTilingData->win * c0In;
        if constexpr (CONV_CFG::quantType == static_cast<int8_t>(QuantType::PER_CHANNEL_NO_OFFSET)) {
            outputOneBatchSize = allTilingData->cout * allTilingData->dout * allTilingData->hout * allTilingData->wout;
        } else {
            outputOneBatchSize = allTilingData->dout * c1Out * allTilingData->hout * allTilingData->wout * c0Out;
        }

        int64_t diIdxStart = doIdxStart * allTilingData->strideD - allTilingData->padHead;
        int64_t hiIdxStart = (mIdxStart / allTilingData->wout) * allTilingData->strideH - allTilingData->padTop;

        uint64_t fmStartAddr = batchIdxStart * fmapOneBatchSize +
                               Max(diIdxStart, 0) * c1In * allTilingData->hin * allTilingData->win * c0In +
                               Max(hiIdxStart, 0) * allTilingData->win * c0In;
        uint64_t weightStartAddr = nIdxStart * c0K;
        uint64_t outputStartAddr = batchIdxStart * outputOneBatchSize +
                                   doIdxStart * c1Out * allTilingData->hout * allTilingData->wout * c0Out +
                                   nIdxStart * allTilingData->hout * allTilingData->wout + mIdxStart * c0Out;
        if constexpr (CONV_CFG::quantType == static_cast<int8_t>(QuantType::PER_CHANNEL_NO_OFFSET)) {
            outputStartAddr = batchIdxStart * outputOneBatchSize +
                              nIdxStart * allTilingData->dout * allTilingData->hout * allTilingData->wout +
                              doIdxStart * allTilingData->hout * allTilingData->wout +
                              mIdxStart;
        }
        ASC_OP_LOGD("[InitBuffer] fmStartAddr %d weightStartAddr %d outputStartAddr %d.\n",
            fmStartAddr,
            weightStartAddr,
            outputStartAddr);

        fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ A_T *>(x + fmStartAddr * sizeof(A_T)));
        filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ B_T *>(filter + weightStartAddr * sizeof(B_T)));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ C_T *>(y + outputStartAddr * sizeof(C_T)));
        if (allTilingData->hasBias) {
            uint64_t biasStartAddr = nIdxStart;
            ASC_OP_LOGD("[InitBuffer] biasStartAddr %d.\n", biasStartAddr);
            biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BIAS_T *>(bias + biasStartAddr * sizeof(BIAS_T)));
        }

        if constexpr (CONV_CFG::quantType == static_cast<int8_t>(QuantType::PER_CHANNEL_NO_OFFSET)) {
            uint64_t wsStartAddr = (blockIdx * 4) * apiTilingCopy_.mL0 * apiTilingCopy_.nL0;
            workspaceGm.SetGlobalBuffer(reinterpret_cast<__gm__ typename conv::GetDstType<A_T>::Type *>(workspace + wsStartAddr * sizeof(typename conv::GetDstType<A_T>::Type)));
            scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scale + nIdxStart * sizeof(float)));
        }
    }

    __aicore__ inline void Conv3DV2KernelImpl()
    {
        conv.Init(&apiTilingCopy_);
        if (isDoDimTail || isNDimTail || isMDimTail) [[unlikely]] {
            conv.SetSingleOutputShape(1, singleCoreN, singleCoreDout, singleCoreM, 0);
        }
        int64_t diIdxStart = doIdxStart * allTilingData->strideD;
        int64_t hiIdxStart = (mIdxStart / allTilingData->wout) * allTilingData->strideH;
        ASC_OP_LOGD("[Conv3DV2KernelImpl] doIdxStart %d mIdxStart %d diIdxStart %d hiIdxStart %d.\n",
            doIdxStart,
            mIdxStart,
            diIdxStart,
            hiIdxStart);

        conv.SetFmapStartPosition(Max(diIdxStart, 0), mIdxStart, 0);
        conv.SetWeight(filterGm);
        if (allTilingData->hasBias) {
            conv.SetBias(biasGm);
        }

        if constexpr (CONV_CFG::quantType == static_cast<int8_t>(QuantType::PER_CHANNEL_NO_OFFSET)) {
            conv.SetWorkspace(workspaceGm);
            conv.SetVecScale(scaleGm);
            conv.SetSubBlockIdx(subblockIdx);

            conv.LoadTotalCoreChannel();

            conv.BeginSetCrossFlag();
        }

        for (uint64_t batchIter = 0; batchIter < singleCoreBatch; ++batchIter) {
            conv.SetFmap(fmapGm[batchIter * fmapOneBatchSize]);
            conv.IterateAll(outputGm[batchIter * outputOneBatchSize]);
            conv.End();
        }

        if constexpr (CONV_CFG::quantType == static_cast<int8_t>(QuantType::PER_CHANNEL_NO_OFFSET)) {
            conv.EndWaitCrossFlag();
            conv.FreeTotalCoreChannel();
        }
    }

protected:
    // Conv3D API
    Conv3d<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, CONV_CFG> conv;
    // Get dtype
    using A_T = typename A_TYPE::T;
    using B_T = typename B_TYPE::T;
    using C_T = typename C_TYPE::T;
    using BIAS_T = typename BIAS_TYPE::T;

    // Input and output tensor declare
    GlobalTensor<A_T> fmapGm;
    GlobalTensor<B_T> filterGm;
    GlobalTensor<C_T> outputGm;
    GlobalTensor<BIAS_T> biasGm;
    GlobalTensor<typename conv::GetDstType<A_T>::Type> workspaceGm;
    GlobalTensor<float> scaleGm;

    // Tiling data
    Ops::NN::Conv3dV2::TConv3DTiling apiTilingCopy_;
    const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 *allTilingData;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t subblocknum = GetSubBlockNum();
    uint32_t subblockIdx;
    uint32_t numBlocks;

    // Single core data
    uint64_t singleCoreBatch;
    uint64_t singleCoreDout;
    uint64_t singleCoreN;
    uint64_t singleCoreM;

    bool isBatchDimTail;
    bool isDoDimTail;
    bool isNDimTail;
    bool isMDimTail;

    bool normalInit = true;

    uint64_t fmapOneBatchSize;
    uint64_t outputOneBatchSize;

    uint64_t batchIdxStart;
    uint64_t doIdxStart;
    uint64_t nIdxStart;
    uint64_t mIdxStart;

    uint64_t c1In;
    uint64_t c1Out;
    uint64_t n1;

    static constexpr uint8_t n0 = 16;
    static constexpr uint8_t SINGLE_BLOCK_SIZE = 32;
    static constexpr uint8_t c0In = SINGLE_BLOCK_SIZE / static_cast<uint8_t>(sizeof(A_T));
    static constexpr uint8_t c0K = SINGLE_BLOCK_SIZE / static_cast<uint8_t>(sizeof(B_T));
    static constexpr uint8_t c0Out = SINGLE_BLOCK_SIZE / static_cast<uint8_t>(sizeof(C_T));
};

#endif // CONV3DV2_H
