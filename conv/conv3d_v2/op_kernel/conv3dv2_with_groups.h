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
 * \file conv3dv2_with_groups.h
 * \brief
 */

#ifndef CONV3DV2_WITH_GROUPS_H
#define CONV3DV2_WITH_GROUPS_H

#include "conv3dv2.h"

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class CONV_CFG>
class KernelConv3DV2WithGroups : public KernelConv3DV2<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, CONV_CFG> {
public:
    __aicore__ inline KernelConv3DV2WithGroups() = default;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR scale, GM_ADDR offset,
        GM_ADDR y, GM_ADDR workspace, const Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 *allTilingData)
    {
        this->InitTilingData(allTilingData);
        this->InitC1N1();
        bool isRealDim = InitSingleCoreData();
        if (!isRealDim) [[unlikely]] {
            this->normalInit = false;
        }
        InitBuffer(x, filter, bias, y);
    }

    __aicore__ inline void Process()
    {
        if (!this->normalInit || this->blockIdx > this->numBlocks) [[unlikely]] {
            return;
        }
        Conv3DV2KernelImpl();
    }

protected:
    __aicore__ inline bool InitSingleCoreDataWithBatch()
    {
        const uint64_t dataPerBatchDim = this->allTilingData->groupDim * this->allTilingData->mDim *
                                         this->allTilingData->nDim * this->allTilingData->doDim;
        DataToFill batchStruct(this->singleCoreBatch, this->batchIdxStart, this->isBatchDimTail);
        bool isRealDim = this->CountIdxTail(dataPerBatchDim,
            this->allTilingData->batchDim,
            this->allTilingData->batch,
            this->allTilingData->batch,
            batchStruct);
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreDataWithGroupOpt()
    {
        const uint64_t dataPerGroupOptDim =
            this->allTilingData->doDim * this->allTilingData->nDim * this->allTilingData->mDim;
        DataToFill groupOptStruct(singleCoreGroupOpt, groupOptIdxStart, isGroupOptDimTail);
        bool isRealDim = this->CountIdxTail(dataPerGroupOptDim,
            this->allTilingData->groupDim,
            this->apiTilingCopy_.groupOpt,
            this->apiTilingCopy_.groupOpt,
            groupOptStruct);
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreDataWithDout()
    {
        const uint64_t dataPerDoDim = this->allTilingData->nDim * this->allTilingData->mDim;
        DataToFill doStruct(this->singleCoreDout, this->doIdxStart, this->isDoDimTail);
        bool isRealDim = this->CountIdxTail(
            dataPerDoDim, this->allTilingData->doDim, this->allTilingData->dout, this->allTilingData->dout, doStruct);
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreDataWithCout()
    {
        DataToFill nStruct(this->singleCoreN, this->nIdxStart, this->isNDimTail);
        bool isRealDim = this->CountIdxTail(this->allTilingData->mDim,
            this->allTilingData->nDim,
            AlignB(this->apiTilingCopy_.coutOpt, this->n0),
            this->apiTilingCopy_.coutOpt,
            nStruct);
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreDataWithM()
    {
        DataToFill mStruct(this->singleCoreM, this->mIdxStart, this->isMDimTail);
        const uint64_t totalM = this->allTilingData->wout * this->allTilingData->hout;
        bool isRealDim = this->CountIdxTail(1, this->allTilingData->mDim, totalM, totalM, mStruct);  // dataPerMDim = 1
        if (!isRealDim) [[unlikely]] {
            return false;
        }

        return true;
    }

    __aicore__ inline bool InitSingleCoreData()
    {
        if (!InitSingleCoreDataWithBatch() || !InitSingleCoreDataWithGroupOpt() || !InitSingleCoreDataWithDout()) {
            return false;
        }

        if (!InitSingleCoreDataWithCout() || !InitSingleCoreDataWithM()) {
            return false;
        }

        uint64_t preCoreSumCout = groupOptIdxStart * this->apiTilingCopy_.coutOpt + this->nIdxStart;
        uint64_t curCoreSumCout = this->apiTilingCopy_.singleCoreGroupOpt * this->apiTilingCopy_.singleCoreCo;
        if (preCoreSumCout >= this->allTilingData->cout) {
            ASC_OP_LOGD("[Conv3dv2WithGroups] No real data exists in groupopt. Skip the processing. groupOptIdxStart "
                        "%d, nIdxStart %d.",
                groupOptIdxStart,
                this->nIdxStart);
            return false;
        }
        uint64_t groupDimTailCout = AlignB(this->allTilingData->cout % this->apiTilingCopy_.coutOpt, this->c0Out);
        if (isGroupOptDimTail && groupDimTailCout != 0UL &&
            static_cast<uint64_t>(this->nIdxStart) >= groupDimTailCout) {
            singleCoreGroupOpt -= 1UL;
            ASC_OP_LOGD(
                "[IterateAllWithGroups] No real data exists in groupTail. Skip the groupTail processing. nIdxStart "
                "%d. \n",
                this->nIdxStart);
            return true;
        }
        if (isGroupOptDimTail) {
            singleCoreCinTail = this->allTilingData->cin % this->apiTilingCopy_.cinOpt;
            if (this->isNDimTail || preCoreSumCout + curCoreSumCout >= this->allTilingData->cout) {
                singleCoreCoutTail =
                    (this->allTilingData->cout % this->apiTilingCopy_.coutOpt) % this->apiTilingCopy_.singleCoreCo;
            }
            return true;
        }

        return true;
    }

    __aicore__ inline void InitBuffer(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y)
    {
        this->fmapOneBatchSize =
            this->allTilingData->din * this->c1In * this->allTilingData->hin * this->allTilingData->win * this->c0In;
        fmapOneGroupOptSize = this->apiTilingCopy_.cinOpt * this->allTilingData->hin * this->allTilingData->win;
        weightOneGroupOptSize = this->apiTilingCopy_.cinOpt * this->apiTilingCopy_.kernelD *
                                this->apiTilingCopy_.kernelH * this->apiTilingCopy_.kernelW *
                                this->apiTilingCopy_.coutOpt;
        this->outputOneBatchSize =
            this->allTilingData->dout * this->c1Out * this->allTilingData->hout * this->allTilingData->wout * this->c0Out;
        outputOneGroupOptSize = this->apiTilingCopy_.coutOpt * this->allTilingData->hout * this->allTilingData->wout;

        int64_t diIdxStart = this->doIdxStart * this->allTilingData->strideD - this->allTilingData->padHead;
        int64_t hiIdxStart =
            (this->mIdxStart / this->allTilingData->wout) * this->allTilingData->strideH - this->allTilingData->padTop;

        uint64_t fmStartAddr =
            this->batchIdxStart * this->fmapOneBatchSize +
            this->Max(diIdxStart, 0) * this->c1In * this->allTilingData->hin * this->allTilingData->win * this->c0In +
            groupOptIdxStart * fmapOneGroupOptSize + this->Max(hiIdxStart, 0) * this->allTilingData->win * this->c0In;
        uint64_t weightStartAddr = groupOptIdxStart * weightOneGroupOptSize + this->nIdxStart * this->c0K;
        uint64_t outputStartAddr =
            this->batchIdxStart * this->outputOneBatchSize +
            this->doIdxStart * this->c1Out * this->allTilingData->hout * this->allTilingData->wout * this->c0Out +
            groupOptIdxStart * outputOneGroupOptSize +
            this->nIdxStart * this->allTilingData->hout * this->allTilingData->wout + this->mIdxStart * this->c0Out;
        ASC_OP_LOGD("[Conv3dv2WithGroups] fmStartAddr %d weightStartAddr %d outputStartAddr %d.\n",
            fmStartAddr,
            weightStartAddr,
            outputStartAddr);

        this->fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ A_T *>(x + fmStartAddr * sizeof(A_T)));
        this->filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ B_T *>(filter + weightStartAddr * sizeof(B_T)));
        this->outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ C_T *>(y + outputStartAddr * sizeof(C_T)));
        if (this->allTilingData->hasBias) {
            uint64_t biasStartAddr = groupOptIdxStart * this->apiTilingCopy_.coutOpt + this->nIdxStart;
            ASC_OP_LOGD("[Conv3dv2WithGroups] biasStartAddr %d.\n", biasStartAddr);
            this->biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BIAS_T *>(bias + biasStartAddr * sizeof(BIAS_T)));
        }
    }

    __aicore__ inline void Conv3DV2KernelImpl()
    {
        this->conv.Init(&this->apiTilingCopy_);
        if (this->isDoDimTail || this->isNDimTail || this->isMDimTail || isGroupOptDimTail) [[unlikely]] {
            this->conv.SetSingleOutputShape(1,
                this->singleCoreN,
                this->singleCoreDout,
                this->singleCoreM,
                singleCoreGroupOpt);
        }

        int64_t diIdxStart = this->doIdxStart * this->allTilingData->strideD;
        int64_t hiIdxStart = (this->mIdxStart / this->allTilingData->wout) * this->allTilingData->strideH;
        ASC_OP_LOGD("[Conv3dv2WithGroups] doIdxStart %d mIdxStart %d diIdxStart %d hiIdxStart %d.\n",
            this->doIdxStart,
            this->mIdxStart,
            diIdxStart,
            hiIdxStart);

        this->conv.SetFmapStartPosition(this->Max(diIdxStart, 0), this->mIdxStart, 0);
        for (uint64_t batchIter = 0; batchIter < this->singleCoreBatch; ++batchIter) {
            this->conv.SetGroupOptInfo(singleCoreCinTail, singleCoreCoutTail, isGroupOptDimTail);
            this->conv.SetFmap(this->fmapGm[batchIter * this->fmapOneBatchSize]);
            this->conv.SetWeight(this->filterGm);
            if (this->allTilingData->hasBias) {
                this->conv.SetBias(this->biasGm);
            }
            this->conv.IterateAll(this->outputGm[batchIter * this->outputOneBatchSize]);
            this->conv.End();
        }
    }

protected:
    using A_T = typename A_TYPE::T;
    using B_T = typename B_TYPE::T;
    using C_T = typename C_TYPE::T;
    using BIAS_T = typename BIAS_TYPE::T;

    uint64_t singleCoreGroupOpt = 0;
    uint64_t groupOptIdxStart = 0;
    bool isGroupOptDimTail = false;
    uint64_t fmapOneGroupOptSize = 0;
    uint64_t weightOneGroupOptSize = 0;
    uint64_t outputOneGroupOptSize = 0;
    uint64_t singleCoreCinTail = 0;
    uint64_t singleCoreCoutTail = 0;
};

#endif // CONV3DV2_WITH_GROUPS_H
